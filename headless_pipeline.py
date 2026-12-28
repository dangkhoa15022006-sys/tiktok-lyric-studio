from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from app_paths import ensure_migrated, get_config_path, get_default_cache_dir, get_default_output_dir
from highlight_cutter import _make_unique_song_dir, fmt_mmss, generate_caption, sanitize_filename
from lyric_renderer import render_lyric_clip
from lyrics_fetcher import (
    LyricLine,
    estimate_lyrics_offset,
    fetch_synced_lyrics,
    find_lyric_highlights,
    parse_lrc,
    shift_lyrics,
)
from media_fetcher import TrackAssets, download_track, expand_inputs

BASE_DIR = Path(__file__).resolve().parent


def load_config() -> dict:
    ensure_migrated()
    cfg_path = get_config_path()
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict) -> None:
    cfg_path = get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class JobInfo:
    job_id: str
    query: str
    title: str = ""
    artist: str = ""
    status: str = "queued"  # queued | running | done | error
    step: str = "Đang chờ..."
    progress: float = 0.0
    error: str = ""
    output_dir: str = ""
    clips: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    lyrics_source: str = ""


def _write_rich_caption(title: str, artist: str, clips_info: list[dict], out_dir: Path) -> Path:
    cap_path = generate_caption(title, artist, clips_info, out_dir)
    # Bổ sung câu trích dẫn lời bài hát nổi bật (nếu có) vào đầu file để đăng TikTok hút hơn
    first_preview = ""
    for c in clips_info:
        if c.get("preview_lyrics"):
            first_preview = c["preview_lyrics"].split(" / ")[0].strip()
            break
    if first_preview:
        old = cap_path.read_text(encoding="utf-8")
        enhanced = old.replace(
            "Nghe đoạn này cuốn quá luôn... Headphones recommended 🎧",
            f"“{first_preview}”\nHeadphones recommended 🎧",
        )
        cap_path.write_text(enhanced, encoding="utf-8")
    return cap_path


def run_song_headless(
    item: dict,
    cfg: dict,
    options: Optional[dict] = None,
    custom_segments: Optional[list[dict]] = None,
    custom_lrc: str = "",
    assets: Optional[TrackAssets] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Chạy trọn gói 1 bài hát hoàn toàn ngầm (không cần Aeri, không cần OBS)."""
    opts = options or {}
    merged_cfg = dict(cfg)
    for k in ("clip_count", "min_clip_sec", "max_clip_sec", "target_clip_sec", "fade_sec", "nvenc_cq", "use_nvenc", "headless_fps", "lyric_style"):
        if k in opts and opts[k] is not None:
            merged_cfg[k] = opts[k]

    wm_enabled = bool(opts.get("watermark_enabled", merged_cfg.get("watermark_enabled", False)))
    wm_text = str(opts.get("watermark_text", merged_cfg.get("watermark_text", ""))).strip() if wm_enabled else ""
    prefer_album = bool(opts.get("prefer_album_audio", merged_cfg.get("prefer_album_audio", True)))
    manual_offset = float(opts.get("lyrics_offset_sec", 0.0) or 0.0)

    cache_dir = Path(merged_cfg.get("cache_dir") or str(get_default_cache_dir()))
    output_root = Path(merged_cfg.get("output_dir") or str(get_default_output_dir()))
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Tải nhạc & ảnh bìa (tự động ưu tiên bản Album Audio chính chủ nếu có)
    if assets is None:
        def _dl_cb(pct, msg):
            if progress_cb:
                progress_cb(pct * 0.35, msg)

        assets = download_track(item, cache_dir, progress_cb=_dl_cb, prefer_album_audio=prefer_album)

    # 2. Lấy lời đồng bộ
    if progress_cb:
        progress_cb(36, f"Đang tìm lời bài hát: {assets.title}...")

    matched_dur = 0.0
    if custom_lrc.strip():
        lines = parse_lrc(custom_lrc, total_duration=assets.duration_sec)
        lrc_src = "manual"
    else:
        lines, raw_lrc, lrc_src, matched_dur = fetch_synced_lyrics(assets.title, assets.artist, assets.duration_sec)

    if not lines:
        raise RuntimeError(
            f"Không tìm thấy lời đồng bộ (synced lyrics) cho '{assets.title} - {assets.artist}'. "
            "Bạn có thể chuyển sang tab 'Chọn Đoạn Thủ Công' để dán file LRC hoặc dùng chế độ quay OBS cũ."
        )

    # Căn chỉnh độ lệch lời (thủ công hoặc tự động nếu âm thanh khác thời lượng bản LRCLIB)
    applied_offset = manual_offset
    if abs(applied_offset) < 0.01 and lrc_src == "lrclib":
        est_offset = estimate_lyrics_offset(lines, assets.audio_path, assets.duration_sec, matched_dur)
        if abs(est_offset) >= 0.5:
            applied_offset = est_offset
            if progress_cb:
                progress_cb(40, f"Tự động căn khớp lời ({applied_offset:+.1f}s)...")
    if abs(applied_offset) >= 0.05:
        lines = shift_lyrics(lines, applied_offset)

    # 3. Chọn các đoạn highlight 30-45s khớp chuẩn câu hát
    if custom_segments:
        segments = custom_segments
    else:
        if progress_cb:
            progress_cb(42, "Đang phân tích điệp khúc & lời hay nhất...")
        segments = find_lyric_highlights(lines, assets.audio_path, assets.duration_sec, merged_cfg)

    if not segments:
        raise RuntimeError(f"Không chọn được đoạn cắt hợp lệ cho '{assets.title}'.")

    # 4. Tạo thư mục thành phẩm & render từng clip bằng GPU
    raw_name = f"{assets.title} - {assets.artist}" if assets.artist else assets.title
    out_dir = _make_unique_song_dir(output_root, sanitize_filename(raw_name))
    out_dir.mkdir(parents=True, exist_ok=True)

    clips_info: list[dict] = []
    n_seg = len(segments)
    for idx, seg in enumerate(segments, start=1):
        s = max(0.0, float(seg["start"]))
        e = min(assets.duration_sec if assets.duration_sec > 0 else float(seg["end"]), float(seg["end"]))
        if e - s < 1.0:
            continue
        out_name = f"clip_{idx}_highlight.mp4"
        out_path = out_dir / out_name

        base_pct = 45.0 + 52.0 * ((idx - 1) / n_seg)
        span_pct = 52.0 / n_seg

        def _rc_cb(clip_pct: float, _idx=idx, _bp=base_pct, _sp=span_pct):
            if progress_cb:
                progress_cb(_bp + _sp * (clip_pct / 100.0), f"Đang render Clip {_idx}/{n_seg} ({int(clip_pct)}%)...")

        ok = render_lyric_clip(
            audio_path=assets.audio_path,
            cover_path=assets.cover_path,
            title=assets.title,
            artist=assets.artist,
            song_duration=assets.duration_sec,
            lines=lines,
            start=s,
            end=e,
            output_path=out_path,
            cfg=merged_cfg,
            watermark_text=wm_text,
            progress_cb=_rc_cb,
        )
        if not ok:
            raise RuntimeError(f"Lỗi khi render {out_name}.")

        preview = seg.get("preview_lyrics") or ""
        if not preview:
            in_seg = [ln.text for ln in lines if ln.start >= s - 0.5 and ln.start <= e]
            preview = " / ".join(in_seg[:3])

        clips_info.append(
            {
                "filename": out_name,
                "start": s,
                "end": e,
                "duration": e - s,
                "score": float(seg.get("score", 1.0)),
                "preview_lyrics": preview,
            }
        )

    if not clips_info:
        raise RuntimeError("Không xuất được clip nào.")

    _write_rich_caption(assets.title, assets.artist, clips_info, out_dir)
    if progress_cb:
        progress_cb(100.0, f"Hoàn tất {len(clips_info)} clip!")

    return {
        "title": assets.title,
        "artist": assets.artist,
        "output_dir": str(out_dir),
        "folder_name": out_dir.name,
        "clips": [c["filename"] for c in clips_info],
        "lyrics_source": lrc_src,
    }


class StudioJobManager:
    """Quản lý hàng đợi render chạy nền cho Web UI (1 luồng GPU tránh tranh chấp)."""

    def __init__(self, config_loader: Callable[[], dict] = load_config):
        self._config_loader = config_loader
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self.jobs: list[JobInfo] = []
        self._cached_previews: dict[str, tuple[TrackAssets, list[LyricLine], str]] = {}

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [asdict(j) for j in reversed(self.jobs[-50:])]

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(j.status in ("queued", "running") for j in self.jobs)

    def enqueue_batch(self, raw_text: str, options: Optional[dict] = None) -> list[dict]:
        raw_lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
        items = expand_inputs(raw_lines)
        created: list[dict] = []
        for item in items:
            jid = uuid.uuid4().hex[:10]
            job = JobInfo(
                job_id=jid,
                query=item.get("query") or item.get("source_url") or "",
                title=item.get("title") or item.get("query") or "",
                artist=item.get("artist") or "",
            )
            with self._lock:
                self.jobs.append(job)
            self._executor.submit(self._run_job, job, item, options or {}, None, "", None)
            created.append(asdict(job))
        return created

    def prepare_manual_preview(self, query: str) -> dict:
        cfg = self._config_loader()
        cache_dir = Path(cfg.get("cache_dir") or str(get_default_cache_dir()))
        items = expand_inputs([query])
        if not items:
            raise ValueError("Hãy nhập tên bài hát hoặc link YouTube.")
        prefer_album = bool(cfg.get("prefer_album_audio", True))
        assets = download_track(items[0], cache_dir, prefer_album_audio=prefer_album)
        lines, raw_lrc, lrc_src, matched_dur = fetch_synced_lyrics(assets.title, assets.artist, assets.duration_sec)
        est_offset = estimate_lyrics_offset(lines, assets.audio_path, assets.duration_sec, matched_dur) if lines else 0.0
        if abs(est_offset) >= 0.5:
            lines = shift_lyrics(lines, est_offset)
        suggestions = find_lyric_highlights(lines, assets.audio_path, assets.duration_sec, cfg) if lines else []

        self._cached_previews[assets.track_id] = (assets, lines, lrc_src)
        return {
            "track_id": assets.track_id,
            "title": assets.title,
            "artist": assets.artist,
            "duration_sec": round(assets.duration_sec, 2),
            "lyrics_source": lrc_src,
            "auto_offset_sec": est_offset,
            "has_synced": bool(lines),
            "raw_lrc": raw_lrc,
            "lines": [
                {"index": i, "start": round(ln.start, 2), "end": round(ln.end, 2), "text": ln.text}
                for i, ln in enumerate(lines)
            ],
            "suggestions": suggestions,
        }

    def enqueue_custom_render(
        self,
        track_id: str,
        segments: list[dict],
        options: Optional[dict] = None,
        custom_lrc: str = "",
    ) -> dict:
        if track_id not in self._cached_previews:
            raise ValueError("Phiên xem trước đã hết hạn, hãy bấm 'Tải lời & gợi ý' lại.")
        assets, _, _ = self._cached_previews[track_id]
        jid = uuid.uuid4().hex[:10]
        job = JobInfo(
            job_id=jid,
            query=assets.source_url or assets.title,
            title=assets.title,
            artist=assets.artist,
        )
        with self._lock:
            self.jobs.append(job)
        self._executor.submit(
            self._run_job,
            job,
            {"query": assets.source_url, "title": assets.title, "artist": assets.artist},
            options or {},
            segments,
            custom_lrc,
            assets,
        )
        return asdict(job)

    def _run_job(
        self,
        job: JobInfo,
        item: dict,
        options: dict,
        custom_segments: Optional[list[dict]],
        custom_lrc: str,
        assets: Optional[TrackAssets],
    ) -> None:
        with self._lock:
            job.status = "running"
            job.step = "Đang khởi tạo..."
            job.progress = 2.0

        def _cb(pct: float, msg: str):
            with self._lock:
                job.progress = round(min(99.0, max(0.0, pct)), 1)
                job.step = msg

        try:
            cfg = self._config_loader()
            res = run_song_headless(
                item=item,
                cfg=cfg,
                options=options,
                custom_segments=custom_segments,
                custom_lrc=custom_lrc,
                assets=assets,
                progress_cb=_cb,
            )
            with self._lock:
                job.title = res["title"]
                job.artist = res["artist"]
                job.output_dir = res["output_dir"]
                job.clips = res["clips"]
                job.lyrics_source = res["lyrics_source"]
                job.progress = 100.0
                job.step = f"Hoàn tất ({len(res['clips'])} clip)"
                job.status = "done"
                job.finished_at = time.time()
        except Exception as exc:
            clean_err = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(exc)).strip()
            with self._lock:
                job.status = "error"
                job.error = clean_err
                job.step = "Lỗi xử lý"
                job.finished_at = time.time()


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy ngầm render video lyric TikTok (không cần Aeri/OBS).")
    parser.add_argument("--song", type=str, required=True, help="Tên bài hát hoặc link YouTube/YouTube Music")
    parser.add_argument("--clips", type=int, default=None, help="Số clip cần xuất (1-3)")
    parser.add_argument("--watermark", type=str, default="", help="Chữ ký kênh TikTok (bỏ trống = không gắn)")
    args = parser.parse_args()

    cfg = load_config()
    items = expand_inputs([args.song])
    if not items:
        print("[X] Đầu vào trống.")
        return 1

    opts: dict = {}
    if args.clips is not None:
        opts["clip_count"] = max(1, min(5, args.clips))
    if args.watermark.strip():
        opts["watermark_enabled"] = True
        opts["watermark_text"] = args.watermark.strip()

    t0 = time.time()
    last_step = ""

    def _cb(pct: float, msg: str):
        nonlocal last_step
        if msg != last_step:
            print(f"[{pct:5.1f}%] {msg}")
            last_step = msg

    res = run_song_headless(items[0], cfg, options=opts, progress_cb=_cb)
    dt = time.time() - t0
    print(f"\n[✓] Hoàn tất bài '{res['title']} - {res['artist']}' sau {dt:.1f}s (nguồn lời: {res['lyrics_source']})")
    print(f"[✓] Thư mục thành phẩm: {res['output_dir']}")
    print(f"[✓] Clips: {', '.join(res['clips'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
