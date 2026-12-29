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
from lyric_aligner import align_plain_lyrics, align_synced_lyrics, transcribe_lyrics_fallback
from lyric_renderer import render_lyric_clip
from lyrics_fetcher import (
    LyricLine,
    LyricWord,
    estimate_lyrics_offset,
    fetch_lyrics_any,
    fetch_plain_lyrics_only,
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
    sync_note: str = ""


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


def _clone_lines(lines: list[LyricLine]) -> list[LyricLine]:
    return [
        LyricLine(
            start=ln.start,
            end=ln.end,
            text=ln.text,
            words=[LyricWord(start=w.start, end=w.end, text=w.text) for w in ln.words],
            has_word_ts=ln.has_word_ts,
        )
        for ln in lines
    ]


def _resolve_and_align_lyrics(
    assets: TrackAssets,
    ai_align_enabled: bool,
    custom_lrc: str = "",
    manual_offset: float = 0.0,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[list[LyricLine], str, str, str, float]:
    """
    Pipeline lấy & căn khớp lời dùng chung 100% giữa Chạy Tự Động và Chọn Đoạn Thủ Công.
    Trả về (lines, raw_lrc, lrc_src, sync_note, auto_offset_sec).
    """
    if progress_cb:
        progress_cb(36, f"Đang tìm lời bài hát: {assets.title}...")

    raw_lrc = ""
    matched_dur = 0.0
    plain_lyrics = ""
    sync_note = ""
    auto_offset = 0.0

    def _ai_msg(m: str):
        if progress_cb:
            progress_cb(68, m)

    if custom_lrc.strip():
        lines = parse_lrc(custom_lrc, total_duration=assets.duration_sec)
        raw_lrc = custom_lrc.strip()
        lrc_src = "manual"
    else:
        lines, raw_lrc, lrc_src, matched_dur, plain_lyrics = fetch_lyrics_any(
            assets.title, assets.artist, assets.duration_sec
        )

    # Căn khớp từng chữ bằng AI (faster-whisper + Piecewise Chunk RANSAC + Monotonic DP)
    if lines and ai_align_enabled and lrc_src != "manual":
        try:
            aligned_lines, info = align_synced_lyrics(
                lines,
                assets.audio_path,
                assets.duration_sec,
                matched_dur,
                progress_cb=_ai_msg,
            )
            auto_offset = float(info.get("global_offset", 0.0) or 0.0)
            match_ratio = float(info.get("matched_word_ratio", 1.0))
            if (
                info.get("mode") in ("ai_forced", "ai_synced", "ai_offset_only")
                and match_ratio < 0.22
                and lrc_src in ("lrclib", "syncedlyrics")
            ):
                # Lời tải về không khớp nội dung bài đang hát -> chuyển sang plainLyrics cùng tên bài
                p_text, p_src, _p_dur = fetch_plain_lyrics_only(assets.title, assets.artist, assets.duration_sec)
                if p_text and p_src:
                    plain_lyrics = p_text
                    lrc_src = p_src
                    lines = []
                else:
                    lines = aligned_lines
                    sync_note = info.get("note") or ""
            else:
                lines = aligned_lines
                sync_note = info.get("note") or ""
        except Exception:
            est_offset = estimate_lyrics_offset(lines, assets.audio_path, assets.duration_sec, matched_dur)
            if abs(est_offset) >= 0.5:
                lines = shift_lyrics(lines, est_offset)
                auto_offset = est_offset
                sync_note = f"Căn lệch dự phòng ({est_offset:+.1f}s)"
    elif not lines and plain_lyrics and ai_align_enabled:
        try:
            lines, info = align_plain_lyrics(
                plain_lyrics,
                assets.audio_path,
                assets.duration_sec,
                progress_cb=_ai_msg,
            )
            if lines:
                lrc_src = f"{lrc_src}+ai"
                sync_note = info.get("note") or ""
        except Exception:
            lines = []

    if not lines and ai_align_enabled and not custom_lrc.strip():
        try:
            lines, info = transcribe_lyrics_fallback(
                assets.audio_path,
                assets.duration_sec,
                progress_cb=_ai_msg,
            )
            if lines:
                lrc_src = "ai_asr"
                sync_note = info.get("note") or ""
        except Exception:
            lines = []

    if lines and not ai_align_enabled and lrc_src == "lrclib":
        est_offset = estimate_lyrics_offset(lines, assets.audio_path, assets.duration_sec, matched_dur)
        if abs(est_offset) >= 0.5:
            lines = shift_lyrics(lines, est_offset)
            auto_offset = est_offset
            sync_note = f"Tự động căn khớp lời ({est_offset:+.1f}s)"
            if progress_cb:
                progress_cb(72, sync_note)

    # Dịch tay ĐÈ LÊN kết quả AI Align thay vì tắt AI Align!
    if lines and abs(manual_offset) >= 0.05:
        lines = shift_lyrics(lines, manual_offset)
        part = f"chỉnh tay {manual_offset:+.1f}s"
        sync_note = f"{sync_note} • {part}" if sync_note else part

    return lines, raw_lrc, lrc_src, sync_note, auto_offset


def run_song_headless(
    item: dict,
    cfg: dict,
    options: Optional[dict] = None,
    custom_segments: Optional[list[dict]] = None,
    custom_lrc: str = "",
    assets: Optional[TrackAssets] = None,
    pre_aligned_lines: Optional[list[LyricLine]] = None,
    pre_lrc_src: str = "",
    pre_sync_note: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Chạy trọn gói 1 bài hát hoàn toàn ngầm (không cần Aeri, không cần OBS)."""
    opts = options or {}
    merged_cfg = dict(cfg)
    for k in ("clip_count", "min_clip_sec", "max_clip_sec", "target_clip_sec", "fade_sec", "nvenc_cq", "use_nvenc", "headless_fps", "lyric_style", "full_song"):
        if k in opts and opts[k] is not None:
            merged_cfg[k] = opts[k]

    wm_enabled = bool(opts.get("watermark_enabled", merged_cfg.get("watermark_enabled", False)))
    wm_text = str(opts.get("watermark_text", merged_cfg.get("watermark_text", ""))).strip() if wm_enabled else ""
    prefer_album = bool(opts.get("prefer_album_audio", merged_cfg.get("prefer_album_audio", True)))
    ai_align_enabled = bool(opts.get("ai_align_enabled", merged_cfg.get("ai_align_enabled", True)))
    full_song = bool(opts.get("full_song", merged_cfg.get("full_song", False)))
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

    # 2. Lấy lời bài hát & căn khớp (tái sử dụng lời đã AI Align ở Preview nếu có để giữ đồng bộ 100%)
    if pre_aligned_lines and not custom_lrc.strip():
        lines = _clone_lines(pre_aligned_lines)
        lrc_src = pre_lrc_src or "cached"
        sync_note = pre_sync_note or ""
        if abs(manual_offset) >= 0.05:
            lines = shift_lyrics(lines, manual_offset)
            part = f"chỉnh tay {manual_offset:+.1f}s"
            sync_note = f"{sync_note} • {part}" if sync_note else part
        if progress_cb:
            progress_cb(41, "Dùng lại bộ lời đã AI căn khớp từ Xem trước...")
    else:
        def _lyr_cb(pct: float, msg: str):
            if progress_cb:
                # Ánh xạ 36..72% -> 36..41% trong thanh tiến độ render tổng
                mapped = 36.0 + (max(0.0, min(100.0, pct)) - 36.0) * (5.0 / 36.0)
                progress_cb(max(36.0, min(41.0, mapped)), msg)

        lines, _raw_lrc, lrc_src, sync_note, _auto_off = _resolve_and_align_lyrics(
            assets=assets,
            ai_align_enabled=ai_align_enabled,
            custom_lrc=custom_lrc,
            manual_offset=manual_offset,
            progress_cb=_lyr_cb,
        )

    if not lines:
        raise RuntimeError(
            f"Không tìm thấy hoặc không tạo được lời đồng bộ cho '{assets.title}"
            f"{' - ' + assets.artist if assets.artist else ''}'. "
            "Hãy thử bật 'AI căn khớp lời' hoặc dán file LRC ở tab 'Chọn Đoạn Thủ Công'."
        )

    # 3. Chọn các đoạn highlight hoặc chế độ Full bài hát (00:00 -> hết)
    if custom_segments:
        segments = custom_segments
    elif full_song:
        if progress_cb:
            progress_cb(42, "Chuẩn bị render Full bài hát...")
        segments = [
            {
                "start": 0.0,
                "end": round(assets.duration_sec, 2),
                "score": 1.0,
                "full_song": True,
                "preview_lyrics": " / ".join(ln.text for ln in lines[:3]),
            }
        ]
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
        is_full_seg = bool(seg.get("full_song")) or (full_song and n_seg == 1)
        out_name = "full_song_lyric.mp4" if is_full_seg else f"clip_{idx}_highlight.mp4"
        out_path = out_dir / out_name

        base_pct = 45.0 + 52.0 * ((idx - 1) / n_seg)
        span_pct = 52.0 / n_seg

        def _rc_cb(clip_pct: float, _idx=idx, _bp=base_pct, _sp=span_pct, _full=is_full_seg):
            if progress_cb:
                label = f"Đang render Full bài ({int(clip_pct)}%)..." if _full else f"Đang render Clip {_idx}/{n_seg} ({int(clip_pct)}%)..."
                progress_cb(_bp + _sp * (clip_pct / 100.0), label)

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
        "sync_note": sync_note,
    }


class StudioJobManager:
    """Quản lý hàng đợi render chạy nền cho Web UI (1 luồng GPU tránh tranh chấp)."""

    def __init__(self, config_loader: Callable[[], dict] = load_config):
        self._config_loader = config_loader
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()
        self.jobs: list[JobInfo] = []
        self._cached_previews: dict[str, tuple[TrackAssets, list[LyricLine], str, str]] = {}
        self._preview_state: dict = {"active": False, "pct": 0.0, "step": ""}

    def get_preview_status(self) -> dict:
        with self._lock:
            return dict(self._preview_state)

    def get_preview_assets(self, track_id: str) -> Optional[TrackAssets]:
        entry = self._cached_previews.get(track_id)
        return entry[0] if entry else None

    def _set_preview_state(self, active: bool, pct: float, step: str) -> None:
        with self._lock:
            self._preview_state = {"active": active, "pct": round(max(0.0, min(100.0, pct)), 1), "step": step}

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [asdict(j) for j in reversed(self.jobs[-50:])]

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(j.status in ("queued", "running") for j in self.jobs)

    def clear_finished_jobs(self) -> int:
        with self._lock:
            before = len(self.jobs)
            self.jobs = [j for j in self.jobs if j.status in ("queued", "running")]
            return before - len(self.jobs)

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

    def prepare_manual_preview(
        self,
        query: str,
        prefer_album_audio: Optional[bool] = None,
        ai_align_enabled: Optional[bool] = None,
    ) -> dict:
        cfg = self._config_loader()
        cfg_changed = False
        if prefer_album_audio is not None:
            cfg["prefer_album_audio"] = bool(prefer_album_audio)
            cfg_changed = True
        if ai_align_enabled is not None:
            cfg["ai_align_enabled"] = bool(ai_align_enabled)
            cfg_changed = True
        if cfg_changed:
            save_config(cfg)

        cache_dir = Path(cfg.get("cache_dir") or str(get_default_cache_dir()))
        items = expand_inputs([query])
        if not items:
            raise ValueError("Hãy nhập tên bài hát hoặc link YouTube.")

        prefer_album = bool(cfg.get("prefer_album_audio", True))
        use_ai = bool(cfg.get("ai_align_enabled", True))

        self._set_preview_state(True, 5.0, "Đang tìm thông tin bài hát...")
        try:
            def _dl_cb(pct: float, msg: str):
                self._set_preview_state(True, min(35.0, pct), msg)

            assets = download_track(
                items[0],
                cache_dir,
                progress_cb=_dl_cb,
                prefer_album_audio=prefer_album,
            )

            def _lyr_cb(pct: float, msg: str):
                self._set_preview_state(True, max(36.0, min(88.0, pct)), msg)

            lines, raw_lrc, lrc_src, sync_note, est_offset = _resolve_and_align_lyrics(
                assets=assets,
                ai_align_enabled=use_ai,
                custom_lrc="",
                manual_offset=0.0,
                progress_cb=_lyr_cb,
            )

            self._set_preview_state(True, 92.0, "Đang chọn gợi ý đoạn điệp khúc hay nhất...")
            suggestions = find_lyric_highlights(lines, assets.audio_path, assets.duration_sec, cfg) if lines else []

            self._cached_previews[assets.track_id] = (assets, _clone_lines(lines), lrc_src, sync_note)
            self._set_preview_state(False, 100.0, "Sẵn sàng nghe thử & chọn đoạn!")
            return {
                "track_id": assets.track_id,
                "title": assets.title,
                "artist": assets.artist,
                "duration_sec": round(assets.duration_sec, 2),
                "lyrics_source": lrc_src,
                "sync_note": sync_note,
                "auto_offset_sec": est_offset,
                "has_synced": bool(lines),
                "raw_lrc": raw_lrc,
                "audio_url": f"/api/preview/audio/{assets.track_id}",
                "cover_url": f"/api/preview/cover/{assets.track_id}",
                "lines": [
                    {
                        "index": i,
                        "start": round(ln.start, 2),
                        "end": round(ln.end, 2),
                        "text": ln.text,
                        "has_word_ts": bool(ln.has_word_ts),
                    }
                    for i, ln in enumerate(lines)
                ],
                "suggestions": suggestions,
            }
        finally:
            self._set_preview_state(False, 100.0, "")

    def enqueue_custom_render(
        self,
        track_id: str,
        segments: list[dict],
        options: Optional[dict] = None,
        custom_lrc: str = "",
    ) -> dict:
        if track_id not in self._cached_previews:
            raise ValueError("Phiên xem trước đã hết hạn, hãy bấm 'Tải lời & nghe thử' lại.")
        assets, pre_lines, pre_src, pre_note = self._cached_previews[track_id]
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
            _clone_lines(pre_lines) if pre_lines else None,
            pre_src,
            pre_note,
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
        pre_aligned_lines: Optional[list[LyricLine]] = None,
        pre_lrc_src: str = "",
        pre_sync_note: str = "",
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
                pre_aligned_lines=pre_aligned_lines,
                pre_lrc_src=pre_lrc_src,
                pre_sync_note=pre_sync_note,
                progress_cb=_cb,
            )
            with self._lock:
                job.title = res["title"]
                job.artist = res["artist"]
                job.output_dir = res["output_dir"]
                job.clips = res["clips"]
                job.lyrics_source = res["lyrics_source"]
                job.sync_note = res.get("sync_note", "")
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
    parser.add_argument("--full", action="store_true", help="Quay trọn bài hát (00:00 -> hết bài)")
    parser.add_argument("--watermark", type=str, default="", help="Chữ ký kênh TikTok (bỏ trống = không gắn)")
    args = parser.parse_args()

    cfg = load_config()
    items = expand_inputs([args.song])
    if not items:
        print("[X] Đầu vào trống.")
        return 1

    opts: dict = {}
    if args.full:
        opts["full_song"] = True
    elif args.clips is not None:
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
