from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np

from app_paths import get_default_output_dir, get_no_window_flags


def bandpass_vocal(
    pcm: np.ndarray,
    sr: int = 16000,
    low_hz: float = 300.0,
    high_hz: float = 3500.0,
) -> np.ndarray:
    """Lọc dải giọng hát 300-3500Hz không lệch pha bằng NumPy rFFT (thay scipy.signal)."""
    if pcm.size < 64:
        return pcm.astype(np.float32, copy=False)
    x = pcm.astype(np.float32, copy=False)
    n = x.size
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    with np.errstate(divide="ignore", invalid="ignore"):
        hp = 1.0 / (1.0 + (low_hz / np.maximum(freqs, 1e-6)) ** 8)
        lp = 1.0 / (1.0 + (freqs / high_hz) ** 8)
    hp[0] = 0.0
    spec *= (hp * lp).astype(np.float32)
    return np.fft.irfft(spec, n=n).astype(np.float32)


def sanitize_filename(name: str, max_len: int = 80) -> str:
    """Loại bỏ ký tự cấm trên Windows và gọn khoảng trắng."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", name or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.rstrip(". ")
    if not cleaned:
        cleaned = "Khong_Ro_Ten"
    return cleaned[:max_len].rstrip(". ")


def to_hashtag_slug(text: str) -> str:
    """Chuyển tiếng Việt có dấu sang chữ thường không dấu để tạo hashtag TikTok."""
    if not text:
        return ""
    s = text.replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-zA-Z0-9]+", "", s).lower()
    return s


def fmt_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def get_video_duration(video_path: str | Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=get_no_window_flags())
    if res.returncode != 0 or not res.stdout.strip():
        return 0.0
    try:
        return max(0.0, float(res.stdout.strip()))
    except ValueError:
        return 0.0


def extract_audio_pcm(video_path: str | Path, sr: int = 16000) -> np.ndarray:
    """Đọc audio mono 16kHz float32 trực tiếp từ ffmpeg stdout (không tạo file tạm)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=get_no_window_flags())
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    p5 = float(np.percentile(arr, 5))
    p95 = float(np.percentile(arr, 95))
    if p95 - p5 < 1e-8:
        return np.zeros_like(arr)
    return np.clip((arr - p5) / (p95 - p5), 0.0, 1.0)


def _snap_to_valley(
    vocal_rms: np.ndarray,
    center_idx: int,
    lo_idx: int,
    hi_idx: int,
) -> int:
    lo = max(0, min(len(vocal_rms) - 1, lo_idx))
    hi = max(lo, min(len(vocal_rms) - 1, hi_idx))
    segment = vocal_rms[lo : hi + 1]
    if segment.size == 0:
        return max(0, min(len(vocal_rms) - 1, center_idx))
    # Phạt nhẹ nếu lệch xa tâm để ưu tiên điểm nghỉ gần nhất thay vì quá xa
    idxs = np.arange(lo, hi + 1)
    dist_penalty = 0.015 * np.abs(idxs - center_idx)
    best_offset = int(np.argmin(segment + dist_penalty))
    return lo + best_offset


def find_highlights(video_path: str | Path, cfg: dict) -> list[tuple[float, float, float]]:
    """
    Tìm các đoạn điệp khúc/cao trào nổi bật nhất (dựa vào dải giọng hát 300-3500Hz + năng lượng toàn dải).
    Trả về danh sách (start_sec, end_sec, score) đã sắp xếp từ hay nhất xuống.
    """
    duration = get_video_duration(video_path)
    min_clip = float(cfg.get("min_clip_sec", 30))
    max_clip = float(cfg.get("max_clip_sec", 45))
    target_clip = float(cfg.get("target_clip_sec", 38))
    clip_count = int(cfg.get("clip_count", 3))
    intro_skip = float(cfg.get("intro_skip_sec", 6))
    outro_skip = float(cfg.get("outro_skip_sec", 6))

    if duration <= 0:
        return []

    if duration <= max_clip:
        # Video ngắn hơn 45s -> giữ trọn vẹn cả clip
        return [(0.0, duration, 1.0)]

    sr = 16000
    hop_sec = 0.25
    hop = int(sr * hop_sec)

    pcm = extract_audio_pcm(video_path, sr=sr)
    if pcm.size < sr * 2:
        # Fallback không có audio -> lấy đoạn giữa
        s = max(0.0, (duration - target_clip) / 2.0)
        e = min(duration, s + target_clip)
        return [(s, e, 0.5)]

    # Lọc dải giọng hát 300Hz - 3500Hz không lệch pha bằng NumPy rFFT
    try:
        vocal = bandpass_vocal(pcm, sr=sr)
    except Exception:
        vocal = pcm

    n_frames = min(len(pcm), len(vocal)) // hop
    if n_frames < 8:
        return [(0.0, min(duration, target_clip), 0.5)]

    full_frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    vocal_frames = vocal[: n_frames * hop].reshape(n_frames, hop)

    full_rms = np.sqrt(np.mean(full_frames * full_frames, axis=1) + 1e-12)
    vocal_rms = np.sqrt(np.mean(vocal_frames * vocal_frames, axis=1) + 1e-12)

    full_norm = _normalize_01(full_rms)
    vocal_norm = _normalize_01(vocal_rms)

    # Ưu tiên giọng hát 65% + năng lượng toàn dải 35%
    frame_score = 0.65 * vocal_norm + 0.35 * full_norm

    win_frames = max(1, int(round(target_clip / hop_sec)))
    intro_frames = min(int(round(intro_skip / hop_sec)), max(0, n_frames - win_frames - 1))
    outro_frames = min(int(round(outro_skip / hop_sec)), max(0, n_frames - win_frames - intro_frames))

    valid_start_max = max(intro_frames, n_frames - outro_frames - win_frames)
    if valid_start_max <= intro_frames:
        return [(0.0, min(duration, max_clip), float(np.mean(frame_score)))]

    # Điểm cửa sổ trượt = trung bình + thưởng nhỏ cho đoạn giữ năng lượng vocal ổn định cao (điệp khúc)
    win_scores = []
    for s_idx in range(intro_frames, valid_start_max + 1):
        seg_s = frame_score[s_idx : s_idx + win_frames]
        seg_v = vocal_norm[s_idx : s_idx + win_frames]
        avg_score = float(np.mean(seg_s))
        high_vocal_ratio = float(np.mean(seg_v > 0.55))
        total = avg_score + 0.15 * high_vocal_ratio
        win_scores.append((s_idx, total))

    # Chọn greedy không chồng lấn (cách nhau tối thiểu 8 giây)
    min_gap_frames = int(round(8.0 / hop_sec))
    selected: list[tuple[int, int, float]] = []
    candidates = sorted(win_scores, key=lambda x: x[1], reverse=True)

    for s_idx, score in candidates:
        if len(selected) >= clip_count:
            break
        e_idx = s_idx + win_frames
        overlaps = False
        for ex_s, ex_e, _ in selected:
            if not (e_idx + min_gap_frames <= ex_s or s_idx >= ex_e + min_gap_frames):
                overlaps = True
                break
        if overlaps:
            continue

        # Smart boundary snapping: tìm khoảng nghỉ giọng hát gần đầu & cuối để không cụt chữ
        snapped_s = _snap_to_valley(
            vocal_norm,
            s_idx,
            max(0, s_idx - int(round(3.5 / hop_sec))),
            min(n_frames - 1, s_idx + int(round(2.5 / hop_sec))),
        )
        snapped_e = _snap_to_valley(
            vocal_norm,
            e_idx,
            max(snapped_s + 1, e_idx - int(round(2.5 / hop_sec))),
            min(n_frames - 1, e_idx + int(round(4.0 / hop_sec))),
        )

        # Ép độ dài trong khoảng [min_clip, max_clip]
        clip_len = (snapped_e - snapped_s) * hop_sec
        if clip_len < min_clip:
            need = int(round((min_clip - clip_len) / hop_sec))
            snapped_e = min(n_frames - 1, snapped_e + need)
            if (snapped_e - snapped_s) * hop_sec < min_clip:
                snapped_s = max(0, snapped_e - int(round(min_clip / hop_sec)))
        elif clip_len > max_clip:
            snapped_e = snapped_s + int(round(max_clip / hop_sec))

        selected.append((snapped_s, snapped_e, score))

    results = [
        (round(s * hop_sec, 2), round(min(duration, e * hop_sec), 2), round(sc, 4))
        for s, e, sc in selected
    ]
    results.sort(key=lambda x: x[2], reverse=True)
    return results


def _build_ffmpeg_cmd(
    input_path: Path,
    output_path: Path,
    start: float,
    dur: float,
    cfg: dict,
    use_nvenc: bool,
) -> list[str]:
    fade = float(cfg.get("fade_sec", 0.7))
    fade = min(fade, max(0.1, dur / 4.0))
    fade_out_st = max(0.0, dur - fade)

    vf_parts = []
    if cfg.get("crop_aeri_buttons", True):
        crop_filter = cfg.get(
            "crop_filter",
            "crop=1792:1008:64:63,scale=1920:1080:flags=lanczos",
        )
        vf_parts.append(crop_filter)
    vf_parts.append(f"fade=t=in:st=0:d={fade:.2f}")
    vf_parts.append(f"fade=t=out:st={fade_out_st:.2f}:d={fade:.2f}")
    vf = ",".join(vf_parts)

    af = f"afade=t=in:st=0:d={fade:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade:.2f}"
    audio_br = str(cfg.get("audio_bitrate", "320k"))

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{dur:.3f}",
        "-vf",
        vf,
        "-af",
        af,
    ]
    if use_nvenc:
        cq = int(cfg.get("nvenc_cq", 18))
        cmd += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-rc",
            "vbr",
            "-cq",
            str(cq),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
        ]

    cmd += [
        "-c:a",
        "aac",
        "-b:a",
        audio_br,
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return cmd


def render_clip(
    input_path: str | Path,
    output_path: str | Path,
    start: float,
    end: float,
    cfg: dict,
) -> bool:
    inp = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, end - start)

    prefer_nvenc = bool(cfg.get("use_nvenc", True))
    if prefer_nvenc:
        cmd = _build_ffmpeg_cmd(inp, out, start, dur, cfg, use_nvenc=True)
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=get_no_window_flags())
        if res.returncode == 0 and out.exists() and out.stat().st_size > 1000:
            return True
        print(f"  [!] NVENC lỗi, chuyển sang libx264: {res.stderr.strip()[:160]}")

    cmd = _build_ffmpeg_cmd(inp, out, start, dur, cfg, use_nvenc=False)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=get_no_window_flags())
    if res.returncode == 0 and out.exists() and out.stat().st_size > 1000:
        return True
    print(f"  [X] Lỗi render clip {out.name}: {res.stderr.strip()}")
    return False


def generate_caption(
    title: str,
    artist: str,
    clips_info: list[dict],
    out_dir: Path,
) -> Path:
    display_title = title.strip() or "Bài hát chưa rõ tên"
    display_artist = artist.strip()

    song_slug = to_hashtag_slug(re.sub(r"\(.*?\)|\[.*?\]|\|.*$", "", display_title))
    artist_slug = to_hashtag_slug(display_artist.split(",")[0].split("&")[0].split("ft")[0])

    tags = []
    if song_slug:
        tags.append(f"#{song_slug}")
    if artist_slug and artist_slug != song_slug:
        tags.append(f"#{artist_slug}")
    tags += ["#nhachay", "#lyrics", "#lyricvideo", "#tiktokmusic", "#amnhac", "#chill", "#xuhuong"]
    hashtag_line = " ".join(dict.fromkeys(tags))

    header = f"{display_title} - {display_artist}" if display_artist else display_title
    lines = [
        "=== MẪU CAPTION TIKTOK (COPY & DÁN) ===",
        "",
        f"🎶 {header}",
        "Nghe đoạn này cuốn quá luôn... Headphones recommended 🎧",
        hashtag_line,
        "",
        "=== PHƯƠNG ÁN CAPTION NGẮN ===",
        f"Có những giai điệu chỉ cần nghe 1 lần là nhớ mãi 🤍 | {header}",
        hashtag_line,
        "",
        "=== DANH SÁCH CLIP ĐÃ CẮT ===",
    ]
    for info in clips_info:
        lines.append(
            f"- {info['filename']} | {fmt_mmss(info['start'])} → {fmt_mmss(info['end'])} "
            f"({info['duration']:.1f}s) | Điểm highlight: {info['score']:.2f}"
        )

    cap_path = out_dir / "caption.txt"
    cap_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cap_path


def _make_unique_song_dir(base_dir: Path, folder_name: str) -> Path:
    candidate = base_dir / folder_name
    if not candidate.exists():
        return candidate
    idx = 2
    while (base_dir / f"{folder_name} ({idx})").exists():
        idx += 1
    return base_dir / f"{folder_name} ({idx})"


def process_recorded_song(
    video_path: str | Path,
    title: str,
    artist: str,
    cfg: dict,
    move_source: bool = False,
) -> Optional[Path]:
    src = Path(video_path)
    if not src.exists():
        print(f"[X] Không tìm thấy file video: {src}")
        return None

    duration = get_video_duration(src)
    if duration <= 0:
        print(f"[X] Không đọc được thời lượng video: {src}")
        return None

    output_root = Path(cfg.get("output_dir") or str(get_default_output_dir()))
    output_root.mkdir(parents=True, exist_ok=True)

    raw_name = f"{title} - {artist}" if artist.strip() else (title or src.stem)
    folder_name = sanitize_filename(raw_name)
    out_dir = _make_unique_song_dir(output_root, folder_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[♪] Đang phân tích highlight: {raw_name} ({fmt_mmss(duration)})")
    highlights = find_highlights(src, cfg)
    if not highlights:
        print("[X] Không tìm được đoạn cắt hợp lệ.")
        return None

    clips_info: list[dict] = []
    for idx, (s, e, score) in enumerate(highlights, start=1):
        out_name = f"clip_{idx}_highlight.mp4"
        out_path = out_dir / out_name
        print(f"  [>] Đang xuất {out_name}: {fmt_mmss(s)} → {fmt_mmss(e)} ({e - s:.1f}s)...")
        ok = render_clip(src, out_path, s, e, cfg)
        if ok:
            clips_info.append(
                {
                    "filename": out_name,
                    "start": s,
                    "end": e,
                    "duration": e - s,
                    "score": score,
                }
            )
            mb = out_path.stat().st_size / (1024 * 1024)
            print(f"  [✓] Xong {out_name} ({mb:.1f} MB)")

    if not clips_info:
        print("[X] Không xuất được clip nào.")
        return None

    if cfg.get("keep_full_video", True):
        full_dst = out_dir / "full_song.mp4"
        try:
            if move_source:
                shutil.move(str(src), str(full_dst))
            else:
                shutil.copy2(str(src), str(full_dst))
        except Exception as exc:
            print(f"  [!] Không lưu được bản full_song.mp4: {exc}")

    cap_path = generate_caption(title or src.stem, artist, clips_info, out_dir)
    print(f"[✓] Đã tạo caption + hashtag: {cap_path}")
    print(f"[✓] Thành phẩm lưu tại: {out_dir}\n")
    return out_dir


def check_ffmpeg_nvenc() -> tuple[bool, str]:
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            creationflags=get_no_window_flags(),
        )
        has_nvenc = "h264_nvenc" in (res.stdout or "")
        return (has_nvenc, "h264_nvenc sẵn sàng" if has_nvenc else "Không có h264_nvenc (sẽ dùng libx264)")
    except Exception as exc:
        return (False, f"Lỗi kiểm tra ffmpeg: {exc}")
