from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np
from PIL import Image, ImageOps
import yt_dlp

from app_paths import get_ytdlp_js_runtimes
from highlight_cutter import sanitize_filename


@dataclass
class TrackAssets:
    track_id: str
    title: str
    artist: str
    duration_sec: float
    audio_path: Path
    cover_path: Path
    source_url: str


_NOISE_PATTERNS = [
    r"\(\s*(official\s*)?(music\s*)?(video|m/v|mv|audio|lyric[s]?(\s*video)?|visualizer|hd|4k|hq|remaster(ed)?)\s*\)",
    r"\[\s*(official\s*)?(music\s*)?(video|m/v|mv|audio|lyric[s]?(\s*video)?|visualizer|hd|4k|hq|remaster(ed)?|performance|live[^\]]*)\s*\]",
    r"\|\s*(official\s*)?(music\s*)?(video|m/v|mv|audio|lyric[s]?(\s*video)?|visualizer|atsh|anh\s*trai\s*say\s*hi|our\s*song.*|performance|live.*).*$",
    r"\s*-\s*(official\s*)?(music\s*)?(video|m/v|mv|audio|lyric[s]?(\s*video)?|visualizer).*$",
    r"\(\s*lyrics?\s*\)",
    r"\[\s*lyrics?\s*\]",
]

_CLICKBAIT_ARTIST_RE = re.compile(
    r"\s+(?:làm\s+[^,|]+\s*(?:khóc|rơi\s+nước\s+mắt|xúc\s+động)|gây\s+bão|bùng\s+nổ|tập\s*\d+|full\s*hd|vietsub).*$",
    flags=re.IGNORECASE,
)


def _normalize_single_youtube_url(url: str) -> str:
    """Loại bỏ tham số YouTube Radio Mix (&list=RD...&start_radio=1) khỏi link 1 bài hát."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if "youtube.com" not in host:
        return url
    if "/watch" not in parsed.path.lower():
        return url
    qs = parse_qs(parsed.query)
    vid = (qs.get("v") or [""])[0].strip()
    if not vid:
        return url
    lst = (qs.get("list") or [""])[0].strip()
    has_radio = "start_radio" in qs or lst.upper().startswith("RD")
    if has_radio:
        base_host = "music.youtube.com" if "music.youtube.com" in host else "www.youtube.com"
        return f"https://{base_host}/watch?v={vid}"
    return url


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip(" -|")


def _clean_title_artist(raw_title: str, uploader: str = "", meta_track: str = "", meta_artist: str = "") -> tuple[str, str]:
    """Chuẩn hóa tên bài hát & ca sĩ sạch sẽ từ metadata YouTube / YouTube Music."""
    title = (meta_track or "").strip()
    artist = (meta_artist or "").strip()

    if artist:
        artist = re.sub(r"\s*-\s*Topic$", "", artist, flags=re.IGNORECASE).strip()

    if title and artist:
        for pat in _NOISE_PATTERNS:
            title = re.sub(pat, "", title, flags=re.IGNORECASE).strip()
        artist = _CLICKBAIT_ARTIST_RE.sub("", artist).strip()
        return _normalize_spaces(title), _normalize_spaces(artist)

    cleaned = (raw_title or "").strip()
    for pat in _NOISE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()

    # Tách theo dạng "Artist - Title" hoặc "Title - Artist", hoặc nếu không có thì tách theo " | "
    sep_match = re.split(r"\s+[–—-]\s+", cleaned, maxsplit=1)
    if len(sep_match) == 2:
        left, right = sep_match[0].strip(), sep_match[1].strip()
        up_raw = re.sub(r"\s*-\s*Topic$", "", (uploader or "").strip(), flags=re.IGNORECASE).strip()
        up_core = re.sub(r"\b(official|vevo|music|channel|records|entertainment)\b", "", up_raw, flags=re.IGNORECASE)
        up_core = re.sub(r"\s+", " ", up_core).strip().lower()

        left_l, right_l = left.lower(), right.lower()
        if up_core and up_core in right_l and up_core not in left_l:
            title, artist = left, right
        elif up_core and up_core in left_l and up_core not in right_l:
            artist, title = left, right
        else:
            has_feat_l = bool(re.search(r"\b(ft\.?|feat\.?|x|&)\b", left, flags=re.IGNORECASE))
            has_feat_r = bool(re.search(r"\b(ft\.?|feat\.?|x|&)\b", right, flags=re.IGNORECASE))
            left_upper = left == left.upper() and any(ch.isalpha() for ch in left)
            right_upper = right == right.upper() and any(ch.isalpha() for ch in right)
            if has_feat_r and not has_feat_l:
                title, artist = left, right
            elif has_feat_l and not has_feat_r:
                title, artist = left, right
            elif left_upper and not right_upper:
                title, artist = left, right
            else:
                artist, title = left, right
    elif " | " in cleaned:
        parts = [p.strip() for p in cleaned.split("|") if p.strip()]
        if len(parts) >= 2:
            title = parts[0]
            artist = parts[1]
        else:
            title = parts[0] if parts else cleaned
            artist = re.sub(r"\s*-\s*Topic$", "", (uploader or "").strip(), flags=re.IGNORECASE).strip()
    else:
        title = cleaned
        artist = re.sub(r"\s*-\s*Topic$", "", (uploader or "").strip(), flags=re.IGNORECASE).strip()

    artist = _CLICKBAIT_ARTIST_RE.sub("", artist).strip()
    title = _normalize_spaces(title).rstrip(",")
    artist = _normalize_spaces(artist).rstrip(",")
    return (title or _normalize_spaces(raw_title) or "Chưa rõ tên"), artist


def _is_url(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("http://") or t.startswith("https://")


def _is_playlist_url(url: str) -> bool:
    parsed = urlparse(url)
    if "/playlist" in parsed.path.lower():
        return True
    qs = parse_qs(parsed.query)
    return "list" in qs and "v" not in qs


def expand_inputs(raw_lines: list[str]) -> list[dict]:
    """
    Nhận danh sách dòng (link video, link playlist YouTube/YT Music, hoặc tên bài hát).
    Trả về danh sách item dict: {query, title, artist, source_url}.
    """
    results: list[dict] = []
    seen: set[str] = set()

    for raw in raw_lines:
        line = (raw or "").strip()
        if not line or line.startswith("#"):
            continue

        if _is_url(line) and _is_playlist_url(line):
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "extract_flat": "in_playlist",
                "skip_download": True,
                "js_runtimes": get_ytdlp_js_runtimes(),
                "color": {"stderr": "no_color", "stdout": "no_color"},
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(line, download=False)
            entries = (info or {}).get("entries") or []
            for entry in entries:
                if not entry:
                    continue
                vid_url = entry.get("url") or ""
                if vid_url and not vid_url.startswith("http"):
                    vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                if not vid_url or vid_url in seen:
                    continue
                seen.add(vid_url)
                t, a = _clean_title_artist(
                    entry.get("title") or "",
                    entry.get("uploader") or entry.get("channel") or "",
                )
                results.append(
                    {
                        "query": vid_url,
                        "title": t,
                        "artist": a,
                        "source_url": vid_url,
                    }
                )
        elif _is_url(line):
            norm_url = _normalize_single_youtube_url(line)
            if norm_url not in seen:
                seen.add(norm_url)
                results.append({"query": norm_url, "title": "", "artist": "", "source_url": norm_url})
        else:
            key = f"search::{line.lower()}"
            if key not in seen:
                seen.add(key)
                results.append(
                    {
                        "query": f"ytsearch1:{line} audio",
                        "title": line,
                        "artist": "",
                        "source_url": "",
                    }
                )

    return results


def _trim_black_bars_and_square_crop(img: Image.Image, size: int = 800) -> Image.Image:
    """Cắt bỏ viền đen (letterbox/pillarbox) trên thumbnail YouTube 16:9 rồi crop vuông sắc nét."""
    rgb = img.convert("RGB")
    arr = np.array(rgb)
    h, w, _ = arr.shape

    # Phát hiện hàng/cột không phải viền đen (threshold 16/255)
    row_max = arr.mean(axis=2).max(axis=1)
    col_max = arr.mean(axis=2).max(axis=0)
    non_black_y = np.where(row_max > 16)[0]
    non_black_x = np.where(col_max > 16)[0]

    if non_black_y.size > h * 0.35 and non_black_x.size > w * 0.35:
        y0, y1 = int(non_black_y[0]), int(non_black_y[-1]) + 1
        x0, x1 = int(non_black_x[0]), int(non_black_x[-1]) + 1
        rgb = rgb.crop((x0, y0, x1, y1))

    # Nếu gần vuông thì giữ nguyên tỉ lệ, nếu ngang thì center-crop vuông 1:1
    return ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _download_best_thumbnail(info: dict, dest_path: Path) -> bool:
    """Tải thumbnail độ phân giải cao nhất (ưu tiên ảnh vuông của YouTube Music nếu có)."""
    thumbs = info.get("thumbnails") or []
    candidates = []
    for th in thumbs:
        url = th.get("url")
        if not url:
            continue
        tw = th.get("width") or 0
        th_h = th.get("height") or 0
        # Ưu tiên ảnh vuông hoặc độ phân giải lớn
        is_square = 1 if (tw > 0 and th_h > 0 and abs(tw - th_h) / max(tw, th_h) < 0.15) else 0
        candidates.append((is_square, tw * th_h, tw, url))

    candidates.sort(reverse=True)
    # Thêm thumbnail mặc định cuối danh sách
    if info.get("thumbnail"):
        candidates.append((0, 0, 0, info["thumbnail"]))

    headers = {"User-Agent": "Mozilla/5.0"}
    for _, _, _, url in candidates[:6]:
        try:
            r = httpx.get(url, headers=headers, timeout=12, follow_redirects=True)
            if r.status_code == 200 and len(r.content) > 2000:
                tmp = dest_path.with_suffix(".raw")
                tmp.write_bytes(r.content)
                with Image.open(tmp) as im:
                    sq = _trim_black_bars_and_square_crop(im, size=800)
                    sq.save(dest_path, format="JPEG", quality=94)
                tmp.unlink(missing_ok=True)
                return True
        except Exception:
            continue
    return False


def _make_fallback_cover(dest_path: Path, title: str, size: int = 800) -> None:
    """Tạo ảnh bìa tối giản dự phòng nếu không tải được thumbnail."""
    h = int(hashlib.md5(title.encode("utf-8")).hexdigest()[:6], 16)
    c1 = np.array([(h >> 16) & 255, (h >> 8) & 255, h & 255], dtype=np.float32)
    c1 = np.clip(c1 * 0.65 + 45, 30, 210)
    c2 = np.clip(np.roll(c1, 1) * 0.55 + 20, 15, 140)
    yy, xx = np.mgrid[0:size, 0:size]
    t = ((xx + yy) / (2.0 * size))[..., None]
    grad = np.clip(c1 * (1 - t) + c2 * t, 0, 255).astype(np.uint8)
    Image.fromarray(grad, mode="RGB").save(dest_path, format="JPEG", quality=92)


def _is_official_audio_track(info: dict) -> bool:
    desc = (info.get("description") or "").lower()
    up = (info.get("uploader") or info.get("channel") or "").lower()
    return (
        "provided to youtube" in desc
        or "auto-generated by youtube" in desc
        or up.endswith("- topic")
    )


def _looks_like_mv(raw_title: str, info: dict) -> bool:
    if _is_official_audio_track(info):
        return False
    tl = (raw_title or "").lower()
    if re.search(r"\b(cover|live|remix|mặt mộc|acoustic|lofi|karaoke|instrumental|concert)\b", tl):
        return False
    return bool(re.search(r"\b(mv|m/v|music\s*video|official\s*video)\b", tl))


def _norm_simple(text: str) -> str:
    import unicodedata
    s = (text or "").replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\(.*?\)|\[.*?\]|\|.*$", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\s]+", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def _user_explicitly_wants_variant(raw_title: str) -> bool:
    """Chỉ giữ nguyên link khi người dùng chủ động chọn bản biến thể phối khí (cover/remix/lofi...)."""
    tl = (raw_title or "").lower()
    return bool(
        re.search(
            r"\b(cover|remix|lofi|lo-fi|acoustic|mặt mộc|karaoke|instrumental|sped\s*up|slowed|nightcore|piano|guitar|mashup|vinahouse)\b",
            tl,
        )
    )


def _find_album_audio_match(
    title: str,
    artist: str,
    orig_duration: float,
    target_lrc_durs: Optional[list[float]] = None,
) -> Optional[dict]:
    """Tìm bản Album Audio chính chủ ('Provided to YouTube' / '- Topic') khớp sát lời LRCLIB."""
    clean_t = re.sub(r"\(.*?\)|\[.*?\]|\|.*$", " ", title or "").strip()
    clean_a = re.split(r"\s*(?:ft\.?|feat\.?|x|,|&|/)\s*", artist or "", flags=re.IGNORECASE)[0].strip()
    if not clean_t:
        return None

    nt = _norm_simple(clean_t)
    na = _norm_simple(clean_a)
    artist_tokens = {
        tok
        for tok in _norm_simple(re.sub(r"\b(ft|feat|va|and|with)\b", " ", artist or "", flags=re.IGNORECASE)).split()
        if len(tok) >= 3
    }
    bad_words = (
        "live", "concert", "remix", "cover", "mat moc", "acoustic", "instrumental",
        "karaoke", "sped up", "slowed", "lofi", "lo fi", "chill", "piano", "guitar",
        "nightcore", "8d", "beat", "mashup", "version", "mix", "vinahouse", "house",
        "orchestra", "symphony",
    )
    orig_full_norm = _norm_simple(re.sub(r"[()\[\]|]", " ", f"{title} {artist}"))
    lrc_durs = target_lrc_durs or []
    orig_best_diff = min((abs(orig_duration - d) for d in lrc_durs), default=999.0) if (orig_duration > 0 and lrc_durs) else 999.0

    search_queries: list[str] = []
    if clean_a:
        search_queries.append(f'ytsearch6:{clean_t} {clean_a} "Provided to YouTube"')
    search_queries.append(f'ytsearch6:{clean_t} "Provided to YouTube"')
    search_queries.append(f"ytsearch6:{clean_t} topic")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "js_runtimes": get_ytdlp_js_runtimes(),
        "color": {"stderr": "no_color", "stdout": "no_color"},
    }

    best_info = None
    best_score = -999.0

    for sq in search_queries:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                res = ydl.extract_info(sq, download=False)
        except Exception:
            continue

        entries = (res or {}).get("entries") or []
        for entry in entries:
            if not entry:
                continue
            if not _is_official_audio_track(entry):
                continue
            et_raw = entry.get("track") or entry.get("title") or ""
            ea_raw = entry.get("artist") or entry.get("uploader") or ""
            # Kiểm tra bad_words trên CẢ tên bài VÀ tên ca sĩ/kênh để không nhảy nhầm sang bản Lofi / Remix...
            combined_norm = _norm_simple(re.sub(r"[()\[\]|]", " ", f"{et_raw} {ea_raw}"))
            if any(bw in combined_norm and bw not in orig_full_norm for bw in bad_words):
                continue
            et_norm = _norm_simple(et_raw)
            edur = float(entry.get("duration") or 0.0)

            # CHỈ giới hạn chênh lệch 40s với bản gốc khi KHÔNG có thời lượng LRCLIB chuẩn
            if not lrc_durs and orig_duration > 0 and edur > 0 and abs(edur - orig_duration) > 40:
                continue

            # Nếu có thời lượng LRCLIB chuẩn -> CHỈ chấp nhận bản khớp sát <= 2.5s VÀ tốt hơn hẳn bản gốc
            album_best_diff = min((abs(edur - d) for d in lrc_durs), default=999.0) if (edur > 0 and lrc_durs) else 999.0
            if lrc_durs:
                if album_best_diff > 2.5:
                    continue
                if orig_best_diff < 900.0 and not (album_best_diff + 2.0 < orig_best_diff):
                    continue

            score = 50.0
            if nt and et_norm:
                if nt == et_norm:
                    score += 45.0
                elif nt in et_norm or et_norm in nt:
                    score += 25.0
                else:
                    continue
            combined_tokens = set(combined_norm.split())
            ea_norm = _norm_simple(ea_raw)
            if na and ea_norm and (na in ea_norm or ea_norm in na):
                score += 25.0
            elif artist_tokens:
                hits = len(artist_tokens & combined_tokens)
                if hits > 0:
                    score += min(25.0, 10.0 * hits)
            if lrc_durs and album_best_diff <= 2.5:
                score += 30.0 - album_best_diff * 5.0
            elif orig_duration > 0 and edur > 0:
                diff = abs(edur - orig_duration)
                score += max(0.0, 20.0 - diff * 0.5)

            if score > best_score:
                best_score = score
                best_info = entry

        if best_score >= 120.0:
            break

    return best_info if best_score >= 85.0 else None


def download_track(
    item: dict,
    cache_dir: Path,
    progress_cb=None,
    prefer_album_audio: bool = True,
) -> TrackAssets:
    """Tải audio chất lượng cao + ảnh bìa vuông 800x800 vào thư mục cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    query = item.get("query") or item.get("source_url") or item.get("title") or ""
    if not query:
        raise ValueError("Thiếu link hoặc tên bài hát.")

    if progress_cb:
        progress_cb(5, "Đang tìm thông tin bài hát...")

    # Lấy metadata trước để kiểm tra cache
    meta_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "js_runtimes": get_ytdlp_js_runtimes(),
        "color": {"stderr": "no_color", "stdout": "no_color"},
    }
    with yt_dlp.YoutubeDL(meta_opts) as ydl:
        info = ydl.extract_info(query, download=False)

    if info and "entries" in info and info["entries"]:
        info = info["entries"][0]
    if not info:
        raise RuntimeError(f"Không tìm thấy bài hát cho: {query}")

    meta_track = info.get("track") or ""
    meta_artist = info.get("artist") or info.get("creator") or ""
    title, artist = _clean_title_artist(
        info.get("title") or item.get("title") or "",
        info.get("uploader") or info.get("channel") or "",
        meta_track=meta_track,
        meta_artist=meta_artist,
    )
    duration = float(info.get("duration") or 0.0)

    # Tự động chuyển MV, clip sân khấu TV Show hoặc search thường sang bản Album Audio chính chủ
    # (CHỈ KHI người dùng không chủ động chọn cover/remix/lofi VÀ bản gốc lệch thời lượng LRCLIB > 2.5s)
    if prefer_album_audio and not _is_official_audio_track(info):
        raw_t = info.get("title") or item.get("title") or ""
        is_search = query.startswith("ytsearch")
        if not _user_explicitly_wants_variant(raw_t):
            from lyrics_fetcher import get_lrclib_synced_durations

            lrc_durs = get_lrclib_synced_durations(title, artist)
            orig_best_diff = min((abs(duration - d) for d in lrc_durs), default=999.0) if (duration > 0 and lrc_durs) else 999.0
            # Nếu link người dùng dán ĐÃ khớp sẵn thời lượng LRCLIB (<= 2.5s) -> giữ nguyên 100% link gốc!
            if lrc_durs and orig_best_diff <= 2.5 and not is_search:
                if progress_cb:
                    progress_cb(10, f"Link gốc đã khớp sẵn lời chuẩn ({duration:.0f}s) — giữ nguyên bản gốc.")
            elif (lrc_durs and orig_best_diff > 2.5) or _looks_like_mv(raw_t, info) or is_search:
                if progress_cb:
                    progress_cb(8, "Đang tìm bản Album Audio chuẩn để khớp lời...")
                album_info = _find_album_audio_match(title, artist, duration, target_lrc_durs=lrc_durs)
                if album_info and album_info.get("id") and album_info.get("id") != info.get("id"):
                    info = album_info
                    meta_track = info.get("track") or ""
                    meta_artist = info.get("artist") or info.get("creator") or ""
                    title, artist = _clean_title_artist(
                        info.get("title") or title,
                        info.get("uploader") or info.get("channel") or "",
                        meta_track=meta_track,
                        meta_artist=meta_artist,
                    )
                    duration = float(info.get("duration") or duration)
                    if progress_cb:
                        progress_cb(10, f"Đã chuyển sang bản Album Audio chuẩn: {title} - {artist}")

    vid_id = info.get("id") or hashlib.md5(query.encode("utf-8")).hexdigest()[:12]
    track_dir = cache_dir / sanitize_filename(vid_id, max_len=40)
    track_dir.mkdir(parents=True, exist_ok=True)
    source_url = info.get("webpage_url") or item.get("source_url") or ""

    audio_path: Optional[Path] = None
    for ext in (".m4a", ".webm", ".opus", ".mp3", ".ogg"):
        cand = track_dir / f"audio{ext}"
        if cand.exists() and cand.stat().st_size > 10_000:
            audio_path = cand
            break

    if audio_path is None:
        if progress_cb:
            progress_cb(12, f"Đang tải nhạc: {title}...")

        def _hook(d):
            if d.get("status") == "downloading" and progress_cb:
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                done = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = 12 + int(22 * min(1.0, done / total))
                    progress_cb(pct, f"Đang tải nhạc: {title} ({int(100 * done / total)}%)")

        strategies = [
            {
                "format": "bestaudio[ext=webm]/bestaudio/best",
                "js_runtimes": get_ytdlp_js_runtimes(),
                "retries": 3,
                "fragment_retries": 3,
                "nocheckcertificate": True,
            },
            {
                "format": "bestaudio/best",
                "js_runtimes": get_ytdlp_js_runtimes(),
                "extractor_args": {"youtube": {"player_client": ["web", "mweb"]}},
                "retries": 3,
                "fragment_retries": 3,
                "nocheckcertificate": True,
            },
            {
                "format": "best[ext=mp4]/best",
                "js_runtimes": get_ytdlp_js_runtimes(),
                "retries": 3,
                "fragment_retries": 3,
                "nocheckcertificate": True,
            },
        ]

        last_err = None
        for idx, extra in enumerate(strategies, start=1):
            for pf in track_dir.glob("audio*.part"):
                pf.unlink(missing_ok=True)
            for pf in track_dir.glob("audio.*"):
                if pf.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    pf.unlink(missing_ok=True)
            dl_opts = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "outtmpl": str(track_dir / "audio.%(ext)s"),
                "progress_hooks": [_hook],
                "color": {"stderr": "no_color", "stdout": "no_color"},
                **extra,
            }
            try:
                with yt_dlp.YoutubeDL(dl_opts) as ydl:
                    ydl.download([source_url or query])
                for ext in (".m4a", ".webm", ".opus", ".mp3", ".ogg", ".mp4"):
                    cand = track_dir / f"audio{ext}"
                    if cand.exists() and cand.stat().st_size > 10_000:
                        audio_path = cand
                        break
                if audio_path is None:
                    found = [f for f in track_dir.glob("audio.*") if f.suffix.lower() not in (".part", ".ytdl")]
                    if found and found[0].stat().st_size > 10_000:
                        audio_path = found[0]
                if audio_path is not None:
                    break
            except Exception as exc:
                last_err = exc
                if progress_cb and idx < len(strategies):
                    progress_cb(12, f"Đang thử nguồn tải dự phòng ({idx + 1}/{len(strategies)})...")

        if audio_path is None:
            clean_msg = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", str(last_err or "")).strip()
            raise RuntimeError(f"Không tải được file âm thanh cho '{title}': {clean_msg}")

    cover_path = track_dir / "cover.jpg"
    if not (cover_path.exists() and cover_path.stat().st_size > 2000):
        if progress_cb:
            progress_cb(35, "Đang lấy ảnh bìa nét cao...")
        ok_cov = _download_best_thumbnail(info, cover_path)
        if not ok_cov:
            _make_fallback_cover(cover_path, title)

    return TrackAssets(
        track_id=vid_id,
        title=title,
        artist=artist,
        duration_sec=duration,
        audio_path=audio_path,
        cover_path=cover_path,
        source_url=source_url,
    )
