from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

from highlight_cutter import bandpass_vocal, extract_audio_pcm, to_hashtag_slug


@dataclass
class LyricWord:
    start: float
    end: float
    text: str


@dataclass
class LyricLine:
    start: float
    end: float
    text: str
    words: list[LyricWord] = field(default_factory=list)
    has_word_ts: bool = False


_TS_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")
_WORD_TS_RE = re.compile(r"<(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?>\s*([^<\r\n]*)")
_CREDIT_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:作曲|作词|作詞|编曲|編曲|制作人|製作人|混音|母带|母帶|演唱|和声|和聲|录音|錄音|监制|監製|词|詞|曲)\s*[:：]|"
    r"(?:sáng\s*tác|nhạc\s*sĩ|lời\s*việt|trình\s*bày|hòa\s*âm|phối\s*khí|biên\s*tập|thu\s*âm|sản\s*xuất|ca\s*sĩ)\s*[:：]|"
    r"(?:composer|lyricist|producer|arranger|mixed\s*by|mastered\s*by|written\s*by|performed\s*by|vocalist)\s*[:：]|"
    r"[\[\(]\s*(?:instrumental|music|nhạc\s*dạo|giang\s*tấu|intro|outro)\s*[\]\)]|"
    r"[♪♫♬♩\s.\-–—_~*•·…]+$"
    r")",
    flags=re.IGNORECASE,
)


def _is_credit_or_noise_line(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if _CREDIT_LINE_RE.match(t):
        return True
    # Chỉ còn ký tự đặc biệt, không có chữ cái hay số nào
    if not any(ch.isalnum() for ch in t):
        return True
    return False


def _ts_to_sec(mm: str, ss: str, frac: Optional[str]) -> float:
    base = int(mm) * 60 + int(ss)
    if not frac:
        return float(base)
    if len(frac) == 1:
        return base + int(frac) / 10.0
    if len(frac) == 2:
        return base + int(frac) / 100.0
    return base + int(frac[:3]) / 1000.0


def _synthesize_words(line_start: float, line_end: float, text: str) -> list[LyricWord]:
    """Tạo mốc thời gian mượt theo từng từ khi chỉ có LRC theo từng câu."""
    raw_words = [w for w in text.strip().split() if w]
    if not raw_words:
        return []

    dur = max(0.35, line_end - line_start)
    weights = []
    for w in raw_words:
        # Tiếng Việt: mỗi từ = 1 âm tiết = ~1 phách nhạc đều nhau
        # Không chia theo len(w) thuần khiến từ dài chạy chậm gấp 3 từ ngắn
        w_len = len(re.sub(r"[^\w]", "", w))
        if w_len <= 7:
            wt = 1.0 + 0.10 * w_len
        else:
            wt = 1.0 + 0.18 * w_len
        if w.endswith((",", ";", ":")):
            wt += 0.45
        elif w.endswith((".", "?", "!", "…")):
            wt += 0.65
        weights.append(wt)

    total_w = sum(weights)
    words: list[LyricWord] = []
    cur = line_start
    for w, wt in zip(raw_words, weights):
        w_dur = dur * (wt / total_w)
        words.append(LyricWord(start=round(cur, 3), end=round(cur + w_dur, 3), text=w))
        cur += w_dur
    return words


def parse_lrc(lrc_text: str, total_duration: float = 0.0) -> list[LyricLine]:
    """Hỗ trợ cả Enhanced LRC (word-level <mm:ss.xx>) lẫn Standard LRC ([mm:ss.xx])."""
    if not lrc_text:
        return []

    parsed: list[tuple[float, str, list[tuple[float, str]]]] = []
    for raw_line in lrc_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ts_matches = list(_TS_RE.finditer(line))
        if not ts_matches:
            continue

        body = _TS_RE.sub("", line).strip()
        if not body:
            continue
        # Bỏ qua các thẻ metadata kiểu [ti:...], [ar:...] đã lọc sẵn bởi _TS_RE
        # Kiểm tra xem có mốc thời gian từng từ không
        w_matches = list(_WORD_TS_RE.finditer(body))
        if w_matches:
            word_items: list[tuple[float, str]] = []
            for wm in w_matches:
                wt = _ts_to_sec(wm.group(1), wm.group(2), wm.group(3))
                wtxt = wm.group(4).strip()
                if wtxt:
                    word_items.append((wt, wtxt))
            plain = " ".join(x[1] for x in word_items).strip()
            if plain and not _is_credit_or_noise_line(plain):
                for tm in ts_matches:
                    lt = _ts_to_sec(tm.group(1), tm.group(2), tm.group(3))
                    parsed.append((lt, plain, word_items))
        else:
            if not _is_credit_or_noise_line(body):
                for tm in ts_matches:
                    lt = _ts_to_sec(tm.group(1), tm.group(2), tm.group(3))
                    parsed.append((lt, body, []))

    if not parsed:
        return []

    parsed.sort(key=lambda x: x[0])
    # Loại trùng lặp thời gian sát nhau
    dedup: list[tuple[float, str, list[tuple[float, str]]]] = []
    for item in parsed:
        if dedup and abs(item[0] - dedup[-1][0]) < 0.05 and item[1] == dedup[-1][1]:
            continue
        dedup.append(item)

    # Tính tốc độ hát thực tế của chính bài hát (phân vị 40, loại bỏ khoảng nghỉ dạo nhạc)
    spws: list[float] = []
    for i in range(len(dedup) - 1):
        lt_i, txt_i, _ = dedup[i]
        next_lt = dedup[i + 1][0]
        nw_i = max(1, len(txt_i.split()))
        raw_spw = (next_lt - lt_i) / nw_i
        if 0.14 <= raw_spw <= 0.55:
            spws.append(raw_spw)
    if len(spws) >= 4:
        base_spw = float(np.clip(np.percentile(spws, 40), 0.20, 0.38))
    else:
        base_spw = 0.32

    lines: list[LyricLine] = []
    n = len(dedup)
    for i, (lt, text, word_items) in enumerate(dedup):
        n_words = max(1, len(text.split()))
        t_strip = text.strip()
        bracket_mul = 0.85 if (t_strip.startswith("(") and t_strip.endswith(")")) else 1.0
        est_len = max(1.1, n_words * base_spw * bracket_mul + 0.15)

        if i + 1 < n:
            next_start = dedup[i + 1][0]
            avail = max(0.4, next_start - lt - 0.08)
            if avail <= est_len * 1.18:
                line_end = lt + avail
            else:
                # Có khoảng nghỉ cuối câu -> dứt sáng đúng nhịp hát, KHÔNG kéo lề mề qua khoảng nghỉ
                line_end = lt + est_len
        else:
            line_end = min(total_duration, lt + est_len) if total_duration > lt else lt + est_len

        has_word_ts = False
        if word_items:
            has_word_ts = True
            words: list[LyricWord] = []
            for j, (ws, wt) in enumerate(word_items):
                we = word_items[j + 1][0] if j + 1 < len(word_items) else max(ws + 0.35, line_end)
                if we <= ws:
                    we = ws + 0.25
                sub_tokens = wt.split()
                if len(sub_tokens) == 1:
                    words.append(LyricWord(start=ws, end=we, text=sub_tokens[0]))
                else:
                    words.extend(_synthesize_words(ws, we, wt))
            line_end = max(line_end, words[-1].end)
        else:
            words = _synthesize_words(lt, line_end, text)

        lines.append(
            LyricLine(
                start=round(lt, 3),
                end=round(line_end, 3),
                text=text,
                words=words,
                has_word_ts=has_word_ts,
            )
        )

    return lines


def _norm_compare(s: str) -> str:
    s = (s or "").replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\s]+", " ", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def _clean_search_title(title: str) -> str:
    t = re.sub(r"\(.*?\)|\[.*?\]|\|.*$", " ", title or "")
    t = re.sub(r"\b(official|lofi|remix|cover|lyrics?|audio|mv|video|hd|4k)\b", " ", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def _clean_search_artist(artist: str) -> str:
    a = re.split(r"\s*(?:ft\.?|feat\.?|x|,|&|/|cùng với)\s*", artist or "", flags=re.IGNORECASE)[0]
    a = re.sub(r"\s*-\s*Topic$", "", a, flags=re.IGNORECASE)
    return a.strip()


def _score_pair(it_t: str, it_a: str, title: str, artist: str, duration_sec: float, item_dur) -> float:
    score = 0.0
    nt = _norm_compare(_clean_search_title(title))
    na = _norm_compare(_clean_search_artist(artist))

    if nt and it_t:
        if nt == it_t:
            score += 45.0
        elif nt in it_t or it_t in nt:
            score += 28.0
        else:
            nt_words = set(nt.split())
            it_words = set(it_t.split())
            overlap = (len(nt_words & it_words) / len(nt_words)) if nt_words else 0.0
            if overlap < 0.6:
                return -999.0
            score += 25.0 * overlap
    else:
        return -999.0

    if na and it_a:
        if na == it_a:
            score += 30.0
        elif na in it_a or it_a in na:
            score += 20.0

    if duration_sec > 0 and item_dur:
        diff = abs(float(item_dur) - duration_sec)
        if diff <= 3:
            score += 35.0
        elif diff <= 6:
            score += 24.0
        elif diff <= 12:
            score += 10.0
        elif diff > 25:
            score -= 22.0

    return score


def _score_lrclib_candidate(item: dict, title: str, artist: str, duration_sec: float) -> float:
    sl = item.get("syncedLyrics") or ""
    if not sl.strip():
        return -999.0

    it_t = _norm_compare(item.get("trackName") or "")
    it_a = _norm_compare(item.get("artistName") or "")
    item_dur = item.get("duration")

    s_direct = _score_pair(it_t, it_a, title, artist, duration_sec, item_dur)
    s_swapped = _score_pair(it_t, it_a, artist, title, duration_sec, item_dur) if artist else -999.0
    return max(s_direct, s_swapped)


def _fetch_lrclib(title: str, artist: str, duration_sec: float) -> tuple[Optional[str], float]:
    headers = {"User-Agent": "TikTokLyricStudio/1.0"}
    clean_t = _clean_search_title(title) or title
    clean_a = _clean_search_artist(artist)

    # 1. Thử /api/get trực tiếp nếu có duration và artist
    if clean_t and clean_a and duration_sec > 10:
        try:
            r = httpx.get(
                "https://lrclib.net/api/get",
                params={
                    "track_name": clean_t,
                    "artist_name": clean_a,
                    "duration": int(round(duration_sec)),
                },
                headers=headers,
                timeout=8,
            )
            if r.status_code == 200:
                j = r.json()
                sl = (j.get("syncedLyrics") or "").strip()
                if sl:
                    return sl, float(j.get("duration") or 0.0)
        except Exception:
            pass

    # 2. Thử /api/search với nhiều truy vấn gọn dần (không search chỉ mỗi tên ca sĩ để tránh bắt nhầm bài khác)
    queries = []
    if clean_t and clean_a:
        queries.append(f"{clean_t} {clean_a}")
    if clean_t:
        queries.append(clean_t)
    if title and title != clean_t:
        queries.append(title)

    best_lrc: Optional[str] = None
    best_dur = 0.0
    best_score = -999.0
    for q in queries:
        try:
            r = httpx.get(
                "https://lrclib.net/api/search",
                params={"q": q},
                headers=headers,
                timeout=10,
            )
            if r.status_code != 200:
                continue
            items = r.json()
            if not isinstance(items, list):
                continue
            for it in items:
                sc = _score_lrclib_candidate(it, title, artist, duration_sec)
                if sc > best_score:
                    best_score = sc
                    best_lrc = (it.get("syncedLyrics") or "").strip()
                    best_dur = float(it.get("duration") or 0.0)
            if best_score >= 65.0 and best_lrc:
                return best_lrc, best_dur
        except Exception:
            continue

    return (best_lrc, best_dur) if best_score >= 40.0 else (None, 0.0)


def _fetch_syncedlyrics(title: str, artist: str) -> Optional[str]:
    try:
        import syncedlyrics
    except Exception:
        return None

    clean_t = _clean_search_title(title) or title
    clean_a = _clean_search_artist(artist)
    q = f"{clean_t} {clean_a}".strip()
    if not q:
        return None

    for enhanced in (True, False):
        try:
            res = syncedlyrics.search(q, synced_only=True, enhanced=enhanced)
            if res and _TS_RE.search(res):
                return res.strip()
        except Exception:
            continue
    return None


def get_lrclib_synced_durations(title: str, artist: str) -> list[float]:
    """Tra nhanh danh sách thời lượng (giây) của các bản syncedLyrics khớp tên bài trên LRCLIB."""
    headers = {"User-Agent": "TikTokLyricStudio/1.2"}
    clean_t = _clean_search_title(title) or title
    clean_a = _clean_search_artist(artist)
    queries = []
    if clean_t and clean_a:
        queries.append(f"{clean_t} {clean_a}")
    if clean_t:
        queries.append(clean_t)
    if not queries:
        return []

    nt = _norm_compare(clean_t)
    na = _norm_compare(clean_a)
    durs: list[float] = []
    for q in queries:
        try:
            r = httpx.get("https://lrclib.net/api/search", params={"q": q}, headers=headers, timeout=7)
            if r.status_code != 200:
                continue
            items = r.json()
            if not isinstance(items, list):
                continue
            for it in items:
                if not (it.get("syncedLyrics") or "").strip():
                    continue
                d = float(it.get("duration") or 0.0)
                if d <= 10:
                    continue
                it_t = _norm_compare(it.get("trackName") or "")
                it_a = _norm_compare(it.get("artistName") or "")
                match_t = nt and it_t and (nt == it_t or nt in it_t or it_t in nt)
                match_swapped = na and it_t and (na == it_t or na in it_t or it_t in na)
                if match_t or match_swapped:
                    if na and match_t and it_a and q != clean_t and not (na in it_a or it_a in na):
                        continue
                    durs.append(d)
            if durs:
                return durs
        except Exception:
            continue
    return durs


def _fetch_lrclib_plain(title: str, artist: str, duration_sec: float) -> tuple[Optional[str], float]:
    headers = {"User-Agent": "TikTokLyricStudio/1.2"}
    clean_t = _clean_search_title(title) or title
    clean_a = _clean_search_artist(artist)
    queries = []
    if clean_t and clean_a:
        queries.append(f"{clean_t} {clean_a}")
    if clean_t:
        queries.append(clean_t)

    best_plain: Optional[str] = None
    best_dur = 0.0
    best_score = -999.0
    for q in queries:
        try:
            r = httpx.get("https://lrclib.net/api/search", params={"q": q}, headers=headers, timeout=10)
            if r.status_code != 200:
                continue
            items = r.json()
            if not isinstance(items, list):
                continue
            for it in items:
                pl = (it.get("plainLyrics") or "").strip()
                if len([x for x in pl.splitlines() if x.strip()]) < 4:
                    continue
                it_t = _norm_compare(it.get("trackName") or "")
                it_a = _norm_compare(it.get("artistName") or "")
                item_dur = it.get("duration")
                sc = max(
                    _score_pair(it_t, it_a, title, artist, duration_sec, item_dur),
                    _score_pair(it_t, it_a, artist, title, duration_sec, item_dur) if artist else -999.0,
                )
                if sc > best_score:
                    best_score = sc
                    best_plain = pl
                    best_dur = float(item_dur or 0.0)
            if best_score >= 55.0 and best_plain:
                return best_plain, best_dur
        except Exception:
            continue
    return (best_plain, best_dur) if best_score >= 40.0 else (None, 0.0)


def _fetch_syncedlyrics_plain(title: str, artist: str) -> Optional[str]:
    try:
        import syncedlyrics
    except Exception:
        return None
    clean_t = _clean_search_title(title) or title
    clean_a = _clean_search_artist(artist)
    q = f"{clean_t} {clean_a}".strip()
    if not q:
        return None
    try:
        res = syncedlyrics.search(q, synced_only=False)
        if res and len([x for x in res.splitlines() if x.strip()]) >= 4:
            # Bỏ timestamp nếu lỡ trả về LRC
            stripped = _TS_RE.sub("", res).strip()
            return stripped or None
    except Exception:
        return None
    return None


def fetch_synced_lyrics(title: str, artist: str, duration_sec: float = 0.0) -> tuple[list[LyricLine], str, str, float]:
    """
    Trả về (lines, raw_lrc, source_name, matched_duration).
    source_name = 'lrclib' | 'syncedlyrics' | '' nếu không tìm thấy.
    """
    raw, matched_dur = _fetch_lrclib(title, artist, duration_sec)
    if raw:
        lines = parse_lrc(raw, total_duration=duration_sec)
        if len(lines) >= 3:
            return lines, raw, "lrclib", matched_dur

    raw = _fetch_syncedlyrics(title, artist)
    if raw:
        lines = parse_lrc(raw, total_duration=duration_sec)
        if len(lines) >= 3:
            return lines, raw, "syncedlyrics", 0.0

    return [], "", "", 0.0


def fetch_plain_lyrics_only(title: str, artist: str, duration_sec: float = 0.0) -> tuple[str, str, float]:
    """Lấy trực tiếp lời thô (plainLyrics) để chuyển sang AI Forced-Align khi LRC lệch nội dung."""
    plain, plain_dur = _fetch_lrclib_plain(title, artist, duration_sec)
    if plain:
        return plain, "lrclib_plain", plain_dur
    plain = _fetch_syncedlyrics_plain(title, artist)
    if plain:
        return plain, "syncedlyrics_plain", 0.0
    return "", "", 0.0


def fetch_lyrics_any(title: str, artist: str, duration_sec: float = 0.0) -> tuple[list[LyricLine], str, str, float, str]:
    """
    Ưu tiên lấy lời đồng bộ (LRCLIB -> syncedlyrics), nếu không có thì trả về plainLyrics
    để AI Align tự gắn mốc thời gian.
    Trả về (lines, raw_lrc, source_name, matched_duration, plain_lyrics).
    """
    lines, raw, src, matched_dur = fetch_synced_lyrics(title, artist, duration_sec)
    if lines:
        return lines, raw, src, matched_dur, ""

    plain, plain_src, plain_dur = fetch_plain_lyrics_only(title, artist, duration_sec)
    if plain:
        return [], "", plain_src, plain_dur, plain

    return [], "", "", 0.0, ""


def shift_lyrics(lines: list[LyricLine], offset_sec: float) -> list[LyricLine]:
    """Dịch toàn bộ timestamp câu & từ theo offset_sec (giây), giữ nguyên has_word_ts."""
    if abs(offset_sec) < 0.01:
        return lines
    out: list[LyricLine] = []
    for ln in lines:
        ns = max(0.0, ln.start + offset_sec)
        ne = max(ns + 0.25, ln.end + offset_sec)
        words = [
            LyricWord(
                start=round(max(0.0, w.start + offset_sec), 3),
                end=round(max(0.1, w.end + offset_sec), 3),
                text=w.text,
            )
            for w in ln.words
        ]
        out.append(
            LyricLine(
                start=round(ns, 3),
                end=round(ne, 3),
                text=ln.text,
                words=words,
                has_word_ts=ln.has_word_ts,
            )
        )
    return out


def estimate_lyrics_offset(
    lines: list[LyricLine],
    audio_path: Path,
    audio_dur: float,
    lrc_dur: float,
) -> float:
    """
    Fallback ước tính độ lệch bằng cross-correlation dải giọng hát 300-3500Hz
    (chỉ dùng khi tắt AI Align hoặc lỗi fallback).
    """
    if not lines:
        return 0.0

    sr = 16000
    pcm = extract_audio_pcm(audio_path, sr=sr)
    if pcm.size < sr * 10:
        return 0.0

    try:
        vocal = bandpass_vocal(pcm, sr=sr)
    except Exception:
        vocal = pcm

    hop = 1600  # 0.1s
    n = len(vocal) // hop
    if n < 50:
        return 0.0

    v_env = np.sqrt(np.mean(vocal[: n * hop].reshape(n, hop) ** 2, axis=1))
    v_env = (v_env - v_env.mean()) / (v_env.std() + 1e-8)

    l_mask = np.zeros(n, dtype=np.float32)
    for ln in lines:
        a = max(0, min(n, int(ln.start * 10)))
        b = max(0, min(n, int(ln.end * 10)))
        l_mask[a:b] = 1.0
    l_mask = (l_mask - l_mask.mean()) / (l_mask.std() + 1e-8)

    corr_zero = float(np.mean(v_env * l_mask))
    best_lag = 0.0
    best_corr = corr_zero

    max_lag = int(max(45.0, max(0.0, audio_dur - lrc_dur) + 25.0) * 10)
    min_lag = -300
    for lag in range(min_lag, max_lag + 1):
        if lag >= 0:
            if lag >= n - 20:
                break
            c = float(np.mean(v_env[lag:] * l_mask[: n - lag]))
        else:
            if -lag >= n - 20:
                continue
            c = float(np.mean(v_env[: n + lag] * l_mask[-lag:]))
        if c > best_corr:
            best_corr = c
            best_lag = lag / 10.0

    same_dur = lrc_dur > 0 and abs(audio_dur - lrc_dur) <= 2.2
    min_gain = 0.05 if same_dur else 0.035
    min_shift = 0.6 if same_dur else 0.5
    if abs(best_lag) >= min_shift and (best_corr - corr_zero) >= min_gain:
        return round(best_lag, 2)
    return 0.0


def find_lyric_highlights(
    lines: list[LyricLine],
    audio_path: Path,
    duration_sec: float,
    cfg: dict,
) -> list[dict]:
    """
    Chọn 2-3 đoạn điệp khúc 30-45s hay nhất, khớp chuẩn đầu-cuối câu hát.
    Kết hợp: 60% năng lượng giọng hát (300-3500Hz) + 40% tần suất lặp câu (Chorus Repetition).
    """
    min_clip = float(cfg.get("min_clip_sec", 30))
    max_clip = float(cfg.get("max_clip_sec", 45))
    target_clip = float(cfg.get("target_clip_sec", 38))
    clip_count = int(cfg.get("clip_count", 3))
    intro_skip = float(cfg.get("intro_skip_sec", 6))

    if duration_sec <= max_clip:
        preview = " / ".join(ln.text for ln in lines[:3])
        return [{"start": 0.0, "end": round(duration_sec, 2), "score": 1.0, "preview_lyrics": preview}]

    if not lines:
        s = max(0.0, (duration_sec - target_clip) / 2.0)
        return [{"start": round(s, 2), "end": round(min(duration_sec, s + target_clip), 2), "score": 0.5, "preview_lyrics": ""}]

    # Tính năng lượng dải giọng hát cho từng câu
    sr = 16000
    pcm = extract_audio_pcm(audio_path, sr=sr)
    vocal_rms_by_line = np.zeros(len(lines), dtype=np.float32)

    if pcm.size > sr * 2:
        try:
            vocal = bandpass_vocal(pcm, sr=sr)
        except Exception:
            vocal = pcm
        for i, ln in enumerate(lines):
            a = max(0, min(len(vocal) - 1, int(ln.start * sr)))
            b = max(a + 1, min(len(vocal), int(ln.end * sr)))
            seg = vocal[a:b]
            vocal_rms_by_line[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    # Chuẩn hóa vocal score [0, 1]
    if vocal_rms_by_line.max() - vocal_rms_by_line.min() > 1e-8:
        p10 = float(np.percentile(vocal_rms_by_line, 10))
        p95 = float(np.percentile(vocal_rms_by_line, 95))
        vocal_norm = np.clip((vocal_rms_by_line - p10) / max(1e-8, p95 - p10), 0.0, 1.0)
    else:
        vocal_norm = np.full(len(lines), 0.5, dtype=np.float32)

    # Điểm lặp lại câu (Chorus Repetition Score)
    norm_texts = [to_hashtag_slug(ln.text) for ln in lines]
    counts = Counter(t for t in norm_texts if len(t) >= 8)
    max_rep = max(counts.values()) if counts else 1
    rep_scores = np.array(
        [
            (counts[t] - 1) / max(1, max_rep - 1) if (t and counts.get(t, 0) >= 2) else 0.0
            for t in norm_texts
        ],
        dtype=np.float32,
    )

    line_scores = 0.60 * vocal_norm + 0.40 * rep_scores

    # Quét mọi đoạn liên tiếp [i..j] có độ dài nằm trong [min_clip, max_clip]
    candidates: list[tuple[float, float, float, int, int]] = []
    n = len(lines)
    for i in range(n):
        if lines[i].start < intro_skip and duration_sec > max_clip + 20:
            continue
        start_t = max(0.0, lines[i].start - 0.45)
        for j in range(i, n):
            end_t = min(duration_sec, lines[j].end + 0.75)
            dur = end_t - start_t
            if dur < min_clip:
                continue
            if dur > max_clip:
                break
            avg_sc = float(np.mean(line_scores[i : j + 1]))
            # Thưởng nhẹ nếu độ dài gần target_clip (38s) và câu hát dày đều
            len_bonus = 0.08 * (1.0 - abs(dur - target_clip) / max(1.0, max_clip - min_clip))
            density = (j - i + 1) / max(1.0, dur)
            dens_bonus = 0.06 * min(1.0, density / 0.35)
            total = avg_sc + len_bonus + dens_bonus
            candidates.append((total, start_t, end_t, i, j))

    # Nếu không có đoạn nào khớp chính xác [min_clip, max_clip], nới lỏng biên độ
    if not candidates:
        for i in range(n):
            start_t = max(0.0, lines[i].start - 0.4)
            end_t = min(duration_sec, start_t + target_clip)
            if end_t - start_t >= min(20.0, duration_sec * 0.6):
                j = i
                while j + 1 < n and lines[j + 1].end <= end_t:
                    j += 1
                avg_sc = float(np.mean(line_scores[i : j + 1]))
                candidates.append((avg_sc, start_t, end_t, i, j))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: list[dict] = []
    min_gap = 6.0

    for sc, s_t, e_t, i, j in candidates:
        if len(selected) >= clip_count:
            break
        overlaps = False
        for ex in selected:
            if not (e_t + min_gap <= ex["start"] or s_t >= ex["end"] + min_gap):
                overlaps = True
                break
        if overlaps:
            continue
        preview_lines = [ln.text for ln in lines[i : min(j + 1, i + 3)]]
        selected.append(
            {
                "start": round(s_t, 2),
                "end": round(e_t, 2),
                "score": round(float(sc), 3),
                "preview_lyrics": " / ".join(preview_lines),
            }
        )

    selected.sort(key=lambda x: x["score"], reverse=True)
    return selected
