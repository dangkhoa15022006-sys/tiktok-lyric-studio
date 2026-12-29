from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app_paths import get_models_dir
from highlight_cutter import bandpass_vocal, extract_audio_pcm
from lyrics_fetcher import LyricLine, LyricWord

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL = None
_MODEL_NAME = "small"

_SECTION_TAG_RE = re.compile(
    r"^\s*[\[\(]\s*(?:verse|chorus|pre-?chorus|post-?chorus|bridge|intro|outro|hook|rap|refrain|part|drop|solo|interlude|instrumental|music|điệp khúc|lời|mở đầu|kết)\b[^\]\)]*[\]\)]\s*$",
    flags=re.IGNORECASE,
)
_REPEAT_MARKER_RE = re.compile(r"\(\s*x\d+\s*\)", flags=re.IGNORECASE)

_VI_DIACRITICS = set(
    "ăâđêôơưàáạảãầấậẩẫằắặẳẵèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ"
    "ĂÂĐÊÔƠƯÀÁẠẢÃẦẤẬẨẪẰẮẶẲẴÈÉẸẺẼỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕỒỐỘỔỖỜỚỢỞỠÙÚỤỦŨỪỨỰỬỮỲÝỴỶỸ"
)
_EN_STOPWORDS = {
    "the", "you", "and", "love", "with", "that", "this", "your",
    "don't", "can't", "when", "what", "from", "have", "will", "like", "know", "just",
}
_HALLUCINATION_PHRASES = (
    "subscribe", "đăng ký kênh", "ghiền mì gõ", "cảm ơn các bạn đã xem",
    "cảm ơn đã theo dõi", "hãy like", "amara.org", "subtitles by", "hãy đăng ký",
)


def _norm_tok(text: str) -> str:
    s = (text or "").replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-zA-Z0-9]+", "", s).lower()
    return s


def _detect_lyrics_language(text: str) -> Optional[str]:
    """Nhận diện ngôn ngữ từ văn bản lời bài hát để chặn Whisper nhận nhầm khi intro dài."""
    if not text:
        return None
    vi_count = sum(1 for ch in text if ch in _VI_DIACRITICS)
    if vi_count >= 3:
        return "vi"
    ko_count = sum(1 for ch in text if "\uac00" <= ch <= "\ud7af")
    if ko_count >= 5:
        return "ko"
    ja_count = sum(1 for ch in text if "\u3040" <= ch <= "\u30ff")
    if ja_count >= 5:
        return "ja"
    zh_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if zh_count >= 8:
        return "zh"
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if len(tokens) >= 6:
        en_hits = sum(1 for tok in tokens if tok in _EN_STOPWORDS)
        if en_hits >= 2:
            return "en"
    return None


def _tok_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) >= 3 and len(b) >= 3:
        r = SequenceMatcher(None, a, b).ratio()
        return r if r >= 0.72 else 0.0
    return 0.0


def _syllable_weight(w: str) -> float:
    w_len = len(re.sub(r"[^\w]", "", w or ""))
    if w_len <= 7:
        wt = 1.0 + 0.10 * w_len
    else:
        wt = 1.0 + 0.18 * w_len
    if (w or "").endswith((",", ";", ":")):
        wt += 0.45
    elif (w or "").endswith((".", "?", "!", "…")):
        wt += 0.65
    return wt


def _model_is_cached() -> bool:
    models_dir = get_models_dir()
    if not models_dir.exists():
        return False
    return any(models_dir.rglob("model.bin"))


def _get_whisper_model(progress_cb: Optional[Callable[[str], None]] = None):
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    with _MODEL_LOCK:
        if _WHISPER_MODEL is not None:
            return _WHISPER_MODEL
        import sys
        import types
        if getattr(sys, "frozen", False) and "av" not in sys.modules:
            sys.modules["av"] = types.ModuleType("av")
        from faster_whisper import WhisperModel

        models_dir = get_models_dir()
        if not _model_is_cached() and progress_cb:
            progress_cb("Đang tải model AI căn khớp lời lần đầu (~244 MB)...")
        elif progress_cb:
            progress_cb("Đang khởi động AI căn khớp lời...")

        threads = min(8, max(2, os.cpu_count() or 4))
        _WHISPER_MODEL = WhisperModel(
            _MODEL_NAME,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            download_root=str(models_dir),
        )
        return _WHISPER_MODEL


def _filter_asr_hallucinations(words: list[dict]) -> list[dict]:
    """Loại bỏ chuỗi lặp ảo giác (>=4 từ/bigram liên tiếp giống hệt nhau)."""
    if len(words) < 6:
        return words
    toks = [_norm_tok(w.get("w", "")) for w in words]
    drop = [False] * len(words)

    # 1. Lặp đơn từ >= 4 lần
    run = 1
    for i in range(1, len(toks)):
        if toks[i] and toks[i] == toks[i - 1]:
            run += 1
        else:
            if run >= 4:
                for k in range(i - run, i):
                    drop[k] = True
            run = 1
    if run >= 4:
        for k in range(len(toks) - run, len(toks)):
            drop[k] = True

    # 2. Lặp bigram >= 4 lần (ví dụ: "Tình uo Tình uo Tình uo Tình uo")
    i = 0
    while i + 7 < len(toks):
        b = (toks[i], toks[i + 1])
        if b[0] and b[1]:
            reps = 1
            j = i + 2
            while j + 1 < len(toks) and (toks[j], toks[j + 1]) == b:
                reps += 1
                j += 2
            if reps >= 4:
                for k in range(i, j):
                    drop[k] = True
                i = j
                continue
        i += 1

    return [w for w, d in zip(words, drop) if not d]


def transcribe_audio_words(
    audio_path: Path,
    prompt_hint: str = "",
    audio_dur: float = 0.0,
    language: Optional[str] = None,
    beam_size: int = 2,
    progress_cb: Optional[Callable[[str], None]] = None,
    pcm: Optional[np.ndarray] = None,
) -> list[dict]:
    """Trích xuất danh sách từ + mốc thời gian từ giọng hát thật (cache v2 tách theo ngôn ngữ)."""
    st = audio_path.stat()
    prompt_clean = " ".join((prompt_hint or "").split()[:90])
    lang_key = language or "auto"
    key_raw = f"v2|{_MODEL_NAME}|{lang_key}|b{beam_size}|{st.st_size}|{int(st.st_mtime)}|{prompt_clean}"
    key_hash = hashlib.md5(key_raw.encode("utf-8")).hexdigest()[:10]
    cache_file = audio_path.parent / f"asr_v2_{_MODEL_NAME}_{lang_key}_b{beam_size}_{key_hash}.json"

    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass

    model = _get_whisper_model(progress_cb=progress_cb)
    if progress_cb:
        progress_cb("AI đang dò vị trí giọng hát...")

    if pcm is None:
        pcm = extract_audio_pcm(audio_path, sr=16000)
    if pcm.size < 16000 * 3:
        return []

    dur = audio_dur if audio_dur > 0 else (pcm.size / 16000.0)
    segments, _info = model.transcribe(
        pcm,
        language=language,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        beam_size=beam_size,
        no_speech_threshold=0.95,
        log_prob_threshold=None,
        compression_ratio_threshold=2.6,
        initial_prompt=prompt_clean or None,
    )

    words: list[dict] = []
    last_pct = -15
    for seg in segments:
        seg_text_low = (seg.text or "").strip().lower()
        if seg_text_low and any(bad in seg_text_low for bad in _HALLUCINATION_PHRASES):
            continue
        if progress_cb and dur > 1.0:
            pct = min(99, int(100 * seg.end / dur))
            if pct >= last_pct + 20:
                last_pct = pct
                progress_cb(f"AI đang dò vị trí giọng hát ({pct}%)...")
        for w in (seg.words or []):
            wt = (w.word or "").strip()
            if not wt:
                continue
            ws = max(0.0, float(w.start))
            we = max(ws + 0.04, min(ws + 2.5, float(w.end)))
            parts = wt.split()
            if len(parts) == 1:
                words.append({"s": round(ws, 3), "e": round(we, 3), "w": wt, "p": round(float(w.probability), 3)})
            else:
                step = (we - ws) / len(parts)
                for idx, part in enumerate(parts):
                    words.append({
                        "s": round(ws + idx * step, 3),
                        "e": round(ws + (idx + 1) * step, 3),
                        "w": part,
                        "p": round(float(w.probability), 3),
                    })

    words = _filter_asr_hallucinations(words)
    if words:
        try:
            cache_file.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return words


def _weighted_median(items: list[tuple[float, float]]) -> float:
    if not items:
        return 0.0
    items_sorted = sorted(items, key=lambda x: x[0])
    total_w = sum(w for _, w in items_sorted)
    acc = 0.0
    for val, w in items_sorted:
        acc += w
        if acc >= total_w * 0.5:
            return val
    return items_sorted[-1][0]


def _estimate_global_offset_ransac(
    lines: list[LyricLine],
    asr_words: list[dict],
    audio_dur: float,
    lrc_dur: float,
) -> tuple[float, float, int]:
    """Tầng 1A: Bỏ phiếu RANSAC theo bigram & unigram hiếm trong [-60s, +120s]."""
    lrc_flat: list[tuple[float, str, int]] = []
    for li, ln in enumerate(lines):
        for w in ln.words:
            nt = _norm_tok(w.text)
            if nt:
                lrc_flat.append((w.start, nt, li))

    asr_flat: list[tuple[float, str, float]] = []
    for aw in asr_words:
        nt = _norm_tok(aw["w"])
        if nt:
            asr_flat.append((float(aw["s"]), nt, max(0.3, float(aw.get("p", 0.5)))))

    if len(lrc_flat) < 6 or len(asr_flat) < 6:
        return 0.0, 0.0, 0

    uni_counts = Counter(tok for _, tok, _ in lrc_flat)
    lrc_uni_idx: dict[str, list[tuple[float, int]]] = {}
    for t, tok, li in lrc_flat:
        if len(tok) >= 2 and uni_counts[tok] <= 8:
            lrc_uni_idx.setdefault(tok, []).append((t, li))

    lrc_bi_idx: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for i in range(len(lrc_flat) - 1):
        t1, tok1, li1 = lrc_flat[i]
        t2, tok2, li2 = lrc_flat[i + 1]
        if li1 == li2 or (t2 - t1 <= 2.5):
            lrc_bi_idx.setdefault((tok1, tok2), []).append((t1, li1))

    votes: list[tuple[float, float, int]] = []
    min_off, max_off = -60.0, 120.0

    for j in range(len(asr_flat)):
        ta, toka, prob = asr_flat[j]
        if j + 1 < len(asr_flat):
            ta2, toka2, prob2 = asr_flat[j + 1]
            if ta2 - ta <= 2.0:
                cands = lrc_bi_idx.get((toka, toka2))
                if cands and len(cands) <= 12:
                    w = 4.0 * (0.5 + 0.5 * min(prob, prob2))
                    for tl, li in cands:
                        d = ta - tl
                        if min_off <= d <= max_off:
                            votes.append((d, w, li))

        cands_u = lrc_uni_idx.get(toka)
        if cands_u:
            w = 1.0 * (0.5 + 0.5 * prob)
            for tl, li in cands_u:
                d = ta - tl
                if min_off <= d <= max_off:
                    votes.append((d, w, li))

    if not votes:
        return 0.0, 0.0, 0

    votes.sort(key=lambda x: x[0])
    best_weight = 0.0
    best_center = 0.0
    lo_ptr = 0
    hi_ptr = 0
    n_v = len(votes)
    d_vals = [v[0] for v in votes]
    cur_center = d_vals[0]
    end_center = d_vals[-1]
    while cur_center <= end_center:
        w_lo = cur_center - 0.75
        w_hi = cur_center + 0.75
        while lo_ptr < n_v and d_vals[lo_ptr] < w_lo:
            lo_ptr += 1
        while hi_ptr < n_v and d_vals[hi_ptr] <= w_hi:
            hi_ptr += 1
        if hi_ptr > lo_ptr:
            tot_w = sum(votes[k][1] for k in range(lo_ptr, hi_ptr))
            if tot_w > best_weight:
                best_weight = tot_w
                best_center = cur_center
        cur_center += 0.25

    inliers = [(d, w, li) for d, w, li in votes if abs(d - best_center) <= 0.70]
    if not inliers:
        return 0.0, 0.0, 0

    offset = _weighted_median([(d, w) for d, w, _ in inliers])
    matched_lines = len({li for _, _, li in inliers})

    if lrc_dur > 0 and abs(audio_dur - lrc_dur) <= 2.5 and abs(offset) > 8.0:
        if matched_lines < max(6, int(0.35 * len(lines))):
            return 0.0, 0.0, 0

    if best_weight < 10.0 or matched_lines < 4:
        return 0.0, best_weight, matched_lines
    return round(offset, 3), round(best_weight, 2), matched_lines


def _estimate_piecewise_offsets(
    lines: list[LyricLine],
    asr_words: list[dict],
    audio_dur: float,
    lrc_dur: float,
    global_off: float,
) -> list[float]:
    """Tầng 1B: Tính độ lệch theo cụm 12 câu khi lrc_dur <= 0 hoặc |audio_dur - lrc_dur| > 2.5s."""
    n_lines = len(lines)
    if n_lines == 0:
        return []
    if lrc_dur > 0 and abs(audio_dur - lrc_dur) <= 2.5:
        return [global_off] * n_lines

    chunk_size = 12
    line_offs = [global_off] * n_lines
    cur_off = global_off
    min_asr_t = 0.0
    max_delta_up = max(45.0, abs(audio_dur - lrc_dur) + 25.0) if lrc_dur > 0 else 60.0

    for c_start in range(0, n_lines, chunk_size):
        c_end = min(n_lines, c_start + chunk_size)
        chunk_lines = lines[c_start:c_end]

        lrc_flat: list[tuple[float, str, int]] = []
        for rel_i, ln in enumerate(chunk_lines):
            for w in ln.words:
                nt = _norm_tok(w.text)
                if nt:
                    lrc_flat.append((w.start, nt, rel_i))

        asr_flat: list[tuple[float, str, float]] = []
        for aw in asr_words:
            ws = float(aw["s"])
            if ws < min_asr_t - 2.0:
                continue
            nt = _norm_tok(aw["w"])
            if nt:
                asr_flat.append((ws, nt, max(0.3, float(aw.get("p", 0.5)))))

        chunk_off = cur_off
        if len(lrc_flat) >= 4 and len(asr_flat) >= 4:
            uni_counts = Counter(tok for _, tok, _ in lrc_flat)
            lrc_uni_idx: dict[str, list[tuple[float, int]]] = {}
            for t, tok, li in lrc_flat:
                if len(tok) >= 2 and uni_counts[tok] <= 6:
                    lrc_uni_idx.setdefault(tok, []).append((t, li))

            lrc_bi_idx: dict[tuple[str, str], list[tuple[float, int]]] = {}
            for i in range(len(lrc_flat) - 1):
                t1, tok1, li1 = lrc_flat[i]
                t2, tok2, li2 = lrc_flat[i + 1]
                if li1 == li2 or (t2 - t1 <= 2.5):
                    lrc_bi_idx.setdefault((tok1, tok2), []).append((t1, li1))

            min_off = cur_off - 12.0
            max_off = cur_off + max_delta_up
            votes: list[tuple[float, float, int]] = []
            for j in range(len(asr_flat)):
                ta, toka, prob = asr_flat[j]
                if j + 1 < len(asr_flat):
                    ta2, toka2, prob2 = asr_flat[j + 1]
                    if ta2 - ta <= 2.0:
                        cands = lrc_bi_idx.get((toka, toka2))
                        if cands and len(cands) <= 10:
                            w = 4.0 * (0.5 + 0.5 * min(prob, prob2))
                            for tl, li in cands:
                                d = ta - tl
                                if min_off <= d <= max_off:
                                    votes.append((d, w, li))
                cands_u = lrc_uni_idx.get(toka)
                if cands_u:
                    w = 1.0 * (0.5 + 0.5 * prob)
                    for tl, li in cands_u:
                        d = ta - tl
                        if min_off <= d <= max_off:
                            votes.append((d, w, li))

            if votes:
                votes.sort(key=lambda x: x[0])
                d_vals = [v[0] for v in votes]
                best_weight = 0.0
                best_center = cur_off
                lo_ptr = 0
                hi_ptr = 0
                n_v = len(votes)
                cur_center = d_vals[0]
                end_center = d_vals[-1]
                while cur_center <= end_center:
                    w_lo = cur_center - 0.75
                    w_hi = cur_center + 0.75
                    while lo_ptr < n_v and d_vals[lo_ptr] < w_lo:
                        lo_ptr += 1
                    while hi_ptr < n_v and d_vals[hi_ptr] <= w_hi:
                        hi_ptr += 1
                    if hi_ptr > lo_ptr:
                        tot_w = sum(votes[k][1] for k in range(lo_ptr, hi_ptr))
                        if tot_w > best_weight:
                            best_weight = tot_w
                            best_center = cur_center
                    cur_center += 0.25

                inliers = [(d, w, li) for d, w, li in votes if abs(d - best_center) <= 0.70]
                matched_lines = len({li for _, _, li in inliers})
                if inliers and best_weight >= 8.0 and matched_lines >= 3:
                    chunk_off = round(_weighted_median([(d, w) for d, w, _ in inliers]), 3)
                    cur_off = chunk_off

        for li in range(c_start, c_end):
            line_offs[li] = chunk_off
        min_asr_t = max(min_asr_t, lines[c_end - 1].start + cur_off - 4.0)

    return line_offs


def _bounded_monotonic_dp(
    lrc_tokens: list[tuple[float, str]],
    asr_tokens: list[tuple[float, float, str]],
    window_sec: float,
) -> dict[int, int]:
    n_l = len(lrc_tokens)
    n_a = len(asr_tokens)
    if n_l == 0 or n_a == 0:
        return {}

    cands_by_i: list[list[tuple[int, float]]] = []
    ptr_lo = 0
    for i in range(n_l):
        tl, nl = lrc_tokens[i]
        if not nl:
            cands_by_i.append([])
            continue
        while ptr_lo < n_a and asr_tokens[ptr_lo][0] < tl - window_sec:
            ptr_lo += 1
        row: list[tuple[int, float]] = []
        p = ptr_lo
        while p < n_a and asr_tokens[p][0] <= tl + window_sec:
            ta, _te, na = asr_tokens[p]
            sim = _tok_sim(nl, na)
            if sim > 0.0:
                time_pen = 0.06 * abs(ta - tl)
                row.append((p, 2.2 * sim - time_pen))
            p += 1
        cands_by_i.append(row)

    best_nodes: list[tuple[int, int, float, int]] = []
    best_score_at_j = [0.0] * (n_a + 1)
    best_node_at_j = [-1] * (n_a + 1)

    for i in range(n_l):
        row = cands_by_i[i]
        if not row:
            continue
        updates: list[tuple[int, float, int]] = []
        for j, gain in row:
            if gain <= 0.15:
                continue
            prev_s = best_score_at_j[j]
            prev_node = best_node_at_j[j]
            new_s = prev_s + gain
            node_idx = len(best_nodes)
            best_nodes.append((i, j, new_s, prev_node))
            updates.append((j, new_s, node_idx))
        for j, new_s, node_idx in updates:
            target = j + 1
            while target <= n_a and new_s > best_score_at_j[target]:
                best_score_at_j[target] = new_s
                best_node_at_j[target] = node_idx
                target += 1

    if not best_nodes:
        return {}

    anchors: dict[int, int] = {}
    cur = best_node_at_j[n_a]
    while cur >= 0:
        i, j, _sc, prev = best_nodes[cur]
        anchors[i] = j
        cur = prev
    return anchors


def _global_monotonic_dp_plain(
    lrc_tokens: list[str],
    asr_tokens: list[tuple[float, float, str]],
) -> dict[int, int]:
    n_l = len(lrc_tokens)
    n_a = len(asr_tokens)
    if n_l == 0 or n_a == 0:
        return {}

    inv_a: dict[str, list[int]] = {}
    for j, (_s, _e, tok) in enumerate(asr_tokens):
        if tok:
            inv_a.setdefault(tok, []).append(j)

    best_nodes: list[tuple[int, int, float, int]] = []
    best_score_at_j = [0.0] * (n_a + 1)
    best_node_at_j = [-1] * (n_a + 1)
    ratio = n_a / float(max(1, n_l))

    for i in range(n_l):
        tok = lrc_tokens[i]
        if not tok:
            continue
        exact_js = inv_a.get(tok) or []
        if len(exact_js) > 35:
            exp_j = i * ratio
            exact_js = [j for j in exact_js if abs(j - exp_j) <= max(40.0, n_a * 0.28)]
        if not exact_js:
            continue

        updates: list[tuple[int, float, int]] = []
        for j in exact_js:
            prev_s = best_score_at_j[j]
            prev_node = best_node_at_j[j]
            gain = 2.0
            if prev_node >= 0:
                pi, pj, _, _ = best_nodes[prev_node]
                di = i - pi
                dj = j - pj
                if di == 1 and dj == 1:
                    gain += 1.6
                elif di <= 3 and dj <= 4:
                    gain += 0.5
                elif abs(di - dj) > 35:
                    gain -= 0.4
            new_s = prev_s + gain
            if new_s > prev_s:
                node_idx = len(best_nodes)
                best_nodes.append((i, j, new_s, prev_node))
                updates.append((j, new_s, node_idx))

        for j, new_s, node_idx in updates:
            target = j + 1
            while target <= n_a and new_s > best_score_at_j[target]:
                best_score_at_j[target] = new_s
                best_node_at_j[target] = node_idx
                target += 1

    if not best_nodes:
        return {}

    anchors: dict[int, int] = {}
    cur = best_node_at_j[n_a]
    while cur >= 0:
        i, j, _sc, prev = best_nodes[cur]
        anchors[i] = j
        cur = prev
    return anchors


def _filter_spike_anchors(
    anchors: dict[int, int],
    lrc_times: list[float],
    asr_words: list[dict],
    max_dev: float = 1.8,
) -> dict[int, int]:
    if len(anchors) < 3:
        return anchors
    keys = sorted(anchors.keys())
    keep: dict[int, int] = {}
    for k_idx, i in enumerate(keys):
        if k_idx == 0 or k_idx == len(keys) - 1:
            keep[i] = anchors[i]
            continue
        pi = keys[k_idx - 1]
        ni = keys[k_idx + 1]
        tp = float(asr_words[anchors[pi]]["s"])
        tc = float(asr_words[anchors[i]]["s"])
        tn = float(asr_words[anchors[ni]]["s"])
        lp, lc, ln = lrc_times[pi], lrc_times[i], lrc_times[ni]
        if ln - lp > 0.05:
            frac = (lc - lp) / (ln - lp)
            pred = tp + (tn - tp) * frac
            dp = tp - lp
            dn = tn - ln
            if abs(dn - dp) <= 0.8 and abs(tc - pred) > max_dev:
                continue
        keep[i] = anchors[i]
    return keep


def _interpolate_words_in_span(
    words_text: list[str],
    t_start: float,
    t_end: float,
) -> list[LyricWord]:
    if not words_text:
        return []
    weights = [_syllable_weight(w) for w in words_text]
    tot = sum(weights) or 1.0
    span = max(0.08 * len(words_text), t_end - t_start)
    out: list[LyricWord] = []
    cur = t_start
    for w, wt in zip(words_text, weights):
        wd = span * (wt / tot)
        out.append(LyricWord(start=round(cur, 3), end=round(cur + wd, 3), text=w))
        cur += wd
    return out


def _map_alignment_to_words(
    win_lines: list[LyricLine],
    aligned_tokens: list[dict],
    win_start_s: float,
) -> dict[tuple[int, int], tuple[float, float, float]]:
    """
    Ánh xạ an toàn danh sách token của Whisper find_alignment về (rel_line_idx, word_idx).
    Xử lý tốt dấu câu tách lẻ ("," ")"), từ ghép/tách dấu nháy ("It's" -> "It" + "'s").
    Trả về dict[(rel_li, wi)] = (abs_start, abs_end, prob).
    """
    # Chỉ giữ các token có chứa ký tự chữ/số
    a_items: list[tuple[str, float, float, float]] = []
    for tok in aligned_tokens:
        nt = _norm_tok(tok.get("word", ""))
        if not nt:
            continue
        ts = win_start_s + max(0.0, float(tok.get("start", 0.0)))
        te = win_start_s + max(0.0, float(tok.get("end", 0.0)))
        pr = float(tok.get("probability", 0.0))
        a_items.append((nt, ts, max(ts, te), pr))

    # Flatten expected words
    exp_items: list[tuple[int, int, str]] = []
    for rli, ln in enumerate(win_lines):
        for wi, w in enumerate(ln.words):
            exp_items.append((rli, wi, _norm_tok(w.text)))

    mapped: dict[tuple[int, int], tuple[float, float, float]] = {}
    ai = 0
    n_a = len(a_items)
    for rli, wi, en in exp_items:
        if not en:
            continue
        if ai >= n_a:
            break
        an, ts, te, pr = a_items[ai]
        if an == en:
            mapped[(rli, wi)] = (ts, te, pr)
            ai += 1
            continue
        # Ghép nhiều token Whisper liên tiếp (ví dụ: "It's" = "it" + "s", hoặc "24h" = "24" + "h")
        if en.startswith(an) and len(an) < len(en):
            comb = an
            end_t = te
            probs = [pr]
            k = ai + 1
            matched_multi = False
            while k < min(n_a, ai + 5):
                kn, _kts, kte, kpr = a_items[k]
                comb += kn
                end_t = max(end_t, kte)
                probs.append(kpr)
                k += 1
                if comb == en:
                    mapped[(rli, wi)] = (ts, end_t, float(np.mean(probs)))
                    ai = k
                    matched_multi = True
                    break
                if not en.startswith(comb):
                    break
            if matched_multi:
                continue
        # Tìm gần phía trước (lookahead <= 3) để tránh lệch +1 chỉ số cả câu
        found_k = -1
        for k in range(ai, min(n_a, ai + 4)):
            kn = a_items[k][0]
            if kn == en or (len(en) >= 3 and len(kn) >= 3 and _tok_sim(en, kn) >= 0.80):
                found_k = k
                break
        if found_k >= 0:
            _kn, kts, kte, kpr = a_items[found_k]
            mapped[(rli, wi)] = (kts, kte, kpr)
            ai = found_k + 1
        elif ai < n_a:
            # Gán token hiện tại làm mốc ước lượng nếu khớp yếu (giữ đơn điệu)
            mapped[(rli, wi)] = (ts, te, pr * 0.6)
            ai += 1
    return mapped


def _forced_align_lines(
    lines: list[LyricLine],
    pcm: np.ndarray,
    audio_dur: float,
    language: Optional[str],
    is_plain: bool = False,
    lrc_dur: float = 0.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], list[list[float]], int, int]:
    """
    Tầng 2: Căn khớp cưỡng bức từng chữ bằng WhisperModel.find_alignment() (cross-attention DTW).
    Gom cửa sổ trượt <= 27.5s có 1 câu đệm trước + 1 câu đệm sau để chống dính mép.
    Trả về (lines_out, word_probs_by_line, accepted_words, total_words).
    """
    from faster_whisper.tokenizer import Tokenizer

    model = _get_whisper_model(progress_cb=progress_cb)
    tok_lang = language or "vi"
    tok = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=tok_lang)
    sr = 16000
    n_lines = len(lines)

    out_lines: list[LyricLine] = [
        LyricLine(
            start=ln.start,
            end=ln.end,
            text=ln.text,
            words=[LyricWord(start=w.start, end=w.end, text=w.text) for w in ln.words],
            has_word_ts=ln.has_word_ts,
        )
        for ln in lines
    ]
    probs_by_line: list[list[float]] = [[0.5] * len(ln.words) for ln in lines]

    # Tạo các batch target sao cho khi thêm 1 câu đệm trước/sau + pad 1.5s hai đầu vẫn <= 22.0s & <= 160 tokens
    line_tok_lens = [max(1, len(tok.encode(ln.text))) for ln in lines]
    max_win_dur = 22.0
    max_win_toks = 160
    pad_s = 1.5
    ctx_gap = 6.0

    batches: list[tuple[int, int]] = []  # [t0, t1_excl)
    idx = 0
    while idx < n_lines:
        t0 = idx
        t1 = idx + 1
        while t1 < n_lines:
            c0 = (t0 - 1) if (t0 > 0 and lines[t0].start - lines[t0 - 1].end <= ctx_gap) else t0
            c1 = (t1 + 1) if (t1 < n_lines - 1 and lines[t1 + 1].start - lines[t1].end <= ctx_gap) else (t1 + 1)
            est_dur = (lines[c1 - 1].end + pad_s) - max(0.0, lines[c0].start - pad_s)
            est_toks = sum(line_tok_lens[c0:c1])
            gap_here = lines[t1].start - lines[t1 - 1].end
            if est_dur > max_win_dur or est_toks > max_win_toks or gap_here > 10.0:
                break
            t1 += 1
        batches.append((t0, t1))
        idx = t1

    accepted_words = 0
    total_words = sum(len(ln.words) for ln in lines)
    max_line_drift = 5.0 if (is_plain or lrc_dur <= 0) else 3.8
    last_pct = -15

    for b_idx, (t0, t1) in enumerate(batches):
        if progress_cb:
            pct = int(round(100.0 * b_idx / max(1, len(batches))))
            if pct >= last_pct + 15:
                last_pct = pct
                progress_cb(f"AI đang căn khớp từng chữ ({pct}%)...")

        # Thêm 1 câu đệm trước & sau nếu gần (loại bỏ lỗi DTW dính đầu/cuối cửa sổ)
        c0 = (t0 - 1) if (t0 > 0 and lines[t0].start - lines[t0 - 1].end <= ctx_gap) else t0
        c1 = (t1 + 1) if (t1 < n_lines and lines[t1].start - lines[t1 - 1].end <= ctx_gap) else t1

        def _compute_win_bounds(cc0: int, cc1: int) -> tuple[float, float]:
            ws = max(0.0, lines[cc0].start - pad_s)
            we = min(audio_dur if audio_dur > 0 else lines[cc1 - 1].end + pad_s + 0.5, lines[cc1 - 1].end + pad_s)
            # CHỐT CỨNG RANH GIỚI CỬA SỔ: không bao giờ cắt lẹm vào câu chưa có text trong win_lines!
            if cc0 > 0:
                prev_end = lines[cc0 - 1].end
                if prev_end <= lines[cc0].start + 0.05:
                    ws = max(ws, prev_end - 0.10)
                else:
                    ws = max(ws, 0.5 * (prev_end + lines[cc0].start))
            if cc1 < n_lines:
                next_start = lines[cc1].start
                if next_start >= lines[cc1 - 1].end - 0.05:
                    we = min(we, next_start + 0.10)
                else:
                    we = min(we, 0.5 * (lines[cc1 - 1].end + next_start))
            if we - ws > 29.5:
                we = ws + 29.5
            return ws, we

        win_start, win_end = _compute_win_bounds(c0, c1)
        if win_end - win_start > 29.0 and c1 > t1:
            # Bỏ câu đệm sau trước, ưu tiên giữ câu đệm đầu để bảo vệ chữ đầu câu
            c1 = t1
            win_start, win_end = _compute_win_bounds(c0, c1)
        if win_end - win_start > 29.0 and c0 < t0:
            c0 = t0
            win_start, win_end = _compute_win_bounds(c0, c1)
        if win_end <= win_start + 0.4:
            continue

        s0 = max(0, int(round(win_start * sr)))
        s1 = min(len(pcm), int(round(win_end * sr)))
        if s1 - s0 < int(0.4 * sr):
            continue
        chunk = pcm[s0:s1]
        actual_dur = len(chunk) / float(sr)
        pad_len = max(0, 30 * sr - len(chunk))
        chunk_30 = np.pad(chunk, (0, pad_len)) if pad_len > 0 else chunk[:30 * sr]

        try:
            features = model.feature_extractor(chunk_30)[:, :3000]
            num_frames = min(3000, max(1, int(round(actual_dur * 100))))
            enc_out = model.encode(features)
            win_lines = lines[c0:c1]
            win_text = " ".join(ln.text for ln in win_lines).strip()
            text_tokens = tok.encode(win_text)
            if not text_tokens:
                continue
            res = model.find_alignment(tok, [text_tokens], enc_out, num_frames=num_frames)
            aligned_tokens = res[0] if (isinstance(res, list) and res and isinstance(res[0], list)) else res
            if not aligned_tokens:
                continue
        except Exception:
            continue

        mapped = _map_alignment_to_words(win_lines, aligned_tokens, win_start)

        for abs_li in range(t0, t1):
            rli = abs_li - c0
            orig_ln = lines[abs_li]
            nw = len(orig_ln.words)
            if nw == 0:
                continue
            line_hits = [(wi, mapped[(rli, wi)]) for wi in range(nw) if (rli, wi) in mapped]
            if len(line_hits) < max(1, int(round(nw * 0.6))):
                continue

            mean_p = float(np.mean([it[1][2] for it in line_hits]))
            shifts = [it[1][0] - orig_ln.words[it[0]].start for it in line_hits]
            med_shift = float(np.median(shifts))
            if mean_p < 0.14 or abs(med_shift) > max_line_drift:
                continue

            # Dựng danh sách từ mới từ kết quả Forced Alignment
            new_words: list[Optional[LyricWord]] = [None] * nw
            new_probs: list[float] = [0.5] * nw
            for wi, (ts, te, pr) in line_hits:
                new_words[wi] = LyricWord(start=round(ts, 3), end=round(max(ts + 0.06, te), 3), text=orig_ln.words[wi].text)
                new_probs[wi] = float(pr)

            # Điền các từ thiếu (nếu có) bằng nội suy trong khoảng lân cận
            hit_idxs = [wi for wi, _ in line_hits]
            for k in range(len(hit_idxs) - 1):
                i0, i1 = hit_idxs[k], hit_idxs[k + 1]
                if i1 - i0 > 1:
                    t_a = new_words[i0].end  # type: ignore[union-attr]
                    t_b = new_words[i1].start  # type: ignore[union-attr]
                    mids = [orig_ln.words[m].text for m in range(i0 + 1, i1)]
                    if t_b <= t_a + 0.05:
                        t_a = max(new_words[i0].start + 0.03, t_b - 0.08 * len(mids))  # type: ignore[union-attr]
                    for off_m, mw in enumerate(_interpolate_words_in_span(mids, t_a, t_b)):
                        new_words[i0 + 1 + off_m] = mw
                        new_probs[i0 + 1 + off_m] = 0.45

            first_h = hit_idxs[0]
            if first_h > 0:
                lead_txts = [orig_ln.words[m].text for m in range(first_h)]
                t_e = new_words[first_h].start  # type: ignore[union-attr]
                t_s = max(0.0, t_e - 0.25 * len(lead_txts))
                for m, mw in enumerate(_interpolate_words_in_span(lead_txts, t_s, t_e)):
                    new_words[m] = mw
                    new_probs[m] = 0.40

            last_h = hit_idxs[-1]
            if last_h < nw - 1:
                tail_txts = [orig_ln.words[m].text for m in range(last_h + 1, nw)]
                t_s = new_words[last_h].end  # type: ignore[union-attr]
                t_e = t_s + 0.25 * len(tail_txts)
                for off_m, mw in enumerate(_interpolate_words_in_span(tail_txts, t_s, t_e)):
                    new_words[last_h + 1 + off_m] = mw
                    new_probs[last_h + 1 + off_m] = 0.40

            final_ws = [w for w in new_words if w is not None]
            if len(final_ws) == nw:
                first_ts = final_ws[0].start
                last_te = final_ws[-1].end
                fa_dur = last_te - first_ts
                orig_dur = max(0.35, orig_ln.end - orig_ln.start)
                # Chặn câu bị hỏng phần đầu do DTW bám nhầm sang âm thanh câu trước
                if nw >= 4:
                    head_n = max(2, nw // 2)
                    head_p = float(np.mean(new_probs[:head_n]))
                    if head_p < 0.14 and first_ts < orig_ln.start - 0.65:
                        continue
                # Chặn câu bị nén quá ngắn hoặc phình quá dài khi độ tin cậy chưa đủ cao
                if not is_plain and orig_dur <= 6.0:
                    if fa_dur < max(0.35, 0.50 * orig_dur) and mean_p < 0.65:
                        continue
                    if fa_dur > max(orig_dur + 1.8, 1.85 * orig_dur) and mean_p < 0.45:
                        continue
                out_lines[abs_li] = LyricLine(
                    start=round(first_ts, 3),
                    end=round(max(last_te, first_ts + 0.28), 3),
                    text=orig_ln.text,
                    words=final_ws,
                    has_word_ts=True,
                )
                probs_by_line[abs_li] = new_probs
                accepted_words += len(line_hits)

    return out_lines, probs_by_line, accepted_words, total_words


def _rescale_words_into_span(words: list[LyricWord], target_start: float, target_end: float) -> None:
    """Co giãn tỷ lệ toàn bộ từ trong câu để nằm gọn trong [target_start, target_end] (KHÔNG BAO GIỜ end < start)."""
    if not words:
        return
    nw = len(words)
    min_w = 0.04
    span = max(min_w * nw + 0.01, target_end - target_start)
    durs = [max(min_w, w.end - w.start) for w in words]
    tot = sum(durs)
    cur = target_start
    for idx, (w, d) in enumerate(zip(words, durs)):
        wd = max(min_w, span * (d / max(tot, 1e-6)))
        w.start = round(cur, 3)
        if idx == nw - 1:
            w.end = round(max(cur + min_w, target_end), 3)
        else:
            w.end = round(cur + wd, 3)
        cur += wd
    # Đảm bảo tuyệt đối không có end <= start hoặc vượt target_end
    for idx in range(1, nw):
        if words[idx].start < words[idx - 1].start + min_w:
            words[idx].start = round(words[idx - 1].start + min_w, 3)
        if words[idx].end <= words[idx].start + 0.03:
            words[idx].end = round(words[idx].start + 0.04, 3)
        if words[idx - 1].end > words[idx].start:
            words[idx - 1].end = round(max(words[idx - 1].start + 0.03, words[idx].start), 3)


def _polish_and_trim_aligned_lines(
    lines: list[LyricLine],
    pcm: np.ndarray,
    audio_dur: float,
    probs_by_line: list[list[float]],
    asr_words: Optional[list[dict]] = None,
    coarse_lines: Optional[list[LyricLine]] = None,
) -> list[LyricLine]:
    """
    Tầng 3: Sửa triệt để lỗi DTW kéo lùi chữ đầu câu vào khoảng lặng/câu trước:
      1. Neo chính xác w.start theo từ ASR thật (nếu khớp cùng từ & sát w.end).
      2. Cắt overhang dựa trên năng lượng giọng hát 300-3500Hz (20ms).
      3. Khóa trần độ dài chữ đầu câu đối với câu >= 3 từ (bảo toàn câu ngân dài <= 2 từ).
      4. Cắt mềm từ giữa câu có xác suất rất thấp (< 0.12) bị phình bất thường.
      5. Phân giải va chạm 2 chiều theo thời lượng gốc (không bao giờ nén bẹp câu trước!).
    """
    if not lines:
        return lines

    # Index nhanh ASR words theo normalized token
    asr_by_tok: dict[str, list[dict]] = {}
    if asr_words:
        for aw in asr_words:
            nt = _norm_tok(aw.get("w", ""))
            if nt:
                asr_by_tok.setdefault(nt, []).append(aw)

    # Tính tốc độ hát thực tế (trung vị giây/từ của từ tin cậy cao)
    hc_durs: list[float] = []
    for ln, ps in zip(lines, probs_by_line):
        for w, p in zip(ln.words, ps):
            d = w.end - w.start
            if p >= 0.40 and 0.08 <= d <= 0.85:
                hc_durs.append(d)
    med_syl = float(np.clip(np.median(hc_durs), 0.16, 0.55)) if len(hc_durs) >= 10 else 0.28

    # Tạo envelope năng lượng giọng hát 20ms
    sr = 16000
    hop = 320  # 20ms
    v_rms = np.zeros(0, dtype=np.float32)
    p15 = 0.0
    if pcm.size >= sr * 2:
        try:
            voc = bandpass_vocal(pcm, sr=sr)
        except Exception:
            voc = pcm
        n_fr = len(voc) // hop
        if n_fr >= 10:
            v_rms = np.sqrt(np.mean(voc[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
            p15 = float(np.percentile(v_rms, 15))

    n_fr = len(v_rms)
    min_word_dur = max(0.12, 0.55 * med_syl)

    for li, ln in enumerate(lines):
        nw = len(ln.words)
        if nw == 0:
            continue
        ps = probs_by_line[li] if li < len(probs_by_line) else [0.5] * nw
        for wi, w in enumerate(ln.words):
            dur = w.end - w.start
            is_first = (wi == 0)
            thresh_trim = max(0.60, 2.1 * med_syl) if is_first else max(0.85, 2.6 * med_syl)
            if dur <= thresh_trim:
                continue

            # Bước 1: Neo w.start theo từ ASR thật khớp cùng âm tiết & sát w.end (diệt lỗi DTW kéo lùi 1.5s!)
            snapped_by_asr = False
            nt = _norm_tok(w.text)
            if nt and nt in asr_by_tok:
                best_aw = None
                best_err = 999.0
                for aw in asr_by_tok[nt]:
                    a_s = float(aw["s"])
                    a_e = float(aw["e"])
                    a_p = float(aw.get("p", 0.0))
                    if a_p < 0.35:
                        continue
                    end_err = abs(a_e - w.end)
                    if end_err <= 0.45 and (w.start - 0.05) <= a_s <= (w.end - 0.06):
                        if end_err < best_err:
                            best_err = end_err
                            best_aw = aw
                if best_aw is not None:
                    a_s = float(best_aw["s"])
                    if a_s > w.start + 0.08:
                        w.start = round(min(a_s, w.end - 0.10), 3)
                        snapped_by_asr = True

            # Bước 2: Cắt phần lấy hơi/nhạc nền bằng năng lượng dải giọng hát 300-3500Hz
            if not snapped_by_asr and n_fr >= 10 and (w.end - w.start) > thresh_trim:
                f0 = max(0, min(n_fr - 1, int(w.start * 50)))
                f1 = max(f0 + 2, min(n_fr, int(w.end * 50)))
                core_len = max(10, int(max(0.42, 1.8 * med_syl) * 50))
                core_start = max(f0, f1 - core_len)
                seg_pk = float(np.max(v_rms[core_start:f1]))
                if seg_pk > p15 * 1.3:
                    thr = max(p15 * 1.5, seg_pk * 0.28)
                    scan_end = max(f0 + 1, f1 - 5)
                    hits = np.where(v_rms[f0:scan_end] >= thr)[0]
                    if len(hits) > 0:
                        onset_t = (f0 + int(hits[0])) * 0.02
                        cand_start = max(w.start, onset_t - 0.03)
                        w.start = round(min(cand_start, w.end - min_word_dur), 3)

            # Bước 3: Khóa trần overhang cho chữ đầu câu (khi câu có >= 3 từ, bảo toàn câu ngân dài <= 2 từ!)
            if not snapped_by_asr and is_first and nw >= 3:
                new_dur = w.end - w.start
                max_first_cap = max(0.85, 2.7 * med_syl)
                if new_dur > max_first_cap:
                    tight_cap = max(0.50, 2.1 * med_syl)
                    w.start = round(max(w.start, w.end - tight_cap), 3)

            # Bước 4: Cắt mềm từ giữa câu có xác suất rất thấp (< 0.12) bị phình quá dài
            wp = ps[wi] if wi < len(ps) else 0.5
            if (not snapped_by_asr) and (not is_first) and wp < 0.12 and (w.end - w.start) > max(1.10, 3.0 * med_syl):
                tight_mid_cap = max(0.65, 2.4 * med_syl)
                if wi == nw - 1:
                    w.end = round(min(w.end, w.start + tight_mid_cap), 3)
                else:
                    w.start = round(max(w.start, w.end - tight_mid_cap), 3)

        # Đảm bảo mọi từ bên trong câu tăng dần chặt chẽ & >= 0.06s
        for wi in range(nw):
            if ln.words[wi].end < ln.words[wi].start + 0.08:
                ln.words[wi].end = round(ln.words[wi].start + 0.08, 3)
        for wi in range(1, nw):
            if ln.words[wi].start < ln.words[wi - 1].start + 0.04:
                ln.words[wi].start = round(ln.words[wi - 1].start + 0.04, 3)
            if ln.words[wi].end <= ln.words[wi].start + 0.05:
                ln.words[wi].end = round(ln.words[wi].start + 0.08, 3)
            if ln.words[wi - 1].end > ln.words[wi].start:
                ln.words[wi - 1].end = round(max(ln.words[wi - 1].start + 0.04, ln.words[wi].start), 3)

        ln.start = round(max(0.0, ln.words[0].start), 3)
        ln.end = round(max(ln.words[-1].end, ln.start + 0.25), 3)
        if audio_dur > 0 and ln.end > audio_dur:
            ln.end = round(audio_dur, 3)
            if ln.start >= ln.end - 0.25:
                ln.start = round(max(0.0, ln.end - 0.25), 3)
            _rescale_words_into_span(ln.words, ln.start, ln.end)

    # Phân giải va chạm 2 chiều theo thời lượng gốc (chống nén bẹp câu trước khi câu sau kéo sớm!)
    for li in range(1, len(lines)):
        prev_ln = lines[li - 1]
        cur_ln = lines[li]
        if cur_ln.start < prev_ln.start + 0.25:
            shift = (prev_ln.start + 0.25) - cur_ln.start
            cur_ln.start = round(cur_ln.start + shift, 3)
            cur_ln.end = round(max(cur_ln.start + 0.25, cur_ln.end + shift), 3)
            for w in cur_ln.words:
                w.start = round(w.start + shift, 3)
                w.end = round(max(w.start + 0.04, w.end + shift), 3)
        if prev_ln.end > cur_ln.start - 0.04:
            if coarse_lines is not None and li < len(coarse_lines):
                prev_c = coarse_lines[li - 1]
                cur_c = coarse_lines[li]
                prev_c_dur = max(0.35, prev_c.end - prev_c.start)
                cur_c_dur = max(0.35, cur_c.end - cur_c.start)
                exp_split = 0.5 * (prev_c.end + cur_c.start)
            else:
                prev_c_dur = max(0.35, prev_ln.end - prev_ln.start)
                cur_c_dur = max(0.35, cur_ln.end - cur_ln.start)
                exp_split = 0.5 * (prev_ln.end + cur_ln.start)

            prev_min_dur = max(0.30, min(prev_c_dur * 0.72, len(prev_ln.words) * med_syl * 0.62))
            cur_min_dur = max(0.30, min(cur_c_dur * 0.72, len(cur_ln.words) * med_syl * 0.62))

            if cur_ln.start - 0.04 >= prev_ln.start + prev_min_dur:
                # Chồng lấn nhẹ bình thường -> chỉ cắt nhẹ đuôi câu trước
                prev_ln.end = round(max(prev_ln.start + 0.25, cur_ln.start - 0.04), 3)
                if prev_ln.words and prev_ln.words[-1].end > prev_ln.end:
                    _rescale_words_into_span(prev_ln.words, prev_ln.start, prev_ln.end)
            else:
                # Chồng lấn sâu -> chia 2 chiều theo mốc coarse để KHÔNG nén bẹp câu trước hoặc câu sau!
                lo_b = prev_ln.start + prev_min_dur
                hi_b = cur_ln.end - cur_min_dur - 0.04
                if lo_b <= hi_b:
                    split_t = round(max(lo_b, min(hi_b, exp_split)), 3)
                else:
                    split_t = round(max(prev_ln.start + 0.25, min(cur_ln.end - 0.29, exp_split)), 3)
                if split_t < prev_ln.end:
                    prev_ln.end = round(max(prev_ln.start + 0.25, split_t), 3)
                    if prev_ln.words and prev_ln.words[-1].end > prev_ln.end:
                        _rescale_words_into_span(prev_ln.words, prev_ln.start, prev_ln.end)
                new_cur_start = round(prev_ln.end + 0.04, 3)
                if new_cur_start > cur_ln.start:
                    cur_ln.start = new_cur_start
                    cur_ln.end = round(max(cur_ln.start + 0.25, cur_ln.end), 3)
                    if cur_ln.words:
                        _rescale_words_into_span(cur_ln.words, cur_ln.start, cur_ln.end)
        # Double-check cuối cùng cho cur_ln
        if cur_ln.words and (cur_ln.words[-1].end > cur_ln.end or any(w.end <= w.start for w in cur_ln.words)):
            _rescale_words_into_span(cur_ln.words, cur_ln.start, cur_ln.end)

    return lines


def _apply_dp_coarse_alignment(
    shifted_lines: list[LyricLine],
    asr_words: list[dict],
    audio_dur: float,
    lrc_dur: float,
) -> tuple[list[LyricLine], int, int]:
    """Dùng Bounded Monotonic DP tinh chỉnh thô từng câu trước khi chạy Forced Alignment."""
    flat_lrc_tokens: list[tuple[float, str]] = []
    flat_meta: list[tuple[int, int]] = []
    for li, ln in enumerate(shifted_lines):
        for wi, w in enumerate(ln.words):
            flat_lrc_tokens.append((w.start, _norm_tok(w.text)))
            flat_meta.append((li, wi))

    asr_tokens = [(float(aw["s"]), float(aw["e"]), _norm_tok(aw["w"])) for aw in asr_words]
    win = 4.5 if (lrc_dur <= 0 or abs(audio_dur - lrc_dur) > 4.0) else 3.5
    raw_anchors = _bounded_monotonic_dp(flat_lrc_tokens, asr_tokens, window_sec=win)
    anchors = _filter_spike_anchors(raw_anchors, [t for t, _ in flat_lrc_tokens], asr_words, max_dev=1.8)

    if len(anchors) < 4:
        return shifted_lines, len(anchors), 0

    anchors_by_line: dict[int, dict[int, dict]] = {}
    line_drifts: list[tuple[int, float]] = []
    for flat_i, asr_j in anchors.items():
        li, wi = flat_meta[flat_i]
        anchors_by_line.setdefault(li, {})[wi] = asr_words[asr_j]
    for li, wmap in anchors_by_line.items():
        drifts = [float(aw["s"]) - shifted_lines[li].words[wi].start for wi, aw in wmap.items()]
        line_drifts.append((li, float(np.median(drifts))))
    line_drifts.sort(key=lambda x: x[0])

    # Ước lượng tốc độ hát động từ chính các cặp anchor
    durs = [float(aw["e"]) - float(aw["s"]) for aw in asr_words if 0.08 <= float(aw["e"]) - float(aw["s"]) <= 0.85]
    med_syl = float(np.clip(np.median(durs), 0.18, 0.50)) if len(durs) >= 10 else 0.26

    def _interp_line_drift(target_li: int) -> float:
        if not line_drifts:
            return 0.0
        if target_li <= line_drifts[0][0]:
            return max(-1.5, min(1.5, line_drifts[0][1]))
        if target_li >= line_drifts[-1][0]:
            return max(-1.5, min(1.5, line_drifts[-1][1]))
        for k in range(len(line_drifts) - 1):
            l0, d0 = line_drifts[k]
            l1, d1 = line_drifts[k + 1]
            if l0 <= target_li <= l1:
                if l1 == l0:
                    return d0
                frac = (target_li - l0) / float(l1 - l0)
                return max(-2.5, min(2.5, d0 + (d1 - d0) * frac))
        return 0.0

    aligned: list[LyricLine] = []
    for li, ln in enumerate(shifted_lines):
        nw = len(ln.words)
        wmap = anchors_by_line.get(li) or {}
        if nw == 0:
            aligned.append(ln)
            continue

        if len(wmap) >= 2 or (nw > 0 and len(wmap) / nw >= 0.40):
            anchored_idxs = sorted(wmap.keys())
            new_words: list[Optional[LyricWord]] = [None] * nw
            for wi in anchored_idxs:
                aw = wmap[wi]
                ws = max(0.0, float(aw["s"]))
                we = max(ws + 0.08, min(ws + 1.8, float(aw["e"])))
                new_words[wi] = LyricWord(start=round(ws, 3), end=round(we, 3), text=ln.words[wi].text)

            for k in range(len(anchored_idxs) - 1):
                i0, i1 = anchored_idxs[k], anchored_idxs[k + 1]
                if i1 - i0 <= 1:
                    continue
                t0 = new_words[i0].end  # type: ignore[union-attr]
                t1 = new_words[i1].start  # type: ignore[union-attr]
                mid_texts = [ln.words[m].text for m in range(i0 + 1, i1)]
                if t1 <= t0 + 0.06:
                    t0 = max(new_words[i0].start + 0.04, t1 - 0.08 * len(mid_texts))  # type: ignore[union-attr]
                for off_m, mw in enumerate(_interpolate_words_in_span(mid_texts, t0, t1)):
                    new_words[i0 + 1 + off_m] = mw

            first_a = anchored_idxs[0]
            if first_a > 0:
                lead_texts = [ln.words[m].text for m in range(first_a)]
                est_lead = sum(_syllable_weight(x) for x in lead_texts) * med_syl * 0.85
                t_end = new_words[first_a].start  # type: ignore[union-attr]
                t_start = max(0.0, t_end - est_lead)
                for m, mw in enumerate(_interpolate_words_in_span(lead_texts, t_start, t_end)):
                    new_words[m] = mw

            last_a = anchored_idxs[-1]
            if last_a < nw - 1:
                tail_texts = [ln.words[m].text for m in range(last_a + 1, nw)]
                est_tail = sum(_syllable_weight(x) for x in tail_texts) * med_syl * 0.88
                t_start = new_words[last_a].end  # type: ignore[union-attr]
                t_end = min(audio_dur if audio_dur > t_start else t_start + est_tail, t_start + est_tail)
                for off_m, mw in enumerate(_interpolate_words_in_span(tail_texts, t_start, t_end)):
                    new_words[last_a + 1 + off_m] = mw

            final_words = [w for w in new_words if w is not None]
            aligned.append(
                LyricLine(
                    start=round(final_words[0].start, 3),
                    end=round(max(final_words[-1].end, final_words[0].start + 0.25), 3),
                    text=ln.text,
                    words=final_words,
                    has_word_ts=True,
                )
            )
        else:
            drift = _interp_line_drift(li)
            if len(wmap) == 1:
                wi, aw = next(iter(wmap.items()))
                local_d = float(aw["s"]) - ln.words[wi].start
                drift = max(-1.8, min(1.8, local_d))
            ns = max(0.0, ln.start + drift)
            ne = max(ns + 0.28, ln.end + drift)
            ws = [
                LyricWord(
                    start=round(max(0.0, w.start + drift), 3),
                    end=round(max(0.08, w.end + drift), 3),
                    text=w.text,
                )
                for w in ln.words
            ]
            aligned.append(LyricLine(start=round(ns, 3), end=round(ne, 3), text=ln.text, words=ws, has_word_ts=ln.has_word_ts))

    return aligned, len(anchors), len(anchors_by_line)


def align_synced_lyrics(
    lines: list[LyricLine],
    audio_path: Path,
    audio_dur: float,
    lrc_dur: float,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], dict]:
    """
    Bộ căn khớp AI 3 tầng cho lời LRC có sẵn timestamp:
      - Tầng 1: Nhận diện ngôn ngữ + Whisper (beam=2, language locked) + Global/Piecewise RANSAC + Bounded DP
      - Tầng 2: WhisperModel.find_alignment() Forced Alignment theo cửa sổ trượt có ngữ cảnh đệm
      - Tầng 3: Vocal-Onset Leading-Silence Trimmer (300-3500Hz) + khóa đơn điệu tuyệt đối.
    """
    if not lines:
        return lines, {"mode": "none", "note": "Không có lời"}

    full_text = " ".join(ln.text for ln in lines[:24])
    lang = _detect_lyrics_language(full_text)
    pcm = extract_audio_pcm(audio_path, sr=16000)
    if pcm.size < 16000 * 3:
        return lines, {"mode": "unchanged", "matched_word_ratio": 1.0, "language": lang or "auto", "note": "File âm thanh quá ngắn"}

    prompt_words = [w.text for ln in lines[:12] for w in ln.words]
    asr_words = transcribe_audio_words(
        audio_path,
        prompt_hint=" ".join(prompt_words),
        audio_dur=audio_dur,
        language=lang,
        beam_size=2,
        progress_cb=progress_cb,
        pcm=pcm,
    )

    # Tầng 1: Global Offset + Piecewise RANSAC
    global_off = 0.0
    peak_w = 0.0
    n_off_lines = 0
    if len(asr_words) >= 6:
        global_off, peak_w, n_off_lines = _estimate_global_offset_ransac(lines, asr_words, audio_dur, lrc_dur)
    line_offs = _estimate_piecewise_offsets(lines, asr_words, audio_dur, lrc_dur, global_off)
    min_off_val = min(line_offs) if line_offs else global_off
    max_off_val = max(line_offs) if line_offs else global_off

    shifted_lines: list[LyricLine] = []
    for li, ln in enumerate(lines):
        off_i = line_offs[li]
        ns = max(0.0, ln.start + off_i)
        ne = max(ns + 0.25, ln.end + off_i)
        ws = [
            LyricWord(
                start=round(max(0.0, w.start + off_i), 3),
                end=round(max(0.08, w.end + off_i), 3),
                text=w.text,
            )
            for w in ln.words
        ]
        shifted_lines.append(LyricLine(start=round(ns, 3), end=round(ne, 3), text=ln.text, words=ws, has_word_ts=ln.has_word_ts))

    # Tầng 1B: Bounded DP để đặt tâm cửa sổ sát giọng hát thật
    coarse_lines, n_dp_anchors, n_dp_lines = (
        _apply_dp_coarse_alignment(shifted_lines, asr_words, audio_dur, lrc_dur)
        if len(asr_words) >= 6
        else (shifted_lines, 0, 0)
    )

    # Tầng 2: True Forced Alignment qua cross-attention DTW
    fa_lines, probs_by_line, acc_w, tot_w = _forced_align_lines(
        coarse_lines,
        pcm=pcm,
        audio_dur=audio_dur,
        language=lang,
        is_plain=False,
        lrc_dur=lrc_dur,
        progress_cb=progress_cb,
    )

    # Tầng 3: Vocal-Onset Trimmer + Monotonicity Lock
    polished = _polish_and_trim_aligned_lines(fa_lines, pcm=pcm, audio_dur=audio_dur, probs_by_line=probs_by_line, asr_words=asr_words, coarse_lines=coarse_lines)

    fa_ratio = acc_w / float(max(1, tot_w))
    dp_ratio = n_dp_anchors / float(max(1, tot_w))
    best_ratio = max(fa_ratio, dp_ratio)

    note_parts = []
    if max_off_val - min_off_val >= 2.0:
        note_parts.append(f"dịch {min_off_val:+.1f}s..{max_off_val:+.1f}s")
    elif abs(global_off) >= 0.4:
        note_parts.append(f"dịch {global_off:+.1f}s")

    if fa_ratio >= 0.35:
        mode = "ai_forced"
        note_parts.append(f"AI Forced-Align {int(round(fa_ratio * 100))}% từ")
    elif n_dp_anchors >= 4:
        mode = "ai_synced"
        note_parts.append(f"AI khớp {int(round(dp_ratio * 100))}% mốc từ")
    elif abs(global_off) >= 0.4:
        mode = "ai_offset_only"
        note_parts.append(f"AI căn lệch ({global_off:+.1f}s)")
    else:
        mode = "unchanged"
        note_parts.append("Giữ mốc lời gốc")

    return polished, {
        "mode": mode,
        "language": lang or "auto",
        "global_offset": round(global_off, 2),
        "peak_weight": peak_w,
        "forced_word_ratio": round(fa_ratio, 3),
        "matched_word_ratio": round(best_ratio, 3),
        "matched_lines": max(n_dp_lines, n_off_lines),
        "total_lines": len(lines),
        "note": " • ".join(note_parts),
    }


def _clean_plain_lyric_lines(plain_text: str) -> list[str]:
    out: list[str] = []
    for raw in (plain_text or "").splitlines():
        line = _REPEAT_MARKER_RE.sub("", raw).strip()
        if not line:
            continue
        if _SECTION_TAG_RE.match(line):
            continue
        out.append(line)
    return out


def align_plain_lyrics(
    plain_text: str,
    audio_path: Path,
    audio_dur: float,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], dict]:
    """Tự tạo timestamp từng chữ bằng 3 tầng AI (Coarse Global DP -> Forced Alignment -> Vocal-Onset Trim)."""
    clean_lines = _clean_plain_lyric_lines(plain_text)
    if len(clean_lines) < 3:
        return [], {"mode": "none", "note": "Lời thô quá ngắn"}

    lang = _detect_lyrics_language(" ".join(clean_lines[:20]))
    pcm = extract_audio_pcm(audio_path, sr=16000)
    if pcm.size < 16000 * 3:
        return [], {"mode": "none", "note": "File âm thanh quá ngắn"}

    prompt_words = " ".join(clean_lines[:10]).split()
    asr_words = transcribe_audio_words(
        audio_path,
        prompt_hint=" ".join(prompt_words),
        audio_dur=audio_dur,
        language=lang,
        beam_size=2,
        progress_cb=progress_cb,
        pcm=pcm,
    )
    if len(asr_words) < 6:
        return [], {"mode": "none", "note": "AI không phát hiện đủ giọng hát"}

    lrc_words_raw: list[str] = []
    lrc_tokens: list[str] = []
    line_spans: list[tuple[int, int]] = []
    for ln_txt in clean_lines:
        ws = [w for w in ln_txt.split() if w]
        if not ws:
            continue
        s_i = len(lrc_words_raw)
        for w in ws:
            lrc_words_raw.append(w)
            lrc_tokens.append(_norm_tok(w))
        line_spans.append((s_i, len(lrc_words_raw)))

    asr_tokens = [(float(aw["s"]), float(aw["e"]), _norm_tok(aw["w"])) for aw in asr_words]
    anchors = _global_monotonic_dp_plain(lrc_tokens, asr_tokens)

    n_w = len(lrc_words_raw)
    if len(anchors) < 4:
        return [], {"mode": "none", "note": "Không khớp đủ từ với giọng hát"}

    word_objs: list[Optional[LyricWord]] = [None] * n_w
    sorted_keys = sorted(anchors.keys())
    for i in sorted_keys:
        aw = asr_words[anchors[i]]
        ws = max(0.0, float(aw["s"]))
        we = max(ws + 0.08, min(ws + 1.8, float(aw["e"])))
        word_objs[i] = LyricWord(start=round(ws, 3), end=round(we, 3), text=lrc_words_raw[i])

    for k in range(len(sorted_keys) - 1):
        i0, i1 = sorted_keys[k], sorted_keys[k + 1]
        if i1 - i0 <= 1:
            continue
        t0 = word_objs[i0].end  # type: ignore[union-attr]
        t1 = word_objs[i1].start  # type: ignore[union-attr]
        mids = lrc_words_raw[i0 + 1 : i1]
        if t1 <= t0 + 0.06:
            t0 = max(word_objs[i0].start + 0.03, t1 - 0.08 * len(mids))  # type: ignore[union-attr]
        for off_m, mw in enumerate(_interpolate_words_in_span(mids, t0, t1)):
            word_objs[i0 + 1 + off_m] = mw

    first_i = sorted_keys[0]
    if first_i > 0:
        t_end = word_objs[first_i].start  # type: ignore[union-attr]
        est_dur = min(t_end, sum(_syllable_weight(x) for x in lrc_words_raw[:first_i]) * 0.28)
        t_start = max(0.5, t_end - est_dur)
        for m, mw in enumerate(_interpolate_words_in_span(lrc_words_raw[:first_i], t_start, t_end)):
            word_objs[m] = mw

    last_i = sorted_keys[-1]
    if last_i < n_w - 1:
        t_start = word_objs[last_i].end  # type: ignore[union-attr]
        tail_texts = lrc_words_raw[last_i + 1 :]
        est_dur = sum(_syllable_weight(x) for x in tail_texts) * 0.28
        t_end = min(max(t_start + 1.0, audio_dur - 1.0) if audio_dur > 0 else t_start + est_dur, t_start + est_dur)
        for off_m, mw in enumerate(_interpolate_words_in_span(tail_texts, t_start, t_end)):
            word_objs[last_i + 1 + off_m] = mw

    coarse_lines: list[LyricLine] = []
    matched_lines = 0
    for s_i, e_i in line_spans:
        ws = [word_objs[k] for k in range(s_i, e_i) if word_objs[k] is not None]
        if not ws:
            continue
        if any(k in anchors for k in range(s_i, e_i)):
            matched_lines += 1
        coarse_lines.append(
            LyricLine(
                start=round(ws[0].start, 3),
                end=round(max(ws[-1].end, ws[0].start + 0.30), 3),
                text=" ".join(w.text for w in ws),
                words=ws,
                has_word_ts=True,
            )
        )

    # Tầng 2 + Tầng 3: Forced Alignment trên lời thô đã định vị
    fa_lines, probs_by_line, acc_w, tot_w = _forced_align_lines(
        coarse_lines,
        pcm=pcm,
        audio_dur=audio_dur,
        language=lang,
        is_plain=True,
        lrc_dur=0.0,
        progress_cb=progress_cb,
    )
    polished = _polish_and_trim_aligned_lines(fa_lines, pcm=pcm, audio_dur=audio_dur, probs_by_line=probs_by_line, asr_words=asr_words, coarse_lines=coarse_lines)

    fa_ratio = acc_w / float(max(1, tot_w))
    ratio = max(fa_ratio, len(anchors) / float(max(1, n_w)))
    return polished, {
        "mode": "ai_plain_forced" if fa_ratio >= 0.35 else "ai_plain",
        "language": lang or "auto",
        "forced_word_ratio": round(fa_ratio, 3),
        "matched_word_ratio": round(ratio, 3),
        "matched_lines": matched_lines,
        "total_lines": len(polished),
        "note": f"AI tạo mốc lời thô ({int(round(ratio * 100))}% từ khớp)",
    }


def transcribe_lyrics_fallback(
    audio_path: Path,
    audio_dur: float,
    language: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], dict]:
    """Fallback cấp cuối: AI nghe và chép lời kèm mốc thời gian cho bài chưa có trên mạng."""
    pcm = extract_audio_pcm(audio_path, sr=16000)
    asr_words = transcribe_audio_words(
        audio_path,
        prompt_hint="",
        audio_dur=audio_dur,
        language=language,
        beam_size=3,
        progress_cb=progress_cb,
        pcm=pcm,
    )
    if len(asr_words) < 4:
        return [], {"mode": "none", "note": "AI không chép được lời"}

    lines: list[LyricLine] = []
    probs_by_line: list[list[float]] = []
    bucket: list[dict] = []

    def _flush():
        nonlocal bucket
        if not bucket:
            return
        text = " ".join(x["w"] for x in bucket).strip()
        low = text.lower()
        if any(bad in low for bad in _HALLUCINATION_PHRASES):
            bucket = []
            return
        if lines and _norm_tok(lines[-1].text) == _norm_tok(text) and len(bucket) <= 2:
            bucket = []
            return
        ws = [LyricWord(start=float(x["s"]), end=max(float(x["s"]) + 0.08, float(x["e"])), text=x["w"]) for x in bucket]
        ps = [float(x.get("p", 0.5)) for x in bucket]
        lines.append(
            LyricLine(
                start=round(ws[0].start, 3),
                end=round(max(ws[-1].end, ws[0].start + 0.30), 3),
                text=text,
                words=ws,
                has_word_ts=True,
            )
        )
        probs_by_line.append(ps)
        bucket = []

    for aw in asr_words:
        if bucket:
            gap = float(aw["s"]) - float(bucket[-1]["e"])
            prev_w = bucket[-1]["w"]
            if gap > 0.55 or len(bucket) >= 10 or (len(bucket) >= 4 and prev_w.endswith((".", "?", "!", "…"))):
                _flush()
        bucket.append(aw)
    _flush()

    polished = _polish_and_trim_aligned_lines(lines, pcm=pcm, audio_dur=audio_dur, probs_by_line=probs_by_line, asr_words=asr_words)
    return polished, {
        "mode": "ai_asr",
        "language": language or "auto",
        "total_lines": len(polished),
        "note": f"AI tự nghe chép lời ({len(polished)} câu)",
    }
