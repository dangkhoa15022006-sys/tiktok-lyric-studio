from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app_paths import get_models_dir
from highlight_cutter import extract_audio_pcm
from lyrics_fetcher import LyricLine, LyricWord, _synthesize_words

_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL = None
_MODEL_NAME = "small"

_SECTION_TAG_RE = re.compile(
    r"^\s*[\[\(]\s*(?:verse|chorus|pre-?chorus|post-?chorus|bridge|intro|outro|hook|rap|refrain|part|drop|solo|interlude|instrumental|music|điệp khúc|lời|mở đầu|kết)\b[^\]\)]*[\]\)]\s*$",
    flags=re.IGNORECASE,
)
_REPEAT_MARKER_RE = re.compile(r"\(\s*x\d+\s*\)", flags=re.IGNORECASE)


def _norm_tok(text: str) -> str:
    s = (text or "").replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-zA-Z0-9]+", "", s).lower()
    return s


def _tok_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) >= 3 and len(b) >= 3:
        r = SequenceMatcher(None, a, b).ratio()
        return r if r >= 0.72 else 0.0
    if len(a) == 2 and len(b) == 2 and a[0] == b[0]:
        return 0.0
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


def transcribe_audio_words(
    audio_path: Path,
    prompt_hint: str = "",
    audio_dur: float = 0.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[dict]:
    """Trích xuất danh sách từ + mốc thời gian từ giọng hát thật (có cache JSON theo bài)."""
    st = audio_path.stat()
    prompt_clean = " ".join((prompt_hint or "").split()[:90])
    key_raw = f"{_MODEL_NAME}|{st.st_size}|{int(st.st_mtime)}|{prompt_clean}"
    key_hash = hashlib.md5(key_raw.encode("utf-8")).hexdigest()[:10]
    cache_file = audio_path.parent / f"asr_words_{_MODEL_NAME}_{key_hash}.json"

    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass

    model = _get_whisper_model(progress_cb=progress_cb)
    if progress_cb:
        progress_cb("AI đang nghe giọng hát để căn khớp lời...")

    pcm = extract_audio_pcm(audio_path, sr=16000)
    if pcm.size < 16000 * 3:
        return []

    dur = audio_dur if audio_dur > 0 else (pcm.size / 16000.0)
    segments, _info = model.transcribe(
        pcm,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        beam_size=3,
        no_speech_threshold=0.75,
        initial_prompt=prompt_clean or None,
    )

    words: list[dict] = []
    last_pct = -10
    for seg in segments:
        if progress_cb and dur > 1.0:
            pct = min(99, int(100 * seg.end / dur))
            if pct >= last_pct + 20:
                last_pct = pct
                progress_cb(f"AI đang nghe giọng hát ({pct}%)...")
        for w in (seg.words or []):
            wt = (w.word or "").strip()
            if not wt:
                continue
            ws = max(0.0, float(w.start))
            we = max(ws + 0.04, float(w.end))
            # Tách nếu whisper trả về 2 âm tiết dính dấu cách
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

    if words:
        try:
            cache_file.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return words


def _weighted_median(items: list[tuple[float, float]]) -> float:
    """items = list[(value, weight)]"""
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
    """
    Phase A: Bỏ phiếu RANSAC theo bigram & unigram hiếm trong [-60s, +120s].
    Trả về (offset_sec, peak_weight, matched_lines_count).
    """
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

    # Index unigram & bigram từ LRC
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

    votes: list[tuple[float, float, int]] = []  # (delta, weight, line_idx)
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
    # Quét cửa sổ trượt ±0.75s tìm cụm đồng thuận nặng nhất
    best_weight = 0.0
    best_center = 0.0
    lo_ptr = 0
    hi_ptr = 0
    n_v = len(votes)
    # Duyệt theo từng tâm bin 0.25s bao phủ toàn bộ votes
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

    # Kiểm tra an toàn nếu audio có cùng thời lượng LRCLIB nhưng vote nhảy đi quá xa
    if lrc_dur > 0 and abs(audio_dur - lrc_dur) <= 2.5 and abs(offset) > 8.0:
        if matched_lines < max(6, int(0.35 * len(lines))):
            return 0.0, 0.0, 0

    if best_weight < 10.0 or matched_lines < 4:
        return 0.0, best_weight, matched_lines
    return round(offset, 3), round(best_weight, 2), matched_lines


def _bounded_monotonic_dp(
    lrc_tokens: list[tuple[float, str]],
    asr_tokens: list[tuple[float, float, str]],
    window_sec: float,
) -> dict[int, int]:
    """
    Sparse banded monotonic alignment: map index i (LRC) -> index j (ASR).
    Chỉ xét cặp có |t_asr[j] - t_exp[i]| <= window_sec để chạy siêu nhanh & chống nhảy sai.
    """
    n_l = len(lrc_tokens)
    n_a = len(asr_tokens)
    if n_l == 0 or n_a == 0:
        return {}

    # Chỉ lưu danh sách cặp hợp lệ theo i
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

    # DP tăng dần đơn điệu theo (i, j) dùng Fenwick / danh sách tối ưu thưa
    # Số cặp hợp lệ cho 1 bài hát ~ vài trăm -> duyệt trực tiếp theo frontier siêu nhanh (<20ms)
    best_score_for_pair: list[tuple[int, int, float, int]] = []  # (i, j, score, prev_idx)
    # Lưu best node trước đó cho mỗi j (monotonic prefix max)
    # Dùng mảng best_j[j] = (score, node_idx)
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
            node_idx = len(best_score_for_pair)
            best_score_for_pair.append((i, j, new_s, prev_node))
            updates.append((j, new_s, node_idx))
        # Cập nhật prefix max từ trái sang phải để giữ tính đơn điệu cho i tiếp theo
        for j, new_s, node_idx in updates:
            target = j + 1
            while target <= n_a and new_s > best_score_at_j[target]:
                best_score_at_j[target] = new_s
                best_node_at_j[target] = node_idx
                target += 1

    if not best_score_for_pair:
        return {}

    last_node = best_node_at_j[n_a]
    anchors: dict[int, int] = {}
    cur = last_node
    while cur >= 0:
        i, j, _sc, prev = best_score_for_pair[cur]
        anchors[i] = j
        cur = prev
    return anchors


def _global_monotonic_dp_plain(
    lrc_tokens: list[str],
    asr_tokens: list[tuple[float, float, str]],
) -> dict[int, int]:
    """
    Global monotonic alignment cho bài chỉ có plainLyrics (không có mốc thời gian gốc).
    Dùng ma trận điểm theo từng câu/khối từ với tốc độ hát tự nhiên.
    """
    n_l = len(lrc_tokens)
    n_a = len(asr_tokens)
    if n_l == 0 or n_a == 0:
        return {}

    inv_a: dict[str, list[int]] = {}
    for j, (_s, _e, tok) in enumerate(asr_tokens):
        if tok:
            inv_a.setdefault(tok, []).append(j)

    # Thu thập danh sách match ứng viên (giới hạn nếu từ quá phổ biến)
    best_nodes: list[tuple[int, int, float, int]] = []
    # prefix max trên j (j = 0..n_a-1 -> index j+1)
    best_score_at_j = [0.0] * (n_a + 1)
    best_node_at_j = [-1] * (n_a + 1)
    # Ước lượng bước tiến mong đợi giữa i và j
    ratio = n_a / float(max(1, n_l))

    for i in range(n_l):
        tok = lrc_tokens[i]
        if not tok:
            continue
        exact_js = inv_a.get(tok) or []
        if len(exact_js) > 35:
            # Từ lặp quá nhiều chỉ xét vùng lân cận tỉ lệ
            exp_j = i * ratio
            exact_js = [j for j in exact_js if abs(j - exp_j) <= max(40.0, n_a * 0.28)]
        if not exact_js:
            continue

        # Bonus nhẹ cho cặp liên tiếp khớp nhau (rất quan trọng để điệp khúc lặp lại bám đúng vị trí)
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
                    gain += 1.6  # nối chuỗi liên tiếp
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
    """Loại bỏ điểm neo lạc nhịp đột biến so với 2 điểm neo liền kề."""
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


def _estimate_piecewise_offsets(
    lines: list[LyricLine],
    asr_words: list[dict],
    audio_dur: float,
    lrc_dur: float,
    global_off: float,
) -> list[float]:
    """
    Tính độ lệch theo từng đoạn 12 câu cho video sân khấu / TV Show / MV có nghỉ giữa bài.
    Với bài studio bình thường (|audio_dur - lrc_dur| <= 4.0s), giữ nguyên global_off.
    """
    n_lines = len(lines)
    if n_lines == 0 or lrc_dur <= 0 or abs(audio_dur - lrc_dur) <= 4.0:
        return [global_off] * n_lines

    chunk_size = 12
    line_offs = [global_off] * n_lines
    cur_off = global_off
    min_asr_t = 0.0
    max_delta_up = max(45.0, abs(audio_dur - lrc_dur) + 25.0)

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


def align_synced_lyrics(
    lines: list[LyricLine],
    audio_path: Path,
    audio_dur: float,
    lrc_dur: float,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], dict]:
    """
    Khớp chính xác 2 pha cho lời LRC có sẵn timestamp:
    - Phase A: RANSAC tìm offset tổng thể + piecewise theo từng đoạn 12 câu (chống đoạn nghỉ sân khấu giữa bài)
    - Phase B: Bounded Monotonic DP neo lại từng câu & từng từ theo giọng hát thật.
    """
    if not lines:
        return lines, {"mode": "none", "note": "Không có lời"}

    prompt_words = [w.text for ln in lines[:12] for w in ln.words]
    asr_words = transcribe_audio_words(
        audio_path,
        prompt_hint=" ".join(prompt_words),
        audio_dur=audio_dur,
        progress_cb=progress_cb,
    )
    if len(asr_words) < 6:
        return lines, {"mode": "unchanged", "matched_word_ratio": 1.0, "note": "AI không phát hiện đủ giọng hát"}

    # Phase A: Global Offset + Piecewise Chunk RANSAC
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
                end=round(max(0.1, w.end + off_i), 3),
                text=w.text,
            )
            for w in ln.words
        ]
        shifted_lines.append(LyricLine(start=round(ns, 3), end=round(ne, 3), text=ln.text, words=ws, has_word_ts=ln.has_word_ts))

    # Flatten words để chạy Phase B
    flat_lrc_tokens: list[tuple[float, str]] = []
    flat_meta: list[tuple[int, int]] = []  # (line_idx, word_idx)
    for li, ln in enumerate(shifted_lines):
        for wi, w in enumerate(ln.words):
            flat_lrc_tokens.append((w.start, _norm_tok(w.text)))
            flat_meta.append((li, wi))

    asr_tokens = [(float(aw["s"]), float(aw["e"]), _norm_tok(aw["w"])) for aw in asr_words]
    win = 4.5 if (lrc_dur > 0 and abs(audio_dur - lrc_dur) > 4.0) else 3.5
    raw_anchors = _bounded_monotonic_dp(flat_lrc_tokens, asr_tokens, window_sec=win)
    anchors = _filter_spike_anchors(raw_anchors, [t for t, _ in flat_lrc_tokens], asr_words, max_dev=1.8)

    if len(anchors) < 4:
        note = f"AI căn lệch ({global_off:+.1f}s)" if abs(global_off) >= 0.4 else "Giữ mốc lời gốc"
        return shifted_lines, {
            "mode": "ai_offset_only",
            "global_offset": round(global_off, 2),
            "peak_weight": peak_w,
            "matched_word_ratio": round(len(anchors) / max(1, len(flat_lrc_tokens)), 3),
            "matched_lines": n_off_lines,
            "total_lines": len(lines),
            "note": note,
        }

    # Gom anchors theo từng câu
    anchors_by_line: dict[int, dict[int, dict]] = {}
    line_drifts: list[tuple[int, float]] = []
    for flat_i, asr_j in anchors.items():
        li, wi = flat_meta[flat_i]
        aw = asr_words[asr_j]
        anchors_by_line.setdefault(li, {})[wi] = aw
    for li, wmap in anchors_by_line.items():
        drifts = [float(aw["s"]) - shifted_lines[li].words[wi].start for wi, aw in wmap.items()]
        line_drifts.append((li, float(np.median(drifts))))
    line_drifts.sort(key=lambda x: x[0])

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

    # Dựng lại timestamp cho từng câu & từng từ
    aligned: list[LyricLine] = []
    for li, ln in enumerate(shifted_lines):
        nw = len(ln.words)
        wmap = anchors_by_line.get(li) or {}
        if nw == 0:
            aligned.append(ln)
            continue

        if len(wmap) >= 2 or (nw > 0 and len(wmap) / nw >= 0.40):
            # Có đủ mốc neo -> khớp từng chữ theo giọng hát thật
            anchored_idxs = sorted(wmap.keys())
            new_words: list[Optional[LyricWord]] = [None] * nw
            for wi in anchored_idxs:
                aw = wmap[wi]
                ws = max(0.0, float(aw["s"]))
                we = max(ws + 0.10, min(ws + 1.8, float(aw["e"])))
                new_words[wi] = LyricWord(start=round(ws, 3), end=round(we, 3), text=ln.words[wi].text)

            # Nội suy các từ ở giữa 2 neo
            for k in range(len(anchored_idxs) - 1):
                i0, i1 = anchored_idxs[k], anchored_idxs[k + 1]
                if i1 - i0 <= 1:
                    continue
                t0 = new_words[i0].end  # type: ignore[union-attr]
                t1 = new_words[i1].start  # type: ignore[union-attr]
                mid_texts = [ln.words[m].text for m in range(i0 + 1, i1)]
                if t1 <= t0 + 0.06:
                    # Khoảng cực hẹp -> chia đều nhẹ ngay trước neo sau
                    t0 = max(new_words[i0].start + 0.04, t1 - 0.08 * len(mid_texts))  # type: ignore[union-attr]
                interp = _interpolate_words_in_span(mid_texts, t0, t1)
                for off_m, mw in enumerate(interp):
                    new_words[i0 + 1 + off_m] = mw

            # Ngoại suy đầu câu
            first_a = anchored_idxs[0]
            if first_a > 0:
                lead_texts = [ln.words[m].text for m in range(first_a)]
                est_lead = sum(_syllable_weight(x) for x in lead_texts) * 0.24
                t_end = new_words[first_a].start  # type: ignore[union-attr]
                t_start = max(0.0, t_end - est_lead)
                for m, mw in enumerate(_interpolate_words_in_span(lead_texts, t_start, t_end)):
                    new_words[m] = mw

            # Ngoại suy cuối câu
            last_a = anchored_idxs[-1]
            if last_a < nw - 1:
                tail_texts = [ln.words[m].text for m in range(last_a + 1, nw)]
                est_tail = sum(_syllable_weight(x) for x in tail_texts) * 0.26
                t_start = new_words[last_a].end  # type: ignore[union-attr]
                t_end = min(audio_dur if audio_dur > t_start else t_start + est_tail, t_start + est_tail)
                for off_m, mw in enumerate(_interpolate_words_in_span(tail_texts, t_start, t_end)):
                    new_words[last_a + 1 + off_m] = mw

            final_words = [w for w in new_words if w is not None]
            # Đảm bảo thứ tự từ tăng dần
            for wi in range(1, len(final_words)):
                if final_words[wi].start < final_words[wi - 1].start + 0.04:
                    final_words[wi].start = round(final_words[wi - 1].start + 0.04, 3)
                if final_words[wi].end <= final_words[wi].start + 0.06:
                    final_words[wi].end = round(final_words[wi].start + 0.14, 3)
                if final_words[wi - 1].end > final_words[wi].start:
                    final_words[wi - 1].end = round(max(final_words[wi - 1].start + 0.04, final_words[wi].start), 3)

            aligned.append(
                LyricLine(
                    start=round(final_words[0].start, 3),
                    end=round(max(final_words[-1].end, final_words[0].start + 0.3), 3),
                    text=ln.text,
                    words=final_words,
                    has_word_ts=True,
                )
            )
        else:
            # 0 hoặc 1 neo -> dịch mượt theo drift cục bộ
            drift = _interp_line_drift(li)
            if len(wmap) == 1:
                wi, aw = next(iter(wmap.items()))
                local_d = float(aw["s"]) - ln.words[wi].start
                drift = max(-1.8, min(1.8, local_d))
            ns = max(0.0, ln.start + drift)
            ne = max(ns + 0.3, ln.end + drift)
            ws = [
                LyricWord(
                    start=round(max(0.0, w.start + drift), 3),
                    end=round(max(0.1, w.end + drift), 3),
                    text=w.text,
                )
                for w in ln.words
            ]
            aligned.append(LyricLine(start=round(ns, 3), end=round(ne, 3), text=ln.text, words=ws, has_word_ts=ln.has_word_ts))

    # Đảm bảo tính đơn điệu giữa các câu liền kề (không đè lên nhau)
    for li in range(1, len(aligned)):
        prev_ln = aligned[li - 1]
        cur_ln = aligned[li]
        if cur_ln.start < prev_ln.start + 0.25:
            shift = (prev_ln.start + 0.25) - cur_ln.start
            cur_ln.start = round(cur_ln.start + shift, 3)
            cur_ln.end = round(max(cur_ln.start + 0.3, cur_ln.end + shift), 3)
            for w in cur_ln.words:
                w.start = round(w.start + shift, 3)
                w.end = round(max(w.start + 0.06, w.end + shift), 3)
        if prev_ln.end > cur_ln.start - 0.04:
            prev_ln.end = round(max(prev_ln.start + 0.25, cur_ln.start - 0.04), 3)
            if prev_ln.words and prev_ln.words[-1].end > prev_ln.end:
                prev_ln.words[-1].end = prev_ln.end

    ratio = len(anchors) / float(max(1, len(flat_lrc_tokens)))
    note_parts = []
    if max_off_val - min_off_val >= 2.0:
        note_parts.append(f"dịch {min_off_val:+.1f}s..{max_off_val:+.1f}s")
    elif abs(global_off) >= 0.4:
        note_parts.append(f"dịch {global_off:+.1f}s")
    note_parts.append(f"AI khớp {int(round(ratio * 100))}% mốc từ")
    return aligned, {
        "mode": "ai_synced",
        "global_offset": round(global_off, 2),
        "matched_word_ratio": round(ratio, 3),
        "matched_lines": len(anchors_by_line),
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
    """Tự tạo timestamp từng câu & từng chữ cho bài chỉ có plainLyrics (chưa có LRC)."""
    clean_lines = _clean_plain_lyric_lines(plain_text)
    if len(clean_lines) < 3:
        return [], {"mode": "none", "note": "Lời thô quá ngắn"}

    prompt_words = " ".join(clean_lines[:10]).split()
    asr_words = transcribe_audio_words(
        audio_path,
        prompt_hint=" ".join(prompt_words),
        audio_dur=audio_dur,
        progress_cb=progress_cb,
    )
    if len(asr_words) < 6:
        return [], {"mode": "none", "note": "AI không phát hiện đủ giọng hát"}

    # Flatten toàn bộ từ của plainLyrics
    lrc_words_raw: list[str] = []
    lrc_tokens: list[str] = []
    line_spans: list[tuple[int, int]] = []  # (start_idx, end_idx_excl)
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

    # Gán thời gian cho toàn bộ từ (anchored giữ nguyên, unanchored nội suy mượt giữa 2 neo)
    word_objs: list[Optional[LyricWord]] = [None] * n_w
    sorted_keys = sorted(anchors.keys())
    for i in sorted_keys:
        aw = asr_words[anchors[i]]
        ws = max(0.0, float(aw["s"]))
        we = max(ws + 0.10, min(ws + 1.8, float(aw["e"])))
        word_objs[i] = LyricWord(start=round(ws, 3), end=round(we, 3), text=lrc_words_raw[i])

    # Đoạn giữa 2 neo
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

    # Đoạn đầu bài trước neo đầu tiên
    first_i = sorted_keys[0]
    if first_i > 0:
        t_end = word_objs[first_i].start  # type: ignore[union-attr]
        est_dur = min(t_end, sum(_syllable_weight(x) for x in lrc_words_raw[:first_i]) * 0.28)
        t_start = max(0.5, t_end - est_dur)
        for m, mw in enumerate(_interpolate_words_in_span(lrc_words_raw[:first_i], t_start, t_end)):
            word_objs[m] = mw

    # Đoạn cuối bài sau neo cuối cùng
    last_i = sorted_keys[-1]
    if last_i < n_w - 1:
        t_start = word_objs[last_i].end  # type: ignore[union-attr]
        tail_texts = lrc_words_raw[last_i + 1 :]
        est_dur = sum(_syllable_weight(x) for x in tail_texts) * 0.28
        t_end = min(max(t_start + 1.0, audio_dur - 1.0) if audio_dur > 0 else t_start + est_dur, t_start + est_dur)
        for off_m, mw in enumerate(_interpolate_words_in_span(tail_texts, t_start, t_end)):
            word_objs[last_i + 1 + off_m] = mw

    # Gom lại thành LyricLine
    lines: list[LyricLine] = []
    matched_lines = 0
    for s_i, e_i in line_spans:
        ws = [word_objs[k] for k in range(s_i, e_i) if word_objs[k] is not None]
        if not ws:
            continue
        if any(k in anchors for k in range(s_i, e_i)):
            matched_lines += 1
        text = " ".join(w.text for w in ws)
        lines.append(
            LyricLine(
                start=round(ws[0].start, 3),
                end=round(max(ws[-1].end, ws[0].start + 0.35), 3),
                text=text,
                words=ws,
                has_word_ts=True,
            )
        )

    # Giữ đơn điệu giữa các câu
    for li in range(1, len(lines)):
        if lines[li].start < lines[li - 1].start + 0.25:
            lines[li].start = round(lines[li - 1].start + 0.25, 3)
        if lines[li - 1].end > lines[li].start - 0.04:
            lines[li - 1].end = round(max(lines[li - 1].start + 0.25, lines[li].start - 0.04), 3)

    ratio = len(anchors) / float(max(1, n_w))
    return lines, {
        "mode": "ai_plain",
        "matched_word_ratio": round(ratio, 3),
        "matched_lines": matched_lines,
        "total_lines": len(lines),
        "note": f"AI tạo mốc cho lời thô ({int(round(ratio * 100))}% từ khớp)",
    }


def transcribe_lyrics_fallback(
    audio_path: Path,
    audio_dur: float,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[list[LyricLine], dict]:
    """Fallback cấp cuối: AI nghe và chép lời kèm mốc thời gian cho bài chưa có trên mạng."""
    asr_words = transcribe_audio_words(audio_path, prompt_hint="", audio_dur=audio_dur, progress_cb=progress_cb)
    if len(asr_words) < 4:
        return [], {"mode": "none", "note": "AI không chép được lời"}

    lines: list[LyricLine] = []
    bucket: list[dict] = []

    def _flush():
        nonlocal bucket
        if not bucket:
            return
        text = " ".join(x["w"] for x in bucket).strip()
        # Lọc câu lặp ảo giác kiểu "cảm ơn các bạn đã theo dõi" hoặc 1 từ lặp liên tiếp
        low = text.lower()
        if any(bad in low for bad in ("subscribe", "đăng ký kênh", "hãy đăng ký", "cảm ơn các bạn đã xem")):
            bucket = []
            return
        if lines and _norm_tok(lines[-1].text) == _norm_tok(text) and len(bucket) <= 2:
            bucket = []
            return
        ws = [LyricWord(start=float(x["s"]), end=float(x["e"]), text=x["w"]) for x in bucket]
        lines.append(
            LyricLine(
                start=round(ws[0].start, 3),
                end=round(max(ws[-1].end, ws[0].start + 0.35), 3),
                text=text,
                words=ws,
                has_word_ts=True,
            )
        )
        bucket = []

    for aw in asr_words:
        if bucket:
            gap = float(aw["s"]) - float(bucket[-1]["e"])
            prev_w = bucket[-1]["w"]
            if gap > 0.55 or len(bucket) >= 10 or (len(bucket) >= 4 and prev_w.endswith((".", "?", "!", "…"))):
                _flush()
        bucket.append(aw)
    _flush()

    return lines, {
        "mode": "ai_asr",
        "total_lines": len(lines),
        "note": f"AI tự nghe chép lời ({len(lines)} câu)",
    }
