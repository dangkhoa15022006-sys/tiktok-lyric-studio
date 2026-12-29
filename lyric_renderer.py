from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app_paths import get_no_window_flags
from lyrics_fetcher import LyricLine, LyricWord

W, H = 1920, 1080
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_SEMI = r"C:\Windows\Fonts\seguisb.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"

# Bố cục tái tạo khung Aeri Apple Music (16:9 1920x1080)
CARD_X = 88
CARD_Y = 152
CARD_W = 636
ART_H = 636
INFO_H = 138
CARD_H = ART_H + INFO_H
CARD_RADIUS = 28

LYRIC_X = 824
LYRIC_MAX_W = 996
LYRIC_ANCHOR_Y = 265
LYRIC_FONT_SIZE = 50
SUBLINE_STEP = 66
LINE_GAP = 40

# Mép mờ trên / dưới khu vực lời
TOP_FADE_END = 120
BOT_FADE_START = 950

# Nền ambient lớn hơn khung nhìn để trượt mượt mà KHÔNG bao giờ có vệt seam chữ nhật
AMB_WIN_W, AMB_WIN_H = 320, 180
AMB_PAD_X, AMB_PAD_Y = 80, 45
AMB_FULL_W = AMB_WIN_W + AMB_PAD_X * 2   # 480
AMB_FULL_H = AMB_WIN_H + AMB_PAD_Y * 2   # 270


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    best = ell
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ell
        if draw.textlength(cand, font=font) <= max_w:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _build_ambient_bases(cover_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo sẵn 2 lớp màu mờ cỡ lớn (480x270) + vignette (320x180) để crop cửa sổ trượt KHÔNG seam."""
    with Image.open(cover_path) as im:
        base = im.convert("RGB")
        base_sat = ImageEnhance.Color(base).enhance(1.55)
        big1 = (
            base_sat.resize((AMB_FULL_W, AMB_FULL_H), Image.Resampling.LANCZOS)
            .filter(ImageFilter.GaussianBlur(radius=48))
        )
        big2 = (
            base_sat.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            .rotate(18, resample=Image.Resampling.BILINEAR)
            .resize((AMB_FULL_W, AMB_FULL_H), Image.Resampling.LANCZOS)
            .filter(ImageFilter.GaussianBlur(radius=54))
        )

    a1 = np.array(big1, dtype=np.float32) * 0.44
    a2 = np.array(big2, dtype=np.float32) * 0.34

    yy, xx = np.mgrid[0:AMB_WIN_H, 0:AMB_WIN_W]
    nx = (xx / (AMB_WIN_W - 1.0)) * 2.0 - 1.0
    ny = (yy / (AMB_WIN_H - 1.0)) * 2.0 - 1.0
    dist = np.sqrt(nx * nx * 0.85 + ny * ny)
    vig = np.clip(1.06 - 0.36 * (dist ** 1.7), 0.45, 1.0).astype(np.float32)[..., None]

    return a1, a2, vig


def _render_ambient_pil(a1: np.ndarray, a2: np.ndarray, vig: np.ndarray, t: float) -> Image.Image:
    """Cắt cửa sổ trượt trên nền lớn 480x270 (không np.roll -> sạch 100% không có seam)."""
    dx1 = int(round(math.sin(t * 0.14) * 40))
    dy1 = int(round(math.cos(t * 0.11) * 26))
    dx2 = int(round(math.cos(t * 0.12 + 1.2) * 40))
    dy2 = int(round(math.sin(t * 0.16 + 0.5) * 26))

    x1 = AMB_PAD_X + dx1
    y1 = AMB_PAD_Y + dy1
    x2 = AMB_PAD_X + dx2
    y2 = AMB_PAD_Y + dy2

    s1 = a1[y1 : y1 + AMB_WIN_H, x1 : x1 + AMB_WIN_W]
    s2 = a2[y2 : y2 + AMB_WIN_H, x2 : x2 + AMB_WIN_W]

    blend = 0.5 + 0.16 * math.sin(t * 0.22)
    low = (s1 * (1.0 - blend * 0.55) + s2 * (0.45 + blend * 0.35)) * vig
    low = np.clip(low * 0.94 + 6.0, 0, 255).astype(np.uint8)
    return Image.fromarray(low, mode="RGB").resize((W, H), Image.Resampling.BILINEAR)


def _build_album_card(cover_path: Path, title: str, artist: str) -> tuple[Image.Image, int, int]:
    """Pre-render thẻ album bên trái dạng PIL RGBA (đổ bóng mềm, bo góc, hộp kính mờ, tên bài & ca sĩ)."""
    pad = 48
    pw = CARD_W + pad * 2
    ph = CARD_H + pad * 2
    px0 = CARD_X - pad
    py0 = CARD_Y - pad

    canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))

    shadow = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle([pad, pad + 12, pad + CARD_W, pad + CARD_H + 12], radius=CARD_RADIUS, fill=(0, 0, 0, 125))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    canvas.alpha_composite(shadow)

    card_inner = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(card_inner)
    idraw.rounded_rectangle([0, 0, CARD_W, CARD_H], radius=CARD_RADIUS, fill=(18, 18, 24, 195))

    with Image.open(cover_path) as cov:
        art = cov.convert("RGB").resize((CARD_W, ART_H), Image.Resampling.LANCZOS)
    card_inner.paste(art.convert("RGBA"), (0, 0))

    grad_h = 56
    grad = np.zeros((grad_h, CARD_W, 4), dtype=np.uint8)
    grad[:, :, 3] = np.linspace(0, 115, grad_h, dtype=np.uint8)[:, None]
    card_inner.alpha_composite(Image.fromarray(grad, mode="RGBA"), dest=(0, ART_H - grad_h))

    bar_x, bar_y, bar_w, bar_h = 28, ART_H - 20, CARD_W - 56, 5
    idraw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=3, fill=(255, 255, 255, 78))

    f_title = ImageFont.truetype(FONT_BOLD, 27)
    f_artist = ImageFont.truetype(FONT_REG, 22)
    t_str = _truncate_text(idraw, title, f_title, CARD_W - 56)
    a_str = _truncate_text(idraw, artist or " ", f_artist, CARD_W - 56)
    idraw.text((28, ART_H + 28), t_str, font=f_title, fill=(255, 255, 255, 248))
    idraw.text((28, ART_H + 72), a_str, font=f_artist, fill=(255, 255, 255, 178))

    idraw.rounded_rectangle([0, 0, CARD_W - 1, CARD_H - 1], radius=CARD_RADIUS, outline=(255, 255, 255, 42), width=1)

    card_mask = Image.new("L", (CARD_W, CARD_H), 0)
    ImageDraw.Draw(card_mask).rounded_rectangle([0, 0, CARD_W, CARD_H], radius=CARD_RADIUS, fill=255)

    masked_card = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    masked_card.paste(card_inner, (0, 0), mask=card_mask)
    canvas.alpha_composite(masked_card, dest=(pad, pad))

    return canvas, px0, py0


def _build_watermark(text: str) -> Optional[tuple[Image.Image, int, int]]:
    wm = (text or "").strip()
    if not wm:
        return None
    font = ImageFont.truetype(FONT_SEMI, 26)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw = int(math.ceil(tmp.textlength(wm, font=font))) + 24
    th = 48
    img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((12, 8), wm, font=font, fill=(0, 0, 0, 100))
    img = img.filter(ImageFilter.GaussianBlur(radius=2))
    d = ImageDraw.Draw(img)
    d.text((10, 6), wm, font=font, fill=(255, 255, 255, 128))
    return img, W - tw - 48, H - th - 36


@dataclass
class SubLineWord:
    x0: float
    x1: float
    start: float
    end: float


@dataclass
class PreRenderedLine:
    line: LyricLine
    height: int
    box_w: int
    box_h: int
    sub_heights: list[tuple[int, int]]
    sub_words: list[list[SubLineWord]]
    lit_alpha: np.ndarray              # uint8 (box_h, box_w)
    dim_alpha: np.ndarray              # uint8 (box_h, box_w)
    blur_alphas: dict[str, Image.Image]  # mode "L" cho Pillow paste tốc độ C
    blur_arrays: dict[str, np.ndarray]   # uint8 cho trường hợp giao mép fade trên/dưới
    pad_x: int
    pad_y: int


def _wrap_lyric_line(words: list[LyricWord], font: ImageFont.FreeTypeFont, max_w: int) -> list[list[LyricWord]]:
    if not words:
        return []
    dummy = ImageDraw.Draw(Image.new("L", (10, 10)))
    space_w = dummy.textlength(" ", font=font)
    rows: list[list[LyricWord]] = []
    cur_row: list[LyricWord] = []
    cur_w = 0.0

    for w in words:
        ww = dummy.textlength(w.text, font=font)
        add_w = ww if not cur_row else (space_w + ww)
        if cur_row and cur_w + add_w > max_w:
            rows.append(cur_row)
            cur_row = [w]
            cur_w = ww
        else:
            cur_row.append(w)
            cur_w += add_w
    if cur_row:
        rows.append(cur_row)
    return rows


def _prerender_lyric_line(line: LyricLine, font: ImageFont.FreeTypeFont) -> PreRenderedLine:
    """Pre-render 1 kênh alpha (mode 'L') cắt sát bounding box thực của từng câu hát."""
    rows = _wrap_lyric_line(line.words, font, LYRIC_MAX_W)
    pad_x = 18
    pad_y = 14
    n_rows = max(1, len(rows))
    text_h = n_rows * SUBLINE_STEP
    ch = text_h + pad_y * 2

    dummy = ImageDraw.Draw(Image.new("L", (10, 10)))
    space_w = dummy.textlength(" ", font=font)

    # Tính trước tọa độ từng từ để cắt sát chiều rộng box_w
    sub_heights: list[tuple[int, int]] = []
    sub_words: list[list[SubLineWord]] = []
    draw_cmds: list[tuple[float, float, str]] = []
    max_x1 = float(pad_x + 40)

    for r_idx, row in enumerate(rows):
        y_top = pad_y + r_idx * SUBLINE_STEP
        sub_heights.append((max(0, y_top - 4), min(ch, y_top + SUBLINE_STEP - 4)))
        cur_x = float(pad_x)
        sw_row: list[SubLineWord] = []
        for wi, w in enumerate(row):
            ww = float(dummy.textlength(w.text, font=font))
            draw_cmds.append((cur_x, y_top, w.text))
            sw_row.append(SubLineWord(x0=cur_x, x1=cur_x + ww, start=w.start, end=w.end))
            max_x1 = max(max_x1, cur_x + ww)
            cur_x += ww + (space_w if wi + 1 < len(row) else 0.0)
        sub_words.append(sw_row)

    tight_w = min(LYRIC_MAX_W + pad_x * 2, int(math.ceil(max_x1)) + pad_x + 8)
    base_L = Image.new("L", (tight_w, ch), 0)
    d = ImageDraw.Draw(base_L)
    for cx, cy, txt in draw_cmds:
        d.text((cx, cy), txt, font=font, fill=255)

    # lit_alpha: trắng 100% + glow nhẹ tinh tế
    glow_arr = np.array(base_L.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.uint16)
    base_arr = np.array(base_L, dtype=np.uint16)
    lit_alpha = np.clip(base_arr + (glow_arr * 72 >> 8), 0, 255).astype(np.uint8)

    # dim_alpha: phần chưa hát trong câu active (sắc nét ~42%)
    dim_alpha = ((base_arr * 107) >> 8).astype(np.uint8)

    blur_alphas: dict[str, Image.Image] = {}
    blur_arrays: dict[str, np.ndarray] = {}
    specs = {
        "past": (61, 1.4),     # ~24%
        "near1": (108, 1.1),   # ~42%
        "near2": (76, 2.7),    # ~30%
        "near3": (51, 4.8),    # ~20%
        "far": (33, 7.2),      # ~13%
    }
    for key, (mul256, rad) in specs.items():
        b_im = base_L.filter(ImageFilter.GaussianBlur(radius=rad))
        b_arr = ((np.array(b_im, dtype=np.uint16) * mul256) >> 8).astype(np.uint8)
        blur_arrays[key] = b_arr
        blur_alphas[key] = Image.fromarray(b_arr, mode="L")

    return PreRenderedLine(
        line=line,
        height=text_h,
        box_w=tight_w,
        box_h=ch,
        sub_heights=sub_heights,
        sub_words=sub_words,
        lit_alpha=lit_alpha,
        dim_alpha=dim_alpha,
        blur_alphas=blur_alphas,
        blur_arrays=blur_arrays,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def _build_edge_fade_u16() -> np.ndarray:
    mask = np.full(H, 256, dtype=np.float32)
    mask[:TOP_FADE_END] = (np.linspace(0.0, 1.0, TOP_FADE_END, dtype=np.float32) ** 1.3) * 256.0
    tail = H - BOT_FADE_START
    mask[BOT_FADE_START:] = (np.linspace(1.0, 0.0, tail, dtype=np.float32) ** 1.3) * 256.0
    return np.clip(mask, 0, 256).astype(np.uint16)


def _apply_row_fade_mask(alpha_arr: np.ndarray, y_draw: int, edge_u16: np.ndarray) -> Image.Image:
    h = alpha_arr.shape[0]
    y0 = max(0, y_draw)
    y1 = min(H, y_draw + h)
    if y1 <= y0:
        return Image.fromarray(np.zeros_like(alpha_arr), mode="L")
    out = alpha_arr.copy()
    if y_draw < 0:
        out[: -y_draw] = 0
    if y_draw + h > H:
        out[H - y_draw :] = 0
    sl_out = out[y0 - y_draw : y1 - y_draw]
    out[y0 - y_draw : y1 - y_draw] = ((sl_out.astype(np.uint16) * edge_u16[y0:y1, None]) >> 8).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def _compute_active_alpha(pr: PreRenderedLine, song_t: float, lyric_style: str = "karaoke") -> np.ndarray:
    """Tính kênh alpha 2D (uint8) cho câu active: 'karaoke' (từng chữ + lead sớm +0.14s) hoặc 'line' (sáng cả dòng)."""
    lit = pr.lit_alpha
    dim = pr.dim_alpha

    if lyric_style == "line":
        dt = song_t + 0.14 - pr.line.start
        if dt >= 0.22:
            return lit
        frac = max(0.0, dt / 0.22)
        f_u16 = int(round(_ease_out_cubic(frac) * 256.0))
        return ((lit.astype(np.uint16) * f_u16 + dim.astype(np.uint16) * (256 - f_u16)) >> 8).astype(np.uint8)

    # Karaoke word-sweep: từ đã có mốc AI Forced-Align/word-level dùng lead siêu nhỏ +0.02s, Standard LRC dùng +0.08s
    sweep_t = (song_t + 0.02) if pr.line.has_word_ts else (song_t + 0.08)
    out = dim.copy()
    w = pr.box_w
    soft_px = 34.0
    xs = np.arange(w, dtype=np.float32)

    for (y0, y1), sw_row in zip(pr.sub_heights, pr.sub_words):
        if not sw_row or y1 <= y0:
            continue
        if sweep_t >= sw_row[-1].end:
            out[y0:y1] = lit[y0:y1]
            continue
        if sweep_t < sw_row[0].start:
            continue

        sweep_x = sw_row[0].x0
        for sw in sw_row:
            if sweep_t >= sw.end:
                sweep_x = sw.x1
            elif sweep_t >= sw.start:
                frac = (sweep_t - sw.start) / max(0.05, sw.end - sw.start)
                sweep_x = sw.x0 + (sw.x1 - sw.x0) * frac
                break
            else:
                break

        m_u16 = (np.clip((sweep_x + soft_px * 0.5 - xs) / soft_px, 0.0, 1.0) * 256.0).astype(np.uint16)
        inv_u16 = 256 - m_u16
        out[y0:y1] = (
            (lit[y0:y1].astype(np.uint16) * m_u16[None, :] + out[y0:y1].astype(np.uint16) * inv_u16[None, :]) >> 8
        ).astype(np.uint8)

    return out


def _draw_breathing_dots(frame_pil: Image.Image, y_pos: int, t: float) -> None:
    d = ImageDraw.Draw(frame_pil, "RGBA")
    dot_r = 9
    spacing = 34
    base_x = LYRIC_X + 20
    cy = y_pos + 24
    for idx in range(3):
        phase = t * 2.8 - idx * 0.55
        alpha = int(85 + 150 * (0.5 + 0.5 * math.sin(phase)))
        cx = base_x + idx * spacing
        d.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(255, 255, 255, alpha))


def _open_ffmpeg_pipe(
    audio_path: Path,
    output_path: Path,
    start: float,
    dur: float,
    fps: int,
    cfg: dict,
    use_nvenc: bool,
) -> subprocess.Popen:
    fade = min(float(cfg.get("fade_sec", 0.7)), max(0.1, dur / 4.0))
    fade_out_st = max(0.0, dur - fade)
    af = (
        f"atrim=start={start:.3f}:duration={dur:.3f},asetpts=PTS-STARTPTS,"
        f"afade=t=in:st=0:d={fade:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade:.2f}"
    )
    audio_br = str(cfg.get("audio_bitrate", "320k"))
    cq = int(cfg.get("nvenc_cq", 18))

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-af",
        af,
        "-t",
        f"{dur:.3f}",
    ]
    if use_nvenc:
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
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=get_no_window_flags())


def render_lyric_clip(
    audio_path: Path,
    cover_path: Path,
    title: str,
    artist: str,
    song_duration: float,
    lines: list[LyricLine],
    start: float,
    end: float,
    output_path: Path,
    cfg: dict,
    watermark_text: str = "",
    progress_cb: Optional[Callable[[float], None]] = None,
) -> bool:
    """Render 1 clip MP4 1920x1080 @ 60fps phong cách Aeri Apple Music (tối ưu C-level Pillow + NVENC)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = int(cfg.get("headless_fps", 60))
    lyric_style = str(cfg.get("lyric_style", "karaoke")).lower()
    if lyric_style not in ("karaoke", "line"):
        lyric_style = "karaoke"
    scroll_dur = 0.38
    dur = max(1.0, end - start)
    total_frames = max(1, int(round(dur * fps)))
    fade = min(float(cfg.get("fade_sec", 0.7)), max(0.1, dur / 4.0))

    # 1. Pre-render tài nguyên tĩnh 1 lần duy nhất
    a1, a2, vig = _build_ambient_bases(cover_path)
    card_pil, card_px0, card_py0 = _build_album_card(cover_path, title, artist)
    wm_data = _build_watermark(watermark_text)
    edge_u16 = _build_edge_fade_u16()

    first_rel = 0
    for idx, ln in enumerate(lines):
        if ln.end >= start:
            first_rel = max(0, idx - 3)
            break
    last_rel = len(lines)
    for idx, ln in enumerate(lines):
        if ln.start > end + 8.0:
            last_rel = min(len(lines), idx + 7)
            break
    subset = lines[first_rel:last_rel]
    if not subset:
        subset = lines[: min(10, len(lines))]

    font_lyric = ImageFont.truetype(FONT_BOLD, LYRIC_FONT_SIZE)
    pr_lines = [_prerender_lyric_line(ln, font_lyric) for ln in subset]

    cum_y: list[float] = []
    cy = 0.0
    for pr in pr_lines:
        cum_y.append(cy)
        cy += pr.height + LINE_GAP

    bar_x = CARD_X + 28
    bar_y = CARD_Y + ART_H - 20
    bar_w = CARD_W - 56
    bar_h = 5

    def _run_encode(use_nvenc: bool) -> tuple[bool, str]:
        proc = _open_ffmpeg_pipe(audio_path, output_path, start, dur, fps, cfg, use_nvenc=use_nvenc)
        assert proc.stdin is not None

        prev_active = -1
        scroll_from = 0.0
        scroll_to = 0.0
        scroll_start_t = start

        init_idx = 0
        for i, pr in enumerate(pr_lines):
            if pr.line.start <= start + 0.15:
                init_idx = i
        if pr_lines:
            scroll_from = cum_y[init_idx]
            scroll_to = cum_y[init_idx]
            prev_active = init_idx

        cached_bg_with_card: Optional[Image.Image] = None

        try:
            for f_idx in range(total_frames):
                local_t = f_idx / float(fps)
                song_t = start + local_t

                active_idx = -1
                if pr_lines:
                    for i, pr in enumerate(pr_lines):
                        lead = 0.03 if pr.line.has_word_ts else 0.08
                        if pr.line.start <= song_t + lead:
                            active_idx = i
                        else:
                            break

                in_intro_wait = False
                if active_idx == -1 and pr_lines:
                    if pr_lines[0].line.start - song_t > 1.8:
                        in_intro_wait = True
                    target_idx = 0
                else:
                    target_idx = max(0, active_idx)

                if target_idx != prev_active and pr_lines:
                    dt_prev = (song_t - scroll_start_t) / scroll_dur
                    cur_pos = scroll_from + (scroll_to - scroll_from) * _ease_out_cubic(dt_prev)
                    scroll_from = cur_pos
                    scroll_to = cum_y[target_idx]
                    scroll_start_t = song_t
                    prev_active = target_idx

                scroll_y = scroll_from + (scroll_to - scroll_from) * _ease_out_cubic((song_t - scroll_start_t) / scroll_dur)

                # 1. Cache nền ambient + thẻ album mỗi 3 frame (nền trôi rất chậm -> vẫn mượt y hệt 60fps)
                if cached_bg_with_card is None or (f_idx % 3 == 0):
                    bg_pil = _render_ambient_pil(a1, a2, vig, song_t)
                    bg_pil.paste(card_pil, (card_px0, card_py0), card_pil)
                    if wm_data is not None:
                        bg_pil.paste(wm_data[0], (wm_data[1], wm_data[2]), wm_data[0])
                    cached_bg_with_card = bg_pil

                frame_pil = cached_bg_with_card.copy()

                # 2. Thanh progress bar trắng mảnh
                if song_duration > 0:
                    ratio = max(0.0, min(1.0, song_t / song_duration))
                    fill_w = max(4, int(round(bar_w * ratio)))
                    ImageDraw.Draw(frame_pil).rounded_rectangle(
                        [bar_x, bar_y, bar_x + fill_w, bar_y + bar_h],
                        radius=2,
                        fill=(255, 255, 255),
                    )

                # 3. Lời bài hát bên phải (paste kênh alpha L tốc độ C)
                if in_intro_wait:
                    _draw_breathing_dots(frame_pil, LYRIC_ANCHOR_Y - 12, song_t)

                base_offset = LYRIC_ANCHOR_Y - scroll_y + (58 if in_intro_wait else 0)
                for i, pr in enumerate(pr_lines):
                    y_draw = int(round(base_offset + cum_y[i])) - pr.pad_y
                    if y_draw + pr.box_h < 0 or y_draw >= H:
                        continue
                    x_draw = LYRIC_X - pr.pad_x
                    touches_edge = (y_draw < TOP_FADE_END) or (y_draw + pr.box_h > BOT_FADE_START)

                    if i == active_idx and not in_intro_wait:
                        in_interlude = (
                            song_t > pr.line.end + 1.5
                            and (i + 1 >= len(pr_lines) or pr_lines[i + 1].line.start - song_t > 1.8)
                        )
                        if in_interlude:
                            mask_im = _apply_row_fade_mask(pr.blur_arrays["past"], y_draw, edge_u16) if touches_edge else pr.blur_alphas["past"]
                        else:
                            act_arr = _compute_active_alpha(pr, song_t, lyric_style=lyric_style)
                            mask_im = _apply_row_fade_mask(act_arr, y_draw, edge_u16) if touches_edge else Image.fromarray(act_arr, mode="L")
                        frame_pil.paste((255, 255, 255), (x_draw, y_draw), mask_im)
                    else:
                        dist = i - target_idx
                        if dist < 0:
                            state_key = "past"
                        elif dist <= 1:
                            state_key = "near1"
                        elif dist == 2:
                            state_key = "near2"
                        elif dist == 3:
                            state_key = "near3"
                        else:
                            state_key = "far"

                        if touches_edge:
                            mask_im = _apply_row_fade_mask(pr.blur_arrays[state_key], y_draw, edge_u16)
                        else:
                            mask_im = pr.blur_alphas[state_key]
                        frame_pil.paste((255, 255, 255), (x_draw, y_draw), mask_im)

                # 4. Fade in / Fade out đầu-cuối clip (chỉ áp dụng cho ~42 frame đầu & cuối)
                if local_t < fade:
                    mul = max(0.0, local_t / fade)
                    frame_pil = ImageEnhance.Brightness(frame_pil).enhance(mul)
                elif local_t > dur - fade:
                    mul = max(0.0, (dur - local_t) / fade)
                    frame_pil = ImageEnhance.Brightness(frame_pil).enhance(mul)

                proc.stdin.write(frame_pil.tobytes())

                if progress_cb and (f_idx % 20 == 0 or f_idx == total_frames - 1):
                    progress_cb(100.0 * (f_idx + 1) / total_frames)

            proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            ok = rc == 0 and output_path.exists() and output_path.stat().st_size > 10_000
            return ok, stderr
        except Exception as exc:
            try:
                proc.kill()
            except Exception:
                pass
            return False, str(exc)

    prefer_nvenc = bool(cfg.get("use_nvenc", True))
    if prefer_nvenc:
        ok, err = _run_encode(use_nvenc=True)
        if ok:
            return True
        print(f"  [!] h264_nvenc lỗi ({err[:160]}), chuyển sang libx264...")

    ok, err = _run_encode(use_nvenc=False)
    if not ok:
        print(f"  [X] Render thất bại: {err[:300]}")
    return ok
