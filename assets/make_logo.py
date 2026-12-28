from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = Path(__file__).resolve().parent
SIZE = 1024


def create_squircle_mask(size: int, margin: int = 56, radius: int = 230) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([margin, margin, size - margin, size - margin], radius=radius, fill=255)
    return mask


def create_gradient_bg(size: int) -> Image.Image:
    """Gradient hiện đại: Hồng TikTok (#FF3B6B) -> Tím (#A855F7) -> Xanh lam (#2563EB)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1.0)
    t = np.clip(0.55 * xx + 0.55 * yy - 0.05, 0.0, 1.0)

    c1 = np.array([255.0, 59.0, 107.0])   # #FF3B6B
    c2 = np.array([152.0, 74.0, 245.0])   # #984AF5
    c3 = np.array([37.0, 99.0, 235.0])    # #2563EB

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    m1 = t < 0.52
    u1 = (t / 0.52)[..., None]
    u2 = ((t - 0.52) / 0.48)[..., None]
    rgb = np.where(m1[..., None], c1 * (1 - u1) + c2 * u1, c2 * (1 - u2) + c3 * u2)

    # Điểm sáng góc trên trái tạo chiều sâu kính mượt
    glow = np.exp(-(((xx - 0.22) ** 2 + (yy - 0.18) ** 2) / 0.14))[..., None]
    rgb = np.clip(rgb + glow * 42.0, 0, 255)

    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


def draw_icon_symbol(canvas: Image.Image) -> None:
    """Vẽ biểu tượng nốt nhạc + sóng lời tối giản màu trắng tinh khiết với bóng mềm."""
    sym = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(sym)

    # 3 vạch sóng lời tối giản bên trái/phải cân đối với nốt nhạc
    # Nốt nhạc đôi hiện đại ở trung tâm
    head_l = [285, 610, 445, 745]
    head_r = [555, 550, 715, 685]
    d.ellipse(head_l, fill=(255, 255, 255, 255))
    d.ellipse(head_r, fill=(255, 255, 255, 255))

    # Thân nốt nhạc
    d.rounded_rectangle([395, 315, 445, 675], radius=22, fill=(255, 255, 255, 255))
    d.rounded_rectangle([665, 255, 715, 615], radius=22, fill=(255, 255, 255, 255))

    # Thanh nối nghiêng (beam) bo tròn 4 góc sắc nét
    beam_pts = [(395, 310), (715, 240), (715, 325), (395, 395)]
    d.polygon(beam_pts, fill=(255, 255, 255, 255))
    d.rounded_rectangle([395, 310, 445, 395], radius=16, fill=(255, 255, 255, 255))
    d.rounded_rectangle([665, 240, 715, 325], radius=16, fill=(255, 255, 255, 255))

    # 2 vạch lời nhạc tinh tế phía dưới trái/phải tạo nhận diện Lyric Studio
    d.rounded_rectangle([240, 440, 340, 476], radius=18, fill=(255, 255, 255, 215))
    d.rounded_rectangle([270, 504, 340, 540], radius=18, fill=(255, 255, 255, 165))

    # Bóng mềm dưới biểu tượng
    alpha = sym.split()[3]
    shadow = Image.new("RGBA", (SIZE, SIZE), (25, 10, 60, 0))
    shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(radius=22)))
    sh_arr = np.array(shadow, dtype=np.uint8)
    sh_arr[:, :, 3] = (sh_arr[:, :, 3].astype(np.float32) * 0.42).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(sh_arr, mode="RGBA"), dest=(0, 18))
    canvas.alpha_composite(sym)


def main():
    bg = create_gradient_bg(SIZE).convert("RGBA")
    mask = create_squircle_mask(SIZE, margin=52, radius=235)

    # Viền sáng kính mỏng xung quanh squircle
    border_layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border_layer)
    bd.rounded_rectangle([54, 54, SIZE - 54, SIZE - 54], radius=233, outline=(255, 255, 255, 72), width=6)

    # Ánh sáng nhẹ phía trên bên trong icon
    highlight = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    hd = ImageDraw.Draw(highlight)
    hd.ellipse([90, -140, SIZE - 90, 420], fill=(255, 255, 255, 36))
    highlight = highlight.filter(ImageFilter.GaussianBlur(radius=30))

    bg.alpha_composite(highlight)
    bg.alpha_composite(border_layer)

    canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    canvas.paste(bg, (0, 0), mask=mask)
    draw_icon_symbol(canvas)

    logo_512 = canvas.resize((512, 512), Image.Resampling.LANCZOS)
    logo_512.save(OUT_DIR / "logo.png", format="PNG")

    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    canvas.save(OUT_DIR / "app.ico", format="ICO", sizes=ico_sizes)
    print("Generated assets/logo.png and assets/app.ico OK")


if __name__ == "__main__":
    main()
