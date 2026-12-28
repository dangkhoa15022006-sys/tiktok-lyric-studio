# TikTok Lyric Studio

Ứng dụng Windows tạo video lời bài hát chạy kiểu Apple Music / Aeri (**1080p • 60fps • GPU NVENC**) hoàn toàn tự động dưới nền.

## Tính năng chính
- **Tạo hàng loạt tự động:** Dán tên bài hát, link YouTube / YouTube Music hoặc cả link Playlist.
- **Tự tìm bản Album Audio chuẩn:** Đối chiếu thời lượng với LRCLIB để tránh lệch lời trên MV có intro, đồng thời chặn chuyển nhầm sang bản Lofi/Remix/Cover/Live.
- **Adaptive Tempo (`p40`):** Tự học tốc độ hát của từng bài để nhịp chạy từng chữ đều và mượt hơn (có tùy chọn chuyển sang chế độ **Trọn câu**).
- **Chọn đoạn thủ công:** Xem toàn bộ lời có mốc thời gian, click chọn nhanh đoạn cắt hoặc chỉnh lệch lời theo giây.
- **Desktop App Native:** Cửa sổ riêng có logo (`pywebview` + WebView2), tự thu gọn xuống khay hệ thống khi đang render, chống mở trùng nhiều cửa sổ.
- **Quét mã QR tải về điện thoại qua Wi-Fi:** Tải thẳng file `.mp4` gốc không nén kèm caption về iPhone/Android.
- **Quản lý gọn gàng:** Dọn danh sách vào mục **Lịch sử** (không xóa file), chọn thư mục lưu tùy ý, tự dọn bộ nhớ tạm `_cache` cũ hơn 7 ngày.

## Yêu cầu hệ thống
- Windows 10/11 (có sẵn WebView2 Runtime).
- **FFmpeg** (có `ffmpeg` và `ffprobe` trong `PATH`).
- **Node.js** (khuyến nghị để `yt-dlp` tải ổn định từ YouTube).
- GPU NVIDIA (tùy chọn — nếu không có NVENC app tự chuyển sang `libx264`).

## Chạy từ mã nguồn
```bash
pip install -r requirements.txt
python assets/make_logo.py
python desktop_app.py
```

## Đóng gói file `.exe` Windows
Chạy file `build_exe.bat` hoặc lệnh:
```bash
pyinstaller --noconfirm --clean TikTokLyricStudio.spec
```
File thực thi sẽ nằm tại `dist/TikTokLyricStudio/TikTokLyricStudio.exe`.

## GitHub Actions
Đẩy tag `v1.0.0` (hoặc bấm **Run workflow** trong tab Actions) để GitHub tự build và xuất gói `TikTokLyricStudio-Windows-x64.zip`.
