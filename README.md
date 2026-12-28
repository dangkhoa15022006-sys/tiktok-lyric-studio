# TikTok Lyric Studio

Ứng dụng Windows tạo video lời bài hát chạy kiểu Apple Music / Aeri (**1080p • 60fps • GPU NVENC / CPU x264**) hoàn toàn tự động dưới nền.

## Tính năng chính
- **Tạo hàng loạt tự động:** Dán tên bài hát, link YouTube / YouTube Music hoặc cả link Playlist.
- **Tự tìm bản Album Audio chuẩn:** Đối chiếu thời lượng với LRCLIB để tránh lệch lời trên MV có intro, đồng thời chặn chuyển nhầm sang bản Lofi/Remix/Cover/Live.
- **Adaptive Tempo (`p40`):** Tự học tốc độ hát của từng bài để nhịp chạy từng chữ đều và mượt hơn (có tùy chọn chuyển sang chế độ **Trọn câu**).
- **Chọn đoạn thủ công:** Xem toàn bộ lời có mốc thời gian, click chọn nhanh đoạn cắt hoặc chỉnh lệch lời theo giây.
- **Desktop App Native:** Cửa sổ riêng có logo (`pywebview` + WebView2), tự thu gọn xuống khay hệ thống khi đang render, chống mở trùng nhiều cửa sổ.
- **Quét mã QR tải về điện thoại qua Wi-Fi:** Tải thẳng file `.mp4` gốc không nén kèm caption về iPhone/Android.
- **Quản lý gọn gàng:** Dọn danh sách vào mục **Lịch sử** (không xóa file), chọn thư mục lưu tùy ý, tự dọn bộ nhớ tạm `_cache` cũ hơn 7 ngày.

## Cài đặt nhanh (All-in-One Setup Installer)
Tải file **`TikTokLyricStudio-Setup-1.1.0.exe`** từ mục [Releases](https://github.com/dangkhoa15022006-sys/tiktok-lyric-studio/releases) rồi chạy cài đặt (`Next → Create a desktop shortcut → Install`).

Bộ cài **tích hợp sẵn toàn bộ thành phần cần thiết**, không cần cài thêm phần mềm ngoài:
- **FFmpeg & FFprobe** (bản GPL shared, hỗ trợ cả `h264_nvenc` và `libx264`)
- **Node.js** (để `yt-dlp` tải ổn định từ YouTube)
- **Tự kiểm tra Microsoft Edge WebView2 Runtime** (tự tải & cài ngầm nếu máy Windows 10 chưa có)
- Không cần quyền Administrator, có tùy chọn tạo shortcut ngoài Desktop và gỡ cài đặt sạch trong Windows Settings.

## Chạy từ mã nguồn
```bash
pip install -r requirements.txt
python assets/make_logo.py
python scripts/prepare_runtime.py
python desktop_app.py
```

## Tự đóng gói bộ cài Setup (`.exe`)
Cài [Inno Setup 6](https://jrsoftware.org/isinfo.php), sau đó chạy `build_exe.bat`.
Bộ cài sẽ được xuất tại `dist/TikTokLyricStudio-Setup-1.1.0.exe`.

## GitHub Actions
Đẩy tag `v*` (hoặc bấm **Run workflow** trong tab Actions) để GitHub tự tải runtime, build PyInstaller, biên dịch Inno Setup và xuất artifact `TikTokLyricStudio-Setup-*.exe`.
