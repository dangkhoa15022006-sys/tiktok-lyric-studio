# TikTok Lyric Studio

Ứng dụng Windows tạo video lời bài hát chạy kiểu Apple Music / Aeri (**1080p • 60fps • GPU NVENC / CPU x264**) hoàn toàn tự động dưới nền.

## Video Demo

https://github.com/user-attachments/assets/c07d0393-aded-4e74-81ed-1c945ef47155

> [Tải bản Demo gốc chất lượng cao (1080p • 60fps • 49 MB)](https://github.com/dangkhoa15022006-sys/tiktok-lyric-studio/releases/download/v1.3.1/TikTokLyricStudio_Demo_v2_16x9.mp4)

## Tính năng chính
- **Tạo hàng loạt tự động:** Dán tên bài hát, link YouTube / YouTube Music (tự lọc bỏ `&list=RD...` Radio Mix) hoặc cả link Playlist.
- **Khớp lời 3 tầng (Forced Alignment v2 — v1.3.1):**
  1. **Tự tìm bản Album Audio chuẩn:** Đối chiếu thời lượng với LRCLIB cho mọi link MV / TV Show / sân khấu (bỏ qua nếu bạn chủ động chọn Cover/Remix/Lofi).
  2. **AI Căn Khớp Từng Chữ (`faster-whisper`):** Tự nhận diện ngôn ngữ từ văn bản lời (`vi`, `en`, `ko`, `ja`, `zh`), kết hợp Whisper cross-attention DTW với **ASR-Snap**, khóa cứng ranh giới cửa sổ chống tràn mép và phân giải va chạm 2 chiều chống nén câu; tự lọc dòng credit/metadata rác (`作曲`, `Sáng tác:...`).
  3. **Hỗ trợ lời thô & bài chưa có lời:** Tự gắn mốc thời gian cho `plainLyrics` trên LRCLIB, hoặc tự nghe chép lời bằng AI nếu bài mới chưa có trên mạng.
- **Cắt đoạn nổi bật & Quay Full bài (`00:00 → hết`):** Hỗ trợ xuất cả đoạn highlight (mở rộng tối đa 180s) lẫn quay trọn bài (`full_song_lyric.mp4`, `1080p • 60fps`) ở cả hai tab **Chạy Tự Động** và **Chọn Đoạn Thủ Công**.
- **Chọn đoạn thủ công:** Xem toàn bộ lời có mốc thời gian, click chọn nhanh đoạn cắt hoặc chỉnh lệch lời theo giây.
- **Desktop App Native:** Cửa sổ riêng có logo (`pywebview` + WebView2), tự thu gọn xuống khay hệ thống khi đang render, chống mở trùng nhiều cửa sổ.
- **Quét mã QR tải về điện thoại qua Wi-Fi:** Tải thẳng file `.mp4` gốc không nén kèm caption về iPhone/Android.
- **Quản lý gọn gàng:** Dọn tác vụ đã xong/lỗi trong **Hàng đợi xử lý**, dọn video xuống **Lịch sử** (không xóa file), chọn thư mục lưu tùy ý, tự dọn `_cache` cũ hơn 7 ngày.

## Cài đặt nhanh (Online Setup nhẹ gọn)
Tải file **`TikTokLyricStudio-Setup-1.3.1.exe`** từ mục [Releases](https://github.com/dangkhoa15022006-sys/tiktok-lyric-studio/releases) rồi chạy cài đặt (`Next → Create a desktop shortcut → Install`).

Khi bấm **Install**, bộ cài **tự động kiểm tra và tải phần còn thiếu** (bạn không cần cài tay bất kỳ thứ gì):
- **FFmpeg & FFprobe** (bản GPL shared, hỗ trợ cả `h264_nvenc` và `libx264`)
- **Node.js** (để `yt-dlp` tải ổn định từ YouTube)
- **Microsoft Edge WebView2 Runtime** (chỉ tải nếu máy Windows 10 chưa có)
- Model AI Whisper `small` (~244 MB) sẽ tự tải 1 lần vào `%APPDATA%\TikTokLyricStudio\models\` khi bạn render lần đầu tiên và được lưu dùng lại cho mọi bài sau.

Không cần quyền Administrator, có tùy chọn tạo shortcut ngoài Desktop và gỡ cài đặt sạch trong Windows Settings.

## Chạy từ mã nguồn
```bash
pip install -r requirements.txt
python assets/make_logo.py
python desktop_app.py
```

## Tự đóng gói bộ cài Setup (`.exe`)
Cài [Inno Setup 6](https://jrsoftware.org/isinfo.php), sau đó chạy `build_exe.bat`.
Bộ cài sẽ được xuất tại `dist/TikTokLyricStudio-Setup-1.3.1.exe`.

## GitHub Actions
Đẩy tag `v*` (hoặc bấm **Run workflow** trong tab Actions) để GitHub tự build PyInstaller, biên dịch Inno Setup và xuất artifact `TikTokLyricStudio-Setup-*.exe`.
