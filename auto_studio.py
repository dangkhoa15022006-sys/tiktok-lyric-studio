from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Đảm bảo console Windows in tiếng Việt có dấu không lỗi mã hóa
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from highlight_cutter import check_ffmpeg_nvenc, fmt_mmss, get_video_duration, process_recorded_song
from obs_controller import ObsController
from smtc_watcher import AeriWatcher, TrackState

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
OBS_EXE = Path(r"C:\Program Files\obs-studio\bin\64bit\obs64.exe")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def launch_obs_if_needed(obs_ctrl: ObsController) -> bool:
    if obs_ctrl.ensure_connected():
        return True
    if not OBS_EXE.exists():
        print(f"[X] Không tìm thấy OBS tại: {OBS_EXE}")
        return False

    print("[*] OBS chưa mở hoặc chưa bật WebSocket — đang tự động mở OBS Studio...")
    subprocess.Popen(
        [str(OBS_EXE), "--disable-updater"],
        cwd=str(OBS_EXE.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(15):
        time.sleep(1.0)
        if obs_ctrl.connect():
            return True
    return False


def run_test_check(cfg: dict) -> int:
    print("=== KIỂM TRA HỆ THỐNG AERI TIKTOK AUTO STUDIO ===")
    ok_all = True

    obs_ctrl = ObsController()
    if obs_ctrl.connect():
        print(f"[✓] OBS WebSocket (localhost:4455): OK — {obs_ctrl.get_version_info()}")
        obs_ctrl.close()
    else:
        print("[X] OBS WebSocket (localhost:4455): KHÔNG KẾT NỐI ĐƯỢC")
        ok_all = False

    watcher = AeriWatcher(cfg.get("aeri_app_id", "ytm-rs.exe"))
    st = watcher.get_state()
    watcher.close()
    if st.found:
        status_txt = "Đang phát" if st.playing else "Tạm dừng"
        print(f"[✓] Aeri SMTC (ytm-rs.exe): OK — [{status_txt}] {st.title} - {st.artist} ({fmt_mmss(st.duration_sec)})")
    else:
        print("[!] Aeri SMTC (ytm-rs.exe): Chưa thấy Aeri đang mở nhạc (hãy mở app Aeri và phát thử 1 bài)")

    has_nvenc, msg = check_ffmpeg_nvenc()
    print(f"[{'✓' if has_nvenc else '!'}] FFmpeg Encoder: {msg}")
    return 0 if ok_all else 1


def _finalize_recording(
    obs_ctrl: ObsController,
    executor: ThreadPoolExecutor,
    futures: list,
    current_state: TrackState,
    started_at: float,
    cfg: dict,
) -> None:
    recorded_path = obs_ctrl.stop_recording()
    elapsed = time.time() - started_at
    min_rec = float(cfg.get("min_record_sec", 25))

    if not recorded_path:
        print("[!] OBS không trả về đường dẫn file vừa quay.")
        return

    dur = get_video_duration(recorded_path)
    actual_len = dur if dur > 0 else elapsed
    label = f"{current_state.title} - {current_state.artist}" if current_state.artist else current_state.title

    if actual_len < min_rec:
        print(f"[!] Bỏ qua '{label}' vì thời lượng quay quá ngắn ({actual_len:.1f}s < {min_rec:.0f}s — có thể bạn vừa tua/skip bài).")
        try:
            Path(recorded_path).unlink(missing_ok=True)
        except Exception:
            pass
        return

    print(f"[●] Đã quay xong '{label}' ({fmt_mmss(actual_len)}) — đang đẩy vào hàng đợi cắt highlight ngầm...")
    fut = executor.submit(
        process_recorded_song,
        recorded_path,
        current_state.title,
        current_state.artist,
        cfg,
        True,
    )
    futures.append(fut)


def run_watch(cfg: dict) -> int:
    obs_ctrl = ObsController()
    if not launch_obs_if_needed(obs_ctrl):
        print("[X] Không kết nối được OBS WebSocket. Hãy mở OBS Studio rồi chạy lại.")
        return 1

    print(f"[✓] Đã kết nối: {obs_ctrl.get_version_info()}")
    print(f"[✓] Thư mục thành phẩm: {cfg.get('output_dir')}")
    print("[*] Đang theo dõi Playlist trên Aeri (ytm-rs.exe)...")
    print("[*] Bạn chỉ cần bấm phát nhạc trên Aeri — tool sẽ tự quay & tự cắt từng bài!")
    print("[*] Nhấn Ctrl+C để dừng và xuất nốt bài đang quay.\n")

    watcher = AeriWatcher(cfg.get("aeri_app_id", "ytm-rs.exe"))
    executor = ThreadPoolExecutor(max_workers=1)
    futures: list = []

    poll = float(cfg.get("poll_interval_sec", 0.5))
    pause_stop_delay = float(cfg.get("pause_stop_delay_sec", 8))

    recording_track: TrackState | None = None
    record_started_at = 0.0
    paused_since: float | None = None
    warned_no_aeri = False

    try:
        while True:
            st = watcher.get_state()

            if not st.found:
                if not warned_no_aeri:
                    print("[!] Chưa thấy Aeri (ytm-rs.exe) phát nhạc... đang chờ.")
                    warned_no_aeri = True
                if recording_track is not None:
                    _finalize_recording(obs_ctrl, executor, futures, recording_track, record_started_at, cfg)
                    recording_track = None
                    paused_since = None
                time.sleep(poll)
                continue

            warned_no_aeri = False

            if st.playing and st.title:
                paused_since = None
                if recording_track is None:
                    # Bắt đầu quay bài mới
                    if obs_ctrl.start_recording():
                        recording_track = st
                        record_started_at = time.time()
                        label = f"{st.title} - {st.artist}" if st.artist else st.title
                        print(f"[REC] Bắt đầu quay: {label} ({fmt_mmss(st.duration_sec)})")
                elif st.key != recording_track.key:
                    # Đổi sang bài hát mới -> dừng quay bài cũ & quay ngay bài mới
                    _finalize_recording(obs_ctrl, executor, futures, recording_track, record_started_at, cfg)
                    if obs_ctrl.start_recording():
                        recording_track = st
                        record_started_at = time.time()
                        label = f"{st.title} - {st.artist}" if st.artist else st.title
                        print(f"[REC] Đổi bài! Bắt đầu quay: {label} ({fmt_mmss(st.duration_sec)})")
                    else:
                        recording_track = None
            elif recording_track is not None:
                # Nhạc tạm dừng -> đợi pause_stop_delay rồi dừng quay để không quay khoảng lặng
                if paused_since is None:
                    paused_since = time.time()
                elif time.time() - paused_since >= pause_stop_delay:
                    print(f"[*] Nhạc đã tạm dừng {pause_stop_delay:.0f}s — tự động dừng quay và xử lý bài hiện tại.")
                    _finalize_recording(obs_ctrl, executor, futures, recording_track, record_started_at, cfg)
                    recording_track = None
                    paused_since = None

            # Dọn futures đã xong
            futures = [f for f in futures if not f.done()]
            time.sleep(poll)

    except KeyboardInterrupt:
        print("\n[*] Đang dừng chế độ tự động...")
        if recording_track is not None:
            _finalize_recording(obs_ctrl, executor, futures, recording_track, record_started_at, cfg)
        if futures:
            print(f"[*] Đang chờ {len(futures)} tác vụ cắt highlight hoàn tất...")
            for f in futures:
                try:
                    f.result()
                except Exception as exc:
                    print(f"[X] Lỗi cắt nền: {exc}")
    finally:
        executor.shutdown(wait=True)
        watcher.close()
        obs_ctrl.close()

    print("[✓] Đã thoát gọn gàng.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Aeri TikTok Auto Studio — Tự động quay & cắt highlight bài hát.")
    parser.add_argument("--watch", action="store_true", help="Theo dõi Playlist trên Aeri và tự quay/cắt (mặc định)")
    parser.add_argument("--cut", type=str, help="Cắt ngay 1 file video có sẵn")
    parser.add_argument("--title", type=str, default="", help="Tên bài hát (khi dùng --cut)")
    parser.add_argument("--artist", type=str, default="", help="Tên ca sĩ (khi dùng --cut)")
    parser.add_argument("--test-check", action="store_true", help="Kiểm tra nhanh OBS WebSocket, Aeri SMTC và FFmpeg")
    args = parser.parse_args()

    cfg = load_config()

    if args.test_check:
        return run_test_check(cfg)

    if args.cut:
        video_path = args.cut.strip().strip('"')
        title = args.title.strip() or Path(video_path).stem
        out_dir = process_recorded_song(video_path, title, args.artist.strip(), cfg, move_source=False)
        return 0 if out_dir else 1

    return run_watch(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
