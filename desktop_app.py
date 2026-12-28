from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# Đảm bảo console stdout/stderr không None gây crash trong bản --noconsole
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import httpx
import pystray
import uvicorn
import webview
from PIL import Image

from app_paths import cleanup_old_cache, ensure_migrated, get_default_output_dir, get_resource_dir, inject_bundled_bin_to_path
from headless_pipeline import load_config
from web_app import app, manager, window_hooks


APP_MUTEX_NAME = "TikTokLyricStudio_SingleInstance"
APP_USER_MODEL_ID = "TikTokLyricStudio.Desktop.1.1"
WM_SETICON = 0x0080
ICON_SMALL = 0
ICON_BIG = 1
IMAGE_ICON = 1
LR_LOADFROMFILE = 0x0010


def _set_app_user_model_id() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _try_wake_existing_instance(port: int) -> bool:
    if not _is_port_open(port):
        return False
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/api/window/show", timeout=0.8)
        return r.status_code == 200
    except Exception:
        return False


def _apply_win32_window_icon(title: str, ico_path: Path) -> None:
    if os.name != "nt" or not ico_path.exists():
        return
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return
        hicon_big = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 64, 64, LR_LOADFROMFILE)
        hicon_small = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
        if hicon_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
        if hicon_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
    except Exception:
        pass


def _acquire_single_instance_mutex() -> int:
    if os.name != "nt":
        return 0
    try:
        handle = ctypes.windll.kernel32.CreateMutexW(None, False, APP_MUTEX_NAME)
        return int(handle) if handle else 0
    except Exception:
        return 0


def _release_single_instance_mutex(handle: int) -> None:
    if os.name == "nt" and handle:
        try:
            ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            pass


def main() -> int:
    inject_bundled_bin_to_path()
    _set_app_user_model_id()
    ensure_migrated()
    cfg = load_config()
    port = int(cfg.get("web_port", 8765))

    # Single-Instance: nếu app đã chạy rồi thì gọi bật cửa sổ lên trước rồi thoát
    if _try_wake_existing_instance(port):
        return 0

    mutex_handle = _acquire_single_instance_mutex()

    # Dọn bộ nhớ tạm _cache cũ hơn 7 ngày dưới nền (không đụng tới video thành phẩm)
    threading.Thread(target=cleanup_old_cache, args=(7,), daemon=True).start()

    res_dir = get_resource_dir()
    ico_path = res_dir / "assets" / "app.ico"
    logo_path = res_dir / "assets" / "logo.png"

    # Khởi động FastAPI/Uvicorn trên luồng nền (log_config=None để an toàn với --noconsole)
    uvi_config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(uvi_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    for _ in range(80):
        if _is_port_open(port):
            break
        time.sleep(0.1)

    force_quit = {"value": False}
    tray_ref = {"icon": None}

    window = webview.create_window(
        "TikTok Lyric Studio",
        f"http://127.0.0.1:{port}",
        width=1320,
        height=840,
        min_size=(960, 640),
        background_color="#0b0c10",
    )

    def _show_window(*_args) -> None:
        try:
            window.show()
            window.restore()
            _apply_win32_window_icon("TikTok Lyric Studio", ico_path)
        except Exception:
            pass

    def _open_output_dir(*_args) -> None:
        c = load_config()
        out = Path(c.get("output_dir") or str(get_default_output_dir()))
        out.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer.exe", str(out)])

    def _quit_app(*_args) -> None:
        force_quit["value"] = True
        server.should_exit = True
        if tray_ref["icon"] is not None:
            try:
                tray_ref["icon"].stop()
            except Exception:
                pass
        try:
            window.destroy()
        except Exception:
            pass

    def _pick_folder(initial_dir: str) -> str:
        res = window.create_file_dialog(webview.FOLDER_DIALOG, directory=initial_dir or "")
        if res and len(res) > 0:
            return str(res[0])
        return ""

    window_hooks["show_window"] = _show_window
    window_hooks["pick_folder"] = _pick_folder

    def _on_shown() -> None:
        _apply_win32_window_icon("TikTok Lyric Studio", ico_path)

    def _on_closing() -> bool:
        if not force_quit["value"] and manager.has_active_jobs():
            try:
                window.hide()
                if tray_ref["icon"] is not None:
                    tray_ref["icon"].notify(
                        "Vẫn đang render ngầm ở khay hệ thống. Chuột phải icon để Mở hoặc Thoát hẳn.",
                        "TikTok Lyric Studio",
                    )
            except Exception:
                pass
            return False

        server.should_exit = True
        if tray_ref["icon"] is not None:
            try:
                tray_ref["icon"].stop()
            except Exception:
                pass
        return True

    window.events.shown += _on_shown
    window.events.closing += _on_closing

    def _start_tray() -> None:
        try:
            tray_img = Image.open(logo_path).convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
            menu = pystray.Menu(
                pystray.MenuItem("Mở TikTok Lyric Studio", _show_window, default=True),
                pystray.MenuItem("Mở thư mục thành phẩm", _open_output_dir),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Thoát hẳn", _quit_app),
            )
            icon = pystray.Icon("TikTokLyricStudio", tray_img, "TikTok Lyric Studio", menu)
            tray_ref["icon"] = icon
            icon.run()
        except Exception:
            pass

    threading.Thread(target=_start_tray, daemon=True).start()

    webview.start(gui="edgechromium")
    server.should_exit = True
    _release_single_instance_mutex(mutex_handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
