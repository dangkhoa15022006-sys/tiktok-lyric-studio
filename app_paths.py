from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


APP_VERSION = "1.3.1"


def get_resource_dir() -> Path:
    """Thư mục chứa tài nguyên tĩnh (static/, assets/) — tương thích cả source lẫn PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def get_bundled_bin_dir() -> Path | None:
    """Trả về thư mục chứa ffmpeg/ffprobe/node đóng gói kèm app (nếu tồn tại)."""
    if getattr(sys, "frozen", False):
        cand = Path(sys.executable).resolve().parent / "bin"
    else:
        cand = Path(__file__).resolve().parent / "vendor" / "bin"
    return cand if cand.is_dir() else None


def inject_bundled_bin_to_path() -> Path | None:
    """Ưu tiên thư mục bin/ đóng gói kèm app lên đầu PATH để chạy độc lập không cần cài ngoài."""
    bin_dir = get_bundled_bin_dir()
    if bin_dir is None:
        return None
    bin_str = str(bin_dir)
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if not any(os.path.normcase(p) == os.path.normcase(bin_str) for p in parts):
        os.environ["PATH"] = os.pathsep.join([bin_str, *parts])
    return bin_dir


def get_ytdlp_js_runtimes() -> dict:
    """Chỉ định node.exe đóng gói kèm app cho yt-dlp nếu có, ngược lại dùng node trên hệ thống."""
    bin_dir = get_bundled_bin_dir()
    if bin_dir is not None:
        node_exe = bin_dir / "node.exe"
        if node_exe.is_file():
            return {"node": {"path": str(node_exe)}}
    return {"node": {}}


def get_data_dir() -> Path:
    """Thư mục dữ liệu người dùng chuẩn Windows: %APPDATA%\\TikTokLyricStudio."""
    appdata = os.environ.get("APPDATA") or str(Path.home())
    data_dir = Path(appdata) / "TikTokLyricStudio"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_default_output_dir() -> Path:
    return Path.home() / "Videos" / "TikTok_Lyrics"


def get_default_cache_dir() -> Path:
    p = get_data_dir() / "_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_models_dir() -> Path:
    p = get_data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_config_path() -> Path:
    return get_data_dir() / "config.json"


def get_archive_path() -> Path:
    return get_data_dir() / "archived_outputs.json"


def get_no_window_flags() -> int:
    """Chống nháy cửa sổ đen CMD khi gọi ffmpeg / ffprobe / powershell từ bản .exe GUI."""
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def default_config() -> dict:
    return {
        "output_dir": str(get_default_output_dir()),
        "obs_recording_dir": str(Path.home() / "Videos" / "OBS"),
        "cache_dir": str(get_default_cache_dir()),
        "aeri_app_id": "ytm-rs.exe",
        "clip_count": 3,
        "min_clip_sec": 30,
        "max_clip_sec": 45,
        "target_clip_sec": 38,
        "min_record_sec": 25,
        "intro_skip_sec": 6,
        "outro_skip_sec": 6,
        "fade_sec": 0.7,
        "crop_aeri_buttons": True,
        "crop_filter": "crop=1792:1008:64:63,scale=1920:1080:flags=lanczos",
        "use_nvenc": True,
        "nvenc_cq": 18,
        "audio_bitrate": "320k",
        "keep_full_video": True,
        "poll_interval_sec": 0.5,
        "pause_stop_delay_sec": 8,
        "headless_fps": 60,
        "watermark_enabled": False,
        "watermark_text": "",
        "prefer_album_audio": True,
        "ai_align_enabled": True,
        "lyric_style": "karaoke",
        "full_song": False,
        "web_port": 8765,
    }


def ensure_migrated() -> None:
    """
    Tự động chuyển config.json & archived_outputs.json từ thư mục source cũ sang %APPDATA%\\TikTokLyricStudio
    để không mất cài đặt khi chuyển qua Desktop App .exe.
    """
    cfg_dst = get_config_path()
    arc_dst = get_archive_path()

    legacy_dirs = [Path(__file__).resolve().parent]
    if getattr(sys, "frozen", False):
        exe_parent = Path(sys.executable).resolve().parent
        legacy_dirs.insert(0, exe_parent)
        # Khi chạy từ dist\TikTokLyricStudio\TikTokLyricStudio.exe, kiểm tra thêm thư mục gốc dự án
        if len(exe_parent.parents) >= 2:
            legacy_dirs.append(exe_parent.parents[1])

    if not cfg_dst.exists():
        migrated_cfg = None
        for ld in legacy_dirs:
            cand = ld / "config.json"
            if cand.exists():
                try:
                    migrated_cfg = json.loads(cand.read_text(encoding="utf-8"))
                    break
                except Exception:
                    continue
        if isinstance(migrated_cfg, dict):
            base = default_config()
            base.update(migrated_cfg)
            base["cache_dir"] = str(get_default_cache_dir())
            cfg_dst.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            cfg_dst.write_text(json.dumps(default_config(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not arc_dst.exists():
        for ld in legacy_dirs:
            cand = ld / "archived_outputs.json"
            if cand.exists():
                try:
                    shutil.copy2(str(cand), str(arc_dst))
                    break
                except Exception:
                    continue


def cleanup_old_cache(days: int = 7) -> int:
    """Tự động dọn các thư mục bài hát trong _cache cũ hơn N ngày (KHÔNG đụng tới output_dir)."""
    cache_dir = get_default_cache_dir()
    if not cache_dir.exists():
        return 0
    cutoff = time.time() - (days * 86400.0)
    removed = 0
    for child in list(cache_dir.iterdir()):
        try:
            if not child.is_dir():
                continue
            mtime = child.stat().st_mtime
            if mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except Exception:
            continue
    return removed
