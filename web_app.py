from __future__ import annotations

import base64
import html as html_lib
import io
import json
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure") and sys.stderr is not None:
    sys.stderr.reconfigure(encoding="utf-8")

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import qrcode

from app_paths import (
    APP_VERSION,
    ensure_migrated,
    get_archive_path,
    get_bundled_bin_dir,
    get_default_output_dir,
    get_no_window_flags,
    get_resource_dir,
    inject_bundled_bin_to_path,
)
from headless_pipeline import StudioJobManager, load_config, save_config

inject_bundled_bin_to_path()
ensure_migrated()
RESOURCE_DIR = get_resource_dir()
STATIC_DIR = RESOURCE_DIR / "static"
ASSETS_DIR = RESOURCE_DIR / "assets"
_archive_lock = threading.Lock()

# Cho phép desktop_app.py gắn hook native (chọn thư mục bằng pywebview, hiện lại cửa sổ khi Single-Instance)
window_hooks: dict[str, Callable] = {}

app = FastAPI(title="TikTok Lyric Studio", version=APP_VERSION)
manager = StudioJobManager(config_loader=load_config)


def _get_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def _load_archived() -> list[str]:
    ap = get_archive_path()
    if not ap.exists():
        return []
    try:
        data = json.loads(ap.read_text(encoding="utf-8"))
        return [str(x) for x in data if isinstance(x, str)] if isinstance(data, list) else []
    except Exception:
        return []


def _save_archived(names: list[str]) -> None:
    ap = get_archive_path()
    ap.parent.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(names))
    ap.write_text(json.dumps(unique, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class BatchRequest(BaseModel):
    raw_text: str
    clip_count: Optional[int] = 3
    min_clip_sec: Optional[int] = 30
    max_clip_sec: Optional[int] = 45
    target_clip_sec: Optional[int] = 38
    full_song: Optional[bool] = False
    watermark_enabled: Optional[bool] = False
    watermark_text: Optional[str] = ""
    prefer_album_audio: Optional[bool] = True
    ai_align_enabled: Optional[bool] = True
    lyric_style: Optional[str] = "karaoke"


class PreviewPrepareRequest(BaseModel):
    query: str
    prefer_album_audio: Optional[bool] = None
    ai_align_enabled: Optional[bool] = None


class PreviewRenderRequest(BaseModel):
    track_id: str
    segments: list[dict]
    custom_lrc: Optional[str] = ""
    watermark_enabled: Optional[bool] = False
    watermark_text: Optional[str] = ""
    lyrics_offset_sec: Optional[float] = 0.0
    ai_align_enabled: Optional[bool] = True
    lyric_style: Optional[str] = "karaoke"


class OpenFolderRequest(BaseModel):
    folder_name: Optional[str] = ""


class ArchiveRequest(BaseModel):
    folder_name: Optional[str] = ""
    archive_all: Optional[bool] = False


class RestoreRequest(BaseModel):
    folder_name: Optional[str] = ""
    restore_all: Optional[bool] = False


class ConfigUpdateRequest(BaseModel):
    output_dir: Optional[str] = None
    clip_count: Optional[int] = None
    min_clip_sec: Optional[int] = None
    max_clip_sec: Optional[int] = None
    target_clip_sec: Optional[int] = None
    full_song: Optional[bool] = None
    watermark_enabled: Optional[bool] = None
    watermark_text: Optional[str] = None
    fade_sec: Optional[float] = None
    nvenc_cq: Optional[int] = None
    ai_align_enabled: Optional[bool] = None
    lyric_style: Optional[str] = None


def _get_output_root() -> Path:
    cfg = load_config()
    p = Path(cfg.get("output_dir") or str(get_default_output_dir()))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_child(root: Path, name: str) -> Path:
    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Tên đường dẫn không hợp lệ.")
    target = (root / name).resolve()
    if root.resolve() not in target.parents:
        raise HTTPException(status_code=400, detail="Đường dẫn nằm ngoài thư mục cho phép.")
    return target


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện index.html")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/assets/logo.png")
def get_logo():
    logo = ASSETS_DIR / "logo.png"
    if not logo.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy logo.png")
    return FileResponse(logo, media_type="image/png")


@app.post("/api/window/show")
def show_window():
    cb = window_hooks.get("show_window")
    if cb:
        try:
            cb()
        except Exception:
            pass
    return {"ok": True}


@app.post("/api/pick-output-dir")
def pick_output_dir():
    current_dir = str(_get_output_root())
    selected = ""

    cb = window_hooks.get("pick_folder")
    if cb:
        try:
            selected = cb(current_dir) or ""
        except Exception:
            selected = ""
    else:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root_tk = tk.Tk()
            root_tk.withdraw()
            root_tk.attributes("-topmost", True)
            selected = filedialog.askdirectory(initialdir=current_dir, title="Chọn thư mục lưu video thành phẩm") or ""
            root_tk.destroy()
        except Exception:
            selected = ""

    if not selected:
        return {"ok": False, "cancelled": True, "output_dir": current_dir}

    new_path = Path(selected)
    new_path.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cfg["output_dir"] = str(new_path)
    save_config(cfg)
    return {"ok": True, "output_dir": str(new_path)}


@app.get("/api/config")
def get_config():
    cfg = load_config()
    return {
        "output_dir": cfg.get("output_dir"),
        "clip_count": cfg.get("clip_count", 3),
        "min_clip_sec": cfg.get("min_clip_sec", 30),
        "max_clip_sec": cfg.get("max_clip_sec", 45),
        "target_clip_sec": cfg.get("target_clip_sec", 38),
        "fade_sec": cfg.get("fade_sec", 0.7),
        "nvenc_cq": cfg.get("nvenc_cq", 18),
        "headless_fps": cfg.get("headless_fps", 60),
        "watermark_enabled": cfg.get("watermark_enabled", False),
        "watermark_text": cfg.get("watermark_text", ""),
        "prefer_album_audio": cfg.get("prefer_album_audio", True),
        "ai_align_enabled": cfg.get("ai_align_enabled", True),
        "lyric_style": cfg.get("lyric_style", "karaoke"),
        "full_song": bool(cfg.get("full_song", False)),
    }


@app.post("/api/config")
def update_config(req: ConfigUpdateRequest):
    cfg = load_config()
    data = req.model_dump(exclude_none=True)
    if "output_dir" in data and data["output_dir"]:
        p = Path(data["output_dir"])
        p.mkdir(parents=True, exist_ok=True)
        data["output_dir"] = str(p)
    cfg.update(data)
    save_config(cfg)
    return {"ok": True, "config": get_config()}


@app.post("/api/jobs/batch")
def create_batch_jobs(req: BatchRequest):
    if not (req.raw_text or "").strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập ít nhất 1 tên bài hát, link video hoặc playlist.")
    # Lưu lại tùy chọn gần nhất để lần sau mở lên vẫn nhớ
    cfg = load_config()
    cfg["clip_count"] = max(1, min(5, int(req.clip_count or 3)))
    cfg["min_clip_sec"] = max(15, min(60, int(req.min_clip_sec or 30)))
    cfg["max_clip_sec"] = max(cfg["min_clip_sec"] + 5, min(180, int(req.max_clip_sec or 45)))
    cfg["target_clip_sec"] = max(cfg["min_clip_sec"], min(cfg["max_clip_sec"], int(req.target_clip_sec or 38)))
    cfg["full_song"] = bool(req.full_song)
    cfg["watermark_enabled"] = bool(req.watermark_enabled)
    cfg["watermark_text"] = (req.watermark_text or "").strip()
    cfg["prefer_album_audio"] = True if req.prefer_album_audio is None else bool(req.prefer_album_audio)
    cfg["ai_align_enabled"] = True if req.ai_align_enabled is None else bool(req.ai_align_enabled)
    cfg["lyric_style"] = req.lyric_style if req.lyric_style in ("karaoke", "line") else "karaoke"
    save_config(cfg)

    try:
        created = manager.enqueue_batch(
            req.raw_text,
            options={
                "clip_count": cfg["clip_count"],
                "min_clip_sec": cfg["min_clip_sec"],
                "max_clip_sec": cfg["max_clip_sec"],
                "target_clip_sec": cfg["target_clip_sec"],
                "full_song": cfg["full_song"],
                "watermark_enabled": cfg["watermark_enabled"],
                "watermark_text": cfg["watermark_text"],
                "prefer_album_audio": cfg["prefer_album_audio"],
                "ai_align_enabled": cfg["ai_align_enabled"],
                "lyric_style": cfg["lyric_style"],
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if not created:
        raise HTTPException(status_code=400, detail="Không tách được bài hát nào từ nội dung bạn nhập.")
    return {"ok": True, "count": len(created), "jobs": created}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": manager.list_jobs()}


@app.post("/api/jobs/clear")
def clear_jobs():
    removed = manager.clear_finished_jobs()
    return {"ok": True, "removed": removed}


@app.get("/api/preview/status")
def preview_status():
    return manager.get_preview_status()


@app.get("/api/preview/audio/{track_id}")
def preview_audio(track_id: str):
    assets = manager.get_preview_assets(track_id)
    if assets is None or not assets.audio_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh xem trước.")
    ext = assets.audio_path.suffix.lower()
    mime_map = {
        ".webm": "audio/webm",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".opus": "audio/ogg",
        ".ogg": "audio/ogg",
    }
    return FileResponse(assets.audio_path, media_type=mime_map.get(ext, "application/octet-stream"))


@app.get("/api/preview/cover/{track_id}")
def preview_cover(track_id: str):
    assets = manager.get_preview_assets(track_id)
    if assets is None or not assets.cover_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh bìa xem trước.")
    return FileResponse(assets.cover_path, media_type="image/jpeg")


@app.post("/api/preview/prepare")
def preview_prepare(req: PreviewPrepareRequest):
    if not (req.query or "").strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập tên bài hát hoặc link YouTube.")
    try:
        return manager.prepare_manual_preview(
            req.query.strip(),
            prefer_album_audio=req.prefer_album_audio,
            ai_align_enabled=req.ai_align_enabled,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/preview/render")
def preview_render(req: PreviewRenderRequest):
    if not req.segments:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 đoạn thời gian để render.")
    try:
        job = manager.enqueue_custom_render(
            track_id=req.track_id,
            segments=req.segments,
            options={
                "watermark_enabled": bool(req.watermark_enabled),
                "watermark_text": (req.watermark_text or "").strip(),
                "lyrics_offset_sec": float(req.lyrics_offset_sec or 0.0),
                "ai_align_enabled": True if req.ai_align_enabled is None else bool(req.ai_align_enabled),
                "lyric_style": req.lyric_style if req.lyric_style in ("karaoke", "line") else "karaoke",
            },
            custom_lrc=req.custom_lrc or "",
        )
        return {"ok": True, "job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/outputs")
def list_outputs():
    root = _get_output_root()
    folders = [d for d in root.iterdir() if d.is_dir()]
    folders.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    existing_names = {d.name for d in folders}

    with _archive_lock:
        raw_archived = _load_archived()
        cleaned_archived = [n for n in raw_archived if n in existing_names]
        if len(cleaned_archived) != len(raw_archived):
            _save_archived(cleaned_archived)
        archived_set = set(cleaned_archived)

    items = []
    history = []
    for d in folders[:200]:
        clips = sorted([f.name for f in d.glob("*.mp4") if f.name != "full_song.mp4"])
        if not clips and (d / "full_song.mp4").exists():
            clips = ["full_song.mp4"]
        cap_file = d / "caption.txt"
        caption_text = cap_file.read_text(encoding="utf-8", errors="replace") if cap_file.exists() else ""
        entry = {
            "folder": d.name,
            "path": str(d),
            "clips": clips,
            "has_caption": cap_file.exists(),
            "caption": caption_text,
            "updated_at": d.stat().st_mtime,
        }
        if d.name in archived_set:
            history.append(entry)
        else:
            items.append(entry)

    return {"output_dir": str(root), "items": items, "history": history}


@app.post("/api/outputs/archive")
def archive_output(req: ArchiveRequest):
    root = _get_output_root()
    with _archive_lock:
        archived = _load_archived()
        if req.archive_all:
            for d in root.iterdir():
                if d.is_dir() and d.name not in archived:
                    archived.append(d.name)
            _save_archived(archived)
            return {"ok": True, "archived_count": len(archived)}
        name = (req.folder_name or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Thiếu tên thư mục.")
        _safe_child(root, name)
        if name not in archived:
            archived.append(name)
        _save_archived(archived)
        return {"ok": True, "folder": name}


@app.post("/api/outputs/restore")
def restore_output(req: RestoreRequest):
    with _archive_lock:
        if req.restore_all:
            _save_archived([])
            return {"ok": True}
        name = (req.folder_name or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Thiếu tên thư mục.")
        archived = [n for n in _load_archived() if n != name]
        _save_archived(archived)
        return {"ok": True, "folder": name}


@app.post("/api/outputs/recycle")
def recycle_output(req: OpenFolderRequest):
    root = _get_output_root()
    name = (req.folder_name or "").strip()
    target = _safe_child(root, name)
    if not target.exists():
        with _archive_lock:
            _save_archived([n for n in _load_archived() if n != name])
        return {"ok": True}

    escaped = str(target).replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        f"[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('{escaped}', 'OnlyErrorDialogs', 'SendToRecycleBin')"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        creationflags=get_no_window_flags(),
    )
    if res.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Không chuyển được vào Thùng rác Windows: {res.stderr.strip()}")

    with _archive_lock:
        _save_archived([n for n in _load_archived() if n != name])
    return {"ok": True, "folder": name}


@app.get("/api/video/{folder}/{filename}")
def stream_video(folder: str, filename: str):
    root = _get_output_root()
    d = _safe_child(root, folder)
    f = _safe_child(d, filename)
    if not f.exists() or f.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")
    return FileResponse(f, media_type="video/mp4")


@app.get("/api/download/{folder}/{filename}")
def download_video(folder: str, filename: str):
    root = _get_output_root()
    d = _safe_child(root, folder)
    f = _safe_child(d, filename)
    if not f.exists() or f.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")
    return FileResponse(f, media_type="video/mp4", filename=f.name)


@app.get("/api/qr-info/{folder}/{filename}")
def get_qr_info(folder: str, filename: str):
    root = _get_output_root()
    d = _safe_child(root, folder)
    f = _safe_child(d, filename)
    if not f.exists() or f.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")

    cfg = load_config()
    port = int(cfg.get("web_port", 8765))
    lan_ip = _get_lan_ip()
    folder_enc = quote(folder, safe="")
    file_enc = quote(filename, safe="")
    mobile_url = f"http://{lan_ip}:{port}/m/{folder_enc}/{file_enc}"

    qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=8, border=2)
    qr.add_data(mobile_url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0b0c10", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    qr_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "ok": True,
        "url": mobile_url,
        "lan_ip": lan_ip,
        "folder": folder,
        "filename": filename,
        "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
        "qr_data_url": qr_data_url,
    }


@app.get("/m/{folder}/{filename}", response_class=HTMLResponse)
def mobile_download_page(folder: str, filename: str):
    root = _get_output_root()
    d = _safe_child(root, folder)
    f = _safe_child(d, filename)
    if not f.exists() or f.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")

    tpl_path = STATIC_DIR / "mobile.html"
    if not tpl_path.exists():
        raise HTTPException(status_code=404, detail="Thiếu trang mobile.html")

    cap_file = d / "caption.txt"
    cap_block = ""
    if cap_file.exists():
        cap_text = cap_file.read_text(encoding="utf-8", errors="replace").strip()
        if cap_text:
            cap_block = (
                f'<textarea id="cap-text" readonly>{html_lib.escape(cap_text)}</textarea>'
                '<button class="btn btn-ghost" onclick="copyCap()">Copy Caption + Hashtag</button>'
            )

    html = tpl_path.read_text(encoding="utf-8")
    html = html.replace("__FOLDER__", html_lib.escape(folder))
    html = html.replace("__FILE__", html_lib.escape(filename))
    html = html.replace("__FOLDER_ENC__", quote(folder, safe=""))
    html = html.replace("__FILE_ENC__", quote(filename, safe=""))
    html = html.replace("__SIZE_MB__", f"{f.stat().st_size / (1024 * 1024):.1f}")
    html = html.replace("__CAPTION_BLOCK__", cap_block)
    return HTMLResponse(html)


@app.get("/api/runtime-status")
def runtime_status(check_ai: bool = False):
    payload = {
        "version": APP_VERSION,
        "bundled_bin": str(get_bundled_bin_dir() or ""),
        "ffmpeg": shutil.which("ffmpeg") or "",
        "ffprobe": shutil.which("ffprobe") or "",
        "node": shutil.which("node") or "",
    }
    if check_ai:
        try:
            from lyric_aligner import _get_whisper_model

            _get_whisper_model()
            payload["ai_ready"] = True
            payload["ai_error"] = ""
        except Exception as exc:
            payload["ai_ready"] = False
            payload["ai_error"] = str(exc)
    return payload


@app.post("/api/open-folder")
def open_folder(req: OpenFolderRequest):
    root = _get_output_root()
    target = _safe_child(root, req.folder_name) if (req.folder_name or "").strip() else root
    if not target.exists():
        target = root
    subprocess.Popen(["explorer.exe", str(target)])
    return {"ok": True, "path": str(target)}


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    port = int(cfg.get("web_port", 8765))
    print(f"\n[*] TikTok Lyric Studio đang chạy tại: http://127.0.0.1:{port}\n")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
