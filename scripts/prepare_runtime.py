from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT_DIR / "vendor"
BIN_DIR = VENDOR_DIR / "bin"
REDIST_DIR = VENDOR_DIR / "redist"

FFMPEG_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-master-latest-win64-gpl-shared.zip"
)
NODE_FALLBACK_URL = "https://nodejs.org/dist/v22.14.0/win-x64/node.exe"
WEBVIEW2_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"


def _download_file(url: str, dest: Path, label: str) -> None:
    print(f"[*] Downloading {label}...")
    req = urllib.request.Request(url, headers={"User-Agent": "TikTokLyricStudio-Builder/1.1"})
    last_pct = -10
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 15 or pct == 100:
                    last_pct = pct
                    print(f"    {label}: {pct}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
    print(f"[OK] Downloaded {label} -> {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def _prepare_ffmpeg(force: bool = False) -> None:
    ffmpeg_exe = BIN_DIR / "ffmpeg.exe"
    ffprobe_exe = BIN_DIR / "ffprobe.exe"
    has_avcodec = any(BIN_DIR.glob("avcodec-*.dll"))

    if not force and ffmpeg_exe.is_file() and ffprobe_exe.is_file() and has_avcodec:
        print("[SKIP] FFmpeg GPL shared already present in vendor/bin.")
        return

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    for old_name in ("ffmpeg.exe", "ffprobe.exe"):
        old_p = BIN_DIR / old_name
        if old_p.exists():
            old_p.unlink()
    for old_dll in BIN_DIR.glob("*.dll"):
        old_dll.unlink()

    with tempfile.TemporaryDirectory(prefix="tls_ffmpeg_") as tmp:
        zip_path = Path(tmp) / "ffmpeg-win64-gpl-shared.zip"
        _download_file(FFMPEG_URL, zip_path, "FFmpeg GPL Shared (win64)")

        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                norm = member.filename.replace("\\", "/")
                if "/bin/" not in norm:
                    continue
                base = norm.rsplit("/", 1)[-1]
                low = base.lower()
                if low in ("ffmpeg.exe", "ffprobe.exe") or low.endswith(".dll"):
                    target = BIN_DIR / base
                    with zf.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
        print(f"[OK] Extracted {extracted} FFmpeg runtime files into {BIN_DIR}")


def _prepare_node(force: bool = False) -> None:
    node_dst = BIN_DIR / "node.exe"
    if not force and node_dst.is_file() and node_dst.stat().st_size > 1_000_000:
        print("[SKIP] node.exe already present in vendor/bin.")
        return

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    sys_node = shutil.which("node")
    if sys_node and Path(sys_node).is_file():
        shutil.copy2(sys_node, node_dst)
        print(f"[OK] Copied local node.exe -> {node_dst} ({node_dst.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    _download_file(NODE_FALLBACK_URL, node_dst, "Node.js v22 win-x64")


def _prepare_webview2(force: bool = False) -> None:
    wv2_dst = REDIST_DIR / "MicrosoftEdgeWebview2Setup.exe"
    if not force and wv2_dst.is_file() and wv2_dst.stat().st_size > 500_000:
        print("[SKIP] MicrosoftEdgeWebview2Setup.exe already present in vendor/redist.")
        return

    REDIST_DIR.mkdir(parents=True, exist_ok=True)
    _download_file(WEBVIEW2_URL, wv2_dst, "Microsoft Edge WebView2 Evergreen Bootstrapper")


def _verify_bundled_binaries() -> None:
    print("[*] Running stripped-PATH self-verification...")
    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    clean_env = {
        "SystemRoot": sys_root,
        "WINDIR": sys_root,
        "PATH": os.path.join(sys_root, "System32"),
    }

    ffmpeg_exe = BIN_DIR / "ffmpeg.exe"
    ffprobe_exe = BIN_DIR / "ffprobe.exe"
    node_exe = BIN_DIR / "node.exe"

    for label, exe_path in (("ffmpeg", ffmpeg_exe), ("ffprobe", ffprobe_exe), ("node", node_exe)):
        if not exe_path.is_file():
            raise RuntimeError(f"Missing bundled binary: {exe_path}")

    r_enc = subprocess.run(
        [str(ffmpeg_exe), "-hide_banner", "-encoders"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if r_enc.returncode != 0:
        raise RuntimeError(f"ffmpeg -encoders failed ({r_enc.returncode}): {r_enc.stderr}")
    if "libx264" not in r_enc.stdout:
        raise RuntimeError("Bundled ffmpeg is missing libx264 encoder! Ensure GPL build is used.")
    has_nvenc = "h264_nvenc" in r_enc.stdout
    print(f"[OK] ffmpeg standalone OK (libx264=True, h264_nvenc={has_nvenc})")

    r_probe = subprocess.run(
        [str(ffprobe_exe), "-version"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if r_probe.returncode != 0:
        raise RuntimeError(f"ffprobe -version failed ({r_probe.returncode}): {r_probe.stderr}")
    first_probe = (r_probe.stdout or "").splitlines()[0] if r_probe.stdout else ""
    print(f"[OK] ffprobe standalone OK ({first_probe})")

    r_node = subprocess.run(
        [str(node_exe), "-v"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if r_node.returncode != 0:
        raise RuntimeError(f"node -v failed ({r_node.returncode}): {r_node.stderr}")
    print(f"[OK] node standalone OK ({r_node.stdout.strip()})")

    bin_mb = sum(f.stat().st_size for f in BIN_DIR.rglob("*") if f.is_file()) / (1024 * 1024)
    redist_mb = sum(f.stat().st_size for f in REDIST_DIR.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"[SUMMARY] vendor/bin: {bin_mb:.1f} MB | vendor/redist: {redist_mb:.2f} MB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare bundled runtime binaries for TikTok Lyric Studio installer.")
    parser.add_argument("--force", action="store_true", help="Re-download all bundled runtime binaries.")
    args = parser.parse_args()

    _prepare_ffmpeg(force=args.force)
    _prepare_node(force=args.force)
    _prepare_webview2(force=args.force)
    _verify_bundled_binaries()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
