from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import obsws_python as obs


def load_obs_websocket_config() -> dict:
    appdata = os.environ.get("APPDATA", "")
    cfg_path = Path(appdata) / "obs-studio" / "plugin_config" / "obs-websocket" / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Không tìm thấy config OBS WebSocket tại: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def wait_for_file_ready(path: str, timeout_sec: float = 12.0) -> bool:
    """Chờ file MP4 của OBS ghi xong (kích thước ổn định và không còn bị khóa)."""
    p = Path(path)
    deadline = time.time() + timeout_sec
    last_size = -1
    stable_count = 0

    while time.time() < deadline:
        if p.exists():
            try:
                size = p.stat().st_size
                if size > 0 and size == last_size:
                    with p.open("rb") as f:
                        f.read(16)
                    stable_count += 1
                    if stable_count >= 2:
                        return True
                else:
                    last_size = size
                    stable_count = 0
            except OSError:
                stable_count = 0
        time.sleep(0.4)
    return p.exists() and p.stat().st_size > 0


class ObsController:
    """Điều khiển OBS Studio thông qua OBS WebSocket 5.x."""

    def __init__(self, host: str = "127.0.0.1"):
        self.host = host
        self._client: Optional[obs.ReqClient] = None
        self._cfg = load_obs_websocket_config()

    def connect(self, timeout: float = 4.0) -> bool:
        try:
            self._cfg = load_obs_websocket_config()
            port = int(self._cfg.get("server_port", 4455))
            auth_required = bool(self._cfg.get("auth_required", True))
            password = self._cfg.get("server_password", "") if auth_required else ""
            self._client = obs.ReqClient(
                host=self.host,
                port=port,
                password=password,
                timeout=timeout,
            )
            # Ping check
            _ = self._client.get_version()
            return True
        except Exception:
            self._client = None
            return False

    def is_connected(self) -> bool:
        if self._client is None:
            return False
        try:
            _ = self._client.get_version()
            return True
        except Exception:
            self._client = None
            return False

    def ensure_connected(self) -> bool:
        if self.is_connected():
            return True
        return self.connect()

    def is_recording(self) -> bool:
        if not self.ensure_connected():
            return False
        try:
            st = self._client.get_record_status()
            return bool(st.output_active)
        except Exception:
            return False

    def get_version_info(self) -> str:
        if not self.ensure_connected():
            return ""
        v = self._client.get_version()
        return f"OBS {v.obs_version} (WebSocket {v.obs_web_socket_version})"

    def start_recording(self) -> bool:
        if not self.ensure_connected():
            return False
        try:
            if self.is_recording():
                return True
            self._client.start_record()
            # Đợi OBS xác nhận đã bắt đầu quay
            for _ in range(10):
                if self.is_recording():
                    return True
                time.sleep(0.2)
            return True
        except Exception:
            return False

    def stop_recording(self) -> Optional[str]:
        if not self.ensure_connected():
            return None
        try:
            if not self.is_recording():
                return None
            resp = self._client.stop_record()
            output_path = getattr(resp, "output_path", None)
            if output_path:
                wait_for_file_ready(output_path, timeout_sec=15.0)
            return output_path
        except Exception:
            return None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.base_client.ws.close()
            except Exception:
                pass
            self._client = None
