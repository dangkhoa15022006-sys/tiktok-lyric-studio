from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from typing import Optional

try:
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as SessionManager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
    )

    _HAS_WINRT = True
except Exception:
    _HAS_WINRT = False


@dataclass
class TrackState:
    found: bool = False
    playing: bool = False
    title: str = ""
    artist: str = ""
    duration_sec: float = 0.0
    position_sec: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return (self.title.strip(), self.artist.strip())


def _timespan_to_sec(ts) -> float:
    if ts is None:
        return 0.0
    if hasattr(ts, "total_seconds"):
        return max(0.0, float(ts.total_seconds()))
    if hasattr(ts, "duration"):
        # WinRT TimeSpan duration is in 100-nanosecond ticks
        return max(0.0, float(ts.duration) / 10_000_000.0)
    return 0.0


class AeriWatcher:
    """Theo dõi trạng thái bài hát đang phát trên Aeri (ytm-rs.exe) qua Windows SMTC."""

    def __init__(self, app_id: str = "ytm-rs.exe"):
        self.app_id = app_id.lower()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        if _HAS_WINRT:
            self._loop = asyncio.new_event_loop()

    def _matches_aeri(self, source_id: str) -> bool:
        sid = (source_id or "").lower()
        return self.app_id in sid or "ytm-rs" in sid or "aeri" in sid

    async def _query_winrt_async(self) -> TrackState:
        mgr = await SessionManager.request_async()
        sessions = mgr.get_sessions()
        target = None
        for s in sessions:
            try:
                if self._matches_aeri(s.source_app_user_model_id):
                    target = s
                    break
            except Exception:
                continue

        if target is None:
            return TrackState(found=False)

        props = await target.try_get_media_properties_async()
        pb = target.get_playback_info()
        tl = target.get_timeline_properties()

        playing = False
        if pb is not None:
            playing = pb.playback_status == PlaybackStatus.PLAYING

        title = (props.title or "").strip() if props else ""
        artist = (props.artist or "").strip() if props else ""
        duration = _timespan_to_sec(tl.end_time) if tl else 0.0
        position = _timespan_to_sec(tl.position) if tl else 0.0

        return TrackState(
            found=True,
            playing=playing,
            title=title,
            artist=artist,
            duration_sec=duration,
            position_sec=position,
        )

    def _query_powershell_fallback(self) -> TrackState:
        ps_script = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
Function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime] | Out-Null
$mgr = Await ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
$found = $null
foreach ($s in $mgr.GetSessions()) {
    $sid = $s.SourceAppUserModelId.ToLower()
    if ($sid -like '*ytm-rs*' -or $sid -like '*aeri*') {
        $found = $s
        break
    }
}
if ($null -eq $found) {
    Write-Output '{"found":false}'
    exit 0
}
$info = Await ($found.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
$pb = $found.GetPlaybackInfo()
$tl = $found.GetTimelineProperties()
$obj = [ordered]@{
    found = $true
    playing = ($pb.PlaybackStatus.ToString() -eq 'Playing')
    title = [string]$info.Title
    artist = [string]$info.Artist
    duration_sec = [double]$tl.EndTime.TotalSeconds
    position_sec = [double]$tl.Position.TotalSeconds
}
$obj | ConvertTo-Json -Compress
"""
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            raw = (res.stdout or "").strip()
            if not raw:
                return TrackState(found=False)
            data = json.loads(raw.splitlines()[-1])
            return TrackState(
                found=bool(data.get("found")),
                playing=bool(data.get("playing")),
                title=(data.get("title") or "").strip(),
                artist=(data.get("artist") or "").strip(),
                duration_sec=float(data.get("duration_sec") or 0.0),
                position_sec=float(data.get("position_sec") or 0.0),
            )
        except Exception:
            return TrackState(found=False)

    def get_state(self) -> TrackState:
        if _HAS_WINRT and self._loop is not None:
            try:
                return self._loop.run_until_complete(self._query_winrt_async())
            except Exception:
                return self._query_powershell_fallback()
        return self._query_powershell_fallback()

    def close(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()
            self._loop = None
