"""Stream the configured cameras beside a session that has no headset loop.

The Sensors operation streams the cameras to the control panel this way:
the page plays them over WebRTC, negotiated on the same VR server and relay
teleop uses (:func:`.teleop._start_video_relay`).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

_logger = logging.getLogger(__name__)


async def run_with_cameras(
    cfg: Any,
    session: Any,
    stop_event: threading.Event | None,
    name: str = "sensors",
) -> None:
    """Run ``session``, streaming the configured cameras to the control panel.

    The relay starts alongside the session, since opening the cameras can
    take tens of seconds, and a camera that fails never stops the session.
    A sim run, or one with no cameras, streams nothing. The VR server takes
    no poses: nothing a headset sends moves the robot.

    ``cfg`` needs ``cameras``, ``camera_eyes`` and ``resolution`` (and may
    have ``sim``). ``name`` labels the log.
    """
    if getattr(cfg, "sim", False) or not cfg.cameras:
        await session.run(stop_event)
        return
    await _stream_cameras(cfg, session, stop_event, name)


async def _stream_cameras(
    cfg: Any,
    session: Any,
    stop_event: threading.Event | None,
    name: str,
) -> None:
    """Run ``session`` beside the video relay (see :func:`run_with_cameras`)."""
    import asyncio

    from ..vr import VRServer
    from ..vr.config import VRServerConfig
    from .teleop import _start_video_relay, _stereo_serials_for

    server = VRServer(VRServerConfig())
    server.set_video_expected(True)
    relay: Any = None

    async def start_relay() -> None:
        nonlocal relay
        try:
            stereo = await asyncio.to_thread(_stereo_serials_for, cfg)
            relay = await asyncio.to_thread(_start_video_relay, cfg, stereo)
        except Exception:  # noqa: BLE001 - the session goes on without video
            _logger.exception("%s: camera streaming unavailable", name)
            relay = None
        server.set_video_manager(relay)
        if relay is not None:
            _logger.info("%s: streaming %s", name, ", ".join(sorted(cfg.cameras)))

    async with server:
        cameras = asyncio.create_task(start_relay())
        try:
            await session.run(stop_event)
        finally:
            # Opening the cameras can't be interrupted: let it finish, then
            # close them.
            await asyncio.shield(cameras)
            if relay is not None:
                await asyncio.to_thread(relay.shutdown)
