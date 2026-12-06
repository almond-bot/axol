"""Stream the configured cameras beside a session that has no headset loop.

The Sensors operation streams the cameras to the control panel this way:
the page plays them over WebRTC, negotiated on the same VR server and relay
teleop uses (:func:`.teleop._start_video_relay`).

Teleop runs its own relay (:func:`.teleop._run_session`) and shares the
overhead camera's live preview helpers here: the preview colors the lidar
scan in the Teleop page's 3D view (:mod:`almond_axol.video.preview`).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

_logger = logging.getLogger(__name__)

# The camera slot whose live image colors the lidar scan in the 3D view.
HEAD_CAMERA = "overhead"
NO_HEAD_CAMERA = (
    "Camera color needs the overhead camera. Turn on its Stream switch in Axol "
    "settings, under Cameras."
)
MONO_HEAD_CAMERA = "Camera color needs a stereo overhead camera."
NO_PREVIEW = "Couldn't read the overhead camera's image. See the Teleop log."
CAMERAS_FAILED = "The cameras didn't start. Restart Teleop to try again."


def start_preview(owner: object, cfg: Any) -> bool:
    """Announce the overhead preview as starting, or say why there is none.

    Returns whether the overhead camera is configured (the relay then opens
    its preview, see :func:`report_preview`).
    """
    from ..video import preview as camera_preview

    if HEAD_CAMERA in (cfg.cameras or {}):
        camera_preview.starting(owner)
        return True
    camera_preview.failed(owner, NO_HEAD_CAMERA)
    return False


def report_preview(owner: object, cfg: Any, relay: Any, stereo: set[int]) -> None:
    """Publish the relay's overhead preview, or why it has none."""
    from ..video import preview as camera_preview

    source = getattr(relay, "preview", None)
    if source is not None:
        camera_preview.ready(owner, source)
    elif relay is None:
        camera_preview.failed(owner, CAMERAS_FAILED)
    elif int(cfg.cameras[HEAD_CAMERA]) not in stereo:
        camera_preview.failed(owner, MONO_HEAD_CAMERA)
    else:
        camera_preview.failed(owner, NO_PREVIEW)


async def run_with_cameras(
    cfg: Any,
    session: Any,
    stop_event: threading.Event | None,
    name: str = "sensors",
    *,
    preview: bool = False,
) -> None:
    """Run ``session``, streaming the configured cameras to the control panel.

    The relay starts alongside the session, since opening the cameras can
    take tens of seconds, and a camera that fails never stops the session.
    A sim run, or one with no cameras, streams nothing. The VR server takes
    no poses: nothing a headset sends moves the robot.

    ``cfg`` needs ``cameras``, ``camera_eyes`` and ``resolution`` (and may
    have ``sim``). ``name`` labels the log. With ``preview`` (and not in
    sim) the overhead camera's live preview is published too.
    """
    from ..video import preview as camera_preview

    sim = bool(getattr(cfg, "sim", False))
    owner = object()
    head = False
    if preview and not sim:
        head = start_preview(owner, cfg)
    try:
        if sim or not cfg.cameras:
            await session.run(stop_event)
            return
        await _stream_cameras(cfg, session, stop_event, name, owner if head else None)
    finally:
        camera_preview.clear(owner)


async def _stream_cameras(
    cfg: Any,
    session: Any,
    stop_event: threading.Event | None,
    name: str,
    preview_owner: object | None,
) -> None:
    """Run ``session`` beside the video relay (see :func:`run_with_cameras`).

    With ``preview_owner``, the relay also opens the overhead camera's live
    preview, published under that owner.
    """
    import asyncio

    from ..video import preview as camera_preview
    from ..vr import VRServer
    from ..vr.config import VRServerConfig
    from .teleop import _start_video_relay, _stereo_serials_for

    server = VRServer(VRServerConfig())
    server.set_video_expected(True)
    relay: Any = None

    async def start_relay() -> None:
        nonlocal relay
        stereo: set[int] = set()
        try:
            stereo = await asyncio.to_thread(_stereo_serials_for, cfg)
            head = HEAD_CAMERA if preview_owner is not None else None
            relay = await asyncio.to_thread(_start_video_relay, cfg, stereo, head)
        except Exception:  # noqa: BLE001 - the session goes on without video
            _logger.exception("%s: camera streaming unavailable", name)
            relay = None
        server.set_video_manager(relay)
        if relay is not None:
            _logger.info("%s: streaming %s", name, ", ".join(sorted(cfg.cameras)))
        if preview_owner is not None:
            report_preview(preview_owner, cfg, relay, stereo)

    async with server:
        cameras = asyncio.create_task(start_relay())
        try:
            await session.run(stop_event)
        finally:
            # Opening the cameras can't be interrupted: let it finish, then
            # close them.
            await asyncio.shield(cameras)
            if preview_owner is not None:
                camera_preview.clear(preview_owner)
            if relay is not None:
                await asyncio.to_thread(relay.shutdown)
