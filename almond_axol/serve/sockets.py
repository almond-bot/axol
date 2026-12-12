"""The lidar and 3D-scene WebSockets, shared by the panel and the VR server.

The same handlers serve both ports:

==================  ==================  ====================================
Panel (:8001)       VR server (:8000)   What
==================  ==================  ====================================
``/api/lidar/ws``   ``/lidar/ws``       Lidar scans, live map, navigation
                                        (:mod:`.lidar_link`)
``/api/scene/ws``   ``/scene/ws``       The fused 3D scene (:mod:`.scene_link`)
==================  ==================  ====================================

The VR port matters because the headset reaches it over USB and Funnel as
well as the LAN. :func:`install_vr_routes` mounts both on a
:class:`~almond_axol.vr.server.VRServer` before it starts and announces them
to headsets on connect::

    {"type": "scene", "value": {"scene": "/scene/ws", "lidar": "/lidar/ws" | null,
                                "nav": bool}}

``lidar`` is null without a lidar (real or simulated). ``nav`` says this
robot can navigate (it has a lidar); whether a saved map is loaded right now
is the lidar status's ``map.nav`` (non-null on a saved map). An older host
announces nothing, and the headset hides these features.

Both ports use one :class:`~.lidar_link.LidarHub` and one
:class:`~.scene_link.SceneHub` per process (:func:`process_hubs`): ``axol
serve`` registers its own, so an operation it runs in-process shares them.
A standalone ``axol teleop`` builds them on first use.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from typing import TYPE_CHECKING, Any

from fastapi import WebSocket, WebSocketDisconnect

from .lidar_link import DEFAULT_POINTS, LidarHub, lidar_configured
from .scene_link import SceneHub, SceneSubscriber, _int, _vec3

if TYPE_CHECKING:
    from ..vr.server import VRServer

_logger = logging.getLogger(__name__)

# Paths on the VR server's port.
VR_SCENE_PATH = "/scene/ws"
VR_LIDAR_PATH = "/lidar/ws"
# The longest client text message the scene socket reads.
MAX_TEXT = 65_536


# -- process hubs -------------------------------------------------------------

_hubs_lock = threading.Lock()
_hubs: tuple[LidarHub, SceneHub] | None = None


def set_process_hubs(lidar: LidarHub, scene: SceneHub) -> None:
    """Make these the hubs every socket in this process uses."""
    global _hubs
    with _hubs_lock:
        _hubs = (lidar, scene)


def clear_process_hubs(lidar: LidarHub, scene: SceneHub) -> None:
    """Forget the hubs, if they are still these."""
    global _hubs
    with _hubs_lock:
        if _hubs is not None and _hubs[0] is lidar and _hubs[1] is scene:
            _hubs = None


def process_hubs() -> tuple[LidarHub, SceneHub]:
    """This process's lidar and scene hubs, built on first use."""
    global _hubs
    with _hubs_lock:
        if _hubs is None:
            lidar = LidarHub()
            _hubs = (lidar, SceneHub(lidar=lidar))
        return _hubs


# -- disconnect-aware streaming ----------------------------------------------


async def _wait_for_disconnect(
    ws: WebSocket, on_text: Callable[[str], None] | None = None
) -> None:
    """Return once the client's close frame arrives.

    Text messages before it go to ``on_text`` when given.
    """
    try:
        while (message := await ws.receive())["type"] != "websocket.disconnect":
            text = message.get("text")
            if on_text is not None and text is not None:
                on_text(text)
    except (WebSocketDisconnect, RuntimeError):
        # Starlette reports the close as a disconnect message on a live socket,
        # but raises once the connection has already gone: WebSocketDisconnect
        # from its own helpers, RuntimeError from receiving on a socket whose
        # disconnect it has already delivered. Every case means the same thing.
        pass


async def _stream_until_disconnect(
    ws: WebSocket,
    queue: asyncio.Queue[Any],
    on_text: Callable[[str], None] | None = None,
) -> AsyncIterator[Any]:
    """Yield queued messages until the client disconnects.

    The streaming endpoints only send, so nothing else reads the socket. Without
    this race the close frame -- including the one uvicorn sends while draining
    on SIGTERM -- is never observed, and an idle stream holds its handler task
    (and the server shutdown) open indefinitely.
    """
    disconnect = asyncio.ensure_future(_wait_for_disconnect(ws, on_text))
    try:
        while True:
            pending = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait(
                (pending, disconnect), return_when=asyncio.FIRST_COMPLETED
            )
            # Check the disconnect first: both can finish in the same wait, and
            # once ``receive()`` has consumed the close frame uvicorn rejects any
            # further send with a RuntimeError (not a WebSocketDisconnect), so a
            # message that raced the close is dropped rather than yielded.
            if disconnect in done:
                pending.cancel()
                return
            yield pending.result()
    finally:
        disconnect.cancel()


# -- query parameters ---------------------------------------------------------


def _param_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def _param_int(value: Any) -> int | None:
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return _int(value)


def _param_focus(value: Any) -> list[float] | None:
    if isinstance(value, str):
        try:
            value = [float(v) for v in value.split(",")]
        except ValueError:
            return None
    vec = _vec3(value)
    return None if vec is None else [float(v) for v in vec]


# -- lidar --------------------------------------------------------------------


async def lidar_socket(
    ws: WebSocket, hub: LidarHub, params: Mapping[str, Any] | None = None
) -> None:
    """Live lidar frames in the base frame (see :mod:`.lidar_link`).

    ``params``: ``points`` caps the points per frame (about 10 frames a
    second); ``map`` adds the live map and the robot's pose on it. Values
    may be typed or query strings. Other params and messages are ignored.
    """
    params = params or {}
    points = _param_int(params.get("points"))
    want_map = _param_bool(params.get("map", False))
    await ws.accept()
    sub = hub.subscribe(DEFAULT_POINTS if points is None else points, map=want_map)

    def on_text(text: str) -> None:
        try:
            message = json.loads(text)
        except ValueError:
            return
        if want_map:
            # Nav replies go only to the client that asked.
            hub.command(message, sub)

    try:
        async with contextlib.aclosing(
            _stream_until_disconnect(ws, sub.queue, on_text)
        ) as stream:
            async for message in stream:
                if isinstance(message, bytes):
                    await ws.send_bytes(message)
                else:
                    await ws.send_json(message)
    except WebSocketDisconnect:
        pass
    finally:
        hub.unsubscribe(sub)


# -- scene --------------------------------------------------------------------


def handle_scene_message(
    hub: SceneHub,
    sub: SceneSubscriber,
    text: str,
    *,
    client: str = "panel",
    run_picks: Callable[[SceneSubscriber], None] | None = None,
) -> bool:
    """Apply one client message. Returns False when it was ignored.

    ``run_picks(sub)`` starts running the viewer's picks off the event loop
    when a pick arrives and none is running.
    """
    if len(text) > MAX_TEXT:
        return False
    try:
        message = json.loads(text)
    except ValueError:
        return False
    if not isinstance(message, dict):
        return False
    kind = message.get("type")
    if kind == "view":
        lod = _int(message.get("lod")) if "lod" in message else None
        budget = _int(message.get("budget")) if "budget" in message else None
        focus = _vec3(message.get("focus")) if "focus" in message else None
        fine = message.get("fine")
        live = message.get("live")
        clouds = message.get("clouds")
        views = message.get("views")
        video = message.get("video")
        if lod is not None and lod not in (0, 1):
            return False
        if budget is not None and budget <= 0:
            return False
        if fine is not None and not isinstance(fine, bool):
            return False
        if live is not None and not isinstance(live, bool):
            return False
        if clouds is not None and not isinstance(clouds, bool):
            return False
        if views is not None and not isinstance(views, bool):
            return False
        if video is not None and not (
            isinstance(video, list)
            and len(video) <= 16
            and all(isinstance(v, str) and len(v) <= 16 for v in video)
        ):
            return False
        if all(
            v is None for v in (lod, budget, focus, fine, live, clouds, views, video)
        ):
            return False
        hub.set_view(
            sub,
            lod=lod,
            budget=budget,
            focus=focus,
            fine=fine,
            live=live,
            clouds=clouds,
            views=views,
            video=video,
        )
        return True
    if kind == "pick":
        seq = _int(message.get("seq"))
        origin = _vec3(message.get("origin"))
        direction = _vec3(message.get("dir"))
        if seq is None or origin is None or direction is None:
            return False
        if not float((direction**2).sum()) > 1e-18:
            return False
        if hub.request_pick(sub, seq, origin, direction) and run_picks is not None:
            run_picks(sub)
        return True
    if kind == "ack":
        nbytes = _int(message.get("bytes"))
        if nbytes is None or nbytes < 0:
            return False
        hub.ack_cloud(sub, nbytes)
        return True
    if kind == "reset":
        hub.reset()
        return True
    if kind == "pause":
        on = message.get("on")
        if client != "panel" or not isinstance(on, bool):
            return False
        hub.set_paused(on)
        return True
    return False


async def scene_socket(
    ws: WebSocket,
    hub: SceneHub,
    params: Mapping[str, Any] | None = None,
    *,
    client: str = "panel",
) -> None:
    """The fused 3D scene (see :mod:`.scene_link`).

    ``params`` sets the starting view: ``lod``, ``budget`` (points),
    ``focus`` (``"x,y,z"`` or a list), ``fine`` (``1`` for the fine level),
    ``live`` (``1`` for the live view), ``clouds`` (``1`` for the live point
    clouds) and ``views`` (``1`` for captured views).
    ``client`` is ``"panel"`` or ``"vr"``: it sets the byte rate and the
    defaults, and only the panel may pause.
    """
    params = params or {}
    await ws.accept()
    sub = hub.subscribe(
        client,  # type: ignore[arg-type]
        lod=_param_int(params.get("lod")),
        budget=_param_int(params.get("budget")),
        focus=_param_focus(params.get("focus")),
        fine=_param_bool(params.get("fine")),
        live=_param_bool(params.get("live")),
        clouds=_param_bool(params.get("clouds")),
        views=_param_bool(params.get("views")),
    )
    loop = asyncio.get_running_loop()

    def run_picks(target: SceneSubscriber) -> None:
        loop.run_in_executor(None, hub.run_picks, target)

    async def receive() -> None:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                text = message.get("text")
                if text is not None:
                    handle_scene_message(
                        hub, sub, text, client=client, run_picks=run_picks
                    )
        except (WebSocketDisconnect, RuntimeError):
            return

    receiver = asyncio.ensure_future(receive())
    resume_at = 0.0
    try:
        while not receiver.done():
            sub.wake.clear()
            chunks_ok = time.monotonic() >= resume_at
            message = hub.next_message(sub, chunks=chunks_ok)
            if message is None:
                timeout = None if chunks_ok else max(0.0, resume_at - time.monotonic())
                waker = asyncio.ensure_future(sub.wake.wait())
                try:
                    await asyncio.wait(
                        (waker, receiver),
                        timeout=timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    waker.cancel()
                continue
            if isinstance(message, bytes):
                await ws.send_bytes(message)
                wait = hub.charge(sub, len(message))
                if wait > 0:
                    resume_at = time.monotonic() + wait
            else:
                await ws.send_text(json.dumps(message))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        receiver.cancel()
        hub.unsubscribe(sub)


# -- VR server ----------------------------------------------------------------


def vr_announce(lidar_present: bool) -> dict[str, Any]:
    """The ``scene`` announce value for a headset (see the module docs)."""
    return {
        "scene": VR_SCENE_PATH,
        "lidar": VR_LIDAR_PATH if lidar_present else None,
        "nav": bool(lidar_present),
    }


def install_vr_routes(
    server: VRServer,
    *,
    lidar_hub: LidarHub | None = None,
    scene_hub: SceneHub | None = None,
    lidar_present: Callable[[], bool] = lidar_configured,
) -> None:
    """Serve the scene and lidar sockets on the VR port and announce them.

    Call before ``server.enable()``. Hubs default to :func:`process_hubs`.
    """
    if lidar_hub is None or scene_hub is None:
        default_lidar, default_scene = process_hubs()
        lidar_hub = lidar_hub or default_lidar
        scene_hub = scene_hub or default_scene
    lidar, scene = lidar_hub, scene_hub

    async def scene_route(websocket: WebSocket) -> None:
        await scene_socket(websocket, scene, dict(websocket.query_params), client="vr")

    async def lidar_route(websocket: WebSocket) -> None:
        await lidar_socket(websocket, lidar, dict(websocket.query_params))

    def announce() -> dict[str, Any]:
        try:
            present = bool(lidar_present())
        except Exception:  # noqa: BLE001 - no lidar then
            present = False
        return vr_announce(present)

    server.add_route(VR_SCENE_PATH, scene_route)
    server.add_route(VR_LIDAR_PATH, lidar_route)
    server.set_announce("scene", announce)
