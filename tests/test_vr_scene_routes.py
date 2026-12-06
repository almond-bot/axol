"""The scene and lidar sockets on the VR server's port, and their announce."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient

from almond_axol.scene import feed
from almond_axol.scene import protocol as scn
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.serve import sockets
from almond_axol.serve.lidar_link import LidarHub
from almond_axol.serve.scene_link import DEFAULT_BUDGET, SceneHub
from almond_axol.vr.server import VRServer


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))


def _announces(server: VRServer) -> dict:
    ws = _Socket()
    asyncio.run(server._send_session_config(ws))
    return {m["type"]: m["value"] for m in ws.sent}


class _Worker:
    def __init__(self) -> None:
        self.paused = None

    def start(self, sources) -> None:  # noqa: ANN001
        pass

    def stop(self) -> None:
        pass

    def feed(self, batch) -> None:  # noqa: ANN001
        pass

    def take_updates(self) -> list[bytes]:
        return []

    def snapshot(self) -> list[bytes]:
        idx = np.arange(64, dtype=np.uint16)
        rgb = np.zeros((64, 3), np.uint8)
        return [scn.encode_chunk(0, (0, 0, 0), 0, 1, idx, rgb, idx)]

    def pick(self, origin, direction):  # noqa: ANN001, ANN201
        return None

    def reset(self) -> None:
        pass

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def status(self) -> dict:
        return {"state": "live"}


@pytest.fixture
def depth_source():  # noqa: ANN201
    owner = object()
    feed.set_depth_sources(
        owner, [DepthSourceSpec("head", 1, "ZED X Mini", "sim", None, "HD1200")]
    )
    yield
    feed.clear(owner)
    feed.clear_history()


def test_announce_says_what_the_headset_can_open() -> None:
    server = VRServer()
    present = {"value": False}
    sockets.install_vr_routes(
        server,
        lidar_hub=LidarHub(),
        scene_hub=SceneHub(lidar_present=lambda: False),
        lidar_present=lambda: present["value"],
    )
    assert _announces(server)["scene"] == {
        "scene": "/scene/ws",
        "lidar": None,
        "nav": False,
    }
    # Worked out on each connect, so a lidar that appears later shows up.
    present["value"] = True
    assert _announces(server)["scene"] == {
        "scene": "/scene/ws",
        "lidar": "/lidar/ws",
        "nav": True,
    }


def test_callable_announces_that_fail_or_return_none_are_skipped() -> None:
    server = VRServer()
    server.set_announce("gone", lambda: None)

    def broken() -> dict:
        raise RuntimeError("boom")

    server.set_announce("broken", broken)
    server.set_announce("plain", {"a": 1})
    got = _announces(server)
    assert "gone" not in got and "broken" not in got
    assert got["plain"] == {"a": 1}


def test_add_route_rejects_the_pose_socket_and_duplicates() -> None:
    server = VRServer()

    async def handler(ws: WebSocket) -> None:
        await ws.accept()

    with pytest.raises(ValueError):
        server.add_route("/ws", handler)
    with pytest.raises(ValueError):
        server.add_route("scene", handler)
    server.add_route("/extra", handler)
    with pytest.raises(ValueError):
        server.add_route("/extra", handler)


def test_route_added_after_the_app_is_built_is_served() -> None:
    server = VRServer()
    app = server._build_app()

    async def handler(ws) -> None:  # noqa: ANN001 - no annotation needed
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    server.add_route("/late", handler)
    with TestClient(app) as client:
        with client.websocket_connect("/late") as ws:
            assert ws.receive_text() == "hello"


def test_headset_gets_the_scene_on_the_vr_port(depth_source) -> None:  # noqa: ANN001
    worker = _Worker()
    scene = SceneHub(
        worker_factory=lambda: worker,
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.eye(4),
        tick=0.02,
        linger=0.1,
    )
    server = VRServer()
    sockets.install_vr_routes(
        server,
        lidar_hub=LidarHub(),
        scene_hub=scene,
        lidar_present=lambda: False,
    )
    app = server._build_app()
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/scene/ws?budget=5000") as ws:
                status = ws.receive_json()
                assert status["type"] == "status"
                assert scene._subs[0].client == "vr" and scene._subs[0].budget == 5000
                for _ in range(200):
                    data = ws.receive().get("bytes")
                    if data is None:
                        continue
                    c = scn.decode_chunk(data)
                    if c.n:
                        break
                # The headset gets LOD 1 by default: 64 cells become 16.
                assert c.lod == 1 and c.n == 16
                # The headset can't pause the scene.
                ws.send_text(json.dumps({"type": "pause", "on": True}))
                ws.send_text(json.dumps({"type": "view", "budget": 200000}))
                for _ in range(100):
                    if scene._subs and scene._subs[0].budget == 200000:
                        break
                    ws.send_text(json.dumps({"type": "noop"}))
                assert scene._subs[0].budget == 200000
                assert worker.paused is None
            with client.websocket_connect("/scene/ws") as ws:
                ws.receive_json()
                assert scene._subs[-1].budget == DEFAULT_BUDGET["vr"]
    finally:
        scene.shutdown()


def test_headset_gets_lidar_on_the_vr_port() -> None:
    from almond_axol.lidar.config import LidarConfig

    lidar = LidarHub(load_config=LidarConfig, linger=0.1, retry=0.1)
    server = VRServer()
    sockets.install_vr_routes(
        server,
        lidar_hub=lidar,
        scene_hub=SceneHub(lidar_present=lambda: False),
        lidar_present=lambda: False,
    )
    app = server._build_app()
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/lidar/ws?map=1&points=4000") as ws:
                status = ws.receive_json()
                assert status["type"] == "status"
                assert lidar._subs[0].map and lidar._subs[0].max_points == 4000
    finally:
        lidar.shutdown()


def test_process_hubs_are_shared_and_replaceable() -> None:
    lidar, scene = sockets.process_hubs()
    assert sockets.process_hubs() == (lidar, scene)
    mine = (SimpleNamespace(), SimpleNamespace())
    sockets.set_process_hubs(*mine)  # type: ignore[arg-type]
    assert sockets.process_hubs() == mine
    sockets.clear_process_hubs(lidar, scene)  # not the current ones: kept
    assert sockets.process_hubs() == mine
    sockets.clear_process_hubs(*mine)  # type: ignore[arg-type]
    assert sockets.process_hubs() not in (mine, (lidar, scene))
    sockets.clear_process_hubs(*sockets.process_hubs())
