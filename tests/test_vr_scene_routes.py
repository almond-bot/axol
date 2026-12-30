"""The lidar socket on the VR server's port, and its announce."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient

from almond_axol.serve import sockets
from almond_axol.serve.lidar_link import LidarHub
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


def test_announce_says_what_the_headset_can_open() -> None:
    server = VRServer()
    present = {"value": False}
    sockets.install_vr_routes(
        server,
        lidar_hub=LidarHub(),
        lidar_present=lambda: present["value"],
    )
    # The headset draws no 3D scene, so none is offered.
    assert _announces(server)["scene"] == {
        "scene": None,
        "lidar": None,
        "nav": False,
    }
    # Worked out on each connect, so a lidar that appears later shows up.
    present["value"] = True
    assert _announces(server)["scene"] == {
        "scene": None,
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


def test_the_vr_port_serves_no_scene() -> None:
    server = VRServer()
    sockets.install_vr_routes(server, lidar_hub=LidarHub(), lidar_present=lambda: False)
    paths = {p for p, _ in server._routes}  # noqa: SLF001
    assert paths == {"/lidar/ws"}


def test_headset_gets_lidar_on_the_vr_port() -> None:
    from almond_axol.lidar.config import LidarConfig

    lidar = LidarHub(load_config=LidarConfig, linger=0.1, retry=0.1)
    server = VRServer()
    sockets.install_vr_routes(
        server,
        lidar_hub=lidar,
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
