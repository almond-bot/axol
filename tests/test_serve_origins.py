"""Which web pages may reach the agent, jog, scene and lidar routes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from almond_axol.serve.origins import OriginGuard, allowed


@pytest.mark.parametrize(
    ("origin", "ok"),
    [
        (None, True),
        ("https://axol.almond.bot", True),
        ("https://agent.almond.bot", True),
        ("https://192.168.1.20:8001", True),
        ("http://localhost:5173", True),
        ("http://127.0.0.1:5174", True),
        ("http://agent.almond.bot", False),
        ("https://evilalmond.bot", False),
        ("https://almond.bot.evil.example", False),
        ("https://192.168.1.21", False),
        ("null", False),
        ("", False),
    ],
)
def test_who_may_use_the_robot(origin: str | None, ok: bool) -> None:
    assert allowed(origin, "192.168.1.20:8001") is ok


def test_another_page_gets_neither_the_routes_nor_the_sockets() -> None:
    app = FastAPI()
    app.add_middleware(OriginGuard)

    @app.put("/api/agent/key")
    async def key() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.websocket("/api/jog/ws")
    async def jog(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_json({"ok": True})
        await ws.close()

    client = TestClient(app)
    other = {"origin": "https://evil.example"}
    ours = {"origin": "https://agent.almond.bot"}
    assert client.put("/api/agent/key", headers=other).status_code == 403
    assert client.put("/api/agent/key", headers=ours).status_code == 200
    assert client.put("/api/agent/key").status_code == 200
    # What every page could use before stays open.
    assert client.get("/api/health", headers=other).status_code == 200
    with client.websocket_connect("/api/jog/ws", headers=ours) as ws:
        assert ws.receive_json() == {"ok": True}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/jog/ws", headers=other):
            pass
