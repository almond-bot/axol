"""Which web pages may use the robot's agent, jog, scene and lidar.

A browser lets any page open a WebSocket to a robot on the operator's network,
and the API answers every origin. So the parts that let a page drive the arms
or talk to the agent ask who the page is: they answer the robot's own pages,
Almond's hosted ones, and pages on this computer. A request without an
``Origin`` (a script, ``curl``) is not a browser's and passes. The rest of the
API stays open to every origin.
"""

from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urlsplit

GUARDED = ("/api/agent", "/api/jog", "/api/scene", "/api/lidar")


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def allowed(origin: str | None, host: str | None) -> bool:
    """Whether a page from ``origin`` may use the robot it reached at ``host``."""
    if origin is None:
        return True
    page = _host(origin)
    if not page:
        return False
    if page == _host(f"//{host}") or page == "localhost":
        return True
    if page == "almond.bot" or page.endswith(".almond.bot"):
        return urlsplit(origin).scheme == "https"
    try:
        return ipaddress.ip_address(page).is_loopback
    except ValueError:
        return False


class OriginGuard:
    """ASGI middleware that refuses other pages on the :data:`GUARDED` paths."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind in ("http", "websocket"):
            path = scope["path"]
            if any(path == p or path.startswith(f"{p}/") for p in GUARDED):
                headers = {k.lower(): v.decode("latin-1") for k, v in scope["headers"]}
                if not allowed(headers.get(b"origin"), headers.get(b"host")):
                    await self._refuse(kind, scope, receive, send)
                    return
        await self.app(scope, receive, send)

    async def _refuse(self, kind: str, scope: Any, receive: Any, send: Any) -> None:
        if kind == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        from starlette.responses import JSONResponse  # noqa: PLC0415

        answer = JSONResponse(
            {
                "error": "This page may not control the robot. Open the robot's own page."
            },
            status_code=403,
        )
        await answer(scope, receive, send)
