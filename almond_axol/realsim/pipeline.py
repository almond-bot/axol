"""Scan to twin: the agent's loop, and a plain build without the agent.

:func:`agent` runs the robot's chat agent (its configured provider, model and
key, :class:`~almond_axol.agent.chat.AgentChat`) on one request: make a
faithful twin of a scan with the twin tools, and report what is measured and
what was inferred. It prints the agent's progress as it goes. Nothing moves:
without a robot session the moving tools refuse, and ``scan_scene`` is left
out of the request.

:func:`make` is the deterministic baseline: register, fuse, the first guess
at items, export and check, with no judgment and nothing inferred.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from . import root

AGENT_REQUEST = """\
Make a simulator twin of the scan {scan!r}, named {twin!r}, that looks and \
behaves like the real place. Use make_twin, then look at the views \
(twin_view) and decide what each thing is: separate every movable item from \
the map (shelf frame, boards, walls, floor) with twin_segment and name it, \
with its kind and material. Infer what no view saw with twin_infer (the back \
of a box against the shelf, a board continuing behind things, contents), \
each with a reason and a confidence, and set physical properties. Run \
twin_check, look at the difference images, fix what doesn't match, and \
repeat until it passes and you judge the twin faithful. If a part can't be \
right without more views, list the views you'd need (camera, where, looking \
at what). Nothing may move: don't use scan_scene or any tool that moves the \
robot. End with a report: each item, what is measured and what you \
inferred, and the check's numbers."""


def capture_folder(name: str) -> Path:
    p = Path(name)
    if (p / "manifest.json").exists():
        return p
    return root() / "captures" / name


def make(
    scan: str, twin: str | None = None, *, views: tuple[int, ...] = (0,)
) -> dict[str, Any]:
    """The plain build (module docs): its summary, export and check."""
    from . import build  # noqa: PLC0415
    from .model import Capture  # noqa: PLC0415
    from .twin import Work  # noqa: PLC0415

    t0 = time.monotonic()
    work = Work.create(Capture.load(capture_folder(scan)), twin or scan)
    work.save()
    t1 = time.monotonic()
    exported = build.export(work)
    t2 = time.monotonic()
    report = build.check(work, save_views=views)
    t3 = time.monotonic()
    return {
        "twin": work.name,
        "summary": work.summary(),
        "exported": exported,
        "check": report,
        "seconds": {
            "make": round(t1 - t0, 1),
            "export": round(t2 - t1, 1),
            "check": round(t3 - t2, 1),
        },  # fmt: skip
    }


def agent(
    scan: str, twin: str | None = None, *, printer: Any = print,
    timeout_s: float = 3600.0, **chat_kw: Any,
) -> dict[str, Any]:  # fmt: skip
    """Run the agent's twin loop on ``scan`` (module docs); the conversation
    items and the twin's last summary."""
    from ..agent.chat import AgentChat  # noqa: PLC0415
    from ..agent.robot import RobotTools  # noqa: PLC0415

    twin = twin or f"{Path(scan).name}_twin"
    # chat_kw: the chat's own keys, settings and client (tests pass fakes).
    chat = AgentChat(RobotTools(lambda: None, None), **chat_kw)

    async def main() -> list[dict[str, Any]]:
        queue = chat.subscribe()
        await chat.handle(
            {"type": "send", "text": AGENT_REQUEST.format(scan=scan, twin=twin)}
        )
        items: dict[Any, dict[str, Any]] = {}
        end = time.monotonic() + timeout_s
        busy_seen = False
        while time.monotonic() < end:
            try:
                msg = await asyncio.wait_for(queue.get(), 1.0)
            except asyncio.TimeoutError:
                continue
            if msg.get("type") == "status":
                busy_seen = busy_seen or bool(msg.get("busy"))
                if busy_seen and not msg.get("busy"):
                    break
            if msg.get("type") == "item":
                it = msg["item"]
                if it.get("status") in ("running", "streaming"):
                    continue
                if it["id"] not in items:
                    printer(_line(it))
                items[it["id"]] = it
        return list(items.values())

    items = asyncio.run(main())
    out: dict[str, Any] = {"twin": twin, "items": len(items)}
    try:
        from .twin import Work  # noqa: PLC0415

        out["summary"] = Work.load(twin).summary()
    except FileNotFoundError:
        out["summary"] = None
    return out


def _line(it: dict[str, Any]) -> str:
    kind = it.get("kind")
    if kind == "tool":
        return f"[tool] {it.get('label') or it.get('name')}: {str(it.get('result', ''))[:300]}"
    if kind in ("assistant", "user", "error"):
        return f"[{kind}] {it.get('text', '')}"
    return json.dumps(it)[:300]
