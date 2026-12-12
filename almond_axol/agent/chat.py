"""The robot agent's chat: Claude, the operator's messages, and the robot's tools.

The Teleop page's chat window talks to one :class:`AgentChat` in ``axol
serve``. Each message from the operator goes to Claude through the Claude
Agent SDK (``claude-agent-sdk``, which runs its bundled Claude Code binary)
with the robot's tools as an in-process MCP server and none of Claude
Code's own tools. Claude then works through the task on its own: it looks
through the cameras, picks points in the images, moves the arms, grips,
drives to waypoints and reports back. The operator's **Stop** ends the
turn and stops whatever moves.

Claude signs in with an Anthropic API key the operator saves in the chat
(:class:`AgentKeys`, ``~/.almond/agent.json``, readable only by its owner),
or ``ANTHROPIC_API_KEY`` in the service's environment. The key never goes
back to the page.

The page sees the conversation as items (``{"id", "kind", ...}``): ``user``
and ``assistant`` text, ``tool`` calls with a short label, their status and
any image the tool used, and ``error`` lines. :meth:`AgentChat.subscribe`
gives a queue of ``{"type": "item", "item": ...}`` and ``{"type":
"status", ...}`` messages, starting with the whole conversation.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils.paths import almond_path
from .robot import AgentError, RobotTools

_logger = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
# Most tool calls in one reply to the operator.
MAX_TURNS = 80
# Seconds between checks while driving to a waypoint, and the longest drive.
NAV_POLL_S = 0.25
NAV_TIMEOUT_S = 600.0
# Images kept in the conversation for the page are at most this wide.
THUMB_WIDTH = 480

KEY_PATH = almond_path("agent.json")

SYSTEM_PROMPT = """\
You control Axol, a dual-arm robot from Almond, for the operator who is \
chatting with you. Each arm has a parallel gripper. On Axol on Jelly the \
arms sit on a lift and a driving base with a lidar map of the building.

Do the operator's task with your tools, step by step, and report briefly \
what you did and what you saw. You act on your own: each tool moves the \
real robot as soon as you call it. The operator can press Stop at any time.

How to work:
- Start with robot_state to see what is connected, which cameras there are \
and which waypoints are on the map.
- To go somewhere, use navigate with a waypoint name. Look before you act \
once you get there.
- To see, use look with a camera. Head cameras see the workspace, wrist \
cameras see close up. Pixel coordinates are in the image you were given: \
x to the right, y down, from the top-left corner.
- To pick something up, look, then call pick with the pixel at the middle \
of the object's top. The gripper comes straight down by default \
(approach "above"); use "surface" to come in along the surface instead, \
for example for a handle on a vertical face. Set angle_deg to turn the \
gripper so its fingers close across the narrow side of the object: 0 \
closes the fingers left and right in the head camera's view when you face \
forward, 90 closes them front and back.
- After a pick, look again to check the object is in the gripper. If it \
isn't, try again with a better point or angle, at most twice, then tell the \
operator.
- To put something down, look, then call place with the pixel of a clear \
spot on a surface.
- Use go_to_rest to bring both arms back in, for example before driving.
- If a tool says something is in the way or out of reach, try another \
point, approach or arm, or tell the operator what blocks you. Don't guess \
coordinates you haven't seen.
- Keep replies short: a sentence or two per step, plain words, no \
markdown headings.
"""


class AgentKeys:
    """The Anthropic API key the agent signs in with (see the module docs)."""

    def __init__(
        self, path: Path = KEY_PATH, env: dict[str, str] | None = None
    ) -> None:
        self._path = path
        self._env = os.environ if env is None else env

    def _saved(self) -> str | None:
        try:
            data = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return None
        key = data.get("apiKey") if isinstance(data, dict) else None
        return key if isinstance(key, str) and key.strip() else None

    def key(self) -> str | None:
        return self._saved() or (self._env.get("ANTHROPIC_API_KEY") or None)

    def status(self) -> dict[str, Any]:
        saved = self._saved()
        key = saved or self._env.get("ANTHROPIC_API_KEY") or None
        return {
            "configured": key is not None,
            "source": "saved" if saved else ("environment" if key else None),
            "hint": None if key is None else f"…{key[-4:]}",
        }

    def save(self, key: str) -> None:
        key = key.strip()
        if not key.startswith("sk-ant-") or len(key) < 20:
            raise ValueError(
                "That isn't an Anthropic API key. It starts with sk-ant-. "
                "Create one at console.anthropic.com."
            )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"apiKey": key}, f)
        os.replace(tmp, self._path)

    def forget(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._path.unlink()


@dataclass
class _Run:
    """One reply to the operator: its task, and the tool items open in it."""

    task: asyncio.Task[None] | None = None
    tools: dict[str, list[int]] = field(default_factory=dict)
    """Running tool items by tool name, oldest first."""
    images: dict[str, list[str]] = field(default_factory=dict)
    """Images a tool showed before its item arrived, by tool name."""


def _thumb(jpeg: bytes) -> str:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is not None and img.shape[1] > THUMB_WIDTH:
        h = max(1, round(img.shape[0] * THUMB_WIDTH / img.shape[1]))
        img = cv2.resize(img, (THUMB_WIDTH, h), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            jpeg = data.tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def tool_label(name: str, args: dict[str, Any]) -> str:
    """A short line for the page about one tool call."""
    name = name.rsplit("__", 1)[-1]
    camera = args.get("camera")
    arm = args.get("arm")
    side = f"{arm} " if arm in ("left", "right") else ""
    if name == "look":
        return f"Looking through the {camera} camera"
    if name == "pick":
        return f"Picking with the {side}gripper" if side else "Picking"
    if name == "place":
        return f"Putting it down with the {side}gripper"
    if name == "reach_point":
        return (
            f"Moving the {side}gripper to a point"
            if side
            else "Moving a gripper to a point"
        )
    if name == "move_gripper":
        return f"Moving the {side}gripper"
    if name == "set_gripper":
        opening = args.get("opening")
        verb = (
            "Closing"
            if isinstance(opening, (int, float)) and opening <= 0.05
            else "Opening"
        )
        return f"{verb} the {side}gripper"
    if name == "go_to_rest":
        return "Bringing the arms to rest"
    if name == "navigate":
        return f"Driving to {args.get('waypoint')}"
    if name == "robot_state":
        return "Checking the robot"
    return name.replace("_", " ").capitalize()


class AgentChat:
    """The conversation with Claude, shared by every open chat window.

    Args:
        tools: The robot's actions.
        nav_request: Runs a nav request (``LidarHub.nav_request``) on the
            event loop; returns the problem or None.
        nav_now: The drive's status (``LidarHub.nav_now``), or None.
        keys: Where the API key is.
        client_factory: Makes a connected Agent SDK client from options
            (tests pass a fake).
    """

    def __init__(
        self,
        tools: RobotTools,
        *,
        nav_request: Callable[[dict[str, Any]], str | None] | None = None,
        nav_now: Callable[[], dict[str, Any] | None] | None = None,
        keys: AgentKeys | None = None,
        model: str = MODEL,
        client_factory: Callable[[Any], Awaitable[Any]] | None = None,
        workdir: Path | None = None,
    ) -> None:
        self.tools = tools
        self._nav_request = nav_request
        self._nav_now = nav_now
        self.keys = keys or AgentKeys()
        self.model = model
        self._client_factory = client_factory or _connect
        self._workdir = workdir or almond_path("agent")
        self._client: Any = None
        self._items: list[dict[str, Any]] = []
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._run = _Run()
        self._busy = False
        self._stopping = False

    # -- the page ----------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {"type": "status", "busy": self._busy, "key": self.keys.status()}

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        queue.put_nowait({"type": "items", "items": list(self._items)})
        queue.put_nowait(self.status())
        self._subs.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(queue)

    def _send(self, message: dict[str, Any]) -> None:
        for queue in list(self._subs):
            queue.put_nowait(message)

    def _add(self, kind: str, **fields: Any) -> dict[str, Any]:
        item = {"id": len(self._items) + 1, "kind": kind, "at": time.time(), **fields}
        self._items.append(item)
        self._send({"type": "item", "item": item})
        return item

    def _update(self, item: dict[str, Any], **fields: Any) -> None:
        item.update(fields)
        self._send({"type": "item", "item": item})

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._send(self.status())

    def announce_key(self) -> None:
        """Tell the page the key changed."""
        self._send(self.status())

    # -- requests ------------------------------------------------------------------

    async def handle(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "send":
            text = message.get("text")
            if isinstance(text, str) and text.strip():
                await self.send(text.strip())
        elif kind == "stop":
            await self.stop()
        elif kind == "reset":
            await self.reset()

    async def send(self, text: str) -> None:
        if self._busy:
            self._add(
                "error", text="Wait for the current task to finish, or press Stop."
            )
            return
        if self.keys.key() is None:
            self._add("error", text="Add an Anthropic API key to start.")
            return
        self._add("user", text=text)
        self._set_busy(True)
        self.tools.resume()
        self._run = _Run()
        self._run.task = asyncio.create_task(self._reply(text))

    async def stop(self) -> None:
        """End the reply and stop whatever moves."""
        if not self._busy:
            # Nothing of ours runs, but stop the robot anyway.
            await asyncio.to_thread(self.tools.interrupt)
            self.tools.resume()
            return
        self._stopping = True
        await asyncio.to_thread(self.tools.interrupt)
        if self._nav_request is not None:
            with contextlib.suppress(Exception):
                self._nav_request({"type": "nav-stop"})
        client = self._client
        if client is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(client.interrupt(), 5.0)
        task = self._run.task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), 10.0)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()
                await self._drop_client()
            except Exception:  # noqa: BLE001 - reported in the reply
                pass

    async def reset(self) -> None:
        """Stop, and start a new conversation."""
        await self.stop()
        await self._drop_client()
        self._items = []
        self._send({"type": "items", "items": []})

    async def close(self) -> None:
        await self.stop()
        await self._drop_client()

    async def _drop_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(client.disconnect(), 5.0)

    # -- talking to Claude ------------------------------------------------------------

    async def _reply(self, text: str) -> None:
        try:
            if self._client is None:
                self._client = await self._client_factory(self._options())
            client = self._client
            await client.query(text)
            async for message in client.receive_response():
                self._on_message(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - shown in the chat
            _logger.exception("agent: the reply failed")
            self._add("error", text=_problem(exc))
            await self._drop_client()
        finally:
            for ids in self._run.tools.values():
                for i in ids:
                    item = self._items[i - 1] if 0 < i <= len(self._items) else None
                    if item is not None and item.get("status") == "running":
                        self._update(item, status="stopped")
            self._run.tools = {}
            if self._stopping:
                self._add("note", text="Stopped.")
            self._stopping = False
            self.tools.resume()
            self._set_busy(False)

    def _on_message(self, message: Any) -> None:
        from claude_agent_sdk import (  # noqa: PLC0415
            AssistantMessage,
            ResultMessage,
            TextBlock,
            ToolResultBlock,
            ToolUseBlock,
            UserMessage,
        )

        if isinstance(message, AssistantMessage):
            if message.error:
                # The CLI also says it as text: show it once, in our words.
                self._add("error", text=_assistant_error(str(message.error)))
                return
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    self._add("assistant", text=block.text.strip())
                elif isinstance(block, ToolUseBlock):
                    name = block.name.rsplit("__", 1)[-1]
                    item = self._add(
                        "tool",
                        name=name,
                        toolUseId=block.id,
                        label=tool_label(name, block.input or {}),
                        input=block.input,
                        status="running",
                    )
                    waiting = self._run.images.get(name)
                    if waiting:
                        self._update(item, image=waiting.pop(0))
                    else:
                        self._run.tools.setdefault(name, []).append(item["id"])
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    self._finish_tool(block)
        elif isinstance(message, ResultMessage):
            if message.is_error and message.subtype != "success":
                if message.subtype == "error_max_turns":
                    self._add(
                        "error", text="That took too many steps. Ask again to go on."
                    )
                elif not self._stopping:
                    self._add(
                        "error", text=message.result or "Claude stopped with an error."
                    )

    def _finish_tool(self, block: Any) -> None:
        for item in reversed(self._items):
            if (
                item.get("kind") == "tool"
                and item.get("toolUseId") == block.tool_use_id
            ):
                text = _result_text(block.content)
                self._update(
                    item,
                    status="failed" if block.is_error else "done",
                    result=text[:2000] if text else None,
                )
                ids = self._run.tools.get(item["name"], [])
                if item["id"] in ids:
                    ids.remove(item["id"])
                return

    def _attach(self, name: str, jpeg: bytes) -> None:
        """Show ``jpeg`` on the oldest running call of tool ``name``."""
        image = _thumb(jpeg)
        ids = [
            i
            for i in self._run.tools.get(name) or []
            if not self._items[i - 1].get("image")
        ]
        if not ids:
            self._run.images.setdefault(name, []).append(image)
            return
        self._update(self._items[ids[0] - 1], image=image)

    def _options(self) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions  # noqa: PLC0415

        server = build_tool_server(self)
        names = [f"mcp__axol__{t.name}" for t in server_tools(self)]
        self._workdir.mkdir(parents=True, exist_ok=True)
        key = self.keys.key() or ""
        return ClaudeAgentOptions(
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
            tools=[],
            mcp_servers={"axol": server},
            allowed_tools=names,
            permission_mode="dontAsk",
            setting_sources=[],
            max_turns=MAX_TURNS,
            cwd=str(self._workdir),
            env={
                "ANTHROPIC_API_KEY": key,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            },
            stderr=lambda line: _logger.debug("agent cli: %s", line.rstrip()),
        )

    # -- tools ---------------------------------------------------------------------------

    async def run_tool(self, name: str, work: Callable[[], Any]) -> dict[str, Any]:
        """Run a blocking robot action off the event loop; its result as
        MCP content (an error the agent reads when it fails)."""
        try:
            result = await asyncio.to_thread(work)
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: %s failed", name)
            return _error(f"{name} failed: {exc}")
        return _text(result)

    async def look(self, camera: str) -> dict[str, Any]:
        try:
            jpeg, info = await asyncio.to_thread(self.tools.look, camera)
        except AgentError as exc:
            return _error(str(exc))
        self._attach("look", jpeg)
        return {
            "content": [
                {
                    "type": "image",
                    "data": base64.b64encode(jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                },
                {
                    "type": "text",
                    "text": f"The {camera} camera now, {info['width']} x {info['height']} pixels.",
                },
            ]
        }

    async def at_point(
        self, name: str, camera: str, x: float, y: float, work: Callable[[], Any]
    ) -> dict[str, Any]:
        """A tool that acts on a pixel: shows the pixel, then runs ``work``."""
        try:
            jpeg = await asyncio.to_thread(self.tools.marked, camera, x, y)
        except AgentError as exc:
            return _error(str(exc))
        self._attach(name, jpeg)
        return await self.run_tool(name, work)

    async def navigate(self, waypoint: str) -> dict[str, Any]:
        if self._nav_request is None or self._nav_now is None:
            return _error("This robot has no map to drive on.")
        problem = self._nav_request(
            {"type": "nav-goto", "targets": [{"waypoint": waypoint}]}
        )
        if problem:
            return _error(problem)
        # The drive starts at once: any end state from here on is this drive's.
        loop = asyncio.get_running_loop()
        end = loop.time() + NAV_TIMEOUT_S
        while True:
            await asyncio.sleep(NAV_POLL_S)
            if self._stopping:
                return _error("Stopped by the operator.")
            nav = self._nav_now() or {}
            state = nav.get("state")
            if state == "arrived":
                return _text({"arrived": waypoint})
            if state in ("failed", "stopped", "not localized", "idle"):
                return _error(nav.get("message") or f"The drive ended ({state}).")
            if loop.time() > end:
                self._nav_request({"type": "nav-stop"})
                return _error("The drive took too long and was stopped.")

    def state(self) -> dict[str, Any]:
        out = self.tools.state()
        nav = self._nav_now() if self._nav_now is not None else None
        if nav is not None:
            out["map"] = {
                "drive": nav.get("state"),
                "waypoints": [w.get("name") for w in nav.get("waypoints") or []],
            }
            if nav.get("driveBlocker"):
                out["map"]["blocker"] = nav["driveBlocker"]
        return out


def _text(result: Any) -> dict[str, Any]:
    text = result if isinstance(result, str) else json.dumps(result)
    return {"content": [{"type": "text", "text": text}]}


def _error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(c.get("text", ""))
            for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        ).strip()
    return ""


def _assistant_error(kind: str) -> str:
    return {
        "authentication_failed": "The API key was refused. Check it, or add a new one.",
        "billing_error": "The API key's account is out of credit. Add credit at console.anthropic.com.",
        "rate_limit": "Claude is rate limited. Wait a minute, then ask again.",
        "server_error": "Claude is unavailable right now. Try again shortly.",
    }.get(kind, f"Claude reported a problem ({kind}).")


def _problem(exc: BaseException) -> str:
    if isinstance(exc, ImportError):
        return "The agent isn't installed on this robot. Update Axol."
    text = str(exc)
    lowered = text.lower()
    if "connect" in lowered or "network" in lowered or "resolve" in lowered:
        return "The robot can't reach Claude. Check the robot's internet connection."
    if "not found" in lowered and "cli" in lowered:
        return "The agent isn't installed on this robot. Update Axol."
    return f"The agent stopped: {text}" if text else "The agent stopped."


async def _connect(options: Any) -> Any:
    from claude_agent_sdk import ClaudeSDKClient  # noqa: PLC0415

    client = ClaudeSDKClient(options)
    await client.connect()
    return client


# -- the tool server ------------------------------------------------------------------

_POINT = {
    "camera": {"type": "string", "description": "The camera you looked through."},
    "x": {
        "type": "number",
        "description": "Pixel column in that image, from the left.",
    },
    "y": {"type": "number", "description": "Pixel row in that image, from the top."},
}
_ARM = {
    "type": "string",
    "enum": ["left", "right", "auto"],
    "description": "Which arm. auto: the one on the point's side.",
}


def server_tools(chat: AgentChat) -> list[Any]:
    """The robot's tools, bound to ``chat``."""
    from claude_agent_sdk import tool  # noqa: PLC0415

    tools = chat.tools

    def schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }

    def arm_of(args: dict[str, Any]) -> str | None:
        arm = args.get("arm")
        return arm if arm in ("left", "right") else None

    @tool(
        "robot_state",
        "What is connected now: the arms (each gripper's position in cm in the "
        "torso frame: x forward, y left, z up, and its opening from 0 closed to 1 "
        "open), the lift, the cameras you can look through, and on a mobile "
        "robot the map's waypoints.",
        schema({}, []),
    )
    async def robot_state(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool("robot_state", chat.state)

    @tool(
        "look",
        "See through a camera: returns its newest image. Use the pixel "
        "coordinates of this image with pick, place and reach_point.",
        schema({"camera": _POINT["camera"]}, ["camera"]),
    )
    async def look(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.look(str(args.get("camera", "")))

    @tool(
        "pick",
        "Pick up the object at a pixel of the last image from a camera: open "
        "the gripper, line up 10 cm away, go in, close, and lift 10 cm. The lift "
        "and base move first if the arm can't reach from here.",
        schema(
            {
                **_POINT,
                "arm": _ARM,
                "approach": {
                    "type": "string",
                    "enum": ["above", "surface"],
                    "description": "above: straight down (default). surface: along the surface's normal.",
                },
                "angle_deg": {
                    "type": "number",
                    "description": "Turn of the gripper about its approach (degrees). Leave out to keep its turn now.",
                },
            },
            ["camera", "x", "y"],
        ),
    )
    async def pick(args: dict[str, Any]) -> dict[str, Any]:
        camera, x, y = str(args["camera"]), float(args["x"]), float(args["y"])
        angle = args.get("angle_deg")
        return await chat.at_point(
            "pick",
            camera,
            x,
            y,
            lambda: tools.pick(
                camera,
                x,
                y,
                arm=arm_of(args),
                approach="surface" if args.get("approach") == "surface" else "above",
                angle_deg=None if angle is None else float(angle),
            ),
        )

    @tool(
        "place",
        "Put down what an arm holds on the surface at a pixel of the last image "
        "from a camera: come down from above, open the gripper and back off.",
        schema(
            {
                **_POINT,
                "arm": {
                    "type": "string",
                    "enum": ["left", "right"],
                    "description": "The arm that holds it.",
                },
                "height_cm": {
                    "type": "number",
                    "description": "How far above the surface to let go (cm, default 2).",
                },
            },
            ["camera", "x", "y", "arm"],
        ),
    )
    async def place(args: dict[str, Any]) -> dict[str, Any]:
        camera, x, y = str(args["camera"]), float(args["x"]), float(args["y"])
        height = float(args.get("height_cm", 2.0))
        return await chat.at_point(
            "place",
            camera,
            x,
            y,
            lambda: tools.place(camera, x, y, arm=str(args["arm"]), height_cm=height),
        )

    @tool(
        "reach_point",
        "Move a gripper to 10 cm from a pixel of the last image from a camera, "
        "open, without going in. For pointing, or to look closer with a wrist camera.",
        schema(
            {
                **_POINT,
                "arm": _ARM,
                "approach": {"type": "string", "enum": ["above", "surface"]},
            },
            ["camera", "x", "y"],
        ),
    )
    async def reach_point(args: dict[str, Any]) -> dict[str, Any]:
        camera, x, y = str(args["camera"]), float(args["x"]), float(args["y"])
        return await chat.at_point(
            "reach_point",
            camera,
            x,
            y,
            lambda: tools.reach_point(
                camera,
                x,
                y,
                arm=arm_of(args),
                approach="surface" if args.get("approach") == "surface" else "above",
            ),
        )

    @tool(
        "move_gripper",
        "Move a gripper by a few centimetres in the torso frame (x forward, y "
        "left, z up), keeping its orientation.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "dx_cm": {"type": "number"},
                "dy_cm": {"type": "number"},
                "dz_cm": {"type": "number"},
            },
            ["arm", "dx_cm", "dy_cm", "dz_cm"],
        ),
    )
    async def move_gripper(args: dict[str, Any]) -> dict[str, Any]:
        d = [float(args.get(k, 0.0)) / 100.0 for k in ("dx_cm", "dy_cm", "dz_cm")]
        if any(abs(v) > 0.5 for v in d):
            return _error("Move at most 50 cm at a time.")
        return await chat.run_tool(
            "move_gripper", lambda: tools.move_by(str(args["arm"]), *d)
        )

    @tool(
        "set_gripper",
        "Open or close a gripper: opening 0 is closed, 1 is fully open.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "opening": {"type": "number", "minimum": 0, "maximum": 1},
            },
            ["arm", "opening"],
        ),
    )
    async def set_gripper(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "set_gripper", lambda: tools.grip(str(args["arm"]), float(args["opening"]))
        )

    @tool(
        "go_to_rest",
        "Bring both arms to their rest pose, round anything in the scene. Do this "
        "before driving.",
        schema({}, []),
    )
    async def go_to_rest(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool("go_to_rest", tools.rest)

    @tool(
        "navigate",
        "Drive the base to a waypoint on the map (Axol on Jelly), steering on "
        "the lidar. Returns when it arrives or can't get there.",
        schema(
            {"waypoint": {"type": "string", "description": "The waypoint's name."}},
            ["waypoint"],
        ),
    )
    async def navigate(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.navigate(str(args.get("waypoint", "")))

    return [
        robot_state,
        look,
        pick,
        place,
        reach_point,
        move_gripper,
        set_gripper,
        go_to_rest,
        navigate,
    ]


def build_tool_server(chat: AgentChat) -> Any:
    from claude_agent_sdk import create_sdk_mcp_server  # noqa: PLC0415

    return create_sdk_mcp_server("axol", tools=server_tools(chat))
