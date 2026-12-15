"""The robot agent's chat: Claude, the operator's messages, and the robot's tools.

The Teleop page's chat window talks to one :class:`AgentChat` in ``axol
serve``. Each message from the operator goes to Claude through the Claude
Agent SDK (``claude-agent-sdk``, which runs its bundled Claude Code binary)
with the robot's tools as an in-process MCP server and none of Claude
Code's own tools. Claude then works through the task on its own: it looks
through the cameras, picks points in the images, moves the arms, grips,
moves the lift, checks drawings of the robot and the map, drives the base
(only on a robot with a lidar, localized on a saved map) and reports back. The operator's **Stop** ends the
turn and stops whatever moves.

The operator chooses the model and effort (:class:`AgentSettings`); a
change applies from their next message, on a new client that resumes the
same conversation.

The operator can also choose an OpenAI model: then the same tools run
through OpenAI's Responses API (:mod:`.openai_client`, a client with the
Agent SDK client's interface), and the reply loop below doesn't change.

Each provider signs in with its own API key, which the operator saves in the
chat (:class:`AgentKeys`, ``~/.almond/agent.json``, readable only by its
owner), or ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` in the service's
environment. Keys never go back to the page.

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
import math
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils.paths import almond_path
from .memory import AgentMemory, MemoryProblem
from .openai_client import OpenAIAgentClient, OpenAIOptions
from .robot import AgentError, RobotTools

_logger = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
EFFORT = "high"
# The models the operator can choose, Claude's then OpenAI's, best first, and
# their names on the page.
MODELS: tuple[tuple[str, str], ...] = (
    ("claude-fable-5-2", "Fable 5.2"),
    ("claude-opus-5-5", "Opus 5.5"),
    ("claude-sonnet-5-5", "Sonnet 5.5"),
    ("claude-haiku-5-5", "Haiku 5.5"),
    ("gpt-6.3-astra", "GPT-6.3 Astra"),
    ("gpt-6.2-sol", "GPT-6.2 Sol"),
    ("gpt-6.1-terra", "GPT-6.1 Terra"),
    ("gpt-6-luna", "GPT-6 Luna"),
)
# The model the chat moves to when it changes provider by itself (the robot
# has a key for the other one only): the one that suits most tasks.
PROVIDER_MODEL: dict[str, str] = {
    "anthropic": MODEL,
    "openai": "gpt-6.2-sol",
}
# Who runs each model: Claude through the Agent SDK, OpenAI's through
# openai_client.py. Each has its own key.
PROVIDERS: dict[str, dict[str, str]] = {
    "anthropic": {
        "name": "Claude",
        "company": "Anthropic",
        "env": "ANTHROPIC_API_KEY",
        "field": "apiKey",
        "console": "console.anthropic.com",
        "prefix": "sk-ant-",
    },
    "openai": {
        "name": "OpenAI",
        "company": "OpenAI",
        "env": "OPENAI_API_KEY",
        "field": "openaiKey",
        "console": "platform.openai.com",
        "prefix": "sk-",
    },
}


def provider_of(model: str) -> str:
    """Which provider runs ``model``."""
    return "openai" if model.startswith("gpt-") else "anthropic"


EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
# Most tool calls in one reply to the operator.
MAX_TURNS = 80
# Seconds between checks while driving to a waypoint, and the longest drive.
NAV_POLL_S = 0.25
NAV_TIMEOUT_S = 600.0
# Seconds to open a TLS connection to the API before a message is refused.
REACH_TIMEOUT_S = 5.0
# Seconds without a first reply to a message before the chat says it waits.
WAIT_NOTE_S = 30.0
API_HOST = "api.anthropic.com"
NO_INTERNET = "The robot can't reach Claude. Check the robot's internet connection."


def no_internet(provider: str = "anthropic") -> str:
    name = PROVIDERS[provider]["name"]
    return f"The robot can't reach {name}. Check the robot's internet connection."


# Images kept in the conversation for the page are at most this wide.
THUMB_WIDTH = 480
# The most one move_base call drives (m) and turns (degrees).
MAX_BASE_MOVE_M = 1.0
MAX_BASE_TURN_DEG = 180.0
# face_point turns until the point is this close to straight ahead (degrees,
# about what navigation's heading tolerance allows), in at most this many turns.
FACE_TOLERANCE_DEG = 6.0
FACE_TURNS = 3
# The tools that read and write the agent's memory: the attempt log leaves
# them out.
MEMORY_TOOLS = frozenset(
    {
        "remember",
        "recall",
        "forget",
        "past_attempts",
        "save_skill",
        "list_skills",
        "use_skill",
    }
)

NO_LIDAR = (
    "This robot has no lidar, so the agent can't move the base. Ask the "
    "operator to drive it."
)
NO_SAVED_MAP = (
    "The base moves only on a saved map. Ask the operator to choose the saved "
    "map in Teleop's map."
)
NOT_LOCALIZED = (
    "The robot isn't found on the map yet. Ask the operator to press Find "
    "robot, or to drive it to an area the map covers."
)
NO_MAP_RUNNING = "The map isn't running. Ask the operator to show the map in Teleop."

KEY_PATH = almond_path("agent.json")
SETTINGS_PATH = almond_path("agent-settings.json")

SYSTEM_PROMPT = """\
You control Axol, a dual-arm robot from Almond, for the operator who is \
chatting with you. Each arm has a parallel gripper. On Axol on Jelly the \
arms sit on a lift and a driving base, and a robot with a lidar has a map \
of the building.

Do the operator's task with your tools, step by step, and report briefly \
what you did and what you saw. You act on your own: each tool moves the \
real robot as soon as you call it. The operator can press Stop at any time.

How to work:
- Start with robot_state to see what is connected, which cameras there are \
and which waypoints are on the map.
- To see, use look with a camera. Head cameras see the workspace, wrist \
cameras see close up. Pixel coordinates are in the image you were given: \
x to the right, y down, from the top-left corner.
- To see the robot itself (where the arms and grippers are, how open the \
grippers are, how high the lift is), use see_robot. Use it when you aren't \
sure how the arms stand, for example before a move near the robot's body.
- To pick something up, look, then call pick with two pixels: where the two \
fingers should touch the object, on opposite sides of it, across its \
narrowest part. For a long object, such as glasses, a pen or a phone, put \
the points on its two long edges, so the fingers close across its width, \
never on its two ends, and through the middle of its length, never near a \
corner. Put the fingers where the object is solid and stands up off the \
table: not on a clear lens, a thin rim or an edge that curves away, which \
slip out of the fingers. For folded glasses, close across the folded arms \
in the middle, not across the outside of the lenses. The gripper turns so the fingers close along the \
line between the two points, opens a little wider than the object and goes \
down until the fingers are just above the surface it stands on. Put the \
points on the object's edges, not on the background: if the middle \
between them is a clear lens or a gap, the pick takes the table's height \
there. The gripper comes straight \
down by default (approach "above"); use "surface" to come in along the \
surface instead, for example for a handle on a vertical face.
- The head camera's pixels can be a few cm off. For a small object, or \
when you aren't sure of the points, pick in three steps instead:
  1. line_up with the same points: the gripper stops 10 cm away, turned and \
open, and you get its wrist camera's view with two yellow marks where the \
fingers will close.
  2. If the marks sit on the object's two edges, go to step 3. If not, call \
align with the two finger points on that wrist image. The gripper moves \
across to them and you get a new wrist image with new marks. Check again.
  3. grasp goes in from there, closes and lifts, as pick does.
Pixels on a wrist image only work with align and measure. When aligned \
picks keep needing the same correction, line_up starts from it.
- To size an object or a gap, or to see how far something is from the \
fingers, use measure with pixels on the last image from a camera. Nothing \
moves.
- To check a move before you make it, use preview: it plans a pick, a \
reach_point or a move_gripper and says whether each stage is clear, in \
reach, and whether the lift or base would move. Nothing moves. Use it when \
a move is near the robot's body, near something in the way, or at the \
edge of the arm's reach.
- When the robot has a visual servo, pick goes the last 10 cm watching \
the object through the camera, so it lands even when the object moved a \
little. If it says it lost the object or stopped on its way in, the \
gripper is open near the object: look again and pick again.
- servo_to brings a gripper over what a camera sees (a pixel, a box \
around it, or a few words naming it) and follows it while it moves. Use \
it to hover over something, or with until "contact" to come down until \
the gripper touches it. Relay its result in plain words.
- pick reports where the jaws stopped, as they closed and again after the \
lift, and shows the picking arm's wrist camera after the lift. holding \
false means they missed or the object slipped out. holding true means they \
stopped on something: check the wrist camera image shows the object between \
the fingers before you say it is picked up. holding "unsure" means the \
jaws closed almost all the way: look at the wrist camera image to tell \
whether anything is between the fingers. Don't check with the head \
camera: the arm hides the gripper from it. If the jaws stopped much \
narrower than the object, they may hold only a thin edge. If a pick missed, \
try again with line_up, align and grasp, at most twice, then tell the \
operator.
- To put something down, look, then call place with the pixel of a clear \
spot on a surface.
- If a table is too high or too low to reach, set_lift moves the lift \
(0 lowered, 100 raised). Pick and place also move the lift on their own \
when the arm can't reach, and the base too on a robot with a lidar.
- Use go_to_rest to bring both arms back in, for example before driving.
- Moving the base needs a lidar and a saved map the robot is localized on. \
To go somewhere on the map, use navigate with a waypoint name. For a short \
move, use move_base (at most 1 m and 180 degrees per call), and to turn \
toward something you see, use face_point with its pixel. Use see_map to \
see the map from above: where the robot is and which way it faces, the \
waypoints, and what the lidar sees now. Look before you act once you get \
there.
- If a tool says something is in the way or out of reach, try another \
point, approach or arm, or tell the operator what blocks you. Don't guess \
coordinates you haven't seen.
- The robot watches every arm move while it runs. A message that starts \
with "Stopped:" means it stopped the arm on its own: something showed up \
in the 3D scene on the arm's path, the arm pushed against something, or \
the object moved. The arm holds where it stopped. Look again before the \
next move, and don't repeat the same move blindly.
- pick, line_up and grasp follow the object while the gripper comes: if it moved \
a little, the gripper goes to its new place (object_moved_cm). Going in, \
putting down and move_gripper stop at the first touch and report \
touched true. That is expected when the fingers or the held object reach \
a surface.
- Learn as you work. Before a task, recall notes for the object and the \
place, and call use_skill when a skill matches the task. Use \
past_attempts to see what you tried before and how it went. When you \
found something out the hard way (a grasp that worked on an object, a \
correction, where something is), call remember with a short note under \
the object or place. After a task of several steps that worked and is \
likely to come again, call save_skill with the steps that worked and what \
to check. The operator approves a skill before it counts.
- Keep replies short: a sentence or two per step, plain words, no \
markdown headings.
"""


class AgentKeys:
    """The API keys the agent signs in with, one per provider (see the
    module docs): saved in one file, or each provider's environment
    variable."""

    def __init__(
        self, path: Path | None = None, env: dict[str, str] | None = None
    ) -> None:
        self._path = path or KEY_PATH
        self._env = os.environ if env is None else env

    def _file(self) -> dict[str, Any]:
        try:
            data = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _saved(self, provider: str = "anthropic") -> str | None:
        key = self._file().get(PROVIDERS[provider]["field"])
        return key if isinstance(key, str) and key.strip() else None

    def key(self, provider: str = "anthropic") -> str | None:
        return self._saved(provider) or (
            self._env.get(PROVIDERS[provider]["env"]) or None
        )

    def status(self, provider: str = "anthropic") -> dict[str, Any]:
        saved = self._saved(provider)
        key = saved or self._env.get(PROVIDERS[provider]["env"]) or None
        return {
            "configured": key is not None,
            "source": "saved" if saved else ("environment" if key else None),
            "hint": None if key is None else f"…{key[-4:]}",
            "provider": provider,
        }

    @staticmethod
    def provider_of_key(key: str) -> str | None:
        """Whose key this is, from how it starts."""
        if key.startswith(PROVIDERS["anthropic"]["prefix"]):
            return "anthropic"
        if key.startswith(PROVIDERS["openai"]["prefix"]):
            return "openai"
        return None

    def save(self, key: str, provider: str | None = None) -> str:
        """Save ``key`` as its provider's; returns the provider. Raises
        :class:`ValueError` for a key that isn't one (or isn't
        ``provider``'s, when given)."""
        key = key.strip()
        found = self.provider_of_key(key) if len(key) >= 20 else None
        if found is not None and provider is not None and found != provider:
            other = PROVIDERS[found]["company"]
            raise ValueError(
                f"That is an {other} API key. Paste it in the {other} API key box."
            )
        if found is None:
            want = provider or "anthropic"
            info = PROVIDERS[want]
            raise ValueError(
                f"That isn't an {info['company']} API key. It starts with "
                f"{info['prefix']}. Create one at {info['console']}."
            )
        data = self._file()
        data[PROVIDERS[found]["field"]] = key
        self._write(data)
        return found

    def forget(self, provider: str = "anthropic") -> None:
        data = self._file()
        if data.pop(PROVIDERS[provider]["field"], None) is None:
            return
        if data:
            self._write(data)
        else:
            with contextlib.suppress(FileNotFoundError):
                self._path.unlink()

    def _write(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self._path)


def api_address(
    env: dict[str, str] | None = None, provider: str = "anthropic"
) -> tuple[str, int]:
    """The API's host and port: ``ANTHROPIC_BASE_URL``'s (or
    ``OPENAI_BASE_URL``'s) when set."""
    from urllib.parse import urlsplit  # noqa: PLC0415

    from .openai_client import API_HOST as OPENAI_HOST  # noqa: PLC0415

    variable = "OPENAI_BASE_URL" if provider == "openai" else "ANTHROPIC_BASE_URL"
    base = (os.environ if env is None else env).get(variable)
    if base:
        url = urlsplit(base if "://" in base else f"https://{base}")
        if url.hostname:
            port = url.port or (80 if url.scheme == "http" else 443)
            return url.hostname, port
    return (OPENAI_HOST if provider == "openai" else API_HOST), 443


def can_reach_api(
    timeout: float = REACH_TIMEOUT_S, provider: str = "anthropic"
) -> bool:
    """Whether the robot opens a TLS connection to the API within
    ``timeout`` s. Blocking: run it off the event loop.

    Without internet the CLI retries quietly for minutes, so a message
    checks this first. A DNS that answers with a local address and routes
    nothing out fails the connect, and a captive portal fails the
    certificate check.
    """
    import socket  # noqa: PLC0415
    import ssl  # noqa: PLC0415

    host, port = api_address(provider=provider)
    try:
        with socket.create_connection((host, port), timeout=timeout) as raw:
            if port == 80:
                return True
            context = ssl.create_default_context()
            with context.wrap_socket(raw, server_hostname=host):
                return True
    except (OSError, ValueError):
        return False


class AgentSettings:
    """The model and effort the agent runs with, saved on the robot
    (``~/.almond/agent-settings.json``, apart from the key)."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or SETTINGS_PATH

    def get(self) -> dict[str, str]:
        try:
            data = json.loads(self._path.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        model = data.get("model")
        effort = data.get("effort")
        return {
            "model": model if model in dict(MODELS) else MODEL,
            "effort": effort if effort in EFFORTS else EFFORT,
        }

    def save(
        self, model: str | None = None, effort: str | None = None
    ) -> dict[str, str]:
        """Change either or both. Raises :class:`ValueError` for one the
        agent doesn't offer."""
        now = self.get()
        if model is not None:
            if model not in dict(MODELS):
                names = [label for _, label in MODELS]
                raise ValueError(f"Choose {', '.join(names[:-1])} or {names[-1]}.")
            now["model"] = model
        if effort is not None:
            if effort not in EFFORTS:
                raise ValueError("Choose low, medium, high, xhigh or max effort.")
            now["effort"] = effort
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(now))
        os.replace(tmp, self._path)
        return now

    @staticmethod
    def choices() -> dict[str, Any]:
        return {
            "models": [
                {"id": m, "label": label, "provider": provider_of(m)}
                for m, label in MODELS
            ],
            "efforts": list(EFFORTS),
        }


@dataclass
class _Run:
    """One reply to the operator: its task, and the tool items open in it."""

    task: asyncio.Task[None] | None = None
    turn: str = ""
    """Names this reply in the attempt log."""
    request: str = ""
    """The operator's message this reply answers."""
    said: str = ""
    """The agent's last words in this reply."""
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
    if name == "line_up":
        return (
            f"Lining up the {side}gripper for a closer look"
            if side
            else "Lining up a gripper for a closer look"
        )
    if name == "servo_to":
        what = args.get("text")
        target = f" {what}" if isinstance(what, str) and what.strip() else ""
        return (
            f"Following{target} with the {side}gripper"
            if side
            else f"Following{target or ' the object'} with a gripper"
        )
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
    if name == "set_lift":
        percent = args.get("percent")
        if isinstance(percent, (int, float)):
            return f"Moving the lift to {round(percent)}%"
        return "Moving the lift"
    if name == "move_base":
        return _base_label(args)
    if name == "face_point":
        return "Turning to face a point"
    if name == "see_robot":
        return "Checking the robot's pose"
    if name == "see_map":
        return "Looking at the map"
    if name == "robot_state":
        return "Checking the robot"
    if name == "align":
        return f"Lining up the {side}gripper on the wrist camera"
    if name == "grasp":
        return f"Picking with the {side}gripper from where it lined up"
    if name == "measure":
        return f"Measuring in the {camera} camera"
    if name == "preview":
        what = str(args.get("action") or "move").replace("_", " ")
        return f"Planning a {what} without moving"
    memory = _memory_label(name, args)
    if memory is not None:
        return memory
    return name.replace("_", " ").capitalize()


def _memory_label(name: str, args: dict[str, Any]) -> str | None:
    topic = args.get("topic")
    about = f" about {topic}" if isinstance(topic, str) and topic.strip() else ""
    skill = args.get("name")
    called = f" {skill}" if isinstance(skill, str) and skill.strip() else ""
    labels = {
        "remember": f"Keeping a note{about}",
        "recall": f"Reading notes{about}",
        "forget": "Deleting a note",
        "past_attempts": "Checking earlier attempts",
        "save_skill": f"Saving the skill{called}" if called else "Saving a skill",
        "list_skills": "Listing skills",
        "use_skill": f"Reading the skill{called}" if called else "Reading a skill",
    }
    return labels.get(name)


def _base_label(args: dict[str, Any]) -> str:
    def num(key: str) -> float:
        value = args.get(key)
        return float(value) if isinstance(value, (int, float)) else 0.0

    forward, left, turn = num("forward_cm"), num("left_cm"), num("turn_deg")
    parts = []
    if abs(forward) >= 0.5:
        parts.append(f"{round(abs(forward))} cm {'forward' if forward > 0 else 'back'}")
    if abs(left) >= 0.5:
        parts.append(f"{round(abs(left))} cm {'left' if left > 0 else 'right'}")
    if abs(turn) >= 0.5:
        parts.append(f"turning {round(abs(turn))}° {'left' if turn > 0 else 'right'}")
    if not parts:
        return "Moving the base"
    return "Moving the base " + ", ".join(parts)


class AgentChat:
    """The conversation with Claude, shared by every open chat window.

    Args:
        tools: The robot's actions.
        nav_request: Runs a nav request (``LidarHub.nav_request``) on the
            event loop; returns the problem or None.
        nav_now: The drive's status (``LidarHub.nav_now``), or None.
        nav_pose: The robot's ``(x, y, yaw)`` on the saved map
            (``LidarHub.nav_pose``), or None when it isn't localized.
        map_snapshot: What the map shows now (``LidarHub.map_snapshot``).
        has_lidar: Whether the robot has a lidar (``lidar_configured``).
        keys: Where the API key is.
        settings: Where the model and effort are.
        reachable: Whether the API answers now (blocking; tests pass a fake).
        client_factory: Makes a connected Agent SDK client from options
            (tests pass a fake).
        memory: Its notes, attempts and skills (:mod:`.memory`); in
            ``workdir`` when not given.
    """

    def __init__(
        self,
        tools: RobotTools,
        *,
        nav_request: Callable[[dict[str, Any]], str | None] | None = None,
        nav_now: Callable[[], dict[str, Any] | None] | None = None,
        nav_pose: Callable[[], tuple[float, float, float] | None] | None = None,
        map_snapshot: Callable[[], dict[str, Any] | None] | None = None,
        has_lidar: Callable[[], bool] | None = None,
        keys: AgentKeys | None = None,
        settings: AgentSettings | None = None,
        client_factory: Callable[[Any], Awaitable[Any]] | None = None,
        workdir: Path | None = None,
        reachable: Callable[[], bool] | None = None,
        memory: AgentMemory | None = None,
    ) -> None:
        self.tools = tools
        self._nav_request = nav_request
        self._nav_now = nav_now
        self._nav_pose = nav_pose
        self._map_snapshot = map_snapshot
        self._has_lidar = has_lidar or (lambda: nav_request is not None)
        self.keys = keys or AgentKeys()
        self.settings = settings or AgentSettings()
        self._reachable = reachable or (lambda: can_reach_api(provider=self.provider()))
        # The model and effort the connected client runs with, and the
        # conversation's session, so a new client can pick it up.
        self._client_settings: dict[str, str] | None = None
        self._session_id: str | None = None
        # The conversation as OpenAI input items, kept across OpenAI clients.
        self._openai_history: list[dict[str, Any]] = []
        self._openai_session = uuid.uuid4().hex
        self._client_factory = client_factory or _connect
        self._workdir = workdir or almond_path("agent")
        # Notes, attempts and skills kept between tasks (agent/memory.py).
        self.memory = memory or AgentMemory(self._workdir)
        self._client: Any = None
        self._items: list[dict[str, Any]] = []
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._run = _Run()
        self._busy = False
        self._stopping = False

    # -- the page ----------------------------------------------------------------

    def provider(self) -> str:
        """Who runs the model the operator chose."""
        return provider_of(self.settings.get()["model"])

    def status(self) -> dict[str, Any]:
        return {
            "type": "status",
            "busy": self._busy,
            # The key of the chosen model's provider, then every provider's.
            "key": self.keys.status(self.provider()),
            "keys": {name: self.keys.status(name) for name in PROVIDERS},
            "settings": self.settings.get(),
            "choices": AgentSettings.choices(),
        }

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

    def take_key(self, key: str, provider: str | None = None) -> dict[str, Any]:
        """Save ``key`` (:meth:`AgentKeys.save`; ``provider``: whose key the
        operator said it is) and return the key status of the provider that
        runs the chosen model (see :meth:`_follow_keys`)."""
        self.keys.save(key, provider)
        self._follow_keys()
        return self.keys.status(self.provider())

    def drop_key(self, provider: str | None = None) -> dict[str, Any]:
        """Forget ``provider``'s saved key (None: the chosen model's) and
        return the key status of the provider that runs the chosen model
        (see :meth:`_follow_keys`)."""
        self.keys.forget(provider or self.provider())
        self._follow_keys()
        return self.keys.status(self.provider())

    def _follow_keys(self) -> None:
        """Choose a model the robot has a key for.

        When the chosen model's provider has no key and the other one does,
        switch to that provider's model (:data:`PROVIDER_MODEL`): an operator
        who saves only an OpenAI key, or removes the Anthropic one, means to
        use OpenAI.
        """
        chosen = self.provider()
        if self.keys.status(chosen)["configured"]:
            return
        for other in PROVIDERS:
            if other != chosen and self.keys.status(other)["configured"]:
                self.settings.save(model=PROVIDER_MODEL[other])
                return

    def announce_key(self) -> None:
        """Tell the page the key or the settings changed (a new model or
        effort applies from the next message)."""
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
        provider = self.provider()
        if self.keys.key(provider) is None:
            company = PROVIDERS[provider]["company"]
            self._add("error", text=f"Add an {company} API key to start.")
            return
        self._add("user", text=text)
        self._set_busy(True)
        self.tools.resume()
        self._run = _Run(turn=f"{time.time():.3f}", request=text)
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
        self._session_id = None
        self._openai_history = []
        self._openai_session = uuid.uuid4().hex
        self._items = []
        self._send({"type": "items", "items": []})

    async def close(self) -> None:
        await self.stop()
        await self._drop_client()

    async def _drop_client(self) -> None:
        client, self._client = self._client, None
        self._client_settings = None
        if client is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(client.disconnect(), 5.0)

    # -- talking to Claude ------------------------------------------------------------

    async def _reply(self, text: str) -> None:
        watch: asyncio.Task[None] | None = None
        try:
            if not await asyncio.to_thread(self._reachable):
                self._add("error", text=no_internet(self.provider()))
                await self._drop_client()
                return
            watch = asyncio.create_task(self._waiting_note())
            settings = self.settings.get()
            if self._client is not None and self._client_settings != settings:
                # A new model or effort: a new client that picks up this
                # conversation where it was.
                await self._drop_client()
            if self._client is None:
                self._client = await self._client_factory(self._options(settings))
                self._client_settings = settings
            client = self._client
            await client.query(text)
            async for message in client.receive_response():
                if watch is not None:
                    watch.cancel()
                    watch = None
                self._on_message(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - shown in the chat
            _logger.exception("agent: the reply failed")
            self._add("error", text=_problem(exc, self.provider()))
            await self._drop_client()
        finally:
            if watch is not None:
                watch.cancel()
            for ids in self._run.tools.values():
                for i in ids:
                    item = self._items[i - 1] if 0 < i <= len(self._items) else None
                    if item is not None and item.get("status") == "running":
                        self._update(item, status="stopped")
            self._run.tools = {}
            self.memory.log_end(
                turn=self._run.turn,
                task=self._run.request,
                reply=self._run.said,
                stopped=self._stopping,
            )
            if self._stopping:
                self._add("note", text="Stopped.")
            self._stopping = False
            self.tools.resume()
            self._set_busy(False)

    async def _waiting_note(self) -> None:
        """Say once that the chat still waits, when Claude hasn't answered
        a message for :data:`WAIT_NOTE_S`."""
        await asyncio.sleep(WAIT_NOTE_S)
        if not self._stopping:
            name = PROVIDERS[self.provider()]["name"]
            self._add("note", text=f"Still waiting for {name}…")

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
                self._add(
                    "error",
                    text=_assistant_error(str(message.error), self.provider()),
                )
                return
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    self._add("assistant", text=block.text.strip())
                    self._run.said = block.text.strip()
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
            if message.session_id:
                self._session_id = message.session_id
            if message.is_error and message.subtype != "success":
                if message.subtype == "error_max_turns":
                    self._add(
                        "error", text="That took too many steps. Ask again to go on."
                    )
                elif not self._stopping:
                    name = PROVIDERS[self.provider()]["name"]
                    self._add(
                        "error", text=message.result or f"{name} stopped with an error."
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
                if item["name"] not in MEMORY_TOOLS:
                    self.memory.log_attempt(
                        turn=self._run.turn,
                        task=self._run.request,
                        tool=item["name"],
                        args=item.get("input"),
                        result=text,
                        failed=bool(block.is_error),
                    )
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

    def _options(self, settings: dict[str, str] | None = None) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions  # noqa: PLC0415

        settings = settings or self.settings.get()
        if provider_of(settings["model"]) == "openai":
            return OpenAIOptions(
                model=settings["model"],
                effort=settings["effort"],
                system_prompt=SYSTEM_PROMPT + self.memory.prompt_section(),
                tools=server_tools(self),
                api_key=self.keys.key("openai") or "",
                max_turns=MAX_TURNS,
                history=self._openai_history,
                session=self._openai_session,
            )
        server = build_tool_server(self)
        names = [f"mcp__axol__{t.name}" for t in server_tools(self)]
        self._workdir.mkdir(parents=True, exist_ok=True)
        key = self.keys.key() or ""
        return ClaudeAgentOptions(
            model=settings["model"],
            effort=settings["effort"],
            resume=self._session_id,
            system_prompt=SYSTEM_PROMPT + self.memory.prompt_section(),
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

    async def line_up(self, args: dict[str, Any], arm: str | None) -> dict[str, Any]:
        """Line a gripper up over the object between two pixels and return
        its wrist camera's view from there."""
        camera = str(args["camera"])
        x1, y1 = float(args["x1"]), float(args["y1"])
        x2, y2 = float(args["x2"]), float(args["y2"])
        approach = "surface" if args.get("approach") == "surface" else "above"
        try:
            marked = await asyncio.to_thread(
                self.tools.marked_pair, camera, x1, y1, x2, y2
            )
            self._attach("line_up", marked)
            jpeg, info = await asyncio.to_thread(
                lambda: self.tools.line_up(
                    camera, x1, y1, x2, y2, arm=arm, approach=approach
                )
            )
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: line_up failed")
            return _error(f"line_up failed: {exc}")
        content: list[dict[str, Any]] = []
        if jpeg is not None:
            self._attach("line_up", jpeg)
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
        content.append({"type": "text", "text": json.dumps(info)})
        return {"content": content}

    async def image_tool(
        self, name: str, work: Callable[[], tuple[bytes | None, dict[str, Any]]]
    ) -> dict[str, Any]:
        """Run a robot action that returns an image and its numbers; the
        image goes on the page and to the agent."""
        try:
            jpeg, info = await asyncio.to_thread(work)
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: %s failed", name)
            return _error(f"{name} failed: {exc}")
        content: list[dict[str, Any]] = []
        if jpeg is not None:
            self._attach(name, jpeg)
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
        content.append({"type": "text", "text": json.dumps(info)})
        return {"content": content}

    async def pick(self, work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run a pick, then show the picking arm's wrist camera: the arm
        hides its gripper from the head camera, so the grasp is checked
        there."""
        try:
            result = await asyncio.to_thread(work)
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: pick failed")
            return _error(f"pick failed: {exc}")
        content: list[dict[str, Any]] = []
        view = None
        arm = result.get("arm") if isinstance(result, dict) else None
        if arm in ("left", "right"):
            try:
                view = await asyncio.to_thread(self.tools.wrist_view, arm)
            except AgentError:
                view = None
            except Exception:  # noqa: BLE001 - the pick's result still counts
                _logger.exception("agent: the wrist view after a pick failed")
                view = None
        if view is not None:
            jpeg, info = view
            self._attach("pick", jpeg)
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
            result["wrist_camera"] = (
                f"The image is the {info.get('camera', arm + '_arm')} camera after "
                "the lift. Check the object is between the fingers there: the "
                "arm hides the gripper from the head camera."
            )
        content.append({"type": "text", "text": json.dumps(result)})
        return {"content": content}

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

    async def servo_to(self, args: dict[str, Any], arm: str | None) -> dict[str, Any]:
        """Servo a gripper onto an object: shows the pixel (or the box's
        middle) when the target is in the image, then runs the servo."""
        camera = str(args.get("camera", ""))
        x, y, box = args.get("x"), args.get("y"), args.get("box")
        text = args.get("text")
        until = "contact" if args.get("until") == "contact" else "aligned"
        standoff = args.get("standoff_cm", 10.0)
        standoff = float(standoff) if isinstance(standoff, (int, float)) else 10.0
        mark: tuple[float, float] | None = None
        if isinstance(box, list) and len(box) == 4:
            box = tuple(float(v) for v in box)
            mark = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        else:
            box = None
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                mark = (float(x), float(y))
        if mark is None and not (isinstance(text, str) and text.strip()):
            return _error("Give a pixel on the object, a box around it, or a text.")

        def work() -> dict[str, Any]:
            return self.tools.servo_to(
                camera,
                x=None if box is not None or mark is None else mark[0],
                y=None if box is not None or mark is None else mark[1],
                box=box,
                text=None if mark is not None else str(text),
                arm=arm,
                until=until,
                standoff_cm=standoff,
            )

        if mark is not None:
            return await self.at_point("servo_to", camera, mark[0], mark[1], work)
        return await self.run_tool("servo_to", work)

    async def navigate(self, waypoint: str) -> dict[str, Any]:
        if self._nav_request is None or self._nav_now is None:
            return _error("This robot has no map to drive on.")
        problem = self._nav_request(
            {"type": "nav-goto", "targets": [{"waypoint": waypoint}]}
        )
        if problem:
            return _error(problem)
        ended = await self._drive()
        return _error(ended) if ended else _text({"arrived": waypoint})

    async def _drive(self) -> str | None:
        """Wait for the drive just started; None when it arrived, else why
        it ended."""
        assert self._nav_request is not None and self._nav_now is not None
        # The drive starts at once: any end state from here on is this drive's.
        loop = asyncio.get_running_loop()
        end = loop.time() + NAV_TIMEOUT_S
        while True:
            await asyncio.sleep(NAV_POLL_S)
            if self._stopping:
                return "Stopped by the operator."
            nav = self._nav_now() or {}
            state = nav.get("state")
            if state == "arrived":
                return None
            if state in ("failed", "stopped", "not localized", "idle"):
                return nav.get("message") or f"The drive ended ({state})."
            if loop.time() > end:
                self._nav_request({"type": "nav-stop"})
                return "The drive took too long and was stopped."

    def _base_blocker(self) -> str | None:
        """Why the agent can't move the base now, or None."""
        if self._nav_request is None or self._nav_now is None or not self._has_lidar():
            return NO_LIDAR
        if self._nav_now() is None:
            return NO_SAVED_MAP
        if self._pose() is None:
            return NOT_LOCALIZED
        return None

    def _pose(self) -> tuple[float, float, float] | None:
        return None if self._nav_pose is None else self._nav_pose()

    async def _move_base(
        self, forward: float, left: float, turn: float
    ) -> tuple[str | None, dict[str, Any]]:
        """Drive ``forward`` / ``left`` metres in the robot's frame now and
        turn ``turn`` radians, through the map's navigation. Returns why it
        didn't get there (or None) and how far it moved."""
        start = self._pose()
        if start is None:
            return NOT_LOCALIZED, {}
        x, y, yaw = start
        c, s = math.cos(yaw), math.sin(yaw)
        goal = {
            "x": x + c * forward - s * left,
            "y": y + s * forward + c * left,
            "yaw": math.remainder(yaw + turn, 2 * math.pi),
        }
        assert self._nav_request is not None
        problem = self._nav_request({"type": "nav-goto", "targets": [goal]})
        if problem:
            return problem, {}
        ended = await self._drive()
        moved: dict[str, Any] = {}
        now = self._pose()
        if now is not None:
            dx, dy = now[0] - x, now[1] - y
            moved = {
                "moved_forward_cm": round((c * dx + s * dy) * 100.0, 1),
                "moved_left_cm": round((-s * dx + c * dy) * 100.0, 1),
                "turned_deg": round(
                    math.degrees(math.remainder(now[2] - yaw, 2 * math.pi)), 1
                ),
            }
        return ended, moved

    async def move_base(
        self, forward_cm: float, left_cm: float, turn_deg: float
    ) -> dict[str, Any]:
        blocker = self._base_blocker()
        if blocker:
            return _error(blocker)
        values = (forward_cm, left_cm, turn_deg)
        if not all(math.isfinite(v) for v in values):
            return _error("Give the move as numbers.")
        if math.hypot(forward_cm, left_cm) > MAX_BASE_MOVE_M * 100.0 + 1e-6:
            return _error("Move the base at most 1 m per call.")
        if abs(turn_deg) > MAX_BASE_TURN_DEG + 1e-6:
            return _error("Turn at most 180 degrees per call.")
        ended, moved = await self._move_base(
            forward_cm / 100.0, left_cm / 100.0, math.radians(turn_deg)
        )
        if ended:
            return _error(" ".join([ended, _moved_text(moved)]).strip())
        return _text({"arrived": True, **moved})

    async def face_point(self, camera: str, x: float, y: float) -> dict[str, Any]:
        blocker = self._base_blocker()
        if blocker:
            return _error(blocker)
        try:
            jpeg = await asyncio.to_thread(self.tools.marked, camera, x, y)
            point, _normal, _T = await asyncio.to_thread(
                self.tools.locate, camera, x, y
            )
        except AgentError as exc:
            return _error(str(exc))
        self._attach("face_point", jpeg)
        turned = 0.0
        off = 0.0
        for _ in range(FACE_TURNS):
            try:
                off = await asyncio.to_thread(self.tools.bearing, point)
            except AgentError as exc:
                return _error(str(exc))
            if abs(off) <= FACE_TOLERANCE_DEG:
                break
            ended, moved = await self._move_base(0.0, 0.0, math.radians(off))
            turned += float(moved.get("turned_deg", 0.0))
            if ended:
                return _error(f"{ended} Turned {round(turned)} degrees.")
        else:
            with contextlib.suppress(AgentError):
                off = await asyncio.to_thread(self.tools.bearing, point)
        return _text(
            {
                "turned_deg": round(turned, 1),
                "point_off_straight_ahead_deg": round(off, 1),
                "next": "Look again: the cameras see from the new heading.",
            }
        )

    async def see_robot(self) -> dict[str, Any]:
        try:
            jpeg, info = await asyncio.to_thread(self.tools.robot_picture)
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: drawing the robot failed")
            return _error(f"Drawing the robot failed: {exc}")
        self._attach("see_robot", jpeg)
        return _image(jpeg, json.dumps(info))

    async def see_map(self, around_m: float | None = None) -> dict[str, Any]:
        if self._map_snapshot is None or not self._has_lidar():
            return _error(NO_LIDAR.replace("move the base", "see a map"))
        snap = self._map_snapshot()
        if snap is None:
            return _error(NO_MAP_RUNNING)
        if around_m is not None and (not math.isfinite(around_m) or around_m <= 0):
            around_m = None
        try:
            jpeg, info = await asyncio.to_thread(_draw_map, snap, around_m)
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: drawing the map failed")
            return _error(f"Drawing the map failed: {exc}")
        self._attach("see_map", jpeg)
        return _image(jpeg, json.dumps(info))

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
        blocker = self._base_blocker()
        out["base_moves"] = "available" if blocker is None else blocker
        return out


def _moved_text(moved: dict[str, Any]) -> str:
    if not moved:
        return ""
    return (
        f"It moved {moved['moved_forward_cm']} cm forward, "
        f"{moved['moved_left_cm']} cm left and turned {moved['turned_deg']} degrees."
    )


def _draw_map(
    snap: dict[str, Any], around_m: float | None
) -> tuple[bytes, dict[str, Any]]:
    """The map picture (JPEG) and what the agent reads with it."""
    from .render import map_view  # noqa: PLC0415
    from .robot import encode_jpeg  # noqa: PLC0415

    nav = snap.get("nav") or {}
    waypoints = [w for w in nav.get("waypoints") or [] if "x" in w and "y" in w]
    pose = snap.get("pose")
    source = snap.get("source")
    title = f"Map {source!r}" if source else "Live map"
    title += " from above: +x right, +y up"
    rgb, layout = map_view(
        snap.get("points"),
        pose=pose,
        scan=snap.get("scan"),
        waypoints=waypoints,
        path=nav.get("path") or None,
        obstacles=snap.get("obstacles"),
        around_m=around_m,
        title=title,
    )
    info: dict[str, Any] = {
        "map": source or "live map (not saved)",
        "map_state": snap.get("state"),
        "legend": (
            "dark grey: walls and furniture on the map; red: what the lidar "
            "sees now; blue arrow: the robot and the way it faces; purple: "
            "waypoints and their headings; green: the path of the drive; "
            "orange: obstacles that aren't on the map. Grid lines are grid_m apart."
        ),
        **layout,
    }
    if pose is not None:
        T = pose
        info["robot"] = {
            "x_m": round(float(T[0, 3]), 2),
            "y_m": round(float(T[1, 3]), 2),
            "heading_deg": round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 1),
        }
    if waypoints:
        info["waypoints"] = [
            {
                "name": w.get("name"),
                "x_m": round(float(w["x"]), 2),
                "y_m": round(float(w["y"]), 2),
                "heading_deg": round(math.degrees(float(w.get("yaw") or 0.0)), 1),
            }
            for w in waypoints
        ]
    if nav.get("localization"):
        info["localization"] = nav["localization"].get("state")
    if not source:
        info["note"] = (
            "The base moves only on a saved map. On this live map you can see "
            "the room but not drive."
        )
    return encode_jpeg(rgb), info


def _image(jpeg: bytes, text: str) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "image",
                "data": base64.b64encode(jpeg).decode("ascii"),
                "mimeType": "image/jpeg",
            },
            {"type": "text", "text": text},
        ]
    }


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


def _assistant_error(kind: str, provider: str = "anthropic") -> str:
    name = PROVIDERS[provider]["name"]
    console = PROVIDERS[provider]["console"]
    return {
        "authentication_failed": "The API key was refused. Check it, or add a new one.",
        "billing_error": f"The API key's account is out of credit. Add credit at {console}.",
        "rate_limit": f"{name} is rate limited. Wait a minute, then ask again.",
        "server_error": f"{name} is unavailable right now. Try again shortly.",
        "model_not_found": (
            "This API key can't use the model you chose. Choose another model."
        ),
    }.get(kind, f"{name} reported a problem ({kind}).")


def _problem(exc: BaseException, provider: str = "anthropic") -> str:
    if isinstance(exc, ImportError):
        return "The agent isn't installed on this robot. Update Axol."
    text = str(exc)
    lowered = text.lower()
    if "connect" in lowered or "network" in lowered or "resolve" in lowered:
        return no_internet(provider)
    if "not found" in lowered and "cli" in lowered:
        return "The agent isn't installed on this robot. Update Axol."
    return f"The agent stopped: {text}" if text else "The agent stopped."


async def _connect(options: Any) -> Any:
    from claude_agent_sdk import ClaudeSDKClient  # noqa: PLC0415

    if isinstance(options, OpenAIOptions):
        openai_client = OpenAIAgentClient(options)
        await openai_client.connect()
        return openai_client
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
        "coordinates of this image with pick, place, reach_point and face_point.",
        schema({"camera": _POINT["camera"]}, ["camera"]),
    )
    async def look(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.look(str(args.get("camera", "")))

    @tool(
        "pick",
        "Pick up an object seen in the last image from a camera. Give two "
        "pixels: where the two fingers should touch the object, on opposite "
        "sides of it. The gripper turns so its fingers close along the line "
        "between them, opens a little wider than the object, lines up 10 cm "
        "away, goes in (watching the object, on a robot with a visual servo), "
        "closes and lifts 10 cm. The lift moves first if the "
        "arm can't reach from here, and the base too on a robot with a lidar. "
        "It runs as one checked sequence: it stops and says why if something "
        "is in the way, the arm pushes on something or the object moves. "
        "It reports where the jaws stopped: holding false means they missed.",
        schema(
            {
                "camera": _POINT["camera"],
                "x1": {
                    "type": "number",
                    "description": "First finger point: pixel column, from the left.",
                },
                "y1": {
                    "type": "number",
                    "description": "First finger point: pixel row, from the top.",
                },
                "x2": {
                    "type": "number",
                    "description": "Second finger point, on the other side: pixel column.",
                },
                "y2": {
                    "type": "number",
                    "description": "Second finger point: pixel row.",
                },
                "arm": _ARM,
                "approach": {
                    "type": "string",
                    "enum": ["above", "surface"],
                    "description": "above: straight down (default). surface: along the surface's normal.",
                },
            },
            ["camera", "x1", "y1", "x2", "y2"],
        ),
    )
    async def pick(args: dict[str, Any]) -> dict[str, Any]:
        camera = str(args["camera"])
        x1, y1 = float(args["x1"]), float(args["y1"])
        x2, y2 = float(args["x2"]), float(args["y2"])
        try:
            jpeg = await asyncio.to_thread(tools.marked_pair, camera, x1, y1, x2, y2)
        except AgentError as exc:
            return _error(str(exc))
        chat._attach("pick", jpeg)  # noqa: SLF001
        return await chat.pick(
            lambda: tools.pick(
                camera,
                x1,
                y1,
                x2,
                y2,
                arm=arm_of(args),
                approach="surface" if args.get("approach") == "surface" else "above",
            )
        )

    @tool(
        "line_up",
        "Before a pick, for a closer look: the gripper lines up 10 cm away "
        "from the object between two pixels, turned and open as pick would, "
        "and you get that arm's wrist camera image from there with yellow "
        "marks where the fingers will close. If the marks sit on the "
        "object's edges, call grasp; if not, align on that image first.",
        schema(
            {
                "camera": _POINT["camera"],
                "x1": {
                    "type": "number",
                    "description": "First finger point: pixel column, from the left.",
                },
                "y1": {
                    "type": "number",
                    "description": "First finger point: pixel row, from the top.",
                },
                "x2": {
                    "type": "number",
                    "description": "Second finger point, on the other side: pixel column.",
                },
                "y2": {
                    "type": "number",
                    "description": "Second finger point: pixel row.",
                },
                "arm": _ARM,
                "approach": {
                    "type": "string",
                    "enum": ["above", "surface"],
                    "description": "above: straight down (default). surface: along the surface's normal.",
                },
            },
            ["camera", "x1", "y1", "x2", "y2"],
        ),
    )
    async def line_up(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.line_up(args, arm_of(args))

    @tool(
        "servo_to",
        "Bring a gripper over an object the camera sees and follow it while it "
        "moves: the camera keeps watching it and the gripper keeps lining up. "
        "Name the object by a pixel on it (x, y), a box around it, or a few "
        "words (text, then give the arm). The gripper ends standoff_cm above "
        "the object's top, pointing down, fingers across its narrow side. "
        'With until "contact" it then comes down slowly until it touches. '
        "It reports done, lost the object, stopped by a guard, or timed out.",
        schema(
            {
                "camera": _POINT["camera"],
                "x": {
                    "type": "number",
                    "description": "Pixel column of a point on the object, from the left.",
                },
                "y": {
                    "type": "number",
                    "description": "Pixel row of that point, from the top.",
                },
                "box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "A box around the object instead: x1, y1, x2, y2 in pixels.",
                },
                "text": {
                    "type": "string",
                    "description": 'The object in a few words instead ("red block").',
                },
                "arm": _ARM,
                "until": {
                    "type": "string",
                    "enum": ["aligned", "contact"],
                    "description": "aligned: stop lined up above it (default). contact: then come down until the gripper touches it.",
                },
                "standoff_cm": {
                    "type": "number",
                    "description": "How far above the object's top to line up (cm, default 10).",
                },
            },
            ["camera"],
        ),
    )
    async def servo_to(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.servo_to(args, arm_of(args))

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
        "left, z up), keeping its orientation. It stops at the first touch "
        "and reports touched true, so it can go down until contact.",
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

    @tool(
        "set_lift",
        "Move the lift to a height and wait until it is there: 0 is fully "
        "lowered, 100 fully raised. Only on a robot with a lift.",
        schema(
            {"percent": {"type": "number", "minimum": 0, "maximum": 100}},
            ["percent"],
        ),
    )
    async def set_lift(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "set_lift", lambda: tools.set_lift(float(args["percent"]))
        )

    @tool(
        "move_base",
        "Drive the base a short way relative to where it is now, steering on "
        "the lidar map and stopping for obstacles: forward_cm (negative is "
        "back), left_cm (negative is right), then turn_deg (positive turns "
        "left). At most 100 cm and 180 degrees per call. Needs a lidar and a "
        "saved map the robot is localized on. Returns when it arrives, can't "
        "get there or is stopped.",
        schema(
            {
                "forward_cm": {"type": "number"},
                "left_cm": {"type": "number"},
                "turn_deg": {"type": "number"},
            },
            [],
        ),
    )
    async def move_base(args: dict[str, Any]) -> dict[str, Any]:
        try:
            values = [
                float(args.get(k, 0.0)) for k in ("forward_cm", "left_cm", "turn_deg")
            ]
        except (TypeError, ValueError):
            return _error("Give the move as numbers.")
        return await chat.move_base(*values)

    @tool(
        "face_point",
        "Turn the base in place until a pixel of the last image from a camera "
        "is straight ahead of the robot. Needs a lidar and a saved map the "
        "robot is localized on. Look again afterwards.",
        schema(_POINT, ["camera", "x", "y"]),
    )
    async def face_point(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.face_point(
            str(args["camera"]), float(args["x"]), float(args["y"])
        )

    @tool(
        "see_robot",
        "A drawing of the robot in its pose now, from the front, the right "
        "side and above, with the gripper tips marked and nearby scene points "
        "in grey, and its numbers: each gripper's position (cm, torso frame: "
        "x forward, y left, z up), its opening (0 closed, 1 open) and the "
        "lift height (0 lowered, 100 raised).",
        schema({}, []),
    )
    async def see_robot(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.see_robot()

    @tool(
        "see_map",
        "A picture of the lidar map from above: walls and furniture, the "
        "robot and the way it faces, the waypoints with their names, what the "
        "lidar sees now, and a metre grid. Only on a robot with a lidar.",
        schema(
            {
                "around_m": {
                    "type": "number",
                    "description": "Show only this far around the robot (m). Leave out for the whole map.",
                }
            },
            [],
        ),
    )
    async def see_map(args: dict[str, Any]) -> dict[str, Any]:
        around = args.get("around_m")
        return await chat.see_map(
            float(around) if isinstance(around, (int, float)) else None
        )

    # -- memory: notes, earlier attempts and skills (agent/memory.py) -------------

    memory = chat.memory

    async def kept(work: Callable[[], Any]) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(work)
        except MemoryProblem as exc:
            return _error(str(exc))
        except OSError as exc:
            return _error(f"The robot couldn't save that: {exc}")
        if isinstance(result, str):
            return {"content": [{"type": "text", "text": result}]}
        return _text(result)

    @tool(
        "remember",
        "Keep a short note for later tasks, under a topic: the object, place "
        "or task it is about. For what you found out the hard way, such as a "
        "grasp that worked on an object or where something is. Returns the "
        "note's id.",
        schema(
            {
                "topic": {
                    "type": "string",
                    "description": 'What the note is about, in a few words ("black box", "HQ desk").',
                },
                "note": {
                    "type": "string",
                    "description": "The lesson, in one or two sentences.",
                },
            },
            ["topic", "note"],
        ),
    )
    async def remember(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            note = memory.remember(
                str(args.get("topic", "")), str(args.get("note", ""))
            )
            return {"saved": note["id"], "topic": note["topic"]}

        return await kept(work)

    @tool(
        "recall",
        "Read the notes kept from earlier tasks: those about a topic's words, "
        "or all of them. Each has its id, topic and who wrote it.",
        schema(
            {
                "topic": {
                    "type": "string",
                    "description": "Words of the object, place or task. Leave out for every note.",
                }
            },
            [],
        ),
    )
    async def recall(args: dict[str, Any]) -> dict[str, Any]:
        topic = args.get("topic")

        def work() -> str:
            notes = memory.recall(topic if isinstance(topic, str) else None)
            if not notes:
                return "No notes about that." if topic else "No notes yet."
            return "\n".join(
                f"note {n['id']} [{n['topic']}] {n['text']}"
                + (" (from the operator)" if n.get("author") == "operator" else "")
                for n in notes
            )

        return await kept(work)

    @tool(
        "forget",
        "Delete a note you kept that turned out wrong, by its id. Notes the "
        "operator wrote stay.",
        schema({"note_id": {"type": "integer"}}, ["note_id"]),
    )
    async def forget(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            gone = memory.forget(int(args["note_id"]), author="agent")
            return (
                {"deleted": gone}
                if gone
                else {"deleted": False, "why": "No such note."}
            )

        return await kept(work)

    @tool(
        "past_attempts",
        "Your earlier tries at tasks like this one: each task the operator "
        "gave, the tools you called with their arguments, what each returned "
        "(FAILED when it failed) and how the task ended, newest task first.",
        schema(
            {
                "query": {
                    "type": "string",
                    "description": 'Words of the task or object ("black box", "pick glasses"). Leave out for the latest.',
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Most tool calls to show (default 20).",
                },
            },
            [],
        ),
    )
    async def past_attempts(args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        limit = args.get("limit")
        return await kept(
            lambda: memory.past_attempts(
                query if isinstance(query, str) else "",
                int(limit) if isinstance(limit, (int, float)) else 20,
                skip_turn=chat._run.turn,  # noqa: SLF001
            )
        )

    @tool(
        "save_skill",
        "Write down how to do a task that worked, so the next time goes "
        "right: a draft skill the operator approves before it counts. Saving "
        "the same name again replaces your draft. Write the steps as a short "
        "markdown list: the tools and the choices that worked, and what to "
        "check after each step.",
        schema(
            {
                "name": {
                    "type": "string",
                    "description": 'A few words ("put glasses in the case").',
                },
                "description": {
                    "type": "string",
                    "description": "One sentence: when to use it.",
                },
                "steps": {
                    "type": "string",
                    "description": "The procedure, in markdown.",
                },
            },
            ["name", "description", "steps"],
        ),
    )
    async def save_skill(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            skill = memory.save_skill(
                str(args.get("name", "")),
                str(args.get("description", "")),
                str(args.get("steps", "")),
            )
            return {
                "saved": skill.name,
                "status": skill.status,
                "next": "The operator approves it on the Memory view. Tell them.",
            }

        return await kept(work)

    @tool(
        "list_skills",
        "The skills written down so far: name, when to use it, and whether "
        "the operator approved it.",
        schema({}, []),
    )
    async def list_skills(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> str:
            skills = memory.skills()
            if not skills:
                return "No skills yet."
            return "\n".join(
                f"- {s.name} ({s.status}): {s.description}" for s in skills
            )

        return await kept(work)

    @tool(
        "use_skill",
        "Read a skill's steps before a task it matches, then follow them.",
        schema(
            {"name": {"type": "string", "description": "The skill's name."}},
            ["name"],
        ),
    )
    async def use_skill(args: dict[str, Any]) -> dict[str, Any]:
        return await kept(lambda: memory.use_skill(str(args.get("name", ""))))

    finger_points = {
        "x1": {"type": "number", "description": "First finger point: pixel column."},
        "y1": {"type": "number", "description": "First finger point: pixel row."},
        "x2": {
            "type": "number",
            "description": "Second finger point, on the other side: pixel column.",
        },
        "y2": {"type": "number", "description": "Second finger point: pixel row."},
    }

    @tool(
        "align",
        "After line_up: correct where the gripper lined up, from its wrist "
        "camera. Give the two finger points on the wrist image line_up (or the "
        "last align) returned: where the fingers should touch the object, on "
        "opposite sides. The wrist camera's own depth places them relative to "
        "the gripper, and the gripper moves across (at most 8 cm) to line up "
        "on them. It returns the new wrist image with the fingers marked. "
        "Then grasp.",
        schema(
            {"arm": {"type": "string", "enum": ["left", "right"]}, **finger_points},
            ["arm", "x1", "y1", "x2", "y2"],
        ),
    )
    async def align(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args["arm"])
        x1, y1 = float(args["x1"]), float(args["y1"])
        x2, y2 = float(args["x2"]), float(args["y2"])
        return await chat.image_tool("align", lambda: tools.align(arm, x1, y1, x2, y2))

    @tool(
        "grasp",
        "Finish a pick from where line_up or align left the gripper: go in, "
        "close, lift 10 cm and check the grip, as pick does. It refuses when "
        "the gripper moved since it lined up.",
        schema({"arm": {"type": "string", "enum": ["left", "right"]}}, ["arm"]),
    )
    async def grasp(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args["arm"])
        return await chat.pick(lambda: tools.grasp(arm))

    @tool(
        "measure",
        "Measure in the last image from a camera, without moving: each pixel's "
        "point (cm, torso frame: x forward, y left, z up) and the distance from "
        "each pixel to the next, to size an object or a gap. In a wrist camera's "
        "image it also says where each point is from the point between that "
        "gripper's fingertips, and how far to move the gripper to center it.",
        schema(
            {
                "camera": _POINT["camera"],
                "points": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "minItems": 1,
                    "maxItems": 8,
                    "description": "Pixels as [x, y] pairs.",
                },
            },
            ["camera", "points"],
        ),
    )
    async def measure(args: dict[str, Any]) -> dict[str, Any]:
        camera = str(args["camera"])
        points = [(float(p[0]), float(p[1])) for p in args.get("points") or []]
        return await chat.image_tool("measure", lambda: tools.measure(camera, points))

    @tool(
        "preview",
        "Plan a move without moving, to check it first: action pick (or "
        "line_up) with two finger points, reach_point with one point (x, y), "
        "or move_gripper with dx_cm, dy_cm, dz_cm. It says whether each stage "
        "is clear and in reach, whether the lift or base would move, and why "
        "not, with a drawing of the robot where the first stage ends.",
        schema(
            {
                "action": {
                    "type": "string",
                    "enum": ["pick", "line_up", "reach_point", "move_gripper"],
                },
                "camera": _POINT["camera"],
                **finger_points,
                "x": {"type": "number", "description": "reach_point: pixel column."},
                "y": {"type": "number", "description": "reach_point: pixel row."},
                "arm": _ARM,
                "approach": {"type": "string", "enum": ["above", "surface"]},
                "dx_cm": {"type": "number"},
                "dy_cm": {"type": "number"},
                "dz_cm": {"type": "number"},
            },
            ["action"],
        ),
    )
    async def preview(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action"))
        approach = "surface" if args.get("approach") == "surface" else "above"

        def work() -> tuple[bytes | None, dict[str, Any]]:
            try:
                if action in ("pick", "line_up"):
                    return tools.preview_pick(
                        str(args["camera"]),
                        float(args["x1"]),
                        float(args["y1"]),
                        float(args["x2"]),
                        float(args["y2"]),
                        arm=arm_of(args),
                        approach=approach,
                    )
                if action == "reach_point":
                    return tools.preview_point(
                        str(args["camera"]),
                        float(args["x"]),
                        float(args["y"]),
                        arm=arm_of(args),
                        approach=approach,
                    )
                if action == "move_gripper":
                    d = [
                        float(args.get(k, 0.0)) / 100.0
                        for k in ("dx_cm", "dy_cm", "dz_cm")
                    ]
                    side = arm_of(args)
                    if side is None:
                        raise AgentError("Say which arm's move to plan.")
                    return tools.preview_move(side, *d)
            except KeyError as exc:
                raise AgentError(f"{action} needs {exc.args[0]}.") from None
            raise AgentError("Choose pick, line_up, reach_point or move_gripper.")

        return await chat.image_tool("preview", work)

    return [
        robot_state,
        look,
        see_robot,
        measure,
        preview,
        line_up,
        align,
        grasp,
        pick,
        servo_to,
        place,
        reach_point,
        move_gripper,
        set_gripper,
        set_lift,
        go_to_rest,
        navigate,
        move_base,
        face_point,
        see_map,
        remember,
        recall,
        forget,
        past_attempts,
        save_skill,
        list_skills,
        use_skill,
    ]


def build_tool_server(chat: AgentChat) -> Any:
    from claude_agent_sdk import create_sdk_mcp_server  # noqa: PLC0415

    return create_sdk_mcp_server("axol", tools=server_tools(chat))
