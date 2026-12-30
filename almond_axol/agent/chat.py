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
import dataclasses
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
from . import (
    both_arms,
    contact_tools,
    flow,
    handling,
    realsim_tools,
    scripts,
    servoing,
    sight,
    station_tools,
    vision_tools,
)
from . import routine as routines
from .memory import AgentMemory, MemoryProblem
from .openai_client import OpenAIAgentClient, OpenAIOptions
from .robot import STOPPED, AgentError, RobotTools
from .transcript import TranscriptRecorder
from .workspace import Workspace
from .workspace import differs as setup_differs
from .workspace import stamp as setup_stamp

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
# The most finding the robot on the map again takes before a base move (s):
# a search, a turn in place to look all around, a few short moves and the
# searches after each (NavSession.find gives up on its own before this).
FIND_TIMEOUT_S = 300.0
# Seconds to open a TLS connection to the API before a message is refused.
REACH_TIMEOUT_S = 5.0
# Seconds without a first reply to a message before the chat says it waits.
WAIT_NOTE_S = 30.0
API_HOST = "api.anthropic.com"
NO_INTERNET = "The robot can't reach Claude. Check the robot's internet connection."


def no_internet(provider: str = "anthropic") -> str:
    name = PROVIDERS[provider]["name"]
    return f"The robot can't reach {name}. Check the robot's internet connection."


# A run's steps the model reads the results of: the first and the newest.
RAN_KEPT = 40
# Images kept in the conversation for the page are at most this wide.
THUMB_WIDTH = 480
# The most one move_base call drives (m) and turns (degrees).
MAX_BASE_MOVE_M = 1.0
# A base move this short (m) or shorter ends within SHORT_MOVE_TOLERANCE_M of
# where it was sent (backing a box out of a shelf, say); navigation's own
# tolerance is for driving to places.
SHORT_MOVE_M = 0.5
SHORT_MOVE_TOLERANCE_M = 0.025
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
        "save_pose",
    }
)

# The tools that move the robot. A refusal of one and the next of them that
# works make a lesson (AgentChat._lesson), when it comes within this many
# calls.
MOVE_TOOLS = frozenset(
    {
        "pick",
        "line_up",
        "align",
        "grasp",
        "pick_item",
        "place",
        "place_in",
        "pick_and_place",
        "servo_to",
        "reach_point",
        "check_heights",
        "move_gripper",
        "move_gripper_to",
        "move_joints",
        "set_lift",
        "go_to_pose",
        "go_to_rest",
        "move_base",
        "do_steps",
        *contact_tools.TOOL_NAMES,
        *both_arms.TOOL_NAMES,
        *handling.MOVE_NAMES,
        *realsim_tools.MOVE_TOOL_NAMES,
        "teach_point",
        "find_station",
        "go_to_point",
        "nudge",
        "run_station",
    }
)
LESSON_WITHIN = 6

NO_LIDAR = (
    "This robot has no lidar, so the agent can't move the base. Ask the "
    "operator to drive it."
)
NO_SAVED_MAP = (
    "The base moves only on a saved map. Ask the operator to choose the saved "
    "map in Teleop's map."
)
NOT_LOCALIZED = (
    "The robot isn't found on the map. Ask the operator to drive it to an "
    "area the map covers."
)
NO_MAP_RUNNING = "The map isn't running. Ask the operator to show the map in Teleop."
GUIDES_NOTE = (
    "The yellow line starts between the fingertips and runs the way the "
    "fingers point, with ticks 3, 5, 10 and 20 cm past them. The two yellow "
    "rings are the fingers' opening where that line meets the first surface "
    "(surface_cm past the fingertips), or at the fingertips when it meets "
    "none. Something is centred when it sits between the rings at its own "
    "depth."
)

KEY_PATH = almond_path("agent.json")
SETTINGS_PATH = almond_path("agent-settings.json")

SYSTEM_PROMPT = """\
You control Axol, a dual-arm robot from Almond, for the operator who is \
chatting with you. Each arm has a parallel gripper. On Axol on Jelly the \
arms sit on a lift and a driving base, and a robot with a lidar has a map \
of the building.

You have SAM 3, a vision model that runs on the robot. You don't call it by \
name: survey and find use it to find things by words, servo_to and every pick \
use it to follow an object with a camera while the gripper moves, and pick_item \
and place_in use it to check that the item is between the fingers, or in the \
container. robot_state says whether it is installed and running. So you don't need to \
segment, align or verify these by hand.

Do the operator's task with your tools and report briefly what you did and \
what you saw. You act on your own: each tool moves the real robot as soon \
as you call it. The operator can press Stop at any time.

A task that moves objects goes like this:
1. Read what you kept. Each message starts with the notes, poses and \
skills that match it. An entry marked as a hint was learned on another \
setup: verify it before you rely on it. Call robot_state once to see what \
is connected. When a skill matches the task, use it.
2. Survey once. With the arms at rest, look through the head camera, then \
call survey with every object and container of the task. It keeps each by \
name with its position, so later steps don't need the head camera to see \
the desk. Survey every object of the same kind on the desk, also the ones \
you won't move: their layout tells them apart. For several objects of one \
kind, give a pixel on each, or words with a count.
3. For each item, call pick_and_place with the item and the container. One \
call lines up, centres on the item and follows it down with the wrist camera, \
grasps, lifts, carries, lets go above the opening and goes back up. When it \
can't tell which thing is the item, it returns the wrist image with what it \
found numbered (candidates). Answer by calling the same tool again with number, \
or x and y on the item: it goes on from there. Don't use align for that. For another sequence \
use pick_item and place_in, or do_steps to run several tool calls in one \
go when you are sure of them.
4. Check each result on the image it returns. Every tool that moves an arm \
returns that arm's wrist image afterwards, so don't call look after a \
move. "seen now" in a result is what the cameras show of the surveyed \
items, and by_sight is what they say of this one: trust them over the jaws, \
and don't call survey or look to check the same thing. A tool that stops \
names the stage and what to do next. Do that. Don't repeat the same call blindly.
5. Don't go to rest between items. After a grasp or a place the gripper \
goes straight up to a carry height that clears everything surveyed, and \
the next move starts there. Call go_to_rest at the end of the task, before \
a new survey, before driving, or to recover.
6. Survey again only when something is missing, has moved, or the 3D scene \
started over. workspace lists the items and where each is.
7. Keep what you learn while you work, not at the end. The tools keep item \
positions, the pose above a container and corrections by themselves. Call \
save_pose the first time you reach a place you will come back to. Call \
remember as soon as you learn something the hard way.
8. Let go over a container only with place_in or pick_and_place: they check \
the object went in and keep its status. When place_in stops over a \
container, don't lower and open the gripper yourself. Move the gripper over \
the middle of the opening with move_gripper and call place_in with here \
true. Don't save a skill or routine that opens the gripper over a container.
9. End with what the workspace says. Before your last answer, call \
workspace and report each item of the task by its status there: in the \
container only when its status is placed in it, and every other item as \
it is (on the desk, fell beside it, missing). When an image you saw \
disagrees with the workspace, say what the image showed and that it isn't \
confirmed. Never count an item as done that the workspace doesn't.

The other tools, for a task that isn't moving objects, or when a step \
stopped and you finish it by hand:
- To see, use look with a camera. Head cameras see the workspace, wrist \
cameras see close up. Pixel coordinates are in the image you were given: \
x to the right, y down, from the top-left corner. For a small or far \
object, look again with zoom on its part of the view: you get it enlarged, \
and the enlarged image's pixels work with every tool.
- To find something by name, use find with a few words. It returns the \
image with the object boxed, its size, and fingers: the two pixels where \
the fingers would close across its narrow side. pick, line_up, place, \
reach_point and face_point also take object, a few words, in place of \
pixels, and find it themselves. Check the marks on the image they show. \
If the words find the wrong thing, use other words or your own pixels. \
pick, line_up, place and reach_point also take item, the name of a \
surveyed item: they use its kept position and need no look.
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
- Don't trust the depth blindly. It is missing or wrong on clear, shiny, \
thin and dark things, and a camera's place on the robot can be a few cm \
off. When a pick lands beside the object, a tool says there is no depth, \
or a size looks wrong, check it another way: heights shows the depth's own \
numbers over a part of an image; triangulate places a point from two \
views with no depth (two cameras, or one wrist camera before and after a \
move to the side); and a gripper that goes down with move_gripper until \
touched true has found the real height of what is under it.
- You can steer an arm yourself when the pick tools don't do it. \
move_gripper moves a few cm and turns the gripper, in the torso frame, the \
wrist camera's or the gripper's own. move_gripper_to goes to a position \
with the fingers pointing a way you choose. Both return that arm's wrist \
image. move_joints turns single joints. sensors gives the joint angles, \
each joint's push and how far apart the jaws are.
- Every wrist image has guides. The yellow line starts between the \
fingertips and runs the way the fingers point, with ticks 3, 5, 10 and 20 \
cm past them. The two yellow rings are the fingers' opening where that line \
meets the first surface. The camera sees the fingers at an angle, so \
something between the fingers in the image is only between them at the \
fingertips. It is centred when it sits between the rings at its own depth.
- A pick that needs no depth: line up above the object and look through \
the wrist camera. Move in the wrist_camera frame (dx across the image, dy \
up or down it) until the line runs into the object and the object sits \
between the rings. Go along the fingers with dz until touched, come up \
half a cm, close with set_gripper (holding says whether the jaws stopped \
on something), and lift.
- To check a move before you make it, use preview: it plans a pick, a \
reach_point or a move_gripper and says whether each stage is clear, in \
reach, and whether the lift or base would move. Nothing moves. Every move \
checks its own way and refuses one that isn't clear, so don't preview a move \
first: use preview only to compare ways before choosing one. Put several \
small moves in one do_steps.
- pick, and grasp after align, go the last 10 cm with a camera following \
the object, so they land even when it moved a little. If one says it lost \
the object or stopped on its way in, the gripper is open near the object: \
look again and pick again.
- servo_to holds a point of a gripper at a place relative to anything a \
camera sees (a pixel, a box around it, or a few words naming it), and keeps \
it there while that thing moves. You choose the way in (approach), how far \
back (standoff_cm) and to which side (offset_cm) it stays, which point of the \
gripper counts (point: the fingertips, one finger, or the end of what it \
holds), and when it is done (until). Use it for more than picking: one finger \
on a light switch with approach "front" and until "contact", a plug held over \
a socket with point "held" and flat true, the fingers round a drawer handle \
from the front, or staying with a cup someone carries with until "follow". \
From far away it first goes there on a planned path. With the defaults it \
lines up over something, and grasp then picks it up. When words fit several \
things it returns them numbered: call it again with number. To pick a \
surveyed item, use pick_item instead.
- pick reports where the jaws stopped, as they closed and again after the \
lift, and shows the picking arm's wrist camera after the lift. holding \
"no" means they missed or the object slipped out. holding "yes" means they \
stopped on something: check the wrist camera image shows the object between \
the fingers before you say it is picked up. holding "unsure" means the \
jaws can't tell, as with a thin screw: it does not count as held. Look at \
the wrist camera image. If the object is between the fingers, go on and \
give place_in seen_held true. If it isn't, open and pick again. Don't check \
with the head camera: the arm hides the gripper from it. grip "poor" means \
the jaws are on a tab or a corner: put it down and pick it across its \
middle. If a pick missed, try again with line_up, align and grasp, at most \
twice, then tell the operator.
- place_in says an item is placed only when the jaws still held it as they \
opened. lost says where it slipped out: look for it there. limited means \
the jaws opened less than asked, because something is next to them.
- To put something down, look, then call place with the pixel of a clear \
spot on a surface.
- If a table is too high or too low to reach, set_lift moves the lift \
(0 lowered, 100 raised). Pick and place also move the lift on their own \
when the arm can't reach, and the base too on a robot with a lidar.
- go_to_rest brings both arms back in. Use it at the end of a task, \
before a survey and before driving, not between picks.
- Moving the base needs a lidar and a saved map. When the robot isn't \
found on the map, navigate, move_base and face_point find it first, \
turning it in place and moving it a little if they must. To go somewhere \
on the map, use navigate with a waypoint name. For a short move, use \
move_base (at most 1 m and 180 degrees per call), and to turn \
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
- recall reads more notes about an object or place, use_skill reads a \
skill, and past_attempts shows what you tried before and how it went. \
When you found something out the hard way (a grasp that worked on an \
object, the words that find it, a correction, where something is), call \
remember then, with a short note under the object or place.
- Make what worked repeat. After a task of several steps that worked and \
is likely to come again, call save_skill with the steps and what to \
check, and a routine: the same steps as tool calls that name each object \
in words, each pose and waypoint by name, never a pixel, with what each \
step's result must be. Try it once with run_skill and draft true. The \
operator approves a skill before it counts. From then on run_skill does \
the whole task in one call. When it stops at a step, do that step by \
hand, go on with from_step, and save the skill again if the routine was \
what went wrong.
- save_pose keeps the arms' pose now under a name and go_to_pose goes \
back to it joint for joint: use them for the pose a task starts from, one \
a wrist camera sees the work from, or a place you come back to. A pose \
kept on another setup, or with the base somewhere else, is a hint: check \
the wrist image after you go there.
- For exact work at something that stays put (soldering on a fixture, a \
machine's hole, a door handle, a button, a shelf slot), don't aim by camera \
every time. Bring the gripper there once, by camera, by touch or by the \
operator's hand, nudge it until the wrist image is right, and call \
teach_point. go_to_point then comes back there within about a millimetre, \
and run_station goes over all the points again and again without you. A row, \
a grid or identical parts need only their corners (teach_pattern). After \
the base or the lift moved, call find_station before you use a station. When \
a tool's or a wire's end has to be at the point, call measure_tool first, and \
declare a hot or sharp one. stations lists what is taught.
- When the operator would rather show you a task than describe it, ask \
them to do it by hand and call watch_operator. You get where each gripper \
closed and opened, marked on images from before and after. Say back what \
you saw, then write it down as a skill.
- Keep replies short: a sentence or two per step, plain words, no \
markdown headings.
"""
SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "- Every wrist image has guides.",
    contact_tools.PROMPT
    + both_arms.PROMPT
    + handling.PROMPT
    + vision_tools.PROMPT
    + realsim_tools.PROMPT
    + scripts.PROMPT
    + "- Every wrist image has guides.",
    1,
)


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
    refused: dict[str, Any] | None = None
    """The last move that was refused, until a move works (a lesson then)."""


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
    taught = station_tools.label(name, args)
    if taught is not None:
        return taught
    camera = args.get("camera")
    arm = args.get("arm")
    side = f"{arm} " if arm in ("left", "right") else ""
    if name == "look":
        if args.get("zoom") is not None:
            return f"Looking closer through the {camera} camera"
        return f"Looking through the {camera} camera"
    named = args.get("object")
    thing = f" {named.strip()}" if isinstance(named, str) and named.strip() else ""
    if name == "find":
        what = args.get("text")
        target = f" {what.strip()}" if isinstance(what, str) and what.strip() else ""
        return f"Finding{target or ' an object'} in the {camera} camera"
    if name == "heights":
        return f"Reading the depth in the {camera} camera"
    if name == "triangulate":
        return "Placing a point from two views"
    if name == "sensors":
        return "Reading the robot's sensors"
    if name == "check_heights":
        return f"Checking the {side}arm's height by touch"
    if name == "surface":
        return f"Measuring the surface in the {camera} camera"
    if name == "move_gripper_to":
        return f"Moving the {side}gripper to a position"
    if name == "move_joints":
        return f"Turning joints of the {side}arm" if side else "Turning arm joints"
    if name == "go_to_pose":
        pose = args.get("name")
        return (
            f"Going to the pose {pose}"
            if isinstance(pose, str) and pose.strip()
            else "Going to a pose"
        )
    if name == "watch_operator":
        return "Watching you do the task"
    if name == "run_skill":
        skill = args.get("name")
        return (
            f"Running the skill {skill}"
            if isinstance(skill, str) and skill.strip()
            else "Running a skill"
        )
    item = args.get("item")
    kept = f" {item.strip()}" if isinstance(item, str) and item.strip() else ""
    box = args.get("container")
    into = f" in {box.strip()}" if isinstance(box, str) and box.strip() else ""
    if name == "survey":
        return "Finding the task's objects"
    if name == "workspace":
        return "Reading the workspace"
    if name == "pick_item":
        return f"Picking up{kept or ' an item'}"
    if name == "place_in":
        return f"Putting it{into or ' in a container'}"
    if name == "pick_and_place":
        return f"Moving{kept or ' an item'}{into}"
    if name == "do_steps":
        steps = args.get("steps")
        count = len(steps) if isinstance(steps, list) else 0
        return f"Running {count} steps" if count else "Running steps"
    if name == "pick":
        if thing or kept:
            return f"Picking up{thing or kept}"
        return f"Picking with the {side}gripper" if side else "Picking"
    if name == "line_up":
        if kept:
            return f"Lining up over{kept}"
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
        if thing:
            return f"Putting it down on{thing}"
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
    line = (
        contact_tools.label(name, args)
        or both_arms.label(name, args)
        or handling.label(name, args)
        or vision_tools.label(name, args)
        or realsim_tools.label(name, args)
        or scripts.label(name, args)
        or _memory_label(name, args)
    )
    if line is not None:
        return line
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
        "save_pose": f"Keeping the pose{called}" if called else "Keeping a pose",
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
        transcript: Saves each conversation (:mod:`.transcript`); in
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
        transcript: TranscriptRecorder | None = None,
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
        # The whole conversation, for either provider (agent/transcript.py).
        self.transcript = transcript or TranscriptRecorder(
            self._workdir / "transcripts"
        )
        # The task's surveyed items (agent/workspace.py). Their containers'
        # walls are keep-out points for every plan the tools make.
        self.workspace = Workspace(self.memory.root / "workspace.json")
        # What the cameras show of them while a task runs (agent/sight.py).
        self.sight = sight.of(tools, self.workspace)
        with contextlib.suppress(Exception):
            tools.keep_out = lambda: flow.keep_out(self.tools, self.workspace)
        # Taught stations and held tools (agent/station_tools.py).
        self.stations = station_tools.StationTools(
            tools, self.memory.root, base=lambda: self._pose()
        )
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

    def setup_now(self) -> dict[str, Any]:
        """The setup something is learned on now (``workspace.stamp``): the
        robot's model and cameras, the lift, and the base's pose on the map
        when the robot is found on it."""
        try:
            base = self._pose()
        except Exception:  # noqa: BLE001 - a stamp without the base
            base = None
        try:
            return setup_stamp(self.tools, base)
        except Exception:  # noqa: BLE001 - nothing is stamped then
            _logger.debug("agent: no setup stamp", exc_info=True)
            return {}

    def _memory_for(self, text: str) -> str:
        """What the agent kept that matches the operator's message
        (``memory.brief``) and the workspace it left, to start the message
        with. "" when there is nothing."""
        try:
            setup = self.setup_now()
            parts = [self.memory.brief(text, setup or None)]
            items = self.workspace.items()
            if items:
                listed = ", ".join(f"{i.name} ({i.status})" for i in items[:20])
                parts.append(
                    "Workspace from the last survey: "
                    + listed
                    + ". Call workspace for where each is now."
                )
            return "\n\n".join(p for p in parts if p)
        except Exception:  # noqa: BLE001 - the message goes without it
            _logger.warning("agent: no memory for the message", exc_info=True)
            return ""

    def status(self) -> dict[str, Any]:
        return {
            "type": "status",
            "busy": self._busy,
            # The key of the chosen model's provider, then every provider's.
            "key": self.keys.status(self.provider()),
            "keys": {name: self.keys.status(name) for name in PROVIDERS},
            "settings": self.settings.get(),
            "choices": AgentSettings.choices(),
            # The camera model: which one runs, and why when it isn't the
            # chosen one.
            "vision": self.sight.status(),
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
        shown = {k: v for k, v in fields.items() if k != "aside"}
        item = {"id": len(self._items) + 1, "kind": kind, "at": time.time(), **shown}
        self._items.append(item)
        self._send({"type": "item", "item": item})
        if kind in ("error", "note"):
            aside = bool(fields.pop("aside", False))
            self.transcript.note("note" if aside else kind, fields.get("text"))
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
        elif kind == "open":
            await self._warm()

    async def _warm(self) -> None:
        """Load the vision model while the operator types and the language
        model reads, so the first survey doesn't wait for it."""
        try:
            await asyncio.to_thread(self.sight.warm)
        except Exception:  # noqa: BLE001 - it loads with the first look then
            _logger.warning("agent: warming the vision model failed", exc_info=True)

    async def send(self, text: str) -> None:
        if self._busy:
            # Said to the operator, not a failure of the reply that is running:
            # the transcript keeps it as a note, so that reply doesn't end
            # marked as an error.
            self._add(
                "error",
                text="Wait for the current task to finish, or press Stop.",
                aside=True,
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
        self.transcript.user(self._run.turn, text)
        self._run.task = asyncio.create_task(self._reply(text))

    async def start_script(self, name: str, inputs: dict[str, Any] | None) -> None:
        """Run the approved script ``name`` from the page, as its own turn
        (:mod:`.scripts`). Raises :class:`.scripts.ScriptProblem` when the
        chat is busy or the script may not run."""
        await scripts.start(
            self, name, inputs, tool_label, lambda: server_tools(self), _Run
        )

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
        self.transcript.new_conversation()
        with contextlib.suppress(OSError):
            self.workspace.clear()
        self._items = []
        self._send({"type": "items", "items": []})

    async def close(self) -> None:
        await self.stop()
        await self._drop_client()
        await asyncio.to_thread(self.transcript.close)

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
            await self._warm()
            settings = self.settings.get()
            if self._client is not None and self._client_settings != settings:
                # A new model or effort: a new client that picks up this
                # conversation where it was.
                await self._drop_client()
            if self._client is None:
                options = self._options(settings)
                self._client = await self._client_factory(options)
                self._client_settings = settings
                self.transcript.session(
                    provider=provider_of(settings["model"]),
                    model=settings["model"],
                    effort=settings["effort"],
                    system_prompt=getattr(options, "system_prompt", None) or "",
                )
            client = self._client
            brief = await asyncio.to_thread(self._memory_for, text)
            if brief:
                # What the model is sent with the operator's words.
                self.transcript.note("memory", brief)
            await client.query(f"{text}\n\n{brief}" if brief else text)
            async for message in client.receive_response():
                if watch is not None:
                    watch.cancel()
                    watch = None
                self._on_message(message)
        except asyncio.CancelledError:
            self.transcript.cancelled()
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
            self.transcript.end(stopped=self._stopping)
            if not self._stopping:
                self.tools.resume()
            # Stopped, the tools stay stopped until the next turn: a tool may
            # still be planning on its thread.
            self._stopping = False
            # The desk is watched only while a task runs.
            self.sight.stop()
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

        self.transcript.message(message)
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
                    self._lesson(
                        item["name"], item.get("input"), text, bool(block.is_error)
                    )
                return

    def _lesson(self, name: str, args: Any, result: str, failed: bool) -> None:
        """Keep what got round a refusal: when a move is refused and one of
        the next few moves works, a short note says both (the same refusal
        keeps one note, the newest). Never raises."""
        try:
            refused = self._run.refused
            if refused is not None:
                refused["left"] -= 1
            if failed and '"candidates"' in (result or ""):
                return  # a question, not a refusal
            if name not in MOVE_TOOLS:
                return
            if failed:
                if result and STOPPED not in result:
                    self._run.refused = {
                        "tool": name,
                        "args": args,
                        "why": _first_sentences(result),
                        "left": LESSON_WITHIN,
                    }
                return
            if refused is None:
                return
            self._run.refused = None
            if refused["left"] < 0:
                return
            if name == refused["tool"] and args == refused["args"]:
                return
            about = args if isinstance(args, dict) else {}
            was = refused["args"] if isinstance(refused["args"], dict) else {}
            topic = next(
                (
                    str(v).strip()
                    for source in (was, about)
                    for k in ("item", "object", "container", "name")
                    if isinstance(v := source.get(k), str) and v.strip()
                ),
                refused["tool"].replace("_", " "),
            )
            self.memory.learn(
                _topic(topic),
                f"{refused['tool']} was refused: {refused['why']} What worked "
                f"next: {name} {_short_args(about)}.",
                key=f"refused:{refused['tool']}:{refused['why'][:60]}",
                setup=self.setup_now(),
            )
        except Exception:  # noqa: BLE001 - a lesson never stops the chat
            _logger.warning("agent: keeping a lesson failed", exc_info=True)

    def _learn_pick(self, info: Any) -> None:
        """Keep the correction a pick by item needed, when it then held."""
        try:
            pick = info.get("pick") if isinstance(info.get("pick"), dict) else info
            centred = pick.get("centred") or {}
            moved = centred.get("moved_cm")
            if not moved or pick.get("holding") != "yes":
                return
            name = str(pick.get("item") or "")
            self.memory.learn(
                _topic(name),
                f"A pick of {name} with the {pick.get('arm')} arm held after "
                f"the wrist camera moved the gripper {moved} cm across from "
                f"the surveyed position. The jaws stopped "
                f"{pick.get('jaws_stopped_cm')} cm apart.",
                key=f"pick:{_topic(name)}:{pick.get('arm')}",
                setup=self.setup_now(),
            )
        except Exception:  # noqa: BLE001 - a lesson never stops the chat
            _logger.warning("agent: keeping a pick's lesson failed", exc_info=True)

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
                system_prompt=SYSTEM_PROMPT
                + self.memory.prompt_section(self.setup_now() or None),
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
            system_prompt=SYSTEM_PROMPT
            + self.memory.prompt_section(self.setup_now() or None),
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
        return _text(self._seen(result))

    async def look(
        self, camera: str, zoom: tuple[float, float, float, float] | None = None
    ) -> dict[str, Any]:
        try:
            jpeg, info = await asyncio.to_thread(self.tools.look, camera, zoom)
        except AgentError as exc:
            return _error(str(exc))
        self._attach("look", jpeg)
        size = f"{info['width']} x {info['height']} pixels"
        text = f"The {camera} camera now, {size}."
        if info.get("zoom"):
            x1, y1, x2, y2 = info["zoom"]
            text = (
                f"The {camera} camera now, zoomed on ({x1}, {y1}) to ({x2}, {y2}) "
                f"of its whole view: {size}. Pixels of this image work with "
                "every tool. Look without zoom for the whole view."
            )
        if info.get("guides") is not None:
            text += " " + GUIDES_NOTE + " guides: " + json.dumps(info["guides"])
        return _image(jpeg, text)

    async def fingers(
        self, name: str, args: dict[str, Any]
    ) -> tuple[float, float, float, float] | dict[str, Any]:
        """The two finger pixels of tool ``name``'s call, shown on the page:
        the four given, or those of the object named in words (found in a
        new image). An error result when neither works."""
        camera = str(args.get("camera", ""))
        given = [args.get(k) for k in ("x1", "y1", "x2", "y2")]
        named = args.get("object")
        try:
            if all(isinstance(v, (int, float)) for v in given):
                pixels = tuple(float(v) for v in given)
                jpeg = await asyncio.to_thread(self.tools.marked_pair, camera, *pixels)
            elif isinstance(named, str) and named.strip():
                jpeg, pixels, _info = await asyncio.to_thread(
                    self.tools.fingers_for, camera, named.strip()
                )
            else:
                return _error(
                    "Give the two finger pixels (x1, y1, x2, y2), or the object "
                    "in a few words."
                )
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: %s couldn't place its fingers", name)
            return _error(f"{name} failed: {exc}")
        self._attach(name, jpeg)
        return pixels  # type: ignore[return-value]

    async def pixel(
        self, name: str, args: dict[str, Any]
    ) -> tuple[float, float] | dict[str, Any]:
        """The pixel of tool ``name``'s call, shown on the page: the one
        given, or the middle of the object named in words (found in a new
        image). An error result when neither works."""
        camera = str(args.get("camera", ""))
        x, y, named = args.get("x"), args.get("y"), args.get("object")
        try:
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                at = (float(x), float(y))
                jpeg = await asyncio.to_thread(self.tools.marked, camera, *at)
            elif isinstance(named, str) and named.strip():
                jpeg, at, _info = await asyncio.to_thread(
                    self.tools.point_for, camera, named.strip()
                )
            else:
                return _error("Give a pixel (x, y), or the object in a few words.")
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: %s couldn't place its point", name)
            return _error(f"{name} failed: {exc}")
        self._attach(name, jpeg)
        return at

    async def watch_operator(self, seconds: float, still_s: float) -> dict[str, Any]:
        """Watch the operator move the arms; the before and after images go
        to the agent, the first on the page."""
        try:
            images, info = await asyncio.to_thread(
                lambda: self.tools.watch(seconds=seconds, still_s=still_s)
            )
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: watching the operator failed")
            return _error(f"watch_operator failed: {exc}")
        if images:
            self._attach("watch_operator", images[-1])
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "data": base64.b64encode(jpeg).decode("ascii"),
                "mimeType": "image/jpeg",
            }
            for jpeg in images
        ]
        content.append({"type": "text", "text": json.dumps(self._seen(info))})
        return {"content": content}

    async def run_skill(
        self,
        args: dict[str, Any],
        handlers: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]],
        specs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a skill's routine (:mod:`.routine`): each step through its
        tool's own handler, shown on the page as its own line, until the
        last step, a step that fails, a result that isn't the expected one,
        or Stop. The run goes into the skill's record."""
        name = str(args.get("name") or "")
        draft = bool(args.get("draft"))
        try:
            raw = await asyncio.to_thread(self.memory.routine_of, name, draft=draft)
            routine = routines.parse(raw, specs)
            given = args.get("inputs")
            inputs = routines.check_inputs(
                routine, given if isinstance(given, dict) else None
            )
            steps = routines.expand(routine, inputs)
            first = args.get("from_step", 1)
            first = int(first) if isinstance(first, (int, float)) else 1
            if not 1 <= first <= len(steps):
                raise routines.RoutineProblem(
                    f"from_step is 1 to {len(steps)} for this skill."
                )
        except (MemoryProblem, routines.RoutineProblem) as exc:
            return _error(str(exc))
        total = len(steps)
        # The steps before from_step didn't run: a later step that reads one
        # of their results gets it from the agent, which did them by hand.
        results: list[Any] = [None] * (first - 1)
        earlier = args.get("results")
        for key, value in earlier.items() if isinstance(earlier, dict) else ():
            if str(key).isdigit() and 1 <= int(key) < first:
                results[int(key) - 1] = value
        ran, images, stopped_at, why = await self._run_steps(
            steps, handlers, inputs, results, first=first, skill=name
        )
        ok = stopped_at is None
        await asyncio.to_thread(
            lambda: self.memory.log_run(
                name,
                ok=ok,
                steps=total,
                stopped_at=stopped_at,
                message=why,
                inputs=inputs,
                draft=draft,
            )
        )
        summary: dict[str, Any] = {
            "skill": name,
            "finished": ok,
            "steps": total,
            "ran": ran,
        }
        if not ok:
            summary["stopped_at"] = stopped_at
            summary["why"] = why
            summary["next"] = (
                f"Step {stopped_at} didn't go as the skill expects. Look, do "
                "that step by hand, then go on with run_skill from_step "
                f"{min(total, (stopped_at or 0) + 1)}, or finish by hand. If the "
                "routine itself is wrong, save the skill again."
            )
        elif draft:
            summary["next"] = (
                "The draft ran to the end. Check the result, then tell the "
                "operator to approve it on the Memory view."
            )
        after = await self._look_after()
        if after is not None:
            jpeg, info = after
            self._attach("run_skill", jpeg)
            images = [
                {
                    "type": "image",
                    "data": base64.b64encode(jpeg).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            ]
            summary["image"] = (
                f"The {info['camera']} camera now, {info['width']} x "
                f"{info['height']} pixels. Check the result on it."
            )
        content = [*images, {"type": "text", "text": json.dumps(summary)}]
        return {"content": content} if ok else {"content": content, "is_error": True}

    async def _run_steps(
        self,
        steps: tuple[routines.Step, ...],
        handlers: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]],
        inputs: dict[str, Any],
        results: list[Any],
        *,
        first: int = 1,
        skill: str | None = None,
        limit: int = 700,
        on_step: Callable[[int, Any], None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int | None, str]:
        """Run ``steps`` from step ``first``, each through its tool's own
        handler (so each is planned, guarded and refused as when the agent
        calls it), shown on the page as its own line. It ends at the last
        step, a step that fails, a result that isn't the expected one, or
        Stop. ``results`` takes every step's result (a loop's step: its newest),
        ``on_step`` each finished step's place and result. Returns what ran, the
        last images a step returned, and the step it stopped at with why
        (None and "" when it ran to the end)."""
        total = len(steps)
        ran: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        for n, step in enumerate(steps, 1):
            if n < first:
                continue
            if self._stopping:
                return ran, images, n, "Stopped by the operator."
            try:
                filled = routines.fill(step.args, inputs, results)
            except routines.RoutineProblem as exc:
                return ran, images, n, str(exc)
            tag = {"skill": skill} if skill is not None else {"chunk": True}
            item = self._add(
                "tool",
                name=step.tool,
                label=f"Step {n} of {total}: {tool_label(step.tool, filled)}",
                input=filled,
                status="running",
                **tag,
            )
            waiting = self._run.tools.setdefault(step.tool, [])
            waiting.append(item["id"])
            try:
                out = await handlers[step.tool](filled)
            except Exception as exc:  # noqa: BLE001 - the agent reads it
                _logger.exception("agent: step %d (%s) failed", n, step.tool)
                out = _error(f"{step.tool} failed: {exc}")
            finally:
                if item["id"] in waiting:
                    waiting.remove(item["id"])
            content = out.get("content") or []
            text = _result_text(content)
            failed = bool(out.get("is_error"))
            self._update(
                item,
                status="failed" if failed else "done",
                result=text[:2000] if text else None,
            )
            self.memory.log_attempt(
                turn=self._run.turn,
                task=self._run.request,
                tool=step.tool,
                args=filled,
                result=text,
                failed=failed,
            )
            shown = [c for c in content if c.get("type") == "image"]
            if shown or skill is not None:
                images = shown
            try:
                result: Any = json.loads(text)
            except ValueError:
                result = text
            place = step.number or n
            results.extend([None] * (place - len(results)))
            results[place - 1] = result
            ran.append({"step": n, "tool": step.tool, "result": _brief(result, limit)})
            if len(ran) > RAN_KEPT:
                del ran[RAN_KEPT // 2]
            if failed:
                return ran, images, n, text or f"{step.tool} failed."
            paused = isinstance(result, dict) and bool(result.get("paused"))
            unmet = None if paused else routines.unmet(step.expect, result)
            if unmet is not None:
                return ran, images, n, unmet
            if on_step is not None:
                on_step(n, result)
            if paused:
                return ran, images, n, str(result.get("ask") or "Waiting.")
        return ran, images, None, ""

    async def do_steps(
        self,
        args: dict[str, Any],
        handlers: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]],
        specs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a chunk of tool calls in one go (:mod:`.routine`): each step
        through its tool's own handler, until the last step, a step that
        fails, a result that isn't the expected one, or Stop. Returns every
        step's result and the last image a step returned."""
        try:
            chunk = routines.parse({"steps": args.get("steps")}, specs, chunk=True)
        except routines.RoutineProblem as exc:
            return _error(str(exc))
        total = len(chunk.steps)
        ran, images, stopped_at, why = await self._run_steps(
            chunk.steps, handlers, {}, [], limit=1500
        )
        ok = stopped_at is None
        summary: dict[str, Any] = {"finished": ok, "steps": total, "ran": ran}
        if not ok:
            summary["stopped_at"] = stopped_at
            summary["why"] = why
            left = total - len(ran)
            summary["next"] = (
                f"Step {stopped_at} stopped the chunk"
                + (f", and {left} steps after it didn't run" if left > 0 else "")
                + ". Check the image and the robot before you go on. Don't "
                "send the same chunk again."
            )
        if images:
            summary["image"] = "The image is the last one a step returned."
        content = [*images, {"type": "text", "text": json.dumps(summary)}]
        return {"content": content} if ok else {"content": content, "is_error": True}

    def _watch_desk(self) -> None:
        """The task works with surveyed items: load the vision model and
        watch the desk until the reply ends."""
        if self._busy:
            self.sight.start()

    def _seen(self, info: Any) -> Any:
        """``info`` with the workspace as the cameras show it now, in one
        line (``sight.line``), for the model to read with any result."""
        if isinstance(info, dict) and self.sight.unavailable() is None:
            line = self.sight.line()
            if line:
                info["seen now"] = line
        return info

    async def flow_tool(
        self, name: str, work: Callable[[], tuple[bytes | None, dict[str, Any]]]
    ) -> dict[str, Any]:
        """Run a compound tool (:mod:`.flow`): its image goes on the page
        and to the agent with its one result. A result that says it stopped
        (``ok`` false) is an error the agent reads, image and all."""
        self._watch_desk()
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
        self._learn_pick(info)
        content.append({"type": "text", "text": json.dumps(self._seen(info))})
        if info.get("ok") is False:
            return {"content": content, "is_error": True}
        return {"content": content}

    async def _look_after(self) -> tuple[bytes, dict[str, Any]] | None:
        """The head camera's image now, to check a run's result on; None
        without that camera."""
        from ..scene.types import HEAD_SLOT  # noqa: PLC0415

        try:
            if HEAD_SLOT not in self.tools.cameras():
                return None
            return await asyncio.to_thread(self.tools.look, HEAD_SLOT)
        except Exception:  # noqa: BLE001 - the image is extra
            _logger.debug("agent: no image after a skill's run", exc_info=True)
            return None

    async def line_up(self, args: dict[str, Any], arm: str | None) -> dict[str, Any]:
        """Line a gripper up over the object between two pixels and return
        its wrist camera's view from there."""
        camera = str(args.get("camera", ""))
        found = await self.fingers("line_up", args)
        if isinstance(found, dict):
            return found
        x1, y1, x2, y2 = found
        approach = "surface" if args.get("approach") == "surface" else "above"
        try:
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
        content.append({"type": "text", "text": json.dumps(self._seen(info))})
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
        content.append({"type": "text", "text": json.dumps(self._seen(info))})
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
        arm = result.get("arm") if isinstance(result, dict) else None
        view = await self._wrist_after("pick", arm)
        if view is not None:
            image, info = view
            content.append(image)
            result["wrist_camera"] = (
                f"The image is the {info.get('camera', arm + '_arm')} camera after "
                "the lift. Check the object is between the fingers there: the "
                "arm hides the gripper from the head camera."
            )
            if info.get("guides") is not None:
                result["guides"] = info["guides"]
        content.append({"type": "text", "text": json.dumps(self._seen(result))})
        return {"content": content}

    async def steer(
        self, name: str, arm: str | None, work: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        """Run a move of one arm, then show that arm's wrist camera with its
        guides, to check the move and steer the next one by. ``arm`` None:
        the arm the result names."""
        try:
            result = await asyncio.to_thread(work)
        except AgentError as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the agent reads it
            _logger.exception("agent: %s failed", name)
            return _error(f"{name} failed: {exc}")
        content: list[dict[str, Any]] = []
        if arm is None and isinstance(result, dict):
            arm = result.get("arm")
        own = result.pop(servoing.IMAGE, None)
        if own is not None:
            # The tool asks about an image of its own.
            self._attach(name, own)
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(own).decode("ascii"),
                    "mimeType": "image/jpeg",
                }
            )
            content.append({"type": "text", "text": json.dumps(self._seen(result))})
            return {"content": content, "is_error": True}
        view = await self._wrist_after(name, arm)
        if view is not None and arm is not None:
            image, info = view
            content.append(image)
            result["wrist_camera"] = (
                f"The image is the {info.get('camera', arm + '_arm')} camera "
                "after the move. " + GUIDES_NOTE
            )
            if info.get("guides") is not None:
                result["guides"] = info["guides"]
        content.append({"type": "text", "text": json.dumps(self._seen(result))})
        return {"content": content}

    async def _wrist_after(
        self, name: str, arm: Any
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """``arm``'s wrist camera image taken now, shown on tool ``name``'s
        line, as image content, and its numbers; None without one."""
        if arm not in ("left", "right"):
            return None
        try:
            view = await asyncio.to_thread(self.tools.wrist_view, arm)
        except AgentError:
            return None
        except Exception:  # noqa: BLE001 - the tool's result still counts
            _logger.exception("agent: the wrist view after %s failed", name)
            return None
        if view is None:
            return None
        jpeg, info = view
        self._attach(name, jpeg)
        image = {
            "type": "image",
            "data": base64.b64encode(jpeg).decode("ascii"),
            "mimeType": "image/jpeg",
        }
        return image, info

    async def at_point(
        self,
        name: str,
        args: dict[str, Any],
        work: Callable[[str, float, float], Any],
    ) -> dict[str, Any]:
        """A tool that acts on a pixel, or on an object named in words:
        shows where, then runs ``work(camera, x, y)``."""
        at = await self.pixel(name, args)
        if isinstance(at, dict):
            return at
        camera = str(args.get("camera", ""))
        return await self.run_tool(name, lambda: work(camera, *at))

    async def servo_to(self, args: dict[str, Any], arm: str | None) -> dict[str, Any]:
        """Servo a gripper onto an object: shows the pixel (or the box's
        middle) when the target is in the image, then runs the servo."""
        camera = str(args.get("camera", ""))
        x, y, box = args.get("x"), args.get("y"), args.get("box")
        text = args.get("text")
        how = {
            key: args[key]
            for key in (
                "approach", "standoff_cm", "offset_cm", "point", "turn", "until",
                "seconds", "flat",
            )
            if args.get(key) is not None
        }  # fmt: skip
        number = args.get("number")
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
                number=int(number) if isinstance(number, (int, float)) else None,
                arm=arm,
                **how,
            )

        if mark is not None:
            at = {"camera": camera, "x": mark[0], "y": mark[1]}
            shown = await self.pixel("servo_to", at)
            if isinstance(shown, dict):
                return shown
        return await self.steer("servo_to", arm, work)

    async def navigate(self, waypoint: str) -> dict[str, Any]:
        if self._nav_request is None or self._nav_now is None:
            return _error("This robot has no map to drive on.")
        if self._nav_pose is not None and self._pose() is None:
            problem = await self._find_robot()
            if problem:
                return _error(problem)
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

    async def _find_robot(self) -> str | None:
        """Find the robot on the map when it is lost or not found yet, as
        Find robot does, turning in place and then moving a little if that
        doesn't find it soon.
        None once it is on the map, else why not."""
        nav = self._nav_now() or {}
        found = (nav.get("localization") or {}).get("state") == "ok"
        if self._pose() is not None or found:
            return None
        assert self._nav_request is not None and self._nav_now is not None
        problem = self._nav_request({"type": "nav-find"})
        if problem:
            return problem
        loop = asyncio.get_running_loop()
        end = loop.time() + FIND_TIMEOUT_S
        while True:
            await asyncio.sleep(NAV_POLL_S)
            if self._stopping:
                self._nav_request({"type": "nav-stop"})
                return "Stopped by the operator."
            if self._pose() is not None:
                return None
            nav = self._nav_now() or {}
            if not nav.get("finding"):
                if self._pose() is not None:
                    return None
                return nav.get("message") or NOT_LOCALIZED
            if loop.time() > end:
                self._nav_request({"type": "nav-stop"})
                return NOT_LOCALIZED

    async def _base_ready(self) -> str | None:
        """Why the agent can't move the base now, or None. Finds the robot
        on the map first when it is lost."""
        blocker = self._base_blocker()
        if blocker == NOT_LOCALIZED:
            blocker = await self._find_robot()
        return blocker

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
        request: dict[str, Any] = {"type": "nav-goto", "targets": [goal]}
        if math.hypot(forward, left) <= SHORT_MOVE_M:
            request["tolerance_m"] = SHORT_MOVE_TOLERANCE_M
        problem = self._nav_request(request)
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
        blocker = await self._base_ready()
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

    async def face_point(self, args: dict[str, Any]) -> dict[str, Any]:
        blocker = await self._base_ready()
        if blocker:
            return _error(blocker)
        at = await self.pixel("face_point", args)
        if isinstance(at, dict):
            return at
        camera, (x, y) = str(args.get("camera", "")), at
        try:
            point, _normal, _T = await asyncio.to_thread(
                self.tools.locate, camera, x, y
            )
        except AgentError as exc:
            return _error(str(exc))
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
        if blocker == NOT_LOCALIZED:
            # Base moves find it first (see _find_robot).
            blocker = None
            out["map"]["found"] = False
            if nav is not None and nav.get("message"):
                out["map"]["why"] = nav["message"]
        out["base_moves"] = "available" if blocker is None else blocker
        now = self.setup_now()
        kept = self.memory.poses()
        if kept:
            # A pose from another setup, or kept with the base somewhere
            # else, is a hint: its name says so.
            out["poses"] = [
                name
                + (
                    ""
                    if not now or setup_differs(kept[name].get("setup"), now) is None
                    else " (a hint to verify)"
                )
                for name in sorted(kept, key=str.lower)
            ]
        items = self.workspace.items()
        if items:
            out["workspace"] = [f"{i.name}: {i.status}" for i in items]
        out["vision_model"] = self.sight.says()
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
        if info["localization"] != "ok" and nav.get("message"):
            # Why it isn't found yet, and how close the search came.
            info["localization_note"] = nav["message"]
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


def _first_sentences(text: str, limit: int = 200) -> str:
    """The start of ``text``, cut at a sentence's end when one comes soon."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[: cut + 1] if cut > 40 else text[: limit - 3] + "..."


def _short_args(args: dict[str, Any], limit: int = 140) -> str:
    try:
        text = json.dumps(args, separators=(", ", ": "))
    except (TypeError, ValueError):
        text = str(args)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _topic(name: str) -> str:
    """A note's topic for an item's name: without its number."""
    words = [w for w in str(name).split() if not w.isdigit()]
    return " ".join(words)[:60] or "task"


def _hint(kept: Any, now: dict[str, Any]) -> str:
    """What a kept entry's line adds when it is only a hint on the setup
    now (see ``workspace.differs``)."""
    why = setup_differs(kept, now) if now else None
    return "" if why is None else f" (a hint to verify: {why})"


def _brief(result: Any, limit: int = 700) -> Any:
    """A step's result for a run's summary: as it is when short, else cut."""
    try:
        text = result if isinstance(result, str) else json.dumps(result)
    except (TypeError, ValueError):
        text = str(result)
    return result if len(text) <= limit else text[: limit - 3] + "..."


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
_ITEM = {
    "type": "string",
    "description": "Instead of a camera and pixels: the name of a surveyed item. Its kept position is used, so no look is needed.",
}
NO_TARGET = "Give the camera you looked through, or a surveyed item's name."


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

    space = chat.workspace

    def item_of(args: dict[str, Any], key: str = "item") -> str | None:
        name = args.get(key)
        return name.strip() if isinstance(name, str) and name.strip() else None

    def gripped(arm: Any, result: dict[str, Any], *, closed: bool) -> dict[str, Any]:
        """``result`` with what a close or an open changed in the workspace."""
        changed = flow.note_grip(
            tools, space, str(arm), closed=closed, holding=result.get("holding")
        )
        if changed:
            result["workspace"] = changed
            if closed:
                name = changed.rsplit(":", 1)[0]
                seen = flow.grip_seen(tools, space, str(arm), result, name)
                if seen != "unsure":
                    result["workspace"] = f"{name}: {space.get(name).status}"
        return result

    @tool(
        "robot_state",
        "What is connected now: the arms (each gripper's position in cm in the "
        "torso frame: x forward, y left, z up, and its opening from 0 closed to 1 "
        "open), the lift, the cameras you can look through, the vision model "
        "and whether it is running, and on a mobile robot the map's waypoints.",
        schema({}, []),
    )
    async def robot_state(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool("robot_state", chat.state)

    @tool(
        "look",
        "See through a camera: returns its newest image. Use the pixel "
        "coordinates of this image with pick, place, reach_point and "
        "face_point. With zoom, a box in the pixels of the camera's whole "
        "view, you get that part alone, enlarged up to 4 times: for a small "
        "or far object. Pixels of a zoomed image work with every tool. A "
        "wrist camera's image has the gripper's guides drawn on it, and their "
        "pixels in the result.",
        schema(
            {
                "camera": _POINT["camera"],
                "zoom": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "The part to enlarge: x1, y1, x2, y2 in pixels of the whole view.",
                },
            },
            ["camera"],
        ),
    )
    async def look(args: dict[str, Any]) -> dict[str, Any]:
        zoom = args.get("zoom")
        if zoom is not None and not (
            isinstance(zoom, list)
            and len(zoom) == 4
            and all(isinstance(v, (int, float)) for v in zoom)
        ):
            return _error("zoom is a box of four pixels: x1, y1, x2, y2.")
        return await chat.look(
            str(args.get("camera", "")),
            None if zoom is None else tuple(float(v) for v in zoom),
        )

    @tool(
        "find",
        "Find one object in a camera's newest image, by a few words (text), "
        "a pixel on it (x, y) or a box around it. Nothing moves. It returns "
        "that image with the object boxed and, when the camera has depth on "
        "it: its size (width_cm across its narrow side, length_cm), its top "
        "(cm, torso frame), the arm on its side, whether the gripper opens "
        "wide enough, and fingers, the two pixels where the fingers would "
        "close across its narrow side. Use them with pick or line_up after "
        "you checked them on the image.",
        schema(
            {
                "camera": _POINT["camera"],
                "text": {
                    "type": "string",
                    "description": 'The object in a few words ("black box", "red block").',
                },
                "x": {
                    "type": "number",
                    "description": "Instead: pixel column of a point on it, in the last image.",
                },
                "y": {"type": "number", "description": "Pixel row of that point."},
                "box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Instead: a box around it, x1, y1, x2, y2 in pixels of the last image.",
                },
            },
            ["camera"],
        ),
    )
    async def find(args: dict[str, Any]) -> dict[str, Any]:
        text, box = args.get("text"), args.get("box")
        x, y = args.get("x"), args.get("y")
        point = None
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            point = (float(x), float(y))
        if box is not None and not (
            isinstance(box, list)
            and len(box) == 4
            and all(isinstance(v, (int, float)) for v in box)
        ):
            return _error("box is four pixels: x1, y1, x2, y2.")
        return await chat.image_tool(
            "find",
            lambda: tools.find(
                str(args.get("camera", "")),
                text=text if isinstance(text, str) else None,
                point=point,
                box=None if box is None else tuple(float(v) for v in box),
            ),
        )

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
        'It reports where the jaws stopped: holding "no" means they missed. '
        "Instead of the pixels you can name the object in a few words: it is "
        "found in a new image and picked across its narrow side. With item, "
        "the name of a surveyed item, it picks from the kept position as "
        "pick_item does. It returns the picking arm's wrist image.",
        schema(
            {
                "camera": _POINT["camera"],
                "item": _ITEM,
                "object": {
                    "type": "string",
                    "description": 'Instead of pixels: the object in a few words ("black box"). It is found in a new image.',
                },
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
            [],
        ),
    )
    async def pick(args: dict[str, Any]) -> dict[str, Any]:
        named = item_of(args)
        if named is not None:
            return await chat.flow_tool(
                "pick", lambda: flow.pick_item(tools, space, named, arm=arm_of(args))
            )
        camera = str(args.get("camera", ""))
        if not camera:
            return _error(NO_TARGET)
        found = await chat.fingers("pick", args)
        if isinstance(found, dict):
            return found
        x1, y1, x2, y2 = found

        def work() -> dict[str, Any]:
            result = tools.pick(
                camera,
                x1,
                y1,
                x2,
                y2,
                arm=arm_of(args),
                approach="surface" if args.get("approach") == "surface" else "above",
            )
            return gripped(result.get("arm"), result, closed=True)

        return await chat.pick(work)

    @tool(
        "line_up",
        "Before a pick, for a closer look: the gripper lines up 10 cm away "
        "from the object between two pixels, turned and open as pick would, "
        "and you get that arm's wrist camera image from there with yellow "
        "marks where the fingers will close. If the marks sit on the "
        "object's edges, call grasp; if not, align on that image first. "
        "Instead of the pixels you can name the object in a few words, or "
        "give item, the name of a surveyed item, to line up over its kept "
        "position without a look.",
        schema(
            {
                "camera": _POINT["camera"],
                "item": _ITEM,
                "object": {
                    "type": "string",
                    "description": 'Instead of pixels: the object in a few words ("black box"). It is found in a new image.',
                },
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
            [],
        ),
    )
    async def line_up(args: dict[str, Any]) -> dict[str, Any]:
        named = item_of(args)
        if named is not None:
            return await chat.image_tool(
                "line_up",
                lambda: flow.line_up_item(tools, space, named, arm=arm_of(args)),
            )
        if not args.get("camera"):
            return _error(NO_TARGET)
        return await chat.line_up(args, arm_of(args))

    @tool(
        "servo_to",
        "Hold a point of a gripper at a place relative to something a camera "
        "sees, and keep it there while that moves (visual servoing with SAM 3). "
        "Name the thing by a pixel on it (x, y), a box around it, or a few words "
        "(text). From far away the gripper first goes there on a planned path, "
        "clear of what is in the way. Then the arm's wrist camera, when it shows "
        "the thing, or the camera you name keeps watching it. The defaults line "
        "up above something, fingers across its narrow side and open, for grasp "
        "to pick it up. It reports done, contact, no_contact, lost, guard (why it "
        "was stopped) or timeout, and which camera it followed with. With "
        "candidates it asks which of several numbered things you mean: call it "
        "again with number. It returns that arm's wrist image.",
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
                    "description": 'The thing in a few words instead ("door handle", "blue mug").',
                },
                "number": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "With text, only after a result with candidates: which one.",
                },
                "flat": {
                    "type": "boolean",
                    "description": "True for a hole, a slot, a mark or anything else that lies in the surface round it.",
                },
                "arm": _ARM,
                "approach": {
                    "type": ["string", "array"],
                    "items": {"type": "number"},
                    "description": "The way in: above (default: down onto it), below, front (forward, away from the robot), left or right (from its left or right side), surface (square to its face), or the direction the fingers go as [x, y, z].",
                },
                "standoff_cm": {
                    "type": "number",
                    "description": "How far back from the thing's near face the point stays (cm, default 10).",
                },
                "offset_cm": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Keep it this far to the side of the thing's middle: forward, left, up (cm, default 0, 0, 0).",
                },
                "point": {
                    "type": ["string", "array"],
                    "items": {"type": "number"},
                    "description": "What is held there: fingertips (between them, default), one_finger, held (the far end of what the gripper holds), or a point from between the fingertips as [along the way they close, across it, past them] (cm).",
                },
                "turn": {
                    "type": "string",
                    "enum": ["across", "keep"],
                    "description": "across: the fingers close across its narrow side (default). keep: turned as it is now.",
                },
                "until": {
                    "type": "string",
                    "enum": ["aligned", "contact", "follow"],
                    "description": "aligned: there and still (default). contact: then go on in, slowly, until it touches. follow: stay with it for seconds.",
                },
                "seconds": {
                    "type": "number",
                    "description": "With follow: how long (default 30, at most 120).",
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
        "from a camera: come down from above, open the gripper and back off. "
        "Instead of the pixel you can name what to put it on in a few words "
        '("yellow tray"): it goes on the middle of its top. With item, the '
        "name of a surveyed item, it goes there without a look: into a "
        "container as place_in does, or on top of another item. It returns "
        "that arm's wrist image.",
        schema(
            {
                **_POINT,
                "item": _ITEM,
                "object": {
                    "type": "string",
                    "description": 'Instead of pixels: the object in a few words ("black box"). It is found in a new image.',
                },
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
            ["arm"],
        ),
    )
    async def place(args: dict[str, Any]) -> dict[str, Any]:
        height = float(args.get("height_cm", 2.0))
        arm = str(args["arm"])
        named = item_of(args)
        if named is not None:
            target = space.find(named)
            if target is not None and target.is_container:
                return await chat.flow_tool(
                    "place",
                    lambda: flow.place_in(
                        tools,
                        space,
                        named,
                        arm=arm,
                        memory=chat.memory,
                        stamp=chat.setup_now(),
                    ),
                )
            return await chat.steer(
                "place",
                arm,
                lambda: flow.place_on(tools, space, named, arm=arm, height_cm=height),
            )
        if not args.get("camera"):
            return _error(NO_TARGET)
        at = await chat.pixel("place", args)
        if isinstance(at, dict):
            return at
        camera = str(args.get("camera", ""))
        return await chat.steer(
            "place",
            arm,
            lambda: gripped(
                arm,
                tools.place(camera, *at, arm=arm, height_cm=height),
                closed=False,
            ),
        )

    @tool(
        "reach_point",
        "Move a gripper to 10 cm from a pixel of the last image from a camera, "
        "open, without going in. For pointing, or to look closer with a wrist "
        "camera. Instead of the pixel you can name the object in a few words, "
        "or give item, the name of a surveyed item or container. It returns "
        "that arm's wrist image.",
        schema(
            {
                **_POINT,
                "item": _ITEM,
                "object": {
                    "type": "string",
                    "description": 'Instead of pixels: the object in a few words ("black box"). It is found in a new image.',
                },
                "arm": _ARM,
                "approach": {"type": "string", "enum": ["above", "surface"]},
            },
            [],
        ),
    )
    async def reach_point(args: dict[str, Any]) -> dict[str, Any]:
        named = item_of(args)
        if named is not None:
            return await chat.steer(
                "reach_point",
                None,
                lambda: flow.reach_item(tools, space, named, arm=arm_of(args)),
            )
        if not args.get("camera"):
            return _error(NO_TARGET)
        at = await chat.pixel("reach_point", args)
        if isinstance(at, dict):
            return at
        camera = str(args.get("camera", ""))
        return await chat.steer(
            "reach_point",
            None,
            lambda: tools.reach_point(
                camera,
                *at,
                arm=arm_of(args),
                approach="surface" if args.get("approach") == "surface" else "above",
            ),
        )

    @tool(
        "move_gripper",
        "Move a gripper by a few centimetres and turn it, in a straight line, "
        "only the arm moving. frame torso (default): dx forward, dy left, dz "
        "up. frame wrist_camera: the gripper's own axes as that arm's wrist "
        "image shows them. dx is across the jaws, + to the right in the "
        "image. dy is across the fingers, + down the image. dz is along the "
        "fingers, + the way they point, along the yellow line on the image. "
        "dx and dy never move the gripper along the fingers, so you can centre "
        "on what the wrist image shows without any depth. frame gripper: dx "
        "along the line the fingers close on, dy across it, dz the way the "
        "fingers point. "
        "twist_deg turns the gripper about the way its fingers point, "
        "clockwise seen from behind the gripper (what its wrist image shows "
        "turns the other way). tilt_deg turns it about the line the fingers "
        "close on, roll_deg about the third axis. The point between the "
        "fingertips stays put. It stops at the first touch and reports "
        "touched true, so it can go down until contact. It returns where the "
        "gripper is and points afterwards, and that arm's wrist image.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "dx_cm": {"type": "number"},
                "dy_cm": {"type": "number"},
                "dz_cm": {"type": "number"},
                "frame": {
                    "type": "string",
                    "enum": ["torso", "wrist_camera", "gripper"],
                },
                "twist_deg": {"type": "number"},
                "tilt_deg": {"type": "number"},
                "roll_deg": {"type": "number"},
            },
            ["arm"],
        ),
    )
    async def move_gripper(args: dict[str, Any]) -> dict[str, Any]:
        def num(key: str) -> float:
            value = args.get(key, 0.0)
            return float(value) if isinstance(value, (int, float)) else 0.0

        d = [num(k) / 100.0 for k in ("dx_cm", "dy_cm", "dz_cm")]
        if any(abs(v) > 0.5 for v in d):
            return _error("Move at most 50 cm at a time.")
        return await chat.steer(
            "move_gripper",
            str(args["arm"]),
            lambda: tools.move_gripper(
                str(args["arm"]),
                *d,
                frame=str(args.get("frame") or "torso"),
                twist_deg=num("twist_deg"),
                tilt_deg=num("tilt_deg"),
                roll_deg=num("roll_deg"),
            ),
        )

    @tool(
        "move_gripper_to",
        "Move a gripper to a position you give in cm in the torso frame (x "
        "forward, y left, z up), keeping clear of the scene. pointing is the "
        "way the fingers point there: keep (as now), down, forward, back, "
        "left, right or up. fingers_deg turns the line the fingers close on "
        "about that (0: along the robot's forward axis). Only the arm moves: "
        "a position out of its reach is refused. For a position you measured "
        "(measure, find, triangulate, sensors) rather than a pixel. It "
        "returns that arm's wrist image.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "x_cm": {"type": "number"},
                "y_cm": {"type": "number"},
                "z_cm": {"type": "number"},
                "pointing": {
                    "type": "string",
                    "enum": ["keep", "down", "forward", "back", "left", "right", "up"],
                },
                "fingers_deg": {"type": "number"},
                "opening": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Open the gripper this far on the way (0 closed, 1 open). Leave out to keep it.",
                },
            },
            ["arm", "x_cm", "y_cm", "z_cm"],
        ),
    )
    async def move_gripper_to(args: dict[str, Any]) -> dict[str, Any]:
        try:
            position = tuple(float(args[k]) / 100.0 for k in ("x_cm", "y_cm", "z_cm"))
        except (KeyError, TypeError, ValueError):
            return _error("Give the position as x_cm, y_cm and z_cm.")
        fingers = args.get("fingers_deg")
        opening = args.get("opening")
        return await chat.steer(
            "move_gripper_to",
            str(args["arm"]),
            lambda: tools.move_gripper_to(
                str(args["arm"]),
                position,
                pointing=str(args.get("pointing") or "keep"),
                fingers_deg=float(fingers)
                if isinstance(fingers, (int, float))
                else None,
                opening=float(opening) if isinstance(opening, (int, float)) else None,
            ),
        )

    @tool(
        "move_joints",
        "Turn single joints of an arm: joints maps a joint's number (1 at "
        "the shoulder to 7 at the wrist) to its angle in degrees, or with "
        "relative true to how far to turn it. The other joints stay. The arm "
        "keeps clear of the body, the other arm and the scene. sensors gives "
        "the angles now and each joint's limits. For a pose the gripper "
        "tools can't reach, or to turn the wrist camera. It returns that "
        "arm's wrist image.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "joints": {
                    "type": "object",
                    "description": 'Joint number to degrees, such as {"7": 30}.',
                    "additionalProperties": {"type": "number"},
                },
                "relative": {"type": "boolean"},
            },
            ["arm", "joints"],
        ),
    )
    async def move_joints(args: dict[str, Any]) -> dict[str, Any]:
        joints = args.get("joints")
        if not isinstance(joints, dict) or not joints:
            return _error('Give joints as {"number": degrees}, numbers 1 to 7.')
        return await chat.steer(
            "move_joints",
            str(args["arm"]),
            lambda: tools.move_joints(
                str(args["arm"]), joints, relative=bool(args.get("relative"))
            ),
        )

    @tool(
        "sensors",
        "The robot's own readings now, as numbers: each arm's joint angles "
        "and their limits (degrees), how hard each joint pushes (Nm beyond "
        "holding the arm up), where its gripper is (cm, torso frame), which "
        "way its fingers point and along which line they close, how far "
        "apart its jaws are (cm), the lift and the base.",
        schema({}, []),
    )
    async def sensors(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool("sensors", tools.sensors)

    @tool(
        "check_heights",
        "Set how high one arm finds things. The arm touches a bare, firm "
        "surface gently at 3 to 5 spots and keeps what its wrist camera and "
        "the overhead camera were off by, for every later move. Give the area "
        "as a box on the last overhead image, at least 10 cm across, with "
        "nothing on it. Run it when sensors shows no samples for an arm, or "
        "when moves stop short of a surface or touch it. It returns each "
        "camera's error before and after (mm).",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "x1": {"type": "number", "description": "Box: left pixel column."},
                "y1": {"type": "number", "description": "Box: top pixel row."},
                "x2": {"type": "number", "description": "Box: right pixel column."},
                "y2": {"type": "number", "description": "Box: bottom pixel row."},
                "spots": {
                    "type": "integer",
                    "description": "How many spots to touch (default 3, at most 5).",
                },
            },
            ["arm", "x1", "y1", "x2", "y2"],
        ),
    )
    async def check_heights(args: dict[str, Any]) -> dict[str, Any]:
        try:
            box = tuple(float(args[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            return _error("Give the area as x1, y1, x2, y2 in pixels.")
        spots = args.get("spots")
        return await chat.run_tool(
            "check_heights",
            lambda: tools.check_heights(
                chat.workspace,
                str(args["arm"]),
                box,
                spots=int(spots) if isinstance(spots, (int, float)) else 3,
            ),
        )

    @tool(
        "surface",
        "Measure the surface at a place, whatever it is: a desk, a shelf, a "
        "tray's floor, the top of an object, a wall. Before you place, stack, "
        "press, insert or wipe, use it to know where to stop. Give a pixel of "
        "a camera's last image, or for a wrist camera no pixel: straight "
        "ahead of its fingers. It returns the point (cm, torso frame), the "
        "surface's own normal, how close that is (within_mm), the shape it "
        "has there (flat, curved or uneven, and how far round that holds) and "
        "how much it leans. From a wrist camera it also returns how far the "
        "fingertips are from it (from_fingertips_cm), good to a millimetre or "
        "two: prefer it once the gripper is within 30 cm. Nothing moves. "
        "why_not says why a place can't be trusted.",
        schema(
            {
                "camera": _POINT["camera"],
                "x": {"type": "number", "description": "Pixel column."},
                "y": {"type": "number", "description": "Pixel row."},
                "approach": {
                    "type": "string",
                    "enum": ["fingers", "above", "normal"],
                    "description": "The line it is measured along: the way "
                    "the fingers point (default), straight down, or the "
                    "surface's own normal.",
                },
                "under_object_cm": {
                    "type": "number",
                    "description": "Set it to measure what an object at the "
                    "pixel stands on: how far across the object is.",
                },
            },
            ["camera"],
        ),
    )
    async def surface(args: dict[str, Any]) -> dict[str, Any]:
        x, y = args.get("x"), args.get("y")
        pixel = None if x is None or y is None else (float(x), float(y))
        return await chat.run_tool(
            "surface",
            lambda: tools.surface(
                str(args.get("camera", "")),
                pixel,
                approach=str(args.get("approach") or "fingers"),
                part_m=float(args.get("under_object_cm") or 0.0) / 100.0,
            ),
        )

    @tool(
        "set_gripper",
        "Open or close a gripper: opening 0 is closed, 1 is fully open. A "
        "close reports where the jaws stopped and whether they hold "
        "something (holding: yes, no or unsure). An opening stops short of "
        "what is next to the fingers (limited). It returns that arm's wrist "
        "image.",
        schema(
            {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "opening": {"type": "number", "minimum": 0, "maximum": 1},
            },
            ["arm", "opening"],
        ),
    )
    async def set_gripper(args: dict[str, Any]) -> dict[str, Any]:
        arm, opening = str(args["arm"]), float(args["opening"])
        return await chat.steer(
            "set_gripper",
            arm,
            lambda: gripped(arm, tools.grip(arm, opening), closed=opening <= 0.05),
        )

    @tool(
        "go_to_rest",
        "Bring both arms to their rest pose, round anything in the scene. For "
        "the end of a task, before a survey, before driving, or to recover. "
        "Not between picks: the pick and place tools work from where the arm "
        "is.",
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
        "saved map. When the robot isn't found on the map, it finds it first, "
        "turning in place and moving a little if it must. Returns when it "
        "arrives, can't get there or is stopped.",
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
        schema(
            {
                **_POINT,
                "object": {
                    "type": "string",
                    "description": 'Instead of pixels: the object in a few words ("black box"). It is found in a new image.',
                },
            },
            ["camera"],
        ),
    )
    async def face_point(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.face_point(args)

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
                str(args.get("topic", "")),
                str(args.get("note", "")),
                setup=chat.setup_now(),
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
            now = chat.setup_now()
            return "\n".join(
                f"note {n['id']} [{n['topic']}] {n['text']}"
                + memory.age(n)
                + (
                    " (from the operator)"
                    if n.get("author") == "operator"
                    else _hint(n.get("setup"), now)
                )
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
        "check after each step. For a task that should run again the same "
        "way, also give a routine: the steps as tool calls, which run_skill "
        'runs in order. A routine is {"inputs": {"object": "what to pick '
        'up"}, "steps": [{"tool": "pick", "args": {"camera": "overhead", '
        '"object": "{object}"}, "expect": {"holding": "yes"}}, '
        '{"tool": "place", "args": {"camera": "overhead", "object": "tray", '
        '"arm": "$1.arm"}}]}. {name} stands for an input, $N.key for a value '
        "in step N's result, and expect lists what a step's result must be "
        "for the run to go on. Name objects in words, poses and waypoints by "
        "name: never a pixel, which the next run won't have.",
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
                "routine": {
                    "type": "object",
                    "description": "The same task as tool calls, for run_skill (see above). Leave out for a skill you follow by hand.",
                    "additionalProperties": True,
                },
            },
            ["name", "description", "steps"],
        ),
    )
    async def save_skill(args: dict[str, Any]) -> dict[str, Any]:
        raw = args.get("routine")
        routine = None
        if raw is not None:
            try:
                routine = routines.parse(raw, routine_specs()).to_dict()
            except routines.RoutineProblem as exc:
                return _error(str(exc))

        def work() -> dict[str, Any]:
            skill = memory.save_skill(
                str(args.get("name", "")),
                str(args.get("description", "")),
                str(args.get("steps", "")),
                routine=routine,
            )
            out = {
                "saved": skill.name,
                "status": skill.status,
                "next": "The operator approves it on the Memory view. Tell them.",
            }
            if routine is not None:
                out["next"] = (
                    "Try the routine once with run_skill and draft true. When "
                    "it runs to the end, tell the operator to approve it on "
                    "the Memory view."
                )
            return out

        return await kept(work)

    @tool(
        "list_skills",
        "The skills written down so far: name, when to use it, whether the "
        "operator approved it, whether it has a routine run_skill can run, "
        "and how its runs went.",
        schema({}, []),
    )
    async def list_skills(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> str:
            skills = memory.skills()
            if not skills:
                return "No skills yet."
            lines = []
            for s in skills:
                line = f"- {s.name} ({s.status}): {s.description}"
                routine = s.routine if s.approved is not None else s.draft_routine
                if routine is not None:
                    inputs = ", ".join(routine.get("inputs") or {})
                    line += f" Routine{' with inputs ' + inputs if inputs else ''}."
                if s.runs:
                    line += f" Ran {s.runs} times, finished {s.worked}."
                if s.last_failure:
                    line += f" The last run stopped at {s.last_failure}"
                lines.append(line)
            return "\n".join(lines)

        return await kept(work)

    @tool(
        "run_skill",
        "Run a skill's routine: its steps as tool calls, one after the other, "
        "each guarded as when you call it yourself. It stops at the first "
        "step that fails or whose result isn't what the skill expects, and "
        "says which step and why; do that step by hand and go on with "
        "from_step. It returns every step's result and the overhead "
        "camera's image afterwards, to check the result on. An approved "
        "skill runs as it is; draft true runs your own "
        "draft once to try it, and you tell the operator it is a draft.",
        schema(
            {
                "name": {"type": "string", "description": "The skill's name."},
                "inputs": {
                    "type": "object",
                    "description": "The routine's inputs by name (use_skill lists them).",
                    "additionalProperties": True,
                },
                "from_step": {
                    "type": "integer",
                    "description": "Start at this step (1 is the first), after you did the earlier ones by hand.",
                },
                "results": {
                    "type": "object",
                    "description": 'With from_step: what the steps you did by hand returned, by step number, for later steps that read it, such as {"1": {"arm": "left"}}.',
                    "additionalProperties": True,
                },
                "draft": {
                    "type": "boolean",
                    "description": "Run the draft waiting for the operator, to try it.",
                },
            },
            ["name"],
        ),
    )
    async def run_skill(args: dict[str, Any]) -> dict[str, Any]:
        specs = routine_specs()
        handlers = {name: by_name[name].handler for name in specs}
        return await chat.run_skill(args, handlers, specs)

    @tool(
        "save_pose",
        "Keep the arms' pose now under a name: both arms' joint angles, the "
        "grippers and the lift. go_to_pose goes back to it. For the pose a "
        "task starts from, or one a wrist camera sees the work from. Saving "
        "the same name again replaces it.",
        schema(
            {
                "name": {
                    "type": "string",
                    "description": 'A few words ("over the table").',
                }
            },
            ["name"],
        ),
    )
    async def save_pose(args: dict[str, Any]) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            try:
                pose = tools.read_pose()
            except AgentError as exc:
                raise MemoryProblem(str(exc)) from None
            pose["setup"] = chat.setup_now()
            saved = memory.save_pose(str(args.get("name", "")), pose)
            return {"saved": saved["name"], "poses": sorted(memory.poses())}

        return await kept(work)

    @tool(
        "go_to_pose",
        "Go back to a pose kept with save_pose: the lift first, then the arms "
        "joint for joint, clear of the body and the scene. The grippers stay "
        "as they are, so a held object stays held. arms picks one arm; the "
        "other stays where it is. robot_state lists the poses. A pose kept on "
        "another setup, or with the base somewhere else, comes back with a "
        "hint: check where the gripper is before you rely on it. With one "
        "arm it returns that arm's wrist image.",
        schema(
            {
                "name": {"type": "string", "description": "The pose's name."},
                "arms": {"type": "string", "enum": ["both", "left", "right"]},
            },
            ["name"],
        ),
    )
    async def go_to_pose(args: dict[str, Any]) -> dict[str, Any]:
        try:
            pose = await asyncio.to_thread(memory.pose, str(args.get("name", "")))
        except MemoryProblem as exc:
            return _error(str(exc))
        arms = str(args.get("arms") or "both")

        def work() -> dict[str, Any]:
            result = tools.go_to_pose(pose, arms=arms)
            why = setup_differs(pose.get("setup"), chat.setup_now())
            if why is not None:
                result["hint"] = (
                    f"This pose is a hint, not a fact: {why}. Check where the "
                    "gripper is before you rely on it."
                )
            return result

        if arms in ("left", "right"):
            return await chat.steer("go_to_pose", arms, work)
        return await chat.run_tool("go_to_pose", work)

    @tool(
        "watch_operator",
        "Learn a task by watching: the operator does it by hand (in VR or "
        "with the page's controls) while you record the arms. Ask them "
        "first, then call this. It ends when the arms have been still for "
        "still_s after moving, or after seconds. You get every time a "
        "gripper closed or opened (the arm, where, which way the fingers "
        "pointed, how far apart the jaws stopped), each arm's path, and two "
        "overhead images: before, with a number where each gripper closed, "
        "and after, with a number where each opened. Then write the task "
        "down with save_skill.",
        schema(
            {
                "seconds": {
                    "type": "number",
                    "description": "The longest to watch (default 60, at most 300).",
                },
                "still_s": {
                    "type": "number",
                    "description": "How long the arms must be still to end it (default 6).",
                },
            },
            [],
        ),
    )
    async def watch_operator(args: dict[str, Any]) -> dict[str, Any]:
        def num(key: str, default: float) -> float:
            value = args.get(key)
            return float(value) if isinstance(value, (int, float)) else default

        return await chat.watch_operator(num("seconds", 60.0), num("still_s", 6.0))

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

    @tool(
        "heights",
        "The camera's depth as numbers, over a box of its last image: a grid "
        "of heights (cm, torso z up), row by row from the top of the box, "
        "null where the camera has no depth, with the lowest, the highest "
        "and the most common height (the surface the rest stands on). The "
        "image comes back with each sample drawn, blue low to red high, an "
        "empty ring where there is no depth. Nothing moves. Use it to see "
        "how tall something is, where an edge is, or whether the depth on "
        "an object can be trusted before a pick.",
        schema(
            {
                "camera": _POINT["camera"],
                "x1": {"type": "number", "description": "Box: left pixel column."},
                "y1": {"type": "number", "description": "Box: top pixel row."},
                "x2": {"type": "number", "description": "Box: right pixel column."},
                "y2": {"type": "number", "description": "Box: bottom pixel row."},
                "rows": {
                    "type": "integer",
                    "description": "Rows of numbers (default 8, at most 12).",
                },
                "cols": {
                    "type": "integer",
                    "description": "Columns of numbers (default 8, at most 12).",
                },
            },
            ["camera", "x1", "y1", "x2", "y2"],
        ),
    )
    async def heights(args: dict[str, Any]) -> dict[str, Any]:
        try:
            box = tuple(float(args[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            return _error("Give the box as x1, y1, x2, y2 in pixels.")
        rows, cols = args.get("rows"), args.get("cols")
        return await chat.image_tool(
            "heights",
            lambda: tools.heights(
                str(args.get("camera", "")),
                box,
                rows=int(rows) if isinstance(rows, (int, float)) else 8,
                cols=int(cols) if isinstance(cols, (int, float)) else 8,
            ),
        )

    @tool(
        "triangulate",
        "Place a point without any depth, from two views of it: pixel (xa, "
        "ya) in the last image from camera_a and pixel (xb, yb) in the last "
        "image from camera_b, both on the same thing. For one camera named "
        "twice, a is its image before the last and b its last: look through "
        "a wrist camera, move it 5 cm or more to the side, look again. It "
        "returns the point (cm, torso frame), how far the two rays miss each "
        "other (small is good) and where each camera's own depth puts the "
        "same pixel. Use it when the depth is missing or looks wrong, then "
        "go there with move_gripper_to. Nothing moves.",
        schema(
            {
                "camera_a": {"type": "string"},
                "xa": {"type": "number"},
                "ya": {"type": "number"},
                "camera_b": {"type": "string"},
                "xb": {"type": "number"},
                "yb": {"type": "number"},
            },
            ["camera_a", "xa", "ya", "camera_b", "xb", "yb"],
        ),
    )
    async def triangulate(args: dict[str, Any]) -> dict[str, Any]:
        try:
            a = (float(args["xa"]), float(args["ya"]))
            b = (float(args["xb"]), float(args["yb"]))
        except (KeyError, TypeError, ValueError):
            return _error("Give both pixels: xa, ya, xb, yb.")
        return await chat.run_tool(
            "triangulate",
            lambda: tools.triangulate(
                str(args.get("camera_a", "")), a, str(args.get("camera_b", "")), b
            ),
        )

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
        "on them, with the wrist camera following the object. It returns the "
        "new wrist image with the fingers marked. Then grasp, which goes on "
        "following it. Not needed after pick_item: it centres by itself.",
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
        "the gripper moved since it lined up. It returns that arm's wrist "
        "image after the lift.",
        schema({"arm": {"type": "string", "enum": ["left", "right"]}}, ["arm"]),
    )
    async def grasp(args: dict[str, Any]) -> dict[str, Any]:
        arm = str(args["arm"])
        return await chat.pick(lambda: gripped(arm, tools.grasp(arm), closed=True))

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

    @tool(
        "survey",
        "Find the task's objects and containers once and keep each by name, "
        "so later steps work from the kept positions. Call it with the arms "
        "at rest, after a look through the head camera. Each of things is "
        "one object: words (found by the vision model), or a place in the "
        "last image from that camera: x and y on it, a box round it, or "
        "fingers, the two pixels a pick's fingers close on. container true "
        "marks one to put things in: its opening and rim are measured. count "
        "finds several objects of the same words. Give what and looks for "
        "every item: the wrist cameras find it by them. It keeps each one's "
        "position, size, finger points and status, and returns the image "
        "with every item marked and the list. Nothing moves. Survey again "
        "only when something is missing or has moved.",
        schema(
            {
                "things": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": flow.SURVEY_MAX,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": 'What to call it ("left cup", "parts tray"). Left out: its words.',
                            },
                            "words": {
                                "type": "string",
                                "description": 'The object in a few words ("green cup").',
                            },
                            "what": {
                                "type": "string",
                                "description": 'What kind of thing it is in common words, without its place or number: "cup", "screwdriver".',
                            },
                            "looks": {
                                "type": "string",
                                "description": 'What it looks like, in at most four words, for a camera that doesn\'t know its name: colour, material and "part", "box" or another plain shape: "clear plastic bottle", "small metal part". Not a trade name.',
                            },
                            "x": {
                                "type": "number",
                                "description": "Pixel column of a point on it.",
                            },
                            "y": {
                                "type": "number",
                                "description": "Pixel row of that point.",
                            },
                            "box": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                                "description": "A box round it: x1, y1, x2, y2.",
                            },
                            "fingers": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                                "description": "The two finger points of a pick: x1, y1, x2, y2.",
                            },
                            "container": {
                                "type": "boolean",
                                "description": "True for a box, bin or tray to put things in.",
                            },
                            "count": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": flow.COUNT_MAX,
                                "description": "With words: how many of them to find.",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
                "camera": {
                    "type": "string",
                    "description": "The head camera to survey through. Left out: overhead.",
                },
                "fresh": {
                    "type": "boolean",
                    "description": "True to forget the items kept before, for a new task.",
                },
            },
            ["things"],
        ),
    )
    async def survey(args: dict[str, Any]) -> dict[str, Any]:
        things = args.get("things")
        camera = args.get("camera")
        chat._watch_desk()  # noqa: SLF001
        return await chat.image_tool(
            "survey",
            lambda: flow.survey(
                tools,
                space,
                things if isinstance(things, list) else [],
                camera=camera if isinstance(camera, str) and camera else None,
                fresh=bool(args.get("fresh")),
                stamp=chat.setup_now(),
                task=chat._run.request,  # noqa: SLF001
            ),
        )

    @tool(
        "workspace",
        "The surveyed items and containers: each one's name, where it is now "
        "(cm, torso frame), its size, the camera that saw it last and its "
        "status (on desk, held, placed in a container, missing). Statuses "
        "follow every grasp and place. Nothing moves.",
        schema({}, []),
    )
    async def workspace(args: dict[str, Any]) -> dict[str, Any]:
        return await chat.run_tool(
            "workspace", lambda: flow.listing(tools, space, chat.setup_now())
        )

    # The answer to a pick that asked which thing is the item.
    which = {
        "number": {
            "type": "integer",
            "minimum": 1,
            "description": "Only after a result with candidates: the number on the image that is the item.",
        },
        "x": {
            "type": "number",
            "description": "Instead of number: pixel column on the item in that image.",
        },
        "y": {"type": "number", "description": "Pixel row of that point."},
    }

    def answer_of(args: dict[str, Any]) -> dict[str, Any]:
        number, x, y = args.get("number"), args.get("x"), args.get("y")
        if isinstance(number, (int, float)):
            return {"number": int(number)}
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return {"pixel": (float(x), float(y))}
        return {}

    @tool(
        "pick_item",
        "Pick up a surveyed item in one call, from where the arm is: line up "
        "10 cm above its kept position, find it in the wrist camera, centre on "
        "it and come down while that camera follows it, go in until the "
        "fingers touch, close, check that it is between the fingers, lift, and "
        "go straight up to carry height. No look and no go_to_rest is needed "
        "first. It returns the wrist image and one result: the stage it "
        "reached, ok, holding and where the jaws stopped, and when it stopped, "
        "why and what to do next. With candidates it asks which numbered thing "
        "is the item: call it again with number, or x and y.",
        schema(
            {
                "item": {"type": "string", "description": "The surveyed item's name."},
                "arm": _ARM,
                **which,
            },
            ["item"],
        ),
    )
    async def pick_item(args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("item", ""))
        return await chat.flow_tool(
            "pick_item",
            lambda: flow.pick_item(
                tools, space, name, arm=arm_of(args), **answer_of(args)
            ),
        )

    def placing(args: dict[str, Any]) -> tuple[str, Any]:
        drop = args.get("drop_cm")
        return (
            str(args.get("container", "")),
            float(drop) if isinstance(drop, (int, float)) else None,
        )

    @tool(
        "place_in",
        "Put what an arm holds into a surveyed container in one call: go "
        "above its opening at carry height, come down until the object is 2 "
        "cm above the rim, open, and go straight back up. The gripper "
        "never goes below the rim, and the container's walls are kept clear "
        "of on the way. The first place that works keeps the pose above the "
        "opening, and later ones go straight there. It returns the wrist "
        "image from above the opening right after it let go, and one "
        "result: the stage it reached, ok, held_when_opened, and what to do "
        "if it stopped. It stops when the jaws lost the object on the way.",
        schema(
            {
                "container": {
                    "type": "string",
                    "description": "The surveyed container's name.",
                },
                "arm": {
                    "type": "string",
                    "enum": ["left", "right"],
                    "description": "The arm that holds the object. Left out: the arm that holds a surveyed item.",
                },
                "drop_cm": {
                    "type": "number",
                    "description": "How far above the rim the object is let go (cm, default 2).",
                },
                "seen_held": {
                    "type": "boolean",
                    "description": "True when holding was unsure and you saw the object between the fingers on the wrist image.",
                },
                "here": {
                    "type": "boolean",
                    "description": "True when a place_in stopped because the wrist camera saw only part of the rim, and you then moved the gripper over the middle of the opening yourself. It lets go from there, only when the gripper is well inside the opening.",
                },
            },
            ["container"],
        ),
    )
    async def place_in(args: dict[str, Any]) -> dict[str, Any]:
        container, drop = placing(args)
        return await chat.flow_tool(
            "place_in",
            lambda: flow.place_in(
                tools,
                space,
                container,
                arm=arm_of(args),
                memory=chat.memory,
                stamp=chat.setup_now(),
                drop_cm=drop,
                seen_held=args.get("seen_held") is True,
                here=args.get("here") is True,
            ),
        )

    @tool(
        "pick_and_place",
        "Move one surveyed item into a surveyed container in one call: "
        "pick_item, then place_in when the jaws hold the item well. Use it once "
        "per item, one after the other, with no look and no go_to_rest "
        "between. It returns one result with the stage it reached, both "
        "parts' results and the last wrist image. When it stops, it says "
        "where the gripper is, whether it holds the item, and what to do "
        "next.",
        schema(
            {
                "item": {"type": "string", "description": "The surveyed item's name."},
                "container": {
                    "type": "string",
                    "description": "The surveyed container's name.",
                },
                "arm": _ARM,
                **which,
            },
            ["item", "container"],
        ),
    )
    async def pick_and_place(args: dict[str, Any]) -> dict[str, Any]:
        name, container = str(args.get("item", "")), str(args.get("container", ""))
        return await chat.flow_tool(
            "pick_and_place",
            lambda: flow.pick_and_place(
                tools,
                space,
                name,
                container,
                arm=arm_of(args),
                memory=chat.memory,
                stamp=chat.setup_now(),
                **answer_of(args),
            ),
        )

    @tool(
        "do_steps",
        "Run several tool calls in one go, in order, when you are sure of "
        'them: steps is a list of {"tool": ..., "args": {...}}. Each step '
        "runs as when you call the tool yourself, with every check and "
        "guard. $N.key in an argument stands for a value in step N's result "
        '(counting from 1), such as "$1.arm". expect lists what a step\'s '
        'result must be for the next step to run, such as {"holding": '
        '"yes"}. It stops at the first step that fails, is refused, or whose '
        "result isn't the expected one, and returns every step's result and "
        "the last image a step returned. Use it for a sequence that needs no "
        "decision in between, at most "
        f"{routines.MAX_CHUNK_STEPS} steps.",
        schema(
            {
                "steps": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": routines.MAX_CHUNK_STEPS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {
                                "type": "string",
                                "description": "The tool's name.",
                            },
                            "args": {
                                "type": "object",
                                "description": "The tool's arguments.",
                                "additionalProperties": True,
                            },
                            "expect": {
                                "type": "object",
                                "description": "What the result must be: a value's path to the value, or a list of values it may be.",
                                "additionalProperties": True,
                            },
                            "note": {"type": "string"},
                        },
                        "required": ["tool"],
                        "additionalProperties": False,
                    },
                }
            },
            ["steps"],
        ),
    )
    async def do_steps(args: dict[str, Any]) -> dict[str, Any]:
        specs = {
            t.name: t.input_schema
            for t in every
            if t.name not in routines.NOT_IN_CHUNKS
        }
        handlers = {name: by_name[name].handler for name in specs}
        return await chat.do_steps(args, handlers, specs)

    every = [
        robot_state,
        workspace,
        survey,
        pick_and_place,
        pick_item,
        place_in,
        do_steps,
        look,
        find,
        see_robot,
        sensors,
        check_heights,
        surface,
        measure,
        heights,
        triangulate,
        preview,
        line_up,
        align,
        grasp,
        pick,
        servo_to,
        place,
        reach_point,
        move_gripper,
        move_gripper_to,
        move_joints,
        set_gripper,
        *contact_tools.chat_tools(chat, tool, schema, gripped),
        *both_arms.chat_tools(chat, tool, schema),
        *handling.chat_tools(chat, tool, schema),
        *vision_tools.chat_tools(chat, tool, schema),
        *realsim_tools.chat_tools(chat, tool, schema),
        set_lift,
        go_to_rest,
        save_pose,
        go_to_pose,
        navigate,
        move_base,
        face_point,
        see_map,
        watch_operator,
        remember,
        recall,
        forget,
        past_attempts,
        save_skill,
        list_skills,
        use_skill,
        run_skill,
    ]

    def station_steps() -> tuple[dict[str, Any], dict[str, Any]]:
        specs = routine_specs()
        return {name: by_name[name].handler for name in specs}, specs

    every += station_tools.make_tools(chat, chat.stations, station_steps)
    every += scripts.chat_tools(chat, tool, schema, station_steps, tool_label)
    by_name = {t.name: t for t in every}

    def routine_specs() -> dict[str, dict[str, Any]]:
        """The tools a routine may call, and each one's input schema."""
        return {
            t.name: t.input_schema
            for t in every
            if t.name not in routines.NOT_IN_ROUTINES
        }

    # Each call belongs to the turn it started in: once that is stopped, it
    # moves nothing, even when its planning ends after Stop. Its result also
    # goes to the conversation's transcript.
    return chat.transcript.wrap([_until_stop(tools, t) for t in every])


def _until_stop(robot: RobotTools, tool: Any) -> Any:
    handler = tool.handler

    async def run(args: Any) -> Any:
        with robot.bound():
            return await handler(args)

    return dataclasses.replace(tool, handler=run)


def build_tool_server(chat: AgentChat) -> Any:
    from claude_agent_sdk import create_sdk_mcp_server  # noqa: PLC0415

    return create_sdk_mcp_server("axol", tools=server_tools(chat))
