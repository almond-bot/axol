"""A task of several objects (agent/flow.py, agent/workspace.py): one
survey, picks and places from the kept positions, chunks of tool calls, and
memory kept while the task runs.

A desk world stands in for the robot's: a camera 1 m above a table sees
three coloured blocks and a blue bin with walls, and a wrist camera looks
straight down from above the left gripper. The fake session's jaws stop on
a block when they close over it, carry it, and let it fall where they open.
The colour segmenter finds things, as in the simulator; no model loads and
no request goes to a model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import flow
from almond_axol.agent import workspace as ws
from almond_axol.agent.chat import SYSTEM_PROMPT, AgentChat, server_tools
from almond_axol.agent.memory import AgentMemory
from almond_axol.agent.robot import STANDOFF_M, AgentError, RobotTools
from almond_axol.agent.grasp import axes_quat, quat_axes
from almond_axol.scene import clouds as live_clouds
from almond_axol.servo.control import ServoConfig
from almond_axol.servo.geometry import rodrigues
from almond_axol.servo.runner import ServoRunner
from almond_axol.servo.segmenter import ColourSegmenter
from almond_axol.servo.sources import CloudSource
from tests.test_agent import (
    _H,
    _K,
    _W,
    _chat,
    _Clock,
    _FakeClient,
    _FakeSession,
    _looking_down,
    _settle,
)

TABLE_Z = 0.2
AT = np.array([0.5, 0.2, TABLE_Z])
GRIP_M = 0.095
COLOURS = {
    "red": (215, 30, 30),
    "green": (30, 170, 40),
    "yellow": (230, 210, 30),
    "blue": (30, 60, 215),
}
# The tool calls and plain looks of the logged run on the robot, for three
# items (see the task-flow change's notes).
LOGGED_CALLS = 163


class _Desk:
    """The scene hub's part for the desk world (module docs). The scene
    frame is the room; ``T`` places it in the torso frame, so a lift or
    base move is a new ``T``. ``blocked``: the arm hides the desk from the
    overhead camera. ``overhead_off``: how far off (m) the overhead camera
    places everything, which the wrist camera doesn't."""

    def __init__(self, session: Any, origin: Any = (0.0, 0.0, 0.0)) -> None:
        self.session = session
        session.desk = self
        # Where the desk stands in the scene: the layout below, moved.
        origin = np.asarray(origin, np.float64)
        self.table_z = TABLE_Z + float(origin[2])
        self.at = AT + origin
        self.T = np.eye(4)
        self.epoch = 3
        self.seq = 0
        self.blocked = False
        self.overhead_off = np.zeros(2)
        self.blocks: dict[str, dict[str, Any]] = {}
        for colour, at in (
            ("red", (0.46, 0.14)),
            ("green", (0.56, 0.12)),
            ("yellow", (0.50, 0.24)),
        ):
            self.blocks[colour] = {
                "at": np.array(at) + origin[:2],
                "size": (0.02, 0.05),
                "h": 0.02,
                "where": "desk",
            }
        self.bin = {
            "at": np.array([0.58, 0.32]) + origin[:2],
            "outer": (0.12, 0.10),
            "wall": 0.006,
            "rim": 0.06,
        }
        self.plans: list[Any] = []

    # -- the scene hub ------------------------------------------------------

    def torso_from_scene(self) -> np.ndarray:
        return self.T

    def cloud_slots(self) -> list[str]:
        return ["overhead", "left_arm"]

    def obstacles(self) -> None:
        return None

    def tip_torso(self) -> np.ndarray:
        return np.asarray(self.session.tip["position"], np.float64)

    def tip_scene(self) -> np.ndarray:
        inv = np.linalg.inv(self.torso_from_scene())
        return inv[:3, :3] @ self.tip_torso() + inv[:3, 3]

    def latest_cloud(self, slot: str) -> bytes | None:
        self.seq += 1
        if slot == "overhead":
            camera, off = _looking_down(self.at, 1.0), self.overhead_off
        elif slot == "left_arm":
            camera, off = _looking_down(self.tip_scene(), 0.08), np.zeros(2)
        else:
            return None
        depth, rgb = self._render(
            camera, off, hidden=slot == "overhead" and self.blocked
        )
        import cv2

        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        return live_clouds.encode_cloud(
            self.epoch, self.seq, 0.0, slot, _K, camera, depth, jpeg.tobytes(),
            (_W * 2, _H * 2),
        )  # fmt: skip

    def _layers(self) -> list[tuple[float, np.ndarray, tuple[float, float], Any, Any]]:
        """What a camera looking down sees, highest first: each a height, a
        middle, a size, a colour (None: the table's grey) and a hole's size."""
        b = self.bin
        layers: list[Any] = [
            (self.table_z + b["rim"], b["at"], b["outer"], COLOURS["blue"],
             (b["outer"][0] - 2 * b["wall"], b["outer"][1] - 2 * b["wall"])),
        ]  # fmt: skip
        floor = self.table_z + 0.004
        for colour, block in self.blocks.items():
            if block["where"] not in ("desk", "bin"):
                continue
            base = floor if block["where"] == "bin" else self.table_z
            layers.append(
                (base + block["h"], block["at"], block["size"], COLOURS[colour], None)
            )
        layers.append((floor, b["at"], b["outer"], COLOURS["blue"], None))
        return sorted(layers, key=lambda layer: -layer[0])

    def _render(
        self, camera: np.ndarray, off: np.ndarray, *, hidden: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        cam = camera[:3, 3]
        if hidden:
            # The arm, 30 cm under the camera, over the whole view.
            depth = np.full((_H, _W), 0.3, np.float32)
            return depth, np.full((_H * 2, _W * 2, 3), 90, np.uint8)

        def hit(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            height = np.full(u.shape, self.table_z)
            colour = np.full((*u.shape, 3), 120, np.uint8)
            free = np.ones(u.shape, bool)
            for z, at, size, rgb, hole in self._layers():
                d = cam[2] - z
                x = cam[0] + (u - _K[2]) / _K[0] * d - off[0]
                y = cam[1] - (v - _K[3]) / _K[1] * d - off[1]
                on = (np.abs(x - at[0]) <= size[0] / 2) & (
                    np.abs(y - at[1]) <= size[1] / 2
                )
                if hole is not None:
                    on &= ~(
                        (np.abs(x - at[0]) < hole[0] / 2)
                        & (np.abs(y - at[1]) < hole[1] / 2)
                    )
                on &= free
                height[on] = z
                colour[on] = rgb
                free &= ~on
            return cam[2] - height, colour

        u, v = np.meshgrid(
            np.arange(_W, dtype=np.float64), np.arange(_H, dtype=np.float64)
        )
        depth, _ = hit(u, v)
        iu, iv = np.meshgrid(
            (np.arange(_W * 2) + 0.5) / 2 - 0.5, (np.arange(_H * 2) + 0.5) / 2 - 0.5
        )
        _, rgb = hit(iu, iv)
        return depth.astype(np.float32), rgb

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        best = origin + direction * (self.table_z - origin[2]) / direction[2]
        for z, at, size, _rgb, hole in self._layers():
            p = origin + direction * (z - origin[2]) / direction[2]
            on = abs(p[0] - at[0]) <= size[0] / 2 and abs(p[1] - at[1]) <= size[1] / 2
            if on and hole is not None:
                on = not (
                    abs(p[0] - at[0]) < hole[0] / 2 and abs(p[1] - at[1]) < hole[1] / 2
                )
            if on:
                best = p
                break
        return {
            "type": "pick",
            "hit": {"point": best.tolist(), "normal": [0.0, 0.0, 1.0]},
            "T_torso_scene": self.torso_from_scene()[:3, :4].reshape(-1).tolist(),
        }

    # -- what the jaws do ---------------------------------------------------

    def close(self) -> float:
        """The jaws close: on the block under them, or all the way."""
        tip = self.tip_scene()
        for block in self.blocks.values():
            if block["where"] != "desk":
                continue
            near = float(np.linalg.norm(tip[:2] - block["at"])) <= 0.008
            if near and tip[2] <= self.table_z + block["h"] + 0.01:
                block["where"] = "held"
                # As wide as this coarse picture shows the block (1.3 cm of
                # its 2), or the grip would look like one on a corner.
                return 0.0145 / GRIP_M
        return 0.0

    def open(self) -> None:
        """The jaws open: a held block falls where it is."""
        tip = self.tip_scene()
        b = self.bin
        for block in self.blocks.values():
            if block["where"] != "held":
                continue
            inside = (
                abs(tip[0] - b["at"][0]) < b["outer"][0] / 2 - b["wall"]
                and abs(tip[1] - b["at"][1]) < b["outer"][1] / 2 - b["wall"]
            )
            block["where"] = "bin" if inside else "desk"
            block["at"] = tip[:2].copy()

    def where(self) -> dict[str, str]:
        return {colour: block["where"] for colour, block in self.blocks.items()}


class _DeskSession(_FakeSession):
    """The fake session with jaws that feel the desk world's blocks, a tip
    that keeps the pose a plan gave it, and joints that are the tip's place
    (so a joint pose brings the gripper back)."""

    def __init__(self) -> None:
        super().__init__()
        self.desk: _Desk | None = None
        self.tip = {"position": [0.0, 0.2, 0.45], "quaternion": [0.0, 0.0, 0.0, 1.0]}
        self.measured = [1.0, 1.0]
        self.grip_now = [1.0, 1.0]
        self.calls: list[str] = []
        self.joint_moves: list[list[float]] = []
        self.refuse_joints = False
        self._quat: list[float] = [0.0, 0.0, 0.0, 1.0]

    def state(self) -> dict[str, Any]:
        st = super().state()
        st["grip"] = list(self.grip_now)
        return st

    def plan_arms(self, targets: Any, grips: Any, obstacles: Any = None) -> Any:
        ((_arm, (_position, quaternion)),) = targets.items()
        self._quat = list(quaternion)
        assert self.desk is not None
        self.desk.plans.append(obstacles)
        if grips:
            for arm, value in grips.items():
                self._set(arm, value)
        return super().plan_arms(targets, grips, obstacles)

    def execute(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        out = super().execute(plan_id, speed=speed)
        self.tip = {"position": self._pending[1], "quaternion": self._quat}
        self.calls.append("move")
        return out

    def _set(self, arm: str, opening: float) -> None:
        i = 0 if arm == "left" else 1
        assert self.desk is not None
        if i == 0 and opening <= 0.05 < self.grip_now[0]:
            self.measured[0] = self.desk.close()
        elif i == 0 and opening > 0.05:
            self.desk.open()
            self.measured[0] = opening
        else:
            self.measured[i] = opening
        self.grip_now[i] = opening

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        self._set(arm, opening)
        return super().set_grip(arm, opening)

    def measured_grip(self) -> tuple[float, float]:
        return self.measured[0], self.measured[1]

    def current_q(self) -> np.ndarray:
        q = np.zeros(14)
        q[:3] = self.tip["position"]
        return q

    def go_to_joints(self, goal: Any, *, obstacles: Any = None) -> dict[str, Any]:
        from almond_axol.jog.session import JogError

        if self.refuse_joints:
            raise JogError("The arms can't go there joint for joint.")
        self.joint_moves.append([float(v) for v in goal[:3]])
        self.tip = {"position": [float(v) for v in goal[:3]], "quaternion": self._quat}
        self._id += 1
        self._last = {"id": self._id, "status": "done"}
        self.calls.append("pose")
        return {"id": self._id, "reached": True}

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        self.calls.append("rest")
        self.tip = {"position": [0.0, 0.2, 0.45], "quaternion": self._quat}
        return super().go_to_rest(obstacles=obstacles)


class _DeskArm:
    """The fake session's gripper, driven by the servo: it goes where the
    velocity it was last given takes it, by ``clock``."""

    def __init__(self, session: Any, arm: str, clock: Any) -> None:
        self.session, self.arm, self.clock = session, arm, clock
        self._twist = np.zeros(3), np.zeros(3)
        self._at = clock()

    def tip(self) -> Any:
        now = self.clock()
        dt, self._at = now - self._at, now
        tip = self.session.tip
        linear, angular = self._twist
        p = np.asarray(tip["position"], np.float64) + linear * dt
        R = np.column_stack(quat_axes(tip["quaternion"]))
        turn = float(np.linalg.norm(angular)) * dt
        if turn > 1e-9:
            R = rodrigues(angular / np.linalg.norm(angular), turn) @ R
        q = axes_quat(*R.T) if turn > 1e-9 else list(tip["quaternion"])
        self.session.tip = {"position": [float(v) for v in p], "quaternion": q}
        return p, R

    def drive(self, linear: np.ndarray, angular: np.ndarray) -> None:
        self._twist = np.asarray(linear), np.asarray(angular)

    def release(self) -> None:
        self._twist = np.zeros(3), np.zeros(3)

    halt = release


class _Frames:
    """A camera's frames, :data:`FPS` a second by ``clock``."""

    FPS = 8.0

    def __init__(self, scene: Any, slot: str, clock: Any) -> None:
        self._source, self._clock = CloudSource(scene, slot), clock
        self._last: Any = None
        self._at = -1.0

    def latest(self) -> Any:
        if self._clock() - self._at >= 1.0 / self.FPS:
            self._at, self._last = self._clock(), self._source.latest()
        return self._last


def _runner(clock: Any, factory: Any = ColourSegmenter) -> ServoRunner:
    """The servo runner on ``clock``, for the fake session (:func:`_world`
    gives it the scene)."""
    runner = ServoRunner(
        None,
        factory=factory,
        mode="inline",
        clock=clock,
        sleep=clock.sleep,
        arm_factory=lambda session, arm: _DeskArm(session, arm, clock),
        source_factory=lambda slot: _Frames(runner.scene, slot, clock),
    )
    return runner


# On a busy machine the simulated arm gets fewer ticks and the camera fewer
# frames: longer before either counts as stalled, lost or slow.
PATIENT = ServoConfig(timeout_s=120.0, stall_s=20.0, lost_s=5.0, lost_max_s=20.0)


@pytest.fixture
def finder() -> Any:
    runner = _runner(_Clock())
    yield runner
    runner.close()


def _world(finder: Any) -> tuple[RobotTools, _DeskSession, _Desk]:
    session = _DeskSession()
    desk = _Desk(session)
    finder.scene = desk
    clock = _Clock()
    tools = RobotTools(
        lambda: session, desk, clock=clock, sleep=clock.sleep, grip_s=0.0, servo=finder
    )
    return tools, session, desk


THINGS = [
    {"name": "red block", "words": "red block"},
    {"name": "green block", "words": "green block"},
    {"name": "yellow block", "words": "yellow block"},
    {"name": "bin", "words": "blue bin", "container": True},
]


def _surveyed(tools: RobotTools, tmp_path: Path) -> ws.Workspace:
    space = ws.Workspace(tmp_path / "workspace.json")
    tools.keep_out = lambda: flow.keep_out(tools, space)
    flow.survey(tools, space, THINGS, stamp=ws.stamp(tools))
    return space


def _json(reply: dict[str, Any]) -> dict[str, Any]:
    text = next(c["text"] for c in reply["content"] if c["type"] == "text")
    return json.loads(text)


def _tools_of(chat: AgentChat) -> dict[str, Any]:
    return {t.name: t for t in server_tools(chat)}


# -- survey ------------------------------------------------------------------------


def test_a_survey_keeps_the_items_and_the_container(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = ws.Workspace(tmp_path / "workspace.json")
    stamp = ws.stamp(tools, (1.0, 2.0, 0.5))
    jpeg, out = flow.survey(tools, space, THINGS, stamp=stamp, task="tidy the desk")
    assert jpeg[:2] == b"\xff\xd8"
    assert [row["name"] for row in out["items"]] == [t["name"] for t in THINGS]
    assert "not_found" not in out and space.task == "tidy the desk"
    red = space.get("red block")
    # Where it is, in the torso frame and in the scene's, and its size.
    assert red.torso == pytest.approx([0.46, 0.14, TABLE_Z + 0.02], abs=0.006)
    assert red.scene == pytest.approx(red.torso)
    assert (red.width, red.length) == pytest.approx((0.02, 0.05), abs=0.008)
    assert red.height == pytest.approx(0.02, abs=0.005)
    # The grasp line: two points across its narrow side (x), through its top.
    a, b = (np.asarray(p) for p in red.grasp)
    assert abs((b - a)[0]) == pytest.approx(red.width, abs=1e-6)
    assert abs((b - a)[1]) < 0.004
    assert ((a + b) / 2).tolist() == pytest.approx(red.scene, abs=1e-6)
    # Who saw it, when, on which setup, and that it is on the desk.
    assert red.camera == "overhead" and red.seen > 0 and red.epoch == desk.epoch
    assert red.status == ws.ON_DESK and red.arm == "left"
    assert red.setup == stamp and stamp["base"] == [1.0, 2.0, 0.5]
    # The container: its opening's middle at the rim, its inner size, its rim.
    box = space.get("bin")
    assert box.is_container and box.grasp is None
    assert box.torso == pytest.approx([0.58, 0.32, TABLE_Z + 0.06], abs=0.008)
    assert sorted((box.width, box.length)) == pytest.approx([0.09, 0.11], abs=0.012)
    assert box.height == pytest.approx(0.06, abs=0.006)
    row = out["items"][-1]
    assert row["kind"] == "container" and row["rim_cm"] == pytest.approx(6.0, abs=0.6)
    assert row["deep_cm"] == pytest.approx(5.6, abs=0.8)
    # The same list comes back from the workspace, without a look.
    listed = flow.listing(tools, space, stamp)
    assert [r["status"] for r in listed["items"]] == [ws.ON_DESK] * 4
    assert listed["items"][0]["at_cm"] == pytest.approx([46.0, 14.0, 22.0], abs=0.6)
    # The image it returns is the one later pixels refer to.
    assert tools.last_look("overhead").shown == (out["width"], out["height"])
    # With the arms at rest nothing hides the desk. An arm out over it does.
    assert "note" not in out
    session.tip = {"position": [0.5, 0.2, 0.5], "quaternion": [0.0, 0.0, 0.0, 1.0]}
    _, out = flow.survey(tools, space, THINGS[:1])
    assert "Both grippers are over the desk" in out["note"]


def test_a_survey_takes_pixels_counts_and_says_what_it_missed(
    finder: Any, tmp_path: Path
) -> None:
    tools, _session, desk = _world(finder)
    # Three blocks of one colour.
    for name in ("green", "yellow"):
        desk.blocks[name]["where"] = "gone"
    desk.blocks["red 2"] = {**desk.blocks["red"], "at": np.array([0.56, 0.12])}
    desk.blocks["red 3"] = {**desk.blocks["red"], "at": np.array([0.50, 0.24])}
    COLOURS["red 2"] = COLOURS["red 3"] = COLOURS["red"]
    space = ws.Workspace(tmp_path / "workspace.json")
    try:
        _, out = flow.survey(tools, space, [{"words": "red block", "count": 3}])
        assert [r["name"] for r in out["items"]] == [
            "red block 1",
            "red block 2",
            "red block 3",
        ]
        found = sorted(tuple(np.round(i.torso[:2], 2)) for i in space.items())
        assert found == [(0.46, 0.14), (0.5, 0.24), (0.56, 0.12)]
        # A pixel on one, the agent's own finger points on another, and
        # words that find nothing.
        look = tools.last_look("overhead")
        on = tools.project(look, np.array([0.56, 0.12, TABLE_Z + 0.02]))
        f1 = tools.project(look, np.array([0.49, 0.24, TABLE_Z + 0.02]))
        f2 = tools.project(look, np.array([0.51, 0.24, TABLE_Z + 0.02]))
        _, out = flow.survey(
            tools,
            space,
            [
                {"name": "far one", "x": on[0], "y": on[1]},
                {"name": "mine", "fingers": [*f1, *f2]},
                {"words": "pink cup"},
                {"name": "bin", "box": [0, 0, 20, 20], "container": True},
            ],
            fresh=True,
        )
        assert [r["name"] for r in out["items"]] == ["far one", "mine"]
        assert [m["thing"] for m in out["not_found"]] == ["pink cup", "bin"]
        mine = space.get("mine")
        assert mine.grasp_by == "agent"
        assert mine.torso == pytest.approx([0.50, 0.24, TABLE_Z + 0.02], abs=0.006)
        assert mine.width == pytest.approx(0.02, abs=0.003)
        with pytest.raises(AgentError, match="Items: far one, mine"):
            space.get("screw")
    finally:
        del COLOURS["red 2"], COLOURS["red 3"]


# -- picks from kept positions --------------------------------------------------------


def test_an_item_is_picked_with_the_arm_away_from_rest_and_the_camera_blocked(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    # The arm is out over the desk and hides it from the head camera.
    session.tip = {"position": [0.5, 0.3, 0.4], "quaternion": [0.0, 0.0, 0.0, 1.0]}
    desk.blocked = True
    with pytest.raises(AgentError):
        tools.find("overhead", text="green block")
    jpeg, out = flow.pick_item(tools, space, "green block")
    assert out["ok"] is True and out["stage"] == "lifted", out
    assert out["holding"] == "yes" and out["arm"] == "left"
    assert out["jaws_stopped_cm"] == pytest.approx(1.45, abs=0.1)
    assert out["centred"]["centred"] is True
    assert jpeg is not None and "guides" in out
    assert desk.where()["green"] == "held"
    assert space.get("green block").status == ws.HELD
    # It never went to rest, and ended at a carry height over everything
    # kept: above the bin's rim, with room for what it holds.
    assert "rest" not in session.calls
    assert session.tip["position"][2] > TABLE_Z + 0.06 + flow.CARRY_CLEAR_M
    # The first move went to 10 cm above the item, from where the arm was.
    assert session.moves[0][1][:2] == pytest.approx([0.56, 0.12], abs=0.006)
    assert session.moves[0][1][2] > TABLE_Z + 0.02 + STANDOFF_M - 0.03
    # A second pick with a full gripper is refused before anything moves.
    moved = len(session.moves)
    _, again = flow.pick_item(tools, space, "red block")
    assert again["ok"] is False and again["stage"] == "line up"
    assert "still holds green block" in again["stopped"] and len(session.moves) == moved


def test_the_wrist_camera_centres_a_pick_and_refines_the_kept_position(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    # The overhead camera places everything 2.5 cm off.
    desk.overhead_off = np.array([0.025, -0.01])
    space = _surveyed(tools, tmp_path)
    kept = np.asarray(space.get("red block").torso)
    assert kept[:2] == pytest.approx([0.485, 0.13], abs=0.006)
    _, out = flow.pick_item(tools, space, "red block")
    assert out["ok"] is True and out["holding"] == "yes", out
    centred = out["centred"]
    # The servo took it there, with no planned move in between.
    assert centred["centred"] is True and centred["moves"] == 0
    assert centred["servo"]["result"] == "done"
    assert centred["moved_cm"][:2] == pytest.approx([-2.5, 1.0], abs=0.5)
    assert desk.where()["red"] == "held"
    # What the wrist camera measured is the item's position now.
    red = space.get("red block")
    assert red.refined and red.camera == "left_arm"
    assert red.torso[:2] == pytest.approx([0.46, 0.14], abs=0.004)


def test_a_pick_stops_lined_up_when_the_wrist_camera_does_not_show_the_item(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    # Someone took the block away after the survey.
    desk.blocks["yellow"]["where"] = "gone"
    jpeg, out = flow.pick_item(tools, space, "yellow block")
    assert out["ok"] is False and out["stage"] == "centre", out
    assert "doesn't show" in out["stopped"] and "survey again" in out["next"]
    assert jpeg is not None
    # It stopped 10 cm above, open: it never went in or closed.
    assert len(session.moves) == 1 and session.grips == []
    assert space.get("yellow block").status == ws.ON_DESK
    # The agent can still finish by hand: the gripper is lined up.
    assert "left" in tools._lined  # noqa: SLF001


def test_kept_positions_follow_a_lift_and_base_move(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    # The lift comes down 5 cm and the base backs off 4 cm: the desk is
    # higher and further in the torso frame, and the head camera is blocked.
    T = np.eye(4)
    T[:3, 3] = (0.04, 0.0, 0.05)
    desk.T = T
    desk.blocked = True
    now = flow.listing(tools, space)["items"][0]["at_cm"]
    assert now == pytest.approx([50.0, 14.0, 27.0], abs=0.6)
    _, out = flow.pick_item(tools, space, "red block")
    assert out["ok"] is True, out
    assert desk.where()["red"] == "held"
    # A scene that started over makes every kept position a hint.
    desk.epoch += 1
    _, out = flow.pick_item(tools, space, "green block")
    assert out["ok"] is False and "started over" in out["stopped"]
    assert "started over" in flow.listing(tools, space)["note"]


# -- the bin -----------------------------------------------------------------------------


def _fingers_over_bin(desk: _Desk, session: _DeskSession) -> bool:
    b, tip = desk.bin, desk.tip_scene()
    return bool(
        abs(tip[0] - b["at"][0]) < b["outer"][0] / 2 + 0.03
        and abs(tip[1] - b["at"][1]) < b["outer"][1] / 2 + 0.03
    )


def test_place_in_drops_above_the_rim_keeps_the_pose_and_reuses_it(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    memory = AgentMemory(tmp_path / "memory")
    stamp = ws.stamp(tools)
    rim = TABLE_Z + desk.bin["rim"]
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    session.moves.clear()
    jpeg, out = flow.place_in(tools, space, "bin", memory=memory, stamp=stamp)
    assert out["ok"] is True and out["stage"] == "placed", out
    assert out["item"] == "red block" and out["went_by"] == "kept position"
    assert jpeg is not None and "right after it let go" in out["wrist_camera"]
    assert desk.where()["red"] == "bin"
    assert space.get("red block").status == "placed in bin"
    # Over the opening it came down, let go and went straight back up, and
    # the gripper never went below the rim.
    over = [m[1] for m in session.moves if abs(m[1][0] - 0.58) < 0.01]
    assert len(over) == 3 and over[0][2] == pytest.approx(over[2][2], abs=2e-3)
    assert over[1][:2] == pytest.approx([0.58, 0.32], abs=0.008)
    assert rim + flow.DROP_CLEAR_M < over[1][2] < over[0][2]
    assert all(m[1][2] > rim for m in session.moves)
    # The pose above the opening is kept, stamped with the setup.
    name = space.get("bin").drop["pose"]
    pose = memory.pose(name)
    assert name == "above bin" and "above bin" in out["saved_pose"]
    assert pose["setup"] == stamp and pose["for"]["container"] == "bin"
    assert pose["arms"]["left"][:3] == pytest.approx(over[0], abs=1e-4)

    # The next place goes there by the saved pose.
    assert flow.pick_item(tools, space, "green block")[1]["ok"]
    _, out = flow.place_in(tools, space, "bin", memory=memory, stamp=stamp)
    assert out["ok"] is True and out["went_by"] == "saved pose above bin", out
    assert session.joint_moves[-1] == pytest.approx(over[0], abs=1e-4)
    assert desk.where()["green"] == "bin"

    # A refused pose falls back to the position, and says so.
    assert flow.pick_item(tools, space, "yellow block")[1]["ok"]
    session.refuse_joints = True
    _, out = flow.place_in(tools, space, "bin", memory=memory, stamp=stamp)
    assert out["ok"] is True and out["went_by"] == "kept position", out
    assert out["saved_pose"].startswith("Refused:")
    assert desk.where() == {"red": "bin", "green": "bin", "yellow": "bin"}
    assert "rest" not in session.calls


def test_the_way_down_over_an_opening_just_measured_is_quick(
    finder: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the robot each drop came down 7 cm over the box at the speed of
    the last centimetres of a pick: 4.5 s of a 15 s place."""
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    speeds: list[Any] = []
    move_to = tools.move_to

    def watched(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("touch"):
            speeds.append(kwargs.get("tip_speed"))
        return move_to(*args, **kwargs)

    monkeypatch.setattr(tools, "move_to", watched)
    monkeypatch.setattr(tools, "_on_hardware", lambda: True)
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is True and out["rim_by"] == "left_arm camera", out
    assert speeds == [flow.DROP_TIP_M_S]


def test_a_pose_from_another_setup_is_a_hint_and_is_not_followed(
    finder: Any, tmp_path: Path
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    memory = AgentMemory(tmp_path / "memory")
    here = ws.stamp(tools, (1.0, 2.0, 0.0))
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    assert flow.place_in(tools, space, "bin", memory=memory, stamp=here)[1]["ok"]
    # The base has moved 20 cm since: the joint pose no longer ends over the bin.
    moved = ws.stamp(tools, (1.2, 2.0, 0.0))
    assert ws.differs(here, moved) == "the base has moved since"
    assert ws.differs(here, here) is None
    assert "another robot setup" in ws.differs({"setup": "v1/other"}, here)
    assert "no record" in ws.differs(None, here)
    assert flow.pick_item(tools, space, "green block")[1]["ok"]
    joints = len(session.joint_moves)
    _, out = flow.place_in(tools, space, "bin", memory=memory, stamp=moved)
    assert out["ok"] is True and out["went_by"] == "kept position"
    assert "the base has moved since" in out["saved_pose"]
    assert len(session.joint_moves) == joints


def test_the_container_is_kept_out_of_every_plan(finder: Any, tmp_path: Path) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    walls = flow.keep_out(tools, space)
    b = desk.bin
    # The walls stand round the opening, from the desk to the rim.
    assert walls[:, 2].min() == pytest.approx(TABLE_Z, abs=0.012)
    assert walls[:, 2].max() == pytest.approx(TABLE_Z + b["rim"], abs=0.008)
    off = np.abs(walls[:, :2] - b["at"])
    on_wall = (np.abs(off[:, 0] - b["outer"][0] / 2) < 0.012) | (
        np.abs(off[:, 1] - b["outer"][1] / 2) < 0.012
    )
    assert on_wall.all()
    # The scene shows nothing here, so each plan gets the walls to keep
    # clear of.
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    assert desk.plans and all(len(o.points) == len(walls) for o in desk.plans)
    assert flow.place_in(tools, space, "bin")[1]["ok"]
    # Measured again from above it, the walls are as good as the same.
    assert all(abs(len(o.points) - len(walls)) < 0.1 * len(walls) for o in desk.plans)
    # A scene that shows the walls itself adds nothing twice.
    from almond_axol.kinematics.arm_ik import Obstacles

    seen = Obstacles(walls)
    assert tools._with_keep_out(seen) is seen  # noqa: SLF001
    part = Obstacles(walls[: len(walls) // 2])
    merged = tools._with_keep_out(part)  # noqa: SLF001
    assert len(part.points) < len(merged.points) <= len(walls)
    far, _ = merged.tree.query(walls)
    assert far.max() <= 0.02


def test_place_in_stops_with_the_object_held_when_it_touches_or_holds_nothing(
    finder: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    real = tools.move_to

    def touching(arm: str, position: Any, quaternion: Any, **kw: Any) -> Any:
        out = real(arm, position, quaternion, **kw)
        if kw.get("touch"):
            out["touched"] = True
        return out

    monkeypatch.setattr(tools, "move_to", touching)
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is False and out["stage"] == "lower" and out["touched"] is True
    assert "still holds" in out["next"]
    assert desk.where()["red"] == "held" and space.get("red block").status == ws.HELD
    monkeypatch.setattr(tools, "move_to", real)
    # Not a container, and a gripper whose jaws closed all the way.
    _, out = flow.place_in(tools, space, "green block", arm="left")
    assert out["ok"] is False and "isn't a container" in out["stopped"]
    from almond_axol.agent import robot as agent_robot

    agent_robot._record_closed("left", 0.0)  # noqa: SLF001
    session.measured[0] = 0.0
    moves = len(session.moves)
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is False and "holds nothing" in out["stopped"]
    assert len(session.moves) == moves
    assert space.get("red block").status == ws.MISSING


# -- through the chat's tools -------------------------------------------------------


def _desk_chat(
    finder: Any, tmp_path: Path, **kw: Any
) -> tuple[AgentChat, _DeskSession, _Desk]:
    tools, session, desk = _world(finder)
    return _chat(tmp_path, tools, **kw), session, desk


def test_three_items_go_in_the_bin_in_a_few_calls_without_going_to_rest(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    calls: list[tuple[str, dict[str, Any]]] = [
        ("robot_state", {}),
        ("look", {"camera": "overhead"}),
        ("survey", {"things": THINGS, "fresh": True}),
        ("pick_and_place", {"item": "red block", "container": "bin"}),
        ("pick_and_place", {"item": "green block", "container": "bin"}),
        ("pick_and_place", {"item": "yellow block", "container": "bin"}),
        ("go_to_rest", {}),
    ]
    replies = []
    for name, args in calls:
        replies.append(asyncio.run(by_name[name].handler(args)))
        assert not replies[-1].get("is_error"), (name, replies[-1])
    assert desk.where() == {"red": "bin", "green": "bin", "yellow": "bin"}
    # One call per item, each with its stage, its checks and a wrist image.
    for reply in replies[3:6]:
        out = _json(reply)
        assert out["ok"] is True and out["stage"] == "placed"
        assert out["pick"]["holding"] == "yes" and out["place"]["ok"] is True
        assert reply["content"][0]["type"] == "image"
    # The arms rested once, at the end.
    assert session.calls.count("rest") == 1 and session.calls[-1] == "rest"
    # Far fewer calls than the logged run needed for three items.
    assert len(calls) <= 10 and len(calls) * 10 < LOGGED_CALLS
    # The second and third places went by the pose the first one kept.
    assert _json(replies[3])["place"]["went_by"] == "kept position"
    assert _json(replies[4])["place"]["went_by"] == "saved pose above bin"
    assert _json(replies[5])["place"]["went_by"] == "saved pose above bin"
    listed = _json(asyncio.run(by_name["workspace"].handler({})))
    assert [i["status"] for i in listed["items"][:3]] == ["placed in bin"] * 3
    assert _json(asyncio.run(by_name["robot_state"].handler({})))["workspace"][0] == (
        "red block: placed in bin"
    )


class _SimDesk(_Desk):
    """The desk world in front of the sim robot: the torso's pose and the
    gripper's place are the simulated robot's, and its jaws stop on a block
    as the fake session's do."""

    def __init__(self, robot: Any, at_torso: tuple[float, float, float]) -> None:
        self.robot = robot
        T0 = robot.torso.torso_from_scene()
        super().__init__(robot.session, (np.linalg.inv(T0) @ [*at_torso, 1.0])[:3])
        self.closed = False
        self.stop = 0.0
        self.rests = 0
        robot.session.measured_grip = self.measured
        rest = robot.session.go_to_rest

        def go_to_rest(**kw: Any) -> Any:
            self.rests += 1
            return rest(**kw)

        robot.session.go_to_rest = go_to_rest

    def torso_from_scene(self) -> np.ndarray:
        return self.robot.torso.torso_from_scene()

    def tip_torso(self) -> np.ndarray:
        return self.robot.tip("left")

    def measured(self) -> tuple[float, float]:
        grip = self.session.state()["grip"]
        if grip[0] <= 0.05 and not self.closed:
            self.closed, self.stop = True, self.close()
        elif grip[0] > 0.05 and self.closed:
            self.closed = False
            self.open()
        return (self.stop if self.closed else grip[0], grip[1])


def test_three_items_go_in_the_bin_on_the_sim_robot(
    finder: Any, tmp_path: Path
) -> None:
    """The same task with the real planner and a real Teleop session on the
    sim backend: every move is planned round the kept container's walls and
    run under its guard."""
    import threading

    from tests.test_agent import _SimRobot

    robot = _SimRobot()
    lowest: list[float] = []
    done = threading.Event()
    try:
        desk = _SimDesk(robot, (-0.08, 0.0, 0.2))
        # The robot's own clock and jog: the servo steers the sim arm.
        servo = ServoRunner(
            desk, factory=ColourSegmenter, mode="inline", config=PATIENT
        )
        tools = RobotTools(lambda: robot.session, desk, grip_s=0.3, servo=servo)
        chat = _chat(tmp_path, tools)
        by_name = _tools_of(chat)
        b = desk.bin
        rim = desk.table_z + b["rim"]

        def watch() -> None:
            # The gripper's height whenever it is over the bin.
            while not done.is_set():
                tip = desk.tip_scene()
                if (
                    abs(tip[0] - b["at"][0]) < b["outer"][0] / 2 + 0.01
                    and abs(tip[1] - b["at"][1]) < b["outer"][1] / 2 + 0.01
                ):
                    lowest.append(float(tip[2]))
                done.wait(0.02)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        calls: list[tuple[str, dict[str, Any]]] = [
            ("survey", {"things": THINGS, "fresh": True}),
            ("pick_and_place", {"item": "red block", "container": "bin"}),
            ("pick_and_place", {"item": "green block", "container": "bin"}),
            ("pick_and_place", {"item": "yellow block", "container": "bin"}),
        ]
        for name, args in calls:
            reply = asyncio.run(by_name[name].handler(args))
            assert not reply.get("is_error"), (name, reply["content"][-1])
        assert desk.where() == {"red": "bin", "green": "bin", "yellow": "bin"}
        # No rest between the items, and the walls were in every plan.
        assert desk.rests == 0
        walls = flow.keep_out(tools, chat.workspace)
        assert len(tools._obstacles().points) == len(walls)  # noqa: SLF001
        assert not reply.get("is_error")
        out = _json(reply)
        assert out["place"]["went_by"] == "saved pose above bin"
        # Over the bin the gripper stayed above the rim, with room to spare.
        assert lowest and min(lowest) > rim + flow.DROP_CLEAR_M
        assert not asyncio.run(by_name["go_to_rest"].handler({})).get("is_error")
        assert desk.rests == 1
    finally:
        done.set()
        robot.close()


def test_the_single_tools_take_an_item_and_keep_the_statuses(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    asyncio.run(by_name["survey"].handler({"things": THINGS}))
    # line_up by name returns the wrist image, its marks and its guides.
    reply = asyncio.run(by_name["line_up"].handler({"item": "red block"}))
    lined = _json(reply)
    assert reply["content"][0]["type"] == "image" and lined["item"] == "red block"
    assert lined["marks"] is not None and "guides" in lined
    # grasp finishes it, and the workspace follows the jaws.
    held = _json(asyncio.run(by_name["grasp"].handler({"arm": "left"})))
    assert held["holding"] == "yes" and held["workspace"] == "red block: held"
    # reach_point and place by name need no camera or pixel.
    reply = asyncio.run(by_name["reach_point"].handler({"item": "bin", "arm": "left"}))
    assert not reply.get("is_error") and reply["content"][0]["type"] == "image"
    assert session.tip["position"][:2] == pytest.approx([0.58, 0.32], abs=0.008)
    reply = asyncio.run(by_name["place"].handler({"item": "bin", "arm": "left"}))
    assert _json(reply)["stage"] == "placed" and desk.where()["red"] == "bin"
    # A pick by name is pick_item; opening by hand outside the bin puts the
    # item back on the desk where the gripper is.
    reply = asyncio.run(by_name["pick"].handler({"item": "green block"}))
    assert _json(reply)["stage"] == "lifted"
    reply = asyncio.run(by_name["set_gripper"].handler({"arm": "left", "opening": 1}))
    assert _json(reply)["workspace"] == "green block: on desk"
    assert reply["content"][0]["type"] == "image"
    # Neither a camera nor an item is refused in words.
    reply = asyncio.run(by_name["pick"].handler({"object": "red block"}))
    assert reply["is_error"] and "surveyed item's name" in reply["content"][0]["text"]


def test_do_steps_runs_a_chunk_and_stops_at_a_failed_expect(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    asyncio.run(by_name["survey"].handler({"things": THINGS}))
    # A whole pick and place as one chunk: the place takes the pick's arm.
    reply = asyncio.run(
        by_name["do_steps"].handler(
            {
                "steps": [
                    {
                        "tool": "pick_item",
                        "args": {"item": "red block"},
                        "expect": {"holding": True},
                    },
                    {"tool": "place_in", "args": {"container": "bin", "arm": "$1.arm"}},
                    {"tool": "save_pose", "args": {"name": "over the bin"}},
                ]
            }
        )
    )
    out = _json(reply)
    assert out["finished"] is True and [r["tool"] for r in out["ran"]] == [
        "pick_item",
        "place_in",
        "save_pose",
    ]
    assert out["ran"][1]["result"]["stage"] == "placed"
    assert reply["content"][0]["type"] == "image" and desk.where()["red"] == "bin"
    # Each step shows on the page as its own line.
    lines = [i for i in chat._items if i.get("chunk")]  # noqa: SLF001
    assert [i["label"].split(":")[0] for i in lines] == [
        "Step 1 of 3",
        "Step 2 of 3",
        "Step 3 of 3",
    ]
    # A result that isn't the expected one ends the chunk there: the later
    # steps don't run, and what ran comes back.
    desk.blocks["green"]["where"] = "gone"
    moves = len(session.moves)
    reply = asyncio.run(
        by_name["do_steps"].handler(
            {
                "steps": [
                    {"tool": "set_gripper", "args": {"arm": "left", "opening": 0}},
                    {
                        "tool": "move_gripper",
                        "args": {"arm": "left", "dz_cm": 3},
                        "expect": {"touched": True},
                    },
                    {"tool": "move_gripper", "args": {"arm": "left", "dz_cm": 20}},
                ]
            }
        )
    )
    out = _json(reply)
    assert reply["is_error"] and out["finished"] is False and out["stopped_at"] == 2
    assert "touched" in out["why"] and len(out["ran"]) == 2
    assert "1 steps after it didn't run" in out["next"]
    assert len(session.moves) == moves + 1
    # A step that is refused ends it too, with the tool's own words.
    reply = asyncio.run(
        by_name["do_steps"].handler(
            {
                "steps": [
                    {"tool": "pick_item", "args": {"item": "green block"}},
                    {"tool": "place_in", "args": {"container": "bin"}},
                ]
            }
        )
    )
    out = _json(reply)
    assert reply["is_error"] and out["stopped_at"] == 1 and len(out["ran"]) == 1
    assert desk.where()["green"] == "gone"
    # What a chunk may not hold is refused before anything runs.
    for steps, why in (
        ([{"tool": "do_steps", "args": {"steps": []}}], "can't call do_steps"),
        ([{"tool": "fly", "args": {}}], "no tool called fly"),
        ([{"tool": "set_lift", "args": {}}], "needs percent"),
        ([{"tool": "look", "args": {"camera": "overhead"}}] * 13, "at most 12"),
    ):
        reply = asyncio.run(by_name["do_steps"].handler({"steps": steps}))
        assert reply["is_error"] and why in reply["content"][0]["text"]


# -- memory while the task runs ---------------------------------------------------------


def test_a_message_starts_with_the_memory_that_matches_it(
    finder: Any, tmp_path: Path
) -> None:
    from claude_agent_sdk import AssistantMessage, TextBlock

    clients: list[_FakeClient] = []

    async def factory(options: Any) -> _FakeClient:
        done = AssistantMessage(content=[TextBlock("ok")], model="m")
        clients.append(_FakeClient(chat, [[done], [done]]))
        return clients[-1]

    chat, session, desk = _desk_chat(finder, tmp_path, client_factory=factory)
    now = chat.setup_now()
    assert now["setup"].startswith("v") and "base" not in now
    memory = chat.memory
    memory.remember("resistor", "Centre the fingers within 0.2 cm.", setup=now)
    memory.remember(
        "white box", "Its middle was near x 51 y 18.", setup={"setup": "v1/x"}
    )
    memory.remember("glasses", "Close across the folded arms.", setup=now)
    memory.remember("white box", "Keep the lid off.", author="operator")
    memory.save_pose("above white box", {**session_pose(session), "setup": now})
    memory.save_pose("over the shelf", {**session_pose(session), "setup": now})
    memory.save_skill("put resistors in a box", "Move resistors into a box.", "- steps")

    async def main() -> None:
        await chat.send("pick up the resistors and put them in the white box")
        await _settle(chat)
        await chat.send("hello")
        await _settle(chat)

    asyncio.run(main())
    first, second = clients[0].queries
    assert first.startswith("pick up the resistors and put them in the white box\n\n")
    assert "Memory that matches this task" in first
    # The notes about the task's things, and none about anything else.
    assert "[resistor] Centre the fingers within 0.2 cm. (note 1)\n" in first
    assert "glasses" not in first and "over the shelf" not in first
    # An entry from another setup is marked, the operator's is not.
    assert (
        "Its middle was near x 51 y 18. (note 2) (a hint to verify: it was "
        "learned on another robot setup)" in first
    )
    assert "Keep the lid off. (from the operator) (note 4)\n" in first
    assert "- above white box\n" in first
    assert "- put resistors in a box: Move resistors into a box. (draft)" in first
    # The page shows the operator's own words, and a message that matches
    # nothing goes as it is.
    assert (
        chat._items[0]["text"] == "pick up the resistors and put them in the white box"
    )  # noqa: SLF001
    assert second == "hello"


def session_pose(session: _DeskSession) -> dict[str, Any]:
    q = session.current_q()
    return {
        "arms": {"left": list(q[:7]), "right": list(q[7:])},
        "grip": {},
        "lift": None,
    }


def test_the_tools_keep_what_they_learn_during_the_task(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    desk.overhead_off = np.array([0.02, 0.0])
    asyncio.run(by_name["survey"].handler({"things": THINGS}))
    # The survey kept the items, with the setup they were seen on.
    assert len(chat.workspace.items()) == 4
    assert chat.workspace.get("bin").setup["setup"] == chat.setup_now()["setup"]
    reply = asyncio.run(
        by_name["pick_and_place"].handler({"item": "red block", "container": "bin"})
    )
    assert _json(reply)["ok"] is True
    # The first place kept the drop pose, and the pick kept its correction.
    assert "above bin" in chat.memory.poses()
    assert chat.memory.poses()["above bin"]["setup"] == chat.setup_now()
    notes = chat.memory.notes()
    assert [n["topic"] for n in notes] == ["red block"]
    assert (
        "moved the gripper" in notes[0]["text"]
        and notes[0]["key"] == "pick:red block:left"
    )
    assert notes[0]["setup"] == chat.setup_now()
    # The same lesson again replaces the note: one per lesson.
    asyncio.run(by_name["set_gripper"].handler({"arm": "left", "opening": 1}))
    chat.workspace.update("red block", status=ws.ON_DESK, refined=False)
    desk.blocks["red"].update(where="desk", at=np.array([0.46, 0.14]))
    chat.workspace.update(
        "red block", scene=[0.48, 0.14, TABLE_Z + 0.02],
        grasp=[[0.47, 0.14, TABLE_Z + 0.02], [0.49, 0.14, TABLE_Z + 0.02]],
    )  # fmt: skip
    # The arm's aim is known from the first pick, so this one lines up right
    # and has nothing new to learn.
    reply = asyncio.run(by_name["pick_item"].handler({"item": "red block"}))
    assert _json(reply)["ok"] is True and _json(reply)["centred"]["moves"] == 0
    assert [n["id"] for n in chat.memory.notes()] == [1]
    # An arm that hasn't looked yet centres, and replaces the lesson.
    asyncio.run(by_name["set_gripper"].handler({"arm": "left", "opening": 1}))
    chat.sight._aims.clear()  # noqa: SLF001
    desk.blocks["red"].update(where="desk", at=np.array([0.46, 0.14]))
    chat.workspace.update(
        "red block", status=ws.ON_DESK, refined=False, aim=None,
        scene=[0.48, 0.14, TABLE_Z + 0.02],
        grasp=[[0.47, 0.14, TABLE_Z + 0.02], [0.49, 0.14, TABLE_Z + 0.02]],
    )  # fmt: skip
    reply = asyncio.run(by_name["pick_item"].handler({"item": "red block"}))
    assert _json(reply)["ok"] is True
    assert len(chat.memory.notes()) == 1 and chat.memory.notes()[0]["id"] == 2
    # A note and a pose the agent saves itself carry the setup too.
    asyncio.run(by_name["remember"].handler({"topic": "bin", "note": "It is blue."}))
    asyncio.run(by_name["save_pose"].handler({"name": "holding high"}))
    assert chat.memory.notes()[-1]["setup"] == chat.setup_now()
    assert chat.memory.poses()["holding high"]["setup"] == chat.setup_now()


def test_a_refusal_and_what_got_round_it_become_one_note(tmp_path: Path) -> None:
    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    chat._run.request = "put the resistor in the box"  # noqa: SLF001
    refusal = "The arm can't reach that, even moving the lift and base. It gets within 2.3 cm."
    chat._lesson("grasp", {"arm": "left"}, refusal, True)  # noqa: SLF001
    chat._lesson("sensors", {}, "{}", False)  # noqa: SLF001
    assert chat.memory.notes() == []
    chat._lesson("set_lift", {"percent": 88}, '{"lift_percent": 89.0}', False)  # noqa: SLF001
    (note,) = chat.memory.notes()
    assert note["topic"] == "grasp" and note["text"] == (
        "grasp was refused: The arm can't reach that, even moving the lift and "
        'base. It gets within 2.3 cm. What worked next: set_lift {"percent": 88}.'
    )
    # The same refusal again keeps one note, the newest way round it.
    chat._lesson("grasp", {"arm": "left"}, refusal, True)  # noqa: SLF001
    chat._lesson("move_gripper", {"arm": "left", "dz_cm": -2}, "{}", False)  # noqa: SLF001
    (note,) = chat.memory.notes()
    assert "What worked next: move_gripper" in note["text"]
    # The same call working the second time teaches nothing, a Stop isn't a
    # refusal, and a move long after isn't what got round it.
    chat._lesson("pick_item", {"item": "screw 1"}, "It stopped.", True)  # noqa: SLF001
    chat._lesson("pick_item", {"item": "screw 1"}, "{}", False)  # noqa: SLF001
    chat._lesson("go_to_rest", {}, "Stopped by the operator.", True)  # noqa: SLF001
    chat._lesson("go_to_rest", {}, "{}", False)  # noqa: SLF001
    chat._lesson("place_in", {"container": "box"}, "Something is in the way.", True)  # noqa: SLF001
    for _ in range(7):
        chat._lesson("look", {"camera": "overhead"}, "ok", False)  # noqa: SLF001
    chat._lesson("go_to_rest", {}, "{}", False)  # noqa: SLF001
    assert len(chat.memory.notes()) == 1
    # Only so many of these are kept: the oldest goes.
    from almond_axol.agent import memory as agent_memory

    for n in range(agent_memory.MAX_LEARNED + 5):
        chat.memory.learn("thing", f"lesson {n}", key=f"k{n}")
    learned = [n for n in chat.memory.notes() if n.get("key")]
    assert len(learned) == agent_memory.MAX_LEARNED
    assert learned[-1]["text"] == f"lesson {agent_memory.MAX_LEARNED + 4}"


def test_entries_from_another_setup_are_flagged_wherever_the_agent_reads_them(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    now = chat.setup_now()
    other = {"setup": "v2/axol-1/parallel/none/zed"}
    chat.memory.remember("bin", "Its rim is 6 cm high.", setup=now)
    chat.memory.remember("bin", "It stands left of the robot.", setup=other)
    chat.memory.save_pose("above bin", {**session_pose(session), "setup": other})
    chat.memory.save_pose("ready", {**session_pose(session), "setup": now})
    section = chat.memory.prompt_section(now)
    assert "Its rim is 6 cm high. (note 1)\n" in section
    assert (
        "left of the robot. (note 2) (a hint to verify: it was learned on another robot setup)"
        in section
    )
    recalled = asyncio.run(by_name["recall"].handler({"topic": "bin"}))
    text = recalled["content"][0]["text"]
    assert text.count("a hint to verify") == 1
    state = _json(asyncio.run(by_name["robot_state"].handler({})))
    assert state["poses"] == ["above bin (a hint to verify)", "ready"]
    # Going to such a pose still runs, guarded as ever, and says to check.
    went = _json(
        asyncio.run(
            by_name["go_to_pose"].handler({"name": "above bin", "arms": "left"})
        )
    )
    assert (
        "a hint, not a fact" in went["hint"] and "another robot setup" in went["hint"]
    )
    went = _json(
        asyncio.run(by_name["go_to_pose"].handler({"name": "ready", "arms": "left"}))
    )
    assert "hint" not in went
    # A surveyed item from another setup is flagged in the workspace too.
    asyncio.run(by_name["survey"].handler({"things": THINGS[:1]}))
    chat.workspace.update("red block", setup=other)
    listed = _json(asyncio.run(by_name["workspace"].handler({})))
    assert "another robot setup" in listed["items"][0]["hint_only"]


# -- the prompt and the tools' own words -------------------------------------------------


def test_the_prompt_and_tools_tell_the_agent_the_loop(tmp_path: Path) -> None:
    for word in ("survey", "pick_and_place", "do_steps", "workspace", "save_pose"):
        assert word in SYSTEM_PROMPT
    assert "Don't go to rest between items" in SYSTEM_PROMPT
    assert "don't call look after a \nmove" in SYSTEM_PROMPT.replace("move. ", "\nmove")
    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    by_name = _tools_of(chat)
    assert "Not between picks" in by_name["go_to_rest"].description
    # Every tool that moves an arm says it returns that arm's wrist image.
    for name in (
        "pick", "grasp", "place", "reach_point", "move_gripper", "move_gripper_to",
        "set_gripper", "pick_item", "place_in", "pick_and_place", "go_to_pose",
    ):  # fmt: skip
        assert "wrist image" in by_name[name].description, name
    assert "wrist camera image" in by_name["line_up"].description
    assert "wrist image" in by_name["align"].description
    # The agent's words follow the writing rules: no dashes or arrows.
    for text in [SYSTEM_PROMPT, *(t.description for t in by_name.values())]:
        assert not any(mark in text for mark in ("—", "→", "↔"))


def test_the_agent_ends_with_the_workspace_and_lets_go_only_with_place_in(
    tmp_path: Path,
) -> None:
    """On the robot the agent said all nine parts went into the box while
    its workspace had one beside it and one missing, after it had lowered
    and opened the gripper over the box by hand twice."""
    prompt = " ".join(SYSTEM_PROMPT.split())
    assert "call workspace and report each item of the task by its status" in prompt
    assert "Never count an item as done that the workspace doesn't." in prompt
    assert "don't lower and open the gripper yourself" in prompt
    assert "call place_in with here true" in prompt
    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    place_in = _tools_of(chat)["place_in"]
    assert "here" in place_in.input_schema["properties"]


def test_a_place_and_a_close_return_the_wrist_image(
    finder: Any, tmp_path: Path
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    by_name = _tools_of(chat)
    asyncio.run(by_name["look"].handler({"camera": "overhead"}))
    look = chat.tools.last_look("overhead")
    x, y = chat.tools.project(look, np.array([0.5, 0.3, TABLE_Z]))
    reply = asyncio.run(
        by_name["place"].handler({"camera": "overhead", "x": x, "y": y, "arm": "left"})
    )
    assert [c["type"] for c in reply["content"]] == ["image", "text"]
    out = _json(reply)
    assert "left_arm camera after the move" in out["wrist_camera"] and "guides" in out
    reply = asyncio.run(by_name["set_gripper"].handler({"arm": "left", "opening": 0}))
    assert [c["type"] for c in reply["content"]] == ["image", "text"]
    assert _json(reply)["holding"] == "no"
