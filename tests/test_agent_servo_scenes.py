"""servo_to on varied things: from above, the front and the side, large and
small, a button, a handle, a slot, one of many alike, and something that moves.

A room stands in for the robot's: the head camera looks forward and down, and
the left arm's wrist camera sits behind and beside the fingertips, tilted to
them, as on the robot. Both render the same boxes. The gripper goes where the
servo sends it. The colour segmenter is the vision model.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import servoing
from almond_axol.agent.grasp import axes_quat, quat_axes
from almond_axol.agent.robot import STANDOFF_M, AgentError, RobotTools
from almond_axol.nav.sim import Box, World
from almond_axol.scene import clouds as live_clouds
from almond_axol.scene.sim import WorldRenderer, pinhole
from almond_axol.servo.geometry import frame_from_axes
from tests.test_agent import _Clock
from tests.test_agent_flow import _DeskSession, _runner

RED, BLUE, GREY = (215, 30, 30), (30, 60, 215), (150, 150, 150)
# The torso is this high over the room's floor (m).
HIGH = 1.0
W, H = 480, 300
PAST = 0.005


def _looking(at: Any, way: Any, up: Any) -> np.ndarray:
    """A camera's pose: +Z along ``way``, +Y away from ``up``."""
    z = np.asarray(way, np.float64) / np.linalg.norm(way)
    down = -np.asarray(up, np.float64)
    y = down - z * float(down @ z)
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = at
    return T


class _Room:
    """The scene hub's part (module docs). Boxes are given in the torso frame:
    middle, sizes and colour."""

    def __init__(self, session: Any, *boxes: tuple[Any, Any, Any]) -> None:
        self.session = session
        session.desk = self
        self.epoch, self.seq = 1, 0
        self.plans: list[Any] = []
        self.T = np.eye(4)
        self.T[2, 3] = -HIGH
        self.world = World(walls=[], boxes=[self._box(*b) for b in boxes])
        # Another arm's camera, held still.
        self.right = _looking([0.35, -0.25, 0.25], [0.3, 1.0, -0.4], [0, 0, 1])

    @staticmethod
    def _box(at: Any, size: Any, colour: Any) -> Box:
        x, y, z = at
        return Box(
            x, y, size[0], size[1], size[2], z0=z + HIGH - size[2] / 2, color=colour
        )

    def put(self, index: int, by: Any) -> None:
        b = self.world.boxes[index]
        self.world.boxes[index] = dataclasses.replace(
            b, cx=b.cx + by[0], cy=b.cy + by[1], z0=b.z0 + by[2]
        )

    def torso_from_scene(self) -> np.ndarray:
        return self.T

    def cloud_slots(self) -> list[str]:
        return ["overhead", "left_arm", "right_arm"]

    def obstacles(self, **_k: Any) -> None:
        return None

    def open(self) -> None: ...

    def close(self) -> float:
        return 0.0

    def camera(self, slot: str) -> np.ndarray:
        if slot == "overhead":
            return _looking([0.05, 0.0, 0.55], [1.0, 0.0, -0.9], [0, 0, 1])
        if slot == "right_arm":
            return self.right
        tip = self.session.tip
        R = np.column_stack(quat_axes(tip["quaternion"]))
        at = np.asarray(tip["position"]) + R @ [0.0, -0.07, 0.06]
        return _looking(at, R @ [0.0, 0.55, -1.0], R @ [0.0, 1.0, 0.0])

    def latest_cloud(self, slot: str) -> bytes | None:
        import cv2

        self.seq += 1
        T = self.camera(slot)
        room = np.eye(4)
        room[2, 3] = HIGH
        K = pinhole(W, H, 90.0)
        depth, rgb = WorldRenderer(self.world).render(room @ T, K, W, H)
        ok, jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        assert ok
        return live_clouds.encode_cloud(
            self.epoch, self.seq, 0.0, slot, K, np.linalg.inv(self.T) @ T, depth,
            jpeg.tobytes(), (W, H),
        )  # fmt: skip


def _scene(*boxes: Any) -> tuple[RobotTools, Any, _Room]:
    session = _DeskSession()
    room = _Room(session, *boxes)
    clock = _Clock()
    servo = _runner(clock)
    servo.scene = room
    tools = RobotTools(
        lambda: session, room, clock=clock, sleep=clock.sleep, grip_s=0.0, servo=servo
    )
    return tools, session, room


def _held_at(session: Any, point: Any = (0.0, 0.0, -PAST)) -> np.ndarray:
    """Where ``point`` of the gripper's tip frame is (torso frame)."""
    R = np.column_stack(quat_axes(session.tip["quaternion"]))
    return np.asarray(session.tip["position"]) + R @ np.asarray(point)


def _axes(session: Any) -> Any:
    return quat_axes(session.tip["quaternion"])


TABLE = ((0.6, 0.0, -0.30), (0.6, 1.2, 0.04), GREY)
WALL = ((0.66, 0.15, 0.1), (0.04, 0.6, 0.6), GREY)


# -- what it can be held over, or in front of --------------------------------------------------


@pytest.mark.parametrize(
    ("size", "standoff"),
    [
        ((0.06, 0.06, 0.22), 6),  # a bottle
        ((0.03, 0.16, 0.02), 10),  # a tool lying down
        ((0.22, 0.30, 0.12), 12),  # a crate, wider than the gripper opens
        ((0.15, 0.10, 0.004), 8),  # a card
    ],
)
def test_things_of_any_size_from_above(size: Any, standoff: float) -> None:
    top = -0.28 + size[2]
    tools, session, _room = _scene(TABLE, ((0.5, 0.15, top - size[2] / 2), size, RED))
    out = tools.servo_to("overhead", text="red", standoff_cm=standoff)
    assert out["ok"], out
    assert _held_at(session) == pytest.approx(
        [0.5, 0.15, top + standoff / 100], abs=0.008
    )
    assert _axes(session)[2] == pytest.approx([0, 0, 1], abs=0.02)
    if max(size[0], size[1]) / min(size[0], size[1]) > 1.2 and min(size[:2]) < 0.09:
        # The fingers close across its narrow side, and grasp goes on from here.
        narrow = [1.0, 0.0, 0.0] if size[0] < size[1] else [0.0, 1.0, 0.0]
        assert abs(_axes(session)[0] @ np.array(narrow)) > 0.98
        assert "grasp" in out["next"]
    elif min(size[:2]) > 0.095:
        assert "next" not in out  # it can't close on that


def test_one_finger_before_a_button_on_a_wall() -> None:
    button = ((0.635, 0.12, 0.15), (0.01, 0.035, 0.035), RED)
    tools, session, _room = _scene(WALL, button)
    # Fingers a little open, so a finger isn't the middle between them.
    session.measured[0] = session.grip_now[0] = 0.2
    out = tools.servo_to(
        "overhead", text="red", approach="front", point="one_finger", standoff_cm=3,
        turn="keep",
    )  # fmt: skip
    assert out["ok"], out
    assert out["camera"] == "left_arm"
    assert _axes(session)[2] == pytest.approx([-1, 0, 0], abs=0.02)
    finger = _held_at(session, (0.2 * 0.095 / 2, 0.0, -PAST))
    assert finger == pytest.approx([0.63 - 0.03, 0.12, 0.15], abs=0.006)


def test_the_fingers_close_round_a_handle_from_the_front() -> None:
    handle = ((0.60, 0.15, 0.05), (0.015, 0.14, 0.018), RED)
    tools, session, _room = _scene(WALL, handle)
    out = tools.servo_to("overhead", text="red", approach="front", standoff_cm=5)
    assert out["ok"], out
    assert _held_at(session) == pytest.approx([0.5925 - 0.05, 0.15, 0.05], abs=0.006)
    # Across the bar: up and down.
    assert abs(_axes(session)[0][2]) > 0.98


@pytest.mark.parametrize(
    ("approach", "back"),
    [("left", [0, 1, 0]), ([1.0, 0.0, -1.0], [-0.707, 0, 0.707]), ("surface", [-1, 0, 0])],
)  # fmt: skip
def test_any_way_in(approach: Any, back: Any) -> None:
    size = (0.05, 0.05, 0.12)
    tools, session, _room = _scene(TABLE, ((0.5, 0.1, -0.1), size, RED))
    # The head camera sees its top and its front. From the side, from a
    # place where the arm's own camera sees the thing.
    if approach == "surface":
        tools, session, _room = _scene(WALL, ((0.63, 0.1, 0.1), (0.02, 0.1, 0.16), RED))
    out = tools.servo_to("overhead", text="red", approach=approach, standoff_cm=8)
    assert out["ok"], out
    assert _axes(session)[2] == pytest.approx(back, abs=0.09)
    # The fingertips are 8 cm back from it, in line with it.
    middle = np.array([0.5, 0.1, -0.1] if approach != "surface" else [0.63, 0.1, 0.1])
    off = _held_at(session) - middle
    along = float(off @ np.array(back, float))
    assert 0.08 < along < 0.16
    assert np.linalg.norm(off - along * np.array(back, float)) < 0.03


def test_what_it_holds_goes_over_a_slot_in_a_plate() -> None:
    """The slot's floor is 4 cm down. The held part's end stays over the
    plate it is in, not over the floor."""
    x, y, z = 0.5, 0.12, -0.20
    plate = [
        ((x - 0.07, y, z), (0.10, 0.28, 0.02), GREY),
        ((x + 0.07, y, z), (0.10, 0.28, 0.02), GREY),
        ((x, y - 0.09, z), (0.04, 0.10, 0.02), GREY),
        ((x, y + 0.09, z), (0.04, 0.10, 0.02), GREY),
    ]
    floor = ((x, y, z - 0.04), (0.04, 0.08, 0.02), BLUE)
    tools, session, _room = _scene(TABLE, *plate, floor)
    session.measured[0] = session.grip_now[0] = 0.3
    tools.seen_held("left")
    out = tools.servo_to(
        "overhead", text="blue", flat=True, point=[0.0, 0.0, 4.0], standoff_cm=3,
        offset_cm=[0.0, 1.0, 0.0],
    )  # fmt: skip
    assert out["ok"], out
    end = _held_at(session, (0.0, 0.0, -PAST - 0.04))
    assert end[2] == pytest.approx(z + 0.01 + 0.03, abs=0.008)
    assert end[:2] == pytest.approx([x, y + 0.01], abs=0.012)
    # It never opened what it holds.
    assert session.grips == []


def test_it_stays_with_something_a_person_moves() -> None:
    tools, session, room = _scene(TABLE, ((0.5, 0.1, -0.2), (0.07, 0.07, 0.1), RED))
    started: list[float] = []

    def carry(status: Any) -> None:
        # Aside and up, 2 cm a second, from a second in.
        if status.goal is None:
            return
        t = status.elapsed_s
        was = started[-1] if started else 0.0
        started.append(t)
        if 1.0 < t < 7.0:
            room.put(1, np.array([0.0, 0.015, 0.012]) * (t - was))

    tools.servo_guards.append(carry)
    out = tools.servo_to("overhead", text="red", until="follow", seconds=12)
    assert out["ok"] and "followed it for 12 s" in out["message"], out
    b = room.world.boxes[1]
    top = np.array([b.cx, b.cy, b.z0 + b.h - HIGH])
    assert top[1] > 0.17 and top[2] > -0.10
    assert _held_at(session) == pytest.approx(top + [0, 0, 0.10], abs=0.012)


def test_another_arms_camera_can_watch() -> None:
    tools, session, room = _scene(TABLE, ((0.5, 0.15, -0.2), (0.06, 0.06, 0.12), RED))
    room.cloud_slots = lambda: ["right_arm"]  # type: ignore[method-assign]
    out = tools.servo_to("right_arm", text="red", arm="left", standoff_cm=8)
    assert out["ok"] and out["camera"] == "right_arm", out
    assert out["arm"] == "left"
    assert _held_at(session)[:2] == pytest.approx([0.5, 0.15], abs=0.03)


def test_a_leaning_gripper_comes_in_along_its_fingers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pick that leans to be in reach: centred by its leaning wrist camera,
    and down along the fingers, not straight down."""
    tools, session, room = _scene(TABLE, ((0.5, 0.15, -0.265), (0.10, 0.03, 0.03), RED))
    monkeypatch.setattr(tools, "_toward_shoulder", lambda *_a: np.array([-1.0, 0, 0]))
    monkeypatch.setattr(
        tools, "_in_reach",
        lambda _s, c: servoing.lean(c.grasp.grasp[1], [0, 0, 0, 1]) > 29.0,
    )  # fmt: skip
    top = np.array([0.5, 0.15, -0.25])
    half = np.array([0.0, 0.015, 0.0])
    kept = top + [0.012, -0.01, 0.0]  # where the survey put it
    tools._line_up_to(  # noqa: SLF001
        tools.grasp_at(kept, kept - half, kept + half, arm="left", surface=0.03),
        "overhead", None, "above", learned=np.zeros(3), aligned=np.zeros(3),
    )  # fmt: skip
    chosen = tools.grasp_at(top, top - half, top + half, arm="left", surface=0.03)
    prompt = servoing.at_point(tools, "left", top, 0.03)
    assert prompt is not None
    did, after = tools.servo_on(
        "left", chosen, prompt, aligned=top - kept, learned=np.zeros(3)
    )
    assert did is not None and did["result"] == "done", did
    way = np.array(_axes(session)[2])
    assert np.degrees(np.arccos(way[2])) == pytest.approx(30.0, abs=1.0)
    off = _held_at(session) - top
    assert off[2] == pytest.approx(servoing.HIDES_M, abs=0.006)
    # Back along the fingers, which lean: over the robot's side of the part,
    # on the line the fingers come in along. That line runs through the
    # grasp, which sits in the part 1.9 cm under its top, so it meets the
    # top's height about 1.1 cm short of the middle (not through the top).
    assert off[0] < -0.01
    assert off[1] == pytest.approx(0.0, abs=0.005)
    fingers = np.array(quat_axes(chosen.grasp.grasp[1])[2])
    from_grasp = _held_at(session) - np.asarray(chosen.grasp.grasp[0])
    across = from_grasp - fingers * float(from_grasp @ fingers)
    assert float(np.linalg.norm(across)) <= servoing.CENTRED_M + 0.001
    assert np.asarray(after.grasp.point) == pytest.approx(top, abs=0.008)


# -- which one --------------------------------------------------------------------------------------


def test_words_that_fit_several_things_are_asked_about() -> None:
    cups = [((0.5, y, -0.23), (0.06, 0.06, 0.1), RED) for y in (-0.1, 0.1, 0.3)]
    tools, session, _room = _scene(TABLE, *cups)
    out = tools.servo_to("overhead", text="red", arm="left")
    assert out["ok"] is False and out["result"] == "which", out
    assert out[servoing.IMAGE][:2] == b"\xff\xd8"
    assert len(out["candidates"]) == 3 and session.moves == []
    asked = tools._asked  # noqa: SLF001
    number = next(
        i for i, t in enumerate(asked.things, 1) if abs(t.top[1] - 0.3) < 0.03
    )
    with pytest.raises(AgentError, match="no number 9"):
        tools.servo_to("overhead", text="red", arm="left", number=9)
    out = tools.servo_to("overhead", text="red", arm="left", number=number)
    assert out["ok"], out
    assert _held_at(session)[:2] == pytest.approx([0.5, 0.3], abs=0.01)
    with pytest.raises(AgentError, match="no question open"):
        tools.servo_to("overhead", text="red", arm="left", number=number)


# -- the last way in -----------------------------------------------------------------------------------


@pytest.mark.parametrize("approach", ["above", "front"])
def test_going_in_until_it_touches_is_slow_and_along_the_approach(
    approach: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    thing = ((0.635, 0.12, 0.15), (0.01, 0.05, 0.05), RED)
    tools, session, _room = _scene(WALL, thing)
    face = 0.63
    if approach == "above":
        tools, session, _room = _scene(
            TABLE, ((0.5, 0.12, -0.2), (0.05, 0.05, 0.12), RED)
        )
    monkeypatch.setattr(tools, "_can_feel", lambda _s: True)
    move, touching = tools.move_to, []

    def move_to(arm: str, position: Any, quaternion: Any, **kw: Any) -> Any:
        if not kw.get("touch"):
            return move(arm, position, quaternion, **kw)
        touching.append({**kw, "to": np.asarray(position)})
        out = move(arm, position, quaternion, **kw)
        tips = np.asarray(position) - np.array(quat_axes(quaternion)[2]) * PAST
        if (tips[0] > face) if approach == "front" else (tips[2] < -0.14):
            out["touched"] = True
        return out

    monkeypatch.setattr(tools, "move_to", move_to)
    out = tools.servo_to("overhead", text="red", approach=approach, until="contact")
    assert out["ok"] and out["result"] == "contact", out
    back = np.array([0, 0, 1.0] if approach == "above" else [-1.0, 0, 0])
    assert [m["tip_speed"] for m in touching] == [0.02, 0.01]
    assert all(m["feel_along"] == pytest.approx(back, abs=0.02) for m in touching)
    step = touching[1]["to"] - touching[0]["to"]
    assert float(step @ back) < -0.02
    assert np.linalg.norm(step - back * float(step @ back)) < 0.002
    assert STANDOFF_M and axes_quat and frame_from_axes
