"""What the agent reads without moving (agent/perceive.py): an object found
by name, a zoomed look, the depth's own numbers, a point placed from two
views, and the robot's raw readings; and ``pick`` and ``place`` taking an
object in words.

A camera 1 m above a table at z 0.2 sees a red block 4 cm by 8 cm by 5 cm
tall. The colour segmenter finds it, as in the simulator; no model loads.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.agent.chat import server_tools
from almond_axol.agent.robot import AgentError, RobotTools
from almond_axol.scene import clouds as live_clouds
from almond_axol.servo.runner import ServoRunner
from almond_axol.servo.segmenter import ColourSegmenter, colour_in
from tests.test_agent import (
    _H,
    _K,
    _W,
    _chat,
    _Clock,
    _FakeSession,
    _looking_down,
    _Servo,
    _TableHub,
)

AT = np.array([0.5, 0.25, 0.2])
# The red block: its middle on the table, its size along x and y, its height.
BLOCK = np.array([0.55, 0.22])
BLOCK_X, BLOCK_Y, BLOCK_H = 0.04, 0.08, 0.05
RED = (215, 30, 30)
YELLOW = (230, 210, 30)
TRAY = np.array([0.40, 0.33])


def _scene_cloud(
    camera: np.ndarray,
    *,
    block: bool = True,
    depth_block: bool = True,
    hole: bool = False,
    slot: str = "overhead",
    seq: int = 1,
    block_at: np.ndarray | None = None,
) -> bytes:
    """What a camera looking straight down from ``camera`` sees of the table:
    the red block and a flat yellow tray in colour, and the block in depth
    unless ``depth_block`` is False (a block the depth camera misses).
    ``hole`` leaves the image's top-left corner without depth."""
    import cv2

    cam = camera[:3, 3]
    table = cam[2] - AT[2]
    top = table - BLOCK_H
    at = BLOCK if block_at is None else block_at

    def on(u: np.ndarray, v: np.ndarray, z: float, centre, sx, sy) -> np.ndarray:
        x = cam[0] + (u - _K[2]) / _K[0] * z
        y = cam[1] - (v - _K[3]) / _K[1] * z
        return (np.abs(x - centre[0]) <= sx / 2) & (np.abs(y - centre[1]) <= sy / 2)

    u, v = np.meshgrid(np.arange(_W, dtype=np.float64), np.arange(_H, dtype=np.float64))
    depth = np.full((_H, _W), table, np.float32)
    if block and depth_block:
        depth[on(u, v, top, at, BLOCK_X, BLOCK_Y)] = top
    if hole:
        depth[: _H // 4, : _W // 4] = 0.0
    # The image is twice the depth grid.
    iu, iv = np.meshgrid(
        (np.arange(_W * 2) + 0.5) / 2 - 0.5, (np.arange(_H * 2) + 0.5) / 2 - 0.5
    )
    rgb = np.full((_H * 2, _W * 2, 3), 120, np.uint8)
    rgb[on(iu, iv, table, TRAY, 0.12, 0.12)] = YELLOW
    if block:
        rgb[on(iu, iv, top, at, BLOCK_X, BLOCK_Y)] = RED
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return live_clouds.encode_cloud(
        3, seq, 0.0, slot, _K, camera, depth, jpeg.tobytes(), (_W * 2, _H * 2)
    )


class _Hub(_TableHub):
    """The table hub with a cloud per camera."""

    def __init__(self, clouds: dict[str, bytes]) -> None:
        super().__init__(clouds["overhead"], z=float(AT[2]))
        self.clouds = clouds

    def latest_cloud(self, slot: str) -> bytes | None:
        return self.clouds.get(slot)

    def cloud_slots(self) -> list[str]:
        return list(self.clouds)


def _finder() -> ServoRunner:
    return ServoRunner(None, factory=ColourSegmenter, mode="inline")


def _setup(servo: Any = None, **cloud: Any) -> tuple[RobotTools, _FakeSession, _Hub]:
    session = _FakeSession()
    hub = _Hub({"overhead": _scene_cloud(_looking_down(AT, 1.0), **cloud)})
    clock = _Clock()
    tools = RobotTools(
        lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0, servo=servo
    )
    return tools, session, hub


def _pixel(tools: RobotTools, point: list[float]) -> tuple[float, float]:
    at = tools.project(tools.last_look("overhead"), np.asarray(point, np.float64))
    assert at is not None
    return at


# -- find --------------------------------------------------------------------------


def test_find_names_an_object_and_says_where_fingers_would_close() -> None:
    finder = _finder()
    tools, _session, _hub = _setup(finder)
    try:
        jpeg, info = tools.find("overhead", text="the red block")
    finally:
        finder.close()
    assert jpeg[:2] == b"\xff\xd8"
    assert info["found"] == "the red block"
    # Its size across the narrow side and along it, and its top, torso frame.
    assert info["width_cm"] == pytest.approx(4.0, abs=0.8)
    assert info["length_cm"] == pytest.approx(8.0, abs=0.8)
    assert info["top_cm"] == pytest.approx([55.0, 22.0, 25.0], abs=0.7)
    assert info["arm"] == "left"
    assert info["gripper_opens_cm"] == 9.5 and info["fits_gripper"] is True
    # The fingers close across the narrow side (x), through its middle.
    centre = _pixel(tools, [BLOCK[0], BLOCK[1], 0.25])
    (x1, y1), (x2, y2) = info["fingers"]
    assert abs(y1 - centre[1]) <= 3 and abs(y2 - centre[1]) <= 3
    assert (x1 + x2) / 2 == pytest.approx(centre[0], abs=3)
    across = abs(x2 - x1) * 0.95 / 600.0  # pixels on the block's top to metres
    assert across == pytest.approx(0.04, abs=0.008)
    assert info["centre"] == pytest.approx(list(centre), abs=3)
    x_lo, y_lo, x_hi, y_hi = info["box"]
    assert x_lo < centre[0] < x_hi and y_lo < centre[1] < y_hi
    # The image it looked at is the one later pixels refer to.
    point, _normal, _T = tools.locate("overhead", *info["centre"])
    assert point[:2] == pytest.approx(BLOCK, abs=0.01)


def test_find_takes_a_pixel_or_a_box_and_says_when_nothing_is_there() -> None:
    finder = _finder()
    tools, _session, _hub = _setup(finder)
    try:
        tools.look("overhead")
        centre = _pixel(tools, [BLOCK[0], BLOCK[1], 0.25])
        _, by_point = tools.find("overhead", point=centre)
        assert by_point["found"].startswith("the object at (")
        assert by_point["width_cm"] == pytest.approx(4.0, abs=0.8)
        box = (centre[0] - 30, centre[1] - 40, centre[0] + 30, centre[1] + 40)
        _, by_box = tools.find("overhead", box=box)
        assert by_box["length_cm"] == pytest.approx(8.0, abs=0.8)
        with pytest.raises(AgentError, match="can't find the blue cup"):
            tools.find("overhead", text="the blue cup")
        with pytest.raises(AgentError, match="one way"):
            tools.find("overhead", text="red", point=centre)
        with pytest.raises(AgentError, match="one way"):
            tools.find("overhead")
        # Words that name no colour are beyond the simulator's finder.
        with pytest.raises(AgentError, match="colour's name"):
            tools.find("overhead", text="the stapler")
    finally:
        finder.close()
    # Without a vision model the agent is told to give pixels.
    bare, _, _ = _setup(None)
    with pytest.raises(AgentError, match="no vision model"):
        bare.find("overhead", text="red block")


def test_find_boxes_an_object_the_depth_camera_misses() -> None:
    finder = _finder()
    tools, _session, hub = _setup(finder)
    # The depth is missing over the whole block.
    cloud = live_clouds.decode_cloud(hub.clouds["overhead"])
    depth = np.array(cloud.depth)
    depth[depth < 0.99] = 0.0
    hub.clouds["overhead"] = live_clouds.encode_cloud(
        3, 2, 0.0, "overhead", _K, cloud.T_scene_cam, depth, cloud.jpeg,
        cloud.image_size,
    )  # fmt: skip
    try:
        _jpeg, info = tools.find("overhead", text="red block")
        assert info["depth"] is None and "triangulate" in info["note"]
        x_lo, y_lo, x_hi, y_hi = info["box"]
        assert x_hi - x_lo == pytest.approx(0.04 / 0.95 * 600, abs=6)
        assert "fingers" not in info
        # A pick or a place by its name says why it can't.
        with pytest.raises(AgentError, match="no depth on it"):
            tools.fingers_for("overhead", "red block")
        with pytest.raises(AgentError, match="no depth on it"):
            tools.point_for("overhead", "red block")
    finally:
        finder.close()


def test_colour_words_are_read_from_a_few_words() -> None:
    assert colour_in("the red block") is not None
    assert colour_in("Yellow tray") == colour_in("a yellow thing")
    assert colour_in("the stapler") is None
    assert colour_in("reddish") is None


# -- pick and place by name ------------------------------------------------------


class _FindServo(_Servo):
    """The fake servo of ``tests/test_agent.py`` that also finds objects,
    with the colour segmenter."""

    def __init__(self, session: _FakeSession) -> None:
        super().__init__(session)
        self.finder = _finder()

    def find(self, *args: Any, **kw: Any) -> Any:
        return self.finder.find(*args, **kw)


def _json(reply: dict[str, Any]) -> dict[str, Any]:
    text = next(c["text"] for c in reply["content"] if c["type"] == "text")
    return json.loads(text)


def test_pick_and_place_take_an_object_in_words(tmp_path: Path) -> None:
    session = _FakeSession()
    session.measured_grip = lambda: (0.4, 0.4)  # type: ignore[attr-defined]
    servo = _FindServo(session)
    tools, _, _hub = _setup(servo)
    tools._session_fn = lambda: session  # noqa: SLF001
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}
    try:
        reply = asyncio.run(
            by_name["pick"].handler({"camera": "overhead", "object": "red block"})
        )
        assert not reply.get("is_error"), reply
        # The gripper went to the block, which the words found.
        over = [m[1] for m in session.moves]
        assert over[0][:2] == pytest.approx(BLOCK, abs=0.01)
        assert session.grips[-1] == ("left", 0.0)
        assert _json(reply)["arm"] == "left"

        reply = asyncio.run(
            by_name["place"].handler(
                {"camera": "overhead", "object": "yellow tray", "arm": "left"}
            )
        )
        assert not reply.get("is_error"), reply
        down = min((m[1] for m in session.moves[len(over) :]), key=lambda p: p[2])
        assert down[:2] == pytest.approx(TRAY, abs=0.015)
        # It let go: 2 cm wider than the jaws were, not all the way.
        arm, opened = session.grips[-1]
        assert arm == "left" and opened == pytest.approx(0.4 + 0.02 / 0.095)

        # Neither pixels nor words is a mistake the agent reads.
        reply = asyncio.run(by_name["pick"].handler({"camera": "overhead"}))
        assert reply["is_error"] and "in a few words" in reply["content"][0]["text"]
        reply = asyncio.run(
            by_name["place"].handler({"camera": "overhead", "arm": "left"})
        )
        assert reply["is_error"] and "in a few words" in reply["content"][0]["text"]
        # Words that find nothing fail before anything moves.
        moved = len(session.moves)
        reply = asyncio.run(
            by_name["pick"].handler({"camera": "overhead", "object": "blue cup"})
        )
        assert (
            reply["is_error"] and "can't find blue cup" in reply["content"][0]["text"]
        )
        assert len(session.moves) == moved
        # find through the chat returns the marked image and the numbers.
        reply = asyncio.run(
            by_name["find"].handler({"camera": "overhead", "text": "red block"})
        )
        assert reply["content"][0]["type"] == "image"
        assert _json(reply)["width_cm"] == pytest.approx(4.0, abs=0.8)
    finally:
        servo.finder.close()


def test_a_skill_learned_once_runs_again_on_an_object_that_moved(
    tmp_path: Path,
) -> None:
    """The routine names its objects in words, so each run finds them where
    they are then: the second run picks the block from its new place."""
    session = _FakeSession()
    session.measured_grip = lambda: (0.4, 0.4)  # type: ignore[attr-defined]
    servo = _FindServo(session)
    tools, _, hub = _setup(servo)
    tools._session_fn = lambda: session  # noqa: SLF001
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}
    routine = {
        "inputs": {"object": "what to move", "onto": "what to put it on"},
        "steps": [
            {
                "tool": "pick",
                "args": {"camera": "overhead", "object": "{object}"},
                "expect": {"holding": [True, "unsure"]},
            },
            {
                "tool": "place",
                "args": {"camera": "overhead", "object": "{onto}", "arm": "$1.arm"},
            },
        ],
    }
    inputs = {"object": "red block", "onto": "yellow tray"}
    try:
        saved = asyncio.run(
            by_name["save_skill"].handler(
                {
                    "name": "Move to the tray",
                    "description": "Put an object on the tray.",
                    "steps": "1. Pick it across its narrow side. 2. Put it on the tray.",
                    "routine": routine,
                }
            )
        )
        assert not saved.get("is_error"), saved
        first = asyncio.run(
            by_name["run_skill"].handler(
                {"name": "move to the tray", "draft": True, "inputs": inputs}
            )
        )
        out = _json(first)
        assert out["finished"] is True, out
        assert session.moves[0][1][:2] == pytest.approx(BLOCK, abs=0.01)
        # The run's last image comes back with its summary.
        assert first["content"][0]["type"] == "image"
        chat.memory.approve_skill("move to the tray")

        # The block is somewhere else the next time.
        moved = np.array([0.62, 0.36])
        hub.clouds["overhead"] = _scene_cloud(
            _looking_down(AT, 1.0), block_at=moved, seq=2
        )
        before = len(session.moves)
        again = asyncio.run(
            by_name["run_skill"].handler({"name": "move to the tray", "inputs": inputs})
        )
        assert _json(again)["finished"] is True
        assert session.moves[before][1][:2] == pytest.approx(moved, abs=0.01)
        # Above, down and up again: at the block, then at the tray.
        picked, placed = session.moves[before + 1][1], session.moves[-2][1]
        assert picked[:2] == pytest.approx(moved, abs=0.01)
        assert placed[:2] == pytest.approx(TRAY, abs=0.015)
        for down in (picked, placed):
            assert down[2] < session.moves[before][1][2] - 0.05
        skill = chat.memory.skill("move to the tray")
        assert (skill.runs, skill.worked) == (2, 2)

        # With the block gone, the run stops at the pick and says why.
        hub.clouds["overhead"] = _scene_cloud(
            _looking_down(AT, 1.0), block=False, seq=3
        )
        gone = asyncio.run(
            by_name["run_skill"].handler({"name": "move to the tray", "inputs": inputs})
        )
        out = _json(gone)
        assert gone["is_error"] and out["stopped_at"] == 1
        assert "can't find red block" in out["why"]
        assert chat.memory.skill("move to the tray").last_failure.startswith("step 1")
        # A missing input is asked for before anything runs.
        short = asyncio.run(
            by_name["run_skill"].handler(
                {"name": "move to the tray", "inputs": {"object": "red block"}}
            )
        )
        assert short["is_error"] and "onto" in short["content"][0]["text"]
    finally:
        servo.finder.close()


# -- a zoomed look -----------------------------------------------------------------


def test_a_zoomed_look_enlarges_a_part_and_its_pixels_still_work(
    tmp_path: Path,
) -> None:
    tools, _session, _hub = _setup()
    tools.look("overhead")
    centre = _pixel(tools, [BLOCK[0], BLOCK[1], 0.25])
    whole, _, _ = tools.locate("overhead", *centre)
    box = (centre[0] - 60, centre[1] - 50, centre[0] + 60, centre[1] + 50)
    jpeg, info = tools.look("overhead", box)
    assert jpeg[:2] == b"\xff\xd8"
    # 120 x 100 pixels, enlarged four times.
    assert (info["width"], info["height"]) == (480, 400)
    assert info["zoom"] == [round(v) for v in box]
    look = tools.last_look("overhead")
    # The block's middle is the middle of the zoomed image (the box starts on
    # a whole pixel, so to a few enlarged pixels), and the same point.
    zx, zy = look.from_full(*centre)
    assert (zx, zy) == pytest.approx((240, 200), abs=5)
    zoomed, _, _ = tools.locate("overhead", zx, zy)
    assert np.allclose(zoomed, whole, atol=2e-3)
    assert tools.project(look, whole) == pytest.approx((zx, zy), abs=1.5)
    with pytest.raises(AgentError, match="outside"):
        tools.locate("overhead", 500.0, 10.0)
    with pytest.raises(AgentError, match="too small"):
        tools.look("overhead", (10, 10, 20, 20))
    # Through the chat: the text says it is zoomed.
    chat = _chat(tmp_path, tools)
    look_tool = next(t for t in server_tools(chat) if t.name == "look")
    reply = asyncio.run(
        look_tool.handler({"camera": "overhead", "zoom": [round(v) for v in box]})
    )
    assert "zoomed on" in reply["content"][1]["text"]
    reply = asyncio.run(look_tool.handler({"camera": "overhead", "zoom": [1, 2]}))
    assert reply["is_error"]


# -- the depth's own numbers ------------------------------------------------------


def test_heights_gives_the_depth_as_numbers_over_a_box() -> None:
    tools, _session, _hub = _setup(hole=True)
    tools.look("overhead")
    cx, cy = _pixel(tools, [BLOCK[0], BLOCK[1], 0.25])
    jpeg, info = tools.heights("overhead", (cx - 40, cy - 40, cx + 40, cy + 40))
    assert jpeg[:2] == b"\xff\xd8"
    grid = info["heights_cm"]
    assert len(grid) == 8 and all(len(row) == 8 for row in grid)
    assert info["no_depth"] == 0
    assert info["lowest_cm"] == pytest.approx(20.0, abs=0.2)
    assert info["highest_cm"] == pytest.approx(25.0, abs=0.2)
    assert info["most_common_cm"] == pytest.approx(20.0, abs=0.5)
    # The block is in the middle of the box: tall there, the table at the corners.
    assert grid[3][3] == pytest.approx(25.0, abs=0.2)
    assert grid[0][0] == pytest.approx(20.0, abs=0.2)
    assert len(info["columns_x"]) == 8 and len(info["rows_y"]) == 8
    assert [c[2] for c in info["corners_cm"]] == pytest.approx([20.0] * 4, abs=0.2)
    # Where the camera has no depth the numbers are null, and it says so.
    _, hole = tools.heights("overhead", (0, 0, 60, 40), rows=3, cols=20)
    assert len(hole["heights_cm"]) == 3 and len(hole["heights_cm"][0]) == 12
    assert hole["no_depth"] == 36 and "no depth anywhere" in hole["note"]
    _, edge = tools.heights("overhead", (120, 60, 200, 140), rows=4, cols=4)
    assert 0 < edge["no_depth"] < 16 and edge["lowest_cm"] == pytest.approx(
        20.0, abs=0.2
    )
    with pytest.raises(AgentError, match="inside the 640 x 400"):
        tools.heights("overhead", (5, 5, 6, 6))


# -- a point from two views -------------------------------------------------------


def test_two_views_place_a_point_the_depth_gets_wrong() -> None:
    # The depth camera misses the block: its depth shows the table there.
    session = _FakeSession()
    left = _looking_down(AT, 1.0)
    right = _looking_down(AT + [0.0, -0.15, 0.0], 0.8)
    hub = _Hub(
        {
            "overhead": _scene_cloud(left, depth_block=False),
            "right_arm": _scene_cloud(right, depth_block=False, slot="right_arm"),
        }
    )
    tools = RobotTools(lambda: session, hub, grip_s=0.0, sleep=lambda s: None)
    tools.look("overhead")
    tools.look("right_arm")
    top = np.array([BLOCK[0], BLOCK[1], 0.25])
    a = tools.project(tools.last_look("overhead"), top)
    b = tools.project(tools.last_look("right_arm"), top)
    assert a is not None and b is not None
    out = tools.triangulate("overhead", a, "right_arm", b)
    assert out["point_cm"] == pytest.approx([55.0, 22.0, 25.0], abs=0.3)
    assert out["rays_miss_cm"] < 0.3 and out["angle_deg"] > 10
    # Each camera's depth puts that pixel on the table, 5 cm lower.
    for says in out["depth_says"]:
        assert says["point_cm"][2] == pytest.approx(20.0, abs=0.3)
        assert says["off_cm"] > 4.5
    # Two pixels that aren't the same thing: the rays miss, and it says so.
    off = tools.triangulate("overhead", a, "right_arm", (b[0] + 60, b[1]))
    assert off["rays_miss_cm"] > 3 and "may not be on the same thing" in off["note"]


def test_one_camera_places_a_point_from_before_and_after_a_move() -> None:
    session = _FakeSession()
    hub = _Hub({"overhead": _scene_cloud(_looking_down(AT, 1.0))})
    tools = RobotTools(lambda: session, hub, grip_s=0.0, sleep=lambda s: None)
    tools.look("overhead")
    top = np.array([BLOCK[0], BLOCK[1], 0.25])
    a = tools.project(tools.last_look("overhead"), top)
    assert a is not None
    with pytest.raises(AgentError, match="look through it, move it"):
        tools.triangulate("overhead", a, "overhead", a)
    # The same view twice can't place anything.
    tools.look("overhead")
    with pytest.raises(AgentError, match="almost the same direction"):
        tools.triangulate("overhead", a, "overhead", a)
    # The camera moves 10 cm to the side and looks again.
    hub.clouds["overhead"] = _scene_cloud(
        _looking_down(AT + [0.1, 0.0, 0.0], 1.0), seq=2
    )
    tools.look("overhead")
    b = tools.project(tools.last_look("overhead"), top)
    assert b is not None
    out = tools.triangulate("overhead", a, "overhead", b)
    assert out["point_cm"] == pytest.approx([55.0, 22.0, 25.0], abs=0.5)
    assert out["depth_says"][0]["off_cm"] < 0.5


# -- the robot's own readings -----------------------------------------------------


def test_sensors_gives_joints_pushes_jaws_and_where_the_grippers_point() -> None:
    session = _FakeSession()
    q = np.radians(np.arange(14, dtype=np.float64) * 5.0)
    lower, upper = np.full(14, -np.pi), np.full(14, np.pi / 2)
    session.controller.planner = SimpleNamespace(
        kinematics=SimpleNamespace(lower=lower, upper=upper)
    )
    state = session.state

    def with_arms() -> dict[str, Any]:
        return {
            **state(),
            "arms": {"left": q[:7].tolist(), "right": q[7:].tolist()},
            "lift": {"raised": 0.25},
            "base": {"x": 1.0, "y": 2.0, "yaw": 0.5},
        }

    session.state = with_arms  # type: ignore[method-assign]
    session.contact_torques = lambda: (  # type: ignore[attr-defined]
        np.zeros(7),
        np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    session.measured_grip = lambda: (0.5, None)  # type: ignore[attr-defined]
    hub = _Hub({"overhead": _scene_cloud(_looking_down(AT, 1.0))})
    tools = RobotTools(lambda: session, hub)
    out = tools.sensors()
    left, right = out["arms"]["left"], out["arms"]["right"]
    assert left["joints_deg"] == [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    assert right["joints_deg"][0] == 35.0
    assert left["joint_limits_deg"][0] == [-180, 90]
    assert left["gripper_cm"] == [30.0, 20.0, 40.0]
    # The fake gripper points down and closes along the robot's forward axis.
    assert left["fingers_point"] == [0.0, 0.0, -1.0]
    assert left["fingers_close_along"] == [1.0, 0.0, 0.0]
    assert left["gripper_opening"] == 0.5
    assert 0 < left["jaws_cm"] < 10 and "jaws_cm" not in right
    assert right["push_nm"][1] == 1.5 and left["push_nm"] == [0.0] * 7
    assert out["lift_percent"] == 25.0 and out["base"]["x"] == 1.0
