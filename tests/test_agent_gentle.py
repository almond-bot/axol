"""The agent's grasp (agent/feel.py, agent/hold.py, agent/jaws.py): coming
down onto a table gently when it isn't where the cameras say, saying honestly
whether the jaws hold something, and opening only where there is room.

The numbers marked "recorded" are from a run on Axol on Jelly, where the
arm's model was 2 to 4 cm off in height.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import feel, flow, hold, jaws
from almond_axol.agent import robot as agent_robot
from almond_axol.agent import workspace as ws
from almond_axol.agent.grasp import axes_quat, quat_axes
from almond_axol.agent.robot import PARALLEL, AgentError, RobotTools, _holding
from tests.test_agent import _gripper_extent, _SimRobot
from tests.test_agent_flow import (
    _desk_chat,
    _json,
    _surveyed,
    _tools_of,
    _world,
    finder,  # noqa: F401 - a fixture
)

UP = np.array([0.0, 0.0, 1.0])
# What the fingertips are past the tip frame (m).
PAST = PARALLEL.reach_m - 0.145


# -- coming down ------------------------------------------------------------------------


class _Bench:
    """The sim robot over a table that gives: the cameras see its top at
    ``SEEN``, it is at ``top``. The fingers push on it like springs, and every
    joint also reads friction and noise, as the real arm's do. The jaws stop
    on a part ``part`` (m: height, width) when they close round it square:
    the fingertips at most 1 mm into the table and below the part's top."""

    SEEN = 0.16
    # Flexible fingers on a hard table (N/m).
    STIFF = 2500.0
    FRICTION = np.array([0.9, 1.1, 0.36, 0.6, 0.38, 0.15, 0.15])

    def __init__(self, top: float, noise: float = 0.2) -> None:
        self.top = top
        self.noise = noise
        self.part = (0.005, 0.005)
        self.robot = _SimRobot()
        self.session = self.robot.session
        self.epoch = 1
        self.pushed = 0.0
        # The table starts in front of where the arm rests.
        self.over = False
        self.closed_at: list[float] = []
        self.planned: list[float] = []
        self._rng = np.random.default_rng(1)
        self._last = np.zeros(14)
        self._way = np.zeros(14)
        self._jaws = 1.0
        self.robot.backend.contact_torques = self.torques
        self.session.measured_grip = lambda: (self._jaws, 1.0)
        set_grip, plan = self.session.set_grip, self.session.plan_reaching

        def grip(arm: str, opening: float) -> Any:
            self._jaws = opening
            if opening <= 0.05:
                above = self.tips_z() - self.top
                self.closed_at.append(above)
                round_it = -0.001 <= above < self.part[0] - 0.001
                self._jaws = (self.part[1] if round_it else 0.003) / PARALLEL.gap_m
            return set_grip(arm, opening)

        def plan_reaching(targets: Any, *args: Any, **kw: Any) -> Any:
            self.planned.append(float(targets["left"][0][2]) - PAST)
            return plan(targets, *args, **kw)

        self.session.set_grip = grip
        self.session.plan_reaching = plan_reaching
        self.tools = RobotTools(lambda: self.session, self, grip_s=0.05)

    def torso_from_scene(self) -> np.ndarray:
        return self.robot.torso.torso_from_scene()

    def obstacles(self) -> None:
        return None

    def tips_z(self) -> float:
        return float(self.robot.tip()[2]) - PAST

    def torques(self) -> tuple[np.ndarray, None]:
        q = np.asarray(self.session.current_q(), np.float64)
        step = q - self._last
        self._last = q
        self._way = np.where(np.abs(step) > 1e-6, np.sign(step), self._way)
        kin = self.robot.planner.kinematics
        frames = kin.frames(q[:7], "left")
        deep = self.top - (float(frames.tip[0][2]) - PAST) if self.over else 0.0
        push = self.STIFF * max(0.0, deep)
        self.pushed = max(self.pushed, push)
        out = self._way[:7] * self.FRICTION + self._rng.normal(0, self.noise, 7)
        return out - frames.jacobian(frames.tip[0])[2] * push, None

    def pick(self, x: float, height: float, width: float) -> dict[str, Any]:
        """Line up over a part at ``x`` and go in; the result."""
        top = np.array([x, 0.25, self.SEEN + height])
        half = np.array([0.0, width / 2.0, 0.0])
        self.part = (height, width)
        chosen = self.tools.grasp_at(
            top, top - half, top + half, arm="left", surface=height
        )
        opening = self.tools._pick_opening(self.session, chosen)  # noqa: SLF001
        self.tools.move_to("left", *chosen.grasp.approach, grip=opening)
        self.over, self.pushed = True, 0.0
        self.planned.clear()
        to_scene = np.linalg.inv(self.torso_from_scene())
        return self.tools._go_in(chosen, {}, [], to_scene, servo=None)  # noqa: SLF001

    def close(self) -> None:
        self.robot.close()


def test_a_screw_is_picked_off_a_table_2_cm_higher_than_it_was_seen() -> None:
    bench = _Bench(top=_Bench.SEEN + 0.02)
    try:
        out = bench.pick(0.30, 0.005, 0.005)
        assert out["touched"] is True and out["holding"] == "yes", out
        # It stopped at a light push: the guard's 6 Nm is 12 N or more here.
        assert 3.0 < bench.pushed < 9.0, bench.pushed
        # The fingers closed clear of the table, under the screw's middle.
        assert 0.0005 < bench.closed_at[-1] < 0.0035, bench.closed_at
        # What the arm found is kept, and tells how far off it was.
        assert out["surface_off_cm"] == pytest.approx(2.0, abs=0.2)

        # The next part is 2.5 cm tall. The fingers go straight to 6 mm above
        # the table, and nothing touches.
        out = bench.pick(0.36, 0.025, 0.025)
        assert "touched" not in out and out["holding"] == "yes", out
        assert bench.pushed == 0.0
        assert bench.closed_at[-1] == pytest.approx(feel.CLEAR_TALL_M, abs=0.002)
        # No move aimed under what was touched.
        assert min(bench.planned) > bench.top - 0.001, bench.planned
        # Every descent's readings are kept with its move, to set the
        # threshold from data.
        felt = [
            s["felt"]
            for s in map(_unpickled, sorted(agent_robot.MOVES_DIR.glob("*.pkl")))
            if "felt" in s
        ]
        assert felt and felt[-1].shape[1] == 11
    finally:
        bench.close()


def _unpickled(path: Path) -> dict[str, Any]:
    import pickle

    return pickle.loads(path.read_bytes())


def test_a_descent_in_free_air_is_not_taken_for_a_touch() -> None:
    """Friction as it sets off and noisy joints alone end no descent. The
    table is a little lower than it was seen: a thin part's pick feels its
    way down to it, and a height that turned out wrong is forgotten."""
    bench = _Bench(top=_Bench.SEEN - 0.004, noise=0.4)
    try:
        out = bench.pick(0.30, 0.025, 0.025)
        assert "touched" not in out and out["holding"] == "yes", out
        out = bench.pick(0.34, 0.005, 0.005)
        assert out["touched"] is True and out["holding"] == "yes", out
        assert bench.pushed < 9.0

        # Further along the table drops 1.2 cm: aiming by the last contact, a
        # tall part is missed without a touch. The next pick starts over.
        bench.top -= 0.012
        bench.part = (0.005, 0.005)
        kept = bench.tools.touched._all()  # noqa: SLF001
        assert len(kept) == 1
        bench.session.measured_grip = lambda: (0.003 / PARALLEL.gap_m, 1.0)
        out = bench.pick(0.38, 0.025, 0.025)
        assert out["holding"] == "no"
        assert bench.tools.touched._all() == []  # noqa: SLF001
    finally:
        bench.close()


class _Levers:
    """An arm whose joints each carry some of an upward push."""

    LEVER = np.array([0.1, 0.4, 0.05, 0.3, 0.02, 0.1, 0.0])

    def frames(self, q: np.ndarray, side: str) -> Any:
        from types import SimpleNamespace

        J = np.zeros((6, 7))
        J[2] = self.LEVER
        tip = (np.array([0.4, 0.2, float(q[0])]), np.eye(3))
        return SimpleNamespace(tip=tip, jacobian=lambda p: J)


def _descend(push: Any, *, joint: Any = None, seconds: float = 4.0) -> float | None:
    """Come down at 1 cm/s at 50 Hz; the push (N) at which it was felt."""
    now = [0.0]
    rng = np.random.default_rng(0)

    def read() -> np.ndarray:
        r = rng.normal(0.3, 0.1, 7) - _Levers.LEVER * push(now[0])
        if now[0] < 0.1:
            r += 1.0  # friction before it sets off
        if joint is not None:
            r[joint] = np.nan
        return r

    felt = feel.Feel(_Levers(), "left", UP, read)
    while now[0] < seconds:
        if felt.update(np.array([0.3 - 0.01 * now[0], 0, 0, 0, 0, 0, 0]), now[0]):
            return float(push(now[0]))
        now[0] += 0.02
    return None


def test_a_push_is_felt_whether_it_comes_fast_or_creeps() -> None:
    def ramp(rate: float) -> Any:
        return lambda t: max(0.0, t - 1.5) * rate

    assert _descend(lambda t: 0.0) is None
    # A hard table, and one joint that reports no torque.
    assert 4.0 < _descend(ramp(25.0)) < 8.0
    assert 4.0 < _descend(ramp(25.0), joint=3) < 8.0
    # So slow that the moving baseline follows it: the first one doesn't.
    assert 4.0 < _descend(ramp(2.5), seconds=6.0) < 8.0
    # A push the other way (something hooked) is the guard's to see.
    assert _descend(lambda t: -ramp(25.0)(t)) is None


def test_the_heights_an_arm_touched_at_are_kept_per_arm_and_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(feel, "_STARTED", 0.5)
    heights = feel.Heights(lambda: tmp_path / "heights.json")

    def touch(x: float, z: float, seen: float = 0.790, **kw: Any) -> feel.Contact:
        c = feel.Contact("left", [x, 0.0, z], seen, 5, "v2", **kw)
        heights.add(c)
        return c

    # Recorded: the left arm's contacts and where the table was seen.
    touch(0.88, 0.834, 0.7926, time=1.0)
    second = touch(0.84, 0.827, 0.7926, time=2.0)
    at = np.array([0.85, 0.0, 0.79])
    assert second.error == pytest.approx(0.034, abs=1e-3)
    # The nearest contact, the latest of those about as near.
    assert heights.near("left", at, 0.788, 5, "v2") == second
    # Not for the other arm, another calibration, a scene that started over,
    # another surface or a place far away.
    assert heights.near("right", at, 0.79, 5, "v2") is None
    assert heights.near("left", at, 0.79, 5, "v3") is None
    assert heights.near("left", at, 0.79, 6, "v2") is None
    assert heights.near("left", at, 0.83, 5, "v2") is None
    assert heights.near("left", at + [0.5, 0, 0], 0.79, 5, "v2") is None
    # Nor after a restart, when the scene's epochs count from zero again.
    monkeypatch.setattr(feel, "_STARTED", 2.5)
    assert heights.near("left", at, 0.788, 5, "v2") is None
    for n in range(20):
        touch(0.84, 0.82, time=3.0 + n)
    assert len(heights._all()) == feel.HEIGHTS_KEPT  # noqa: SLF001


def test_the_closing_height_and_the_touch_threshold_stay_in_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Recorded: a screw's height read as 1.4 mm and as 16.5 mm.
    for height in (0.0014, 0.0165):
        assert feel.clearance(height, 0.0085) == pytest.approx(0.0025)
    assert feel.clearance(0.004, 0.006) == 0.002  # half the part
    assert feel.clearance(0.05, 0.03) == agent_robot.PICK_CLEAR_M
    assert feel.touch_force() == feel.TOUCH_FORCE_N
    for asked, given in (("3", 3.0), ("50", 8.0), ("0", 2.0), ("x", 4.0), ("nan", 4.0)):
        monkeypatch.setenv(feel.TOUCH_FORCE_ENV, asked)
        assert feel.touch_force() == given


# -- what the jaws hold -----------------------------------------------------------------


def test_one_odd_empty_close_does_not_turn_nothing_into_a_hold() -> None:
    """Recorded: the left jaws stopped 3.06 mm apart on nothing. Their
    lowest empty reading was 0.98 mm, so that read as a hold."""
    for readings in (
        [0.00269, 0.00098],
        [0.00269, 0.00098, 0.00222],
        [0.00222, 0.0072, 0.00765, 0.00315, 0.00318, 0.00269, 0.00098],
    ):
        at = hold.empty(readings)
        assert at[0] == pytest.approx(0.003, abs=5e-4)
        assert _holding(0.00306, 0.008, 0.00306, at)["holding"] == "no"
        # The same screw between the jaws reads as held.
        assert _holding(0.0072, 0.008, 0.0072, at)["holding"] == "yes"
    # A wire as thin as the empty reading can't be told from nothing.
    assert hold.judge(0.003, 0.003, hold.empty([])) == ("unsure", "thin")
    assert hold.judge(0.0037, 0.008, hold.empty([])) == ("unsure", "thin")
    assert hold.judge(0.005, None, hold.empty([])) == ("unsure", "thin")


def test_a_grip_wider_than_the_part_is_a_poor_one() -> None:
    """Recorded: jaws 2.4 cm apart on resistors 1.7 and 1.8 cm wide were on
    their tabs, and two of the three slipped on the way."""
    at = hold.empty([])
    for width in (0.017, 0.018):
        out = _holding(0.024, width, 0.024, at)
        assert out["holding"] == "yes" and out["grip"] == "poor"
        assert "pick it again" in out["check"]
    assert "grip" not in _holding(0.018, 0.018, 0.018, at)
    grip = hold.Grip(0.024, 0.017, "yes")
    assert hold.lost(grip, 0.003, at) and hold.lost(grip, 0.015, at)
    assert not hold.lost(grip, 0.0225, at)


def test_a_part_that_drops_on_the_way_is_not_placed(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    for name, when, where in (
        ("red block", 2, "on the way to bin"),
        # Up, across, down: the first goes up to where the rim shows.
        ("green block", 4, "above bin, before the jaws opened"),
    ):
        assert flow.pick_item(tools, space, name)[1]["ok"]
        grips, done = len(session.grips), len(session.moves)
        execute = session.execute

        def slips(plan_id: int, **kw: Any) -> Any:
            out = execute(plan_id, **kw)
            if len(session.moves) - done >= when - 1:  # noqa: B023
                session.measured[0] = 0.003 / PARALLEL.gap_m
            return out

        session.execute = slips
        _, out = flow.place_in(tools, space, "bin")
        session.execute = execute
        assert out["ok"] is False and out["holding"] == "no", out
        assert out["lost"] == where and name in out["stopped"]
        assert "survey it again" in out["next"]
        assert space.get(name).status == ws.MISSING
        # The jaws never opened: nothing was let go over the bin.
        assert len(session.grips) == grips
        tools.grip("left", 1.0)


def test_an_unsure_hold_is_looked_at_before_it_is_placed(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    chat, session, desk = _desk_chat(finder, tmp_path)
    call = {
        name: (lambda args, t=tool: asyncio.run(t.handler(args)))
        for name, tool in _tools_of(chat).items()
    }
    from tests.test_agent_flow import THINGS

    call["survey"]({"things": THINGS, "fresh": True})
    # The jaws stop a hair above where they stop on nothing.
    close = desk.close

    def barely() -> float:
        return 0.0045 / PARALLEL.gap_m if close() else 0.0

    desk.close = barely
    out = _json(call["pick_and_place"]({"item": "red block", "container": "bin"}))
    assert out["ok"] is False and out["pick"]["holding"] == "unsure", out
    assert "seen_held" in out["next"] and "place" not in out
    assert chat.workspace.get("red block").status == ws.ON_DESK
    # Placing without having looked is refused, and nothing moves.
    moves = len(session.moves)
    out = _json(call["place_in"]({"container": "bin", "arm": "left"}))
    assert out["ok"] is False and out["holding"] == "unsure", out
    assert len(session.moves) == moves
    # It saw the block between the fingers.
    args = {"container": "bin", "arm": "left", "seen_held": True}
    out = _json(call["place_in"](args))
    assert out["ok"] is True and out["held_when_opened"] == "yes", out
    assert out["item"] == "red block" and desk.where()["red"] == "bin"
    assert chat.workspace.get("red block").status == "placed in bin"


def test_letting_go_of_nothing_by_hand_places_nothing(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, session, _desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    session.measured[0] = 0.003 / PARALLEL.gap_m  # it fell since
    tools.grip("left", 0.5)
    said = flow.note_grip(tools, space, "left", closed=False)
    assert said == "red block: missing"


# -- room to open -----------------------------------------------------------------------


def test_the_fingers_are_where_the_urdf_has_them() -> None:
    stroke = PARALLEL.gap_m
    for side in ("left", "right"):
        for opening in (0.0, 1.0):
            joints = {
                f"{s}_finger_1_joint": opening * stroke / 2 for s in ("left", "right")
            }
            reach, ends = _gripper_extent("parallel", "v2", side, joints)
            assert -jaws.FINGERS[0][0] == pytest.approx(reach - 0.145, abs=1e-3)
            for low, high in ends:
                inner, outer = sorted((abs(low), abs(high)))
                assert inner == pytest.approx(opening * stroke / 2, abs=1e-3)
                assert outer - inner <= jaws.FINGERS[0][2]


def _box(width: float, length: float, rim: float = 0.047) -> ws.Item:
    """A box 0.4 m ahead, its short side along x, on a desk 0.2 high."""
    return ws.Item(
        name="white box",
        kind="container",
        scene=[0.4, 0.2, 0.2 + rim],
        height=rim,
        axes=[[width / 2, 0, 0], [0, length / 2, 0]],
    )


def test_the_jaws_open_along_the_box_and_within_its_walls() -> None:
    """Recorded: over a box whose opening is 8.0 by 11.4 cm the jaws opened
    all the way, to 9.5 cm, and pushed it."""
    box = _box(0.080, 0.114)
    walls = ws.wall_points(box, np.eye(4))
    at = ws.opening(box, np.eye(4))
    held = ws.Item(name="resistor", scene=[0, 0, 0], width=0.017, length=0.05)
    q = flow._turn_over(at, held, [0.0, 0.0, 0.0, 1.0])  # noqa: SLF001
    along = quat_axes(q)[0]
    assert abs(along[1]) > 0.99  # along the 11.4 cm side
    # 3 cm over the rim, where the arm may really be at the rim.
    tip = at["centre"] + UP * (0.03 + PAST)

    def room(x: np.ndarray, want: float) -> float:
        R = np.column_stack([x, np.cross(UP, x), UP])
        return jaws.room(
            tip, R, 0.095, 0.017, want, walls,
            clear=jaws.WALL_CLEAR_M, below=flow.RIM_CLEAR_M,
        )  # fmt: skip

    short = np.array([1.0, 0.0, 0.0])
    assert room(along, 0.017 + jaws.RELEASE_M) == pytest.approx(0.037)
    assert room(along, 0.095) < 0.09
    assert room(short, 0.095) < 0.065
    # Something longer than the box is wide goes in the other way round.
    held.length = 0.10
    q = flow._turn_over(at, held, [0.0, 0.0, 0.0, 1.0])  # noqa: SLF001
    assert abs(quat_axes(q)[0][0]) > 0.99


def test_a_place_opens_only_to_let_go_and_rises_first_without_room(
    finder: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools, session, desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    assert flow.pick_item(tools, space, "red block")[1]["ok"]
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is True and "limited" not in out, out
    # 2 cm wider than the block, not all the way.
    assert session.grips[-1][1] * 9.5 == pytest.approx(1.45 + 2.0, abs=0.1)

    # A slot too narrow for the fingers with a block across it: the gripper
    # goes up until the walls are out of the way, then opens.
    u, v = space.get("bin").axes
    short = u if np.linalg.norm(u) < np.linalg.norm(v) else v
    other = v if short is u else u
    slot = [(np.asarray(short) * 0.5).tolist(), other]
    space.update("bin", axes=slot)
    # The wrist camera would measure the bin as it is.
    monkeypatch.setattr(flow, "_see_rim", lambda *a: (None, "not looked"))
    assert flow.pick_item(tools, space, "green block")[1]["ok"]
    session.moves.clear()
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is True, out
    assert any(s.startswith("rose, for room") for s in out["steps"]), out["steps"]
    rim = space.get("bin").scene[2]
    heights = [m[1][2] - PAST - rim for m in session.moves]
    assert any(h == pytest.approx(flow.RIM_CLEAR_M + 0.005, abs=1e-3) for h in heights)
    assert session.grips[-1][1] * 9.5 == pytest.approx(1.45 + 2.0, abs=0.1)


def test_the_jaws_do_not_open_into_a_wall(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, session, desk = _world(finder)
    box = _box(0.080, 0.114)
    walls = ws.wall_points(box, np.eye(4))
    tools.keep_out = lambda: walls
    x = axes_quat(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), UP)
    session.measured[0] = session.grip_now[0] = 0.0
    edge = 0.4 - 0.040 - ws.WALL_M  # the wall's near side along x

    # Beside the box, 3 cm from its wall: it opens as far as that leaves.
    session.tip = {"position": [edge - 0.03, 0.2, 0.22], "quaternion": x}
    out = tools.grip("left", 1.0)
    assert "next to it" in out["limited"]
    assert session.grips[-1][1] * 0.095 == pytest.approx(0.02, abs=0.003)
    # Right against it: refused, with what to do.
    session.measured[0] = session.grip_now[0] = 0.0
    session.tip = {"position": [edge - 0.015, 0.2, 0.22], "quaternion": x}
    grips = len(session.grips)
    with pytest.raises(AgentError, match="Raise the gripper"):
        tools.grip("left", 1.0)
    assert len(session.grips) == grips
    # A line-up from there goes first and opens where there is room.
    session.grips.clear()
    tools.move_to("left", [0.2, 0.2, 0.35], x, grip=0.4)
    assert session.plan_grips[-1] is None and session.grips == [
        ("left", pytest.approx(0.4))
    ]
    # A pick whose finger would land on the wall is refused before it moves.
    session._quat = x  # noqa: SLF001
    top = np.array([edge - 0.022, 0.2, 0.22])
    half = np.array([0.01, 0.0, 0.0])
    chosen = tools.grasp_at(top, top - half, top + half, arm="left", surface=0.02)
    with pytest.raises(AgentError, match="wall of a container"):
        tools._pick_opening(session, chosen)  # noqa: SLF001
