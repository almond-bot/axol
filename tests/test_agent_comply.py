"""Moves by feel: the force estimate, the loop and its limits, on a simulated
arm with the robot's friction, noise and softness (``tests/contact_lab.py``)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from almond_axol.agent import comply, force
from almond_axol.agent.comply import (
    HARD_FORCE_N,
    Arc,
    Limits,
    Line,
    Motion,
    Press,
    Soft,
    Spiral,
    Swing,
    Turn,
    Until,
)
from almond_axol.agent.contact import Feeler, _onset
from tests import contact_cases as cases
from tests.contact_lab import DOWN, Lab, planner

X, Y, Z = np.eye(3)
DESK = (0.45, 0.10, 0.35)
BOX = mujoco.mjtGeom.mjGEOM_BOX


def desk(gap: float, *, half: float = 0.2, at: Any = (0.0, 0.0)) -> Any:
    def world(spec: Any, lab: Lab) -> None:
        spec.worldbody.add_geom(
            type=BOX, size=(half, half, 0.02),
            pos=lab.p0 + np.array([at[0], at[1], -gap - 0.02]),
        )  # fmt: skip

    return world


# -- the estimate ----------------------------------------------------------------


def _pushed(q: np.ndarray, push: np.ndarray, moment: np.ndarray) -> np.ndarray:
    frames = planner().kinematics.frames(q, "left")
    J = frames.jacobian(np.asarray(frames.tip[0]))
    return -J.T @ np.concatenate([push, moment])


def test_the_residuals_of_a_push_give_the_push_back() -> None:
    lab = Lab(DESK, noise=0.0)
    q = lab.q0[:7]
    for push in (X * 8, -Y * 6, Z * 10, X * 4 + Z * 5):
        w = force.Wrench(lab.kin, "left", friction=np.zeros(7))
        for k in range(10):
            w.feed(q, np.zeros(7), 0.02 * k)
        assert w.zero()
        for k in range(10, 40):
            w.feed(q, _pushed(q, push, np.zeros(3)), 0.02 * k)
        assert w.reading is not None
        size = float(np.linalg.norm(push))
        told, sd = w.reading.along(push / size)
        assert told == pytest.approx(size, rel=0.15)
        assert 0.1 < sd < 3.0
        # What no push explains stays small.
        assert np.abs(w.reading.leftover).max() < 0.5


def test_friction_turns_round_with_the_joint_and_is_taken_out() -> None:
    kin = planner().kinematics
    lab = Lab(DESK, noise=0.0)
    q = lab.q0[:7].copy()
    rub = force.FRICTION_NM
    w = force.Wrench(kin, "left")
    t = 0.0
    for k in range(80):
        way = 1.0 if k < 40 else -1.0
        q = q + way * 0.0006
        w.feed(q, rub * way, t)
        t += 0.02
        if k == 35:
            assert w.zero()
    assert w.reading is not None
    # Without following it, 1.1 Nm turned round at shoulder 1 alone is 5 N.
    assert float(np.linalg.norm(w.reading.force)) < 1.5


def test_a_bad_reading_is_not_used() -> None:
    lab = Lab(DESK)
    w = force.Wrench(lab.kin, "left")
    q = lab.q0[:7]
    assert not w.feed(q, np.full(7, np.nan), 0.0)
    assert not w.feed(np.full(7, np.nan), np.zeros(7), 0.0)
    one = np.zeros(7)
    one[2] = np.nan  # one joint that doesn't report is done without
    assert w.feed(q, one, 0.0)


def test_the_resolution_says_what_a_posture_can_tell() -> None:
    lab = Lab(DESK)
    told = force.resolution(lab.kin, "left", lab.q0[:7])
    assert set(told) == {"closing", "across", "along", "twist"}
    assert all(0.5 < told[k] < 5.0 for k in ("closing", "across", "along"))


def test_the_start_of_a_push_is_found_in_noise() -> None:
    rng = np.random.default_rng(0)
    far = np.linspace(0.0, 0.012, 60)
    push = np.maximum(0.0, far - 0.008) * 900.0 + 0.3 * rng.normal(size=60)
    begin, sd = _onset(far, push)
    assert begin == pytest.approx(0.008, abs=0.0008)
    assert 0.0 < sd < 0.002


# -- paths ------------------------------------------------------------------------


def test_the_paths_go_where_they_say() -> None:
    R = DOWN
    arc = Arc((0.0, 0.0, 0.0), Z, math.pi / 2)
    arc.begin(np.array([0.3, 0.0, 0.1]), R)
    assert arc.length == pytest.approx(0.3 * math.pi / 2)
    p, turned = arc.pose(arc.length)
    assert p == pytest.approx([0.0, 0.3, 0.1])
    assert turned @ R.T @ X == pytest.approx(Y, abs=1e-9)
    assert arc.tangent(0.0) == pytest.approx(Y)
    spiral = Spiral(Z, 0.001, 0.004)
    spiral.begin(np.zeros(3), R)
    trail = np.array([spiral.pose(s)[0] for s in np.linspace(0, spiral.length, 4000)])
    assert np.linalg.norm(trail[-1]) == pytest.approx(0.004, rel=0.01)
    # Nowhere within its reach is further from it than half its pitch.
    for at in ((0.002, 0.001), (-0.0015, 0.002), (0.0, -0.003)):
        assert np.linalg.norm(trail[:, :2] - at, axis=1).min() < 0.0006
    turn = Turn(Z, -math.pi, pitch=0.002)
    turn.begin(np.zeros(3), R)
    assert turn.turns and turn.length == pytest.approx(math.pi)
    assert turn.tangent(0.0) == pytest.approx(-Z)


def test_a_swing_learns_the_way_and_the_hinge() -> None:
    swing = Swing(-X, 1.0, angle=math.radians(60), turn=False)
    hinge, radius = np.array([0.5, -0.3, 0.2]), 0.3
    start = hinge + radius * Y
    swing.begin(start, DOWN)
    for a in np.arange(0.0, 1.2, 0.004):
        at = hinge + radius * np.array([-math.sin(a), math.cos(a), 0.0])
        swing.moved(at, DOWN, None)
        if swing.length < 1.0:
            break
    assert math.degrees(a) == pytest.approx(60, abs=4)
    found = swing.hinge()
    assert found is not None
    assert found["radius"] == pytest.approx(radius, abs=0.003)
    assert found["centre"] == pytest.approx(hinge, abs=0.003)
    assert abs(found["axis"] @ Z) > 0.999


# -- what ends a move ---------------------------------------------------------------


def test_it_pushes_as_hard_as_asked_and_no_harder() -> None:
    lab = Lab(DESK, world=desk(0.03), seed=1)
    hardest = [0.0]
    lab.forces.append(
        lambda lab: hardest.append(max(hardest.pop(), lab.touching("tool")))
    )
    r = lab.comply(Motion(Line(-Z, 0.08), force=6.0, until=[Until("force")]))
    assert r.ended == "force" and not r.trouble
    assert r.moved == pytest.approx(0.03, abs=0.004)
    assert r.force >= 5.9 and hardest[0] < 10.0
    assert 2 <= len(r.profile) <= comply.PROFILE_POINTS
    # It stopped pushing, and tells the control loop it is done.
    assert lab.touching("tool") < 4.5
    assert lab.controller.contact_allowed("left") is None


def test_a_touch_ends_it_lightly() -> None:
    lab = Lab(DESK, world=desk(0.03), seed=2)
    r = lab.comply(Motion(Line(-Z, 0.08), speed=0.01, until=[Until("contact")]))
    assert r.ended == "contact" and r.peak < 5.0


def test_the_end_of_the_way_the_time_and_a_camera_end_it() -> None:
    lab = Lab(DESK, seed=3)
    r = lab.comply(Motion(Line(X, 0.04), speed=0.03))
    assert r.ended == "end" and r.moved == pytest.approx(0.04, abs=0.002)
    assert lab.tip - lab.p0 == pytest.approx([0.04, 0, 0], abs=0.004)
    r = lab.comply(Motion(Line(-X, 0.2), speed=0.01, until=[Until("time", 1.0)]))
    assert r.ended == "time" and r.moved < 0.02
    looks: list[int] = []

    def lamp() -> str | None:
        looks.append(1)
        return "the lamp is on" if len(looks) > 30 else None

    r = lab.comply(Motion(Line(X, 0.2), speed=0.02, until=[Until("seen", check=lamp)]))
    assert r.ended == "seen" and r.seen == "the lamp is on"


def test_going_back_ends_where_it_began() -> None:
    lab = Lab(DESK, world=desk(0.03), seed=4)
    start = lab.tip
    r = lab.comply(
        Motion(Line(-Z, 0.08), force=5.0, until=[Until("force")], then="back")
    )
    assert r.ended == "force" and r.backed
    assert float(np.linalg.norm(lab.tip - start)) < 0.005
    assert lab.touching("tool") == 0.0


def test_resistance_that_ends_and_a_thing_that_is_stuck() -> None:
    def block(spec: Any, lab: Lab) -> None:
        body = spec.worldbody.add_body(name="block", pos=lab.p0 + X * 0.03)
        body.add_joint(
            type=cases.SLIDE, axis=X, name="block", frictionloss=4.0, damping=2
        )
        body.add_geom(type=BOX, size=(0.005, 0.03, 0.03), mass=0.2)

    lab = Lab(DESK, world=block, seed=5)

    def gone(lab: Lab) -> None:
        if lab.joint("block") > 0.02:  # it falls off the table
            lab.model.dof_frictionloss[lab.model.joint("block").dofadr[0]] = 0.0
            lab.data.qfrc_applied[lab.model.joint("block").dofadr[0]] = 5.0

    lab.forces.append(gone)
    r = lab.comply(Motion(Line(X, 0.12), force=8.0, until=[Until("free")]))
    assert r.ended == "free" and lab.joint("block") > 0.02

    lab = Lab(DESK, world=desk(0.02), seed=6)
    r = lab.comply(Motion(Line(-Z, 0.08), force=5.0, until=[Until("stuck")]))
    assert r.ended == "stuck" and r.peak < 8.0


def test_a_press_follows_the_surface_and_tells_its_edge() -> None:
    lab = Lab(DESK, world=desk(0.01, half=0.06), seed=7)
    r = lab.comply(
        Motion(
            Line(Y, 0.15), speed=0.03, force=8.0, press=Press(-Z, 4.0, 0.04),
            until=[Until("deep", 0.004)],
        )
    )  # fmt: skip
    assert r.ended == "seated"
    assert 0.055 < r.moved < 0.085


# -- the limits -----------------------------------------------------------------------


def test_nothing_raises_the_limits(monkeypatch: Any) -> None:
    assert Limits(force_n=500.0, speed=9.0).force_n == HARD_FORCE_N
    assert Limits(force_n=500.0, speed=9.0).speed == comply.MAX_SPEED
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            Limits(force_n=bad)

    def setting(value: Any) -> None:
        store = SimpleNamespace(
            snapshot=lambda: {"values": {comply.FORCE_SETTING: value}}
        )
        monkeypatch.setattr("almond_axol.settings.load_store", lambda **_k: store)

    setting(None)
    assert comply.limits().force_n == comply.DEFAULT_FORCE_N
    setting(18)
    assert comply.limits().force_n == 18.0
    for value, want in ((400, HARD_FORCE_N), ("x", 10.0), (-3, 10.0), (math.nan, 10.0)):
        setting(value)
        assert comply.limits().force_n == want
    lab = Lab(DESK, world=desk(0.02), seed=8)
    hardest = [0.0]
    lab.forces.append(
        lambda lab: hardest.append(max(hardest.pop(), lab.touching("tool")))
    )
    r = lab.comply(
        Motion(Line(-Z, 0.08), force=90.0, speed=1.0, until=[Until("force")]),
        most=Limits(force_n=8.0),
    )
    assert r.limited == 8.0 and r.ended == "force" and hardest[0] < 14.0


def test_the_limits_setting_is_declared() -> None:
    from almond_axol.serve.settings import SETTINGS

    known = {s.key: s for c in SETTINGS for s in c.settings}
    setting = known[comply.FORCE_SETTING]
    assert setting.default == comply.DEFAULT_FORCE_N
    assert setting.ui["max"] == HARD_FORCE_N


def test_the_control_loop_goes_limp_by_what_the_move_may_cause() -> None:
    from almond_axol.jog.controller import CONTACT_MAX_NM
    from almond_axol.teleop.page import TeleopArbiter

    arbiter = TeleopArbiter(planner)
    arbiter._page_owned = True  # noqa: SLF001
    arbiter._core = SimpleNamespace(config=SimpleNamespace(reset_torque_threshold=6.0))  # noqa: SLF001
    assert arbiter.move_contact_limits() == (None, None)
    arbiter.controller.allow_contact("left", 11.0)
    assert arbiter.move_contact_limits() == (11.0, None)
    arbiter.controller.allow_contact("left", 500.0)
    assert arbiter.move_contact_limits() == (CONTACT_MAX_NM, None)
    arbiter.controller.allow_contact("left", None)
    assert arbiter.move_contact_limits() == (None, None)
    # While a move in contact runs, the loop always has a limit.
    lab = Lab(DESK, world=desk(0.02), seed=9)
    lab.allowed.clear()
    lab.comply(Motion(Line(-Z, 0.08), force=5.0, until=[Until("force")]))
    said = [a for a in lab.allowed if a is not None]
    assert len(said) > 0.8 * len(lab.allowed) and max(said) <= CONTACT_MAX_NM


def test_lost_readings_stop_it_without_a_push() -> None:
    lab = Lab(DESK, world=desk(0.02), seed=10)
    lab.at.append((lab.time + 2.4, lambda: setattr(lab, "readings", False)))
    r = lab.comply(
        Motion(Line(-Z, 0.08), force=10.0, speed=0.01, until=[Until("force")])
    )
    assert r.ended == "lost" and r.trouble
    assert "readings stopped" in r.message
    lab = Lab(DESK, seed=10)
    lab.readings = False
    r = lab.comply(Motion(Line(-Z, 0.08)))
    assert r.ended == "lost" and r.moved == 0.0
    assert float(np.linalg.norm(lab.tip - lab.p0)) < 0.003


def test_torques_that_stand_still_are_no_readings(monkeypatch: Any) -> None:
    from almond_axol.servo import contact as servo_contact

    lab = Lab(DESK)
    arm = lab.arm()
    arm._robot = "hardware"  # noqa: SLF001
    clock = [10.0]
    monkeypatch.setattr(comply, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    said = np.ones(7)
    monkeypatch.setattr(servo_contact, "_residuals", lambda: (said, said))
    assert arm.residual() is not None
    clock[0] += 0.1
    assert arm.residual() is not None
    clock[0] += 0.1
    assert arm.residual() is None
    said[3] = 1.01
    assert arm.residual() is not None


def test_a_person_pushing_the_gripper_aside_stops_it() -> None:
    lab = Lab(DESK, seed=11)
    until = lab.time + 6.0

    def person(lab: Lab) -> None:
        if until - 4.5 < lab.time < until - 1.0:
            lab.push("tool", Y * 14.0)

    lab.forces.append(person)
    r = lab.comply(
        Motion(Line(-Z, 0.15), speed=0.01, force=5.0, until=[Until("force")])
    )
    assert r.ended == "side" and r.backed
    assert "sideways" in r.message


def test_a_hard_push_on_a_way_that_gives_way_stops_it_too() -> None:
    for path, soft in ((Swing(X, 0.15), []), (Line(X, 0.15), [Soft(Y), Soft(Z)])):
        lab = Lab(DESK, seed=11)
        start = lab.time
        lab.forces.append(
            lambda lab, start=start: lab.push("tool", Y * 30.0)
            if lab.time > start + 1.5
            else None
        )
        r = lab.comply(Motion(path, speed=0.01, soft=soft, gripped=True))
        assert r.ended == "side", r


def test_a_person_pushing_along_the_way_stops_it() -> None:
    lab = Lab(DESK, seed=12)
    start = lab.time
    lab.forces.append(
        lambda lab: lab.push("tool", -Z * 16.0) if lab.time > start + 2.0 else None
    )
    r = lab.comply(Motion(Line(-Z, 0.15), speed=0.01, until=[Until("force")]))
    assert r.ended == "pushed"


def test_a_push_on_the_arm_itself_lets_it_go_limp() -> None:
    lab = Lab(DESK, seed=13)
    start = lab.time

    def lean(lab: Lab) -> None:
        if lab.time > start + 2.0:
            lab.push("left_e2", np.array([0.0, 0.0, -40.0]))

    lab.forces.append(lean)
    arm = lab.arm()
    said: list[str] = []

    def limp(reason: str) -> bool:
        said.append(reason)
        arm.halt()
        return True

    arm.limp = limp
    r = comply.Comply(
        arm, Motion(Line(-Z, 0.15), speed=0.01, until=[Until("force")]),
        most=Limits(), clock=lab.clock, sleep=lab.sleep,
    ).run()  # fmt: skip
    assert r.ended in ("arm", "side", "force_limit", "pushed")
    assert r.trouble
    if r.ended == "arm":
        assert said


@pytest.mark.parametrize("when", [0.1, 1.5, 4.0, 5.2])
def test_stop_works_in_every_phase(when: float) -> None:
    """Before it moves, on the way, while it pushes, and on the way back."""
    lab = Lab(DESK, world=desk(0.02), seed=14)
    stop = {"on": False}
    lab.at.append((lab.time + when, lambda: stop.update(on=True)))
    r = lab.comply(
        Motion(
            Line(-Z, 0.08), speed=0.01, force=5.0, until=[Until("force")],
            hold_s=1.5, then="back",
        ),
        stopped=lambda: stop["on"],
    )  # fmt: skip
    assert r.ended == "stopped"
    # Held where it is, sent nowhere else.
    q = lab.measured_arms()
    assert q is not None
    assert np.abs(lab.current_q()[:7] - q[:7]).max() < 0.02
    at = lab.tip
    lab.run(1.0)
    assert float(np.linalg.norm(lab.tip - at)) < 0.004


def test_the_pages_stop_reaches_it() -> None:
    lab = Lab(DESK, seed=15)
    arm = lab.arm()
    arm.watch_stop()
    lab.at.append((lab.time + 1.5, lambda: lab.cancel()))
    r = comply.Comply(
        arm, Motion(Line(-Z, 0.15), speed=0.02), most=Limits(),
        stopped=lambda: arm.cancelled, clock=lab.clock, sleep=lab.sleep,
    ).run()  # fmt: skip
    arm.close()
    assert r.ended == "stopped" and r.moved < 0.05


def test_a_refused_command_ends_it() -> None:
    lab = Lab(DESK, seed=16)
    lab.at.append((lab.time + 1.0, lambda: setattr(lab, "limp_reason", "contact")))
    r = lab.comply(Motion(Line(-Z, 0.15), speed=0.02))
    assert r.ended == "refused" and "limp" in r.message


def test_what_slips_out_of_the_jaws_ends_it() -> None:
    lab = Lab(DESK, seed=17)
    start = lab.time
    lab.jaws = lambda sent: sent - (0.1 if lab.time > start + 1.5 else 0.0)
    r = lab.comply(Motion(Line(X, 0.15), gripped=True, holding=True))
    assert r.ended == "slipped" and r.trouble


def test_something_the_scene_shows_ends_it() -> None:
    lab = Lab(DESK, seed=18)
    r = lab.comply(
        Motion(Line(X, 0.15)),
        guards=[lambda q, sent: "A hand." if lab.time > 2.0 else None],
    )
    assert r.ended == "obstacle" and r.message == "A hand." and r.backed


def test_a_joint_at_its_limit_ends_it() -> None:
    lab = Lab(DESK, seed=19)
    r = lab.comply(Motion(Line(X, 0.6), speed=0.05, time_s=40))
    assert r.ended == "blocked" and "joint limit" in r.message


def test_an_error_never_leaves_the_arm_pushing() -> None:
    lab = Lab(DESK, world=desk(0.01), seed=20)

    def broken(_q: np.ndarray, _sent: np.ndarray) -> str | None:
        if lab.time > 2.5:
            raise RuntimeError("broken")
        return None

    with pytest.raises(RuntimeError):
        lab.comply(Motion(Line(-Z, 0.08), force=8.0), guards=[broken])
    q = lab.measured_arms()
    assert q is not None
    assert np.abs(lab.current_q()[:7] - q[:7]).max() < 0.02


def test_a_soft_axis_gives_way_and_a_held_one_does_not() -> None:
    def moved(soft: list[Soft]) -> float:
        lab = Lab(DESK, seed=21)
        start = lab.time
        lab.forces.append(
            lambda lab: lab.push("tool", Y * 5.0) if lab.time > start + 1.5 else None
        )
        r = lab.comply(Motion(Line(X, 0.08), speed=0.015, soft=soft))
        assert r.ended == "end"
        return float((lab.tip - lab.p0) @ Y)

    held, gave = moved([]), moved([Soft(Y, reach=0.02, spring=60.0)])
    assert abs(held) < 0.013
    assert gave > held + 0.004


# -- the tasks --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["button", "touch", "drawer", "door", "peg 1 mm", "stuck plate", "wipe", "set down"],
)  # fmt: skip
def test_the_tasks(name: str) -> None:
    """``tests/tools/contact_bench.py`` runs them all over many seeds."""
    ok, info = cases.CASES[name](2)
    assert ok, info
    if name == "touch":
        assert abs(info["error"]) < 0.0015
    if name == "peg 1 mm":
        assert info["error"] < 0.001


def test_a_place_found_is_where_the_joints_say() -> None:
    lab = Lab(DESK, world=desk(0.03), seed=22)
    feeler = Feeler(lab.arm(), most=Limits(), clock=lab.clock, sleep=lab.sleep)
    out = feeler.push(-Z, 0.08, speed=0.01, until=[Until("contact")])
    assert out.ok and out.found is not None
    found = out.found
    p, _ = lab.kin.frames(found.joints, "left").tip
    assert p == pytest.approx(found.position, abs=1e-5)
    assert float((lab.p0 - found.position) @ Z) == pytest.approx(0.03, abs=0.001)
    assert found.sd_m < 0.001
    # Sent there again, the arm comes back to it without feeling for it.
    assert np.abs(found.sent - found.joints).max() < 0.05


def test_a_part_aimed_right_goes_straight_in_and_is_seated() -> None:
    gap, deep, long = 0.015, 0.02, 0.03

    def tool(hand: Any) -> None:
        hand.add_geom(
            type=cases.CYL, size=(0.006, long / 2 + 0.005, 0), name="peg",
            pos=(0, 0, -long / 2 + 0.005),
        )  # fmt: skip

    def world(spec: Any, lab: Lab) -> None:
        cases._hole(spec, lab.p0 - Z * (long + gap), 0.008, deep, (0.0, 0.0))  # noqa: SLF001

    lab = Lab(DESK, tool=tool, world=world, seed=23)
    feeler = Feeler(
        lab.arm(), most=Limits(), offset=np.array([0, 0, -long]),
        clock=lab.clock, sleep=lab.sleep,
    )  # fmt: skip
    out = feeler.insert(-Z, deep, gap=gap + 0.003, clearance=0.004)
    assert out.ok and out.extra["straight_in"] and out.found is not None
    assert out.found.position[:2] == pytest.approx(lab.p0[:2], abs=0.0008)
    assert float((lab.p0 - lab.tip) @ Z) > gap + 0.7 * deep


def test_no_opening_is_said_and_nothing_is_forced() -> None:
    lab = Lab(DESK, world=desk(0.02), seed=24)
    feeler = Feeler(lab.arm(), most=Limits(), clock=lab.clock, sleep=lab.sleep)
    hardest = [0.0]
    lab.forces.append(
        lambda lab: hardest.append(max(hardest.pop(), lab.touching("tool")))
    )
    out = feeler.insert(-Z, 0.02, gap=0.03, reach=0.003, tries=2)
    assert not out.ok and out.say == "no_hole" and out.found is None
    assert hardest[0] < 14.0
    out = feeler.insert(Z, 0.01, gap=0.01, tries=1)
    assert not out.ok and out.say == "no_surface"
