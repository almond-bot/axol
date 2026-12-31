"""The servo against the sim Teleop table: perception, the loop, its stops.

The head camera renders the Teleop world (the office table with four
coloured items at TELEOP_START, as ``axol teleop --sim`` shows it), and a
segmenter that knows which box each pixel shows stands in for SAM 3. The
gripper here moves exactly as commanded and the clock is faked, so each run
is deterministic; ``tests/test_servo_jog.py`` drives the real Teleop jog.
"""

from __future__ import annotations

import functools
import math
import threading
import time

import numpy as np
import pytest

from almond_axol.servo.contact import TorqueContact
from almond_axol.servo.control import Servo, ServoConfig, ServoTarget
from almond_axol.servo.geometry import place_target, rotvec, turn_about
from almond_axol.servo.segmenter import ColourSegmenter, make_segmenter
from almond_axol.servo.sim import IdSegmenter, SimContact
from almond_axol.servo.sources import CloudSource
from almond_axol.servo.tracker import Tracker, decode
from almond_axol.servo.types import FramePacket, Prompt, TargetEstimate
from almond_axol.servo.worker import TrackerHandle
from tests.servo_sim import BLUE, DOWN, GREEN, RED, FakeClock, PointArm, sim_camera

UP = np.array([0.0, 0.0, 1.0])
DT = 0.02


def _setup(item: int = RED, *, fps: float = 15.0, segmenter=None):
    clock = FakeClock()
    camera = sim_camera(clock, fps=fps)
    seg = segmenter or IdSegmenter(camera)
    handle = TrackerHandle(lambda: seg, mode="inline")
    top = camera.box_top(item)
    prompt = Prompt(point=camera.pixel_of(top))
    return clock, camera, handle, prompt, top


def _run(servo: Servo, arm: PointArm, clock: FakeClock, *, during=None, limit_s=60.0):
    while clock.t < limit_s:
        result = servo.tick(clock.t)
        if result is not None:
            return result
        if during is not None:
            during(clock.t)
        arm.step(DT)
        clock.t += DT
    raise AssertionError("the servo never ended")


# -- perception ---------------------------------------------------------------------


def test_prompt_scales_pixel_centres() -> None:
    p = Prompt(point=(9.5, 4.5)).scaled(2.0, 2.0)
    assert p.point == (19.5, 9.5)
    with pytest.raises(ValueError):
        Prompt(point=(1.0, 2.0), text="cup")
    with pytest.raises(ValueError):
        Prompt()


def test_tracker_places_each_item_on_its_top() -> None:
    clock, camera, handle, _prompt, _top = _setup()
    seg = IdSegmenter(camera)
    tracker = Tracker(seg)
    frame = camera.render()
    for item in (RED, GREEN, BLUE):
        top = camera.box_top(item)
        est = tracker.start(frame, Prompt(point=camera.pixel_of(top)), UP)
        assert est.found, est.note
        assert np.linalg.norm(np.asarray(est.top) - top) < 0.012
        assert abs(np.asarray(est.normal) @ UP) > 0.95
    # The green box is 16 cm along x and 12 cm along y: the fingers close
    # across y.
    est = tracker.start(frame, Prompt(point=camera.pixel_of(camera.box_top(GREEN))), UP)
    assert abs(np.asarray(est.grasp_axis)[1]) > 0.9
    assert 0.09 < est.width_m < 0.14
    assert 0.13 < est.length_m < 0.18


def test_place_target_needs_depth() -> None:
    clock, camera, *_ = _setup()
    frame = camera.render()
    empty = np.zeros(frame.rgb.shape[:2], bool)
    assert place_target(empty, frame, UP) is None


def test_sim_camera_ids_are_the_renderers_boxes() -> None:
    """The ids come from the same pass as the depth: a box pixel is one the
    renderer drew as that box, and nothing else is."""
    from almond_axol.scene.sim import WorldRenderer

    clock, camera, *_ = _setup()
    frame = camera.render()
    ids = camera.ids(frame.seq)
    assert ids is not None and ids.shape == frame.depth.shape
    T_world_cam = camera.T_world_torso @ camera.T_torso_cam
    depth, rgb, boxes = WorldRenderer(camera.world).render_boxes(
        T_world_cam, camera.K, *camera.dims
    )
    assert np.array_equal(depth, frame.depth) and np.array_equal(rgb, frame.rgb)
    assert np.array_equal(boxes, ids)
    for item in (RED, GREEN, BLUE):
        shown = ids == item
        assert shown.sum() > 100
        assert np.all(frame.depth[shown] > 0)
        # The box's top, seen through the camera, lies where the ids say.
        x, y = camera.pixel_of(camera.box_top(item))
        assert ids[round(y), round(x)] == item


def test_sim_camera_frame_is_one_scene_when_a_box_moves_mid_render() -> None:
    """A box pushed while a frame renders (a test's pusher thread) doesn't
    mix the old depth with the new ids: the frame shows the scene as it was."""
    clock, camera, *_ = _setup()
    before = camera.render()
    shown = int((camera.ids(before.seq) == RED).sum())
    renderer = camera._renderer  # noqa: SLF001
    original = renderer.render_boxes
    moved = []

    def render_boxes(*args, **kwargs):
        if not moved:
            moved.append(True)
            camera.move_box(RED, 0.0, -0.03)
        return original(*args, **kwargs)

    renderer.render_boxes = render_boxes  # type: ignore[method-assign]
    during = camera.render()
    assert moved
    assert np.array_equal(during.depth, before.depth)
    assert int((camera.ids(during.seq) == RED).sum()) == shown
    after = camera.render()
    assert not np.array_equal(after.depth, before.depth)
    assert int((camera.ids(after.seq) == RED).sum()) > 0.8 * shown


def test_sim_camera_streams_frames_on_its_own_thread() -> None:
    """While streaming, ``latest`` hands out frames the camera's thread
    rendered (none rendered on the caller's), and stops with the block."""
    camera = sim_camera(time.monotonic, fps=200.0)
    caller = threading.get_ident()
    renderers: list[int] = []
    original = camera.render

    def render():
        renderers.append(threading.get_ident())
        return original()

    camera.render = render  # type: ignore[method-assign]
    assert camera.latest() is not None  # on the caller's thread
    assert renderers == [caller]
    with camera.streaming():
        end = time.monotonic() + 10.0
        packet = camera.latest()
        while (
            packet is None or packet.frame is None or packet.frame.seq < 3
        ) and time.monotonic() < end:
            time.sleep(0.01)
            packet = camera.latest()
        assert packet is not None and packet.frame is not None
        assert packet.frame.seq >= 3
        assert camera.ids(packet.frame.seq) is not None
    rendered = camera.rendered
    assert len(renderers) >= 4 and caller not in renderers[1:]
    # Back to rendering on demand, on the caller's thread.
    time.sleep(0.01)
    assert camera.latest() is not None
    assert camera.rendered == rendered + 1 and renderers[-1] == caller


def test_colour_segmenter_finds_and_follows_an_item() -> None:
    clock, camera, *_ = _setup()
    frame = camera.render()
    ids = camera.ids(frame.seq)
    seg = ColourSegmenter()
    got = seg.start(frame, Prompt(point=camera.pixel_of(camera.box_top(BLUE))))
    assert got.mask is not None
    truth = ids == BLUE
    overlap = (got.mask & truth).sum() / max(1, (got.mask | truth).sum())
    assert overlap > 0.7
    camera.move_box(BLUE, 0.03, 0.0)
    frame = camera.render()
    again = seg.track(frame)
    assert (
        again.mask is not None
        and (again.mask & (camera.ids(frame.seq) == BLUE)).sum() > 0
    )


def test_tracker_reprompts_from_the_last_box() -> None:
    clock, camera, *_ = _setup()

    class Forgetful(IdSegmenter):
        """Drops the target every other frame, like a tracker that loses it."""

        n = 0

        def track(self, frame):
            self.n += 1
            if self.n % 2 == 0:
                from almond_axol.servo.types import Segmentation

                return Segmentation(None, 0.0)
            return super().track(frame)

    seg = Forgetful(camera)
    tracker = Tracker(seg)
    tracker.start(
        camera.render(), Prompt(point=camera.pixel_of(camera.box_top(RED))), UP
    )
    tracker.update(camera.render())
    est = tracker.update(camera.render())
    assert est.found and est.reprompted


def test_cloud_packets_decode_to_torso_frames() -> None:
    from almond_axol.scene.clouds import encode_cloud
    from almond_axol.scene.views import encode_jpeg

    clock, camera, *_ = _setup()
    frame = camera.render()
    T_scene_torso = np.eye(4)
    T_scene_torso[:3, 3] = [1.0, 2.0, 0.5]
    T_scene_cam = T_scene_torso @ frame.T_torso_cam
    msg = encode_cloud(
        3, 7, 1.5, "overhead", frame.K, T_scene_cam, frame.depth,
        encode_jpeg(frame.rgb, quality=90)[0], frame.image_size,
    )  # fmt: skip

    class Hub:
        def latest_cloud(self, slot):
            return msg if slot == "overhead" else None

        def torso_from_scene(self):
            return np.linalg.inv(T_scene_torso)

    packet = CloudSource(Hub(), "overhead").latest()
    assert packet is not None and packet.key == (3, 7)
    assert CloudSource(Hub(), "left_arm").latest() is None
    decoded = decode(packet)
    assert np.allclose(decoded.T_torso_cam, frame.T_torso_cam, atol=1e-5)
    assert np.abs(decoded.depth - frame.depth).max() < 0.002
    assert decoded.rgb.shape == frame.rgb.shape


def test_estimates_round_trip_as_dicts() -> None:
    est = TargetEstimate(seq=3, t=1.0, found=True, top=[1.0, 2.0, 3.0])
    assert TargetEstimate.from_dict(est.to_dict()).top == [1.0, 2.0, 3.0]


def test_geometry_helpers() -> None:
    from almond_axol.servo.geometry import rodrigues

    R = rodrigues(np.array([0.0, 0.0, 1.0]), 0.3)
    assert np.allclose(rotvec(R), [0.0, 0.0, 0.3])
    assert abs(turn_about(UP, np.array([1.0, 0, 0]), np.array([-1.0, 0.1, 0]))) < 0.2


# -- the loop -----------------------------------------------------------------------


def _servo(arm, handle, camera, prompt, target, **kwargs):
    clock = kwargs.pop("clock")
    return Servo(arm, handle, camera, prompt, target, clock=clock, **kwargs)


def test_converges_on_a_static_item() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.03, -0.04, 0.15])
    target = ServoTarget(approach=UP, standoff_m=0.06)
    result = _run(_servo(arm, handle, camera, prompt, target, clock=clock), arm, clock)
    assert result.outcome == "done", result.message
    assert np.linalg.norm(arm.p - (top + UP * 0.06)) < 0.006
    assert arm.released and not arm.halted
    assert result.found >= 5 and result.estimate_hz is not None
    summary = result.summary()
    assert summary["result"] == "done" and "off_by_cm" in summary


def test_planned_goal_follows_an_item_moved_mid_servo() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.12])
    grasp = (top + UP * 0.02, DOWN)
    target = ServoTarget(approach=UP, pose=grasp)
    moved = []

    def push_it(t: float) -> None:
        if t >= 1.0 and not moved:
            camera.move_box(RED, 0.03, 0.02)  # 3 cm forward, 2 cm left
            moved.append(t)

    servo = _servo(arm, handle, camera, prompt, target, clock=clock)
    result = _run(servo, arm, clock, during=push_it)
    assert result.outcome == "done", result.message
    new_top = camera.box_top(RED)
    # Across the approach axis the gripper followed; along it, the plan.
    assert np.linalg.norm(arm.p[:2] - new_top[:2]) < 0.008
    assert abs(arm.p[2] - grasp[0][2]) < 0.006
    assert 0.03 < result.shift_m < 0.042


def test_turns_with_a_long_item() -> None:
    from almond_axol.servo.geometry import frame_from_axes

    clock, camera, handle, prompt, top = _setup(GREEN)
    # Long along x: the fingers close across y.
    start = frame_from_axes(np.array([0.0, 1.0, 0.0]), UP)
    arm = PointArm(top + [0.0, 0.0, 0.12], start)
    target = ServoTarget(approach=UP, pose=(top + UP * 0.1, start))
    config = ServoConfig(min_elongation=1.2)
    servo = _servo(arm, handle, camera, prompt, target, clock=clock, config=config)
    turned = []

    def turn_it(t: float) -> None:
        if t >= 0.5 and not turned:
            # Swap the box's sides: a quarter turn of its footprint.
            import dataclasses

            box = camera.world.boxes[GREEN]
            camera.world.boxes[GREEN] = dataclasses.replace(box, sx=box.sy, sy=box.sx)
            camera.move_box(GREEN, 0.0, 0.0)
            turned.append(t)

    result = _run(servo, arm, clock, during=turn_it)
    assert result.outcome == "done", result.message
    assert abs(abs(result.turn_deg) - 90.0) < 10.0
    # The fingers now close across x.
    assert abs(arm.R[:, 0] @ [1.0, 0.0, 0.0]) > 0.97


def test_stops_lost_when_the_item_vanishes() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.05, 0.2])
    target = ServoTarget(approach=UP, standoff_m=0.05)

    def hide(t: float) -> None:
        if abs(t - 0.6) < DT / 2:
            camera.hide_box(RED)

    config = ServoConfig(lost_s=1.0)
    servo = _servo(arm, handle, camera, prompt, target, clock=clock, config=config)
    result = _run(servo, arm, clock, during=hide)
    assert result.outcome == "lost"
    assert arm.halted
    assert 1.5 < result.duration_s < 2.0


class _Slow:
    """A tracker that takes ``look_s`` for a frame, as SAM 3 does. ``misses``
    are the looks (counted from 0) that don't show the target."""

    error = None
    info = None

    def __init__(self, handle, clock, look_s: float, misses=()) -> None:
        self.handle, self.clock, self.look_s = handle, clock, look_s
        self.misses, self.looks = set(misses), 0
        self.ready: float | None = None

    @property
    def busy(self) -> bool:
        return self.ready is not None

    def begin(self, *args) -> None:
        self.handle.begin(*args)
        self.ready = self.clock.t + self.look_s

    def push(self, packet) -> None:
        self.handle.push(packet)
        self.ready = self.clock.t + self.look_s

    def poll(self):
        if self.ready is None or self.clock.t < self.ready:
            return None
        self.ready = None
        est, n = self.handle.poll(), self.looks
        self.looks += 1
        if n in self.misses:
            est = TargetEstimate(seq=est.seq, t=est.t, found=False)
        return est


@pytest.mark.parametrize("look_s", [0.25, 0.4])
def test_a_slow_model_is_followed_and_never_goes_on_blind(look_s: float) -> None:
    clock, camera, handle, prompt, top = _setup(fps=8.0)
    arm = PointArm(top + [0.0, 0.0, 0.16])
    # Three looks in a row miss it on the way, which a servo that gives up
    # after 1.5 s would not survive at this rate.
    slow = _Slow(handle, clock, look_s, misses=(3, 4, 5))
    target = ServoTarget(approach=UP, standoff_m=0.06)
    servo = _servo(arm, slow, camera, prompt, target, clock=clock)
    blind: list[float] = []
    last = [arm.p.copy(), 0.0, 0.0]

    def watch(t: float) -> None:
        if t >= 1.0 and camera.box_top(RED)[0] < top[0] + 0.01:
            camera.move_box(RED, 0.02, 0.0)
        if servo._last_seen != last[1]:  # noqa: SLF001
            last[0], last[1] = arm.p.copy(), servo._last_seen  # noqa: SLF001
        blind.append(float(np.linalg.norm(arm.p - last[0])))

    result = _run(servo, arm, clock, during=watch)
    assert result.outcome == "done", result.message
    assert np.linalg.norm(arm.p - (top + [0.02, 0, 0.06])) < 0.008
    # Never further than 1.5 s at the top speed, and less than that here.
    assert max(blind) <= 0.04 * 1.5 and max(blind) < 0.045


def test_one_very_slow_look_is_waited_for() -> None:
    clock, camera, handle, prompt, top = _setup(fps=8.0)
    arm = PointArm(top + [0.0, 0.0, 0.2])
    slow = _Slow(handle, clock, 0.4)
    target = ServoTarget(approach=UP, standoff_m=0.06)
    stood: list[float] = []

    def busy(t: float) -> None:
        # The GPU is busy for one look: it takes 2.5 s.
        slow.look_s = 2.5 if 0.8 < t < 1.2 else 0.4
        stood.append(float(arm.p[2]))

    servo = _servo(arm, slow, camera, prompt, target, clock=clock)
    result = _run(servo, arm, clock, during=busy)
    assert result.outcome == "done", result.message
    # The arm stood still for most of it.
    z = np.round(stood, 5)
    still = max(int((z == v).sum()) for v in np.unique(z)[1:-1]) * DT
    assert still > 1.0


@pytest.mark.parametrize("look_s", [0.25, 0.4])
def test_a_slow_model_that_loses_the_item_ends_the_servo(look_s: float) -> None:
    clock, camera, handle, prompt, top = _setup(fps=8.0)
    arm = PointArm(top + [0.0, 0.0, 0.3])
    slow = _Slow(handle, clock, look_s, misses=range(2, 100))
    target = ServoTarget(approach=UP, standoff_m=0.06)
    result = _run(_servo(arm, slow, camera, prompt, target, clock=clock), arm, clock)
    assert result.outcome == "lost" and arm.halted
    assert clock.t < 2 * look_s + 5.5


def test_stops_lost_when_the_item_jumps_too_far() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.2])
    target = ServoTarget(approach=UP, standoff_m=0.05)

    def jump(t: float) -> None:
        if abs(t - 0.4) < DT / 2:
            camera.move_box(RED, 0.0, -0.12)

    config = ServoConfig(goal_alpha=1.0)
    result = _run(
        _servo(arm, handle, camera, prompt, target, clock=clock, config=config),
        arm, clock, during=jump,
    )  # fmt: skip
    assert result.outcome == "lost" and "moved 12 cm" in result.message


def test_never_found_is_lost() -> None:
    clock, camera, handle, _prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.2])
    sky = Prompt(point=(2.0, 2.0))  # a wall, no box there
    config = ServoConfig(first_estimate_s=1.0)
    result = _run(
        _servo(arm, handle, camera, sky, ServoTarget(approach=UP), clock=clock, config=config),
        arm, clock,
    )  # fmt: skip
    assert result.outcome == "lost" and "didn't find" in result.message


def test_until_contact_goes_in_and_stops_on_contact() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.02, 0.0, 0.1])
    contact = SimContact(camera, arm.tip)
    target = ServoTarget(approach=UP, standoff_m=0.02)
    servo = _servo(
        arm,
        handle,
        camera,
        prompt,
        target,
        clock=clock,
        until="contact",
        contact=contact,
    )
    result = _run(servo, arm, clock)
    assert result.outcome == "contact", result.message
    assert "the object" in result.message
    assert abs(arm.p[2] - top[2]) < 0.004
    assert 0.015 < result.pressed_m < 0.03


def test_until_contact_with_nothing_there() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.15])
    target = ServoTarget(approach=UP, standoff_m=0.1)
    config = ServoConfig(press_m=0.03)
    servo = _servo(
        arm, handle, camera, prompt, target, clock=clock, until="contact",
        contact=lambda: None, config=config,
    )  # fmt: skip
    result = _run(servo, arm, clock)
    assert result.outcome == "no_contact"


def test_contact_while_lining_up_is_a_guard_stop() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.2])
    touches = iter([None] * 20 + ["something"] * 100)
    servo = _servo(
        arm, handle, camera, prompt, ServoTarget(approach=UP, standoff_m=0.05),
        clock=clock, contact=lambda: next(touches),
    )  # fmt: skip
    result = _run(servo, arm, clock)
    assert result.outcome == "guard" and "touched something" in result.message
    assert arm.halted


def test_operator_stop_halts_at_once() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.25])
    stop = []
    servo = _servo(
        arm, handle, camera, prompt, ServoTarget(approach=UP, standoff_m=0.05),
        clock=clock, stopped=lambda: bool(stop),
    )  # fmt: skip

    def press(t: float) -> None:
        if t >= 0.8:
            stop.append(True)

    result = _run(servo, arm, clock, during=press)
    assert result.outcome == "stopped"
    assert arm.halted and not np.any(arm.v)
    assert result.duration_s < 0.85


def test_a_plugged_in_guard_stops_it() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.25])
    seen = []

    def new_obstacle(status) -> str | None:
        seen.append(status)
        if status.elapsed_s > 0.5:
            return "Something new is in the way."
        return None

    servo = _servo(
        arm, handle, camera, prompt, ServoTarget(approach=UP, standoff_m=0.05),
        clock=clock, guards=[new_obstacle],
    )  # fmt: skip
    result = _run(servo, arm, clock)
    assert (
        result.outcome == "guard" and result.message == "Something new is in the way."
    )
    assert arm.halted
    assert any(s.goal is not None and s.error_m is not None for s in seen)


def test_times_out() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.3])
    config = ServoConfig(timeout_s=1.0, max_lin=0.01, stall_s=100.0)
    result = _run(
        _servo(arm, handle, camera, prompt, ServoTarget(approach=UP), clock=clock, config=config),
        arm, clock,
    )  # fmt: skip
    assert result.outcome == "timeout" and arm.halted


def test_an_arm_that_doesnt_move_is_blocked() -> None:
    clock, camera, handle, prompt, top = _setup()
    arm = PointArm(top + [0.0, 0.0, 0.3], moves=False)
    result = _run(
        _servo(arm, handle, camera, prompt, ServoTarget(approach=UP), clock=clock),
        arm, clock,
    )  # fmt: skip
    assert result.outcome == "blocked"


def test_an_arm_that_refuses_is_a_guard_stop() -> None:
    from almond_axol.servo.control import ArmBlocked

    clock, camera, handle, prompt, top = _setup()

    class Refusing(PointArm):
        def drive(self, linear, angular):
            if np.any(linear):
                raise ArmBlocked("The headset is driving the arms.")

    arm = Refusing(top + [0.0, 0.0, 0.3])
    result = _run(
        _servo(arm, handle, camera, prompt, ServoTarget(approach=UP), clock=clock),
        arm, clock,
    )  # fmt: skip
    assert result.outcome == "guard" and "headset" in result.message


def test_tracker_failure_ends_it() -> None:
    clock, camera, _handle, prompt, top = _setup()

    def broken():
        raise RuntimeError("no access to facebook/sam3")

    handle = TrackerHandle(broken, mode="inline")
    arm = PointArm(top + [0.0, 0.0, 0.3])
    result = _run(
        _servo(arm, handle, camera, prompt, ServoTarget(approach=UP), clock=clock),
        arm, clock,
    )  # fmt: skip
    assert result.outcome == "failed" and "facebook/sam3" in result.message


# -- contact from torques ------------------------------------------------------------


def test_torque_contact_trips_on_a_sustained_push() -> None:
    clock = FakeClock()
    values = {"left": np.full(7, 3.0)}
    contact = TorqueContact(lambda: (values["left"], None), "left", clock=clock)
    assert contact() is None
    # Friction turned round: 4 Nm from where it was, and no push.
    values["left"] = np.full(7, -1.0)
    clock.t += 1.0
    assert contact() is None
    values["left"] = np.array([0, 0, 7.0, 0, 0, 0, 0])
    assert contact() is None
    clock.t += 0.1
    assert contact() is None
    clock.t += 0.1
    assert contact() == "something"
    values["left"] = np.zeros(7)
    assert contact() is None
    right = TorqueContact(lambda: (np.full(7, 9.0), None), "right", clock=clock)
    assert right() is None and right() is None


def test_registered_residuals_make_a_sensor() -> None:
    from almond_axol.servo import contact as servo_contact

    assert servo_contact.torque_contact("left") is None
    servo_contact.register_residuals(lambda: (np.zeros(7), np.zeros(7)))
    try:
        assert servo_contact.torque_contact("left") is not None
    finally:
        servo_contact.register_residuals(None)


# -- the tracker off this thread ----------------------------------------------------------


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_tracker_handle_off_thread(mode: str) -> None:
    clock, camera, *_ = _setup()
    top = camera.box_top(BLUE)
    handle = TrackerHandle(functools.partial(make_segmenter, "colour"), mode=mode)
    try:
        frame = camera.render()
        handle.begin(
            FramePacket(key=(0, frame.seq), frame=frame),
            Prompt(point=camera.pixel_of(top)),
            UP,
        )
        est = _wait(handle)
        assert est.found and np.linalg.norm(np.asarray(est.top) - top) < 0.015
        assert handle.info is not None and handle.info["backend"] == "colour"
        camera.move_box(BLUE, 0.02, 0.0)
        frame = camera.render()
        handle.push(FramePacket(key=(0, frame.seq), frame=frame))
        est = _wait(handle)
        assert est.found and est.top[0] - top[0] > 0.015
        assert est.total_ms >= est.segment_ms > 0
    finally:
        handle.close()
    assert not handle.running


def test_tracker_handle_reports_a_segmenter_that_wont_load() -> None:
    handle = TrackerHandle(functools.partial(make_segmenter, "nope"), mode="thread")
    try:
        handle.ensure_started()
        for _ in range(200):
            if handle.error:
                break
            import time

            time.sleep(0.01)
        assert handle.error and "nope" in handle.error
    finally:
        handle.close()


def _wait(handle: TrackerHandle, timeout: float = 60.0) -> TargetEstimate:
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        est = handle.poll()
        if est is not None:
            return est
        assert handle.error is None, handle.error
        time.sleep(0.01)
    raise AssertionError("no estimate")


def test_noise_free_target_heights_match() -> None:
    # The red block is 8 cm tall on a 73 cm table.
    clock, camera, *_ = _setup()
    top = camera.box_top(RED)
    table = camera.box_top(4)
    assert math.isclose(top[2] - table[2], 0.08, abs_tol=1e-6)


# -- small targets: wobbling estimates, a stall that isn't one ----------------------


class _Scripted:
    """A tracker that answers each frame with the next of ``estimates``,
    one look every ``period`` seconds of the fake clock."""

    def __init__(self, clock: FakeClock, estimates, period: float = 0.33) -> None:
        self.clock = clock
        self.estimates = list(estimates)
        self.period = period
        self.busy = False
        self.error = None
        self._due: float | None = None
        self._n = 0

    def begin(self, packet, prompt, axis=None) -> None:
        self._due = self.clock.t + self.period

    def push(self, packet) -> None:
        self._due = self.clock.t + self.period
        self.busy = True

    def poll(self):
        if self._due is None or self.clock.t < self._due:
            return None
        self._due = None
        self.busy = False
        est = self.estimates[min(self._n, len(self.estimates) - 1)]
        self._n += 1
        return est


class _Frames:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock

    def latest(self) -> FramePacket:
        return FramePacket(key=(0, int(self.clock.t / 0.033)))


def _screw(top, angle_deg: float, seq: int) -> TargetEstimate:
    a = math.radians(angle_deg)
    return TargetEstimate(
        seq=seq, t=0.0, found=True, confidence=0.9, area_px=400,
        top=[float(v) for v in top], grasp_axis=[math.cos(a), math.sin(a), 0.0],
        width_m=0.006, length_m=0.012,
    )  # fmt: skip


def test_a_wobbling_small_target_is_not_taken_for_a_stall() -> None:
    # A screw 6 by 12 mm seen from 10 cm: the middle of its mask moves a few
    # millimetres from one look to the next, and its grasp axis turns a few
    # degrees. The gripper keeps going after it: nothing holds it back.
    clock = FakeClock()
    top = np.array([0.4, -0.1, 0.3])
    looks = [
        _screw(top + [0.0, 0.004 * (-1) ** k, 0.0], 2.5 * (-1) ** k, k)
        for k in range(400)
    ]
    tracker = _Scripted(clock, looks)
    arm = PointArm(top + UP * 0.05)
    target = ServoTarget(approach=UP, pose=(top + UP * 0.05, DOWN))
    config = ServoConfig(aligned_m=0.003, timeout_s=12.0)
    servo = Servo(arm, tracker, _Frames(clock), Prompt(point=(1.0, 1.0)), target,
                  config=config, clock=clock)  # fmt: skip
    result = _run(servo, arm, clock)
    assert result.outcome != "blocked", result.message


def test_an_arm_held_short_of_the_goal_is_still_blocked() -> None:
    clock = FakeClock()
    top = np.array([0.4, -0.1, 0.3])
    tracker = _Scripted(clock, [_screw(top, 0.0, k) for k in range(400)])
    arm = PointArm(top + UP * 0.05 + [0.02, 0.0, 0.0], moves=False)
    target = ServoTarget(approach=UP, pose=(top + UP * 0.05, DOWN))
    servo = Servo(arm, tracker, _Frames(clock), Prompt(point=(1.0, 1.0)), target,
                  clock=clock)  # fmt: skip
    result = _run(servo, arm, clock)
    assert result.outcome == "blocked"
