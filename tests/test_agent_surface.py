"""The surface at a place from a camera's depth (agent/surface.py,
agent/measure.py), what the cameras are off by (agent/corrections.py) and the
deliberate touch (agent/heightcheck.py).

``wrist_depth_desk.npz`` is from a robot (right arm, ZED X Nano): the depth of
six frames on every fourth pixel, three lined up over a part and three after
the lift, the gripper's poses, and where the fingers touched that desk in
between. The rest is a simulated arm and desk with the same camera.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import corrections, feel, measure, surface
from almond_axol.agent import robot as agent_robot
from almond_axol.agent.grasp import quat_axes
from almond_axol.agent.robot import AgentError
from almond_axol.constants import AxolModel, urdf_path
from almond_axol.scene import clouds
from tests.test_agent_gentle import PAST, UP, _Bench

DATA = Path(__file__).parent / "data" / "wrist_depth_desk.npz"
NANO = str(
    urdf_path(AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano")
)  # fmt: skip
K = (160.0, 160.0, 158.0, 102.0)
GRID = (320, 200)


def _mount(arm: str = "left") -> np.ndarray:
    return measure._mounts(NANO, arm)[0]  # noqa: SLF001


# -- the plane ------------------------------------------------------------------------------


def test_a_real_desk_is_where_the_fingers_then_touched_it() -> None:
    data = np.load(DATA)
    mount = _mount("right")
    for name, true in (("lined", 0.0931), ("lifted", 0.1021)):
        tip = data[f"{name}_tip"]
        rotation = np.column_stack(quat_axes(list(tip[3:])))
        frames = [
            surface.Frame(mm / 1000.0, tuple(data[f"{name}_K"]), mount)
            for mm in data[f"{name}_mm"]
        ]
        up = rotation.T @ UP
        found = surface.measure(frames, up=up, past=PAST, gap=0.04, part=(0.02, 0.06))
        assert found.ok and found.shape == "flat", found
        assert tip[2] - PAST - data["touched"][2] == pytest.approx(true, abs=2e-4)
        # Half a millimetre, with no correction learned.
        assert found.height == pytest.approx(true, abs=5e-4)
        assert found.spread < 7e-4 and found.frames_apart < 2e-4
        assert found.sigma < 1e-3 and 2.0 < found.lean_deg < 5.0
        # The plain function gives the same plane, in the torso frame.
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotation, tip[:3]
        under = [tip[0], tip[1], data["touched"][2]]
        flat = surface.surface_at(
            [f.depth for f in frames], frames[0].K, T @ mount, np.array(under), UP,
            part=0.06,
        )  # fmt: skip
        assert not flat.why and flat.pixels > 1500
        assert flat.point[2] == pytest.approx(data["touched"][2], abs=2.5e-3)
    # How thick the resistor under the lined-up gripper is. It is 1.6 cm.
    tip = data["lined_tip"]
    rotation = np.column_stack(quat_axes(list(tip[3:])))
    frames = [surface.Frame(mm / 1e3, tuple(data["lined_K"]), mount)
              for mm in data["lined_mm"]]  # fmt: skip
    up = rotation.T @ UP
    desk = surface.measure(frames, up=up, past=PAST, gap=0.04, part=(0.02, 0.06))
    part = surface.measure_part(
        frames, desk, up=up, past=PAST, width=0.016, length=0.03, target=(-0.002, 0.004)
    )
    assert part is not None and part.height == pytest.approx(0.016, abs=0.003)


class _Desk:
    """What a wrist camera sees of a desk: ``slope`` (dz/dx, dz/dy about
    ``about``), an ``edge`` (nothing beyond that x), boxes ``(x, y, width,
    length, height)`` and bars ``(x, y, radius)`` along y on it, and ``soft``
    ((x, y) to a height, for a cloth). ``low``: the depth has all of it this much too
    low (m). Stereo noise: correlated, and it grows with the square of the
    distance. ``holes``: the share of pixels without depth."""

    def __init__(self, top: float) -> None:
        self.top = top
        self.about = np.zeros(2)
        self.slope = np.zeros(2)
        self.edge = np.inf
        self.boxes: list[tuple[float, float, float, float, float]] = []
        self.bars: list[tuple[float, float, float]] = []
        self.soft: Any = None
        self.low = 0.0
        self.scale = 1.0
        self.noise = 0.0005
        self.holes = 0.05
        self.rng = np.random.default_rng(3)
        self._kept: Any = None

    def height(self, x: Any, y: Any) -> Any:
        return (
            self.top + (x - self.about[0]) * self.slope[0]
            + (y - self.about[1]) * self.slope[1]
        )  # fmt: skip

    def _clean(self, T_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rays and the depth without noise, kept while nothing moves."""
        key = (
            T_cam.round(5).tobytes(), self.top, self.low, self.edge, self.scale,
            *self.about, *self.slope, *self.boxes, *self.bars, self.soft,
        )  # fmt: skip
        if self._kept is None or self._kept[0] != key:
            self._kept = (key, self._render(T_cam))
        return self._kept[1]

    def _render(self, T_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, h = GRID
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        ray = np.stack(
            [(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(u.shape)], -1
        ).reshape(-1, 3)
        d, o = ray @ T_cam[:3, :3].T, T_cam[:3, 3]
        n = np.array([-self.slope[0], -self.slope[1], 1.0])
        on = np.array([*self.about, self.top - self.low])
        z = ((on - o) @ n) / (d @ n)
        for _ in range(8 if self.soft is not None else 0):
            p = o + d * z[:, None]
            up = self.soft(p[:, 0], p[:, 1])
            z = ((on - o) @ n + up) / (d @ n)
        p = o + d * z[:, None]
        z = np.where((z > 0) & (p[:, 0] < self.edge), z, 0.9)
        for x, y, bw, bl, bh in self.boxes:
            base = float(self.height(x, y)) - self.low
            low = np.array([x - bw / 2, y - bl / 2, base - 0.01])
            high = np.array([x + bw / 2, y + bl / 2, base + bh])
            safe = np.where(np.abs(d) < 1e-9, 1e-9, d)
            a, b = (low - o) / safe, (high - o) / safe
            near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            z = np.where((near < far) & (near > 0) & (near < z), near, z)
        for x, y, radius in self.bars:
            c = np.array([x, float(self.height(x, y)) - self.low + radius])
            a = d[:, 0] ** 2 + d[:, 2] ** 2
            b = d[:, 0] * (o[0] - c[0]) + d[:, 2] * (o[2] - c[1])
            root = b**2 - a * ((o[0] - c[0]) ** 2 + (o[2] - c[1]) ** 2 - radius**2)
            hit = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
            z = np.where((hit > 0) & (hit < z), hit, z)
        return ray, z * self.scale

    def depth(self, T_cam: np.ndarray, gap: float, mount: np.ndarray) -> np.ndarray:
        import cv2

        w, h = GRID
        ray, z = self._clean(T_cam)
        rough = cv2.GaussianBlur(self.rng.normal(0, 1, (h, w)), (0, 0), 1.5)
        z = z + (rough / rough.std()).reshape(-1) * self.noise * (z / 0.2) ** 2
        out = z.reshape(h, w)
        spots = cv2.GaussianBlur(self.rng.random((h, w)), (0, 0), 2.0)
        out[spots < np.quantile(spots, self.holes)] = 0.0
        # Steps in the depth are holes, and the fingers are cut out.
        step = cv2.morphologyEx(out, cv2.MORPH_GRADIENT, np.ones((3, 3)))
        out[step > 0.01] = 0.0
        at = ray * np.where(out > 0, out, 1.0).reshape(-1, 1)
        at = at @ mount[:3, :3].T + mount[:3, 3]
        hidden = surface._behind_fingers(  # noqa: SLF001
            mount[:3, 3], at, gap, surface.FINGER_BAND_M
        )
        out[hidden.reshape(h, w)] = 0.0
        out[(out < 0.1) | (out > 1.2)] = 0.0
        return np.round(out * 1000.0) / 1000.0


def _look(desk: _Desk, height: float, **kw: Any) -> surface.Surface:
    """The surface as measured with the fingertips ``height`` over the spot
    (0, 0), pointing straight down."""
    mount, gap = _mount(), kw.pop("gap", 0.04)
    T = np.eye(4)
    T[2, 3] = height + PAST
    frames = [surface.Frame(desk.depth(T @ mount, gap, mount), K, mount)
              for _ in range(4)]  # fmt: skip
    return surface.measure(frames, up=UP, past=PAST, gap=gap, **kw)


def test_a_surface_is_found_among_parts_by_an_edge_and_leaning() -> None:
    plain = _Desk(0.0)
    found = _look(plain, 0.10)
    assert found.ok and found.height == pytest.approx(0.10, abs=5e-4), found

    # A resistor between the fingers and things all round.
    busy = _Desk(0.0)
    busy.boxes = [
        (0.0, 0.0, 0.017, 0.05, 0.016), (0.05, 0.03, 0.02, 0.05, 0.02),
        (-0.04, 0.05, 0.006, 0.006, 0.006), (0.02, 0.09, 0.05, 0.03, 0.03),
        (-0.06, -0.01, 0.03, 0.06, 0.015), (0.03, -0.04, 0.006, 0.008, 0.005),
    ]  # fmt: skip
    found = _look(busy, 0.10, part=(0.017, 0.05), expected=0.085)
    assert found.ok and found.height == pytest.approx(0.10, abs=8e-4), found

    # 2 cm from the desk's edge.
    edge = _Desk(0.0)
    edge.edge = 0.02
    found = _look(edge, 0.10)
    assert found.ok and found.height == pytest.approx(0.10, abs=1e-3), found

    # Leaning 3 degrees along the closing line: the finger on the high side
    # is what the height is for.
    lean = _Desk(0.0)
    lean.slope[0] = np.tan(np.radians(3.0))
    found = _look(lean, 0.10)
    high = lean.slope[0] * (0.02 + 0.005)
    assert found.ok and found.lean_deg == pytest.approx(3.0, abs=0.4)
    assert found.height == pytest.approx(0.10 - high, abs=7e-4)


def _here(desk: _Desk, x: float = 0.0, y: float = 0.0, **kw: Any) -> surface.At:
    """:func:`surface.surface_at` ``(x, y)`` on ``desk``, about where a pixel
    puts it, from a gripper 10 cm over that."""
    mount = _mount()
    T = np.eye(4)
    T[:3, 3] = [x, y, kw.pop("over", 0.10) + PAST]
    depths = [desk.depth(T @ mount, 0.06, mount) for _ in range(4)]
    point = np.array([x, y, kw.pop("about", 0.0)])
    return surface.surface_at(depths, K, T @ mount, point, UP, **kw)


def test_the_top_of_a_thing_is_its_own_surface_and_what_it_stands_on_another() -> None:
    # A block 5 cm across and 4 cm tall, and a washer.
    for size, tall, slack in ((0.05, 0.04, 0.0010), (0.016, 0.002, 0.0012)):
        desk = _Desk(0.0)
        desk.boxes = [(0.0, 0.0, size, size, tall)]
        top = _here(desk, about=tall, over=tall + 0.08)
        assert not top.why and top.point[2] == pytest.approx(tall, abs=slack), top
        # The washer blends with what is round it a little, and says so.
        assert abs(top.point[2] - tall) < 2.0 * top.sigma
        assert top.seen and top.reach <= 0.06 and top.lean_deg < 8.0
        below = _here(desk, about=tall, over=tall + 0.08, part=size)
        assert not below.why, below
        assert below.point[2] == pytest.approx(0.0, abs=1e-3)
        assert below.shape == "flat" and not below.seen


def test_round_soft_and_leaning_surfaces_are_told_as_they_are() -> None:
    # A bottle 6 cm across, lying down.
    desk = _Desk(0.0)
    desk.bars = [(0.0, 0.0, 0.03)]
    crest = _here(desk, about=0.06, over=0.14)
    assert not crest.why and crest.shape in ("curved", "flat"), crest
    assert crest.reach <= 0.03
    assert crest.point[2] == pytest.approx(0.06, abs=1.5e-3)
    assert crest.normal[2] > 0.99
    # A third of the way down its side it faces sideways.
    side = _here(desk, x=0.015, about=0.056, over=0.14)
    lean = np.degrees(np.arcsin(0.015 / 0.03))
    assert not side.why and side.lean_deg == pytest.approx(lean, abs=8.0), side
    assert side.normal[0] > 0.3 and side.sigma > crest.sigma

    # A crumpled cloth: no shape fits, its highest counts, and it isn't sure.
    cloth = _Desk(0.0)
    cloth.soft = lambda x, y: (
        0.006 * np.sin(x * 260.0) * np.cos(y * 310.0) + 0.004 * np.sin(y * 170.0)
    )
    found = _here(cloth)
    assert not found.why and found.shape == "uneven", found
    assert 0.0 < found.point[2] < 0.011 and found.sigma > 0.0015

    # A ramp of 25 degrees is a plane like any other, with its own normal.
    ramp = _Desk(0.0)
    ramp.slope[1] = np.tan(np.radians(25.0))
    found = _here(ramp)
    assert not found.why and found.shape == "flat", found
    assert found.lean_deg == pytest.approx(25.0, abs=0.6)
    assert found.point[2] == pytest.approx(0.0, abs=1e-3)
    assert found.normal[1] < -0.4


def test_the_floor_of_a_tray_and_the_edge_of_a_shelf() -> None:
    # 14 by 18 cm inside, 3 cm walls, its floor 4 mm over the desk.
    tray = _Desk(0.0)
    tray.boxes = [
        (0.0, 0.0, 0.14, 0.18, 0.004), (-0.073, 0.0, 0.006, 0.19, 0.03),
        (0.073, 0.0, 0.006, 0.19, 0.03), (0.0, 0.093, 0.15, 0.006, 0.03),
        (0.0, -0.093, 0.15, 0.006, 0.03),
    ]  # fmt: skip
    floor = _here(tray, over=0.08)
    assert not floor.why and floor.point[2] == pytest.approx(0.004, abs=1e-3), floor
    # A part in the tray stands on the tray.
    tray.boxes.append((0.0, 0.0, 0.02, 0.03, 0.02))
    under = _here(tray, over=0.08, about=0.02, part=0.03)
    assert not under.why and under.point[2] == pytest.approx(0.004, abs=1e-3), under
    # 1.5 cm from where a shelf ends.
    shelf = _Desk(0.0)
    shelf.edge = 0.015
    found = _here(shelf)
    assert not found.why and found.point[2] == pytest.approx(0.0, abs=1e-3), found


def test_a_wall_from_the_side_is_the_same_question() -> None:
    """The gripper points forward at a wall with something on it. Every frame
    is the torso's: the axis is level."""
    turn = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    assert np.linalg.det(turn) == pytest.approx(1.0)
    wall = _Desk(0.0)
    wall.boxes = [(0.05, 0.04, 0.03, 0.03, 0.02)]
    at = np.array([0.60, 0.10, 0.30])
    mount = _mount()
    T = np.eye(4)
    T[2, 3] = 0.07 + PAST
    depths = [wall.depth(T @ mount, 0.04, mount) for _ in range(4)]
    world = np.eye(4)
    world[:3, :3], world[:3, 3] = turn, at
    axis = turn @ UP
    asked = at + axis * 0.01  # where a pixel put it, a centimetre off
    found = surface.surface_at(depths, K, world @ T @ mount, asked, axis)
    assert not found.why and found.shape == "flat"
    assert np.allclose(found.point, at, atol=1e-3)
    assert float(found.normal @ axis) > 0.999


def test_a_gripper_comes_at_a_wall_by_the_measured_distance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from almond_axol.agent.grasp import axes_quat

    monkeypatch.setattr(measure, "_model_path", lambda session: NANO)
    turn = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    at, mount = np.array([0.60, 0.10, 0.30]), _mount()
    wall, axis = _Desk(0.0), turn @ UP
    away, seq = [0.10], [0]

    def tip(session: Any, arm: str) -> tuple[list[float], list[float]]:
        p = at + axis * (away[0] + PAST)
        return list(p), axes_quat(turn[:, 0], turn[:, 1], turn[:, 2])

    def cloud(slot: str) -> bytes:
        seq[0] += 1
        T = np.eye(4)
        T[2, 3] = away[0] + PAST
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = turn, at
        depth = wall.depth(T @ mount, 0.04, mount)
        return clouds.encode_cloud(
            1, seq[0], 0.0, slot, K, world @ T @ mount, depth, b"x", GRID
        )

    tools = SimpleNamespace(
        _scene=SimpleNamespace(latest_cloud=cloud), _clock=time.monotonic,
        _sleep=lambda s: None, _check=lambda: None, _tip=tip,
        _torso_now=lambda: np.eye(4), _opening_m=lambda *a: 0.04,
        correction=lambda arm, kind: corrections.fit(kind, []),
    )  # fmt: skip
    session = SimpleNamespace(controller=None)
    under = measure.Under(
        tools, session, "left", at + axis * 0.02, axis, width=0.03,
        expected=float(at @ axis) + 0.01,
    )  # fmt: skip
    assert under.read() and under.surface is not None
    assert under.surface == pytest.approx(float(at @ axis), abs=1e-3)
    away[0] = 0.05
    assert under.read() and len(under.readings) == 2
    assert under.surface == pytest.approx(float(at @ axis), abs=1e-3)
    assert under.sure(feel.CLEAR_TALL_M) and not under.sure(0.001)
    # A touch on it teaches this arm's camera, from whichever side it was.
    seen, off = under.samples(float(at @ axis) + 0.002)
    assert seen[0] == pytest.approx(0.10, abs=1e-3)
    assert off == pytest.approx([-0.002, -0.002], abs=1e-3)


def test_a_place_that_cannot_be_trusted_says_why() -> None:
    # Edge on.
    steep = _Desk(0.0)
    steep.slope[1] = np.tan(np.radians(75.0))
    found = _look(steep, 0.10)
    assert not found.ok or found.sigma > 0.004, found
    # Noise of a centimetre: whatever it makes of that, it isn't sure.
    rough = _Desk(0.0)
    rough.noise = 0.010
    found = _look(rough, 0.10)
    assert not found.ok or found.sigma > 0.003, found
    blind = _Desk(0.0)
    blind.holes = 0.998
    assert "too little" in _look(blind, 0.10).why
    # A part that half stands on a book 1 cm thick: which one is it on?
    stepped = _Desk(0.0)
    stepped.boxes = [(0.06, 0.0, 0.12, 0.4, 0.01), (0.0, 0.0, 0.03, 0.03, 0.03)]
    found = _look(stepped, 0.10, part=(0.03, 0.03))
    assert not found.ok or found.sigma > 0.002, found
    # Not where the table can be.
    assert "too little" in _look(_Desk(0.0), 0.10, expected=0.16).why
    # Frames that jump: the arm moved, or what it stands on did.
    mount = _mount()
    frames = []
    for k in range(4):
        T = np.eye(4)
        T[2, 3] = 0.10 + PAST + 0.0015 * k
        depth = _Desk(0.0).depth(T @ mount, 0.04, mount)
        frames.append(surface.Frame(depth, K, mount))
    moved = surface.measure(frames, up=UP, past=PAST, gap=0.04)
    assert "frame to frame" in moved.why
    assert not surface.measure(frames[:1], up=UP, past=PAST, gap=0.04).ok


def test_how_low_the_camera_still_sees_the_table() -> None:
    mount = _mount()
    small = surface.sees_from(mount, K, GRID, 0.02, PAST)
    assert 0.02 < small < 0.045
    # Wide open jaws leave it in view all the way.
    assert surface.sees_from(mount, K, GRID, 0.095, PAST) < small
    # With the band the fused scene cuts round the robot it would be gone
    # from 6 cm on.
    assert surface.sees_from(mount, K, GRID, 0.04, PAST, band=0.06) > 0.06
    # A height at the lowest place is still right.
    low = small + 0.004
    found = _look(_Desk(0.0), low, gap=0.02)
    assert found.ok and found.height == pytest.approx(low, abs=1e-3), found


# -- what the cameras are off by ----------------------------------------------------------------


def _touch(off: float, *more: float, arm: str = "left") -> corrections.Sample:
    heights = [0.10, 0.045, 0.027][: 1 + len(more)]
    return corrections.Sample(arm, "wrist", "s", heights, [off, *more])


def test_touches_teach_the_bias_and_an_odd_one_does_not(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    none = corrections.fit("wrist", [])
    assert none.at(corrections.REFERENCE_M) == (
        0.0,
        pytest.approx(corrections.WRIST_OFFSET_M),
    )
    kept = corrections.Corrections(lambda: tmp_path / "c.json")
    seen = []
    for n in range(6):
        # The third touch was on a part 7 mm tall.
        off = 0.0022 + rng.normal(0, 0.0004) + (0.007 if n == 2 else 0.0)
        kept.add(_touch(off, off))
        seen.append(kept.get("left", "wrist", "s"))
    assert abs(seen[-1].offset - 0.0022) < 5e-4
    assert seen[-1].used == pytest.approx(5.0, abs=0.4) and seen[-1].agrees
    sigma = [c.at(0.03)[1] for c in seen]
    assert sigma[-1] < sigma[0] < corrections.WRIST_OFFSET_M * 1.2
    assert sigma[-1] < 0.0009
    # It survives a restart, for that arm and that camera setup alone.
    again = corrections.Corrections(lambda: tmp_path / "c.json")
    assert again.get("left", "wrist", "s") == seen[-1]
    assert again.get("right", "wrist", "s").samples == 0
    assert again.get("left", "wrist", "calibrated anew").samples == 0
    for _ in range(40):
        again.add(_touch(0.002))
    assert len(again.samples("left", "wrist", "s")) == corrections.KEPT
    # Touches that don't agree leave it unsure.
    wild = corrections.fit("wrist", [_touch(v) for v in (-0.006, 0.006, 0.0, 0.004)])
    assert wild.at(0.1)[1] > 0.0012
    (tmp_path / "c.json").write_text("not json")
    assert again.get("left", "wrist", "s").samples == 0


def test_a_scale_shows_only_when_the_heights_ask_for_it() -> None:
    flat = corrections.fit("wrist", [_touch(0.002)] * 6)
    assert abs(flat.scale) < 0.004
    # 2 % of the height.
    rows = [_touch(0.002, 0.0009, 0.00054)] * 8
    grown = corrections.fit("wrist", rows)
    assert 0.005 < grown.scale < 0.02
    assert grown.at(0.10)[0] - grown.at(0.027)[0] > 0.0004


def test_the_overhead_camera_is_off_by_a_centimetre_per_arm() -> None:
    def seen(*off: float) -> corrections.Correction:
        return corrections.fit(
            "head", [corrections.Sample("left", "head", "s", [0.0], [v]) for v in off]
        )

    # Recorded: both arms' touches against the overhead camera's height.
    assert seen(0.0117, 0.0145).offset == pytest.approx(0.013, abs=5e-4)
    assert seen(0.0075, 0.0129).offset == pytest.approx(0.010, abs=5e-4)
    # One is enough to be better than nothing, never to pick a screw by.
    assert seen(0.013).offset == pytest.approx(0.0126, abs=2e-4)
    assert seen(0.013).at(0.0)[1] > 0.003


# -- going down by it ----------------------------------------------------------------------------


class _WristBench(_Bench):
    """The bench of test_agent_gentle.py with a wrist camera over its table,
    and an overhead camera that has the table at ``SEEN``."""

    def __init__(self, top: float, **kw: Any) -> None:
        super().__init__(top, **kw)
        self.desk = _Desk(top)
        self.gap = 0.04
        self.seq = 0
        self._made = 0.0
        self._cloud = b""
        self.head = True
        self.wrist = True
        self.closed = False

    def cloud_slots(self) -> list[str]:
        return ["overhead", "left_arm"]

    def torques(self) -> tuple[np.ndarray, None]:
        # The arm is over the table once its fingertips came up from where it
        # rests beside it.
        self.over = self.over or self.tips_z() > self.top + 0.06
        return super().torques()

    def latest_cloud(self, slot: str) -> bytes | None:
        to_scene = np.linalg.inv(self.torso_from_scene())
        if slot == "overhead" and self.head:
            T = np.eye(4)
            T[:3, :3] = np.diag([1.0, -1.0, -1.0])
            T[:3, 3] = [0.35, 0.25, self.SEEN + 1.0]
            depth = np.full((120, 160), 1.0, np.float32)
            return self._message(slot, T, depth, (120.0, 120.0, 79.5, 59.5), to_scene)
        if slot != "left_arm" or not self.wrist:
            return None
        if time.monotonic() - self._made > 0.06:
            self._made = time.monotonic()
            (tip, rotation), _ = self.robot.planner.tips(self.session.current_q())
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rotation, tip
            depth = self.desk.depth(T @ _mount(), self.gap, _mount())
            self._cloud = self._message(slot, T @ _mount(), depth, K, to_scene)
        return self._cloud

    def _message(
        self, slot: str, T: np.ndarray, depth: np.ndarray, k: Any, to_scene: np.ndarray
    ) -> bytes:
        self.seq += 1
        h, w = depth.shape
        return clouds.encode_cloud(
            self.epoch, self.seq, 0.0, slot, k, to_scene @ T, depth, b"x", (w, h)
        )

    def close(self) -> None:
        self.closed = True
        super().close()

    def pick(self, x: float, height: float, width: float) -> dict[str, Any]:
        self.gap = width + 0.02
        self.desk.about = np.array([x, 0.25])
        self.desk.boxes = [(x, 0.25, width, width, height)]
        return super().pick(x, height, width)


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Any:
    made: list[_WristBench] = []
    monkeypatch.setattr(measure, "_model_path", lambda session: NANO)
    # The arm, its camera and the fit share one process here.
    monkeypatch.setattr(measure, "WAIT_S", 30.0)

    def make(top: float, **kw: Any) -> _WristBench:
        made.append(_WristBench(top, **kw))
        return made[-1]

    yield make
    for b in made:
        if not b.closed:
            b.close()


def test_picks_stop_by_the_measured_height_and_touch_nothing(bench: Any) -> None:
    """The table is 1.5 cm higher than the overhead camera has it. A thick
    part is taken by the wrist camera's height from the first pick. A screw's
    first pick confirms it by a touch, the next ones don't need one."""
    b = bench(top=_Bench.SEEN + 0.015)
    out = b.pick(0.30, 0.025, 0.025)
    assert out["surface_by"] == "wrist depth" and "touched" not in out, out
    assert out["holding"] == "yes" and b.pushed == 0.0
    assert b.closed_at[-1] == pytest.approx(feel.CLEAR_TALL_M, abs=0.0012)
    assert out["clearance_mm"] == pytest.approx(6.0, abs=0.1)
    assert out["surface_within_mm"] < 4.0
    assert out["thickness_cm"] == pytest.approx(2.5, abs=0.15)
    # ... and that look says what the overhead camera is off by.
    assert b.tools.head_offset("left") == pytest.approx(0.015, abs=0.002)

    first = b.pick(0.34, 0.005, 0.006)
    assert first["surface_by"] == "touch" and first["holding"] == "yes", first
    assert "only good to" in first["why_not_wrist"]
    for x in (0.37, 0.32):
        out = b.pick(x, 0.005, 0.006)
        assert out["surface_by"] == "wrist depth" and "touched" not in out, out
        assert out["holding"] == "yes" and b.pushed < 1.0
        assert 0.0008 < b.closed_at[-1] < 0.004
    readings = b.tools.sensors()["height_corrections"]["left"]
    assert readings["wrist_camera"]["samples"] == 1
    assert abs(readings["wrist_camera"]["add_mm"]) < 1.5
    assert readings["overhead_camera"]["add_mm"] == pytest.approx(15.0, abs=2.0)


def test_the_agent_asks_where_a_surface_is_before_it_goes_there(bench: Any) -> None:
    """The ``surface`` tool: ahead of the fingers, at a pixel, and from the
    overhead camera, which says how far off each arm finds that."""
    b = bench(top=_Bench.SEEN + 0.015)
    b.pick(0.30, 0.025, 0.025)
    b.desk.boxes = []
    over = b.tips_z() - b.top
    out = b.tools.surface("left_arm")
    assert "why_not" not in out, out
    assert out["from_fingertips_cm"] == pytest.approx(over * 100.0, abs=0.15)
    assert out["point_cm"][2] == pytest.approx(b.top * 100.0, abs=0.15)
    assert out["shape"] == "flat" and out["within_mm"] < 4.0
    assert out["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=0.03)
    # A block past the fingers, at the pixel the last image has it on.
    (tip, turn), _ = b.robot.planner.tips(b.session.current_q())
    x, y = (np.asarray(tip) + 0.05 * np.asarray(turn)[:, 1])[:2]
    b.desk.boxes = [(x, y, 0.04, 0.04, 0.03)]
    time.sleep(0.2)
    _wrist_look(b)
    look = b.tools.last_look("left_arm")
    pixel = b.tools.project(look, np.array([x, y, b.top + 0.03]))
    assert pixel is not None
    for approach in ("above", "normal", "fingers"):
        out = b.tools.surface("left_arm", pixel, approach=approach)
        assert "why_not" not in out, out
        high = out["point_cm"][2] / 100.0 - b.top
        assert high == pytest.approx(0.03, abs=0.002), out
    out = b.tools.surface("left_arm", pixel, approach="above", part_m=0.04)
    assert out["point_cm"][2] / 100.0 == pytest.approx(b.top, abs=0.002), out
    assert out["seen_itself"] is False
    _overhead_look(b)
    out = b.tools.surface("overhead", (80, 60))
    assert "why_not" not in out, out
    assert out["point_cm"][2] / 100.0 == pytest.approx(b.SEEN, abs=0.002)
    assert out["arms"]["left"]["finds_it_higher_by_mm"] == pytest.approx(15, abs=2.5)
    assert out["arms"]["right"]["finds_it_higher_by_mm"] == 0.0
    b.wrist = False
    assert "isn't in the 3D scene" in b.tools.surface("left_arm")["why_not"]
    with pytest.raises(AgentError, match="Give a pixel"):
        b.tools.surface("overhead")


def test_a_depth_that_is_a_centimetre_too_low_ends_by_a_light_touch(
    bench: Any,
) -> None:
    """The worst way to be wrong: it sends the fingers into the table, sure of
    itself. They are slow from the highest the table may be at, and stop at
    the same light push as without a wrist camera."""
    blind = bench(top=_Bench.SEEN)
    blind.wrist = False
    blind.pick(0.30, 0.005, 0.005)
    assert blind.closed_at
    usual = blind.pushed
    blind.close()
    # As if it never touched the table here: that alone would stop it.
    agent_robot.HEIGHTS_PATH.unlink()
    b = bench(top=_Bench.SEEN)
    b.tools.corrections.add(*(_low(b) for _ in range(6)))
    b.desk.low = 0.010
    out = b.pick(0.30, 0.025, 0.025)
    assert out["touched"] is True and out["surface_by"] == "touch", out
    # The bound of the same descents without a wrist camera.
    assert b.pushed < 9.0 and usual < 9.0, (b.pushed, usual)
    assert 0.004 < b.closed_at[-1] < 0.008
    # It knows better than to go below that there again.
    b.tools.corrections.path().unlink()
    b.tools.corrections.add(*(_low(b) for _ in range(6)))
    out = b.pick(0.31, 0.005, 0.005)
    assert "lower than where this arm touched" in out["why_not_wrist"], out
    assert out["holding"] == "yes" and b.pushed < 9.0


def _low(b: Any) -> corrections.Sample:
    sample = _touch(0.0, 0.0, 0.0)
    sample.setup = b.tools.camera_setup()
    return sample


def test_a_miss_by_the_measured_height_feels_for_the_table_next(bench: Any) -> None:
    """The depth has the table 6 mm too high: the fingers close over the
    screw. The next pick finds the table, and that sets the depth right."""
    b = bench(top=_Bench.SEEN)
    b.tools.corrections.add(*(_low(b) for _ in range(3)))
    b.desk.low = -0.006
    out = b.pick(0.30, 0.005, 0.006)
    assert out["surface_by"] == "wrist depth" and out["holding"] == "no", out
    assert "left" in b.tools.corrections.doubted
    out = b.pick(0.34, 0.005, 0.006)
    assert out["surface_by"] == "touch" and out["holding"] == "yes", out
    assert "missed" in out["why_not_wrist"]
    assert "left" not in b.tools.corrections.doubted
    assert b.pushed < 9.0


def test_without_a_height_to_trust_it_goes_by_touch_as_before(bench: Any) -> None:
    b = bench(top=_Bench.SEEN + 0.008)
    b.desk.holes = 0.998
    out = b.pick(0.30, 0.005, 0.005)
    assert out["surface_by"] == "touch" and out["holding"] == "yes", out
    assert "too little" in out["why_not_wrist"]
    assert b.tools.correction("left", "wrist").samples == 0
    b.wrist = False
    out = b.pick(0.34, 0.005, 0.005)
    assert "isn't in the 3D scene" in out["why_not_wrist"]


def test_the_camera_is_where_the_model_has_it_or_it_is_not_used() -> None:
    from types import SimpleNamespace

    session = SimpleNamespace(
        controller=SimpleNamespace(
            planner=SimpleNamespace(
                kinematics=SimpleNamespace(
                    urdf=NANO, robot_model=None, gripper=None, jelly=None
                )
            )
        )
    )
    tip = np.eye(4)
    tip[:3, 3] = [0.4, 0.2, 0.3]
    mount = _mount()
    # The scene's pose wobbles: the model's is taken.
    seen = tip @ mount
    seen[:3, 3] += 0.004
    got = measure.camera_in_tip(session, "left", tip, seen)
    assert np.allclose(got, mount)
    seen[:3, 3] += 0.05
    assert measure.camera_in_tip(session, "left", tip, seen) is None


# -- the deliberate touch ---------------------------------------------------------------------------


def _overhead_look(b: Any, camera: str = "overhead") -> None:
    from almond_axol.agent.robot import Look

    frame = clouds.decode_cloud(b.latest_cloud(camera))
    h, w = frame.depth.shape
    b.tools._looks[camera] = Look(  # noqa: SLF001
        camera=camera, epoch=b.epoch, K=frame.K,
        T_scene_cam=frame.T_scene_cam, grid=(w, h), image=(w, h), shown=(w, h),
        depth=frame.depth, rgb=np.zeros((h, w, 3), np.uint8),
    )  # fmt: skip


def _wrist_look(b: Any) -> None:
    _overhead_look(b, "left_arm")


def test_a_height_check_touches_bare_spots_and_sets_both_cameras(bench: Any) -> None:
    b = bench(top=_Bench.SEEN + 0.012)
    b.desk.low = -0.002
    b.desk.about = np.array([0.35, 0.25])
    b.gap = 0.03
    b.tools.max_width = lambda session, arm: 0.095  # type: ignore[method-assign]
    _overhead_look(b)
    out = b.tools.check_heights(None, "left", (68, 48, 90, 70), spots=3)
    assert len(out["spots"]) == 3 and not out.get("skipped"), out
    wrist, head = out["wrist_camera"], out["overhead_camera"]
    assert wrist["before_mm"] == pytest.approx(2.0, abs=1.0)
    assert wrist["after_mm"] < 1.0 and wrist["within_mm"] < 2.0
    assert head["before_mm"] == pytest.approx(12.0, abs=2.0) and head["after_mm"] < 2.5
    assert b.pushed < 9.0 and not b.closed_at
    at = np.array([s["at_cm"][:2] for s in out["spots"]])
    apart = [np.linalg.norm(p - q) for i, p in enumerate(at) for q in at[:i]]
    assert min(apart) > 4.0
    # From then on a screw is picked without a touch.
    out = b.pick(0.33, 0.005, 0.006)
    assert out["surface_by"] == "wrist depth" and "touched" not in out, out
    assert out["holding"] == "yes"


def test_a_height_check_is_refused_when_it_cannot_run(bench: Any) -> None:
    b = bench(top=_Bench.SEEN)
    with pytest.raises(AgentError, match="Look through"):
        b.tools.check_heights(None, "left", (10, 10, 60, 60))
    _overhead_look(b)
    with pytest.raises(AgentError, match="too little depth"):
        b.tools.check_heights(None, "left", (10, 10, 12, 12))
    b.session.contact_threshold = lambda: 0.0
    with pytest.raises(AgentError, match="can't feel a touch"):
        b.tools.check_heights(None, "left", (40, 30, 90, 80))


def test_the_bench_reads_saved_clouds_and_prints_the_bias(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import wrist_depth_bench as bench_script

    data = np.load(DATA)
    tip = data["lined_tip"]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack(quat_axes(list(tip[3:]))), tip[:3]
    for i, mm in enumerate([*data["lined_mm"], data["lined_mm"][0]]):
        (tmp_path / f"r_{i}.bin").write_bytes(
            clouds.encode_cloud(
                1,
                i + 1,
                0.0,
                "right_arm",
                tuple(data["lined_K"]),
                T @ _mount("right"),
                mm / 1e3,
                b"x",
                (160, 100),
            )  # fmt: skip
        )
    args = ["--frames", str(tmp_path), "--urdf", NANO, "--true", "right=93.1",
            "--part", "40"]  # fmt: skip
    assert bench_script.main(args) == 0
    said = capsys.readouterr().out
    assert "left wrist: no depth came" in said and "right wrist, 4 frames" in said
    bias = float(said.split("BIAS")[1].split()[0])
    assert abs(bias) < 0.5 and "NOT TRUSTED" not in said
    assert bench_script.main(["--frames", str(tmp_path / "none"), "--urdf", NANO]) == 1
