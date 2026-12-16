"""A box measured from a wrist camera above it (almond_axol/agent/container.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from almond_axol.agent import container as c

W, H = 320, 200
K = (161.0, 161.0, 159.5, 99.5)
DESK = 0.30


def _camera(at: tuple[float, float, float], lean: float = 35.0) -> np.ndarray:
    """A wrist camera at ``at``, looking down and ``lean`` degrees forward."""
    a = math.radians(lean)
    z = np.array([math.sin(a), 0.0, -math.cos(a)])
    x = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = at
    return T


def _blocks(
    centre: tuple[float, float], size: tuple[float, float], high: float, turn: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The four walls of a box: each a middle, half sizes and a rotation."""
    a = math.radians(turn)
    R = np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )
    out = []
    sx, sy = size
    for dx, dy, hx, hy in (
        (sx / 2, 0, 0.001, sy / 2), (-sx / 2, 0, 0.001, sy / 2),
        (0, sy / 2, sx / 2, 0.001), (0, -sy / 2, sx / 2, 0.001),
    ):  # fmt: skip
        mid = R @ [dx, dy, 0] + [*centre, DESK + high / 2]
        out.append((mid, np.array([hx, hy, high / 2]), R))
    return out


def _depth(T: np.ndarray, blocks: list, noise: float = 0.0005) -> np.ndarray:
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1)
    d = rays.reshape(-1, 3) @ T[:3, :3].T
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (DESK - o[2]) / d[:, 2]
        t[(t <= 0) | (t > 1.5)] = np.inf
        for mid, half, R in blocks:
            p, q = (o - mid) @ R, d @ R
            lo, hi = (-half - p) / q, (half - p) / q
            near = np.minimum(lo, hi).max(axis=1)
            far = np.maximum(lo, hi).min(axis=1)
            t = np.where((near <= far) & (near > 0), np.minimum(t, near), t)
    t += np.random.default_rng(1).normal(0, noise, t.shape)
    return np.where(np.isfinite(t) & (t > 0.03), t, 0.0).reshape(H, W)


def _measure(blocks: list, near: tuple[float, float], at: tuple = (0.36, 0.0, 0.50)):
    T = _camera(at)
    points = c.points_of(_depth(T, blocks), K, T)
    return c.measure(points, np.array([*near, DESK + 0.03]))


@pytest.mark.parametrize("turn", [0, 20, 45, 80])
@pytest.mark.parametrize("off", [(0.0, 0.0), (0.04, 0.02), (-0.03, -0.03)])
def test_a_box_is_measured_wherever_it_was_thought_to_be(
    turn: int, off: tuple[float, float]
) -> None:
    at, size = (0.46, 0.01), (0.085, 0.112)
    rim, why = _measure(_blocks(at, size, 0.05, turn), (at[0] + off[0], at[1] + off[1]))
    assert rim is not None, why
    assert np.linalg.norm(rim.centre[:2] - at) < 0.004
    assert rim.centre[2] == pytest.approx(DESK + 0.05, abs=0.003)
    assert rim.height == pytest.approx(0.05, abs=0.003)
    assert np.allclose(rim.size, size, atol=0.006)
    assert rim.seen > 0.55 and not rim.cut
    assert rim.room == pytest.approx(size[0] / 2, abs=0.006)
    # The long side runs the box's way.
    way = math.degrees(math.atan2(rim.v[1], rim.v[0])) % 180
    assert min(abs(way - (turn + 90) % 180), 180 - abs(way - (turn + 90) % 180)) < 4


def _wall(points: list[tuple[float, float]], at: tuple[float, float], high: float):
    """A wall along a closed line of points round ``at``: any shape."""
    out = []
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True):
        a = math.atan2(y2 - y1, x2 - x1)
        R = np.array(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )
        mid = np.array([at[0] + (x1 + x2) / 2, at[1] + (y1 + y2) / 2, DESK + high / 2])
        half = np.array([math.hypot(x2 - x1, y2 - y1) / 2, 0.0015, high / 2])
        out.append((mid, half, R))
    return out


def _round(radius: float, sides: int = 24) -> list[tuple[float, float]]:
    steps = [2 * math.pi * k / sides for k in range(sides)]
    return [(radius * math.cos(a), radius * math.sin(a)) for a in steps]


@pytest.mark.parametrize(
    ("shape", "high", "room"),
    [
        (_round(0.04), 0.08, 0.04),  # a cup
        (_round(0.08), 0.05, 0.08),  # a bowl
        (_round(0.06, 6), 0.06, 0.052),  # six sides
        ([(-0.09, -0.06), (0.09, -0.06), (0.09, 0.06), (-0.09, 0.06)], 0.02, 0.06),  # a tray
        ([(-0.06, -0.05), (0.06, -0.05), (0.0, 0.07)], 0.05, 0.042),  # three sides
    ],
)  # fmt: skip
def test_an_opening_of_any_shape_is_found(
    shape: list, high: float, room: float
) -> None:
    at = (0.47, 0.0)
    rim, why = _measure(_wall(shape, at, high), (0.45, 0.02), (0.36, 0.0, 0.56))
    assert rim is not None, why
    assert rim.height == pytest.approx(high, abs=0.005)
    assert rim.room == pytest.approx(room, abs=0.008)
    # The place to let go has that much room in the real thing.
    x, y = rim.centre[0] - at[0], rim.centre[1] - at[1]
    for (x1, y1), (x2, y2) in zip(shape, shape[1:] + shape[:1], strict=True):
        n = np.array([y2 - y1, x1 - x2]) / math.hypot(x2 - x1, y2 - y1)
        assert abs(float(n @ [x - x1, y - y1])) > room - 0.008


def test_what_lies_in_the_box_or_beside_it_is_not_its_rim() -> None:
    at = (0.46, 0.0)
    part = (
        np.array([0.45, 0.01, DESK + 0.012]),
        np.array([0.03, 0.008, 0.012]),
        np.eye(3),
    )
    tool = (
        np.array([0.45, 0.13, DESK + 0.02]),
        np.array([0.05, 0.02, 0.02]),
        np.eye(3),
    )
    rim, why = _measure([*_blocks(at, (0.085, 0.112), 0.05, 10), part, tool], at)
    assert rim is not None, why
    assert np.linalg.norm(rim.centre[:2] - at) < 0.004


def test_a_box_the_view_cuts_off_is_said_to_be() -> None:
    """Its middle is then only the way to go: the gripper moves and looks
    again."""
    at = (0.46, 0.21)
    rim, why = _measure(_blocks(at, (0.085, 0.112), 0.05, 0), at)
    assert rim is None or rim.cut, why
    if rim is not None:
        assert rim.centre[1] > 0.08


def test_no_box_is_no_box() -> None:
    block = (
        np.array([0.46, 0.0, DESK + 0.025]),
        np.array([0.04, 0.05, 0.025]),
        np.eye(3),
    )
    rim, why = _measure([block], (0.46, 0.0))
    assert rim is None and "no opening" in why
    rim, why = _measure([], (0.46, 0.0))
    assert rim is None and "nothing with a rim" in why
    empty = np.zeros((H, W))
    T = _camera((0.36, 0.0, 0.5))
    rim, why = c.measure(c.points_of(empty, K, T), np.array([0.46, 0.0, 0.33]))
    assert rim is None and "surface" in why


# -- letting go only over the middle -----------------------------------------------


class _Arm:
    """A gripper over a box whose rim its wrist camera measures."""

    def __init__(
        self, box_at: tuple[float, float], kept_at: tuple[float, float]
    ) -> None:
        self.at = np.array([*box_at, DESK + 0.05])
        self.tip = np.array([*kept_at, DESK + 0.2])
        self.moves: list[list[float]] = []
        self.sees = True
        self.hardware = True

    def _on_hardware(self) -> bool:
        return self.hardware

    def _check(self) -> None:
        return None

    def _session(self) -> None:
        return None

    def _tip(self, _session: object, _arm: str) -> tuple[list[float], None]:
        return self.tip.tolist(), None

    def move_to(self, _arm: str, to: list[float], *_a: object, **_k: object) -> None:
        self.moves.append(to)
        self.tip = np.array(to)


def _over(arm: _Arm, kept_at: tuple[float, float], tmp_path, monkeypatch):  # noqa: ANN001, ANN202
    from almond_axol.agent import flow
    from almond_axol.agent import workspace as ws

    space = ws.Workspace(tmp_path / "workspace.json")
    box = space.put(
        ws.Item(
            name="white box", kind="container", words="white box",
            scene=[*kept_at, DESK + 0.02], torso=[*kept_at, DESK + 0.02],
            width=0.02, length=0.075, height=0.02, camera="overhead", seen=0.0,
            status=ws.ON_DESK, arm="right",
        )
    )  # fmt: skip

    def see(_tools, _box, _arm, _T, _hang):  # noqa: ANN001, ANN202
        if not arm.sees:
            return None, "nothing with a rim shows there"
        # Far off, the view cuts the box: its middle seems nearer than it is.
        off = arm.at[:2] - arm.tip[:2]
        far = float(np.linalg.norm(off)) > 0.05
        centre = np.array([*(arm.tip[:2] + off * (0.8 if far else 1.0)), arm.at[2]])
        half = np.array([0.0425, 0.0, 0.0]), np.array([0.0, 0.056, 0.0])
        return c.Rim(centre, *half, 0.05, 0.0425, 0.9, far), ""

    monkeypatch.setattr(flow, "_see_rim", see)

    def poses(opening, rim_z):  # noqa: ANN001, ANN202
        at = np.array([*opening["centre"][:2], rim_z])
        return at + [0, 0, 0.05], at + [0, 0, 0.12]

    out: dict = {}
    got, why = flow._centre_over(  # noqa: SLF001
        arm, space, box, "right", [0, 0, 0, 1], np.eye(4), poses, [], out
    )
    return got, why, out


def test_the_gripper_goes_over_the_middle_the_wrist_camera_measured(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """Recorded on a robot: the box kept 8 cm from where it is, as a strip 2
    cm wide. The part was dropped beside it."""
    arm = _Arm((0.46, -0.01), (0.49, 0.065))
    box, why, out = _over(arm, (0.49, 0.065), tmp_path, monkeypatch)
    assert why is None, why
    assert np.linalg.norm(arm.tip[:2] - arm.at[:2]) < 0.008
    assert 1 <= len(arm.moves) <= 3
    assert box.scene[:2] == pytest.approx([0.46, -0.01], abs=1e-6)
    assert (box.width, box.length) == pytest.approx((0.085, 0.112))
    assert box.refined and box.height == pytest.approx(0.05)
    assert out["rim_by"] == "right_arm camera" and out["opening_cm"] == [8.5, 11.2]


def test_nothing_is_let_go_where_the_rim_does_not_show(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    arm = _Arm((0.46, 0.0), (0.46, 0.0))
    arm.sees = False
    _box, why, _out = _over(arm, (0.46, 0.0), tmp_path, monkeypatch)
    assert why is not None and "doesn't show the rim of white box" in why
    assert arm.moves == []
    # A robot without a camera there goes by the place kept.
    arm.hardware = False
    assert _over(arm, (0.46, 0.0), tmp_path, monkeypatch)[1] is None


def test_a_part_hanging_in_front_of_the_camera_is_not_the_rim() -> None:
    """What the gripper holds is seen too, higher than the rim."""
    at = (0.46, 0.0)
    part = (
        np.array([0.43, 0.0, DESK + 0.13]),
        np.array([0.03, 0.012, 0.012]),
        np.eye(3),
    )
    blocks = [*_blocks(at, (0.085, 0.112), 0.05, 10), part]
    T = _camera((0.36, 0.0, 0.52))
    points = c.points_of(_depth(T, blocks), K, T)
    near = np.array([*at, DESK + 0.03])
    rim, why = c.measure(points, near, below=DESK + 0.10)
    assert rim is not None, why
    assert np.linalg.norm(rim.centre[:2] - at) < 0.012
    assert rim.height == pytest.approx(0.05, abs=0.004)


def test_a_part_hanging_along_the_fingers_is_not_the_rim() -> None:
    """Recorded on a robot: a resistor 5 cm long, held across its middle,
    turned in the jaws and hung 5 cm below the fingertips, over the box.
    Taken to hang half its length, its lower end stood in the opening: the
    place with most room moved away from it, the gripper followed, and the
    part with it (1.3, 3.9, then 8 cm), until the box left the view."""
    from almond_axol.agent import flow
    from almond_axol.agent import workspace as ws

    at = (0.46, 0.0)
    resistor = ws.Item(name="near resistor", width=0.014, length=0.051)
    tip = DESK + 0.05 + flow.LOOK_ABOVE_M
    part = (
        np.array([0.46, 0.0, tip - 0.03]),
        np.array([0.007, 0.007, 0.03]),
        np.eye(3),
    )
    T = _camera((0.36, 0.0, tip + 0.06))
    points = c.points_of(_depth(T, [*_blocks(at, (0.093, 0.11), 0.05, 0), part]), K, T)
    near = np.array([0.448, 0.02, DESK + 0.05])

    def centre(hang: float) -> np.ndarray:
        rim, why = c.measure(points, near, below=tip - hang - flow.HELD_CLEAR_M)
        assert rim is not None, why
        return rim.centre[:2]

    assert np.linalg.norm(centre(flow._hang_most(resistor)) - at) < 0.004  # noqa: SLF001
    # Half its length, as it was: the middle comes out 2 cm off, away from it.
    assert np.linalg.norm(centre(flow._hang(resistor)) - at) > 0.01  # noqa: SLF001


def test_part_of_a_rim_is_not_kept_and_is_gone_toward_a_step_at_a_time(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """A rim the view cuts off only says which way the box is: the box
    isn't kept as that part, and each step toward it is short."""
    arm = _Arm((0.46, -0.01), (0.49, 0.065))
    box, why, out = _over(arm, (0.49, 0.065), tmp_path, monkeypatch)
    assert why is None, why
    steps = [np.linalg.norm(np.subtract(b[:2], a[:2])) for a, b in zip(
        [[0.49, 0.065], *arm.moves], arm.moves, strict=False)]  # fmt: skip
    from almond_axol.agent import flow

    assert max(steps[:-1]) <= flow.CUT_STEP_M + 1e-6


def test_the_agents_own_place_over_the_box_is_used_when_the_rim_does_not_show(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    from almond_axol.agent import flow
    from almond_axol.agent import workspace as ws

    arm = _Arm((0.46, 0.0), (0.46, 0.0))
    arm.sees = False
    space = ws.Workspace(tmp_path / "workspace.json")
    box = space.put(
        ws.Item(
            name="white box", kind="container", words="white box",
            scene=[0.46, 0.0, DESK + 0.05], torso=[0.46, 0.0, DESK + 0.05],
            width=0.078, length=0.103, height=0.05, camera="overhead", seen=0.0,
            status=ws.ON_DESK, arm="right",
        )
    )  # fmt: skip
    monkeypatch.setattr(flow, "_see_rim", lambda *_a: (None, "too little shows"))
    resistor = ws.Item(name="near resistor", width=0.014, length=0.051)

    def over(at: tuple[float, float]) -> str | None:
        arm.tip = np.array([*at, DESK + 0.2])
        return flow._centre_over(  # noqa: SLF001
            arm, space, box, "right", [0, 0, 0, 1], np.eye(4), None, [], {},
            resistor, here=True,
        )[1]  # fmt: skip

    assert over((0.466, 0.001)) is None
    assert arm.moves == []
    # Near a wall, or past it: nothing is let go.
    why = over((0.46, 0.035))
    assert why is not None and "too near its walls" in why
