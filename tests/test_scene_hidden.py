"""What the robot's own arm hides stays in the scene, and a wrist camera
that is placed a little wrong frees nothing.

The simulated head camera draws the robot's arms into its depth here
(``robot=True``), so an arm between the camera and the table hides the table
as it does on the robot. The scene hub runs on the engine through
:class:`EngineWorker`, so ``SceneHub.obstacles`` is what a plan would get.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT, World, tabletop_world
from almond_axol.scene import feed
from almond_axol.scene import worker as worker_mod
from almond_axol.scene.posing import MASK_MARGIN_M, RobotPoser
from almond_axol.scene.sim import WorldRenderer, draw_spheres, pinhole, sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.voxels import PROVEN, SHOWN, ChunkedScene
from almond_axol.scene.worker import EngineOptions, SceneEngine
from almond_axol.serve.scene_link import SceneHub
from tests.test_scene_worker import Rig

# A white open box on the table, where the left gripper is in OVER.
BOX = (0.652, 0.057)
BOX_SIZE = (0.14, 0.12, 0.06)
# The left arm reaching over the box (the pose a place ended in on the
# robot), and the lift height that puts its fingers just above the rim.
OVER = np.array([0.833, 0.026, -0.781, 0.888, 0.58, 0.83, -1.491, 0.45])
LIFT = 0.9
HEAD = "head_camera_left_optical"


def desk(box: bool = True) -> World:
    """The simulator's table, with the open box on it."""
    world = tabletop_world()
    if box:
        cx, cy = BOX
        sx, sy, h = BOX_SIZE
        white = (240, 240, 240)
        world.add_box(cx, cy, sx, sy, 0.01, z0=TABLE_HEIGHT, color=white)
        for dx, dy, wx, wy in (
            (-(sx - 0.01) / 2, 0.0, 0.01, sy),
            ((sx - 0.01) / 2, 0.0, 0.01, sy),
            (0.0, -(sy - 0.01) / 2, sx, 0.01),
            (0.0, (sy - 0.01) / 2, sx, 0.01),
        ):
            world.add_box(cx + dx, cy + dy, wx, wy, h, z0=TABLE_HEIGHT, color=white)
    return world


def in_box(points: np.ndarray) -> np.ndarray:
    """Which points are the box's walls (above the table top's own cells)."""
    p = np.asarray(points, np.float64)
    return (
        (np.abs(p[:, 0] - BOX[0]) < BOX_SIZE[0] / 2 + 0.02)
        & (np.abs(p[:, 1] - BOX[1]) < BOX_SIZE[1] / 2 + 0.02)
        & (p[:, 2] > TABLE_HEIGHT + 0.025)
        & (p[:, 2] < TABLE_HEIGHT + BOX_SIZE[2] + 0.03)
    )


class EngineWorker:
    """The scene hub's worker, on a :class:`Rig`'s engine."""

    lods = (0, 1)

    def __init__(self, rig: Rig) -> None:
        self.rig = rig

    def start(self, sources: Any) -> None:
        pass

    def stop(self) -> None:
        pass

    def feed(self, batch: Any) -> None:
        pass

    def take_updates(self) -> list[bytes]:
        out, self.rig.updates = self.rig.updates, []
        return out

    def snapshot(self) -> list[bytes]:
        return self.rig.engine.snapshot()

    def pick(self, origin: Any, direction: Any) -> Any:
        return self.rig.engine.pick(origin, direction)

    def reset(self) -> None:
        self.rig.engine.reset()

    def set_paused(self, paused: bool) -> None:
        self.rig.engine.set_paused(paused)

    def status(self) -> dict[str, Any]:
        return self.rig.engine.status()

    def unproven(self, centre: Any, radius: float) -> np.ndarray:
        return self.rig.engine.unproven(centre, radius)


@pytest.fixture
def desk_rig():  # noqa: ANN201
    """A head camera that sees the robot's own arms, over the desk with the
    box, and the scene hub on it."""
    spec = sim_spec("overhead", world="tabletop", robot=True)
    rig = Rig([spec])
    rig.lift = LIFT
    rig.engine.cams["overhead"].sim.renderer = WorldRenderer(desk())
    owner = object()
    feed.set_depth_sources(owner, [spec])

    def torso(_frame: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, :4] = np.asarray(rig.engine.torso_from_scene()).reshape(3, 4)
        return T

    hub = SceneHub(
        worker_factory=lambda: EngineWorker(rig),
        lidar_present=lambda: False,
        torso_from_scene=torso,
    )
    # Drive the pump by hand: pretend its thread is running.
    hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    try:
        yield rig, hub
    finally:
        feed.clear(owner)
        feed.clear_history()


def _box_obstacles(hub: SceneHub, *, under_arm: bool = False) -> tuple[Any, np.ndarray]:
    """The hub's obstacles and which of them are the box (scene frame)."""
    hub._step()
    obstacles = hub.obstacles(under_arm=under_arm)
    assert obstacles is not None
    T = np.linalg.inv(hub.torso_from_scene())
    in_scene = obstacles.points @ T[:3, :3].T + T[:3, 3]
    return obstacles, in_box(in_scene)


def test_a_box_the_arm_hides_stays_an_obstacle_until_it_is_seen_gone(
    desk_rig: tuple[Rig, SceneHub],
) -> None:
    rig, hub = desk_rig
    rig.run(3.0)
    _obstacles, box = _box_obstacles(hub)
    seen = int(box.sum())
    assert seen > 25

    # The arm reaches over the box: the head camera loses most of it.
    rig.q_left = OVER
    rig.run(4.5)
    scene = rig.engine.scene
    cells = np.floor(rig.points() / scene.voxel).astype(np.int64)
    cells = cells[in_box(rig.points())]
    _state, last = scene.lookup(cells)
    hidden = last < (rig.now - rig.engine.t0) - 3.0
    assert hidden.sum() > 0.5 * seen
    # Every cell of it is still an obstacle ...
    obstacles, box = _box_obstacles(hub, under_arm=True)
    assert int(box.sum()) >= seen
    # ... and marked as a thing in the room, not the arm's own outline.
    assert obstacles.solid is not None and obstacles.solid[box].all()

    # Someone takes the box while the arm still hides it. No camera can
    # tell: what the arm covers stays.
    rig.engine.cams["overhead"].sim.renderer = WorldRenderer(desk(box=False))
    rig.run(4.0)
    _obstacles, box = _box_obstacles(hub)
    assert int(box.sum()) >= hidden.sum()

    # The arm leaves, and the head camera sees the table bare there.
    rig.q_left = np.zeros(8)
    rig.run(12.0)
    _obstacles, box = _box_obstacles(hub)
    assert int(box.sum()) == 0


def test_a_plan_that_starts_over_the_box_keeps_clear_of_it(
    desk_rig: tuple[Rig, SceneHub],
) -> None:
    """The planner drops the scene's points on the arm where it starts (its
    own outline in the depth). Asked for what the arm covers, it keeps the
    box the gripper is in."""
    from tests.test_jog import _kinematics

    rig, hub = desk_rig
    rig.run(3.0)
    # The gripper goes down into the box: the lift lowers the torso.
    rig.q_left = OVER
    rig.lift = LIFT - 0.09
    rig.run(4.5)
    kin = _kinematics()
    kin.set_lift(rig.lift)
    q = np.zeros(14)
    q[:7] = OVER[:7]
    plain, box = _box_obstacles(hub)
    assert int(box.sum()) > 25
    kept = kin.scene_obstacles(plain, q)
    marked, box = _box_obstacles(hub, under_arm=True)
    safe = kin.scene_obstacles(marked, q)
    assert kept is not None and safe is not None

    def of_box(obstacles: Any) -> int:
        T = np.linalg.inv(hub.torso_from_scene())
        return int(in_box(obstacles.points @ T[:3, :3].T + T[:3, 3]).sum())

    # As the page plans: the walls next to the gripper are gone.
    assert of_box(kept) < 0.7 * int(box.sum())
    # With what the arm covers: every wall is there.
    assert of_box(safe) == int(box.sum())


def test_the_sim_head_camera_sees_the_arm_in_front_of_the_table() -> None:
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    T = poser.base_from(HEAD, lift_raised=LIFT)
    K = pinhole(320, 200, 100.0)
    depth, rgb = WorldRenderer(desk()).render(T, K, 320, 200)
    centres, radii = poser.spheres(OVER, np.zeros(8), LIFT)
    with_arm, _rgb = draw_spheres(depth, rgb, K, T, centres, radii)
    nearer = with_arm < depth - 0.02
    assert nearer.sum() > 1000
    # What it draws is the robot: the mask takes all of it out again.
    mask = poser.robot_mask(with_arm, K, T, OVER, np.zeros(8), LIFT)
    assert mask[nearer].mean() > 0.99


# -- the voxel rules ---------------------------------------------------------------

_SIZE = (640, 400)
_K = pinhole(*_SIZE, 90.0)
_DOWN = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [0, 0, 0, 1.0]]
)
_RGB = np.full((_SIZE[1], _SIZE[0], 3), 128, np.uint8)
_FLOOR = np.full((_SIZE[1], _SIZE[0]), 1.0, np.float32)
PLATE_Z = 0.3


def _xyz(idx: np.ndarray) -> np.ndarray:
    i = idx.astype(np.int64)
    return np.stack([i % 32, (i // 32) % 32, i // 1024], axis=1)


def _scene_points(scene: ChunkedScene) -> np.ndarray:
    """The centres of the shown cells."""
    parts = [
        (np.asarray(k) * 32 + _xyz(c.idx[(c.hits & SHOWN) != 0]) + 0.5) * scene.voxel
        for k, c in scene._chunks.items()  # noqa: SLF001
        if c.n
    ]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def _plate(scene: ChunkedScene, *, away: bool = True) -> None:
    """Fuse a level plate 30 cm above the floor, seen from 1 m up."""
    depth = np.full_like(_FLOOR, 1.0 - PLATE_Z)
    for i in range(4):
        scene.integrate(depth, _RGB, _K, _DOWN, 0.1 * i, away=away)


def _of_plate(scene: ChunkedScene, side: int = 0) -> int:
    """The plate's shown cells in the middle of the view (``side`` -1: its
    left half only, 1: its right half)."""
    p = _scene_points(scene)
    if not len(p):
        return 0
    on = (np.abs(p[:, 0]) < 0.4) & (np.abs(p[:, 1]) < 0.25)
    on &= np.abs(p[:, 2] - PLATE_Z) < 0.03
    if side:
        on &= p[:, 0] * side > 0.02
    return int(on.sum())


def test_nothing_is_carved_through_the_pixels_the_robot_covers() -> None:
    # The plate is gone and the camera sees the floor, but every other
    # stripe of four pixels is the robot (its fingers, a cable). The carving
    # grid takes the nearest depth in each block of four pixels, so the
    # pixels between the stripes would speak for the whole block.
    on_robot = np.zeros(_FLOOR.shape, bool)
    on_robot[:, ((np.arange(_SIZE[0]) + 2) // 4) % 2 == 0] = True
    cut = np.where(on_robot, np.float32(0.0), _FLOOR)

    free = ChunkedScene()
    _plate(free)
    plate = _of_plate(free)
    assert plate > 500
    kept = ChunkedScene()
    _plate(kept)
    for i in range(8):
        free.integrate(cut, _RGB, _K, _DOWN, 1.0 + 0.1 * i)
        kept.integrate(cut, _RGB, _K, _DOWN, 1.0 + 0.1 * i, blocked=on_robot)
    # Depth 0 alone: the plate behind the robot's pixels was freed.
    assert _of_plate(free) == 0
    # With the robot's pixels blocked, all of it stays.
    assert _of_plate(kept) == plate
    # Where the robot covers nothing, the camera frees what it sees past.
    half = np.zeros(_FLOOR.shape, bool)
    half[:, : _SIZE[0] // 2] = True
    cut = np.where(half, np.float32(0.0), _FLOOR)
    for i in range(8):
        kept.integrate(cut, _RGB, _K, _DOWN, 2.0 + 0.1 * i, blocked=half)
    assert _of_plate(kept, 1) == 0
    assert _of_plate(kept, -1) > 0.4 * plate


def test_a_proven_cell_in_the_robots_band_keeps_its_state() -> None:
    def band(points: np.ndarray) -> np.ndarray:
        return points[:, 0] < 0.0  # the robot is over the left half

    # A plate seen with the robot away is proven: the band keeps it.
    proven = ChunkedScene()
    _plate(proven, away=True)
    plate = _of_plate(proven)
    assert all(
        np.all((c.hits & PROVEN) != 0)
        for c in proven._chunks.values()  # noqa: SLF001
    )
    for i in range(10):
        proven.integrate(_FLOOR, _RGB, _K, _DOWN, 1.0 + 0.1 * i, keep=band)
    assert _of_plate(proven, 1) == 0
    assert _of_plate(proven, -1) > 0.4 * plate
    # The same cells seen only with the robot next to them are its own
    # outline in the depth: a clear view frees them, band or not.
    smear = ChunkedScene()
    _plate(smear, away=False)
    assert _of_plate(smear) == plate
    for i in range(10):
        smear.integrate(_FLOOR, _RGB, _K, _DOWN, 1.0 + 0.1 * i, keep=band)
    assert _of_plate(smear) == 0
    # Once the robot is gone from there, the proven cells go too.
    for i in range(10):
        proven.integrate(
            _FLOOR, _RGB, _K, _DOWN, 3.0 + 0.1 * i, keep=lambda p: p[:, 0] < -9
        )
    assert _of_plate(proven) == 0


def test_unproven_lists_the_cells_never_seen_with_the_robot_away() -> None:
    scene = ChunkedScene()
    _plate(scene, away=False)
    centre = np.array([0.0, 0.0, PLATE_Z])
    maybe = scene.unproven(centre, 0.2)
    assert len(maybe) > 50
    centres = (maybe + 0.5) * scene.voxel
    assert np.all(np.linalg.norm(centres - centre, axis=1) <= 0.2)
    # One clear look proves them.
    depth = np.full_like(_FLOOR, 1.0 - PLATE_Z)
    scene.integrate(depth, _RGB, _K, _DOWN, 1.0, away=True)
    assert len(scene.unproven(centre, 0.2)) == 0


# -- wrist cameras -----------------------------------------------------------------


def _off(
    T: np.ndarray, shift: tuple[float, float, float], tilt_deg: float
) -> np.ndarray:
    """A camera pose reported ``shift`` (m) and ``tilt_deg`` about its own x
    off from where the camera is."""
    a = math.radians(tilt_deg)
    R = np.array(
        [[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    )
    out = np.array(T, float)
    out[:3, :3] = out[:3, :3] @ R
    out[:3, 3] += shift
    return out


def _wrist_over_the_box() -> np.ndarray:
    """A wrist camera 30 cm above the box, looking down at it."""
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    T[:3, 3] = (BOX[0] - 0.05, BOX[1], TABLE_HEIGHT + 0.36)
    return T


def _head_scene() -> tuple[ChunkedScene, np.ndarray]:
    """The desk and the box as the head camera fuses them, and the head
    camera's pose."""
    poser = RobotPoser.from_urdf(urdf_path(AxolModel.MOBILE))
    T_head = poser.base_from(HEAD, lift_raised=LIFT)
    K = pinhole(640, 400, 100.0)
    depth, rgb = WorldRenderer(desk()).render(T_head, K, 640, 400)
    scene = ChunkedScene()
    for i in range(6):
        scene.integrate(depth, rgb, K, T_head, 0.1 * i, away=True)
    return scene, T_head


@pytest.mark.parametrize("carve", [True, False])
def test_a_wrist_camera_placed_three_centimetres_off_frees_nothing(carve: bool) -> None:
    """The wrist cameras' depth lands 2 to 3 cm and 5 to 7 degrees off on the
    robot. Carving with such a view erases the box's walls and part of the
    table top. Filling gaps only, it erases nothing and adds no second copy
    of what the head camera already holds."""
    scene, _T_head = _head_scene()
    before = _scene_points(scene)
    fill = worker_mod.WRIST_FILL_RANGE_M
    walls = int(in_box(before).sum())
    near = (np.abs(before[:, 0] - BOX[0]) < 0.3) & (np.abs(before[:, 1] - BOX[1]) < 0.3)
    table = int((near & (np.abs(before[:, 2] - TABLE_HEIGHT) < 0.02)).sum())
    assert walls > 25 and table > 500

    T_true = _wrist_over_the_box()
    K = pinhole(640, 400, 110.0)
    depth, rgb = WorldRenderer(desk()).render(T_true, K, 640, 400)
    T_said = _off(T_true, (0.025, 0.015, -0.01), 6.0)
    for i in range(20):
        scene.integrate(
            depth, rgb, K, T_said, 1.0 + 0.1 * i,
            min_range=0.1, max_range=1.2 if carve else fill, carve=carve,
            insert_filter=None if carve else scene.gap_filter(),
        )  # fmt: skip
    after = _scene_points(scene)
    walls_left = int(in_box(after).sum())
    near = (np.abs(after[:, 0] - BOX[0]) < 0.3) & (np.abs(after[:, 1] - BOX[1]) < 0.3)
    table_left = int((near & (np.abs(after[:, 2] - TABLE_HEIGHT) < 0.02)).sum())
    held = {tuple(c) for c in np.floor(before / scene.voxel).astype(int).tolist()}
    now = {tuple(c) for c in np.floor(after / scene.voxel).astype(int).tolist()}
    print(
        f"carve={carve}: box wall cells {walls} -> {walls_left}, table top cells "
        f"{table} -> {table_left}, cells freed {len(held - now)}, added {len(now - held)}"
    )
    if carve:
        # What fusing the wrist cameras did until now.
        assert len(held - now) > 20
    else:
        assert held <= now
        # No second table top over the first: nothing new above the bare
        # table (the far sides of the things on it are new, and welcome).
        added = (np.array(sorted(now - held), float).reshape(-1, 3) + 0.5) * scene.voxel
        bare = np.ones(len(added), bool)
        for item in desk().boxes[1:]:
            bare &= (
                np.maximum(
                    np.abs(added[:, 0] - item.cx) - item.sx / 2,
                    np.abs(added[:, 1] - item.cy) - item.sy / 2,
                )
                > 0.08
            )
        over = (added[:, 2] > TABLE_HEIGHT + 0.02) & (added[:, 2] < TABLE_HEIGHT + 0.2)
        assert int((bare & over).sum()) == 0


def test_a_wrist_camera_fills_what_the_head_camera_cannot_see() -> None:
    scene, T_head = _head_scene()
    before = {
        tuple(c)
        for c in np.floor(_scene_points(scene) / scene.voxel).astype(int).tolist()
    }
    # Behind the tall green box (0.7, -0.2), from the head camera: its shadow
    # on the table. A wrist camera above it sees that part of the table.
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    T[:3, 3] = (0.86, -0.25, TABLE_HEIGHT + 0.4)
    K = pinhole(640, 400, 110.0)
    depth, rgb = WorldRenderer(desk()).render(T, K, 640, 400)
    shadow = lambda p: (  # noqa: E731
        (p[:, 0] > 0.80) & (p[:, 0] < 0.90) & (np.abs(p[:, 1] + 0.26) < 0.05)
        & (np.abs(p[:, 2] - TABLE_HEIGHT) < 0.03)
    )  # fmt: skip
    had = int(shadow(_scene_points(scene)).sum())
    for i in range(6):
        scene.integrate(
            depth, rgb, K, T, 1.0 + 0.1 * i, min_range=0.1,
            max_range=worker_mod.WRIST_FILL_RANGE_M,
            carve=False, insert_filter=scene.gap_filter(),
        )  # fmt: skip
    after = _scene_points(scene)
    assert int(shadow(after).sum()) > had + 5
    assert before <= {
        tuple(c) for c in np.floor(after / scene.voxel).astype(int).tolist()
    }


def test_real_wrist_cameras_only_fill_gaps(monkeypatch: pytest.MonkeyPatch) -> None:
    real_wrist = DepthSourceSpec("left_arm", 7, "ZED X Nano", "depth-shm", {}, "SVGA")
    real_head = DepthSourceSpec("overhead", 8, "ZED X Mini", "depth-shm", {}, "HD1200")
    assert worker_mod.fuses_into_scene(real_wrist)
    assert not worker_mod.carves_scene(real_wrist)
    assert worker_mod.carves_scene(real_head)
    assert worker_mod.carves_scene(sim_spec("left_arm", world="tabletop"))
    monkeypatch.setattr(worker_mod, "REAL_WRISTS_CARVE", True)
    assert worker_mod.carves_scene(real_wrist)


def test_the_engine_fuses_a_camera_that_may_not_carve_as_gap_filling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    real = ChunkedScene.integrate

    def spy(self: ChunkedScene, *args: Any, **kw: Any) -> Any:
        calls.append(kw)
        return real(self, *args, **kw)

    monkeypatch.setattr(ChunkedScene, "integrate", spy)
    monkeypatch.setattr(worker_mod, "carves_scene", lambda spec: False)
    rig = Rig([sim_spec("overhead", world="tabletop")], fine=False)
    assert rig.run(1.0) > 0
    assert calls and all(kw["carve"] is False for kw in calls)
    assert all(kw["insert_filter"] is not None and kw["away"] is False for kw in calls)
    # A camera that carves passes the robot's band and proves what it sees.
    calls.clear()
    monkeypatch.setattr(worker_mod, "carves_scene", lambda spec: True)
    rig = Rig([sim_spec("overhead", world="tabletop")], fine=False)
    assert rig.run(1.0) > 0
    assert all(kw["carve"] and kw["keep"] is not None for kw in calls)
    assert all(isinstance(kw["away"], np.ndarray) for kw in calls)
    assert MASK_MARGIN_M == 0.06
    engine = SceneEngine(rig.poser, EngineOptions(), clock=lambda: 0.0)
    assert len(engine.unproven((0.0, 0.0, 0.0), 1.0)) == 0
