"""The scene worker: engine rules, sim end to end, depth-shm path, the handle."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from almond_axol.constants import AxolModel, urdf_path
from almond_axol.nav.sim import TABLE_HEIGHT, tabletop_world
from almond_axol.scene import worker as worker_mod
from almond_axol.scene.feed import BaseSample, FeedBatch, JointSample
from almond_axol.scene.fine import (
    COVER_OFF,
    RANGE_M,
    REACH_M,
    ZONE_HYSTERESIS_M,
    FineLevel,
)
from almond_axol.scene.floor import FloorFit, correction
from almond_axol.scene.history import pose_distance
from almond_axol.scene.live import message_kind
from almond_axol.scene.posing import NO_WRIST_LINK, RobotPoser, pose_at
from almond_axol.scene.protocol import (
    FINE_LOD,
    FLAG_DELETE_CHUNK,
    FLAG_REPLACE_ALL,
    chunk_points,
    decode_chunk,
    octant,
)
from almond_axol.scene.sim import WorldRenderer, pinhole, sim_spec
from almond_axol.scene.types import DepthSourceSpec
from almond_axol.scene.worker import (
    EngineOptions,
    SceneEngine,
    SceneWorkerHandle,
    pack_batch,
    unpack_batch,
)

JELLY = urdf_path(AxolModel.MOBILE)
HEAD = "head_camera_left_optical"
TABLE = (0.65, 0.0)  # tabletop_world() table centre
BARE_TABLE = (0.85, 0.4)  # a spot on the table with no items near it


class Rig:
    """A SceneEngine on a fake clock, fed like the Teleop loop feeds it."""

    def __init__(self, sources: list[DepthSourceSpec], **options: object) -> None:
        self.now = 100.0
        self.seq = 0
        self.poser = RobotPoser.from_urdf(JELLY)
        self.engine = SceneEngine(
            self.poser, EngineOptions(**options), lods=(0, 1), clock=lambda: self.now
        )
        self.engine.set_sources(sources)
        self.lift = 1.0
        self.q_left = np.zeros(8)
        self.base: Callable[[float], tuple[np.ndarray, str, int]] = lambda t: (
            np.eye(4),
            "fixed",
            0,
        )
        self.updates: list[bytes] = []

    def run(self, seconds: float, *, dt: float = 0.1) -> int:
        """Advance ``seconds``: joints every 10 ms, a batch every ``dt``."""
        fused = 0
        for _ in range(round(seconds / dt)):
            joints, base = [], []
            for k in range(round(dt / 0.01)):
                t = self.now + k * 0.01
                self.seq += 1
                joints.append(
                    JointSample(self.seq, t, self.q_left, np.zeros(8), self.lift)
                )
                T, src, epoch = self.base(t)
                self.seq += 1
                base.append(BaseSample(self.seq, t, T, src, epoch))  # type: ignore[arg-type]
            self.now += dt
            self.engine.feed(FeedBatch(tuple(joints), tuple(base)))
            fused += self.engine.step()
            self.updates.extend(self.engine.take_updates())
        return fused

    def points(self) -> np.ndarray:
        msgs = [decode_chunk(m) for m in self.engine.snapshot(0)]
        pts = [chunk_points(m) for m in msgs if m.n]
        return np.concatenate(pts) if pts else np.zeros((0, 3))


def _look_at_table(rig: Rig) -> tuple[np.ndarray, np.ndarray]:
    T = rig.poser.base_from(HEAD, lift_raised=rig.lift)
    origin = T[:3, 3]
    target = np.array([*BARE_TABLE, TABLE_HEIGHT])
    return origin, target - origin


# -- sim end to end ----------------------------------------------------------------


def test_sim_tabletop_to_chunks_to_a_pick_on_the_table() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    assert rig.run(3.0) >= 6
    chunks = [decode_chunk(m) for m in rig.updates]
    # LOD 0 and 1 for every change, and the 1 cm octants near the grippers.
    assert chunks and {c.lod for c in chunks} == {-1, 0, 1}
    pts = rig.points()
    on_table = (
        (np.abs(pts[:, 0] - TABLE[0]) < 0.3)
        & (np.abs(pts[:, 1] - TABLE[1]) < 0.55)
        & (np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.03)
    )
    assert on_table.sum() > 1000
    hit = rig.engine.pick(*_look_at_table(rig))
    assert hit is not None
    assert hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
    assert abs(hit.point[0] - TABLE[0]) < 0.35
    np.testing.assert_allclose(hit.normal, [0, 0, 1], atol=0.15)
    status = rig.engine.status()
    assert status["state"] == "live" and status["frame"] == "base"
    assert status["voxels"] == rig.engine.scene.voxel_count > 0
    cam = status["cameras"][0]
    assert cam["slot"] == "overhead" and cam["state"] == "live" and cam["fps"] > 2
    poses = rig.engine.camera_poses()
    assert poses[0]["slot"] == "overhead" and len(poses[0]["m"]) == 12
    assert poses[0]["fov"][0] == pytest.approx(100.0)
    # The torso carries the floor fit, which is a hair off level on
    # simulated depth.
    torso = np.array(rig.engine.torso_from_scene()).reshape(3, 4)
    np.testing.assert_allclose(torso[:, :3], np.eye(3), atol=1e-3)


def _fine(rig: Rig) -> list:
    return [c for c in map(decode_chunk, rig.engine.snapshot()) if c.lod == FINE_LOD]


def test_one_cm_octants_near_the_grippers_cover_their_two_cm_cells() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(3.0)
    fine = _fine(rig)
    assert fine and all(c.n for c in fine)
    status = rig.engine.status()
    assert status["fineVoxel"] == pytest.approx(0.01)
    assert status["fine"]["shown"] == len(fine) <= status["fine"]["chunks"]
    head = rig.poser.base_from(HEAD, lift_raised=rig.lift)[:3, 3]
    grippers = rig.engine._grippers_at(rig.now - 0.1)  # noqa: SLF001
    assert len(grippers) == 2
    level = rig.engine.fine
    assert level is not None
    for c in fine:
        pts = chunk_points(c)
        # Cell centres on the 1 cm grid, inside the octant's 0.32 m cube.
        np.testing.assert_allclose(pts / 0.01 % 1, 0.5, atol=1e-3)
        lo = np.array(c.key) * 0.64 + octant(c.sub) * 0.32
        assert np.all((pts >= lo) & (pts <= lo + 0.32))
        # The zone: near a gripper, and close enough to the head camera.
        corners = lo + np.array(np.meshgrid([0, 0.32], [0, 0.32], [0, 0.32])).T.reshape(
            -1, 3
        )
        far = np.linalg.norm(corners - head, axis=1).max()
        assert far <= RANGE_M + ZONE_HYSTERESIS_M
        near = min(np.linalg.norm(np.clip(g, lo, lo + 0.32) - g) for g in grippers)
        assert near <= REACH_M + ZONE_HYSTERESIS_M
        # Shown only where the 1 cm cells explain the 2 cm ones.
        key = (c.key[0] * 2 + (c.sub & 1), c.key[1] * 2 + (c.sub >> 1 & 1))
        key = (*key, c.key[2] * 2 + (c.sub >> 2 & 1))
        assert level.coverage(rig.engine.scene, key, c.idx) >= COVER_OFF
    # A pick near the grippers lands on a 1 cm cell face.
    origin = head
    target = chunk_points(max(fine, key=lambda c: c.n))[0]
    hit = rig.engine.pick(origin, target - origin)
    assert hit is not None
    assert np.linalg.norm(hit.point - target) < 0.05


def test_octants_are_withdrawn_when_the_grippers_leave() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(2.0)
    shown = {(c.key, c.sub) for c in _fine(rig)}
    assert shown
    rig.engine.take_updates()
    far = [np.array([20.0, 0.0, 1.0])]
    rig.engine._grippers_at = lambda t: far  # noqa: SLF001
    rig.run(0.5)
    out = [decode_chunk(m) for m in rig.engine.take_updates() + rig.updates[-200:]]
    gone = {(c.key, c.sub) for c in out if c.lod == FINE_LOD and c.delete_chunk}
    assert shown <= gone
    assert _fine(rig) == [] and rig.engine.fine.voxel_count == 0


def test_a_changed_octant_is_resent_at_most_every_resend_interval() -> None:
    level = FineLevel(0.02, resend_s=0.2)
    key = (2, 0, 4)
    level.active = {key}
    level.published = {key}
    dirty: list[tuple[set, set]] = []
    level.scene.take_dirty = lambda: dirty.pop() if dirty else (set(), set())
    level.encode = lambda k, epoch: bytes(k)

    def sends(now: float, changed: bool) -> int:
        if changed:
            dirty.append(({key}, set()))
        return len(level.take_messages(1, now))

    assert sends(0.0, True) == 1
    # Changed again within 0.2 s: held, then sent once it is due.
    assert sends(0.1, True) == 0
    assert sends(0.15, False) == 0
    assert sends(0.2, False) == 1
    assert sends(0.25, False) == 0
    # Leaving the zone sends the delete at once and drops what was held.
    assert sends(0.3, True) == 0
    level.active = set()
    out = level.take_messages(1, 0.31)
    assert len(out) == 1 and decode_chunk(out[0]).delete_chunk
    assert sends(0.6, False) == 0


def test_the_fine_level_can_be_turned_off() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")], fine=False)
    rig.run(2.0)
    assert {decode_chunk(m).lod for m in rig.updates} == {0, 1}
    assert rig.engine.status()["fineVoxel"] is None


@pytest.mark.parametrize("anchor", [True, False])
def test_a_head_camera_higher_than_the_model_still_puts_the_floor_on_zero(
    anchor: bool,
) -> None:
    # The real camera sits 9 cm above where the URDF and lift put it (as
    # measured on a robot): every point lands 9 cm low unless the floor
    # anchor corrects the pose.
    rig = Rig([sim_spec("overhead", world="tabletop")], floor_anchor=anchor)
    cam = rig.engine.cams["overhead"]
    render = cam.sim.frame
    up = np.eye(4)
    up[2, 3] = 0.09
    cam.sim.frame = lambda t, T: render(t, up @ T)
    assert rig.run(3.0) >= 6
    pts = rig.points()
    floor = pts[(pts[:, 2] < 0.2) & (np.abs(pts[:, 1]) > 0.7)]
    assert len(floor) > 500
    z = float(np.median(floor[:, 2]))
    status = rig.engine.status()
    if anchor:
        assert -0.02 < z < 0.02
        assert (pts[:, 2] < -0.05).mean() < 0.002
        assert status["floor"]["offsetM"] == pytest.approx(0.09, abs=0.02)
    else:
        assert z < -0.06
        assert status["floor"] is None


def _T(rows: list[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :4] = np.asarray(rows, float).reshape(3, 4)
    return T


def test_a_body_higher_than_the_model_takes_the_arms_with_the_head_camera() -> None:
    # The lift reads 9 cm low: the torso and everything on it (the head
    # camera, the arms, the wrist cameras) sit 9 cm above the model. The
    # floor fit must move them together, not the head camera against the
    # arms.
    wrist = "left_wrist_camera_optical"
    rig = Rig(
        [sim_spec("overhead", world="tabletop"), sim_spec("left_arm", world="tabletop")]
    )
    # The left arm held out to the side: its wrist camera looks at floor
    # the head camera doesn't see.
    rig.q_left[1] = -0.7
    poser = rig.poser
    model = {
        link: poser.base_from(link, rig.q_left, np.zeros(8), 1.0)
        for link in (HEAD, "root", "left_gripper", wrist)
    }
    truth = np.eye(4)
    truth[2, 3] = 0.09
    for cam in rig.engine.cams.values():
        cam.sim.frame = lambda t, T, render=cam.sim.frame: render(t, truth @ T)
    assert rig.run(4.0) >= 12
    status = rig.engine.status()
    assert status["floor"]["offsetM"] == pytest.approx(0.09, abs=0.02)
    assert status["floor"]["tiltDeg"] < 0.3
    fix = _T(status["floor"]["fix"])
    lin, ang = pose_distance(fix, truth)
    assert lin < 0.02 and ang == 0.0
    # The floor is on zero, where only the wrist camera sees it too: no
    # second floor 9 cm below.
    pts = rig.points()
    floor = pts[(pts[:, 2] < 0.2) & (np.abs(pts[:, 1]) > 0.7) & (pts[:, 0] > 0.2)]
    assert len(floor) > 500 and abs(float(np.median(floor[:, 2]))) < 0.02
    T_wrist = truth @ model[wrist]
    seen = T_wrist[:3, 3] - T_wrist[:3, 2] * (T_wrist[2, 3] / T_wrist[2, 2])
    assert seen[0] < 0.0, "behind the head camera's view"
    by_wrist = pts[np.hypot(pts[:, 0] - seen[0], pts[:, 1] - seen[1]) < 0.15]
    assert len(by_wrist) > 50 and abs(float(np.median(by_wrist[:, 2]))) < 0.02
    assert (pts[:, 2] < -0.05).mean() < 0.002
    # The torso is where it really is ...
    T_scene_torso = np.linalg.inv(_T(rig.engine.torso_from_scene()))
    lin, ang = pose_distance(T_scene_torso, truth @ model["root"])
    assert lin < 0.02 and ang < math.radians(0.4)
    # ... so a point on the table is where the arm has to go: 9 cm lower
    # in the torso frame than the model's lift height alone would say.
    spot = np.array([*BARE_TABLE, TABLE_HEIGHT, 1.0])
    for_arm = (np.linalg.inv(T_scene_torso) @ spot)[:3]
    real = (np.linalg.inv(truth @ model["root"]) @ spot)[:3]
    uncorrected = (np.linalg.inv(model["root"]) @ spot)[:3]
    np.testing.assert_allclose(for_arm, real, atol=0.02)
    assert uncorrected[2] - for_arm[2] > 0.06
    # The camera stays where the URDF mounts it on the torso.
    shown = {c["slot"]: _T(c["m"]) for c in rig.engine.camera_poses()}
    T_scene_head = shown["overhead"]
    np.testing.assert_allclose(
        np.linalg.inv(T_scene_torso) @ T_scene_head,
        np.linalg.inv(model["root"]) @ model[HEAD],
        atol=1e-4,
    )
    # The arms and a wrist camera come along.
    engine = rig.engine
    for link in ("left_gripper", wrist):
        _s, T_scene_link, _src = pose_at(poser, engine.history, link, rig.now - 0.2)
        assert T_scene_link is not None
        if link == wrist:
            np.testing.assert_allclose(shown["left_arm"], T_scene_link, atol=1e-4)
        np.testing.assert_allclose(
            np.linalg.inv(T_scene_torso) @ T_scene_link,
            np.linalg.inv(model["root"]) @ model[link],
            atol=1e-4,
        )
    # Closing the head camera drops the correction.
    engine.set_sources([])
    assert poser.body_fix is None


def test_a_head_camera_off_alone_leaves_the_wrist_floor_on_zero() -> None:
    # Only the head camera sits 9 cm above where the model puts it (its own
    # mount or depth, not the lift): the arms and the wrist camera are where
    # the URDF says. The head's floor fit raises the torso 9 cm; the wrist
    # camera, which sees the floor itself, must not take that and draw a
    # second floor 9 cm up.
    wrist = "left_wrist_camera_optical"
    rig = Rig(
        [sim_spec("overhead", world="tabletop"), sim_spec("left_arm", world="tabletop")]
    )
    rig.q_left[1] = -0.7
    poser = rig.poser
    T_model = poser.base_from(wrist, rig.q_left, np.zeros(8), 1.0)
    up = np.eye(4)
    up[2, 3] = 0.09
    head = rig.engine.cams["overhead"]
    head.sim.frame = lambda t, T, render=head.sim.frame: render(t, up @ T)
    assert rig.run(4.0) >= 12
    assert rig.engine.status()["floor"]["offsetM"] == pytest.approx(0.09, abs=0.02)
    pts = rig.points()
    seen = T_model[:3, 3] - T_model[:3, 2] * (T_model[2, 3] / T_model[2, 2])
    assert seen[0] < 0.0, "behind the head camera's view"
    by_wrist = pts[np.hypot(pts[:, 0] - seen[0], pts[:, 1] - seen[1]) < 0.15]
    assert len(by_wrist) > 50
    assert abs(float(np.median(by_wrist[:, 2]))) < 0.02
    # The page draws the wrist camera where it is, not 9 cm up.
    shown = {c["slot"]: _T(c["m"]) for c in rig.engine.camera_poses()}
    _s, T_raw, _src = pose_at(poser, rig.engine.history, wrist, rig.now - 0.2, raw=True)
    assert T_raw is not None
    assert abs(shown["left_arm"][2, 3] - T_raw[2, 3]) < 0.02


def test_a_tilted_floor_is_measured_but_the_torso_stays_straight() -> None:
    # The head camera looks 1.5 degrees further down than the model says (its
    # calibration is off): the floor looks tilted. The base, the column and
    # the torso stand straight, so the fit corrects the height alone and
    # reports the tilt.
    rig = Rig([sim_spec("overhead", world="tabletop")])
    cam = rig.engine.cams["overhead"]
    poser = rig.poser
    head = poser.base_from(HEAD, None, None, 1.0, raw=True)
    tilt = math.radians(1.5)
    normal = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    off = correction(FloorFit(normal, 0.0, 0), head[:2, 3])
    render = cam.sim.frame
    cam.sim.frame = lambda t, T: render(t, off @ T)
    assert rig.run(4.0) >= 6
    floor = rig.engine.status()["floor"]
    assert floor["tiltDeg"] == pytest.approx(1.5, abs=0.3)
    assert abs(floor["tiltXYDeg"][0]) == pytest.approx(1.5, abs=0.3)
    assert abs(floor["offsetM"]) < 0.02
    fix = _T(floor["fix"])
    np.testing.assert_allclose(fix[:3, :3], np.eye(3))
    np.testing.assert_allclose(fix[:2, 3], 0.0)
    T_scene_torso = np.linalg.inv(_T(rig.engine.torso_from_scene()))
    np.testing.assert_allclose(
        T_scene_torso[:3, :3], poser.base_from("root")[:3, :3], atol=1e-9
    )


def test_an_item_taken_off_the_table_fades_from_the_scene() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(2.0)
    world = tabletop_world()
    red = next(b for b in world.boxes if b.color == (200, 40, 40))
    lo, hi = red.bounds()

    def in_red(p: np.ndarray) -> np.ndarray:
        return np.all((p >= lo - 0.01) & (p <= hi + 0.01), axis=1) & (
            p[:, 2] > TABLE_HEIGHT + 0.025
        )

    assert in_red(rig.points()).sum() > 10
    world.boxes.remove(red)
    rig.engine.cams["overhead"].sim.renderer = WorldRenderer(world)
    rig.run(3.0)
    assert in_red(rig.points()).sum() == 0


def test_frames_from_a_moving_camera_are_skipped() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.lift = 0.0

    def ramp(seconds: float) -> None:
        for _ in range(round(seconds / 0.1)):
            rig.lift = (rig.lift + 0.15) % 1.0  # 1.5x the travel per second
            rig.run(0.1)

    ramp(2.0)
    cam = rig.engine.status()["cameras"][0]
    assert cam["skipped"]["moving"] >= 3
    assert rig.engine.scene.voxel_count == 0
    assert rig.engine.status()["pose"]["quality"] == "moving"


def test_odometry_pauses_while_driving_and_clears_after_travel() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    x = {"v": 0.0, "x0": 0.0, "t0": 0.0}

    def odom(t: float) -> tuple[np.ndarray, str, int]:
        T = np.eye(4)
        T[0, 3] = x["x0"] + x["v"] * max(0.0, t - x["t0"])
        return T, "odometry", 0

    rig.base = odom
    assert rig.run(1.5) > 0
    epoch = rig.engine.scene.epoch
    # Drive forward at 0.1 m/s for 1.5 s: no frames are fused meanwhile.
    x.update(v=0.1, t0=rig.now)
    fused_before = rig.engine.status()["cameras"][0]["skipped"]["moving"]
    assert rig.run(1.5) == 0
    assert rig.engine.status()["cameras"][0]["skipped"]["moving"] > fused_before
    # Stop 15 cm on: the scene starts over once the base has settled.
    x.update(x0=0.1 * (rig.now - x["t0"]), v=0.0, t0=rig.now)
    rig.updates.clear()
    assert rig.run(2.0) > 0
    assert rig.engine.scene.epoch == epoch + 1
    clears = [
        decode_chunk(m)
        for m in rig.updates
        if decode_chunk(m).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    ]
    assert clears and clears[0].epoch == epoch + 1


def test_a_new_map_epoch_clears_the_scene() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    epoch = {"e": 1}
    rig.base = lambda t: (np.eye(4), "lidar", epoch["e"])
    rig.run(1.5)
    assert rig.engine.scene.voxel_count > 0
    assert rig.engine.status()["frame"] == "map"
    assert rig.engine.status()["mapEpoch"] == 1
    before = rig.engine.scene.epoch
    epoch["e"] = 2
    rig.updates.clear()
    rig.run(0.1)
    assert rig.engine.scene.epoch == before + 1
    assert decode_chunk(rig.updates[0]).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    assert rig.engine.status()["mapEpoch"] == 2


def test_pause_and_a_lost_robot_stop_fusion() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.base = lambda t: (np.eye(4), "lidar", 1)
    rig.engine.set_paused(True)
    assert rig.run(1.0) == 0
    assert rig.engine.status()["state"] == "paused"
    assert rig.engine.status()["cameras"][0]["state"] == "paused"
    rig.engine.set_paused(False)
    rig.engine.set_pose_lost(True)
    assert rig.run(1.0) == 0
    status = rig.engine.status()
    assert status["pose"]["quality"] == "lost" and "lost" in status["message"]
    rig.engine.set_pose_lost(False)
    assert rig.run(1.0) > 0


def test_cameras_without_a_frame_in_the_model_are_unavailable() -> None:
    spec = DepthSourceSpec("left_arm", 7, "ZED X Nano", "depth-shm", {}, "SVGA")
    rig = Rig([spec])
    status = rig.engine.status()
    assert status["state"] == "error"
    assert status["cameras"][0]["state"] == "unavailable"
    assert status["cameras"][0]["message"] == NO_WRIST_LINK
    rig.engine.set_sources([])
    assert rig.engine.status()["state"] == "off"


def test_a_parked_camera_keeps_one_snapshot_and_refreshes_it() -> None:
    from almond_axol.scene import views as captured

    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(2.0)
    first = [m for m in rig.engine.take_views() if captured.message_kind(m) == "view"]
    assert len(first) == 1
    view = captured.decode_view(first[0])
    assert view.slot == "overhead" and view.epoch == rig.engine.scene.epoch
    assert rig.engine.status()["views"]["count"] == 1
    # The table and its items: some view shows them, the floor behind not
    # necessarily; a point far off is a gap.
    assert rig.engine.view_coverage(
        np.array([[*BARE_TABLE, TABLE_HEIGHT], [40.0, 0.0, 0.0]])
    ).tolist() == [True, False]
    # Parked past the refresh: a new one replaces it.
    rig.run(captured.REFRESH_S + 0.5)
    kinds = [
        (captured.message_kind(m), captured.message_id(m))
        for m in rig.engine.take_views()
    ]
    assert ("update", view.id) in kinds
    assert sum(k == "view" for k, _ in kinds) == 1
    assert rig.engine.status()["views"]["count"] == 1
    # A reset drops them all.
    rig.engine.reset()
    (clear,) = rig.engine.take_views()
    assert captured.update_flags(clear) == captured.FLAG_CLEAR
    assert rig.engine.status()["views"]["count"] == 0


def test_snapshots_can_be_turned_off() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")], views=False)
    rig.run(2.0)
    assert rig.engine.take_views() == []
    assert rig.engine.status()["views"] is None


def test_reset_clears_and_bumps_the_epoch() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])
    rig.run(1.5)
    rig.engine.take_updates()
    rig.engine.reset()
    out = rig.engine.take_updates()
    assert {decode_chunk(m).flags for m in out} == {
        FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    }
    assert rig.engine.scene.voxel_count == 0
    assert decode_chunk(rig.engine.snapshot(1)[0]).lod == 1


# -- the depth-shm path --------------------------------------------------------------


class _FakeDepthReader:
    """A :class:`DepthMapReader` serving one rendered map, ``hz`` new ones a
    second (10).

    ``clock`` drives it: the map taken at each tick is readable 30 ms later.
    """

    def __init__(self, depth: np.ndarray, rgb: np.ndarray, K: tuple, clock: dict):
        self.depth, self.rgb, self.K, self.clock = depth, rgb, K, clock
        self.seq = 0
        self.hz = 10.0

    def _stamp(self) -> float:
        return float(np.floor((self.clock["now"] - 0.03) * self.hz) / self.hz)

    def latest_seq(self) -> int:
        return round(self._stamp() * self.hz)

    def request(self) -> None:
        pass

    def read_latest(self) -> tuple[np.ndarray, np.ndarray, float]:
        self.seq = self.latest_seq()
        return self.depth, self.rgb, self._stamp()

    def close(self) -> None:
        pass


def _depth_rig(
    monkeypatch: pytest.MonkeyPatch, clock: dict, *, size: tuple[int, int] = (960, 600)
) -> SceneEngine:
    """A SceneEngine reading 10 Hz neural depth maps of the tabletop off ``clock``."""
    world = WorldRenderer(tabletop_world())
    poser = RobotPoser.from_urdf(JELLY)
    T_cam = poser.base_from(HEAD, lift_raised=1.0)
    K = pinhole(*size, 100.0)
    depth, rgb = world.render(T_cam, K, *size)

    import almond_axol.video.depth_frames as depth_frames

    monkeypatch.setattr(
        depth_frames,
        "DepthMapReader",
        lambda meta: _FakeDepthReader(depth.astype(np.float32), rgb, K, clock),
    )
    engine = SceneEngine(
        poser, EngineOptions(), lods=(0, 1), clock=lambda: clock["now"]
    )
    spec = DepthSourceSpec(
        "overhead", 1234, "ZED X Mini", "depth-shm", {"fps": 10}, "HD1200"
    )
    engine.set_sources([spec])
    return engine


def test_depth_maps_from_shared_memory_reach_the_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    poser = RobotPoser.from_urdf(JELLY)
    seq = 0
    for _ in range(300):
        seq += 1
        engine.feed(
            FeedBatch(
                (JointSample(seq, clock["now"], np.zeros(8), np.zeros(8), 1.0),),
                (BaseSample(seq, clock["now"], np.eye(4), "fixed", 0),),
            )
        )
        engine.step()
        engine.take_updates()
        clock["now"] = round(clock["now"] + 0.01, 3)
    status = engine.status()
    assert status["backend"] == "zed-sdk"
    assert status["cameras"][0]["fps"] > 9
    assert status["stepMs"] > 0
    assert status["cameras"][0]["mapSize"] == [960, 600]
    assert abs(status["floor"]["offsetM"]) < 0.02
    T = poser.base_from(HEAD, lift_raised=1.0)
    origin = T[:3, 3]
    hit = engine.pick(origin, np.array([*BARE_TABLE, TABLE_HEIGHT]) - origin)
    assert hit is not None
    assert hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
    engine.close()


def test_a_camera_without_neural_depth_says_why() -> None:
    message = "The neural depth model isn't prepared on this computer."
    spec = DepthSourceSpec(
        "overhead", 99, "ZED X Mini", "depth-shm", {"error": message}, "HD1200"
    )
    rig = Rig([spec])
    rig.run(0.5)
    cam = rig.engine.status()["cameras"][0]
    assert cam["state"] == "unavailable"
    assert cam["message"] == message


def _drive(engine: SceneEngine, clock: dict, seconds: float, seq: int = 0) -> int:
    """Step ``engine`` every 10 ms for ``seconds`` on a parked robot."""
    for _ in range(round(seconds / 0.01)):
        seq += 1
        engine.feed(
            FeedBatch(
                (JointSample(seq, clock["now"], np.zeros(8), np.zeros(8), 1.0),),
                (BaseSample(seq, clock["now"], np.eye(4), "fixed", 0),),
            )
        )
        engine.step()
        engine.take_updates()
        clock["now"] = round(clock["now"] + 0.01, 3)
    return seq


def test_a_camera_whose_depth_stops_shows_as_stalled_then_comes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    seq = _drive(engine, clock, 1.0)
    cam = engine.status()["cameras"][0]
    assert cam["state"] == "live" and cam["fps"] > 5
    reader = engine.cams["overhead"].reader
    frozen = reader._stamp()
    reader._stamp = lambda: frozen  # the camera stopped after an Argus restart
    seq = _drive(engine, clock, worker_mod.CAMERA_STALL_S - 0.5, seq)
    assert engine.status()["cameras"][0]["state"] == "live"
    seq = _drive(engine, clock, 1.0, seq)
    status = engine.status()
    cam = status["cameras"][0]
    assert cam["state"] == "stalled"
    assert cam["message"] == worker_mod.CAMERA_STALLED
    # The only camera went quiet: the scene says so.
    assert status["message"] == worker_mod.CAMERA_STALLED
    # The camera is reopened: fresh maps again.
    del reader._stamp
    _drive(engine, clock, 0.5, seq)
    status = engine.status()
    assert status["cameras"][0]["state"] == "live"
    assert status["message"] is None
    engine.close()


def test_maps_with_old_capture_times_do_not_count_as_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # After an Argus restart the camera can deliver maps whose capture
    # times lag by seconds: each is skipped as stale, and the camera must not
    # read "live" at 0 fps.
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    seq = _drive(engine, clock, 1.0)
    reader = engine.cams["overhead"].reader
    reader._stamp = lambda: float(np.floor((clock["now"] - 3.0) * 10) / 10)
    _drive(engine, clock, worker_mod.CAMERA_STALL_S + 1.0, seq)
    cam = engine.status()["cameras"][0]
    assert cam["state"] == "stalled"
    assert cam["fps"] == 0.0
    engine.close()


def test_a_depth_camera_that_never_gives_a_map_stalls_after_its_start_time() -> None:
    spec = DepthSourceSpec(
        "overhead", 1234, "ZED X Mini", "depth-shm", {"fps": 10}, "HD1200"
    )
    rig = Rig([spec])
    rig.run(worker_mod.CAMERA_START_S - 1.0)
    assert rig.engine.status()["cameras"][0]["state"] == "live"
    rig.run(2.0)
    assert rig.engine.status()["cameras"][0]["state"] == "stalled"
    # Paused, nothing is read: it reads "paused", and resuming starts over.
    rig.engine.set_paused(True)
    rig.now += 30.0
    assert rig.engine.status()["cameras"][0]["state"] == "paused"
    rig.engine.set_paused(False)
    assert rig.engine.status()["cameras"][0]["state"] == "live"


def test_late_jittery_lidar_poses_keep_the_full_frame_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Lidar poses: one per 100 ms scan, stamped mid-scan, published 200 ms
    # later, with a few mm of jitter on a parked base. Each frame waits for
    # the pose after it; a newer frame must not take its place.
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    rng = np.random.default_rng(0)
    seq, fused, late = 0, 0, []
    for i in range(400):
        now = clock["now"]
        seq += 1
        joints = (JointSample(seq, now, np.zeros(8), np.zeros(8), 1.0),)
        if i % 10 == 0:
            T = np.eye(4)
            T[:2, 3] = rng.normal(0.0, 0.003, 2)
            late.append((now - 0.05, now + 0.15, T))
        base = []
        for stamp, due, T in [s for s in late if s[1] <= now]:
            seq += 1
            base.append(BaseSample(seq, stamp, T, "lidar", 1))
        late = [s for s in late if s[1] > now]
        engine.feed(FeedBatch(joints, tuple(base)))
        fused += engine.step()
        clock["now"] = round(now + 0.01, 3)
    assert fused >= 36
    assert engine.status()["cameras"][0]["fps"] > 9


def _plain_lens(monkeypatch: pytest.MonkeyPatch, engine: SceneEngine) -> None:
    """Live view UVs without a factory calibration file (a distortion-free lens)."""
    from almond_axol.scene.live import ideal_uv_map

    monkeypatch.setattr(
        engine.live, "_uv_for", lambda _spec, _K, size: ideal_uv_map(size)
    )


def test_the_live_view_goes_out_before_the_lidar_pose_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Lidar poses come 200 ms late; fusion waits for them, the live view
    # doesn't. Each frame fuses once, later, and reuses the live view's
    # robot mask.
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    _plain_lens(monkeypatch, engine)
    masks = []
    real_mask = engine._mask_robot_base
    monkeypatch.setattr(
        engine, "_mask_robot_base", lambda *a: masks.append(1) or real_mask(*a)
    )
    seq, fused, late = 0, 0, []
    for i in range(300):
        now = clock["now"]
        seq += 1
        joints = (JointSample(seq, now, np.zeros(8), np.zeros(8), 1.0),)
        if i % 10 == 0:
            late.append((now - 0.05, now + 0.15))
        base = []
        for stamp, _due in [s for s in late if s[1] <= now]:
            seq += 1
            base.append(BaseSample(seq, stamp, np.eye(4), "lidar", 1))
        late = [s for s in late if s[1] > now]
        engine.feed(FeedBatch(joints, tuple(base)))
        fused += engine.step()
        engine.take_live()
        clock["now"] = round(now + 0.01, 3)
    cam = engine.status()["cameras"][0]
    # Read 30 ms after capture, and sent on the next step.
    assert cam["liveAgeMs"] <= 50
    assert cam["liveFps"] > 9 and cam["fps"] > 9
    assert fused >= 25
    assert len(masks) <= engine.live.frames + 2
    assert engine.status()["liveStepMs"] > 0


def test_a_fast_camera_fuses_at_fuse_hz_and_shows_every_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    _plain_lens(monkeypatch, engine)
    fake = engine.cams["overhead"]
    reader = None
    seq = 0
    for _ in range(300):
        seq += 1
        engine.feed(
            FeedBatch(
                (JointSample(seq, clock["now"], np.zeros(8), np.zeros(8), 1.0),),
                (BaseSample(seq, clock["now"], np.eye(4), "fixed", 0),),
            )
        )
        if reader is None and fake.reader is not None:
            reader = fake.reader
            reader.hz = 15.0  # 15 maps a second
        engine.step()
        engine.take_live()
        clock["now"] = round(clock["now"] + 0.01, 3)
    cam = engine.status()["cameras"][0]
    assert cam["liveFps"] == pytest.approx(15.0, abs=1.0)
    assert cam["fps"] == pytest.approx(worker_mod.FUSE_HZ, abs=1.0)


def test_fusion_on_its_own_thread_never_holds_up_the_live_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With fusion on a thread, step() only polls and publishes: every map
    still reaches the live view on time, fusion catches up behind it, and
    the scene reaches take_updates() without step() collecting it."""
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    _plain_lens(monkeypatch, engine)
    engine.start_fusion()
    fake = engine.cams["overhead"]
    seq = 0
    updates: list[bytes] = []
    live = 0
    try:
        for _ in range(200):
            seq += 1
            engine.feed(
                FeedBatch(
                    (JointSample(seq, clock["now"], np.zeros(8), np.zeros(8), 1.0),),
                    (BaseSample(seq, clock["now"], np.eye(4), "fixed", 0),),
                )
            )
            if fake.reader is not None:
                fake.reader.hz = 15.0
            engine.step()
            live += sum(1 for m in engine.take_live() if message_kind(m) == "frame")
            updates += engine.take_updates()
            clock["now"] = round(clock["now"] + 0.01, 3)
            time.sleep(0.005)
        deadline = time.perf_counter() + 5.0
        while (
            engine.status()["cameras"][0]["fps"] == 0 and time.perf_counter() < deadline
        ):
            time.sleep(0.05)
        time.sleep(0.3)
        updates += engine.take_updates()
        cam = engine.status()["cameras"][0]
    finally:
        engine.close()
    assert engine._fusion is None
    # 2 s of 15 Hz maps, every one shown.
    assert live >= 28
    assert cam["liveFps"] == pytest.approx(15.0, abs=1.0)
    assert cam["fps"] > 0
    assert updates


def test_frames_fuse_while_driving_at_a_shorter_range() -> None:
    rig = Rig([sim_spec("overhead", world="tabletop")])

    def driving(t: float) -> tuple[np.ndarray, str, int]:
        T = np.eye(4)
        T[0, 3] = 0.5 * (t - 100.0)  # 0.5 m/s, Jelly's driving speed
        return T, "lidar", 1

    rig.base = driving
    assert rig.run(2.0) > 0
    assert rig.engine.status()["cameras"][0]["skipped"]["moving"] == 0
    cam = next(iter(rig.engine.cams.values()))
    assert cam.fuse_range == pytest.approx(worker_mod.MOVING_RANGE_M)

    # Too fast to place: skipped.
    rig.base = lambda t: (driving(t * 3.0 - 200.0)[0], "lidar", 1)
    rig.run(1.0)
    assert rig.engine.status()["cameras"][0]["skipped"]["moving"] > 0

    # Parked again: the full range.
    rig.base = lambda t: (np.eye(4), "lidar", 1)
    rig.run(1.0)
    assert cam.fuse_range == pytest.approx(cam.max_range)


def _feed_still(engine: SceneEngine, t: float, seq: int) -> None:
    engine.feed(
        FeedBatch(
            (JointSample(seq, t, np.zeros(8), np.zeros(8), 1.0),),
            (BaseSample(seq, t, np.eye(4), "fixed", 0),),
        )
    )


def test_fusion_that_fell_behind_fuses_the_newest_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three maps queued with their poses known: fusion takes the newest and
    counts the older ones as stale (Teleop doesn't record: a fresh scene is
    worth more than a complete one)."""
    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    cam = engine.cams["overhead"]
    fused: list[float] = []
    real = engine._fuse
    monkeypatch.setattr(
        engine,
        "_fuse",
        lambda c, frame, *a, **kw: fused.append(frame.t) or real(c, frame, *a, **kw),
    )
    # 400 ms of maps read but not fused, poses every 10 ms.
    for seq in range(1, 42):
        _feed_still(engine, clock["now"], seq)
        if seq % 10 == 1:
            engine._poll_cam(cam, clock["now"])
        clock["now"] = round(clock["now"] + 0.01, 3)
    queued = [p.frame.t for p in cam.queue]
    assert len(queued) >= 3
    assert engine._fuse_next(cam, clock["now"]) == 1
    assert fused == [queued[-1]]
    assert not cam.queue
    assert cam.skipped["stale"] == len(queued) - 1
    engine.close()


def test_a_map_nobody_needs_is_not_cleaned(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nobody watching the live view or the clouds, a 15 Hz camera's
    maps are cleaned only for the frames fusion takes (10 a second)."""
    from almond_axol.scene import sdk_depth

    clock = {"now": 100.0}
    engine = _depth_rig(monkeypatch, clock)
    engine.set_outputs(live=False, clouds=False)
    cleaned: list[float] = []
    real = sdk_depth.SdkDepth.frame

    def frame(self, slot, t, *a):  # noqa: ANN001, ANN002, ANN202
        cleaned.append(t)
        return real(self, slot, t, *a)

    monkeypatch.setattr(sdk_depth.SdkDepth, "frame", frame)
    fake = engine.cams["overhead"]
    for seq in range(1, 301):
        _feed_still(engine, clock["now"], seq)
        if fake.reader is not None:
            fake.reader.hz = 15.0
        engine.step()
        clock["now"] = round(clock["now"] + 0.01, 3)
    cam = engine.status()["cameras"][0]
    assert cam["fps"] == pytest.approx(worker_mod.FUSE_HZ, abs=1.0)
    # 3 s of 15 Hz maps, about 30 of them fused.
    assert 25 <= len(cleaned) <= 33
    engine.close()


class _ClockDepthReader:
    """A :class:`DepthMapReader` serving one map ``hz`` times a second of
    real time (``time.perf_counter``, the scene's clock)."""

    def __init__(self, depth: np.ndarray, rgb: np.ndarray, K: tuple, hz: float):
        self.depth, self.rgb, self.K, self.hz = depth, rgb, K, hz
        self.seq = 0

    def _stamp(self) -> float:
        return float(np.floor((time.perf_counter() - 0.03) * self.hz) / self.hz)

    def latest_seq(self) -> int:
        return round(self._stamp() * self.hz)

    def request(self) -> None:
        pass

    def read_latest(self) -> tuple[np.ndarray, np.ndarray, float]:
        self.seq = self.latest_seq()
        return self.depth, self.rgb, self._stamp()

    def close(self) -> None:
        pass


def test_each_depth_camera_is_read_on_a_thread_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the worker process every depth camera reads, cleans and publishes
    on a thread of its own: a wrist camera whose maps take long to clean
    doesn't hold up the head camera's live view."""
    import almond_axol.video.depth_frames as depth_frames
    from almond_axol.scene import sdk_depth
    from almond_axol.scene.live import ideal_uv_map

    nano = urdf_path(
        AxolModel.MOBILE, gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
    )
    poser = RobotPoser.from_urdf(nano)
    size = (320, 200)
    K = pinhole(*size, 100.0)
    depth, rgb = WorldRenderer(tabletop_world()).render(
        poser.base_from(HEAD, lift_raised=1.0), K, *size
    )
    monkeypatch.setattr(
        depth_frames,
        "DepthMapReader",
        lambda meta: _ClockDepthReader(depth.astype(np.float32), rgb, K, 15.0),
    )
    real = sdk_depth.SdkDepth.frame

    def frame(self, slot, *a):  # noqa: ANN001, ANN002, ANN202
        if slot == "left_arm":
            time.sleep(0.3)
        return real(self, slot, *a)

    monkeypatch.setattr(sdk_depth.SdkDepth, "frame", frame)
    engine = SceneEngine(
        poser, EngineOptions(fine=False, coverage=False, views=False, clouds=False)
    )
    monkeypatch.setattr(
        engine.live, "_uv_for", lambda _spec, _K, size: ideal_uv_map(size)
    )
    engine.set_sources(
        [
            DepthSourceSpec(
                "overhead", 1, "ZED X Mini", "depth-shm", {"fps": 15}, "HD1200"
            ),
            DepthSourceSpec(
                "left_arm", 2, "ZED X Nano", "depth-shm", {"fps": 15}, "HD1200"
            ),
        ]
    )
    engine.start_fusion()
    engine.start_intake()
    assert set(engine._intake) == {"overhead", "left_arm"}
    try:
        seq = 0
        end = time.perf_counter() + 2.0
        while time.perf_counter() < end:
            seq += 1
            _feed_still(engine, time.perf_counter(), seq)
            # The worker's own loop: step() leaves the cameras to their threads.
            assert engine.step() == 0
            engine.take_live()
            engine.take_updates()
            time.sleep(0.01)
        cams = {c["slot"]: c for c in engine.status()["cameras"]}
    finally:
        engine.close()
    assert engine._intake == {}
    assert cams["overhead"]["liveFps"] > 10
    assert cams["overhead"]["fps"] > 5
    assert cams["left_arm"]["fps"] <= 4


# -- batches and the handle ---------------------------------------------------------


def test_batches_survive_the_pipe_format() -> None:
    batch = FeedBatch(
        (
            JointSample(1, 1.0, np.arange(8.0), -np.arange(8.0), None),
            JointSample(3, 1.01, np.ones(8), np.zeros(8), 0.25, (0.5, -0.25)),
        ),
        (BaseSample(2, 0.9, np.eye(4), "lidar", 4),),
    )
    out = unpack_batch(pack_batch(batch))
    assert [s.seq for s in out.joints] == [1, 3]
    assert out.joints[0].lift_raised is None and out.joints[1].lift_raised == 0.25
    assert [s.head for s in out.joints] == [None, (0.5, -0.25)]
    np.testing.assert_array_equal(out.joints[0].q_right, -np.arange(8.0))
    assert out.base[0].source == "lidar" and out.base[0].epoch == 4
    empty = unpack_batch(pack_batch(FeedBatch((), ())))
    assert not empty


class Feeder:
    """Publishes joints at 100 Hz and forwards them to a handle at 10 Hz."""

    def __init__(self, handle: SceneWorkerHandle) -> None:
        self.handle = handle
        self.stop = threading.Event()
        self.seq = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        self.seq += 1
        self.handle.feed(
            FeedBatch(
                (), (BaseSample(self.seq, time.perf_counter(), np.eye(4), "fixed", 0),)
            )
        )
        while not self.stop.is_set():
            joints = []
            for _ in range(10):
                self.seq += 1
                joints.append(
                    JointSample(
                        self.seq, time.perf_counter(), np.zeros(8), np.zeros(8), 1.0
                    )
                )
                time.sleep(0.01)
            self.handle.feed(FeedBatch(tuple(joints), ()))

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2.0)


def _wait(cond: Callable[[], bool], timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_the_handle_runs_the_worker(mode: str) -> None:
    handle = SceneWorkerHandle(urdf=JELLY, mode=mode)  # type: ignore[arg-type]
    assert not handle.running
    assert handle.status()["state"] == "off"
    feeder = None
    try:
        handle.start([sim_spec("overhead", world="tabletop")])
        assert handle.running
        feeder = Feeder(handle)
        got: list[bytes] = []
        assert _wait(lambda: bool(got.extend(handle.take_updates()) or got), 30.0)
        assert _wait(lambda: handle.status()["state"] == "live", 10.0)
        assert all(decode_chunk(m).epoch == 1 for m in got)
        snap = handle.snapshot(lod=0)
        assert snap and decode_chunk(snap[0]).replace_all
        assert {decode_chunk(m).lod for m in snap} == {0}
        poser = RobotPoser.from_urdf(JELLY)
        origin = poser.base_from(HEAD, lift_raised=1.0)[:3, 3]
        target = np.array([*BARE_TABLE, TABLE_HEIGHT])
        hit = handle.pick(origin, target - origin, timeout=5.0)
        assert hit is not None and hit.point[2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
        assert handle.camera_poses() and handle.torso_from_scene() is not None
        assert handle.status()["cameraPoses"][0]["slot"] == "overhead"
        # A new camera list keeps the fused scene.
        voxels = sum(decode_chunk(m).n for m in handle.snapshot())
        handle.start(
            [
                sim_spec("overhead", world="tabletop"),
                DepthSourceSpec("left_arm", 7, "ZED X Nano", "depth-shm", {}, "SVGA"),
            ]
        )
        assert sum(decode_chunk(m).n for m in handle.snapshot()) >= voxels * 0.9
        assert _wait(lambda: len(handle.status()["cameras"]) == 2, 10.0)
        # Nothing fused before a reset comes out after it returns.
        handle.reset()
        after: list[bytes] = []
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            after.extend(handle.take_updates())
            time.sleep(0.05)
        decoded = [decode_chunk(m) for m in after]
        assert decoded and all(c.epoch >= 2 for c in decoded)
        assert decoded[0].flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
        handle.set_paused(True)
        assert _wait(lambda: handle.status()["state"] == "paused", 10.0)
    finally:
        if feeder is not None:
            feeder.close()
        handle.stop()
    assert not handle.running
    assert handle.status()["state"] == "off"
    assert handle.pick([0, 0, 1], [1, 0, 0]) is None
    assert handle.snapshot() == []


def test_scene_hub_streams_the_real_worker_in_sim() -> None:
    """The serve side's SceneHub drives this worker (process mode) end to end."""
    import asyncio

    from almond_axol.scene import feed
    from almond_axol.serve import scene_link
    from almond_axol.serve.scene_link import SceneHub

    assert isinstance(scene_link.default_worker_factory(), SceneWorkerHandle)
    owner = object()
    stop = threading.Event()

    def publish() -> None:
        while not stop.is_set():
            feed.publish_joints(feed.now(), np.zeros(8), np.zeros(8), 1.0)
            time.sleep(0.01)

    feed.publish_base(feed.now(), np.eye(4), "fixed", 0)
    feed.set_depth_sources(owner, [sim_spec("overhead", world="tabletop")])
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    hub = SceneHub(
        worker_factory=lambda: SceneWorkerHandle(urdf=JELLY),
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.eye(4),
    )

    async def main() -> None:
        sub = hub.subscribe("panel")
        cells: dict[tuple[int, int, int], int] = {}
        end = time.monotonic() + 40.0
        while time.monotonic() < end:
            while (msg := hub.next_message(sub)) is not None:
                if isinstance(msg, bytes):
                    c = decode_chunk(msg)
                    if c.replace_all:
                        cells.clear()
                    if c.delete_chunk:
                        cells.pop(c.key, None)
                    else:
                        cells[c.key] = c.n
            if sum(cells.values()) > 5000 and hub.status()["state"] == "live":
                break
            await asyncio.sleep(0.1)
        assert sum(cells.values()) > 5000
        status = hub.status()
        assert status["state"] == "live" and status["cameras"][0]["slot"] == "overhead"
        poser = RobotPoser.from_urdf(JELLY)
        origin = poser.base_from(HEAD, lift_raised=1.0)[:3, 3]
        d = np.array([*BARE_TABLE, TABLE_HEIGHT]) - origin
        reply = await asyncio.to_thread(hub.pick, origin, d)
        assert reply["hit"] is not None
        assert reply["hit"]["point"][2] == pytest.approx(TABLE_HEIGHT, abs=0.03)
        hub.unsubscribe(sub)

    try:
        asyncio.run(main())
    finally:
        hub.shutdown()
        stop.set()
        publisher.join(timeout=2.0)
        feed.clear(owner)
        feed.clear_history()


def test_real_wrist_cameras_fuse_unless_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_wrist = DepthSourceSpec("left_arm", 7, "ZED X Nano", "depth-shm", {}, "SVGA")
    real_head = DepthSourceSpec("overhead", 8, "ZED X Mini", "depth-shm", {}, "HD1200")
    sim_wrist = sim_spec("left_arm", world="tabletop")
    assert worker_mod.fuses_into_scene(real_wrist)
    monkeypatch.setattr(worker_mod, "FUSE_REAL_WRISTS", False)
    assert not worker_mod.fuses_into_scene(real_wrist)
    assert worker_mod.fuses_into_scene(real_head)
    assert worker_mod.fuses_into_scene(sim_wrist)


def test_a_camera_left_out_of_fusion_keeps_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its frames count, but the scene gets none of its cells.
    monkeypatch.setattr(worker_mod, "fuses_into_scene", lambda spec: False)
    rig = Rig([sim_spec("overhead", world="tabletop")])
    assert rig.run(2.0) > 0
    assert rig.engine.scene.voxel_count == 0
    assert rig.engine.status()["cameras"][0]["state"] == "live"
