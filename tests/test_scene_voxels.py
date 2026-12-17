"""The fused voxel scene: insertion, projective carving, versions, LOD, picking."""

from __future__ import annotations

import numpy as np
import pytest

from almond_axol.scene.protocol import (
    FLAG_DELETE_CHUNK,
    FLAG_REPLACE_ALL,
    chunk_points,
    decode_chunk,
)
from almond_axol.scene.voxels import ChunkedScene, downsample

W, H = 160, 100
K = (80.0, 80.0, (W - 1) / 2, (H - 1) / 2)

# A camera at the origin looking along world +x: optical x = world -y,
# optical y = world -z, optical z = world +x.
LOOK_X = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float
)


def _wall(depth: float = 2.0) -> np.ndarray:
    return np.full((H, W), depth, np.float32)


def _rgb(color: tuple[int, int, int] = (200, 100, 50)) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = color
    return img


def _points(scene: ChunkedScene) -> np.ndarray:
    pts = [chunk_points(decode_chunk(m)) for m in scene.snapshot() if decode_chunk(m).n]
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def test_a_wall_lands_at_its_depth_with_its_color() -> None:
    scene = ChunkedScene()
    stats = scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 1.0)
    assert stats.inserted == W * H
    assert scene.voxel_count > 1000
    pts = _points(scene)
    assert np.all(np.abs(pts[:, 0] - 2.0) <= 0.02)
    msgs = [decode_chunk(m) for m in scene.snapshot()]
    colors = np.concatenate([m.rgb for m in msgs])
    assert np.all(colors == (200, 100, 50))
    assert all((m.seen == 1).all() for m in msgs)


def test_depth_outside_the_range_or_missing_adds_nothing() -> None:
    scene = ChunkedScene(show_hits=1)
    depth = _wall(2.0)
    depth[:, :80] = 0.0
    depth[:10] = np.nan
    depth[-10:] = 9.0
    stats = scene.integrate(depth, _rgb(), K, LOOK_X, 0.0, max_range=4.0)
    assert stats.inserted == 80 * 80
    pts = _points(scene)
    # Only the image's right half (world -y) was valid.
    assert pts[:, 1].max() < 0.05


def test_colors_average_up_to_the_weight_cap() -> None:
    scene = ChunkedScene(show_hits=1)
    scene.integrate(_wall(), _rgb((0, 0, 0)), K, LOOK_X, 0.0)
    scene.integrate(_wall(), _rgb((200, 200, 200)), K, LOOK_X, 1.0)
    rgb = np.concatenate([decode_chunk(m).rgb for m in scene.snapshot()])
    assert abs(float(rgb.mean()) - 100) < 2
    for i in range(20):
        scene.integrate(_wall(), _rgb((200, 200, 200)), K, LOOK_X, 2.0 + i)
    rgb = np.concatenate([decode_chunk(m).rgb for m in scene.snapshot()])
    assert rgb.mean() > 190


def test_new_data_carves_away_an_object_that_moved() -> None:
    scene = ChunkedScene()
    depth = _wall(2.0)
    depth[30:70, 50:110] = 1.0  # a box 1 m away in front of the wall
    for i in range(4):
        scene.integrate(depth, _rgb(), K, LOOK_X, float(i))
    pts = _points(scene)
    assert (np.abs(pts[:, 0] - 1.0) < 0.03).sum() > 500
    # The box is gone: the camera now sees the wall through where it was.
    removed = 0
    for i in range(4, 12):
        removed += scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, float(i)).removed
    pts = _points(scene)
    assert (np.abs(pts[:, 0] - 1.0) < 0.03).sum() == 0
    assert removed > 500
    assert (np.abs(pts[:, 0] - 2.0) <= 0.02).sum() > 1000


def test_missing_depth_and_space_behind_the_surface_are_not_carved() -> None:
    scene = ChunkedScene()
    depth = _wall(2.0)
    depth[30:70, 50:110] = 1.0
    for i in range(4):
        scene.integrate(depth, _rgb(), K, LOOK_X, float(i))
    before = scene.voxel_count
    # No depth at all where the box is: nothing about it is known.
    holes = _wall(2.0)
    holes[25:75, 45:115] = 0.0
    for i in range(6):
        scene.integrate(holes, _rgb(), K, LOOK_X, 10.0 + i)
    assert scene.voxel_count == before
    # A nearer surface in front of everything doesn't clear what's behind it.
    for i in range(6):
        scene.integrate(_wall(0.5), _rgb(), K, LOOK_X, 20.0 + i)
    pts = _points(scene)
    assert (np.abs(pts[:, 0] - 1.0) < 0.03).sum() > 500


def test_changed_chunks_get_new_versions_and_emptied_ones_are_deleted() -> None:
    scene = ChunkedScene()
    depth = _wall(2.0)
    depth[30:70, 50:110] = 1.0
    scene.integrate(depth, _rgb(), K, LOOK_X, 0.0)
    changed, deleted = scene.take_dirty()
    assert changed and not deleted
    versions = {k: scene.version_of(k) for k in changed}
    assert len(set(versions.values())) == len(versions)
    assert scene.take_dirty() == ([], [])
    scene.integrate(depth, _rgb(), K, LOOK_X, 1.0)
    changed2, _ = scene.take_dirty()
    assert set(changed2) == set(changed)
    assert all(scene.version_of(k) > versions[k] for k in changed2)
    # Clear the box: its chunks (which held only the box) are deleted.
    box_keys = {k for k in changed if k[0] == 1}
    for i in range(6):
        scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 2.0 + i)
    _changed, deleted = scene.take_dirty()
    assert box_keys and box_keys <= set(deleted)
    msg = decode_chunk(scene.encode(next(iter(box_keys))))
    assert msg.delete_chunk and msg.n == 0


def test_snapshot_starts_with_replace_all_and_holds_every_cell() -> None:
    scene = ChunkedScene(show_hits=1)
    assert (
        decode_chunk(scene.snapshot()[0]).flags == FLAG_REPLACE_ALL | FLAG_DELETE_CHUNK
    )
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    msgs = [decode_chunk(m) for m in scene.snapshot()]
    assert msgs[0].replace_all and not any(m.replace_all for m in msgs[1:])
    assert sum(m.n for m in msgs) == scene.voxel_count
    assert all(m.epoch == scene.epoch for m in msgs)
    scene.clear()
    assert scene.voxel_count == 0 and scene.epoch == 2


def test_lod1_averages_two_by_two_by_two_cells() -> None:
    idx = np.array([0, 1, 32, 33, 1024, 1025, 1056, 1057, 2], np.uint16)
    rgb = np.array([[0, 0, 0]] * 4 + [[200, 100, 40]] * 4 + [[9, 9, 9]], np.uint8)
    seen = np.array([1, 2, 3, 4, 5, 6, 7, 8, 30], np.uint16)
    i1, c1, s1 = downsample(idx, rgb, seen)
    assert list(i1) == [0, 1]
    assert list(c1[0]) == [100, 50, 20]
    assert list(s1) == [8, 30]
    scene = ChunkedScene(show_hits=1)
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 3.0)
    lod0 = [decode_chunk(m) for m in scene.snapshot(0)]
    lod1 = [decode_chunk(m) for m in scene.snapshot(1)]
    assert all(m.lod == 1 for m in lod1)
    assert 0 < sum(m.n for m in lod1) < sum(m.n for m in lod0)
    assert {m.key for m in lod0} == {m.key for m in lod1}


def test_the_voxel_budget_evicts_the_oldest_chunks() -> None:
    scene = ChunkedScene(max_voxels=12_000)
    first = scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    assert first.inserted
    first_keys = set(scene.keys())
    turned = LOOK_X.copy()
    turned[:3, 3] = [0.0, 10.0, 0.0]
    scene.integrate(_wall(2.0), _rgb(), K, turned, 5.0)
    assert scene.voxel_count <= 12_000
    _changed, deleted = scene.take_dirty()
    assert first_keys & set(deleted)


def test_pick_hits_the_surface_with_a_normal_toward_the_viewer() -> None:
    scene = ChunkedScene()
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    hit = scene.pick(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.05, 0.05]))
    assert hit is not None
    assert hit.point[0] == pytest.approx(2.0, abs=0.03)
    np.testing.assert_allclose(hit.normal, [-1, 0, 0], atol=0.1)
    assert scene.pick(np.zeros(3), np.array([-1.0, 0, 0])) is None
    assert scene.pick(np.zeros(3), np.zeros(3)) is None


def test_saved_arrays_load_back_as_old_cells() -> None:
    scene = ChunkedScene()
    for _ in range(3):
        scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 40.0)
    speck = np.zeros((H, W), np.float32)
    speck[50, 80] = 3.0
    scene.integrate(speck, _rgb(), K, LOOK_X, 40.0)
    data = scene.to_arrays()
    # The unconfirmed speck is not saved.
    assert len(data["idx"]) == scene.voxel_count - 1
    other = ChunkedScene()
    other.from_arrays(data)
    assert other.voxel_count == scene.voxel_count - 1
    msgs = [decode_chunk(m) for m in other.snapshot()]
    assert sum(m.n for m in msgs) == other.voxel_count
    assert all((m.seen == 0).all() for m in msgs)
    with pytest.raises(ValueError):
        ChunkedScene(voxel=0.04).from_arrays(data)


def test_seen_saturates() -> None:
    scene = ChunkedScene()
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 1e9)
    assert all((decode_chunk(m).seen == 65535).all() for m in scene.snapshot())


def test_near_pixels_are_thinned_without_losing_a_cell() -> None:
    # At 0.5 m a pixel is 6 mm: every 2nd one each way still puts more than
    # one sample on each side of a 2 cm cell.
    thin, full = ChunkedScene(), ChunkedScene(insert_per_cell=None)
    a = thin.integrate(_wall(0.5), _rgb(), K, LOOK_X, 1.0)
    b = full.integrate(_wall(0.5), _rgb(), K, LOOK_X, 1.0)
    assert b.inserted == W * H and a.inserted < W * H / 3
    assert thin.voxel_count == full.voxel_count
    cells = {tuple(np.round(p, 3)) for p in _points(thin)}
    assert cells == {tuple(np.round(p, 3)) for p in _points(full)}


def test_insert_thresholds_keep_the_coarse_grid_and_far_pixels() -> None:
    from almond_axol.scene.voxels import MAX_INSERT_STRIDE, insert_thresholds

    z = insert_thresholds(64, 40, 100.0, 0.02, 2.0)
    s = MAX_INSERT_STRIDE
    assert (z[::s, ::s] == 0).all()  # always inserted
    # An odd pixel is needed once one pixel spans a quarter of a cell.
    assert z[1, 1] == pytest.approx(0.02 * 100.0 / (2.0 * 2))
    assert z[2, 2] == pytest.approx(z[1, 1] / 2)
    assert not z.flags.writeable


def test_the_fine_level_reads_only_the_part_of_the_frame_its_zone_covers() -> None:
    from almond_axol.scene.fine import FineLevel

    def fused(crop: bool) -> tuple[int, set]:
        fine = FineLevel(0.02)
        fine.update_zone([np.array([0.6, 0.1, 0.0])], np.zeros(3))
        if not crop:
            fine.window = lambda K, T, w, h: (0, w, 0, h, 10.0)  # type: ignore[method-assign]
        fine.integrate(
            _wall(0.62), _rgb(), K, LOOK_X, 1.0, min_range=0.1, max_range=4.0
        )
        msgs = [decode_chunk(m) for m in fine.scene.snapshot()]
        pts = {tuple(np.round(p, 4)) for m in msgs if m.n for p in chunk_points(m)}
        return fine.voxel_count, pts

    count, pts = fused(True)
    assert count > 0 and (count, pts) == fused(False)
    # A gripper up and to the left: only the top left of the frame is read.
    box = FineLevel(0.02)
    box.update_zone([np.array([0.9, 0.5, 0.3])], np.zeros(3))
    u0, u1, v0, v1, far = box.window(K, LOOK_X, W, H)
    assert (u0, v0) == (0, 0) and u1 < 0.6 * W and v1 < 0.6 * H
    assert far == pytest.approx(0.96)
    # A zone behind the camera is out of view.
    assert box.window(K, LOOK_X @ np.diag([-1.0, 1.0, -1.0, 1.0]), W, H) is None


def test_a_cell_shows_once_confirmed_and_a_stray_one_expires() -> None:
    scene = ChunkedScene()
    speck = np.zeros((H, W), np.float32)
    speck[50, 80] = 3.0  # one stray sample, behind the wall (never carved)
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    scene.integrate(speck, _rgb(), K, LOOK_X, 0.0)
    assert scene.voxel_count > 0 and len(_points(scene)) == 0
    for t in (0.5, 1.0):
        scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, t)
    pts = _points(scene)
    assert len(pts) > 1000 and (np.abs(pts[:, 0] - 2.0) <= 0.02).all()
    # The speck was never seen again: it goes once UNCONFIRMED_S passed.
    wall_only = ChunkedScene()
    wall_only.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    assert scene.voxel_count == wall_only.voxel_count + 1
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 2.0)
    assert scene.voxel_count == wall_only.voxel_count


def test_far_depth_noise_does_not_carve_the_surface_it_measures() -> None:
    rng = np.random.default_rng(1)
    scene = ChunkedScene()

    def noisy(i: int) -> np.ndarray:
        # The head camera's noise at 2.5 m (0.8 % of depth^2, 1 sigma).
        return (2.5 + rng.normal(0.0, 0.008 * 2.5**2, (H, W))).astype(np.float32)

    for i in range(10):
        scene.integrate(noisy(i), _rgb(), K, LOOK_X, i * 0.1)
    before = {tuple(p) for p in np.round(_points(scene) / 0.02).astype(int)}
    removed = 0
    for i in range(10, 30):
        removed += scene.integrate(noisy(i), _rgb(), K, LOOK_X, i * 0.1).removed
    after = {tuple(p) for p in np.round(_points(scene) / 0.02).astype(int)}
    assert len(before) > 1000
    assert len(before - after) < 0.01 * len(before)


def test_only_changes_a_viewer_can_see_are_sent_again() -> None:
    scene = ChunkedScene()
    for i in range(3):
        scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.0)
    changed, _ = scene.take_dirty()
    first = [scene.encode_update(k) for k in changed]
    assert all(m is not None for m in first)
    # The same wall again: every chunk changed (hits), none looks different.
    scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, 0.5)
    changed, _ = scene.take_dirty()
    assert changed and all(scene.encode_update(k) is None for k in changed)
    # A new color, or a while later (to keep the cells' age fresh), is sent.
    for _ in range(4):
        scene.integrate(_wall(2.0), _rgb((0, 0, 0)), K, LOOK_X, 1.0)
    changed, _ = scene.take_dirty()
    assert all(scene.encode_update(k) is not None for k in changed)
    scene.integrate(_wall(2.0), _rgb((0, 0, 0)), K, LOOK_X, 5.0)
    changed, _ = scene.take_dirty()
    assert all(scene.encode_update(k) is not None for k in changed)
