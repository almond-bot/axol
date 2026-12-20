"""Captured views: selection, refresh, overlap, staleness, bounds, encoding."""

from __future__ import annotations

import numpy as np
import pytest

from almond_axol.scene import views
from almond_axol.scene.views import (
    FLAG_CLEAR,
    FLAG_DROP,
    SEEN_HIDDEN,
    ViewKeeper,
    decode_update,
    decode_view,
    encode_jpeg,
    encode_update,
    encode_view,
    message_id,
    message_kind,
    restamp_epoch,
    tile_grid,
    update_flags,
    view_time,
)
from almond_axol.scene.voxels import ChunkedScene

W, H = 160, 100
K = (80.0, 80.0, (W - 1) / 2, (H - 1) / 2)

# A camera at the origin looking along world +x: optical x = world -y,
# optical y = world -z, optical z = world +x.
LOOK_X = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float
)


def _at(x: float = 0.0, y: float = 0.0) -> np.ndarray:
    T = LOOK_X.copy()
    T[:3, 3] = (x, y, 0.0)
    return T


def _wall(depth: float = 2.0) -> np.ndarray:
    return np.full((H, W), depth, np.float32)


def _rgb() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (H, W, 3), dtype=np.uint8)


def _keeper(**kw) -> ViewKeeper:
    return ViewKeeper(grid_width=W, image_width=W, **kw)


def _kinds(messages: list[bytes]) -> list[tuple[str, int, int]]:
    """(kind, id, flags) of each message."""
    out = []
    for m in messages:
        kind = message_kind(m)
        out.append((kind, message_id(m), update_flags(m) if kind == "update" else 0))
    return out


# -- encoding ----------------------------------------------------------------


def test_a_view_round_trips() -> None:
    depth = _wall(1.5)
    depth[10, 20] = 0.0
    depth[50, 80] = 1.234
    T = _at(0.3, -0.1)
    jpeg, size = encode_jpeg(_rgb(), 80)
    assert jpeg[:2] == b"\xff\xd8"
    assert size == (80, 50)
    tw, th = tile_grid(W, H)
    assert (tw, th) == (10, 7)
    tiles = np.arange(tw * th, dtype=np.uint16)
    tiles[3] = SEEN_HIDDEN
    msg = encode_view(7, 2, 3.5, "left_wrist", K, T, depth, jpeg, size, tiles)
    assert message_kind(msg) == "view"
    assert message_id(msg) == 7
    assert view_time(msg) == pytest.approx(3.5)
    v = decode_view(msg)
    assert (v.id, v.epoch, v.slot, v.tile, v.image_size) == (
        7,
        2,
        "left_wrist",
        16,
        (80, 50),
    )
    assert v.K == pytest.approx(K)
    np.testing.assert_allclose(v.T_scene_cam[:3], T[:3], atol=1e-6)
    np.testing.assert_allclose(v.depth, depth, atol=5e-4)
    assert v.depth[10, 20] == 0.0
    assert v.jpeg == jpeg
    np.testing.assert_array_equal(v.tiles, tiles)
    # The hub restamps the epoch and nothing else.
    again = decode_view(restamp_epoch(msg, 9))
    assert again.epoch == 9 and again.id == 7
    np.testing.assert_array_equal(again.depth, v.depth)


def test_updates_round_trip() -> None:
    u = decode_update(encode_update(4, 3, np.array([1, SEEN_HIDDEN], np.uint16)))
    assert (u.id, u.epoch, u.flags, list(u.tiles)) == (4, 3, 0, [1, SEEN_HIDDEN])
    drop = encode_update(4, 3, flags=FLAG_DROP)
    assert message_kind(drop) == "update" and update_flags(drop) == FLAG_DROP
    assert decode_update(drop).tiles.size == 0
    assert message_kind(b"SCN1" + bytes(40)) is None


def test_a_view_needs_one_state_per_tile() -> None:
    with pytest.raises(ValueError):
        encode_view(1, 1, 0.0, "x", K, _at(), _wall(), b"", (1, 1), np.zeros(3))


# -- selection ---------------------------------------------------------------


def test_a_steady_camera_takes_a_view_and_refreshes_it_while_parked() -> None:
    keeper = _keeper()
    assert keeper.offer("overhead", _wall(), _rgb(), K, _at(), 0.0)
    first = keeper.ids()
    assert _kinds(keeper.take()) == [("view", first[0], 0)]
    # Parked: nothing new until the view is REFRESH_S old.
    assert not keeper.offer("overhead", _wall(), _rgb(), K, _at(), 1.0)
    assert not keeper.offer("overhead", _wall(), _rgb(), K, _at(0.05), 3.0)
    assert keeper.take() == []
    assert keeper.offer("overhead", _wall(), _rgb(), K, _at(), views.REFRESH_S + 0.1)
    # The refresh replaces the camera's own view there.
    assert len(keeper) == 1 and keeper.ids() != first
    kinds = _kinds(keeper.take())
    assert ("view", keeper.ids()[0], 0) in kinds
    assert ("update", first[0], FLAG_DROP) in kinds
    assert keeper.status()["captures"] == 2


def test_a_moving_camera_takes_no_view() -> None:
    keeper = _keeper()
    assert not keeper.offer(
        "left_wrist", _wall(), _rgb(), K, _at(), 0.0, speed=(0.3, 0.0)
    )
    assert not keeper.offer(
        "left_wrist", _wall(), _rgb(), K, _at(), 0.0, speed=(0.0, 1.0)
    )
    assert len(keeper) == 0


def test_a_frame_with_little_depth_is_not_kept() -> None:
    keeper = _keeper()
    depth = np.zeros((H, W), np.float32)
    depth[:5] = 2.0
    assert not keeper.offer("overhead", depth, _rgb(), K, _at(), 0.0)
    assert len(keeper) == 0


def test_a_camera_somewhere_new_adds_a_view_after_the_gap() -> None:
    keeper = _keeper()
    keeper.offer("overhead", _wall(), _rgb(), K, _at(), 0.0)
    # Too soon after the last capture from this camera.
    assert not keeper.offer("overhead", _wall(), _rgb(), K, _at(0.0, 3.0), 0.2)
    # Another camera isn't held back by it.
    assert keeper.offer("left_wrist", _wall(), _rgb(), K, _at(0.0, 3.0), 0.2)
    assert keeper.offer("overhead", _wall(), _rgb(), K, _at(0.0, -3.0), 1.0)
    assert len(keeper) == 3


# -- overlap -----------------------------------------------------------------


def test_a_newer_view_hides_an_older_view_of_the_same_surface() -> None:
    keeper = _keeper()
    keeper.offer("overhead", _wall(), _rgb(), K, _at(), 0.0)
    (old,) = keeper.ids()
    keeper.take()
    # The same wall from 0.4 m to the side: most of it overlaps.
    keeper.offer("left_wrist", _wall(), _rgb(), K, _at(0.0, 0.4), 1.0)
    new = [i for i in keeper.ids() if i != old][0]
    msgs = keeper.take()
    updates = [decode_update(m) for m in msgs if message_kind(m) == "update"]
    hidden = [u for u in updates if u.id == old]
    assert hidden, "the older view's covered tiles go out as an update"
    assert (hidden[-1].tiles == SEEN_HIDDEN).sum() > 10
    # The new view hides none of its own: the old one is no sharper.
    view = decode_view([m for m in msgs if message_kind(m) == "view"][0])
    assert view.id == new and not (view.tiles == SEEN_HIDDEN).any()


def test_a_much_sharper_older_view_keeps_its_tiles() -> None:
    keeper = _keeper()
    # Close up: the wall 0.5 m away, four times sharper than from 2 m.
    keeper.offer("left_wrist", _wall(0.5), _rgb(), K, _at(1.5), 0.0)
    (close,) = keeper.ids()
    keeper.take()
    keeper.offer("overhead", _wall(2.0), _rgb(), K, _at(0.0), 1.0)
    far = [i for i in keeper.ids() if i != close][0]
    msgs = keeper.take()
    assert not any(message_kind(m) == "update" and message_id(m) == close for m in msgs)
    view = decode_view([m for m in msgs if message_kind(m) == "view"][0])
    assert view.id == far
    # The far view hides its tiles where the close one shows the wall.
    assert (view.tiles == SEEN_HIDDEN).any()
    assert not (view.tiles == SEEN_HIDDEN).all()


# -- staleness ---------------------------------------------------------------


def test_a_surface_the_cameras_saw_through_hides_its_tiles() -> None:
    scene = ChunkedScene()
    keeper = _keeper()
    box = _wall(2.0)
    box[30:70, 50:110] = 1.0  # a box 1 m away in front of the wall
    for i in range(8):
        scene.integrate(box, _rgb(), K, LOOK_X, float(i))
    keeper.offer("overhead", box, _rgb(), K, LOOK_X, 8.0)
    (vid,) = keeper.ids()
    keeper.check(scene, 8.0, force=True)
    keeper.take()
    # The box is gone: the head camera sees the wall through where it was.
    for i in range(9, 20):
        scene.integrate(_wall(2.0), _rgb(), K, LOOK_X, float(i))
    keeper.check(scene, 20.0, force=True)
    updates = [decode_update(m) for m in keeper.take() if message_kind(m) == "update"]
    assert updates and updates[-1].id == vid
    tiles = updates[-1].tiles.reshape(7, 10)
    # Tiles wholly on the box (rows 2..3, columns 4..5) are hidden.
    assert (tiles[2:4, 4:6] == SEEN_HIDDEN).all()
    # Tiles on the wall around it stay, and follow the newest seen.
    assert tiles[0, 0] != SEEN_HIDDEN and tiles[0, 0] >= 18
    assert (tiles != SEEN_HIDDEN).sum() > 40


def test_checks_wait_for_their_interval() -> None:
    scene = ChunkedScene()
    keeper = _keeper()
    for i in range(8):
        scene.integrate(_wall(), _rgb(), K, LOOK_X, float(i))
    keeper.offer("overhead", _wall(), _rgb(), K, LOOK_X, 8.0)
    keeper.take()
    keeper.check(scene, 8.0)
    calls = []
    real = scene.lookup
    scene.lookup = lambda cells: calls.append(1) or real(cells)  # type: ignore[method-assign]
    keeper.check(scene, 8.0 + views.CHECK_S / 2)
    assert calls == []
    keeper.check(scene, 8.0 + views.CHECK_S)
    assert calls == [1]


# -- bounds ------------------------------------------------------------------


def test_the_view_count_and_bytes_stay_bounded() -> None:
    keeper = _keeper(max_views=3)
    for i in range(6):
        keeper.offer("overhead", _wall(), _rgb(), K, _at(0.0, 5.0 * i), float(i))
    assert len(keeper) == 3
    drops = [m for m in keeper.take() if message_kind(m) == "update"]
    assert sum(update_flags(m) == FLAG_DROP for m in drops) == 3
    one = keeper.bytes // 3
    small = _keeper(max_bytes=int(one * 2.5))
    for i in range(4):
        small.offer("overhead", _wall(), _rgb(), K, _at(0.0, 5.0 * i), float(i))
    assert len(small) == 2 and small.bytes <= one * 2.5


def test_a_view_mostly_hidden_is_dropped() -> None:
    keeper = _keeper()
    keeper.offer("overhead", _wall(), _rgb(), K, _at(), 0.0)
    (old,) = keeper.ids()
    keeper.take()
    # Another camera at the same spot waits until the view there is old.
    assert not keeper.offer("left_wrist", _wall(), _rgb(), K, _at(0.0, 0.01), 1.0)
    assert keeper.offer("left_wrist", _wall(), _rgb(), K, _at(0.0, 0.01), 5.0)
    # Its view shows all of the old one's wall, so the old one goes.
    assert old not in keeper.ids() and len(keeper) == 1
    assert ("update", old, FLAG_DROP) in _kinds(keeper.take())


def test_clear_drops_every_view_at_the_new_epoch() -> None:
    keeper = _keeper()
    keeper.offer("overhead", _wall(), _rgb(), K, _at(), 0.0)
    keeper.take()
    keeper.clear(5)
    assert len(keeper) == 0
    (msg,) = keeper.take()
    u = decode_update(msg)
    assert (u.id, u.epoch, u.flags) == (0, 5, FLAG_CLEAR)
    keeper.offer("overhead", _wall(), _rgb(), K, _at(), 1.0)
    assert decode_view(keeper.take()[0]).epoch == 5


# -- coverage ----------------------------------------------------------------


def test_coverage_tells_seen_points_from_gaps() -> None:
    keeper = _keeper()
    assert not keeper.coverage(np.zeros((2, 3))).any()
    keeper.offer("overhead", _wall(2.0), _rgb(), K, _at(), 0.0)
    pts = np.array(
        [
            [2.0, 0.0, 0.0],  # on the wall, straight ahead
            [2.0, 0.5, 0.2],  # on the wall, off centre
            [1.0, 0.0, 0.0],  # in front of the wall: not a surface seen
            [2.0, 5.0, 0.0],  # out of view
            [-2.0, 0.0, 0.0],  # behind the camera
        ]
    )
    assert list(keeper.coverage(pts)) == [True, True, False, False, False]


def test_each_check_looks_up_a_bounded_share_of_the_views_in_turn() -> None:
    scene = ChunkedScene()
    keeper = _keeper()
    n = views.CHECK_VIEWS + 2
    for i in range(n):
        keeper.offer("overhead", _wall(), _rgb(), K, _at(0.0, 5.0 * i), float(i))
    assert len(keeper) == n
    calls: list[int] = []
    real = scene.lookup
    scene.lookup = lambda cells: calls.append(len(cells)) or real(cells)  # type: ignore[method-assign]
    keeper.check(scene, 100.0)
    assert len(calls) == views.CHECK_VIEWS
    keeper.check(scene, 100.0 + views.CHECK_S)
    # The next check starts where the last one stopped, so every view is
    # looked up within two checks.
    assert len(calls) == 2 * views.CHECK_VIEWS
    calls.clear()
    keeper.check(scene, 100.0, force=True)
    assert len(calls) == n
