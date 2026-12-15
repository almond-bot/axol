"""The 3D scene socket (``/api/scene/ws``) and its hub, against a fake worker."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from almond_axol.scene import feed
from almond_axol.scene import protocol as scn
from almond_axol.scene import views as captured
from almond_axol.scene.types import DepthSourceSpec, PickHit
from almond_axol.serve import app as app_module
from almond_axol.serve import scene_link
from almond_axol.serve.scene_link import SceneHub, downsample, restamp
from almond_axol.serve.sockets import handle_scene_message

SPEC = DepthSourceSpec("head", 1234, "ZED X Mini", "sim", None, "HD1200")


def chunk(
    key: tuple[int, int, int], n: int, version: int = 1, color: int = 100
) -> bytes:
    """An LOD-0 chunk with the first ``n`` cells filled."""
    idx = np.arange(n, dtype=np.uint16)
    rgb = np.full((n, 3), color, np.uint8)
    seen = np.full(n, 7, np.uint16)
    return scn.encode_chunk(0, key, 0, version, idx, rgb, seen)


class FakeWorker:
    """Records calls; ``updates`` is what the next take_updates returns."""

    def __init__(self, snapshot: list[bytes] | None = None) -> None:
        self.snap = list(snapshot or [])
        self.updates: list[bytes] = []
        self.views: list[bytes] = []
        self.started: list[list[DepthSourceSpec]] = []
        self.batches: list[Any] = []
        self.resets = 0
        self.paused: bool | None = None
        self.stopped = False
        self.picks: list[tuple[np.ndarray, np.ndarray]] = []
        self.hit: PickHit | None = PickHit(
            np.array([1.0, 2.0, 0.5]), np.array([0, 0, 1.0])
        )
        self.extra_status: dict[str, Any] = {"state": "live"}
        self.fail_updates = False
        self._lock = threading.Lock()

    def start(self, sources):  # noqa: ANN001, ANN201
        self.started.append(list(sources))

    def stop(self) -> None:
        self.stopped = True

    def feed(self, batch) -> None:  # noqa: ANN001
        self.batches.append(batch)

    def take_updates(self) -> list[bytes]:
        if self.fail_updates:
            raise RuntimeError("worker died")
        with self._lock:
            out, self.updates = self.updates, []
        return out

    def take_views(self) -> list[bytes]:
        with self._lock:
            out, self.views = self.views, []
        return out

    def push(self, *messages: bytes) -> None:
        with self._lock:
            self.updates.extend(messages)

    def snapshot(self) -> list[bytes]:
        return list(self.snap)

    def pick(self, origin, direction):  # noqa: ANN001, ANN201
        self.picks.append((origin, direction))
        return self.hit

    def reset(self) -> None:
        self.resets += 1

    def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def status(self) -> dict[str, Any]:
        return dict(self.extra_status)


@pytest.fixture
def depth_source():  # noqa: ANN201
    owner = object()
    feed.set_depth_sources(owner, [SPEC])
    yield owner
    feed.clear(owner)
    feed.clear_history()


def _hub(worker: FakeWorker, **kw: Any) -> SceneHub:
    hub = SceneHub(
        worker_factory=lambda: worker,
        lidar_present=lambda: False,
        torso_from_scene=lambda frame: np.diag([1.0, 1.0, 1.0, 1.0]),
        **kw,
    )
    # Drive the pump by hand: pretend its thread is running.
    hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    return hub


def _drain(hub: SceneHub, sub, chunks: bool = True) -> list[Any]:  # noqa: ANN001
    out = []
    while (msg := hub.next_message(sub, chunks=chunks)) is not None:
        out.append(msg)
    return out


def _chunks(messages: list[Any]) -> list[scn.SceneChunk]:
    """The scene chunks among ``messages`` (not captured views)."""
    return [
        scn.decode_chunk(m)
        for m in messages
        if isinstance(m, bytes) and m[:4] == scn.MAGIC
    ]


def _run(coro):  # noqa: ANN001, ANN202
    return asyncio.run(coro)


# -- helpers ---------------------------------------------------------------


def test_downsample_averages_two_by_two_blocks() -> None:
    # Cells (0,0,0) and (1,1,1) share LOD-1 cell 0; (2,0,0) is cell 1.
    idx = scn.xyz_to_idx([[0, 0, 0], [1, 1, 1], [2, 0, 0]], 0)
    rgb = np.array([[0, 0, 0], [100, 200, 50], [9, 9, 9]], np.uint8)
    seen = np.array([3, 8, 5], np.uint16)
    msg = scn.encode_chunk(4, (1, -2, 3), 0, 9, idx, rgb, seen)
    out, n = downsample(msg)
    c = scn.decode_chunk(out)
    assert n == 2 == c.n
    assert (c.lod, c.key, c.version, c.epoch) == (1, (1, -2, 3), 9, 4)
    assert c.idx.tolist() == [0, 1]
    assert c.rgb.tolist() == [[50, 100, 25], [9, 9, 9]]
    assert c.seen.tolist() == [8, 5]


def test_restamp_sets_the_epoch_only() -> None:
    msg = chunk((0, 0, 0), 5, version=3)
    c = scn.decode_chunk(restamp(msg, 42))
    assert c.epoch == 42 and c.version == 3 and c.n == 5


# -- the hub ---------------------------------------------------------------


def test_off_without_a_depth_camera_and_no_worker() -> None:
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel")
        hub._step()
        msgs = _drain(hub, sub)
        status = msgs[0]
        assert status["type"] == "status" and status["state"] == "off"
        assert "camera with depth" in status["message"]
        assert status["voxel"] == scn.VOXEL and status["chunk"] == scn.CHUNK
        assert worker.started == []
        # The clear at the current epoch comes before any chunk.
        clear = scn.decode_chunk(msgs[1])
        assert clear.replace_all and clear.delete_chunk
        assert clear.epoch == status["epoch"]

    _run(main())


def test_missing_engine_is_an_error(depth_source) -> None:  # noqa: ANN001
    def factory():  # noqa: ANN202
        raise ImportError("no scene.worker")

    async def main() -> None:
        hub = SceneHub(worker_factory=factory, lidar_present=lambda: False)
        hub._thread = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
        hub.subscribe("panel")
        hub._step()
        status = hub.status()
        assert status["state"] == "error"
        assert status["message"] == scene_link.NO_ENGINE_MESSAGE

    _run(main())


def test_snapshot_on_connect_nearest_first(depth_source) -> None:  # noqa: ANN001
    far, near, mid = (5, 0, 0), (0, 0, 0), (2, 0, 0)
    worker = FakeWorker([chunk(far, 10), chunk(near, 20), chunk(mid, 30)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", focus=[0.3, 0.3, 0.3])
        hub._step()
        assert worker.started == [[SPEC]]
        msgs = _drain(hub, sub)
        got = _chunks(msgs)
        # The first clear was for the epoch before the worker started; the
        # start sent another at the new one.
        clears = [c for c in got if c.delete_chunk]
        cells = [c for c in got if not c.delete_chunk]
        assert clears[-1].epoch == hub.status()["epoch"]
        assert [c.key for c in cells] == [near, mid, far]
        assert all(c.epoch == clears[-1].epoch for c in cells)
        assert [c.n for c in cells] == [20, 30, 10]
        status = hub.status()
        assert status["state"] == "live" and status["voxels"] == 60
        assert status["cameras"][0]["name"] == "ZED X Mini"

    _run(main())


def test_deltas_send_changes_and_deletes_once(depth_source) -> None:  # noqa: ANN001
    a, b = (0, 0, 0), (1, 0, 0)
    worker = FakeWorker([chunk(a, 10), chunk(b, 10)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel")
        hub._step()
        first = {c.key: c.version for c in _chunks(_drain(hub, sub))}
        assert _drain(hub, sub) == []
        # Three changes to a while the viewer is busy: it gets the newest only.
        worker.push(chunk(a, 11, 2), chunk(a, 12, 3), chunk(a, 13, 4))
        worker.push(scn.encode_delete(0, b))
        hub._step()
        got = _chunks(_drain(hub, sub))
        assert [(c.key, c.delete_chunk) for c in got] == [(b, True), (a, False)]
        # Versions are the hub's revisions: newer than what the viewer held.
        assert got[1].n == 13 and got[1].version > first[a]
        # Nothing changed: nothing more.
        hub._step()
        assert _drain(hub, sub) == []

    _run(main())


def test_feed_samples_reach_the_worker_with_history(depth_source) -> None:  # noqa: ANN001
    feed.publish_base(feed.now(), np.eye(4), "fixed", 0)
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        hub.subscribe("panel")
        hub._step()
        hub._step()
        assert worker.batches and worker.batches[0].base[0].source == "fixed"
        feed.publish_joints(feed.now(), np.zeros(8), np.zeros(8), 0.5)
        hub._step()
        assert worker.batches[-1].joints[0].lift_raised == 0.5

    _run(main())


def test_slow_viewer_waits_on_its_byte_allowance(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((i, 0, 0), 4000) for i in range(4)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("vr", lod=0)
        hub._step()
        sub.tokens = 0.0
        sub.tokens_at = time.monotonic()
        # Control messages always go; chunks wait for the allowance.
        msgs = _drain(hub, sub, chunks=False)
        assert all(
            not isinstance(m, bytes) or scn.decode_chunk(m).delete_chunk for m in msgs
        )
        msg = hub.next_message(sub)
        assert isinstance(msg, bytes)
        wait = hub.charge(sub, len(msg))
        # 28 kB at 1 MB/s with an empty allowance.
        assert wait == pytest.approx(len(msg) / scene_link.BYTE_RATE["vr"], rel=0.2)
        # While it waits, a chunk changes twice; it is still owed once.
        worker.push(chunk((3, 0, 0), 10, 2), chunk((3, 0, 0), 20, 3))
        hub._step()
        rest = _chunks(_drain(hub, sub))
        assert [c.n for c in rest if c.key == (3, 0, 0)] == [20]

    _run(main())


def test_point_budget_follows_the_focus(depth_source) -> None:  # noqa: ANN001
    a, b = (0, 0, 0), (10, 0, 0)
    worker = FakeWorker([chunk(a, 700), chunk(b, 700)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", budget=1000, focus=[0, 0, 0])
        hub._step()
        assert [c.key for c in _chunks(_drain(hub, sub)) if not c.delete_chunk] == [a]
        # Look at b: it comes, and a goes to stay in the budget.
        hub.set_view(sub, focus=np.array([6.5, 0.3, 0.3]))
        got = _chunks(_drain(hub, sub))
        assert [(c.key, c.delete_chunk) for c in got] == [(a, True), (b, False)]

    _run(main())


def test_lod_switch_resends_each_chunk_at_the_new_lod(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((0, 0, 0), 64), chunk((1, 0, 0), 32)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel")
        hub._step()
        assert {c.lod for c in _chunks(_drain(hub, sub)) if c.n} == {0}
        hub.set_view(sub, lod=1)
        got = _chunks(_drain(hub, sub))
        assert len(got) == 2 and all(c.lod == 1 and not c.delete_chunk for c in got)
        # Cells 0..63 at LOD 0 are x 0..31 on row 0 and x 0..31 on row 1:
        # 16 LOD-1 cells.
        assert {c.key: c.n for c in got} == {(0, 0, 0): 16, (1, 0, 0): 16}
        # New data arrives at LOD 1 too.
        worker.push(chunk((0, 0, 0), 2, 5))
        hub._step()
        (c,) = _chunks(_drain(hub, sub))
        assert c.lod == 1 and c.n == 1
        # And back.
        hub.set_view(sub, lod=0)
        assert {c.lod for c in _chunks(_drain(hub, sub))} == {0}

    _run(main())


def coarse(key: tuple[int, int, int], cells: list[list[int]]) -> bytes:
    """An LOD-0 chunk with the given cells (x, y, z in 0..31)."""
    n = len(cells)
    idx = scn.xyz_to_idx(cells, 0)
    return scn.encode_chunk(
        0, key, 0, 1, idx, np.full((n, 3), 50, np.uint8), np.zeros(n, np.uint16)
    )


def fine(key: tuple[int, int, int], sub: int, n: int) -> bytes:
    """An LOD -1 octant with ``n`` cells."""
    idx = np.arange(n, dtype=np.uint16)
    rgb = np.full((n, 3), 200, np.uint8)
    return scn.encode_chunk(0, key, -1, 1, idx, rgb, np.zeros(n, np.uint16), sub=sub)


# Cells in octants 0, 1 and 7 of a chunk.
CELLS = [[0, 0, 0], [20, 0, 0], [20, 20, 20]]


def test_a_fine_viewer_gets_octants_instead_of_their_coarse_cells(
    depth_source,  # noqa: ANN001
) -> None:
    a = (0, 0, 0)
    worker = FakeWorker([coarse(a, CELLS), fine(a, 1, 6)])
    worker.extra_status["fineVoxel"] = 0.01

    async def main() -> None:
        hub = _hub(worker)
        plain = hub.subscribe("panel")
        sharp = hub.subscribe("panel", fine=True)
        hub._step()
        assert hub.status()["fineVoxel"] == 0.01
        # A viewer that didn't ask gets the stream it always got.
        got = [c for c in _chunks(_drain(hub, plain)) if not c.replace_all]
        assert [(c.lod, c.n) for c in got] == [(0, 3)]
        # A fine viewer: the octant first, then the coarse cells without it.
        got = [c for c in _chunks(_drain(hub, sharp)) if not c.replace_all]
        assert [(c.lod, c.sub, c.n) for c in got] == [(-1, 1, 6), (0, 0, 2)]
        held = got[1].version
        assert sorted(scn.idx_to_xyz(got[1].idx, 0).tolist()) == [
            [0, 0, 0],
            [20, 20, 20],
        ]
        # The octant changes: only it goes out again.
        worker.push(fine(a, 1, 9))
        hub._step()
        assert [(c.lod, c.n) for c in _chunks(_drain(hub, sharp))] == [(-1, 9)]
        assert _drain(hub, plain) == []
        # Withdrawn: the full coarse cells first (a newer version), then the
        # octant's delete.
        worker.push(scn.encode_delete(0, a, -1, sub=1))
        hub._step()
        got = _chunks(_drain(hub, sharp))
        assert [(c.lod, c.n, c.delete_chunk) for c in got] == [
            (0, 3, False),
            (-1, 0, True),
        ]
        assert got[0].version > held
        assert _drain(hub, plain) == []

    _run(main())


def test_turning_the_fine_level_off_and_on(depth_source) -> None:  # noqa: ANN001
    a = (0, 0, 0)
    worker = FakeWorker([coarse(a, CELLS), fine(a, 7, 4)])

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", fine=True)
        hub._step()
        first = [c for c in _chunks(_drain(hub, sub)) if not c.replace_all]
        assert [(c.lod, c.n) for c in first] == [(-1, 4), (0, 2)]
        hub.set_view(sub, fine=False)
        got = _chunks(_drain(hub, sub))
        assert [(c.lod, c.sub, c.n, c.delete_chunk) for c in got] == [
            (0, 0, 3, False),
            (-1, 7, 0, True),
        ]
        # Versions only go up for a chunk, whichever way the viewer switches.
        assert got[0].version > first[1].version
        hub.set_view(sub, fine=True)
        again = _chunks(_drain(hub, sub))
        assert [(c.lod, c.n) for c in again] == [(-1, 4), (0, 2)]
        assert again[1].version > got[0].version
        # Budget: a fine viewer counts the octant's cells.
        assert hub._fine_count(hub._chunks[a], 0) == 2 + 4

    _run(main())


def test_a_chunk_with_only_fine_cells(depth_source) -> None:  # noqa: ANN001
    a = (0, 0, 0)
    worker = FakeWorker([coarse(a, CELLS[:1]), fine(a, 0, 5)])

    async def main() -> None:
        hub = _hub(worker)
        plain = hub.subscribe("panel")
        sharp = hub.subscribe("panel", fine=True)
        hub._step()
        _drain(hub, plain)
        _drain(hub, sharp)
        # The coarse cells go; the octant stays.
        worker.push(scn.encode_delete(0, a))
        hub._step()
        (gone,) = _chunks(_drain(hub, plain))
        assert gone.delete_chunk and gone.lod == 0
        (empty,) = _chunks(_drain(hub, sharp))
        assert (empty.lod, empty.n, empty.delete_chunk) == (0, 0, False)
        # The octant goes too: the chunk is gone.
        worker.push(scn.encode_delete(0, a, -1, sub=0))
        hub._step()
        assert a not in hub._chunks
        (last,) = _chunks(_drain(hub, sharp))
        assert last.delete_chunk and last.lod == 0

    _run(main())


def test_vr_defaults_to_lod1_and_its_budget(depth_source) -> None:  # noqa: ANN001
    async def main() -> None:
        hub = _hub(FakeWorker())
        sub = hub.subscribe("vr")
        assert (sub.lod, sub.budget) == (1, scene_link.DEFAULT_BUDGET["vr"])
        assert sub.byte_rate == scene_link.BYTE_RATE["vr"]
        with pytest.raises(ValueError):
            hub.subscribe("phone")  # type: ignore[arg-type]

    _run(main())


def test_pick_replies_with_the_hit_and_torso_transform(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        torso = np.eye(4)
        torso[:3, 3] = (0.1, 0.2, -0.9)
        hub = _hub(worker)
        hub._torso = lambda frame: torso
        sub = hub.subscribe("panel")
        hub._step()
        _drain(hub, sub)
        assert hub.request_pick(sub, 1, np.zeros(3), np.array([0, 0, -2.0]))
        # A second and third while the first waits: only the newest runs.
        assert not hub.request_pick(sub, 2, np.zeros(3), np.array([1.0, 0, 0]))
        assert not hub.request_pick(sub, 3, np.zeros(3), np.array([0, 3.0, 0]))
        hub.run_picks(sub)
        replies = [m for m in _drain(hub, sub) if isinstance(m, dict)]
        assert [r["seq"] for r in replies] == [3]
        reply = replies[0]
        assert reply["hit"] == {"point": [1.0, 2.0, 0.5], "normal": [0.0, 0.0, 1.0]}
        assert reply["T_torso_scene"] == [1, 0, 0, 0.1, 0, 1, 0, 0.2, 0, 0, 1, -0.9]
        # The worker got a unit direction.
        np.testing.assert_allclose(worker.picks[-1][1], [0, 1.0, 0])
        # A miss.
        worker.hit = None
        hub.request_pick(sub, 4, np.zeros(3), np.array([0, 0, 1.0]))
        hub.run_picks(sub)
        (miss,) = [m for m in _drain(hub, sub) if isinstance(m, dict)]
        assert miss["seq"] == 4 and miss["hit"] is None

    _run(main())


def test_reset_clears_every_viewer_at_a_new_epoch(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((0, 0, 0), 10)])

    async def main() -> None:
        hub = _hub(worker)
        one, two = hub.subscribe("panel"), hub.subscribe("vr")
        hub._step()
        _drain(hub, one), _drain(hub, two)
        epoch = hub.status()["epoch"]
        hub.reset()
        hub._step()
        assert worker.resets == 1
        for sub in (one, two):
            msgs = _drain(hub, sub)
            clear = _chunks(msgs)[0]
            assert clear.replace_all and clear.delete_chunk
            assert clear.epoch == epoch + 1
            assert [m["epoch"] for m in msgs if isinstance(m, dict)] == [epoch + 1]
        assert hub.status()["voxels"] == 0

    _run(main())


def test_pause_reaches_the_worker_and_the_status(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel")
        hub._step()
        hub.set_paused(True)
        hub._step()
        assert worker.paused is True
        status = [m for m in _drain(hub, sub) if isinstance(m, dict)][-1]
        assert status["state"] == "paused"
        hub.set_paused(False)
        hub._step()
        assert worker.paused is False and hub.status()["state"] == "live"

    _run(main())


def _cam(slot: str, state: str = "live", message: str | None = None) -> dict:
    return {
        "slot": slot,
        "name": "ZED X Nano",
        "depth": True,
        "state": state,
        "message": message,
        "fps": 0.0,
        "skipped": {"moving": 0, "stale": 40},
    }


def test_a_reconnecting_camera_never_reads_live(depth_source) -> None:  # noqa: ANN001
    from almond_axol.video.camera_watch import RECONNECTING_MESSAGE

    worker = FakeWorker()
    # The worker last saw the camera live (its maps simply stopped).
    worker.extra_status["cameras"] = [_cam("head"), _cam("left_arm")]

    async def main() -> None:
        hub = _hub(worker)
        hub._step()
        down = {"state": "reconnecting", "message": RECONNECTING_MESSAGE}
        feed.set_camera_health(depth_source, {"left_arm": down})
        status = hub.status()
        cams = {c["slot"]: c for c in status["cameras"]}
        assert cams["left_arm"]["state"] == "reconnecting"
        assert cams["left_arm"]["message"] == RECONNECTING_MESSAGE
        assert cams["head"]["state"] == "live"
        # One camera still streams: the scene stays live without a message.
        assert status["state"] == "live" and status["message"] is None

        feed.set_camera_health(depth_source, {"head": down, "left_arm": down})
        status = hub.status()
        assert status["state"] == "live"
        assert status["message"] == RECONNECTING_MESSAGE

        # Reconnected: the relay clears its entry.
        feed.set_camera_health(depth_source, {})
        assert [c["state"] for c in hub.status()["cameras"]] == ["live", "live"]

    _run(main())


def test_camera_health_follows_the_session_that_streams() -> None:
    owner, stale = object(), object()
    down = {"left_arm": {"state": "reconnecting", "message": "x"}}
    feed.set_depth_sources(owner, [SPEC])
    try:
        feed.set_camera_health(stale, down)
        assert feed.camera_health() == {}
        feed.set_camera_health(owner, down)
        assert feed.camera_health() == down
    finally:
        feed.clear(owner)
    # Stopping the session forgets it.
    assert feed.camera_health() == {}


def test_a_camera_without_depth_keeps_saying_why() -> None:
    cams = [_cam("head", "unavailable", "This camera has no depth.")]
    out = scene_link.with_camera_health(
        cams, {"head": {"state": "reconnecting", "message": "x"}}
    )
    assert out[0]["state"] == "unavailable"
    assert out[0]["message"] == "This camera has no depth."


def test_a_new_map_epoch_resets_the_scene(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((0, 0, 0), 10)])
    lidar = SimpleNamespace(map_epoch=None)

    async def main() -> None:
        hub = _hub(worker)
        hub._lidar = lidar  # type: ignore[assignment]
        sub = hub.subscribe("panel")
        hub._step()
        _drain(hub, sub)
        lidar.map_epoch = 3
        hub._step()
        assert worker.resets == 1
        assert hub.status()["mapEpoch"] == 3
        assert _chunks(_drain(hub, sub))[0].replace_all
        # The map going away keeps the scene.
        lidar.map_epoch = None
        hub._step()
        assert worker.resets == 1 and hub.status()["mapEpoch"] is None

    _run(main())


def test_camera_changes_keep_the_worker(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()
    wrist = DepthSourceSpec("left_wrist", 9, "ZED X Nano", "sim", None, "SVGA")

    async def main() -> None:
        hub = _hub(worker)
        hub.subscribe("panel")
        hub._step()
        feed.set_depth_sources(depth_source, [SPEC, wrist])
        hub._step()
        assert worker.started == [[SPEC], [SPEC, wrist]]
        assert not worker.stopped

    _run(main())


def test_worker_failure_is_reported(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((0, 0, 0), 10)])

    async def main() -> None:
        hub = _hub(worker)
        hub.subscribe("panel")
        hub._step()
        worker.fail_updates = True
        hub._step()
        status = hub.status()
        assert status["state"] == "error" and "worker died" in status["message"]
        assert worker.stopped and status["voxels"] == 0

    _run(main())


def test_malformed_worker_chunks_are_dropped(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel")
        hub._step()
        _drain(hub, sub)
        lod1, _ = downsample(chunk((0, 0, 0), 4))
        worker.push(b"junk", chunk((0, 0, 0), 4)[:-1], lod1)
        hub._step()
        assert _drain(hub, sub) == []

    _run(main())


def _lod1(msg: bytes) -> bytes:
    """The LOD 1 copy a worker sends with an LOD 0 chunk."""
    return downsample(msg)[0]


def test_a_worker_that_sends_lod1_spares_the_hub_the_downsampling(
    depth_source,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = chunk((0, 0, 0), 64)
    worker = FakeWorker([first, _lod1(first)])
    worker.lods = (0, 1)  # type: ignore[attr-defined]
    made: list[bytes] = []
    real = scene_link.downsample
    monkeypatch.setattr(
        scene_link, "downsample", lambda msg: made.append(msg) or real(msg)
    )

    async def main() -> None:
        hub = _hub(worker)
        vr = hub.subscribe("vr")
        hub._step()
        (c,) = [c for c in _chunks(_drain(hub, vr)) if c.n]
        assert (c.lod, c.n) == (1, 16)
        # A changed chunk: the worker's LOD 1 copy goes to the headset.
        update = chunk((0, 0, 0), 2, 5)
        worker.push(update, _lod1(update))
        hub._step()
        (c,) = _chunks(_drain(hub, vr))
        assert (c.lod, c.n) == (1, 1)
        # LOD 0 alone (the worker saw no change at LOD 1): the copy held stays.
        worker.push(chunk((0, 0, 0), 3, 6))
        hub._step()
        (c,) = _chunks(_drain(hub, vr))
        assert (c.lod, c.n) == (1, 1)
        # A new LOD 1 copy alone still reaches the headset.
        worker.push(_lod1(chunk((0, 0, 0), 3, 7)))
        hub._step()
        (c,) = _chunks(_drain(hub, vr))
        assert (c.lod, c.n) == (1, 2)
        # The chunk's LOD 0 delete drops it; a stray LOD 1 copy doesn't bring
        # it back.
        worker.push(scn.encode_delete(0, (0, 0, 0), 0), _lod1(chunk((0, 0, 0), 4)))
        hub._step()
        (c,) = _chunks(_drain(hub, vr))
        assert c.delete_chunk
        assert hub._chunks == {}

    _run(main())
    assert made == []


def test_worker_messages_are_prepared_outside_the_hub_lock(
    depth_source,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A viewer's socket loop (the headset's also takes its poses) never
    waits for the hub to work on the worker's messages."""
    worker = FakeWorker([chunk((0, 0, 0), 8)])
    inside, release = threading.Event(), threading.Event()
    real = scene_link.downsample

    def slow(msg: bytes) -> tuple[bytes, int]:
        inside.set()
        release.wait(5.0)
        return real(msg)

    async def main() -> None:
        hub = _hub(worker)
        vr = hub.subscribe("vr")
        hub._step()
        _drain(hub, vr)
        hub.post(vr, {"type": "hello"})
        monkeypatch.setattr(scene_link, "downsample", slow)
        worker.push(chunk((1, 0, 0), 8))
        pump = threading.Thread(target=hub._step)
        pump.start()
        assert inside.wait(5.0)
        got: list[Any] = []
        reader = threading.Thread(target=lambda: got.append(hub.next_message(vr)))
        reader.start()
        reader.join(1.0)
        done = not reader.is_alive()
        release.set()
        pump.join(5.0)
        reader.join(5.0)
        assert done, "next_message waited for the hub's work on the worker's chunks"
        assert got == [{"type": "hello"}]
        keys = {c.key for c in _chunks(_drain(hub, vr))}
        assert (1, 0, 0) in keys

    _run(main())


def test_a_kept_chunk_never_clears_a_viewer(depth_source) -> None:  # noqa: ANN001
    """The worker flags the first chunk of a snapshot replace-all; the hub
    acts on that flag itself, and never sends it again with the chunk."""
    flagged = scn.encode_chunk(
        0,
        (0, 0, 0),
        0,
        1,
        np.arange(4, dtype=np.uint16),
        np.full((4, 3), 9, np.uint8),
        np.zeros(4, np.uint16),
        flags=scn.FLAG_REPLACE_ALL,
    )
    worker = FakeWorker([flagged, chunk((1, 0, 0), 4)])

    async def main() -> None:
        hub = _hub(worker)
        for client in ("panel", "vr"):
            hub.subscribe(client)
        hub._step()
        for sub in list(hub._subs):
            got = [c for c in _chunks(_drain(hub, sub)) if c.n]
            assert {c.key for c in got} == {(0, 0, 0), (1, 0, 0)}
            assert not any(c.replace_all for c in got)

    _run(main())


def test_bad_client_messages_are_ignored(depth_source) -> None:  # noqa: ANN001
    async def main() -> None:
        hub = _hub(FakeWorker())
        sub = hub.subscribe("vr")
        before = (sub.lod, sub.budget, sub.focus.tolist())
        for text in (
            "not json",
            "[1, 2]",
            json.dumps({"type": "nope"}),
            json.dumps({"type": "view"}),
            json.dumps({"type": "view", "lod": 2}),
            json.dumps({"type": "view", "lod": True}),
            json.dumps({"type": "view", "budget": -5}),
            json.dumps({"type": "view", "fine": "yes"}),
            json.dumps({"type": "pick", "seq": 1, "origin": [0, 0], "dir": [0, 0, 1]}),
            json.dumps(
                {"type": "pick", "seq": "a", "origin": [0, 0, 0], "dir": [1, 0, 0]}
            ),
            json.dumps(
                {"type": "pick", "seq": 1, "origin": [0, 0, 0], "dir": [0, 0, 0]}
            ),
            json.dumps(
                {"type": "pick", "seq": 1, "origin": [0, 0, "x"], "dir": [1, 0, 0]}
            ),
            # Only the panel may pause.
            json.dumps({"type": "pause", "on": True}),
            "x" * 70_000,
        ):
            assert not handle_scene_message(hub, sub, text, client="vr"), text
        assert (sub.lod, sub.budget, sub.focus.tolist()) == before
        assert hub._pause_request is None and not hub._reset_request
        assert not handle_scene_message(
            hub, sub, json.dumps({"type": "pause", "on": "yes"}), client="panel"
        )
        # Good ones.
        assert handle_scene_message(
            hub, sub, json.dumps({"type": "view", "lod": 0, "budget": 5000})
        )
        assert (sub.lod, sub.budget) == (0, 5000)
        assert not sub.fine
        assert handle_scene_message(
            hub, sub, json.dumps({"type": "view", "fine": True})
        )
        assert sub.fine
        assert handle_scene_message(hub, sub, json.dumps({"type": "pause", "on": True}))
        assert hub._pause_request is True
        assert handle_scene_message(hub, sub, json.dumps({"type": "reset"}))
        assert hub._reset_request

    _run(main())


# -- captured views --------------------------------------------------------


def _view(view_id: int, t: float = 1.0, epoch: int = 77) -> bytes:
    depth = np.full((32, 48), 1.5, np.float32)
    tiles = np.full(int(np.prod(captured.tile_grid(48, 32))), 3, np.uint16)
    return captured.encode_view(
        view_id, epoch, t, "overhead", (40.0, 40.0, 23.5, 15.5), np.eye(4), depth,
        b"\xff\xd8" + bytes(2000) + b"\xff\xd9", (48, 32), tiles,
    )  # fmt: skip


def _view_msgs(hub: SceneHub, sub) -> list[tuple[str, int, int]]:  # noqa: ANN001
    """(kind, id, flags) of the captured view messages ``sub`` gets now."""
    out = []
    for m in _drain(hub, sub):
        if isinstance(m, bytes) and (kind := captured.message_kind(m)):
            flags = captured.update_flags(m) if kind == "update" else 0
            out.append((kind, captured.message_id(m), flags))
    return out


def test_only_viewers_that_ask_get_the_captured_views(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        plain = hub.subscribe("panel")
        watcher = hub.subscribe("panel", views=True)
        hub._step()
        _drain(hub, plain), _drain(hub, watcher)
        worker.views = [_view(1, 1.0), _view(2, 2.0)]
        hub._step()
        assert _view_msgs(hub, plain) == []
        got = [m for m in _drain(hub, watcher) if isinstance(m, bytes)]
        # The newest first, stamped with the hub's epoch.
        assert [captured.message_id(m) for m in got] == [2, 1]
        assert {captured.decode_view(m).epoch for m in got} == {hub.status()["epoch"]}
        # New tile states, then a drop, reach it once each.
        tiles = np.full(6, captured.SEEN_HIDDEN, np.uint16)
        worker.views = [captured.encode_update(1, 77, tiles)]
        hub._step()
        worker.views = [captured.encode_update(2, 77, flags=captured.FLAG_DROP)]
        hub._step()
        assert _view_msgs(hub, watcher) == [
            ("update", 2, captured.FLAG_DROP),
            ("update", 1, 0),
        ]
        assert _view_msgs(hub, watcher) == []
        # Turned on later, a viewer gets the views kept now, with their tiles.
        assert handle_scene_message(
            hub, plain, json.dumps({"type": "view", "views": True})
        )
        assert _view_msgs(hub, plain) == [("view", 1, 0), ("update", 1, 0)]
        assert not handle_scene_message(
            hub, plain, json.dumps({"type": "view", "views": "yes"})
        )
        assert hub.status()["views"] == worker.status().get("views")

    _run(main())


def test_views_wait_on_their_share_of_the_allowance(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        start = time.monotonic()
        sub = hub.subscribe("vr", views=True)
        hub._step()
        _drain(hub, sub)
        worker.views = [_view(i, float(i)) for i in range(1, 400)]
        hub._step()
        first = len(_view_msgs(hub, sub))
        size = len(_view(1))
        # Up to the burst of the view share, plus what refilled while the
        # test ran, plus the one that overdraws it.
        rate = scene_link.BYTE_RATE["vr"] * scene_link.VIEW_SHARE
        allowance = rate * (scene_link.BURST_S + time.monotonic() - start)
        assert 1 <= first <= allowance / size + 2
        assert first < 399
        # Chunks still go while the views wait.
        worker.push(chunk((0, 0, 0), 10))
        hub._step()
        assert _chunks(_drain(hub, sub))

    _run(main())


def test_a_reset_drops_the_views(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker()

    async def main() -> None:
        hub = _hub(worker)
        sub = hub.subscribe("panel", views=True)
        hub._step()
        worker.views = [_view(1)]
        hub._step()
        assert _view_msgs(hub, sub) == [("view", 1, 0)]
        hub.reset()
        hub._step()
        # The clear at the new epoch drops the client's views; none are owed.
        assert _view_msgs(hub, sub) == []
        assert hub._views == {}
        worker.views = [_view(5, epoch=1)]
        hub._step()
        (msg,) = [m for m in _drain(hub, sub) if isinstance(m, bytes)]
        assert captured.decode_view(msg).epoch == hub.status()["epoch"]

    _run(main())


# -- the socket ------------------------------------------------------------


def _next(ws, want):  # noqa: ANN001, ANN202
    """The next message matching ``want``: a JSON type, or a predicate on
    decoded chunks."""
    for _ in range(500):
        msg = ws.receive()
        data = msg.get("bytes")
        if data is not None and callable(want):
            c = scn.decode_chunk(data)
            if want(c):
                return c
        text = msg.get("text")
        if text is not None and isinstance(want, str):
            parsed = json.loads(text)
            if parsed.get("type") == want:
                return parsed
    raise AssertionError(f"no {want!r} message")


def test_websocket_streams_the_scene(
    monkeypatch: pytest.MonkeyPatch,
    depth_source,  # noqa: ANN001
) -> None:
    worker = FakeWorker([chunk((0, 0, 0), 64), chunk((3, 0, 0), 8)])
    hubs: list[SceneHub] = []

    def make_hub(lidar):  # noqa: ANN001, ANN202
        hubs.append(
            SceneHub(
                lidar=lidar,
                worker_factory=lambda: worker,
                lidar_present=lambda: False,
                torso_from_scene=lambda frame: np.eye(4),
                tick=0.02,
                linger=0.1,
            )
        )
        return hubs[-1]

    monkeypatch.setattr(app_module, "SceneHub", make_hub)
    app = app_module.create_app()
    with TestClient(app) as client:
        # The live view is asked for on the URL too.
        with client.websocket_connect("/api/scene/ws?live=1") as ws:
            assert ws.receive_json()["type"] == "status"
            assert [sub.live for sub in hubs[0]._subs] == [True]
        info = client.get("/api/info").json()
        assert "scene" in info["features"]
        assert client.get("/api/scene/status").json()["type"] == "status"
        with client.websocket_connect("/api/scene/ws?focus=0,0,0") as ws:
            assert ws.receive_json()["type"] == "status"
            first = _next(ws, lambda c: c.n > 0)
            assert first.key == (0, 0, 0) and first.lod == 0
            second = _next(ws, lambda c: c.n > 0)
            assert second.key == (3, 0, 0)
            # A bad message changes nothing and the socket stays up.
            ws.send_text("{nope")
            ws.send_text(json.dumps({"type": "view", "lod": 9}))
            ws.send_text(json.dumps({"type": "view", "lod": 1}))
            lod1 = _next(ws, lambda c: c.lod == 1 and c.n > 0)
            assert lod1.key == (0, 0, 0) and lod1.n == 16
            ws.send_text(
                json.dumps(
                    {"type": "pick", "seq": 7, "origin": [0, 0, 1], "dir": [0, 0, -1]}
                )
            )
            reply = _next(ws, "pick")
            assert reply["seq"] == 7 and reply["hit"]["point"] == [1.0, 2.0, 0.5]
            assert len(reply["T_torso_scene"]) == 12
            # Deltas.
            worker.push(chunk((3, 0, 0), 2, 9))
            delta = _next(ws, lambda c: c.key == (3, 0, 0) and c.n == 1)
            assert delta.lod == 1
            # Reset: a clear at a new epoch, then a status at it.
            ws.send_text(json.dumps({"type": "reset"}))
            clear = _next(ws, lambda c: c.replace_all)
            status = _next(ws, "status")
            assert status["epoch"] == clear.epoch and worker.resets == 1
            ws.send_text(json.dumps({"type": "pause", "on": True}))
            deadline = time.monotonic() + 5
            while worker.paused is not True and time.monotonic() < deadline:
                time.sleep(0.01)
            assert worker.paused is True


def test_default_torso_transform_follows_the_base_and_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from almond_axol import settings
    from almond_axol.constants import AxolModel

    monkeypatch.setattr(settings, "resolve_robot_model", lambda *a: AxolModel.MOBILE)
    monkeypatch.setattr(settings, "resolve_jelly_design", lambda *a: "v2")
    torso = scene_link._TorsoPose()
    try:
        raised = np.linalg.inv(torso("base"))
        feed.publish_joints(feed.now(), np.zeros(8), np.zeros(8), 0.0)
        lowered = np.linalg.inv(torso("base"))
        # Lowering the lift brings the torso down at least the lift's travel
        # (more with a telescoping second stage).
        assert torso._travel > 0
        assert raised[2, 3] - lowered[2, 3] >= torso._travel - 1e-9
        # On the map, the base pose comes first.
        T = np.eye(4)
        T[:3, 3] = (2.0, 1.0, 0.0)
        feed.publish_base(feed.now(), T, "lidar", 1)
        on_map = np.linalg.inv(torso("map"))
        np.testing.assert_allclose(on_map[:3, 3], lowered[:3, 3] + [2.0, 1.0, 0.0])
        # The base frame ignores the map pose.
        np.testing.assert_allclose(np.linalg.inv(torso("base")), lowered)
    finally:
        feed.clear_history()


def test_the_torso_transform_takes_the_floor_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scene worker's floor fit moves the torso: what the head camera
    measures is then in the right place for the arms."""
    from almond_axol import settings
    from almond_axol.constants import AxolModel

    monkeypatch.setattr(settings, "resolve_robot_model", lambda *a: AxolModel.MOBILE)
    monkeypatch.setattr(settings, "resolve_jelly_design", lambda *a: "v2")
    torso = scene_link._TorsoPose()
    try:
        model = np.linalg.inv(torso("base"))
        # The torso sits 5 cm higher than the lift says, leaning a little.
        a = 0.02
        fix = np.eye(4)
        fix[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        fix[:3, 3] = (0.01, 0.0, 0.05)
        rows = [float(v) for v in fix[:3, :4].reshape(-1)]
        torso.take_status({"floor": {"offsetM": 0.05, "tiltDeg": 1.1, "fix": rows}})
        np.testing.assert_allclose(np.linalg.inv(torso("base")), fix @ model)
        # A point on a table is 5 cm lower for the arms than the model said.
        spot = np.array([0.6, 0.0, 0.75, 1.0])
        assert (torso("base") @ spot)[2] < (np.linalg.inv(model) @ spot)[2] - 0.03
        # No fit (the floor not seen yet, the worker stopped): the model.
        for status in ({"floor": None}, {}, {"floor": {"fix": [1.0, 2.0]}}):
            torso.take_status(status)
            np.testing.assert_allclose(np.linalg.inv(torso("base")), model)
    finally:
        feed.clear_history()


def test_the_scene_status_carries_the_floor_fit(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([])
    floor = {
        "offsetM": 0.05,
        "tiltDeg": 0.0,
        "fix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.05],
    }

    async def main() -> None:
        hub = _hub(worker)
        hub.subscribe("panel")
        hub._step()
        assert hub.status()["floor"] is None
        worker.extra_status["floor"] = floor
        hub._worker_polled = 0.0
        hub._step()
        assert hub.status()["floor"] == floor

    asyncio.run(main())


def test_the_hub_hands_the_workers_floor_fit_to_the_torso_transform() -> None:
    seen: list[Any] = []

    class Torso:
        def __call__(self, frame: str) -> np.ndarray:
            return np.eye(4)

        def take_status(self, status: Any) -> None:
            seen.append(status.get("floor"))

    hub = SceneHub(lidar_present=lambda: False, torso_from_scene=Torso())
    floor = {
        "offsetM": 0.05,
        "tiltDeg": 0.0,
        "fix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.05],
    }
    hub._take_worker_status({"state": "live", "floor": floor})
    hub._take_worker_status(None)
    assert seen == [floor, None]


def test_obstacles_are_the_cells_near_the_torso_in_its_frame(depth_source) -> None:  # noqa: ANN001
    near, far = chunk((0, 0, 0), 10), chunk((10, 0, 0), 5)
    worker = FakeWorker([near, far])

    async def main() -> None:
        torso = np.eye(4)
        torso[:3, 3] = (0.1, 0.2, -0.3)
        hub = _hub(worker)
        hub._torso = lambda frame: torso
        # No scene running: plan without one.
        assert hub.obstacles() is None
        sub = hub.subscribe("panel")
        hub._step()
        obstacles = hub.obstacles()
        assert obstacles is not None
        cells = scn.chunk_points(scn.decode_chunk(near), scn.VOXEL)
        np.testing.assert_allclose(obstacles.points, cells + torso[:3, 3])
        assert obstacles.radius == pytest.approx(scn.VOXEL / 2)
        # Reused until the scene or the torso changes.
        assert hub.obstacles() is obstacles
        worker.push(chunk((0, 0, 0), 12, version=2))
        hub._step()
        grown = hub.obstacles()
        assert grown is not obstacles and len(grown) == 12
        torso[:3, 3] = (0.0, 0.0, 0.0)
        moved = hub.obstacles()
        assert moved is not grown
        np.testing.assert_allclose(moved.points, grown.points - (0.1, 0.2, -0.3))
        hub.unsubscribe(sub)

    _run(main())


def test_arm_moves_trust_the_scene_only_while_the_head_camera_fills_it(
    depth_source,  # noqa: ANN001
) -> None:
    from almond_axol.video.camera_watch import RECONNECTING_MESSAGE

    worker = FakeWorker()
    worker.extra_status["cameras"] = [_cam("overhead"), _cam("left_arm")]

    async def main() -> None:
        hub = _hub(worker)
        # Not running yet: nothing to plan around.
        assert hub.planning_problem() == scene_link.SCENE_NOT_LIVE
        hub._step()
        assert hub.planning_problem() is None
        # The head camera drops out (the camera relay crashed): the scene
        # keeps its cells, but they stop following the room.
        down = {"state": "reconnecting", "message": RECONNECTING_MESSAGE}
        feed.set_camera_health(depth_source, {"overhead": down})
        assert hub.planning_problem() == scene_link.HEAD_CAMERA_DOWN
        feed.set_camera_health(depth_source, {})
        assert hub.planning_problem() is None
        # A scene that started over and has fused nothing yet.
        worker.extra_status["state"] = "starting"
        hub._worker_status = worker.status()
        assert hub.planning_problem() == scene_link.SCENE_NOT_LIVE
        # The base lost its place on the map.
        worker.extra_status["state"] = "live"
        worker.extra_status["pose"] = {"source": "lidar", "quality": "lost"}
        hub._worker_status = worker.status()
        assert hub.planning_problem() == scene_link.POSE_LOST

    _run(main())


# -- the surface under a pick, and what the arm covers --------------------------

_CLOUD_K = (300.0, 300.0, 159.5, 99.5)
_CLOUD_SIZE = (320, 200)
# A table top 30 cm up in the scene, and a part on it.
_TABLE_Z = 0.30
_PART = np.array([0.30, 0.30, _TABLE_Z + 0.01])


def _table_cloud(*, age_s: float = 0.0, seq: int = 1) -> bytes:
    """The overhead camera's depth of the table from 60 cm straight above
    the part."""
    import cv2

    from almond_axol.scene import clouds as live_clouds

    w, h = _CLOUD_SIZE
    ok, jpeg = cv2.imencode(".jpg", np.full((h * 2, w * 2, 3), 120, np.uint8))
    assert ok
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = (_PART[0], _PART[1], _TABLE_Z + 0.6)
    depth = np.full((h, w), 0.6, np.float32)
    return live_clouds.encode_cloud(
        1, seq, feed.now() - age_s, "overhead", _CLOUD_K, T, depth,
        jpeg.tobytes(), (w * 2, h * 2),
    )  # fmt: skip


def _slab(layers: range, version: int = 1) -> bytes:
    """Chunk (0, 0, 0) with the cells of a table 0.64 m square in the given
    layers (2 cm each)."""
    g = np.arange(32)
    xyz = np.stack(np.meshgrid(g, g, np.array(list(layers))), -1).reshape(-1, 3)
    idx = np.sort(scn.xyz_to_idx(xyz, 0))
    rgb = np.full((len(idx), 3), 100, np.uint8)
    seen = np.full(len(idx), 7, np.uint16)
    return scn.encode_chunk(0, (0, 0, 0), 0, version, idx, rgb, seen)


def _support_hub(worker: FakeWorker, cloud: bytes | None) -> SceneHub:
    worker.extra_status["cameras"] = [{**_cam("overhead"), "fps": 2.5}]
    hub = _hub(worker)
    hub._step()
    hub._worker_status = worker.status()
    if cloud is not None:
        hub._apply_clouds([cloud])
    return hub


def test_a_table_the_scene_holds_several_cells_thick_is_a_surface(
    depth_source,  # noqa: ANN001
) -> None:
    # The scene holds the table four cells thick, as it does after the lift
    # moved a few times: its top layer is where the camera sees the table,
    # and its lowest is 6 cm under that.
    worker = FakeWorker([_slab(range(11, 15))])

    async def main() -> None:
        hub = _support_hub(worker, _table_cloud())
        obstacles = hub.obstacles()
        assert hub.support_problem(_PART, np.array([0.0, 0.0, 1.0]), 0.012) is None
        # Nothing was missing: the plan gets the scene's own cells.
        assert hub.obstacles() is obstacles

    _run(main())


def test_the_overhead_depth_stands_in_for_a_surface_the_scene_lacks(
    depth_source,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The scene started over and holds only something 8 cm under the table.
    worker = FakeWorker([_slab(range(10, 11))])
    up = np.array([0.0, 0.0, 1.0])

    async def main() -> None:
        hub = _support_hub(worker, _table_cloud())
        before = hub.obstacles()
        assert not np.any(np.abs(before.points[:, 2] - _TABLE_Z) < 0.02)
        # The camera sees the table now: the pick goes ahead, planned on
        # the camera's depth around the part.
        assert hub.support_problem(_PART, up, 0.012) is None
        after = hub.obstacles()
        added = after.points[np.abs(after.points[:, 2] - _TABLE_Z) < 0.02]
        assert len(added) > 100
        assert np.all(np.linalg.norm(added[:, :2] - _PART[:2], axis=1) < 0.2)
        assert len(after) == len(before) + len(added)
        # Asked again, the scene with those cells holds the surface.
        assert hub.support_problem(_PART, up, 0.012) is None
        assert hub.obstacles() is after
        # They are not marked as proven things: only the scene's cells are.
        worker.unproven = lambda centre, radius: np.zeros((0, 3), np.int64)  # type: ignore[attr-defined]
        marked = hub.obstacles(under_arm=True)
        assert int(marked.solid.sum()) == len(before)
        # The scene fuses the table: its cells replace the stand-ins.
        worker.push(_slab(range(10, 15), version=2))
        hub._step()
        fused = hub.obstacles()
        assert len(fused) == 5 * 32 * 32
        # The stand-ins go after a while.
        clock = scene_link.time.monotonic()
        monkeypatch.setattr(
            scene_link.time, "monotonic", lambda: clock + scene_link.LIVE_PATCH_S + 1
        )
        worker.push(_slab(range(10, 11), version=3))
        hub._step()
        assert len(hub.obstacles()) == len(before)

    _run(main())


def test_a_missing_surface_and_an_old_depth_image_say_what_to_wait_for(
    depth_source,  # noqa: ANN001
) -> None:
    worker = FakeWorker([_slab(range(10, 11))])
    up = np.array([0.0, 0.0, 1.0])

    async def main() -> None:
        hub = _support_hub(worker, _table_cloud(age_s=12.0))
        why = hub.support_problem(_PART, up, 0.012)
        assert why == (
            "The 3D scene shows none of the surface around that object, and the "
            "overhead camera's newest depth image is 12 s old. Wait 2 seconds "
            "with the overhead camera on, then look again."
        )
        # Nothing was added from a depth image that old.
        assert not np.any(np.abs(hub.obstacles().points[:, 2] - _TABLE_Z) < 0.02)
        # A new image settles it.
        hub._apply_clouds([_table_cloud(seq=2)])
        assert hub.support_problem(_PART, up, 0.012) is None
        # Without any depth image there is nothing to compare with.
        bare = _support_hub(FakeWorker([_slab(range(10, 11))]), None)
        assert bare.support_problem(_PART, up, 0.012) is None

    _run(main())


def test_the_share_of_the_surface_the_scene_holds() -> None:
    rng = np.random.default_rng(0)
    top, up = _PART, np.array([0.0, 0.0, 1.0])
    xy = rng.uniform(-0.2, 0.2, (20000, 2))
    seen = np.c_[top[:2] + xy, np.full(len(xy), _TABLE_Z)]
    ring = scene_link.ring_points(seen, top, up, 0.012)
    assert len(ring) and np.all(np.hypot(ring[:, 0], ring[:, 1]) >= 0.03)
    g = (np.arange(32) + 0.5) * scn.VOXEL
    cells = np.stack(np.meshgrid(g, g, [_TABLE_Z - 0.01]), -1).reshape(-1, 3)
    held = scene_link.ring_points(cells, top, up, 0.012)
    share, columns = scene_link.surface_share(ring, held)
    assert share == 1.0 and columns > 150
    # Half of the table in the scene: half of the surface.
    half = scene_link.ring_points(cells[cells[:, 0] < top[0]], top, up, 0.012)
    share, _columns = scene_link.surface_share(ring, half)
    assert 0.4 < share < 0.65
    # Cells 6 cm under the surface are not it.
    low = scene_link.ring_points(cells - (0.0, 0.0, 0.06), top, up, 0.012)
    assert scene_link.surface_share(ring, low)[0] == 0.0
    assert scene_link.surface_share(ring, np.zeros((0, 3)))[0] == 0.0


def test_obstacles_mark_what_was_seen_with_the_robot_away(depth_source) -> None:  # noqa: ANN001
    worker = FakeWorker([chunk((0, 0, 0), 10)])
    asked: list[tuple[np.ndarray, float]] = []
    cells = np.floor(
        scn.chunk_points(scn.decode_chunk(chunk((0, 0, 0), 10)), scn.VOXEL) / scn.VOXEL
    ).astype(np.int64)

    def unproven(centre: np.ndarray, radius: float) -> np.ndarray:
        asked.append((np.asarray(centre), radius))
        return cells[[2, 5]]

    async def main() -> None:
        hub = _hub(worker)
        hub._step()
        plain = hub.obstacles()
        # A worker that can't say: the points as they are.
        assert hub.obstacles(under_arm=True) is plain
        worker.unproven = unproven  # type: ignore[attr-defined]
        hub._solid = None
        marked = hub.obstacles(under_arm=True)
        np.testing.assert_allclose(marked.points, plain.points)
        expected = np.ones(10, bool)
        expected[[2, 5]] = False
        np.testing.assert_array_equal(marked.solid, expected)
        assert asked and asked[0][1] >= scene_link.OBSTACLE_RANGE_M
        # One round trip per scene.
        assert hub.obstacles(under_arm=True) is marked and len(asked) == 1
        assert hub.obstacles() is plain and plain.solid is None

    _run(main())
