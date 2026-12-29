"""Sim Teleop on Jelly v2, end to end: scene, lidar map, pick, navigation.

What ``axol teleop --sim`` sets up for the 3D scene (``cli/teleop.py``'s
``_start_sim_scene``: a simulated lidar plus a simulated head depth camera in
one room) is served through the real lidar and scene hubs and their sockets,
with the scene worker in a thread. The checks are the ones an operator relies
on: the fused scene lands on the room's real surfaces, so it lines up with the
lidar map; every depth camera's live point cloud and the head camera's kept
views (captured views) land on the same surfaces; a pick on the table hits it; arm plans to the table go around its
edge; a path preview plans on a saved map; and stopping Teleop drops the
scene and the simulated lidar.

No sockets are bound (the app runs in a TestClient), so this can run in
parallel with anything.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("small_gicp")

from fastapi import FastAPI, WebSocket  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from almond_axol.cli import teleop as teleop_cli  # noqa: E402
from almond_axol.cli.config import TeleopCmdConfig  # noqa: E402
from almond_axol.lidar.config import LidarConfig  # noqa: E402
from almond_axol.nav.geometry import planar_matrix  # noqa: E402
from almond_axol.nav.sim import TABLE_HEIGHT, TELEOP_START, teleop_world  # noqa: E402
from almond_axol.scene import clouds as live_clouds  # noqa: E402
from almond_axol.scene import feed  # noqa: E402
from almond_axol.scene import protocol as scn  # noqa: E402
from almond_axol.scene import views as captured  # noqa: E402
from almond_axol.scene.posing import RobotPoser  # noqa: E402
from almond_axol.scene.worker import SceneWorkerHandle  # noqa: E402
from almond_axol.serve import lidar_link  # noqa: E402
from almond_axol.serve.lidar_link import LidarHub  # noqa: E402
from almond_axol.serve.scene_link import SceneHub  # noqa: E402
from almond_axol.serve.sockets import lidar_socket, scene_socket  # noqa: E402

# The table in teleop_world(), in the world frame: centre, half sizes.
_TABLE_X = TELEOP_START[0] + 0.7
_TABLE_Y = TELEOP_START[1]
_TABLE_HALF = (0.35, 0.6)
_WORLD_FROM_START = planar_matrix(*TELEOP_START)


def _sim_cfg(gripper: str = "parallel") -> TeleopCmdConfig:
    """Axol on Jelly v2 with a ZED X Nano on each wrist."""
    cfg = TeleopCmdConfig(sim=True)
    cfg.kinematics.robot_model = "mobile"
    cfg.kinematics.jelly_design = "v2"
    cfg.kinematics.gripper = gripper
    cfg.kinematics.wrist_camera = "zed_x_nano"
    return cfg


_CFG = _sim_cfg()
# The pick check starts with the hands below the table top. The parallel
# gripper with its camera is too long to plan around the table's edge from
# there, so it plans with the parcel gripper.
_PICK_CFG = _sim_cfg("parcel_v2")


class _SimArbiter:
    """The bits of the Teleop arbiter the sim scene reads: the sim base pose."""

    def __init__(self) -> None:
        self.pose = (0.0, 0.0, 0.0)
        self.sim_jelly = object()
        self.touch: Any = None

    def base_pose(self) -> tuple[float, float, float]:
        return self.pose

    def set_sim_touch(self, touch: Any) -> None:
        self.touch = touch


def _to_world(points: np.ndarray) -> np.ndarray:
    return points @ _WORLD_FROM_START[:3, :3].T + _WORLD_FROM_START[:3, 3]


def _on_table(xy: np.ndarray, margin: float = 0.06) -> np.ndarray:
    return (np.abs(xy[:, 0] - _TABLE_X) <= _TABLE_HALF[0] + margin) & (
        np.abs(xy[:, 1] - _TABLE_Y) <= _TABLE_HALF[1] + margin
    )


def _wall_distance(xy: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest wall or box side of the room (m)."""
    walls = np.array([[w.x1, w.y1, w.x2, w.y2] for w in teleop_world().walls])
    a, b = walls[:, :2], walls[:, 2:]
    ab = b - a
    t = np.einsum("pk,wk->pw", xy, ab) - np.einsum("wk,wk->w", a, ab)
    t = np.clip(t / np.maximum(np.einsum("wk,wk->w", ab, ab), 1e-12), 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    return np.min(np.linalg.norm(xy[:, None, :] - closest, axis=2), axis=1)


# What the arms hold: None for every joint at zero, else a callable giving
# the ``(8,)`` command per arm (a test with a moving page sets it).
_ARMS: list[Callable[[], Any] | None] = [None]


def _publish_robot(stop: threading.Event) -> None:
    """What Teleop publishes while it runs: arm joints every tick, the base
    pose from odometry (the sim Jelly stands still at its start)."""
    zero = np.zeros(8)
    tick = 0
    while not stop.is_set():
        now = feed.now()
        arms = None if _ARMS[0] is None else _ARMS[0]()
        left, right = (zero, zero) if arms is None else arms
        feed.publish_joints(now, left, right, 1.0)
        if tick % 5 == 0:
            feed.publish_base(now, np.eye(4), "odometry", 0)
        tick += 1
        stop.wait(0.01)


@pytest.fixture
def sim_teleop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, SceneHub, LidarHub]]:
    monkeypatch.setenv("ALMOND_HOME", str(tmp_path))
    cfg = _sim_cfg()
    owner = object()
    feed.clear_history()
    teleop_cli._start_sim_scene(cfg, _SimArbiter(), owner)  # noqa: SLF001
    stop = threading.Event()
    publisher = threading.Thread(target=_publish_robot, args=(stop,), daemon=True)
    publisher.start()

    lidar = LidarHub(load_config=LidarConfig, linger=0.2, retry=0.1)
    scene = SceneHub(
        lidar=lidar,
        worker_factory=lambda: SceneWorkerHandle(mode="thread"),
        tick=0.05,
        linger=0.2,
    )
    app = FastAPI()

    @app.websocket("/api/scene/ws")
    async def scene_route(ws: WebSocket) -> None:
        await scene_socket(ws, scene, dict(ws.query_params))

    @app.websocket("/api/lidar/ws")
    async def lidar_route(ws: WebSocket) -> None:
        await lidar_socket(ws, lidar, dict(ws.query_params))

    try:
        with TestClient(app) as client:
            yield client, scene, lidar
    finally:
        stop.set()
        publisher.join(2.0)
        teleop_cli._stop_sim_scene(owner)  # noqa: SLF001
        feed.clear(owner)
        feed.clear_history()
        scene.shutdown()
        lidar.shutdown()


def _read(ws: Any, until: Callable[[Any], bool], timeout: float) -> Any:
    """Read messages (bytes or parsed JSON) until ``until(message)``."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        msg = ws.receive()
        data = msg.get("bytes")
        item = data if data is not None else json.loads(msg.get("text") or "null")
        if until(item):
            return item
    raise AssertionError("timed out waiting for a message")


def _check_arm_plans_avoid_the_scene(scene: SceneHub) -> None:
    """The Teleop page's arm plans keep clear of the live scene. A pick's two
    poses on the table (the gripper pointing down, 10 cm above a point and
    on it), planned from the arms' pose (every joint at zero, under the
    table top), go around the table edge and arrive, where the same plans
    without the scene go through it."""
    from almond_axol.kinematics.arm_ik import OBSTACLE_MARGIN_M

    obstacles = scene.obstacles()
    assert obstacles is not None and len(obstacles) > 500
    planner = teleop_cli._page_planner(_PICK_CFG)()  # noqa: SLF001
    kin = planner._kin  # noqa: SLF001
    q = np.zeros(14, np.float32)
    # Pointing down (tip +Z up), turned like the gripper is now.
    x = planner.tips(q)[0][1][:, 0].astype(np.float64)
    x[2] = 0.0
    x /= np.linalg.norm(x)
    down = np.column_stack([x, np.cross([0.0, 0.0, 1.0], x), [0.0, 0.0, 1.0]])
    # The table top in the torso frame: the most cells at one height, above
    # the floor (which is far below the torso).
    points = obstacles.points
    above = points[points[:, 2] > -0.3, 2]
    heights, counts = np.unique(np.round(above, 2), return_counts=True)
    top = points[np.abs(points[:, 2] - heights[np.argmax(counts)]) < 0.015]
    point = top[np.argmin(np.linalg.norm(top[:, :2] - (0.5, 0.1), axis=1))]
    for goal in (point + (0.0, 0.0, 0.1), point):
        target = (goal.astype(np.float32), down.astype(np.float32))
        kw: dict[str, Any] = {"speed": 0.6, "rate": 125.0, "min_duration": 1.0}
        free = planner.plan(q, "left", target, **kw)
        plan = planner.plan(q, "left", target, obstacles=obstacles, **kw)
        prepared = planner.obstacles_for(obstacles, q, [target])
        gaps = [kin.obstacle_clearance(w, prepared, "left") for w in plan.trajectory]
        free_gaps = [
            kin.obstacle_clearance(w, prepared, "left") for w in free.trajectory
        ]
        move = plan.moves["left"]
        assert free.moves["left"].solution.reached, goal
        assert min(free_gaps) < 0.0, (goal, min(free_gaps))
        assert plan.avoided
        assert move.solution.reached and not move.blocked, (
            goal,
            move.solution.position_error,
        )
        assert min(gaps) > OBSTACLE_MARGIN_M - 2e-3, (goal, min(gaps))


def test_sim_teleop_scene_lines_up_with_the_lidar_map_and_picks_hit(
    sim_teleop: tuple[TestClient, SceneHub, LidarHub],
) -> None:
    client, scene, _lidar = sim_teleop
    chunks: dict[tuple[int, int, int], np.ndarray] = {}
    status: dict[str, Any] = {}
    cameras: list[dict[str, Any]] = []
    views: dict[int, captured.ViewMessage] = {}
    clouds: dict[str, live_clouds.CloudFrame] = {}

    def collect(item: Any) -> bool:
        if isinstance(item, bytes) and live_clouds.is_cloud(item):
            frame = live_clouds.decode_cloud(item)
            clouds[frame.slot] = frame
        elif isinstance(item, bytes) and captured.message_kind(item) == "view":
            view = captured.decode_view(item)
            views[view.id] = view
        elif isinstance(item, bytes) and captured.message_kind(item):
            pass
        elif isinstance(item, bytes):
            c = scn.decode_chunk(item)
            if c.flags & scn.FLAG_REPLACE_ALL:
                chunks.clear()
            key = (c.cx, c.cy, c.cz)
            if c.flags & scn.FLAG_DELETE_CHUNK or not len(c.idx):
                chunks.pop(key, None)
            else:
                chunks[key] = scn.chunk_points(c)
        elif isinstance(item, dict):
            if item.get("type") == "status":
                status.update(item)
            elif item.get("type") == "cameras":
                cameras[:] = item["items"]
        if status.get("frame") != "map" or not cameras or not chunks:
            return False
        pts = np.concatenate(list(chunks.values()))
        top = pts[np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.03]
        return len(top) > 200

    def taken(item: Any) -> bool:
        # The scene is already there, so what "collect" says ends no wait.
        collect(item)
        return True

    with client.websocket_connect("/api/scene/ws?views=1&clouds=1") as ws:
        _read(ws, collect, 40.0)
        assert status["state"] == "live" and status["mapEpoch"] is not None
        assert status["pose"]["source"] == "lidar"
        assert status["sessionS"] > 0
        slots = {c["slot"]: c for c in status["cameras"]}
        assert set(slots) == {"overhead", "left_arm", "right_arm"}
        assert slots["overhead"]["state"] == "live"

        # The fused table top lands on the simulated table: the scene's map
        # frame is the room's frame moved to the robot's start.
        world = _to_world(np.concatenate(list(chunks.values())))
        top = world[np.abs(world[:, 2] - TABLE_HEIGHT) < 0.03]
        assert _on_table(top[:, :2]).mean() > 0.95
        items = world[world[:, 2] > TABLE_HEIGHT + 0.04]
        assert len(items) and _on_table(items[:, :2]).mean() > 0.95

        # The head camera's snapshot: its surface is the same table, and its
        # image is the camera's at the grid's aspect.
        def head_view() -> captured.ViewMessage | None:
            return next((v for v in views.values() if v.slot == "overhead"), None)

        _read(ws, lambda item: taken(item) and head_view() is not None, 20.0)
        view = head_view()
        assert view is not None
        assert view.epoch == status["epoch"]
        h, w = view.depth.shape
        iw, ih = view.image_size
        assert iw >= w and abs(iw / ih - w / h) < 0.02
        assert view.jpeg[:2] == b"\xff\xd8"
        ys, xs = np.nonzero(view.depth > 0)
        z = view.depth[ys, xs]
        fx, fy, cx, cy = view.K
        cam = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z, np.ones_like(z)])
        snap = _to_world((view.T_scene_cam @ cam)[:3].T)
        top = snap[np.abs(snap[:, 2] - TABLE_HEIGHT) < 0.02]
        assert len(top) > 500 and _on_table(top[:, :2], 0.04).mean() > 0.95
        views_status = scene.status()["views"]
        assert views_status["count"] >= 1 and views_status["bytes"] > 0

        # Every depth camera's live point cloud, posed in the same frame: the
        # head camera's lands on the table.
        _read(ws, lambda item: taken(item) and len(clouds) == 3, 20.0)
        assert set(clouds) == {"overhead", "left_arm", "right_arm"}
        frame = clouds["overhead"]
        assert frame.epoch == status["epoch"] and frame.jpeg[:2] == b"\xff\xd8"
        ys, xs = np.nonzero(frame.depth > 0)
        z = frame.depth[ys, xs]
        fx, fy, cx, cy = frame.K
        cam = np.stack([(xs - cx) / fx * z, (ys - cy) / fy * z, z, np.ones_like(z)])
        pts = _to_world((frame.T_scene_cam @ cam)[:3].T)
        top = pts[np.abs(pts[:, 2] - TABLE_HEIGHT) < 0.02]
        assert len(top) > 500 and _on_table(top[:, :2], 0.04).mean() > 0.95

        # Pick straight down the head camera's view: it hits the table or an
        # item on it, facing back up at the camera.
        head = next(c for c in cameras if c["slot"] == "overhead")
        m = np.asarray(head["m"], float).reshape(3, 4)
        origin, direction = m[:, 3], m[:, 2]
        ws.send_text(
            json.dumps(
                {
                    "type": "pick",
                    "seq": 5,
                    "origin": origin.tolist(),
                    "dir": direction.tolist(),
                }
            )
        )
        reply = _read(
            ws, lambda d: isinstance(d, dict) and d.get("type") == "pick", 10.0
        )
        assert reply["seq"] == 5 and reply["hit"] is not None
        hit = _to_world(np.asarray([reply["hit"]["point"]], float))[0]
        assert _on_table(hit[None, :2])[0]
        assert TABLE_HEIGHT - 0.03 < hit[2] < TABLE_HEIGHT + 0.2
        assert np.dot(reply["hit"]["normal"], direction) < 0
        # T_torso_scene places the torso (the URDF's root) where the robot is:
        # at its start, lift raised.
        T = np.eye(4)
        T[:3] = np.asarray(reply["T_torso_scene"], float).reshape(3, 4)
        poser = RobotPoser.from_urdf(teleop_cli._session_urdf(_CFG))  # noqa: SLF001
        expected = poser.base_from("root", lift_raised=1.0)
        assert np.allclose(np.linalg.inv(T), expected, atol=0.02)

        _check_arm_plans_avoid_the_scene(scene)

    # The lidar map is in the same frame: its walls are the room's walls.
    with client.websocket_connect("/api/lidar/ws?map=1&points=2000") as ws:
        maps: list[np.ndarray] = []

        def map_points(item: Any) -> bool:
            if isinstance(item, bytes) and item[:4] == b"LDM1":
                n = int.from_bytes(item[12:16], "little")
                xyz = np.frombuffer(item, np.int16, n * 3, 16).reshape(-1, 3) / 100.0
                maps.append(xyz)
            return sum(len(p) for p in maps) > 2000

        _read(ws, map_points, 20.0)
        world = _to_world(np.concatenate(maps))
        tall = world[(world[:, 2] > 1.0) & (world[:, 2] < 2.5)]
        assert len(tall) > 200
        assert np.median(_wall_distance(tall[:, :2])) < 0.06

        # Save the map, drive on it, and preview a path (no motion).
        ws.send_text(json.dumps({"type": "save-map", "name": "e2e", "overwrite": True}))
        _read(
            ws,
            lambda d: isinstance(d, dict)
            and d.get("type") == "status"
            and ((d.get("map") or {}).get("save") or {}).get("state") == "saved",
            20.0,
        )
        ws.send_text(json.dumps({"type": "map-source", "source": "e2e"}))
        located = _read(
            ws,
            lambda d: isinstance(d, dict)
            and d.get("type") == "pose"
            and d.get("state") == "ok",
            30.0,
        )
        assert math.hypot(located["m"][3], located["m"][7]) < 0.1
        ws.send_text(
            json.dumps(
                {"type": "nav-preview", "seq": 2, "target": {"x": -0.6, "y": 0.0}}
            )
        )
        preview = _read(
            ws,
            lambda d: isinstance(d, dict) and d.get("type") == "nav-preview",
            10.0,
        )
        assert preview["ok"] and preview["seq"] == 2, preview
        assert np.allclose(preview["path"][-1], [-0.6, 0.0], atol=0.05)
        assert preview["length"] > 0.5

    # Stopping Teleop drops the scene worker and the simulated lidar.
    sources_owner = feed._sources_owner  # noqa: SLF001
    teleop_cli._stop_sim_scene(sources_owner)  # noqa: SLF001
    feed.clear(sources_owner)
    assert lidar_link.sim_lidar() is None
    with client.websocket_connect("/api/scene/ws") as ws:
        off = _read(
            ws,
            lambda d: isinstance(d, dict)
            and d.get("type") == "status"
            and d.get("state") == "off",
            10.0,
        )
        assert off["sessionS"] is None
    assert scene._worker is None  # noqa: SLF001


def test_sim_scan_fills_gaps_with_the_wrist_cameras(
    sim_teleop: tuple[TestClient, SceneHub, LidarHub],
) -> None:
    """Fill gaps on the sim Jelly v2: the scan moves a wrist camera to
    views the head camera can't see, around the scene, and back; the scene
    then has fewer gaps."""
    import asyncio

    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.session import JogSession
    from almond_axol.serve.scan_link import PageScanHost, start_scan

    client, scene, _lidar = sim_teleop
    planner = teleop_cli._page_planner(_CFG)()  # noqa: SLF001
    session = JogSession(SimBackend("mobile"), lambda: planner, rate=125.0)
    stop = threading.Event()
    runner = threading.Thread(
        target=lambda: asyncio.run(session.run(stop)), daemon=True
    )
    runner.start()
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end and not (
            session.state().get("arms") and session.controller.planner_ready
        ):
            time.sleep(0.05)
        assert session.controller.planner_ready
        _ARMS[0] = session.controller.arm_command
        with client.websocket_connect("/api/scene/ws") as ws:
            status: dict[str, Any] = {}

            def live(item: Any) -> bool:
                if isinstance(item, dict) and item.get("type") == "status":
                    status.update(item)
                cams = {c["slot"]: c["state"] for c in status.get("cameras", [])}
                return (
                    status.get("voxels", 0) > 2000
                    and cams.get("overhead") == "live"
                    and cams.get("left_arm") == "live"
                )

            _read(ws, live, 60.0)
            draining = threading.Event()

            def drain() -> None:
                while not draining.is_set():
                    try:
                        ws.receive()
                    except Exception:  # noqa: BLE001 - the socket closed
                        return

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            host = PageScanHost(session, scene)
            # Plan on a settled scene: while it is still filling in, there are
            # no gaps yet, or the view planned on it is blocked a moment later.
            before = host.view_plan()
            end = time.monotonic() + 60
            while time.monotonic() < end:
                time.sleep(1.0)
                last, before = before, host.view_plan()
                if before.views and abs(before.gaps - last.gaps) < 0.02 * before.gaps:
                    break
            assert before.gaps > 0 and before.views, before
            tips = host.tips()
            assert start_scan(session, scene) == {"started": True}
            end = time.monotonic() + 240
            scan: dict[str, Any] = {}
            while time.monotonic() < end:
                scan = session.state().get("scan") or {}
                if scan.get("state") in ("done", "failed", "stopped"):
                    break
                time.sleep(0.2)
            assert scan.get("state") == "done", scan
            assert scan["seen"] >= 1, scan
            # Each arm went back to where it started.
            for arm, (position, _rotation) in host.tips().items():
                assert np.linalg.norm(position - tips[arm][0]) < 0.03, arm
            # The wrist camera filled some of the gaps in.
            time.sleep(1.0)
            after = host.view_plan()
            assert after.gaps < before.gaps, (before.gaps, after.gaps)
            # What the wrist camera saw stays on the page as a kept view
            # after the arm went back.
            slots = {
                captured.decode_view(v.msg).slot
                for v in scene._views.values()  # noqa: SLF001
            }
            assert slots & {"left_arm", "right_arm"}, slots
            draining.set()
    finally:
        _ARMS[0] = None
        stop.set()
        runner.join(10)
