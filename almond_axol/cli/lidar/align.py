"""
axol calibration.lidar

Measure which way the lidar faces and where the upper body sits on Jelly,
from a short drive.

Start Teleop first: the drive needs the head camera, the lidar's map and the
driving controls. Then run this and drive Jelly forward, back and around on
the spot. The arms stay where they are. It saves the lidar's heading to
``~/.almond/lidar.json`` and the body's place to
``~/.almond/jelly_alignment.json``.

Usage:
    axol calibration.lidar
    axol calibration.lidar --dry-run     # measure and report, save nothing
    axol calibration.lidar --reset       # go back to the robot model's body
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ...diagnostics.sensor_align import DEFAULT_HOST, DEFAULT_PORT, _ssl
from ...lidar import alignment as al
from ...lidar.config import LidarConfig, LidarMount

HEAD_SLOT = "overhead"
# Images used per second, and frame pairs compared at most.
FRAMES_PER_S = 4.0
MAX_PAIRS = 700
STILL_S = 3.0
MAX_DRIVE_S = 600.0
# With enough driven, the drive ends once the base stood still this long.
END_STILL_S = 3.0
NO_DATA_S = 20.0
# What moved on the robot when the head camera ends elsewhere on it.
_BODY_MOVED_M = 0.015
_BODY_MOVED_DEG = 1.0
_SETTLED_M = 0.002
SETTLE_MAX_S = 90.0

HOW_TO_DRIVE = (
    "Drive Jelly now, slowly, with the arms left alone and the lift where it is:\n"
    "  1. Forward about 1.5 m, then straight back. Do it twice.\n"
    "  2. Turn on the spot, a half turn one way and back.\n"
    "Keep shelves, boxes or furniture in front of the robot. When it has driven "
    "enough, stop driving and the result shows by itself."
)


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "calibration.lidar",
        help="Measure which way the lidar faces and where the upper body sits on "
        "Jelly, from a short drive.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    p.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="The robot running axol serve (default: this computer).",
    )
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="axol serve's port.")
    p.add_argument(
        "--dry-run", action="store_true", help="Measure and report, but save nothing."
    )
    p.add_argument(
        "--reset",
        action="store_true",
        help="Put the upper body back where the robot model has it. Nothing is "
        "measured, and the lidar's heading stays.",
    )
    p.set_defaults(func=run)


class Drive:
    """What arrives while the operator drives."""

    def __init__(self) -> None:
        self.epoch: Any = None  # the lidar map's; it changes when the map restarts
        self.driving = False
        self.times: list[float] = []
        self.poses: list[np.ndarray] = []
        self.mount: LidarMount | None = None
        self.frames: list[Any] = []  # futures of (Features, T_scene_cam)
        self._last_frame = -math.inf
        self.last_pose = self.last_image = time.monotonic()

    # -- from the sockets

    def lidar_message(self, message: Any) -> None:
        if isinstance(message, bytes):
            return
        data = json.loads(message)
        mount = data.get("mount")
        if isinstance(mount, dict):
            known = LidarMount.__dataclass_fields__
            self.mount = LidarMount(
                **{k: float(v) for k, v in mount.items() if k in known}
            )
        if data.get("type") != "pose" or not data.get("m") or data.get("t") is None:
            return
        if data.get("state") == "initializing":
            return
        if data.get("epoch") != self.epoch:
            if self.driving:
                raise al.AlignmentError(
                    "The lidar's map started over during the drive. Leave the map "
                    "alone, then try again."
                )
            # A new map, or the robot found itself on a saved one: other places.
            self.epoch = data.get("epoch")
            self.start_over()
        if self.times and float(data["t"]) <= self.times[-1]:
            return
        pose = np.eye(4)
        pose[:3] = np.asarray(data["m"], np.float64).reshape(3, 4)
        self.times.append(float(data["t"]))
        self.poses.append(pose)
        self.last_pose = time.monotonic()

    def camera_message(self, message: bytes, pool: ThreadPoolExecutor) -> None:
        from ...scene.clouds import cloud_slot

        if cloud_slot(message) != HEAD_SLOT:
            return
        self.last_image = now = time.monotonic()
        if now - self._last_frame < 1.0 / FRAMES_PER_S:
            return
        self._last_frame = now
        self.frames.append(pool.submit(_read_frame, message))

    def start_over(self) -> None:
        self.times.clear()
        self.poses.clear()
        self.frames.clear()

    def settled(self) -> bool:
        """Whether the head camera's place on the robot stopped changing. The
        scene moves it to a new map, and onto the floor, over some seconds."""
        done = [f.result() for f in self.frames if f.done()]
        if not done or len(self.times) < 2:
            return False
        track = al.Track(self.times, self.poses)
        last = done[-1][0].t
        done = [d for d in done if d[0].t > last - 2 * STILL_S]
        if done[0][0].t > last - 1.8 * STILL_S:
            return False
        at = track.at(np.array([f.t for f, _pose in done]))
        head = (np.linalg.inv(at) @ np.array([p for _f, p in done]))[:, :3, 3]
        early = np.array([f.t < last - STILL_S for f, _pose in done])
        if early.all() or not early.any():
            return False
        moved = np.median(head[early], axis=0) - np.median(head[~early], axis=0)
        return bool(np.linalg.norm(moved) < _SETTLED_M)

    # -- how far the drive is

    def travel(self) -> tuple[float, float]:
        if len(self.times) < 2:
            return 0.0, 0.0
        return al.Track(self.times, self.poses).travel()

    def still_for(self, seconds: float) -> bool:
        """Whether the base stood still for the last ``seconds``."""
        if not self.times or self.times[-1] - self.times[0] < seconds:
            return False
        last = [
            p
            for t, p in zip(self.times, self.poses, strict=True)
            if t > self.times[-1] - seconds
        ]
        at = np.array([p[:2, 3] for p in last])
        yaw = np.unwrap([math.atan2(p[1, 0], p[0, 0]) for p in last])
        return bool(np.ptp(at, axis=0).max() < 0.01 and np.ptp(yaw) < math.radians(0.4))


def _read_frame(message: bytes) -> tuple[al.Features, np.ndarray]:
    import cv2

    from ...scene.clouds import decode_cloud

    cloud = decode_cloud(message)
    gray = cv2.imdecode(np.frombuffer(cloud.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    return al.features(cloud.t, gray, cloud.depth, cloud.K), cloud.T_scene_cam


async def _capture(
    host: str, port: int, drive: Drive, pool: ThreadPoolExecutor
) -> None:
    """Read both sockets until enough was driven and the base stands still."""
    import websockets

    from ...scene.clouds import is_cloud

    def connect(path: str) -> Any:
        return websockets.connect(
            f"wss://{host}:{port}{path}",
            ssl=_ssl(),
            max_size=None,
            origin=f"https://{host}:{port}",
            open_timeout=30,
        )

    async def lidar() -> None:
        async with connect("/api/lidar/ws?map=1") as ws:
            async for message in ws:
                drive.lidar_message(message)

    async def camera() -> None:
        async with connect("/api/scene/ws?clouds=1") as ws:
            await ws.send(
                json.dumps({"type": "view", "lod": 1, "budget": 1000, "clouds": True})
            )
            async for message in ws:
                if isinstance(message, bytes) and is_cloud(message):
                    await ws.send(json.dumps({"type": "ack", "bytes": len(message)}))
                    drive.camera_message(message, pool)

    async def watch() -> None:
        # The scene follows the lidar's map a moment after the lidar has a
        # position. Images placed before that are in another frame.
        waited = time.monotonic()
        while not (drive.frames and drive.times):
            _check_data(drive)
            await asyncio.sleep(0.2)
        while True:
            scene = await asyncio.to_thread(_status, host, port, "/api/scene/status")
            if scene.get("frame") == "map":
                break
            _check_data(drive)
            if time.monotonic() - waited > 2 * NO_DATA_S:
                raise al.AlignmentError(
                    "The 3D view doesn't follow the lidar's map. Turn on Map in the "
                    "3D view, then try again."
                )
            await asyncio.sleep(0.5)
        await asyncio.sleep(1.0)
        drive.start_over()
        waited = time.monotonic()
        while not (drive.still_for(STILL_S) and drive.settled()):
            _check_data(drive)
            if time.monotonic() - waited > SETTLE_MAX_S:
                raise al.AlignmentError(
                    "The robot didn't stand still. Leave Jelly, the lift and the head "
                    "alone until the run asks you to drive, then try again."
                )
            await asyncio.sleep(0.2)
        drive.driving = True
        # Images from before it settled are of no use.
        drive.frames = [f for f in drive.frames if f.done()]
        last = drive.frames[-1].result()[0].t
        drive.frames = [f for f in drive.frames if f.result()[0].t > last - STILL_S]
        print(HOW_TO_DRIVE, flush=True)
        began, told = time.monotonic(), 0.0
        while True:
            await asyncio.sleep(0.5)
            _check_data(drive)
            driven, turned = drive.travel()
            enough = driven >= al.MIN_DRIVE_M and turned >= al.MIN_TURN_DEG
            if enough and drive.still_for(END_STILL_S):
                return
            now = time.monotonic()
            if now - began > MAX_DRIVE_S:
                raise al.AlignmentError("The drive took too long. Start again.")
            if now - told >= 5.0:
                told = now
                print(
                    "Enough. Stop driving."
                    if enough
                    else f"Driven {driven:.1f} of {al.MIN_DRIVE_M:g} m, turned "
                    f"{turned:.0f} of {al.MIN_TURN_DEG:g} degrees.",
                    flush=True,
                )

    print("Keep the robot still. This takes about half a minute.", flush=True)
    tasks = [asyncio.create_task(c()) for c in (lidar, camera, watch)]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        if tasks[2] not in done:
            raise al.AlignmentError("Lost the connection to the robot. Start again.")
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _check_data(drive: Drive) -> None:
    now = time.monotonic()
    if now - drive.last_image > NO_DATA_S:
        raise al.AlignmentError(
            "No images from the head camera. Start Teleop, wait until the 3D view "
            "shows the cameras, then try again."
        )
    if now - drive.last_pose > NO_DATA_S:
        raise al.AlignmentError(
            "No position from the lidar. Check that the lidar's map shows in the 3D "
            "view, then try again."
        )


def head_on_base(
    track: al.Track, frames: list[tuple[al.Features, np.ndarray]]
) -> np.ndarray:
    """The head camera on the base as the robot model has it, from the still
    moments at the start and the end."""
    from scipy.spatial.transform import Rotation

    def seen(some: list[tuple[al.Features, np.ndarray]]) -> np.ndarray:
        at = track.at(np.array([f.t for f, _pose in some]))
        poses = np.linalg.inv(at) @ np.array([pose for _f, pose in some])
        out = np.eye(4)
        out[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
        out[:3, 3] = np.median(poses[:, :3, 3], axis=0)
        return out

    first, last = frames[0][0].t, frames[-1][0].t
    start = seen([f for f in frames if f[0].t < first + STILL_S * 0.7])
    end = seen([f for f in frames if f[0].t > last - END_STILL_S * 0.7])
    turn = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).magnitude()
    if (
        np.linalg.norm(start[:3, 3] - end[:3, 3]) > _BODY_MOVED_M
        or math.degrees(turn) > _BODY_MOVED_DEG
    ):
        raise al.AlignmentError(
            "The head camera moved on the robot during the drive. Leave the lift "
            "and the head where they are, then try again."
        )
    return start


def motions(
    frames: list[al.Features],
    head: np.ndarray,
    pool: ThreadPoolExecutor,
    track: al.Track,
) -> list[al.Pair]:
    """How the base moved between pairs of frames, by the head camera."""
    t = np.array([f.t for f in frames])
    wanted = []
    for i in range(len(frames)):
        for apart in al.PAIR_S:
            j = int(np.searchsorted(t, t[i] + apart))
            if j < len(frames) and t[j] - t[i] < apart + 0.5:
                wanted.append((i, j))
    if not wanted:
        return []
    # A pair the base stood still in says nothing about the mounts.
    a = np.array([t[i] for i, _ in wanted])
    b = np.array([t[j] for _, j in wanted])
    moved = np.linalg.inv(track.at(a)) @ track.at(b)
    far = np.linalg.norm(moved[:, :3, 3], axis=1)
    turned = np.abs(np.arctan2(moved[:, 1, 0], moved[:, 0, 0]))
    wanted = [w for w, m in zip(wanted, far + turned > 0.05, strict=True) if m]
    if len(wanted) > MAX_PAIRS:
        some = np.linspace(0, len(wanted) - 1, MAX_PAIRS).astype(int)
        wanted = [wanted[i] for i in some]
    back = np.linalg.inv(head)
    seen = pool.map(lambda w: al.camera_motion(frames[w[0]], frames[w[1]]), wanted)
    return [
        al.Pair(float(t[i]), float(t[j]), head @ motion @ back)
        for (i, j), motion in zip(wanted, seen, strict=True)
        if motion is not None
    ]


def report(result: al.Result, before: tuple[float, float]) -> list[str]:
    x, y = (v * 1000 for v in result.body)
    ahead = "forward of" if x >= 0 else "behind"
    side = "left" if y >= 0 else "right"
    return [
        f"Lidar heading: {result.lidar_yaw:.2f} degrees "
        f"({result.turned:+.2f} from what was set).",
        f"Upper body on Jelly: {abs(x):.0f} mm {ahead} its place in the robot model "
        f"and {abs(y):.0f} mm to the {side} "
        f"(was set to {before[0] * 1000:+.0f}, {before[1] * 1000:+.0f} mm).",
        f"The two halves of the drive agree to {result.halves_deg:.2f} degrees and "
        f"{result.halves_m * 1000:.0f} mm ({result.fit.pairs} views, "
        f"{result.driven_m:.1f} m, {result.turned_deg:.0f} degrees).",
    ]


def _status(host: str, port: int, path: str) -> dict[str, Any]:
    import urllib.request

    try:
        with urllib.request.urlopen(
            f"https://{host}:{port}{path}", context=_ssl(), timeout=10
        ) as reply:
            doc = json.load(reply)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def run(
    args: argparse.Namespace,
    *,
    capture: Callable[..., Any] = _capture,
    serial: Callable[[], str | None] | None = None,
) -> None:
    from websockets.exceptions import WebSocketException

    from ...kinematics.calibrated import robot_serial

    if args.reset:
        al.path().unlink(missing_ok=True)
        print(
            "The upper body is back where the robot model has it. Stop Teleop and "
            "start it again to use it."
        )
        return
    robot = (serial or robot_serial)()
    if not robot and not args.dry_run:
        raise SystemExit(
            "The arm hub isn't connected, so the result can't be saved for this "
            "robot. Check its USB cable, then try again."
        )
    op = _status(args.host, args.port, "/api/op/status")
    session = op.get("session") or {}
    if not op:
        raise SystemExit(
            f"Can't reach the robot's server on {args.host}:{args.port}. Check that "
            "it is running, or give its port with --port."
        )
    if not op.get("running") or session.get("command") != "teleop":
        raise SystemExit("Teleop isn't running. Start it, then try again.")
    if (session.get("args") or {}).get("sim"):
        raise SystemExit(
            "Teleop is running in sim. Start it on the robot, then try again."
        )
    # What the running Teleop has, which can differ from the files.
    shift = _status(args.host, args.port, "/api/calibration/status").get(
        "body_on_jelly_m"
    )
    if shift is None:
        # The result adds to it: guessing zero would undo the last calibration.
        raise SystemExit(
            "The robot didn't say which calibration Teleop uses. Stop Teleop and "
            "start it again, then try again."
        )
    before = (float(shift[0]), float(shift[1]))
    drive = Drive()
    try:
        with ThreadPoolExecutor(4) as pool:
            asyncio.run(capture(args.host, args.port, drive, pool))
            print("Working out the result...", flush=True)
            frames = sorted((f.result() for f in drive.frames), key=lambda f: f[0].t)
            track = al.Track(drive.times, drive.poses)
            head = head_on_base(track, frames)
            pairs = motions([f for f, _pose in frames], head, pool, track)
        config = LidarConfig.load()
        result = al.measure(
            track, pairs, drive.mount or config.mount, before, head[:3, 3]
        )
    except al.AlignmentError as exc:
        raise SystemExit(f"Nothing was saved. {exc}") from None
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Nothing was saved.") from None
    except (OSError, WebSocketException) as exc:
        raise SystemExit(
            f"Nothing was saved. Lost the connection to the robot ({exc}). Start again."
        ) from None
    for line in report(result, before):
        print(line)
    wrong = al.problems(result)
    if wrong:
        raise SystemExit("Nothing was saved. " + " ".join(wrong))
    if args.dry_run:
        print("Nothing was saved (--dry-run).")
        return
    config.mount.yaw = round(result.lidar_yaw, 2)
    al.save(
        result,
        robot_serial=robot,
        measured_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    config.save()
    print(
        "Saved. Stop Teleop and start it again to use it. A map you haven't saved "
        "starts over then."
    )
    if abs(result.turned) > 0.3:
        print(
            "Maps saved before this were made with the lidar's old heading. Make "
            "them again if places on them are off."
        )
