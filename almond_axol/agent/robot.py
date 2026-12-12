"""What the robot agent can do: look through a camera, move an arm to a
point it picked in an image, grip, go to rest.

Each method blocks until the robot is done (run it off the event loop) and
returns a short dict the agent reads. A problem the agent should know about
raises :class:`AgentError` with a plain sentence. Driving to a waypoint
lives with the chat (:mod:`.chat`), since the map takes its requests on the
event loop.

**Seeing.** :meth:`RobotTools.look` takes a camera's newest live point cloud
from the 3D scene (``serve/scene_link.py``: the image and the depth it lines
up with, and where the camera was), and keeps it. A pixel the agent picks in
that image becomes a ray from where the camera was, which the scene's pick
turns into a surface point and its normal, as an operator's click on the 3D
view does. The gripper pose then comes from :mod:`.grasp`, the page's pick.

**Moving.** An arm move is planned as the page plans it (the scene kept
clear, the lift and base moving first when the arm can't reach from where
the robot stands: ``jog/reach.py``), refused when it ends short of the
target, and run to the end. :meth:`RobotTools.interrupt` stops what runs.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .grasp import Approach, closest_arm, grasp_from_hit

_logger = logging.getLogger(__name__)

# The images the agent sees are at most this wide (pixels).
LOOK_WIDTH = 1280
# How far back from the point the gripper lines up before going in (m).
STANDOFF_M = 0.10
# How far the gripper lifts after a pick, or backs off after a place (m).
LIFT_M = 0.10
# How far past the picked surface a pick reaches (m), so the fingers go
# round the object rather than stopping at its top.
PICK_DEPTH_M = 0.01
# Seconds a gripper takes to open or close.
GRIP_S = 1.2
# Longest one move may take (s), lift and base included.
MOVE_TIMEOUT_S = 120.0
# A plan must end this close to its target (m).
REACH_M = 0.01

NOT_RUNNING = "Teleop isn't running. Ask the operator to start Teleop."
STOPPED = "Stopped by the operator."


class AgentError(Exception):
    """A problem to tell the agent, in a sentence it can act on."""


@dataclass(frozen=True)
class Look:
    """A camera image the agent saw, and what places its pixels."""

    camera: str
    epoch: int
    K: tuple[float, float, float, float]
    T_scene_cam: np.ndarray
    grid: tuple[int, int]
    image: tuple[int, int]
    shown: tuple[int, int]
    depth: np.ndarray
    rgb: np.ndarray
    """The image as shown to the agent (``shown`` size), RGB."""


def _decode_jpeg(data: bytes) -> np.ndarray:
    import cv2  # noqa: PLC0415

    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise AgentError("The camera image couldn't be read. Look again.")
    return bgr[..., ::-1].copy()


def encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    import cv2  # noqa: PLC0415

    ok, data = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(rgb[..., ::-1]),
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise AgentError("The camera image couldn't be encoded.")
    return data.tobytes()


def mark(rgb: np.ndarray, x: float, y: float) -> np.ndarray:
    """A copy of ``rgb`` with a target ring at pixel ``(x, y)``."""
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    r = max(8, round(out.shape[1] / 80))
    c = (round(x), round(y))
    cv2.circle(out, c, r + 2, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(out, c, r, (255, 214, 0), 2, cv2.LINE_AA)
    cv2.circle(out, c, 2, (255, 214, 0), -1, cv2.LINE_AA)
    return out


def _cm(v: float) -> float:
    return round(float(v) * 100.0, 1)


class RobotTools:
    """The agent's robot actions (see the module docs).

    Args:
        session: Returns the running Teleop session (``jog.session``), or None.
        scene: The scene hub (``serve/scene_link.SceneHub``).
    """

    def __init__(
        self,
        session: Callable[[], Any],
        scene: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        move_timeout_s: float = MOVE_TIMEOUT_S,
        grip_s: float = GRIP_S,
    ) -> None:
        self._session_fn = session
        self._scene = scene
        self._clock = clock
        self._sleep = sleep
        self._move_timeout = move_timeout_s
        self._grip_s = grip_s
        self._looks: dict[str, Look] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # -- stopping --------------------------------------------------------------

    def interrupt(self) -> None:
        """Stop what runs now (the arm move, lift or base) and refuse more
        until :meth:`resume`."""
        self._stop.set()
        session = self._session_fn()
        if session is not None:
            try:
                session.cancel()
            except Exception:  # noqa: BLE001 - stopping must not fail
                _logger.exception("agent: stopping the move failed")

    def resume(self) -> None:
        self._stop.clear()

    def _check(self) -> None:
        if self._stop.is_set():
            raise AgentError(STOPPED)

    def _session(self) -> Any:
        session = self._session_fn()
        if session is None:
            raise AgentError(NOT_RUNNING)
        return session

    # -- what the robot knows ----------------------------------------------------

    def state(self) -> dict[str, Any]:
        """The arms, grippers, lift, base and cameras now."""
        session = self._session_fn()
        if session is None:
            return {"teleop": "not running", "problem": NOT_RUNNING}
        st = session.state()
        out: dict[str, Any] = {"teleop": "running", "ready": bool(st.get("ready"))}
        if st.get("solverError"):
            out["problem"] = st["solverError"]
        if st.get("hasArms"):
            tips = st.get("tips") or {}
            grip = st.get("grip") or [None, None]
            arms = {}
            for i, side in enumerate(("left", "right")):
                tip = tips.get(side) or {}
                pos = tip.get("position")
                arms[side] = {
                    "gripper_cm": None if pos is None else [_cm(v) for v in pos],
                    "gripper_opening": None
                    if grip[i] is None
                    else round(float(grip[i]), 2),
                }
            out["arms"] = arms
        else:
            out["arms"] = "not connected"
        lift = st.get("lift")
        if lift and lift.get("raised") is not None:
            out["lift_raised"] = round(float(lift["raised"]), 2)
        if st.get("execution"):
            out["moving"] = True
        reach = st.get("reach")
        if reach and reach.get("state") not in (None, "done", "stopped", "failed"):
            out["moving"] = True
        out["cameras"] = self.cameras()
        return out

    def cameras(self) -> list[str]:
        try:
            return list(self._scene.cloud_slots())
        except Exception:  # noqa: BLE001
            return []

    # -- seeing ------------------------------------------------------------------

    def look(self, camera: str) -> tuple[bytes, dict[str, Any]]:
        """``camera``'s newest image (JPEG, at most :data:`LOOK_WIDTH` wide)
        and its size. Keeps it, so a later pixel refers to this image."""
        from ..scene import clouds as live_clouds  # noqa: PLC0415

        msg = self._scene.latest_cloud(camera)
        if msg is None:
            have = self.cameras()
            if not have:
                raise AgentError(
                    "No camera image yet. Ask the operator to show the 3D scene "
                    "in the Teleop view, with the cameras on."
                )
            raise AgentError(f"No camera named {camera!r}. Cameras: {', '.join(have)}.")
        frame = live_clouds.decode_cloud(msg)
        rgb = _decode_jpeg(frame.jpeg)
        h, w = rgb.shape[:2]
        if w > LOOK_WIDTH:
            import cv2  # noqa: PLC0415

            nh = max(1, round(h * LOOK_WIDTH / w))
            rgb = cv2.resize(rgb, (LOOK_WIDTH, nh), interpolation=cv2.INTER_AREA)
        sh, sw = rgb.shape[:2]
        look = Look(
            camera=camera,
            epoch=frame.epoch,
            K=frame.K,
            T_scene_cam=np.asarray(frame.T_scene_cam, np.float64),
            grid=(frame.depth.shape[1], frame.depth.shape[0]),
            image=frame.image_size,
            shown=(sw, sh),
            depth=frame.depth,
            rgb=rgb,
        )
        with self._lock:
            self._looks[camera] = look
        return encode_jpeg(rgb), {"camera": camera, "width": sw, "height": sh}

    def last_look(self, camera: str) -> Look:
        with self._lock:
            look = self._looks.get(camera)
        if look is None:
            raise AgentError(f"Look through the {camera} camera first.")
        return look

    def marked(self, camera: str, x: float, y: float) -> bytes:
        """The last image from ``camera`` with pixel ``(x, y)`` marked (JPEG)."""
        return encode_jpeg(mark(self.last_look(camera).rgb, x, y))

    def ray(self, look: Look, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        """The scene-frame ray through pixel ``(x, y)`` of the shown image."""
        sw, sh = look.shown
        if not (0 <= x < sw and 0 <= y < sh):
            raise AgentError(f"({x:g}, {y:g}) is outside the {sw} x {sh} image.")
        iw, ih = look.image
        gw, gh = look.grid
        u = (x + 0.5) * iw / sw - 0.5
        v = (y + 0.5) * ih / sh - 0.5
        gx = (u + 0.5) * gw / iw - 0.5
        gy = (v + 0.5) * gh / ih - 0.5
        fx, fy, cx, cy = look.K
        d_cam = np.array([(gx - cx) / fx, (gy - cy) / fy, 1.0])
        R = look.T_scene_cam[:3, :3]
        return look.T_scene_cam[:3, 3].copy(), R @ d_cam

    def locate(
        self, camera: str, x: float, y: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The scene point and surface normal at pixel ``(x, y)`` of the last
        image from ``camera``, and ``T_torso_scene`` now."""
        look = self.last_look(camera)
        epoch = getattr(self._scene, "epoch", look.epoch)
        if epoch != look.epoch:
            raise AgentError("The 3D scene started over. Look again.")
        origin, direction = self.ray(look, x, y)
        reply = self._scene.pick(origin, direction)
        T = np.eye(4)
        T[:3, :4] = np.asarray(reply["T_torso_scene"], np.float64).reshape(3, 4)
        hit = reply.get("hit")
        if hit is not None:
            return np.asarray(hit["point"]), np.asarray(hit["normal"]), T
        # No surface in the fused scene there: the image's own depth.
        point = self._depth_point(look, origin, direction, x, y)
        if point is None:
            raise AgentError(
                f"Nothing is seen at ({x:g}, {y:g}): no depth there. "
                "Pick a point on a surface, or look again."
            )
        normal = -direction / np.linalg.norm(direction)
        return point, normal, T

    @staticmethod
    def _depth_point(
        look: Look, origin: np.ndarray, direction: np.ndarray, x: float, y: float
    ) -> np.ndarray | None:
        sw, sh = look.shown
        gw, gh = look.grid
        col = min(gw - 1, max(0, int(x * gw / sw)))
        row = min(gh - 1, max(0, int(y * gh / sh)))
        r = max(1, gw // 200)
        patch = look.depth[max(0, row - r) : row + r + 1, max(0, col - r) : col + r + 1]
        good = patch[np.isfinite(patch) & (patch > 0)]
        if good.size == 0:
            return None
        z = float(np.median(good))
        return origin + direction * z

    # -- moving ------------------------------------------------------------------

    def _tip(self, session: Any, arm: str) -> tuple[list[float], list[float]]:
        refresh = getattr(getattr(session, "controller", None), "refresh_tips", None)
        if refresh is not None:
            refresh()
        tip = (session.state().get("tips") or {}).get(arm)
        if not tip:
            raise AgentError("The arms are still starting. Try again in a moment.")
        return list(tip["position"]), list(tip["quaternion"])

    def move_to(
        self,
        arm: str,
        position: list[float],
        quaternion: list[float],
        *,
        grip: float | None = None,
        reach: bool = True,
    ) -> dict[str, Any]:
        """Plan ``arm``'s gripper to a torso-frame pose and run the move to
        the end. ``reach`` lets the lift and base move first."""
        from ..jog.session import JogError  # noqa: PLC0415
        from ..serve.reach_link import (  # noqa: PLC0415
            falls_short,
            plan_reach,
            start_reach,
        )

        self._check()
        session = self._session()
        obstacles = self._obstacles()
        grips = None if grip is None else {arm: float(grip)}
        try:
            plan = session.plan_arms(
                {arm: (position, quaternion)}, grips, obstacles=obstacles
            )
            reached = plan
            if reach and falls_short(plan):
                further = plan_reach(
                    session, self._scene, arm, position, quaternion, grips, obstacles
                )
                if further is not None:
                    reached = further
            result = (reached.get("arms") or {}).get(arm, reached)
            if (
                result.get("blocked")
                or not result.get("reachable", True)
                or float(result.get("positionError", 0.0)) > REACH_M
            ):
                raise AgentError(_short_message(result))
            self._check()
            started = start_reach(session, self._scene, int(reached["id"]))
            if started is None:
                session.execute(int(reached["id"]))
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        moved = self._wait(session, int(reached["id"]), reach=started is not None)
        out: dict[str, Any] = {"arm": arm, "done": True}
        info = reached.get("reach")
        if info:
            out["lift_moved_to"] = round(float(info.get("lift", 0.0)), 2)
            base = info.get("base") or [0.0, 0.0]
            out["base_moved_cm"] = [_cm(base[0]), _cm(base[1])]
        out.update(moved)
        return out

    def _obstacles(self) -> Any:
        try:
            return self._scene.obstacles()
        except Exception:  # noqa: BLE001 - plan without the scene
            _logger.exception("agent: reading the scene for planning failed")
            return None

    def _wait(self, session: Any, plan_id: int, *, reach: bool) -> dict[str, Any]:
        end = self._clock() + self._move_timeout
        while True:
            if self._stop.is_set():
                session.cancel()
                raise AgentError(STOPPED)
            st = session.state()
            if reach:
                job = st.get("reach") or {}
                state = job.get("state")
                if state == "done":
                    return {}
                if state in ("stopped", "failed"):
                    raise AgentError(job.get("message") or "The move stopped.")
            else:
                last = st.get("lastExecution")
                if last is not None and last.get("id") == plan_id:
                    if last.get("status") != "done":
                        raise AgentError("The move stopped before the end.")
                    return {}
            if self._clock() > end:
                session.cancel()
                raise AgentError("The move took too long and was stopped.")
            self._sleep(0.05)

    def grip(self, arm: str, opening: float) -> dict[str, Any]:
        """Open (1) or close (0) ``arm``'s gripper, and wait for it."""
        from ..jog.session import JogError  # noqa: PLC0415

        self._check()
        session = self._session()
        try:
            session.set_grip(arm, max(0.0, min(1.0, float(opening))))
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        end = self._clock() + self._grip_s
        while self._clock() < end:
            self._check()
            self._sleep(0.05)
        grip = session.state().get("grip") or [None, None]
        now = grip[0 if arm == "left" else 1]
        return {"arm": arm, "opening": None if now is None else round(float(now), 2)}

    def rest(self) -> dict[str, Any]:
        """Both arms to the rest pose, round the scene."""
        from ..jog.session import JogError  # noqa: PLC0415

        self._check()
        session = self._session()
        try:
            move = session.go_to_rest(obstacles=self._obstacles())
        except JogError as exc:
            raise AgentError(str(exc)) from exc
        if move.get("id") is None:
            return {"done": True, "note": "The arms were already at rest."}
        self._wait(session, int(move["id"]), reach=False)
        out: dict[str, Any] = {"done": True}
        if move.get("reached") is False:
            out["note"] = (
                "The scene blocked the way, so the arms stopped short of rest."
            )
        return out

    def move_by(self, arm: str, dx: float, dy: float, dz: float) -> dict[str, Any]:
        """Move ``arm``'s gripper by (dx, dy, dz) m in the torso frame
        (+x forward, +y left, +z up), keeping its orientation."""
        session = self._session()
        position, quaternion = self._tip(session, arm)
        target = [position[0] + dx, position[1] + dy, position[2] + dz]
        return self.move_to(arm, target, quaternion, reach=False)

    # -- picking and placing -------------------------------------------------------

    def _grasp(
        self,
        camera: str,
        x: float,
        y: float,
        arm: str | None,
        approach: Approach,
        angle_deg: float | None,
        depth: float,
    ) -> tuple[str, Any]:
        session = self._session()
        point, normal, T = self.locate(camera, x, y)
        side = arm if arm in ("left", "right") else closest_arm(point, T)
        _, quaternion = self._tip(session, side)
        grasp = grasp_from_hit(
            point,
            normal,
            quaternion,
            T,
            approach=approach,
            standoff=STANDOFF_M,
            depth=depth,
            angle=None if angle_deg is None else math.radians(angle_deg),
        )
        return side, grasp

    def reach_point(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
        angle_deg: float | None = None,
    ) -> dict[str, Any]:
        """Line ``arm``'s gripper up :data:`STANDOFF_M` back from pixel
        ``(x, y)``, gripper open, ready to go in."""
        side, grasp = self._grasp(camera, x, y, arm, approach, angle_deg, 0.0)
        out = self.move_to(side, *grasp.approach, grip=1.0)
        out["point_cm"] = [_cm(v) for v in grasp.point]
        return out

    def pick(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str | None = None,
        approach: Approach = "above",
        angle_deg: float | None = None,
    ) -> dict[str, Any]:
        """Pick what is at pixel ``(x, y)``: open, line up, go in, close and
        lift it :data:`LIFT_M`."""
        side, grasp = self._grasp(camera, x, y, arm, approach, angle_deg, PICK_DEPTH_M)
        steps: list[str] = []
        first = self.move_to(side, *grasp.approach, grip=1.0)
        steps.append("lined up above it, gripper open")
        self.move_to(side, *grasp.grasp, reach=False)
        steps.append("went in")
        closed = self.grip(side, 0.0)
        steps.append("closed the gripper")
        lift = [
            grasp.grasp[0][0],
            grasp.grasp[0][1],
            grasp.grasp[0][2] + LIFT_M,
        ]
        try:
            self.move_to(side, lift, grasp.grasp[1], reach=False)
            steps.append(f"lifted it {round(LIFT_M * 100)} cm")
        except AgentError as exc:
            steps.append(f"couldn't lift it: {exc}")
        out = {
            "arm": side,
            "steps": steps,
            "gripper_opening": closed["opening"],
            "point_cm": [_cm(v) for v in grasp.point],
            "check": "Look again to see whether the gripper holds the object.",
        }
        for key in ("lift_moved_to", "base_moved_cm"):
            if key in first:
                out[key] = first[key]
        return out

    def place(
        self,
        camera: str,
        x: float,
        y: float,
        *,
        arm: str,
        height_cm: float = 2.0,
    ) -> dict[str, Any]:
        """Put down what ``arm`` holds on the surface at pixel ``(x, y)``:
        come in from above, stop ``height_cm`` over the surface, open, back
        off :data:`LIFT_M`."""
        session = self._session()
        point, _normal, T = self.locate(camera, x, y)
        _, quaternion = self._tip(session, arm)
        # From above, `height_cm` over the surface: both poses go up by it.
        up_by = max(0.0, float(height_cm)) / 100.0
        grasp = grasp_from_hit(
            point,
            np.array([0.0, 0.0, 1.0]),
            quaternion,
            T,
            approach="above",
            standoff=STANDOFF_M,
        )
        above = [
            grasp.approach[0][0],
            grasp.approach[0][1],
            grasp.approach[0][2] + up_by,
        ]
        at = [grasp.grasp[0][0], grasp.grasp[0][1], grasp.grasp[0][2] + up_by]
        grasp = type(grasp)(
            grasp=(at, grasp.grasp[1]),
            approach=(above, grasp.approach[1]),
            point=grasp.point,
            axis=grasp.axis,
        )
        steps: list[str] = []
        first = self.move_to(arm, *grasp.approach)
        steps.append("lined up above the spot")
        self.move_to(arm, *grasp.grasp, reach=False)
        steps.append("went down")
        self.grip(arm, 1.0)
        steps.append("opened the gripper")
        up = [grasp.grasp[0][0], grasp.grasp[0][1], grasp.grasp[0][2] + LIFT_M]
        try:
            self.move_to(arm, up, grasp.grasp[1], reach=False)
            steps.append(f"backed off {round(LIFT_M * 100)} cm")
        except AgentError as exc:
            steps.append(f"couldn't back off: {exc}")
        out: dict[str, Any] = {"arm": arm, "steps": steps}
        for key in ("lift_moved_to", "base_moved_cm"):
            if key in first:
                out[key] = first[key]
        return out


def _short_message(result: dict[str, Any]) -> str:
    error = result.get("positionError")
    far = "" if error is None else f" It gets within {_cm(error)} cm."
    if result.get("blocked"):
        return "Something in the scene is in the way of that move." + far
    return "The arm can't reach that, even moving the lift and base." + far
