"""An arm that stops where friction leaves it, for the taught stations' tests.

The real controller, planner and tools drive it; only the joints are made up.
Each joint hangs on its command like a spring and stops anywhere within its
friction band, so it ends on the side it came from, as the recordings
:mod:`almond_axol.agent.repeat` quotes show. Its encoder reads in steps, its
zero is a little off the model's, it sags, and some play is past the encoder.

Time is the tests' own: :meth:`FrictionArm.sleep` runs the control loop, so a
move of seconds takes milliseconds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from almond_axol.agent import repeat

RATE = 60.0


class _Backend:
    mode = "sim"
    has_arms = True
    has_lift = True
    has_base = True

    def lift_state(self) -> dict[str, Any]:
        return {"raised": 0.6, "velocity": 0.0, "moving": False}

    def base_state(self) -> None:
        return None

    def base_speed(self) -> None:
        return None


class FrictionArm:
    """The session the tools get, its clock, and what is really there."""

    def __init__(self, planner: Any, seed: int = 0, *, friction: float = 1.0) -> None:
        from almond_axol.jog.controller import JogController

        self.rng = np.random.default_rng(seed)
        self.planner = planner
        self.controller = JogController(_Backend(), lambda: planner, rate=RATE)
        self.controller.start_planner()
        assert self.controller._planner_ready.wait(30.0)  # noqa: SLF001
        self.now = 0.0
        self.friction = friction
        self.band = np.radians(np.tile(repeat.BAND_DEG, 2)) / 2.0 * friction
        self.same = np.radians(np.tile(repeat.SAME_WAY_DEG, 2)) * friction
        # Off the model: the zeros (a calibrated robot's remainder), how far
        # each joint hangs under its command, and play past the encoder.
        self.zero = np.radians(self.rng.normal(0.0, 0.1, 14))
        self.sag = np.radians(self.rng.normal(0.0, 0.25, 14))
        self.play = math.radians(0.012) * friction
        self._stop_noise = np.zeros(14)
        self._play = np.zeros(14)
        self._moving = np.zeros(14)
        self._still = np.zeros(14)
        self.touch: Any = None
        self.q = np.zeros(14)
        from almond_axol.jog.backends import rest_q

        rest = rest_q().astype(np.float64)
        self.controller.seed_arms(np.append(rest[:7], 1.0), np.append(rest[7:], 1.0))
        self.q = rest.copy()
        self.grips = [1.0, 1.0]

    # -- time --------------------------------------------------------------------

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * RATE))):
            self._tick()

    def _tick(self) -> None:
        self.now += 1.0 / RATE
        before = np.asarray(self.controller.current_q(), np.float64)
        self.controller.step_arms(None, 1.0 / RATE)
        sent = np.asarray(self.controller.current_q(), np.float64)
        spring = sent + self.sag * np.cos(sent - self.q)
        loose = np.where(self._moving != 0.0, 1.0, 1.25)  # it sticks harder at rest
        gap = spring - self.q
        slides = np.abs(gap) > self.band * loose
        side = np.sign(gap)
        self.q = np.where(slides, spring - side * self.band, self.q)
        self._still = np.where(slides, 0.0, self._still + 1.0)
        begins = slides & (self._moving == 0.0)
        ends = (self._moving != 0.0) & (self._still > 6)
        self._moving = np.where(slides, side, np.where(ends, 0.0, self._moving))
        # Where exactly it stops differs each time.
        if np.any(ends):
            change = self.rng.normal(0.0, 1.0, 14)
            self.q = np.where(ends, self.q + change * self.same, self.q)
            self._play = np.where(ends, self.rng.normal(0.0, self.play, 14), self._play)
        del before, begins

    # -- what is read and what is so -----------------------------------------------

    def measured_arms(self) -> np.ndarray:
        step = math.radians(repeat.JOINT_LSB_DEG)
        return np.round(self.q / step) * step

    def true_q(self) -> np.ndarray:
        return self.q + self.zero + self._play

    def true_tip(self, arm: str = "right") -> np.ndarray:
        """Where the gripper really is (4x4, torso frame)."""
        own = repeat.span(arm)
        return repeat.pose(
            *self.planner.kinematics.frames(self.true_q()[own], arm).tip
        )  # fmt: skip

    def contact_torques(self) -> Any:
        return None if self.touch is None else self.touch(self)

    # -- the session --------------------------------------------------------------

    def measured_grip(self) -> tuple[float, float]:
        return self.grips[0], self.grips[1]

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        self.grips[0 if arm == "left" else 1] = float(opening)
        return self.controller.set_grip(arm, opening)

    def lift_raised(self) -> float:
        return 0.6

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)


class Hub:
    """The scene without anything in it."""

    epoch = 1

    def torso_from_scene(self) -> np.ndarray:
        return np.eye(4)

    def obstacles(self, **_kw: Any) -> None:
        return None

    def cloud_slots(self) -> list[str]:
        return []

    def latest_cloud(self, _slot: str) -> None:
        return None


def tools_for(arm: FrictionArm, hub: Any = None) -> Any:
    from almond_axol.agent.robot import RobotTools

    return RobotTools(
        lambda: arm, hub or Hub(), clock=arm.clock, sleep=arm.sleep, grip_s=0.0
    )


# -- what the wrist camera sees ---------------------------------------------------------

GRID = (400, 640)
K_GRID = np.array([318.0, 318.0, 319.5, 199.5])
# A soldering fixture in its own frame (m): a plate, a wall along its back, a
# stop block, and six connectors in a row. Boxes as centre, size, grey.
FIXTURE = (
    ((0.0, 0.0, -0.005), (0.20, 0.14, 0.010), 150),
    ((-0.085, 0.0, 0.015), (0.015, 0.14, 0.030), 105),
    ((0.045, 0.050, 0.010), (0.030, 0.030, 0.020), 190),
    *(((0.010, -0.045 + 0.018 * i, 0.006), (0.012, 0.009, 0.012), 60) for i in range(6)),
)  # fmt: skip
PLATE = (((0.0, 0.0, -0.005), (0.6, 0.6, 0.010), 150),)


class Camera(Hub):
    """One arm's wrist camera over a fixture, with the depth's errors as a
    robot's camera has them: smooth over patches, the same from one frame to the
    next, anew from another place."""

    def __init__(
        self,
        arm: FrictionArm,
        fixture: np.ndarray,
        *,
        boxes: Any = FIXTURE,
        side: str = "right",
        marker: tuple[int, float, float, float] | None = None,
        print_on_it: bool = False,
        seed: int = 0,
    ) -> None:
        from almond_axol.agent import locate
        from almond_axol.constants import urdf_path

        kin = arm.planner.kinematics
        path = urdf_path(
            kin.robot_model, gripper=kin.gripper, jelly=kin.jelly,
            wrist_camera=kin.wrist_camera,
        )  # fmt: skip
        self.arm, self.side, self.boxes = arm, side, boxes
        self.fixture = np.asarray(fixture, np.float64)
        self.mount = locate._mounts(str(path), side)[0]  # noqa: SLF001
        self.rng = np.random.default_rng(seed)
        # The camera's real place on the gripper is a little off the model's.
        turn = np.radians(self.rng.normal(0.0, 0.15, 3))
        from almond_axol.kinematics.arm_ik import exp_rotation

        self.real = self.mount @ repeat.pose(
            self.rng.normal(0.0, 0.001, 3), exp_rotation(turn)
        )
        self.marker = None
        if marker is not None:
            import cv2

            number, size, x, y = marker
            book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            self.marker = (cv2.aruco.generateImageMarker(book, number, 240), size, x, y)
        grain = self.rng.normal(0.0, 1.0, (90, 90))
        self.print = np.kron(np.sign(grain), np.ones((3, 3))) * (
            28 if print_on_it else 0
        )
        self.tool: tuple[np.ndarray, np.ndarray, float] | None = None
        """A held stick: its ends in the tip frame and its radius."""
        self._seq = 0
        self._last: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def cloud_slots(self) -> list[str]:
        return [f"{self.side}_arm"]

    def _rays(self, T: np.ndarray, scale: int) -> tuple[np.ndarray, np.ndarray]:
        """Depth and grey from the camera pose ``T`` (torso), ``scale`` times
        finer than the depth's grid."""
        h, w = GRID[0] * scale, GRID[1] * scale
        fx, fy, cx, cy = K_GRID * scale
        cx, cy = cx + (scale - 1) / 2.0, cy + (scale - 1) / 2.0
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)
        local = np.linalg.inv(self.fixture) @ T
        d = rays.reshape(-1, 3) @ local[:3, :3].T.astype(np.float32)
        o = local[:3, 3].astype(np.float32)
        best = np.full(len(d), np.inf, np.float32)
        grey = np.full(len(d), 35.0, np.float32)
        light = np.array([0.25, 0.35, 0.9])
        with np.errstate(all="ignore"):
            for centre, size, tone in self.boxes:
                a = (np.asarray(centre) - np.asarray(size) / 2 - o) / d
                b = (np.asarray(centre) + np.asarray(size) / 2 - o) / d
                near = np.minimum(a, b)
                t = near.max(1)
                hit = (t < np.maximum(a, b).min(1)) & (t > 0.02) & (t < best)
                axis = near[hit].argmax(1)
                shade = np.array([0.55, 0.7, 1.0])[axis] * tone
                at = o + d[hit] * t[hit, None]
                ink = self.print[
                    ((at[:, 0] + 0.5) / 0.004).astype(int) % 270,
                    ((at[:, 1] + 0.5) / 0.004).astype(int) % 270,
                ]
                value = shade + ink * (axis == 2)
                if self.marker is not None:
                    image, side, mx, my = self.marker
                    x = (at[:, 0] - mx) / side + 0.5
                    y = 0.5 - (at[:, 1] - my) / side
                    flat = (axis == 2) & (np.abs(at[:, 2]) < 1e-4)
                    white = flat & (np.abs(x - 0.5) < 0.7) & (np.abs(y - 0.5) < 0.7)
                    value = np.where(white, 235.0, value)
                    on = flat & (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
                    n = image.shape[0]
                    value[on] = image[(y[on] * n).astype(int), (x[on] * n).astype(int)] * 0.85 + 15  # fmt: skip
                best[hit], grey[hit] = t[hit], value
        del light
        if self.tool is not None:
            self._stick(T, rays.reshape(-1, 3), best, grey)
        depth = np.where(np.isfinite(best), best, 0.0)
        return depth.reshape(h, w), grey.reshape(h, w)

    def _stick(
        self, T: np.ndarray, rays: np.ndarray, best: np.ndarray, grey: np.ndarray
    ) -> None:
        assert self.tool is not None
        a, b, radius = self.tool
        M = np.linalg.inv(self.real)
        pa, pb = (M[:3, :3] @ p + M[:3, 3] for p in (a, b))
        # Closest of each ray to the stick's axis.
        axis = pb - pa
        n = np.cross(rays, axis)
        gap = np.abs((n @ pa)) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
        dd, da, aa = (rays**2).sum(1), rays @ axis, axis @ axis
        s = np.clip((dd * (-(axis @ pa)) + da * (rays @ pa)) / np.maximum(dd * aa - da**2, 1e-12), 0, 1)  # fmt: skip
        at = pa + s[:, None] * axis
        z = at[:, 2] - radius
        side = np.linalg.norm(np.cross(rays, at), axis=1) / np.sqrt(dd)
        hit = (gap < radius) & (side < radius) & (z < best) & (z > 0.02)
        best[hit] = z[hit]
        band = (s[hit] * 9).astype(int) % 2
        grey[hit] = 90 + 110 * band + 40 * (gap[hit] / radius)

    def latest_cloud(self, slot: str) -> bytes | None:
        import cv2

        from almond_axol.scene import clouds

        if slot != f"{self.side}_arm":
            return None
        T = self.arm.true_tip(self.side) @ self.real
        if self._last is None or np.abs(self._last[0] - T).max() > 2e-4:
            depth, _ = self._rays(T, 1)
            _, grey = self._rays(T, 2)
            rough = self.rng.normal(0.0, 1.0, (GRID[0] // 10 + 2, GRID[1] // 10 + 2))
            rough = cv2.resize(rough, GRID[::-1], interpolation=cv2.INTER_CUBIC)
            rough *= 0.0005 * (depth / 0.17) ** 2
            # Smeared edges: between the near and the far side.
            soft = cv2.blur(depth.astype(np.float32), (3, 3))
            depth = np.where(depth > 0, soft + rough, 0.0)
            grey = grey + self.rng.normal(0.0, 1.5, grey.shape)
            grey = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 0.7)
            image = np.clip(grey, 0, 255).astype(np.uint8)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            assert ok
            self._last = (T.copy(), depth, image, jpeg)
        self._seq += 1
        depth = self._last[1]
        seen = depth + (depth > 0) * self.rng.normal(0.0, 0.00006, depth.shape)
        # As the robot places it: by its measured joints and the model.
        own = repeat.span(self.side)
        T_seen = repeat.tip_of(self.arm, self.side, self.arm.measured_arms()[own])
        return clouds.encode_cloud(
            1, self._seq, self.arm.now, slot, tuple(K_GRID), T_seen @ self.mount,
            seen.astype(np.float32), self._last[3].tobytes(), (1280, 800),
        )  # fmt: skip
