"""Following the chosen object in the overhead depth (agent/track.py): a
part that nobody touched is still there after a long think and a lift move,
and one that moved or was taken still shows as moved or gone."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from almond_axol.agent import track
from almond_axol.agent.track import GONE_FRAMES, ObjectTrack
from almond_axol.scene import clouds as live_clouds

W, H = 320, 200
K = (300.0, 300.0, 159.5, 99.5)
TABLE_Z = 0.30
# A part 2 cm square and 1.5 cm tall: about what the agent picks off a desk.
PART = 0.02
TALL = 0.015
UP = np.array([0.0, 0.0, 1.0])


def _down(at: tuple[float, float], height: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = (at[0], at[1], height)
    return T


class Desk:
    """The scene hub's part the tracker uses: the overhead camera 60 cm
    above a table with one part on it. ``said`` is where the scene says the
    camera is (its estimate, which drifts a little on the robot); ``part``
    is where the part really is, or None when it was taken."""

    epoch = 1

    def __init__(self) -> None:
        self.camera = _down((0.5, 0.2), TABLE_Z + 0.6)
        self.said = self.camera.copy()
        self.part: np.ndarray | None = np.array([0.5, 0.2])
        self.torso = np.eye(4)
        self._seq = 0

    def depth(self) -> np.ndarray:
        gx = (np.arange(W) - K[2]) / K[0]
        gy = (np.arange(H) - K[3]) / K[1]
        dx, dy = np.meshgrid(gx, gy)
        cam = self.camera[:3, 3]
        depth = np.full((H, W), cam[2] - TABLE_Z, np.float32)
        if self.part is not None:
            z_top = cam[2] - (TABLE_Z + TALL)
            x, y = cam[0] + dx * z_top, cam[1] - dy * z_top
            on = (np.abs(x - self.part[0]) <= PART / 2) & (
                np.abs(y - self.part[1]) <= PART / 2
            )
            depth = np.where(on, np.float32(z_top), depth)
        return depth

    def torso_from_scene(self) -> np.ndarray:
        return self.torso.copy()

    def latest_cloud(self, slot: str) -> bytes:
        self._seq += 1
        ok, jpeg = cv2.imencode(".jpg", np.full((H * 2, W * 2, 3), 120, np.uint8))
        assert ok
        return live_clouds.encode_cloud(
            self.epoch, self._seq, 0.0, slot, K, self.said, self.depth(),
            jpeg.tobytes(), (W * 2, H * 2),
        )  # fmt: skip

    def look(self) -> SimpleNamespace:
        return SimpleNamespace(
            camera="overhead", K=K, T_scene_cam=self.said.copy(),
            depth=self.depth(), grid=(W, H),
        )  # fmt: skip

    def track(self) -> ObjectTrack:
        top = np.array([0.5, 0.2, TABLE_Z + TALL])
        made = ObjectTrack.from_look(
            self, self.look(), top, UP, PART, TALL, self.torso_from_scene()
        )
        assert made is not None
        return made


def _samples(desk: Desk, following: ObjectTrack, n: int) -> list:
    return [following.sample() for _ in range(n)]


def test_a_part_nobody_touched_is_still_there() -> None:
    desk = Desk()
    following = desk.track()
    for kind, shift in _samples(desk, following, 3):
        assert kind == "seen" and np.linalg.norm(shift) < 0.003


def test_the_camera_placed_a_little_lower_or_higher_is_not_the_part_gone() -> None:
    """Between the agent's look and its move the lift moved and came back,
    and the scene now has the camera 1.5 cm lower (the lift's reading, the
    floor fit). The table and the part read 1.5 cm lower with it: as far as
    the part is tall."""
    for drift in (-0.015, 0.015, -0.03):
        desk = Desk()
        following = desk.track()
        desk.said[2, 3] += drift
        seen = _samples(desk, following, 4)
        assert all(s is not None and s[0] == "seen" for s in seen), (drift, seen)
        assert all(np.linalg.norm(s[1]) < 0.004 for s in seen)


def test_without_finding_the_surface_again_that_drift_loses_the_part(
    monkeypatch,  # noqa: ANN001
) -> None:
    # What the tracker did: the part's points are taken from a fixed height.
    monkeypatch.setattr(track, "surface_drift", lambda h, surface_m: 0.0)
    desk = Desk()
    following = desk.track()
    desk.said[2, 3] -= 0.015
    seen = _samples(desk, following, GONE_FRAMES)
    assert seen[-1] == ("gone", None)


def test_a_part_that_moved_across_the_table_shows_as_moved() -> None:
    desk = Desk()
    following = desk.track()
    desk.said[2, 3] -= 0.015
    desk.part = desk.part + (0.02, 0.0)
    kind, shift = following.sample()
    assert kind == "seen"
    np.testing.assert_allclose(shift, [0.02, 0.0, 0.0], atol=0.004)


def test_a_part_that_was_taken_is_gone_after_a_few_frames() -> None:
    desk = Desk()
    following = desk.track()
    desk.part = None
    seen = _samples(desk, following, GONE_FRAMES + 1)
    assert seen[: GONE_FRAMES - 1] == [None] * (GONE_FRAMES - 1)
    assert seen[GONE_FRAMES - 1 :] == [("gone", None)] * 2
    # Put back, it is seen again and the count starts over.
    desk.part = np.array([0.5, 0.2])
    assert following.sample()[0] == "seen"
    desk.part = None
    assert following.sample() is None


def test_frames_taken_while_the_lift_moves_say_nothing() -> None:
    desk = Desk()
    following = desk.track()
    assert following.sample()[0] == "seen"
    # The lift rises: the torso moves in the scene from frame to frame, and
    # each cloud's camera pose is a little behind it.
    for _ in range(5):
        desk.torso[2, 3] -= 0.01
        desk.said[2, 3] -= 0.02
        assert following.sample() is None
    # It stops: the next frame is compared again.
    desk.said = desk.camera.copy()
    assert following.sample()[0] == "seen"


def test_the_surface_is_the_table_not_a_wide_flat_things_top() -> None:
    rng = np.random.default_rng(0)
    table = rng.normal(-0.02, 0.001, 300)
    tray = rng.normal(0.0, 0.001, 900)
    # The table was 2 cm under the chosen top, and still is.
    assert abs(track.surface_drift(np.r_[table, tray], 0.02)) < 0.003
    # The whole view 1.5 cm lower.
    drift = track.surface_drift(np.r_[table, tray] - 0.015, 0.02)
    assert abs(drift + 0.015) < 0.003
    # Too few points to tell: no correction.
    assert track.surface_drift(table[:10], 0.02) == 0.0
