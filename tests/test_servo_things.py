"""Listing what a frame shows (servo/things.py) and the tracker process that
does it: in the simulator's world, and for four wrist views of a run on the
robot where picks had stopped because the item "wasn't there"
(``data/agent_wrist/cases.json``: the camera's pose, where each item was
kept, and what SAM 2.1 tiny found there; no images). No model runs. A
stand-in answers phrases the way SAM 3 did on a Thor with the real weights.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent.match import Kept, match
from almond_axol.servo import runner as servo_runner
from almond_axol.servo.runner import ServoRunner
from almond_axol.servo.segmenter import ColourSegmenter
from almond_axol.servo.things import (
    Thing,
    ThingsRequest,
    find_things,
    look_distance,
    look_of,
)
from almond_axol.servo.tracker import Tracker
from almond_axol.servo.types import FramePacket, Prompt, Segmentation, ServoFrame

CASES = json.loads(
    (Path(__file__).parent / "data" / "agent_wrist" / "cases.json").read_text()
)
# The image as the scene sends it, and its depth grid.
IMAGE, GRID = (1280, 800), (640, 400)
# SAM 3 on a Thor, its GPU otherwise idle (ms): the image encoder, and each
# phrase asked of an encoded image.
ENCODE_MS, PHRASE_MS = 187.0, 42.0
PHRASES = {
    "screw": ("screw", "small metal screw", "small object"),
    "resistor": ("resistor", "black metal part", "small object"),
}


def _is_screw(thing: dict[str, Any]) -> bool:
    return thing["length_m"] < 0.025 and -0.9 < thing["look"][0] < -0.2


def _is_resistor(thing: dict[str, Any]) -> bool:
    return thing["length_m"] > 0.045 and thing["look"][0] < -0.8


class _MeasuredSam3:
    """Phrases as SAM 3 answered them on recorded wrist images: "screw"
    finds the screws (0.7 to 0.9) and, under 0.5, a resistor's mounting hole
    and lead. "resistor" finds nothing. "black metal part" finds the
    resistors (0.86 to 0.91) and also the gripper's fingers (0.4 to 0.8).
    "small object" finds both (0.5 to 0.92)."""

    name = "sam3"
    knows_words = True

    def __init__(self, case: dict[str, Any]) -> None:
        screws = [_outline(case, t) for t in case["things"] if _is_screw(t)]
        parts = [_outline(case, t) for t in case["things"] if _is_resistor(t)]
        # A hole near one end, and a lead at the other.
        holes = [0.14 * (p - p.mean(0)) + 0.7 * p[:2].mean(0) + 0.3 * p.mean(0)
                 for p in parts]  # fmt: skip
        leads = [0.2 * (p - p.mean(0)) + 0.7 * p[2:].mean(0) + 0.3 * p.mean(0)
                 for p in parts]  # fmt: skip
        fingers = [
            np.array([[x, 500], [x + 80, 500], [x + 80, 790], [x, 790]], float)
            for x in (560, 790)
        ]
        self.drawn = screws + parts
        self.finds = {
            "screw": [(b, 0.8) for b in screws]
            + [(b, 0.41) for b in holes]
            + [(b, 0.48) for b in leads],
            "black metal part": [(b, 0.88) for b in parts]
            + [(b, 0.6) for b in fingers],
            "small object": [(b, 0.7) for b in screws + parts],
        }
        self.phrases: list[str] = []
        self.encoded = 0
        self._rgb: np.ndarray | None = None

    def _encode(self, rgb: np.ndarray) -> None:
        if self._rgb is None or not np.array_equal(self._rgb, rgb):
            self._rgb = rgb.copy()
            self.encoded += 1

    def concept(self, rgb: Any, words: str, size: Any) -> Any:
        import cv2

        self._encode(rgb)
        self.phrases.append(words)
        out = []
        for box, score in self.finds.get(words, []):
            mask = np.zeros((size[1], size[0]), np.uint8)
            corners = np.round(box * size[0] / IMAGE[0]).astype(np.int32)
            cv2.fillPoly(mask, [corners], 1)
            out.append((mask > 0, score))
        return out

    def everything(self, rgb: Any, points: Any, size: Any) -> Any:
        self._encode(rgb)
        return []

    @property
    def ms(self) -> float:
        return self.encoded * ENCODE_MS + len(self.phrases) * PHRASE_MS


def _outline(case: dict[str, Any], thing: dict[str, Any]) -> np.ndarray:
    """A thing's four corners in the image, from its place and size: the
    first two are one end, the others the other."""
    T = np.linalg.inv(np.asarray(case["T_torso_cam"]))
    fx, fy, cx, cy = case["K"]
    across = np.asarray(thing["grasp_axis"]) * thing["width_m"] / 2
    along = np.cross([0, 0, 1.0], thing["grasp_axis"]) * thing["length_m"] / 2
    top = np.asarray(thing["top"])
    out = []
    for p in (top - across - along, top + across - along,
              top + across + along, top - across + along):  # fmt: skip
        q = T[:3, :3] @ p + T[:3, 3]
        out.append([fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy])
    return np.asarray(out)


def _frame(case: dict[str, Any], drawn: list[np.ndarray]) -> ServoFrame:
    """A plain desk in the case's camera with ``drawn`` dark on it, and the
    gripper's fingers close in front."""
    import cv2

    T = np.asarray(case["T_torso_cam"])
    fx, fy, cx, cy = case["K"]
    K = (fx / 2, fy / 2, (cx + 0.5) / 2 - 0.5, (cy + 0.5) / 2 - 0.5)
    w, h = GRID
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(u.shape)], -1)
    z = (case["desk_z"] - T[2, 3]) / (d @ T[:3, :3].T)[..., 2]
    z = np.where((z > 0) & (z < 1.5), z, 0).astype(np.float32)
    z[245:, 270:330] = z[245:, 385:445] = 0.1
    rgb = np.full((*IMAGE[::-1], 3), 190, np.uint8)
    for corners in drawn:
        cv2.fillPoly(rgb, [np.round(corners).astype(np.int32)], (60, 60, 60))
    return ServoFrame(
        slot=f"{case['arm']}_arm", seq=1, t=0.0, rgb=rgb, depth=z, K=K,
        T_torso_cam=T,
    )  # fmt: skip


def _found(case: dict[str, Any], things: list[Thing]) -> Any:
    """The case's item among ``things``, and whether the pixel the language
    model then aligned on is on it."""
    kept = []
    for name, at in case["items"].items():
        kind = "screw" if "screw" in name else "resistor"
        size = (0.009, 0.011) if kind == "screw" else (0.017, 0.0)
        kept.append(Kept(name, np.asarray(at), *size, phrases=PHRASES[kind]))
    T = np.linalg.inv(np.asarray(case["T_torso_cam"]))
    fx, fy, cx, cy = case["K"]

    def in_view(p: np.ndarray) -> bool:
        q = T[:3, :3] @ p + T[:3, 3]
        if q[2] <= 0:
            return False
        x, y = fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy
        return bool(38 < x < IMAGE[0] - 38 and 38 < y < 460)

    found = match(kept, things, case["target"], in_view=in_view)
    if found.thing is None:
        return found, False
    x1, y1, x2, y2 = things[found.thing].box
    x, y = case["pixel"]
    return found, x1 - 6 <= x <= x2 + 6 and y1 - 6 <= y <= y2 + 6


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["image"])
def test_a_models_masks_single_out_the_item_the_pick_gave_up_on(
    case: dict[str, Any],
) -> None:
    found, right = _found(case, [Thing.from_dict(t) for t in case["things"]])
    assert found.sure and right, found


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["image"])
def test_phrases_single_it_out_for_the_cost_of_one_encoded_image(
    case: dict[str, Any],
) -> None:
    model = _MeasuredSam3(case)
    frame = _frame(case, model.drawn)
    heights = (case["desk_z"] - 0.03, case["desk_z"] + 0.06)
    sizes = ((0.009, 0.011), (0.017, 0.075))

    def ask(*words: str) -> list[Thing]:
        request = ThingsRequest(sizes, words=words, grid=False, heights=heights)
        return find_things(model, frame, request)

    # The kinds by name find the screws, and no resistor.
    things = ask("screw", "resistor")
    assert things and not any(t.length_m > 0.045 for t in things)
    # With what they look like, all of them: the fingers are too high, and a
    # resistor's hole and lead are parts of it.
    things = ask("screw", "black metal part")
    screws = [t for t in things if t.words.get("screw", 0.0) >= 0.5]
    parts = [t for t in things if "black metal part" in t.words]
    assert len(screws) == sum(_is_screw(t) for t in case["things"])
    assert len(parts) == sum(_is_resistor(t) for t in case["things"])
    assert len(things) == len(screws) + len(parts)
    found, right = _found(case, things)
    assert found.sure and right, (found, case["target"])
    # One image encoded for both, four phrases.
    assert model.encoded == 1 and model.ms == pytest.approx(355.0)


# -- the simulator's world ------------------------------------------------------------------


def _camera() -> Any:
    from almond_axol.constants import urdf_path
    from almond_axol.nav.geometry import planar_matrix
    from almond_axol.nav.sim import TELEOP_START, teleop_world
    from almond_axol.scene.urdf_chain import UrdfChain
    from almond_axol.servo.sim import SimCamera

    chain = UrdfChain.load(
        urdf_path("mobile", gripper="parcel_v2", jelly="v2", wrist_camera="zed_x_nano")
    )
    return SimCamera(
        teleop_world(),
        planar_matrix(*TELEOP_START) @ chain.relative("root", "floor", {}),
        chain.relative("head_camera_left_optical", "root", {}),
        dims=(640, 400),
        fps=1e9,
    )


RED = 5


def _request(camera: Any, **more: Any) -> ThingsRequest:
    box, top = camera.world.boxes[RED], camera.box_top(RED)
    return ThingsRequest(
        sizes=(tuple(sorted((box.sx, box.sy))),),
        heights=(float(top[2]) - 0.1, float(top[2]) + 0.1),
        **more,
    )


def test_things_have_their_place_size_and_look() -> None:
    camera = _camera()
    frame, top = camera.render(), camera.box_top(RED)
    pixel = camera.pixel_of(top)
    things = find_things(
        ColourSegmenter(), frame, _request(camera, points=((1.0, 1.0), pixel))
    )
    red = [t for t in things if np.linalg.norm(np.asarray(t.top) - top) < 0.02]
    assert len(red) == 1 and red[0].asked == [1] and not red[0].cut
    x1, y1, x2, y2 = red[0].box
    assert x1 < pixel[0] < x2 and y1 < pixel[1] < y2
    assert len(things) > 1
    # The same in an enlarged part of the image.
    x, y = pixel
    near = find_things(
        ColourSegmenter(), frame, _request(camera, region=(x - 60, y - 50, x + 60, y + 50))
    )  # fmt: skip
    again = min(near, key=lambda t: np.linalg.norm(np.asarray(t.top) - top))
    assert again.top == pytest.approx(red[0].top, abs=0.01)
    assert again.box == pytest.approx(red[0].box, abs=3)
    assert look_distance(again.look, red[0].look) < 0.2
    # Nothing that high, and nothing a tenth of its size.
    high = ThingsRequest(heights=(float(top[2]) + 0.3, 9.0))
    assert find_things(ColourSegmenter(), frame, high) == []
    with pytest.raises(RuntimeError, match="can't list"):
        find_things(object(), frame, high)


def test_the_whole_thing_stays_and_two_that_touch_stay_two() -> None:
    camera = _camera()
    frame, top = camera.render(), camera.box_top(RED)
    mask = camera.ids(frame.seq) == RED
    ys, xs = np.nonzero(mask)
    half = mask.copy()
    half[:, : int(xs.mean())] = False
    tab = np.zeros_like(mask)
    tab[ys.min() : ys.min() + 5, xs.min() : xs.min() + 5] = True
    tab &= mask

    class _Masks:
        def __init__(self, *masks: np.ndarray) -> None:
            self.masks = masks

        def everything(self, rgb: Any, points: Any, size: Any) -> Any:
            return [(-1, m, 0.9) for m in self.masks]

    sized = _request(camera)
    # A part of it is not a thing of its own.
    things = find_things(_Masks(tab, mask), frame, sized)
    assert len(things) == 1
    assert np.asarray(things[0].top) == pytest.approx(top, abs=0.02)
    # Two halves that are each a thing looked for are two things.
    box = camera.world.boxes[RED]
    sides = ThingsRequest(sizes=((box.sx / 2, box.sy), (box.sx, box.sy / 2)))
    assert len(find_things(_Masks(mask, half, mask & ~half), frame, sides)) == 2


def test_a_look_is_against_what_is_round_it() -> None:
    image = np.full((60, 80, 3), 200, np.uint8)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 30:50] = True
    image[mask] = 40
    bright = look_of(image, mask)
    dim = look_of((image * 0.6).astype(np.uint8), mask)
    assert bright[0] < -1.0 and look_distance(bright, dim) < 0.25
    red = image.copy()
    red[mask] = (200, 30, 30)
    assert look_distance(bright, look_of(red, mask)) > 0.9
    assert look_of(image, np.zeros_like(mask)) is None
    assert look_distance(None, bright) is None


def test_a_target_that_comes_closer_is_not_taken_for_another() -> None:
    """A wrist camera going in sees its object grow nine times."""

    class _Square:
        name = "square"

        def start(self, frame: ServoFrame, prompt: Prompt) -> Segmentation:
            return self.track(frame)

        def track(self, frame: ServoFrame) -> Segmentation:
            return Segmentation(frame.rgb[..., 0] > 0, 1.0)

        def close(self) -> None: ...

    def frame(z: float, seq: int) -> ServoFrame:
        half = round(4 / z)
        rgb = np.zeros((200, 200, 3), np.uint8)
        rgb[100 - half : 100 + half, 100 - half : 100 + half] = 255
        depth = np.full((200, 200), z, np.float32)
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        return ServoFrame("left_arm", seq, 0.0, rgb, depth, (200, 200, 100, 100), T)

    tracker = Tracker(_Square())
    assert tracker.start(frame(0.18, 1), Prompt(point=(100, 100))).found
    for seq, z in enumerate((0.15, 0.1, 0.06), 2):
        seen = tracker.update(frame(z, seq))
        assert seen.found and seen.confidence > 0.9, z


# -- the runner -------------------------------------------------------------------------------


def _packet(camera: Any) -> FramePacket:
    frame = camera.render()
    return FramePacket(key=(0, frame.seq), frame=frame)


def test_the_runner_lists_follows_and_is_kept_warm() -> None:
    camera = _camera()
    runner = ServoRunner(None, factory=ColourSegmenter, mode="thread", idle_s=0.2)
    try:
        # A look that can wait doesn't wait for the model to load.
        runner.hold()
        runner.warm()
        end = time.monotonic() + 10
        while runner._handle.info is None and time.monotonic() < end:  # noqa: SLF001
            time.sleep(0.01)
        things = runner.things(_packet(camera), _request(camera), background=True)
        assert things and all(isinstance(t, Thing) for t in things)
        # While one object is followed, a look in the background gives up.
        first = _packet(camera)
        prompt = Prompt(point=camera.pixel_of(camera.box_top(RED)))
        follow = runner.follow(camera, first, prompt, np.array([0, 0, 1.0]))
        estimate = None
        while estimate is None and time.monotonic() < end:
            estimate = follow.latest()
            time.sleep(0.01)
        assert estimate is not None and estimate.found
        assert runner.things(_packet(camera), _request(camera), background=True) is None
        follow.close()
        assert runner.things(_packet(camera), _request(camera)) is not None
        # Held, it outlives its idle time. Released, it stops.
        time.sleep(0.5)
        assert runner._handle is not None  # noqa: SLF001
        runner.release()
        end = time.monotonic() + 5
        while runner._handle is not None and time.monotonic() < end:  # noqa: SLF001
            time.sleep(0.02)
        assert runner._handle is None  # noqa: SLF001
    finally:
        runner.close()


def test_a_listing_that_fails_is_an_error_with_the_reason() -> None:
    class _Broken(ColourSegmenter):
        def everything(self, *args: Any) -> Any:
            raise ValueError("no memory")

    camera = _camera()
    runner = ServoRunner(None, factory=_Broken, mode="inline")
    with pytest.raises(RuntimeError, match="no memory"):
        runner.things(_packet(camera), _request(camera))
    runner.close()


def test_the_settings_choose_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from almond_axol.serve import settings

    monkeypatch.delenv(servo_runner.BACKEND_ENV, raising=False)
    known = {s.key: s for c in settings.SETTINGS for s in c.settings}
    setting = known[servo_runner.MODEL_SETTING]
    assert setting.default == servo_runner.DEFAULT_MODEL
    assert set(setting.options) <= set(servo_runner.BACKENDS)
    monkeypatch.setattr(servo_runner, "sam3_installed", lambda: True)
    monkeypatch.setattr(servo_runner, "chosen_model", lambda: setting.default)
    assert servo_runner.backend_choice(sim=False) == "sam3"
    monkeypatch.setattr(servo_runner, "chosen_model", lambda: "sam2-tiny")
    assert servo_runner.backend_choice(sim=False) == "sam2-tiny"
    monkeypatch.setenv(servo_runner.BACKEND_ENV, "sam2-small")
    assert servo_runner.backend_choice(sim=True) == "sam2-small"


def test_a_small_model_runs_when_sam_3_cannot_load(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from almond_axol.servo import worker

    class _Gated(ColourSegmenter):
        name = "sam3"
        fallback = "sam2-small"

        def load(self) -> None:
            raise OSError("You are trying to access a gated repo.\nMore.")

    class _Small(ColourSegmenter):
        name = "sam2-small"
        knows_words = False

        def load(self) -> None: ...

    made: list[str] = []

    def make(name: str) -> Any:
        made.append(name)
        return _Small()

    monkeypatch.setattr(worker, "make_segmenter", make)
    camera = _camera()
    for mode in ("inline", "thread"):
        made.clear()
        runner = ServoRunner(None, factory=_Gated, mode=mode)
        assert runner.status()["running"] is None
        assert runner.things(_packet(camera), _request(camera))
        status = runner.status()
        assert made == ["sam2-small"] and status["running"] == "sam2-small"
        assert "SAM 3 couldn't load" in status["note"]
        assert "gated repo" in status["reason"] and "More" not in status["reason"]
        # Still said once the tracker process has stopped.
        runner.close()
        assert runner.status()["running"] == "sam2-small"
    assert "couldn't load, using sam2-small instead" in caplog.text

    # Nothing to fall back on: the error is the answer.
    class _Alone(_Gated):
        fallback = None

    runner = ServoRunner(None, factory=_Alone, mode="inline")
    with pytest.raises(RuntimeError, match="gated repo"):
        runner.things(_packet(camera), _request(camera))


def test_words_find_every_instance_without_a_grid() -> None:
    camera = _camera()
    frame, top = camera.render(), camera.box_top(RED)
    asked: list[int] = []

    class _Words(ColourSegmenter):
        def everything(self, rgb: Any, points: Any, size: Any) -> Any:
            asked.append(len(points))
            return super().everything(rgb, points, size)

    request = _request(camera, words=("red block", "green block"), grid=False)
    things = find_things(_Words(), frame, request)
    red = [t for t in things if np.linalg.norm(np.asarray(t.top) - top) < 0.02]
    assert asked == [] and len(red) == 1 and red[0].words == {"red block": 1.0}


class _SlowColour(ColourSegmenter):
    look_s = 0.25

    def start(self, frame: Any, prompt: Any) -> Any:
        time.sleep(self.look_s)
        return super().start(frame, prompt)

    def track(self, frame: Any) -> Any:
        time.sleep(self.look_s)
        return super().track(frame)


@pytest.mark.parametrize("look_s", [0.25, 0.4])
def test_a_follower_says_how_often_it_answers(look_s: float) -> None:
    from almond_axol.agent import sight

    class _Segmenter(_SlowColour):
        pass

    _Segmenter.look_s = look_s
    camera = _camera()
    runner = ServoRunner(None, factory=_Segmenter, mode="thread")
    try:
        first = _packet(camera)
        prompt = Prompt(point=camera.pixel_of(camera.box_top(RED)))
        follow = runner.follow(camera, first, prompt, np.array([0, 0, 1.0]))
        track = sight.WristTrack(follow, lambda: 0.1)
        assert track.ready(time.sleep, lambda: None)
        end = time.monotonic() + 60
        while follow.answers < 4 and time.monotonic() < end:
            track.sample()
            time.sleep(0.02)
        assert follow.period >= look_s
        # 1.5 cm a look, whatever a look takes.
        slowest = sight.PACE_MIN_M_S
        assert track.pace() == pytest.approx(max(slowest, sight.PACE_M / follow.period))
        assert track.pace() <= sight.PACE_M / look_s
        # Pushed 2 cm, it says so.
        camera.move_box(RED, 0.02, 0.0)
        moved = None
        while (moved is None or moved[1][0] < 0.015) and time.monotonic() < end:
            moved = track.sample() or moved
            time.sleep(0.02)
        assert moved is not None and moved[1][0] == pytest.approx(0.02, abs=0.006)
    finally:
        follow.close()
        runner.close()
