"""Vision finders (almond_axol/vision) and the agent's tools on them
(almond_axol/agent/vision_tools.py): colour regions, OCR text matching,
detector specs, the vision process, and hits placed with an image's depth."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import vision_tools
from almond_axol.agent.robot import AgentError, RobotTools
from almond_axol.scene import clouds as live_clouds
from almond_axol.vision import color, models, text, worker

# -- colours ---------------------------------------------------------------------


def _canvas() -> np.ndarray:
    img = np.full((200, 300, 3), 128, np.uint8)  # gray
    img[40:80, 50:110] = (255, 120, 20)  # orange block, 40 x 60
    img[120:170, 200:260] = (20, 60, 220)  # blue block
    img[130:160, 215:245] = (128, 128, 128)  # a gray hole: a blue ring
    img[10:18, 10:18] = (255, 120, 20)  # an orange speck, 64 px
    return img


def test_a_colour_is_found_as_its_regions_largest_first() -> None:
    img = _canvas()
    hits = color.find(img, "orange")
    assert len(hits) == 1  # the speck is under min_area
    hit = hits[0]
    assert hit.box == pytest.approx((50, 40, 110, 80), abs=3)
    assert 50 <= hit.pixel[0] < 110 and 40 <= hit.pixel[1] < 80
    assert hit.score > 0.9
    # A ring's pixel is on the ring, not in its hole.
    (ring,) = color.find(img, "blue")
    x, y = (round(v) for v in ring.pixel)
    assert tuple(img[y, x]) == (20, 60, 220)
    assert 0.3 < ring.score < 0.9
    # A small min_area finds the speck too.
    assert len(color.find(img, "orange", min_area=30)) == 2
    assert color.find(img, "green") == []


def test_a_hue_range_and_the_robots_own_colours(tmp_path: Path) -> None:
    img = _canvas()
    # Orange is about 20 degrees; a range across 0/360 wraps.
    assert len(color.find(img, hue=(10, 35))) == 1
    assert color.ranges_for(hue=(350, 10)) == (
        (175, 180, 70, 255, 40, 255),
        (0, 5, 70, 255, 40, 255),
    )
    own = tmp_path / "colors.json"
    own.write_text(json.dumps({"tape": [[100, 125, 100, 255, 100, 255]]}))
    table = color.colors(own)
    assert "tape" in table and "orange" in table
    assert len(color.find(img, "tape", table=table)) == 1
    with pytest.raises(ValueError, match="No colour"):
        color.ranges_for("teal", table=table)
    own.write_text("not json")
    assert color.colors(own) == color.COLORS


# -- text --------------------------------------------------------------------------


def _line(s: str, box: tuple[float, float, float, float], score: float = 0.9) -> Any:
    return text.TextLine(s, box, score)


def test_a_label_matches_through_misreads_and_over_lines() -> None:
    # What OCR read on the Thor from a handwritten "Cafe Jelly Estop" on a
    # shelf, with the printed bin labels beside it.
    seen = [
        _line("52caec", (27, 8, 112, 41), 0.66),
        _line("wheal soupler", (212, 19, 310, 44), 0.87),
        _line("spacer", (228, 37, 280, 54), 0.91),
        _line("COf Te15 Est", (603, 349, 724, 373), 0.52),
        _line("ta", (604, 395, 623, 407), 0.51),
    ]
    got = text.best_match(seen, "Cafe Jelly Estop")
    assert got is not None and got.line.text == "COf Te15 Est"
    assert 0.5 < got.similarity < 0.7
    # A printed label over two lines, joined.
    got = text.best_match(seen, "wheel coupler spacer")
    assert got is not None and got.line.text == "wheal soupler spacer"
    assert got.line.box == (212, 19, 310, 54) and got.similarity > 0.85
    assert text.best_match(seen, "banana stand") is None
    # Side by side on one row (a zoomed label).
    row = [
        _line("cak", (191, 154, 304, 211)),
        _line("Te ty Estal", (312, 155, 547, 214)),
    ]
    got = text.best_match(row, "Cafe Jelly Estop")
    assert got is not None and got.line.text == "cak Te ty Estal"
    # A label inside a longer line.
    assert text.similarity("Cafe Jelly Estop", "Box 3: Cafe Jelly Estop") == 1.0
    # Digits count as the letters OCR mistook them for, unless the label has digits.
    assert text.similarity("Bolts", "B0lt5") == 1.0
    assert text.similarity("M3 bolts", "M3 bolts") == 1.0


def test_two_texts_as_close_as_each_other_match_neither() -> None:
    twins = [_line("Estop A", (0, 0, 50, 10)), _line("Estop B", (0, 100, 50, 110))]
    assert text.best_match(twins, "Estop") is None
    assert text.best_match(twins, "Estop A") is not None


# -- detectors --------------------------------------------------------------------


def test_a_detector_is_coco_or_a_trained_models_folder(tmp_path: Path) -> None:
    assert models.model_spec("coco", tmp_path)["weights"] is None
    folder = tmp_path / "shelf_boxes"
    folder.mkdir()
    (folder / "model.json").write_text(
        json.dumps({"size": "small", "weights": "best.pth", "classes": ["box", "bin"]})
    )
    spec = models.model_spec("shelf_boxes", tmp_path)
    assert spec == {
        "size": "small",
        "weights": str(folder / "best.pth"),
        "classes": ["box", "bin"],
    }
    with pytest.raises(ValueError, match="Detectors: coco, shelf_boxes"):
        models.model_spec("nope", tmp_path)
    with pytest.raises(ValueError):
        models.model_spec("../etc", tmp_path)
    (folder / "model.json").write_text(json.dumps({"size": "xlarge", "classes": ["a"]}))
    with pytest.raises(ValueError, match="sizes"):
        models.model_spec("shelf_boxes", tmp_path)


# -- the vision process ------------------------------------------------------------


def fake_backends() -> dict[str, Any]:
    """Module level, so a spawned process can build it."""

    def read_text(rgb: np.ndarray, **_: Any) -> dict[str, Any]:
        if rgb.shape[0] == 1:
            raise RuntimeError("too small")
        return {
            "lines": [
                {"text": "Cafe Jelly Estop", "box": [100, 60, 220, 90], "score": 0.9}
            ]
        }

    def detect(rgb: np.ndarray, model: str = "coco", threshold: float = 0.5, **_: Any):
        hits = [
            {
                "label": "cup",
                "box": [300, 200, 340, 260],
                "pixel": [320, 230],
                "score": 0.8,
            },
            {
                "label": "person",
                "box": [0, 0, 50, 100],
                "pixel": [25, 50],
                "score": 0.6,
            },
        ]
        return {"hits": [h for h in hits if h["score"] >= threshold], "model": model}

    return {"read_text": read_text, "detect": detect}


def test_the_vision_process_answers_and_reports_failures() -> None:
    handle = worker.VisionHandle(fake_backends, mode="process")
    try:
        img = np.zeros((40, 60, 3), np.uint8)
        got = handle.ask("detect", img, {"threshold": 0.7})
        assert [h["label"] for h in got["hits"]] == ["cup"] and "ms" in got
        with pytest.raises(worker.VisionError, match="too small"):
            handle.ask("read_text", np.zeros((1, 5, 3), np.uint8))
        # Still answering after a failure.
        assert handle.ask("read_text", img)["lines"][0]["text"] == "Cafe Jelly Estop"
        with pytest.raises(worker.VisionError, match="No vision question"):
            handle.ask("segment", img)
    finally:
        handle.close()
    assert not handle.running


# -- the agent's tools: hits placed with the image's depth -------------------------

_W, _H = 320, 200
_K = (300.0, 300.0, 159.5, 99.5)


def _looking_down(at: np.ndarray, height: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = at + (0.0, 0.0, height)
    return T


def _cloud(T_scene_cam: np.ndarray, distance: float, img: np.ndarray) -> bytes:
    import cv2

    ok, jpeg = cv2.imencode(
        ".jpg", np.ascontiguousarray(img[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 98]
    )
    assert ok
    depth = np.full((_H, _W), distance, np.float32)
    return live_clouds.encode_cloud(
        3, 1, 0.0, "overhead", _K, T_scene_cam, depth, jpeg.tobytes(), (_W * 2, _H * 2)
    )


class _Table:
    """One overhead camera 1 m over a table at ``z``; picks hit the table."""

    def __init__(self, cloud: bytes, z: float) -> None:
        self.cloud, self.z, self.epoch = cloud, z, 3

    def latest_cloud(self, slot: str) -> bytes | None:
        return self.cloud if slot == "overhead" else None

    def cloud_slots(self) -> list[str]:
        return ["overhead"]

    def torso_from_scene(self) -> np.ndarray:
        return np.eye(4)

    def obstacles(self) -> None:
        return None

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        point = origin + direction * (self.z - origin[2]) / direction[2]
        return {
            "type": "pick",
            "hit": {"point": point.tolist(), "normal": [0.0, 0.0, 1.0]},
            "T_torso_scene": np.eye(4)[:3, :4].reshape(-1).tolist(),
        }


def _expected_cm(at: np.ndarray, x: float, y: float) -> np.ndarray:
    """The table point under pixel (x, y) of the 640 x 400 image, in cm."""
    gx = (x + 0.5) / 2.0 - 0.5
    gy = (y + 0.5) / 2.0 - 0.5
    d = np.array([(gx - _K[2]) / _K[0], (gy - _K[3]) / _K[1]])
    return np.array([at[0] + d[0], at[1] - d[1], 0.2]) * 100.0


@pytest.fixture
def table_tools() -> tuple[RobotTools, np.ndarray]:
    img = np.full((_H * 2, _W * 2, 3), 128, np.uint8)
    img[180:220, 380:440] = (255, 120, 20)  # an orange label, middle (409.5, 199.5)
    at = np.array([0.5, 0.1, 0.2])
    hub = _Table(_cloud(_looking_down(at, 1.0), 1.0, img), z=0.2)
    return RobotTools(lambda: None, hub), at


def test_find_color_places_its_hit_on_the_table(table_tools: Any) -> None:
    tools, at = table_tools
    jpeg, info = vision_tools.run(
        tools, "find_color", {"camera": "overhead", "color": "orange"}
    )
    assert jpeg[:2] == b"\xff\xd8" and (info["width"], info["height"]) == (640, 400)
    (hit,) = info["hits"]
    x, y = hit["pixel"]
    assert 380 <= x < 440 and 180 <= y < 220
    assert np.allclose(hit["point_cm"], _expected_cm(at, x, y), atol=0.2)
    # The image is the camera's last look: its pixels work with measure.
    _, measured = tools.measure("overhead", [(x, y)])
    assert np.allclose(measured["points"][0]["point_cm"], hit["point_cm"], atol=0.1)
    with pytest.raises(AgentError, match="colour or a hue"):
        vision_tools.run(tools, "find_color", {"camera": "overhead"})
    with pytest.raises(AgentError, match="No colour"):
        vision_tools.run(tools, "find_color", {"camera": "overhead", "color": "teal"})


def test_read_text_and_detect_place_what_the_models_found(
    table_tools: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools, at = table_tools
    inline = worker.VisionHandle(fake_backends, mode="inline")
    monkeypatch.setattr(vision_tools, "shared", lambda: inline)
    _, info = vision_tools.run(
        tools, "read_text", {"camera": "overhead", "text": "cafe jelly estop"}
    )
    match = info["match"]
    assert match["text"] == "Cafe Jelly Estop" and match["similarity"] == 1.0
    assert match["pixel"] == [160.0, 75.0]
    assert np.allclose(match["point_cm"], _expected_cm(at, 160.0, 75.0), atol=0.2)
    _, info = vision_tools.run(
        tools, "read_text", {"camera": "overhead", "text": "bolts"}
    )
    assert info["match"] is None and "Zoom" in info["note"]
    _, info = vision_tools.run(
        tools, "detect", {"camera": "overhead", "classes": ["Cup"], "threshold": 0.5}
    )
    (cup,) = info["hits"]
    assert cup["label"] == "cup"
    assert np.allclose(cup["point_cm"], _expected_cm(at, 320.0, 230.0), atol=0.2)
    assert vision_tools.label(
        "read_text", {"camera": "overhead", "text": "x"}
    ).startswith("Reading")


def test_a_model_that_cant_run_says_so(
    table_tools: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools, _ = table_tools

    class _Broken:
        def ask(self, *a: Any, **k: Any) -> Any:
            raise worker.VisionError("The vision process stopped.")

    monkeypatch.setattr(vision_tools, "shared", lambda: _Broken())
    with pytest.raises(AgentError, match="couldn't run"):
        vision_tools.run(tools, "detect", {"camera": "overhead"})


# -- the real OCR, where it is installed -------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("rapidocr") is None, reason="RapidOCR isn't installed"
)
def test_ocr_reads_a_printed_label() -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 48)
    except OSError:
        font = ImageFont.load_default(size=48)
    draw.text((40, 70), "Cafe Jelly Estop", fill="black", font=font)
    lines = models.Ocr()(np.asarray(img))
    match = text.best_match(lines, "Cafe Jelly Estop")
    assert match is not None and match.similarity > 0.85


def test_provision_installs_the_vision_packages_and_fetches_their_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from almond_axol.cli import servo_gpu

    ran: list[list[str]] = []

    def fake_run(command: list[str], **kw: Any) -> Any:
        ran.append(list(command))
        if command[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(command, 0, stdout="numpy==2.2.6\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(servo_gpu.subprocess, "run", fake_run)
    monkeypatch.setattr(servo_gpu, "share_tree", lambda env: None)
    servo_gpu.install_vision(tmp_path)
    installs = [c for c in ran if c[:3] == ["uv", "pip", "install"]]
    deps, bare = installs
    assert all(p in deps for p in servo_gpu.VISION)
    # The environment's own packages are held as they are (two constraint files).
    assert deps.count("-c") == 2
    assert deps[deps.index("--python") + 1].startswith(str(tmp_path))
    assert "--no-deps" in bare and all(p in bare for p in servo_gpu.VISION_NO_DEPS)
    assert ran[-1][-2:] == ["-m", "almond_axol.vision.fetch"]

    # A failed install is only a warning.
    def broken(command: list[str], **kw: Any) -> Any:
        if command[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(command, 0, stdout="")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(servo_gpu.subprocess, "run", broken)
    servo_gpu.install_vision(tmp_path)
