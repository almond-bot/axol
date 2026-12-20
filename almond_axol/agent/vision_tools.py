"""Fast finders for the agent and for scripts: a colour, text, trained objects.

Each looks through one camera, the way ``look`` does (the image becomes the
camera's last one, so its pixels work with every other tool), finds what was
asked with :mod:`almond_axol.vision`, and places each hit in the torso frame
with the image's depth, the way ``measure`` does. A wrist camera's hits are
placed by its own depth. The image comes back with the hits boxed.

- ``find_color``: regions of a named colour (or a hue range). No model,
  milliseconds.
- ``read_text``: the text in view (OCR), and with ``text`` the line that best
  matches it ("Cafe Jelly Estop"). About 150 ms on the GPU; handwriting
  reads poorly, so a match says how close it was.
- ``detect``: objects a detector knows (RF-DETR): ``coco`` (people,
  bottles, cups, keyboards...) or a model trained for a task. About 30 ms.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..vision import color as colors
from ..vision import text as texts
from ..vision.worker import VisionError, shared
from .robot import (
    PICK_WRIST_SLOTS,
    ZOOM_MAX,
    AgentError,
    RobotTools,
    _cm,
    _zoomed,
    encode_jpeg,
)

TOOL_NAMES = ("find_color", "read_text", "detect")
# Hits placed in 3D at most (the rest keep their pixels).
PLACED_MAX = 12
LINES_MAX = 30
# What a box and its name are drawn in (RGB).
_BOX = (255, 214, 0)

PROMPT = """\
- find_color, read_text and detect find things fast without guessing \
pixels: a colour (the orange dot), a label's text (read_text with text: \
"Cafe Jelly Estop" gives the label's box and where it is), or objects a \
detector knows (detect, model coco or a trained one). Each hit has its \
pixel (use it with the other tools) and point_cm. To read small text, zoom.
"""


def _fresh(
    tools: RobotTools,
    camera: str,
    zoom: tuple[float, float, float, float] | None,
) -> Any:
    """``camera``'s newest image, kept as its last look (see ``look``)."""
    look, _msg = tools._take_look(camera)  # noqa: SLF001
    if zoom is not None:
        look = _zoomed(look, zoom)
    tools._keep_look(look)  # noqa: SLF001
    return look


def _placed(tools: RobotTools, camera: str, x: float, y: float) -> list[float] | None:
    """Pixel ``(x, y)`` of ``camera``'s last image in the torso frame (cm),
    or None where the depth has no point."""
    try:
        point, _normal, T = tools.locate(
            camera, x, y, own_depth=camera in PICK_WRIST_SLOTS
        )
    except AgentError:
        return None
    p = T[:3, :3] @ np.asarray(point, np.float64) + T[:3, 3]
    if not np.all(np.isfinite(p)):
        return None
    return [_cm(v) for v in p]


def _draw(rgb: np.ndarray, boxes: list[tuple[list[float], str]]) -> bytes:
    import cv2  # noqa: PLC0415

    out = np.ascontiguousarray(rgb.copy())
    for box, name in boxes:
        x1, y1, x2, y2 = (round(v) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), _BOX, 2, cv2.LINE_AA)
        if name:
            at = (x1, max(14, y1 - 6))
            cv2.putText(
                out, name, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                out, name, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, _BOX, 1, cv2.LINE_AA
            )
    return encode_jpeg(out)


def _ask(kind: str, rgb: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    try:
        return shared().ask(kind, rgb, params)
    except VisionError as exc:
        raise AgentError(f"The vision models couldn't run: {exc}") from exc
    except ImportError as exc:
        raise AgentError(
            "The vision models aren't installed on this robot. Run axol provision."
        ) from exc


def find_color(
    tools: RobotTools,
    camera: str,
    color: str | None = None,
    *,
    hue: tuple[float, float] | None = None,
    min_area: int = colors.MIN_AREA_PX,
    zoom: tuple[float, float, float, float] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    if color is None and hue is None:
        raise AgentError("Give a colour or a hue range.")
    look = _fresh(tools, camera, zoom)
    try:
        hits = colors.find(look.rgb, color, hue=hue, min_area=min_area)
    except ValueError as exc:
        raise AgentError(str(exc)) from exc
    out: list[dict[str, Any]] = []
    for k, hit in enumerate(hits):
        item = hit.to_dict()
        if k < PLACED_MAX:
            item["point_cm"] = _placed(tools, camera, *hit.pixel)
        out.append(item)
    name = color or f"hue {hue[0]:g}-{hue[1]:g}"  # type: ignore[index]
    jpeg = _draw(look.rgb, [(list(h.box), name) for h in hits])
    sw, sh = look.shown
    info: dict[str, Any] = {"camera": camera, "width": sw, "height": sh, "color": name}
    info["hits"] = out
    if not out:
        info["note"] = f"Nothing {name} of at least {min_area} pixels in view."
    return jpeg, info


def read_text(
    tools: RobotTools,
    camera: str,
    text: str | None = None,
    *,
    zoom: tuple[float, float, float, float] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    look = _fresh(tools, camera, zoom)
    got = _ask("read_text", look.rgb, {})
    lines = [
        texts.TextLine(
            text=str(d["text"]), box=tuple(d["box"]), score=float(d["score"])
        )
        for d in got.get("lines", [])
    ]
    sw, sh = look.shown
    info: dict[str, Any] = {"camera": camera, "width": sw, "height": sh}
    info["lines"] = [line.to_dict() for line in lines[:LINES_MAX]]
    drawn = [(list(line.box), "") for line in lines[:LINES_MAX]]
    if text:
        match = texts.best_match(lines, text)
        if match is None:
            info["match"] = None
            info["note"] = (
                f"No text close enough to {text!r}. Zoom on where it should be, or "
                "read the lines yourself."
            )
        else:
            item = match.to_dict()
            item["point_cm"] = _placed(tools, camera, *match.line.pixel)
            info["match"] = item
            drawn.append((list(match.line.box), text))
    else:
        for item, line in zip(info["lines"][:PLACED_MAX], lines):
            item["point_cm"] = _placed(tools, camera, *line.pixel)
    info["ms"] = got.get("ms")
    return _draw(look.rgb, drawn), info


def detect(
    tools: RobotTools,
    camera: str,
    model: str = "coco",
    *,
    classes: list[str] | None = None,
    threshold: float = 0.5,
    zoom: tuple[float, float, float, float] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    look = _fresh(tools, camera, zoom)
    got = _ask("detect", look.rgb, {"model": model, "threshold": float(threshold)})
    want = {c.strip().lower() for c in classes or [] if c.strip()}
    hits = [
        h for h in got.get("hits", []) if not want or str(h["label"]).lower() in want
    ]
    for k, hit in enumerate(hits):
        if k < PLACED_MAX:
            hit["point_cm"] = _placed(tools, camera, *hit["pixel"])
    sw, sh = look.shown
    info: dict[str, Any] = {
        "camera": camera,
        "width": sw,
        "height": sh,
        "model": model,
        "hits": hits,
        "ms": got.get("ms"),
    }
    if not hits:
        info["note"] = (
            "Nothing found" + (f" of {', '.join(sorted(want))}" if want else "") + "."
        )
    return _draw(
        look.rgb, [(h["box"], f"{h['label']} {h['score']:.2f}") for h in hits]
    ), info


def _zoom_arg(args: dict[str, Any]) -> tuple[float, float, float, float] | None:
    z = args.get("zoom")
    if z is None:
        return None
    if not isinstance(z, (list, tuple)) or len(z) != 4:
        raise AgentError("zoom is a box [x1, y1, x2, y2] in the camera's whole view.")
    return tuple(float(v) for v in z)  # type: ignore[return-value]


def run(
    tools: RobotTools, name: str, args: dict[str, Any]
) -> tuple[bytes, dict[str, Any]]:
    camera = str(args.get("camera", "overhead"))
    zoom = _zoom_arg(args)
    if name == "find_color":
        hue = args.get("hue")
        return find_color(
            tools,
            camera,
            None if args.get("color") is None else str(args["color"]),
            hue=None if hue is None else (float(hue[0]), float(hue[1])),
            min_area=int(args.get("min_area", colors.MIN_AREA_PX)),
            zoom=zoom,
        )
    if name == "read_text":
        want = args.get("text")
        return read_text(tools, camera, None if want is None else str(want), zoom=zoom)
    if name == "detect":
        classes = args.get("classes")
        return detect(
            tools,
            camera,
            str(args.get("model", "coco")),
            classes=None if classes is None else [str(c) for c in classes],
            threshold=float(args.get("threshold", 0.5)),
            zoom=zoom,
        )
    raise AgentError(f"No tool {name}.")


def label(name: str, args: dict[str, Any]) -> str | None:
    camera = args.get("camera", "overhead")
    if name == "find_color":
        what = args.get("color") or "a colour"
        return f"Finding {what} in the {camera} camera"
    if name == "read_text":
        want = args.get("text")
        return (
            f"Reading “{want}” in the {camera} camera"
            if want
            else (f"Reading the text in the {camera} camera")
        )
    if name == "detect":
        return f"Detecting objects in the {camera} camera"
    return None


_CAMERA = {
    "type": "string",
    "enum": ["overhead", "left_arm", "right_arm"],
    "description": "The camera to look through.",
}
_ZOOM = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 4,
    "maxItems": 4,
    "description": "Optional box [x1, y1, x2, y2] in the camera's whole view to "
    f"look at closer (up to {ZOOM_MAX:g} times). Pixels in the result then "
    "refer to the zoomed image.",
}

TOOLS = (
    (
        "find_color",
        "Find regions of one colour in a camera's newest image, largest first: "
        "each one's box, a pixel on it and where it is (point_cm). Colours: "
        f"{', '.join(colors.COLORS)}; or give hue as [from, to] in degrees.",
        {
            "camera": _CAMERA,
            "color": {"type": "string", "description": "A colour's name."},
            "hue": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": "Instead of a name: a hue range in degrees (0-360).",
            },
            "min_area": {
                "type": "integer",
                "description": f"Smallest region in pixels. Default {colors.MIN_AREA_PX}.",
            },
            "zoom": _ZOOM,
        },
        ["camera"],
    ),
    (
        "read_text",
        "Read the text in a camera's newest image (OCR): each line, its box and "
        "where it is. With text, the line that best matches it (a label), "
        "tolerant of misread letters and of a label over two lines, and how "
        "close it was (similarity 0-1). Handwriting reads poorly: zoom on it.",
        {
            "camera": _CAMERA,
            "text": {"type": "string", "description": "The label to find."},
            "zoom": _ZOOM,
        },
        ["camera"],
    ),
    (
        "detect",
        "Detect objects in a camera's newest image with a trained detector: "
        "each one's class, box, score, pixel and where it is. model coco knows "
        "everyday objects (person, bottle, cup, keyboard, ...); a task's own "
        "model knows its objects.",
        {
            "camera": _CAMERA,
            "model": {"type": "string", "description": "Detector name. Default coco."},
            "classes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Only these classes.",
            },
            "threshold": {
                "type": "number",
                "description": "Least score, 0-1. Default 0.5.",
            },
            "zoom": _ZOOM,
        },
        ["camera"],
    ),
)


def chat_tools(chat: Any, tool: Any, schema: Any) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            return await chat.image_tool(name, lambda: run(chat.tools, name, args))

        return go

    return [one(*spec) for spec in TOOLS]
