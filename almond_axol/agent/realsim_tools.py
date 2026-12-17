"""The agent's real-to-sim tools: scan a region, build its twin, fix it.

- ``scan_scene`` (moves the arms) looks at a region from many sides with the
  wrist cameras and the head camera and keeps the views
  (:mod:`almond_axol.realsim.capture`).
- ``build_twin`` turns a scan into a MuJoCo twin and checks it against the
  views: depth error, how much of what was seen the twin covers, and each
  object's issues (:func:`almond_axol.realsim.pipeline.build`).
- ``edit_twin`` changes a twin the way a person would fix it: rename,
  replace with a box or a cylinder, set size, material, mass or friction,
  merge, split, delete, put on a plane. Each edit is checked again.
- ``twin_info`` lists a twin's planes and objects.

A twin loads in the simulator as the scene ``twin`` (``--set twin=NAME``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .robot import AgentError, RobotTools

TOOL_NAMES = ("scan_scene", "build_twin", "edit_twin", "twin_info")
MOVE_TOOL_NAMES = ("scan_scene",)

PROMPT = """\
- To make a simulator twin of a work area: scan_scene (centre_cm of the \
region, from survey or measure; the arms move, so say so first), then \
build_twin with the scan's name. Its check says what doesn't match; fix \
objects with edit_twin (names, shapes, materials) and twin_info lists them.
"""


def _vec(
    args: dict[str, Any], key: str, default: list[float] | None = None
) -> np.ndarray:
    v = args.get(key, default)
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise AgentError(f"{key} is [x, y, z] in cm.")
    return np.asarray([float(x) for x in v], np.float64) / 100.0


def scan_scene(
    tools: RobotTools, args: dict[str, Any], map_snapshot: Any = None
) -> dict[str, Any]:
    from ..realsim import capture  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    arms = args.get("arms") or ["left", "right"]
    if any(a not in ("left", "right") for a in arms):
        raise AgentError("arms is a list of left and right.")
    things = [str(t) for t in args.get("things") or []]
    return capture.run(
        tools, _vec(args, "centre_cm"), _vec(args, "half_cm", [25.0, 25.0, 20.0]),
        name=args.get("name"), things=things, arms=tuple(arms),
        standoff=float(args.get("standoff_cm", capture.STANDOFF_M * 100)) / 100.0,
        map_snapshot=map_snapshot,
    )  # fmt: skip


def build_twin(args: dict[str, Any]) -> dict[str, Any]:
    from ..realsim import pipeline  # noqa: PLC0415

    name = str(args.get("scan") or "")
    if not name:
        raise AgentError("Give the scan's name (scan_scene's result).")
    try:
        return pipeline.build(name, twin=args.get("twin"))
    except FileNotFoundError as exc:
        raise AgentError(f"There is no scan {name!r}.") from exc


def edit_twin(args: dict[str, Any]) -> dict[str, Any]:
    from ..realsim import pipeline  # noqa: PLC0415

    twin = str(args.get("twin") or "")
    edits = args.get("edits")
    if not twin or not isinstance(edits, list) or not edits:
        raise AgentError("Give the twin's name and a list of edits.")
    try:
        return pipeline.edit(twin, [dict(e) for e in edits])
    except (KeyError, ValueError) as exc:
        raise AgentError(str(exc).strip("'\"")) from exc
    except FileNotFoundError as exc:
        raise AgentError(f"There is no twin {twin!r}.") from exc


def twin_info(args: dict[str, Any]) -> dict[str, Any]:
    from ..realsim import pipeline  # noqa: PLC0415

    twin = str(args.get("twin") or "")
    try:
        return pipeline.info(twin)
    except FileNotFoundError as exc:
        raise AgentError(f"There is no twin {twin!r}.") from exc


def run(
    tools: RobotTools, name: str, args: dict[str, Any], map_snapshot: Any = None
) -> dict[str, Any]:
    if name == "scan_scene":
        return scan_scene(tools, args, map_snapshot)
    if name == "build_twin":
        return build_twin(args)
    if name == "edit_twin":
        return edit_twin(args)
    if name == "twin_info":
        return twin_info(args)
    raise AgentError(f"No tool {name}.")


def label(name: str, args: dict[str, Any]) -> str | None:
    if name == "scan_scene":
        return "Scanning the work area"
    if name == "build_twin":
        return f"Building the twin of {args.get('scan') or 'a scan'}"
    if name == "edit_twin":
        return f"Editing the twin {args.get('twin') or ''}".rstrip()
    if name == "twin_info":
        return f"Reading the twin {args.get('twin') or ''}".rstrip()
    return None


_XYZ = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

TOOLS = (
    (
        "scan_scene",
        "Look at a region from many sides with both wrist cameras and the head "
        "camera, and keep every view for build_twin. The arms move round the "
        "region (guarded moves, planned round what the cameras see) and go to "
        "rest at the end. Takes a minute or two.",
        {
            "centre_cm": {**_XYZ, "description": "The region's middle (cm, as "
                          "survey or measure give points)."},
            "half_cm": {**_XYZ, "description": "Half its size (cm). Default "
                        "[25, 25, 20]."},
            "name": {"type": "string", "description": "A name for the scan."},
            "things": {"type": "array", "items": {"type": "string"},
                       "description": "Things to name in the twin, as you'd "
                       "ask find for them (\"brown box\")."},
            "arms": {"type": "array", "items": {"type": "string",
                     "enum": ["left", "right"]}},
            "standoff_cm": {"type": "number", "description": "How far the "
                            "wrist cameras stay from the middle. Default 36."},
        },
        ["centre_cm"],
    ),
    (
        "build_twin",
        "Build a simulator twin from a scan: support planes and objects fitted "
        "with boxes, cylinders or hulls, checked against the scan's depth. "
        "Returns the twin's name, its objects and the check (depth error in "
        "mm, how much of the scan it covers, each object's issues).",
        {
            "scan": {"type": "string", "description": "scan_scene's name."},
            "twin": {"type": "string", "description": "A name for the twin. "
                     "Default: the scan's."},
        },
        ["scan"],
    ),
    (
        "edit_twin",
        "Change a twin's objects, then check it again. Each edit is an object "
        "with op: rename (object, to), shape (object, kind box|cylinder), "
        "size (object, size_cm [x, y, z]), move (object, by_cm [x, y, z]), "
        "material (object, material cardboard|plastic|wood|metal|foam), mass "
        "(object, kg or range_kg), friction (object, range), fixed (object, "
        "fixed true|false), merge (objects [a, b]), split (object), delete "
        "(object), on (object, plane).",
        {
            "twin": {"type": "string"},
            "edits": {"type": "array", "items": {"type": "object"}},
        },
        ["twin", "edits"],
    ),
    (
        "twin_info",
        "A twin's planes and objects: name, shape, place and size in cm, what "
        "it stands on, material and mass.",
        {"twin": {"type": "string"}},
        ["twin"],
    ),
)  # fmt: skip


def chat_tools(chat: Any, tool: Any, schema: Any) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            snap = getattr(chat, "_map_snapshot", None)
            return await chat.run_tool(
                name, lambda: run(chat.tools, name, args, map_snapshot=snap)
            )

        return go

    return [one(*spec) for spec in TOOLS]
