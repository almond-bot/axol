"""The agent's real-to-sim tools: it makes a simulator twin of a work area.

The twin is the real surface, not stand-in shapes: every view's depth fused
into a mesh, textured from the images, split by the agent into the fixed
*map* (shelf frame, boards, walls) and the *items* that move, with the parts
no camera saw inferred by the agent and flagged. The deterministic stages
are these tools; the agent judges and fills the gaps:

- ``scan_scene`` (moves the arms): views of a region from many sides.
- ``make_twin``: registers the scan's views, fuses them into a mesh and takes
  a first guess at what is map and what are items; shows it on the head view.
- ``twin_view``: a captured view with the segments drawn on it, or the last
  check's real, rendered and difference images.
- ``twin_segment``: separate items from the map and name them (a box drawn on
  a view, a 3D box, a colour), merge, split, put back into the map.
- ``twin_infer``: add what no view saw (complete a box, extend a board,
  mirror, fill a container), articulate a part, set physical properties.
- ``twin_check``: texture, split into convex pieces, export, render every
  captured pose and compare (PSNR, SSIM, depth), per segment.
- ``twin_info``: what the twin is so far, measured and inferred.

A finished twin is ``twin.xml`` in its folder; the simulator loads it as the
scene ``twin`` (``--set twin=NAME``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .robot import AgentError, RobotTools

TOOL_NAMES = (
    "scan_scene", "make_twin", "twin_view", "twin_segment", "twin_infer",
    "twin_check", "twin_info",
)  # fmt: skip
MOVE_TOOL_NAMES = ("scan_scene",)
IMAGE_TOOLS = ("make_twin", "twin_view", "twin_check")

PROMPT = """\
- To make a simulator twin of a work area (it must look and behave like the \
real one): scan_scene the region (the arms move; say so), then make_twin. \
Look at its views with twin_view: separate each movable item from the map \
and name it with twin_segment (draw boxes on the views; use your vision \
tools on the live cameras too), give kinds and materials, complete what no \
view saw with twin_infer (with a reason and confidence), then twin_check \
and fix what the difference images show until it passes. Report what is \
measured and what you inferred.
"""


def _work(name: str) -> Any:
    from ..realsim.twin import Work  # noqa: PLC0415

    try:
        return Work.load(name)
    except FileNotFoundError as exc:
        raise AgentError(f"There is no twin {name!r}. Make it with make_twin.") from exc


def _m(v: Any, key: str, n: int = 3) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise AgentError(f"{key} is a list of {n} numbers in cm.")
    return [float(x) / 100.0 for x in v]


def scan_scene(
    tools: RobotTools, args: dict[str, Any], map_snapshot: Any = None
) -> dict[str, Any]:
    from ..realsim import capture  # noqa: PLC0415

    tools._check()  # noqa: SLF001
    arms = args.get("arms") or ["left", "right"]
    if any(a not in ("left", "right") for a in arms):
        raise AgentError("arms is a list of left and right.")
    elevations = tuple(
        float(e) for e in args.get("elevations_deg") or capture.ELEVATIONS_DEG
    )
    azimuths = tuple(float(a) for a in args.get("azimuths_deg") or capture.AZIMUTHS_DEG)
    return capture.run(
        tools, np.asarray(_m(args.get("centre_cm"), "centre_cm")),
        np.asarray(_m(args.get("half_cm", [25.0, 25.0, 20.0]), "half_cm")),
        name=args.get("name"), things=[str(t) for t in args.get("things") or []],
        arms=tuple(arms),
        standoff=float(args.get("standoff_cm", capture.STANDOFF_M * 100)) / 100.0,
        elevations=elevations, azimuths=azimuths, map_snapshot=map_snapshot,
    )  # fmt: skip


def make_twin(args: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    from ..realsim import pipeline  # noqa: PLC0415
    from ..realsim.model import Capture  # noqa: PLC0415
    from ..realsim.twin import Work  # noqa: PLC0415

    scan = str(args.get("scan") or "")
    if not scan:
        raise AgentError("Give the scan's name (scan_scene's result).")
    try:
        capture = Capture.load(pipeline.capture_folder(scan))
    except FileNotFoundError as exc:
        raise AgentError(f"There is no scan {scan!r}.") from exc
    work = Work.create(capture, args.get("twin") or scan)
    work.save()
    info = work.summary()
    info["views_list"] = [
        {"view": i, "camera": v.camera} for i, v in enumerate(capture.views)
    ]
    info["unassigned"] = work.unassigned()
    info["next"] = (
        "Check each segment on the views (twin_view), separate and name the "
        "items with twin_segment, infer what no view saw with twin_infer, "
        "then twin_check."
    )
    return work.overlay(0), info


def twin_view(args: dict[str, Any]) -> tuple[bytes | None, dict[str, Any]]:
    from ..realsim.twin import folder_of  # noqa: PLC0415

    work = _work(str(args.get("twin") or ""))
    view = int(args.get("view", 0))
    if not 0 <= view < len(work.capture.views):
        raise AgentError(f"view is 0 to {len(work.capture.views) - 1}.")
    if args.get("check"):
        path = folder_of(work.name) / f"check_view_{view:02d}.jpg"
        if not path.exists():
            raise AgentError(
                "No check image for that view yet: run twin_check with it."
            )
        return path.read_bytes(), {"view": view, "shows": "real | twin | difference"}
    v = work.capture.views[view]
    h, w = v.rgb.shape[:2]
    return work.overlay(view), {"view": view, "camera": v.camera, "width": w, "height": h,
                                "segments": [f"{s.id} {s.name}" for s in work.segments.values()]}  # fmt: skip


def twin_segment(args: dict[str, Any]) -> dict[str, Any]:
    work = _work(str(args.get("twin") or ""))
    op = str(args.get("op") or "")
    name = args.get("name")
    try:
        if op == "box2d":
            seg = work.from_box2d(
                int(args["view"]), [float(v) for v in args["box"]], name
            )
            done = f"{seg.id} {seg.name}: separated"
        elif op == "box3d":
            seg = work.from_box3d(
                _m(args["lo_cm"], "lo_cm"), _m(args["hi_cm"], "hi_cm"), name
            )
            done = f"{seg.id} {seg.name}: separated"
        elif op == "colour":
            seg = work.from_colour(str(args["colour"]), _m(args["lo_cm"], "lo_cm"),
                                   _m(args["hi_cm"], "hi_cm"), name)  # fmt: skip
            done = f"{seg.id} {seg.name}: separated"
        elif op == "merge":
            seg = work.merge(list(args["segments"]))
            done = f"merged into {seg.id} {seg.name}"
        elif op == "split":
            seg = work.split(args["segment"], _m(args["point_cm"], "point_cm"),
                             [float(v) for v in args["normal"]], name)  # fmt: skip
            done = f"split off {seg.id} {seg.name}"
        elif op == "to_map":
            done = work.to_map(args["segment"])
        elif op == "assign":
            fields = {k: args.get(k) for k in ("name", "role", "kind", "material")}
            seg = work.assign(args["segment"], **fields)
            done = f"{seg.id} {seg.name} updated"
        elif op == "unassigned":
            return {"unassigned": work.unassigned()}
        else:
            raise AgentError(
                "op is box2d, box3d, colour, merge, split, to_map, assign or unassigned."
            )
    except KeyError as exc:
        raise AgentError(f"{op} needs {exc}.") from exc
    except ValueError as exc:
        raise AgentError(str(exc)) from exc
    work.save()
    return {"done": done, "segments": work.summary()["segments"]}


def twin_infer(args: dict[str, Any]) -> dict[str, Any]:
    from ..realsim import infer  # noqa: PLC0415

    work = _work(str(args.get("twin") or ""))
    op = str(args.get("op") or "")
    conf = float(args.get("confidence", 0.6))
    reason = str(args.get("reason") or "")
    try:
        if op == "complete_box":
            p = infer.complete_box(work, args["segment"], open_top=bool(args.get("open_top")),
                                   confidence=conf, reason=reason)  # fmt: skip
            done = f"added {len(p.faces)} faces no view saw"
        elif op == "extend_plane":
            p = infer.extend_plane(work, float(args["z_cm"]) / 100.0, _m(args["lo_cm"], "lo_cm", 2),
                                   _m(args["hi_cm"], "hi_cm", 2), confidence=conf, reason=reason)  # fmt: skip
            done = f"added {len(p.faces)} faces of board"
        elif op == "mirror":
            p = infer.mirror(work, args["segment"], _m(args["point_cm"], "point_cm"),
                             [float(v) for v in args["normal"]], confidence=conf, reason=reason)  # fmt: skip
            done = f"mirrored {len(p.faces)} faces"
        elif op == "fill":
            p = infer.fill(work, args["segment"], material=str(args["material"]),
                           fraction=float(args.get("fraction", 0.5)),
                           kg=None if args.get("kg") is None else float(args["kg"]),
                           confidence=conf, reason=reason)  # fmt: skip
            done = f"filled with {p.material}, {p.mass:.2f} kg"
        elif op == "articulate":
            infer.articulate(work, args["segment"], kind=str(args["kind"]),
                             axis=[float(v) for v in args["axis"]],
                             anchor=_m(args["anchor_cm"], "anchor_cm"),
                             range_=[float(v) for v in args["range"]], reason=reason)  # fmt: skip
            done = "articulated"
        elif op == "physics":
            seg = work.segment(args["segment"])
            if args.get("kg") is not None:
                seg.mass = float(args["kg"])
            if args.get("friction") is not None:
                seg.friction = float(args["friction"])
            if args.get("com_cm") is not None:
                seg.com = _m(args["com_cm"], "com_cm")
            done = f"{seg.name}: {infer.estimate_physics(work, seg)}"
        else:
            raise AgentError(
                "op is complete_box, extend_plane, mirror, fill, articulate or physics."
            )
    except KeyError as exc:
        raise AgentError(f"{op} needs {exc}.") from exc
    except ValueError as exc:
        raise AgentError(str(exc)) from exc
    work.save()
    return {"done": done}


def twin_check(args: dict[str, Any]) -> tuple[bytes | None, dict[str, Any]]:
    from ..realsim import build  # noqa: PLC0415
    from ..realsim.twin import folder_of  # noqa: PLC0415

    work = _work(str(args.get("twin") or ""))
    views = tuple(int(v) for v in args.get("views") or (0,))
    exported = build.export(work)
    report = build.check(work, save_views=views)
    if report.get("views"):
        worst = min(report["views"], key=lambda r: r["psnr"])["view"]
        if worst not in views:
            build.check(work, save_views=(worst,))
        image = (folder_of(work.name) / f"check_view_{worst:02d}.jpg").read_bytes()
    else:
        image = None
    report["exported"] = {k: v for k, v in exported.items() if k != "folder"}
    report["twin_xml"] = str(folder_of(work.name) / "twin.xml")
    return image, report


def twin_info(args: dict[str, Any]) -> dict[str, Any]:
    work = _work(str(args.get("twin") or ""))
    info = work.summary()
    info["map_inferred"] = [{"kind": p.kind, "confidence": p.confidence, "reason": p.reason}
                            for p in work.map_parts]  # fmt: skip
    return info


def run(
    tools: RobotTools, name: str, args: dict[str, Any], map_snapshot: Any = None
) -> Any:
    if name == "scan_scene":
        return scan_scene(tools, args, map_snapshot)
    if name == "make_twin":
        return make_twin(args)
    if name == "twin_view":
        return twin_view(args)
    if name == "twin_segment":
        return twin_segment(args)
    if name == "twin_infer":
        return twin_infer(args)
    if name == "twin_check":
        return twin_check(args)
    if name == "twin_info":
        return twin_info(args)
    raise AgentError(f"No tool {name}.")


def label(name: str, args: dict[str, Any]) -> str | None:
    twin = args.get("twin") or args.get("scan") or ""
    return {
        "scan_scene": "Scanning the work area",
        "make_twin": f"Making the twin of {twin}",
        "twin_view": f"Looking at view {args.get('view', 0)} of the twin",
        "twin_segment": f"Separating {args.get('name') or 'an item'} in the twin",
        "twin_infer": f"Inferring {args.get('op') or 'a part'} in the twin",
        "twin_check": "Checking the twin against the real views",
        "twin_info": "Reading the twin",
    }.get(name)


_XYZ = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_TWIN = {"type": "string", "description": "The twin's name (make_twin's)."}

TOOLS = (
    ("scan_scene",
     "Look at a region from many sides with both wrist cameras and the head camera, "
     "and keep every view. The arms move round it (guarded moves) and go to rest. "
     "More views (elevations_deg, azimuths_deg) cover more and take longer.",
     {"centre_cm": {**_XYZ, "description": "The region's middle (cm, as survey or "
                    "measure give points)."},
      "half_cm": {**_XYZ, "description": "Half its size (cm). Default [25, 25, 20]."},
      "name": {"type": "string"},
      "things": {"type": "array", "items": {"type": "string"},
                 "description": "Things to name, as you'd ask find for them."},
      "arms": {"type": "array", "items": {"type": "string", "enum": ["left", "right"]}},
      "standoff_cm": {"type": "number", "description": "Camera distance. Default 32."},
      "elevations_deg": {"type": "array", "items": {"type": "number"}},
      "azimuths_deg": {"type": "array", "items": {"type": "number"}}},
     ["centre_cm"]),
    ("make_twin",
     "Start a twin from a scan: the views registered to each other, fused into one "
     "textured surface, and a first guess at what is map and what are items, drawn "
     "on the head view.",
     {"scan": {"type": "string"}, "twin": {"type": "string"}}, ["scan"]),
    ("twin_view",
     "A captured view with the twin's segments drawn on it (pixels are that image's), "
     "or with check: true the last twin_check's real | twin | difference image.",
     {"twin": _TWIN, "view": {"type": "integer"}, "check": {"type": "boolean"}},
     ["twin", "view"]),
    ("twin_segment",
     "Change what the twin's items are. op: box2d (view, box [x1, y1, x2, y2] on that "
     "view: the thing inside), box3d (lo_cm, hi_cm), colour (colour, lo_cm, hi_cm), "
     "merge (segments), split (segment, point_cm, normal), to_map (segment), assign "
     "(segment, name, role item|map, kind, material), unassigned (pieces of the map "
     "that may be items).",
     {"twin": _TWIN, "op": {"type": "string"}, "view": {"type": "integer"},
      "box": {"type": "array", "items": {"type": "number"}}, "name": {"type": "string"},
      "segment": {"type": ["string", "integer"]},
      "segments": {"type": "array", "items": {"type": ["string", "integer"]}},
      "lo_cm": _XYZ, "hi_cm": _XYZ, "point_cm": _XYZ,
      "normal": {"type": "array", "items": {"type": "number"}},
      "colour": {"type": "string"}, "role": {"type": "string"}, "kind": {"type": "string"},
      "material": {"type": "string"}},
     ["twin", "op"]),
    ("twin_infer",
     "Add what no view saw, flagged as inferred with your reason and confidence (0-1), "
     "only where the scan has nothing. op: complete_box (segment, open_top), "
     "extend_plane (z_cm, lo_cm [x, y], hi_cm [x, y]), mirror (segment, point_cm, "
     "normal), fill (segment, material, fraction, kg), articulate (segment, kind "
     "hinge|slide, axis, anchor_cm, range), physics (segment, kg, friction, com_cm).",
     {"twin": _TWIN, "op": {"type": "string"}, "segment": {"type": ["string", "integer"]},
      "open_top": {"type": "boolean"}, "z_cm": {"type": "number"},
      "lo_cm": {"type": "array", "items": {"type": "number"}},
      "hi_cm": {"type": "array", "items": {"type": "number"}},
      "point_cm": _XYZ, "normal": {"type": "array", "items": {"type": "number"}},
      "material": {"type": "string"}, "fraction": {"type": "number"}, "kg": {"type": "number"},
      "friction": {"type": "number"}, "com_cm": _XYZ, "kind": {"type": "string"},
      "axis": {"type": "array", "items": {"type": "number"}}, "anchor_cm": _XYZ,
      "range": {"type": "array", "items": {"type": "number"}},
      "confidence": {"type": "number"}, "reason": {"type": "string"}},
     ["twin", "op"]),
    ("twin_check",
     "Texture the twin, split its parts into convex pieces, export it and render every "
     "captured pose: PSNR, SSIM and depth error overall, per view and per segment, with "
     "the worst view's real | twin | difference image. views: more views to save "
     "images of.",
     {"twin": _TWIN, "views": {"type": "array", "items": {"type": "integer"}}}, ["twin"]),
    ("twin_info",
     "The twin so far: each segment's name, role, kind, material, size, how much was "
     "seen, what was inferred (with reasons) and its physics.",
     {"twin": _TWIN}, ["twin"]),
)  # fmt: skip


def chat_tools(chat: Any, tool: Any, schema: Any) -> list[Any]:
    """The tools, for :func:`.chat.server_tools`."""

    def one(name: str, text: str, props: dict[str, Any], required: list[str]) -> Any:
        @tool(name, text, schema(props, required))
        async def go(args: dict[str, Any]) -> dict[str, Any]:
            snap = getattr(chat, "_map_snapshot", None)

            def work() -> Any:
                return run(chat.tools, name, args, map_snapshot=snap)

            if name in IMAGE_TOOLS:
                return await chat.image_tool(name, work)
            return await chat.run_tool(name, work)

        return go

    return [one(*spec) for spec in TOOLS]
