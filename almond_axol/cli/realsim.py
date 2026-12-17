"""
axol realsim.build / realsim.check / realsim.info / realsim.edit / realsim.truth

Turn a scan of a work area into a simulator twin, and check it. A scan is
taken by the chat agent's ``scan_scene`` tool (the arms move), on the robot or
in the simulator; these commands move nothing.

    axol realsim.build SCAN [--twin NAME]   build, check and save a twin
    axol realsim.check TWIN                 check a saved twin against its scan
    axol realsim.info TWIN                  its planes, objects and last check
    axol realsim.edit TWIN EDITS            apply edits (JSON list), check again
    axol realsim.truth TWIN SCENE [--seed]  compare with a simlab scene's truth

Scans and twins are kept under ~/.almond/realsim (AXOL_REALSIM_DIR moves
them). A twin loads in the simulator as the scene ``twin``:

    python -m almond_axol.simlab start twin --set twin=NAME
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def _print(out: Any) -> None:
    print(json.dumps(out, indent=1))


def _build(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415

    _print(pipeline.build(a.scan, twin=a.twin))


def _check(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415
    from ..realsim.model import Twin  # noqa: PLC0415

    twin = Twin.load(pipeline.twin_folder(a.twin) / "twin.json")
    _print(pipeline.check_saved(twin))


def _info(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415

    _print(pipeline.info(a.twin))


def _edit(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415

    edits = json.loads(a.edits)
    if isinstance(edits, dict):
        edits = [edits]
    _print(pipeline.edit(a.twin, edits))


def _truth(a: argparse.Namespace) -> None:
    from ..realsim import pipeline, validate  # noqa: PLC0415
    from ..realsim.model import Capture, Twin  # noqa: PLC0415

    twin = Twin.load(pipeline.twin_folder(a.twin) / "twin.json")
    capture = Capture.load(pipeline.capture_folder(twin.capture or a.twin))
    truth = validate.scene_truth(a.scene, a.seed)
    _print(validate.against_truth(twin, truth, capture.T_scene_base))


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``realsim.*`` commands."""

    def cmd(name: str, help_: str, func: Any) -> argparse.ArgumentParser:
        p = subparsers.add_parser(
            name, help=help_, description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )  # fmt: skip
        p.set_defaults(func=func)
        return p

    p = cmd(
        "realsim.build",
        "Build a simulator twin from a scan and check it. Nothing moves.",
        _build,
    )
    p.add_argument("scan", help="The scan's name (scan_scene) or its folder.")
    p.add_argument(
        "--twin", default=None, help="A name for the twin. Default: the scan's."
    )
    p = cmd("realsim.check", "Check a twin against its scan.", _check)
    p.add_argument("twin")
    p = cmd("realsim.info", "Show a twin's planes, objects and last check.", _info)
    p.add_argument("twin")
    p = cmd("realsim.edit", "Edit a twin's objects and check it again.", _edit)
    p.add_argument("twin")
    p.add_argument("edits", help='A JSON list of edits, such as \'[{"op": "rename", '
                   '"object": "object 2", "to": "yellow bin"}]\'.')  # fmt: skip
    p = cmd(
        "realsim.truth",
        "Compare a twin with where a simulator scene put things.",
        _truth,
    )
    p.add_argument("twin")
    p.add_argument("scene", help="The simlab scene the scan was taken in.")
    p.add_argument("--seed", type=int, default=0)
