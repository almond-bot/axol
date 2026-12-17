"""
axol realsim.agent / realsim.make / realsim.check / realsim.info / realsim.truth

Turn a scan of a work area into a simulator twin that looks and behaves like
the real place. A scan is taken by the chat agent's ``scan_scene`` tool (the
arms move), on the robot or in the simulator; these commands move nothing.

    axol realsim.agent SCAN [--twin NAME]   the chat agent makes the twin: it
                                            separates and names the items,
                                            infers what no view saw, checks
                                            and fixes it, and reports what is
                                            measured and what it inferred
    axol realsim.make SCAN [--twin NAME]    the plain build, no agent: fused,
                                            textured and checked as scanned
    axol realsim.check TWIN                 export and check a twin again
    axol realsim.info TWIN                  its segments, measured and inferred
    axol realsim.truth TWIN SCENE [--seed]  a twin against a simlab scene's truth

The agent uses the model and API key the Teleop page's chat is set to.
Scans and twins are kept under ~/.almond/realsim (AXOL_REALSIM_DIR moves them).
Building a twin needs the realsim extra. A twin loads in the simulator:

    python -m almond_axol.simlab start twin --set twin=NAME
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def _print(out: Any) -> None:
    print(json.dumps(out, indent=1, default=str))


def _agent(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415

    _print(pipeline.agent(a.scan, a.twin))


def _make(a: argparse.Namespace) -> None:
    from ..realsim import pipeline  # noqa: PLC0415

    _print(pipeline.make(a.scan, a.twin))


def _check(a: argparse.Namespace) -> None:
    from ..realsim import build  # noqa: PLC0415
    from ..realsim.twin import Work  # noqa: PLC0415

    work = Work.load(a.twin)
    build.export(work)
    _print(build.check(work, save_views=(0,)))


def _info(a: argparse.Namespace) -> None:
    from ..realsim.twin import Work  # noqa: PLC0415

    _print(Work.load(a.twin).summary())


def _truth(a: argparse.Namespace) -> None:
    from ..realsim import truth  # noqa: PLC0415
    from ..realsim.twin import Work  # noqa: PLC0415

    work = Work.load(a.twin)
    surfaces = truth.scene_surfaces(a.scene, a.seed)
    _print(truth.compare(work, surfaces, work.capture.T_scene_base))


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``realsim.*`` commands."""

    def cmd(name: str, help_: str, func: Any) -> argparse.ArgumentParser:
        p = subparsers.add_parser(
            name, help=help_, description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )  # fmt: skip
        p.set_defaults(func=func)
        return p

    for name, help_, func in (
        (
            "realsim.agent",
            "Have the chat agent make a simulator twin of a scan. Nothing moves.",
            _agent,
        ),
        (
            "realsim.make",
            "Build a simulator twin of a scan without the agent. Nothing moves.",
            _make,
        ),
    ):
        p = cmd(name, help_, func)
        p.add_argument("scan", help="The scan's name (scan_scene) or its folder.")
        p.add_argument("--twin", default=None, help="A name for the twin.")
    p = cmd(
        "realsim.check", "Export a twin and check it against its scan again.", _check
    )
    p.add_argument("twin")
    p = cmd("realsim.info", "Show a twin's segments, measured and inferred.", _info)
    p.add_argument("twin")
    p = cmd(
        "realsim.truth",
        "Compare a twin with where a simulator scene put things.",
        _truth,
    )
    p.add_argument("twin")
    p.add_argument("scene", help="The simlab scene the scan was taken in.")
    p.add_argument("--seed", type=int, default=0)
