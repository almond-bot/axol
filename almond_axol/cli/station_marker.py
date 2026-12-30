"""
axol station.marker

Make a page of markers to print and stick on a fixture, so the chat agent finds
the fixture again after the robot drove away (``agent/locate.py``).

Usage:
    axol station.marker                        # markers 0 to 3, 30 mm, markers.pdf
    axol station.marker 7 8 --size 40 --out jig.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "station.marker", help="Make a page of markers to stick on a fixture."
    )
    p.add_argument(
        "numbers", nargs="*", type=int, default=[0, 1, 2, 3],
        help="Which markers (0 to 49). Use each number once in a room.",
    )  # fmt: skip
    p.add_argument(
        "--size", type=float, default=30.0,
        help="Width of the black square in mm (15 to 120, default 30).",
    )  # fmt: skip
    p.add_argument(
        "--out", type=Path, default=Path("markers.pdf"),
        help="The file to write, .pdf or .png (default markers.pdf).",
    )  # fmt: skip
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    from ..agent.locate import marker_sheet
    from ..agent.robot import AgentError

    try:
        path = marker_sheet(args.out, args.numbers or [0, 1, 2, 3], args.size)
    except AgentError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        f"Wrote {path}. Print it at 100% on matte paper and check that the line at "
        "the bottom is 100 mm long. Stick each marker flat on the fixture."
    )
