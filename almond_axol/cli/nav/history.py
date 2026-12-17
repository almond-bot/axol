"""
axol nav.history

List the changes made to a map while the robot navigated on it (with
**Keep maps up to date** on), and its saved earlier versions. ``--undo``
puts back the version from before the newest change, and ``--restore``
puts back any saved version. Stop navigation on the map first.

Usage:
    axol nav.history office
    axol nav.history office --undo
    axol nav.history office --restore 20261211-140503
"""

from __future__ import annotations

import argparse
import time


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "nav.history", help="List a map's automatic changes, and undo them."
    )
    p.add_argument("map", help="Map name.")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--undo",
        action="store_true",
        help="Put back the version from before the newest change.",
    )
    group.add_argument(
        "--restore", metavar="VERSION", help="Put back this saved version."
    )
    p.set_defaults(func=run)


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))


def run(args: argparse.Namespace) -> None:
    from ...nav.mapping import list_maps, map_path
    from ...nav.upkeep import map_history, map_versions, restore_map, undo_last_change

    try:
        map_path(args.map)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.map not in list_maps():
        raise SystemExit(f"There is no saved map named {args.map}.")
    if args.undo:
        try:
            version = undo_last_change(args.map)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
        print(f"Put back version {version} of {args.map}.")
        return
    if args.restore:
        try:
            restore_map(args.map, args.restore)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
        print(f"Put back version {args.restore} of {args.map}.")
        return
    entries = map_history(args.map)
    if not entries:
        print(f"No automatic changes to {args.map} yet.")
    for e in entries:
        when = _when(float(e.get("time", 0)))
        if e.get("kind") == "restore":
            print(f"{when}  put back version {e.get('version')}")
        else:
            print(
                f"{when}  {e.get('added', 0)} cells added, {e.get('removed', 0)} "
                f"removed  (version before: {e.get('backup')})"
            )
    versions = map_versions(args.map)
    if versions:
        print("Saved versions, newest first: " + ", ".join(versions))
