"""
axol version

Print the installed Axol version and channel, the newest release, and any
safety fixes the installed version lacks:

    axol version
    axol version --offline
    axol version --json

The release check is the self-updater's read-only ``git ls-remote`` (see
:mod:`almond_axol.serve.update`) and a fetch of the newest release's
``almond_axol/safety_fixes.json`` (see :mod:`almond_axol.safety_fixes`).
Nothing is installed. ``--offline`` skips both and prints only what is
installed. The command exits with status 2 when a safety fix is missing, so
a script can check a fleet.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .. import safety_fixes

# Exit status when the installed version lacks a safety fix.
SAFETY_EXIT_CODE = 2


def add_parser(subparsers) -> None:  # type: ignore[type-arg]
    """Register the ``version`` subcommand."""
    parser = subparsers.add_parser(
        "version",
        help=(
            "Show the installed version, the newest release and any safety "
            "fixes this install is missing."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Don't check for the newest release; print only what is installed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result as JSON.",
    )
    parser.set_defaults(func=run)


async def gather(*, offline: bool) -> dict[str, object]:
    """Everything the command prints, as one JSON-ready mapping."""
    # Imported here, not at module load: the CLI registers every command up
    # front, and the updater lives in the server package, whose import pulls
    # in the control panel stack. Every other `axol` command stays light.
    from ..serve.update import SelfUpdater

    updater = SelfUpdater(lambda: True)
    out: dict[str, object] = {
        "version": updater.version,
        "channel": updater.channel,
        "branch": updater.branch,
        "commit": updater.commit,
        "releaseInstall": updater.release_install,
        "offline": offline,
        # The newest release, or None when not checked or not reachable.
        "latestVersion": None,
        "updateAvailable": None,
        # Safety fixes the installed version lacks; None when an update is
        # available but the list could not be fetched.
        "safetyFixes": [],
    }
    if offline:
        return out
    latest = await updater.latest_release()
    if latest is None:
        return out
    tag, latest_version = latest
    out["latestVersion"] = latest_version
    current = safety_fixes.parse_version(updater.version or "")
    newest = safety_fixes.parse_version(latest_version)
    out["updateAvailable"] = (
        current is not None and newest is not None and newest > current
    )
    if not out["updateAvailable"]:
        return out
    fetched = await asyncio.to_thread(safety_fixes.fetch, updater.repo_url, tag)
    if fetched is None:
        out["safetyFixes"] = None
        return out
    out["safetyFixes"] = [
        fix.as_dict()
        for fix in safety_fixes.missing(fetched, updater.version, latest_version)
    ]
    return out


def format_lines(result: dict[str, object]) -> list[str]:
    """The human-readable report for :func:`gather`'s result."""
    version = result.get("version") or "unknown"
    channel = result.get("channel")
    if channel in ("main", "branch"):
        commit = str(result.get("commit") or "")[:7] or "unknown"
        where = f"{result.get('branch')} at {commit}"
    elif result.get("releaseInstall"):
        where = "release"
    else:
        where = "development checkout"
    lines = [f"Axol {version} ({where})"]
    latest = result.get("latestVersion")
    if result.get("offline"):
        pass
    elif latest is None:
        lines.append("Newest release: not checked (no connection to GitHub).")
    elif result.get("updateAvailable"):
        lines.append(f"Newest release: v{latest} (update available)")
    else:
        lines.append(f"Newest release: v{latest} (up to date)")
    fixes = [
        safety_fixes.SafetyFix(
            version=str(entry["version"]),
            title=str(entry["title"]),
            action=str(entry["action"]),
        )
        for entry in result.get("safetyFixes") or []
        if isinstance(entry, dict)
    ]
    warning = safety_fixes.warning_lines(fixes)
    if warning:
        lines.append("")
        lines.extend(warning)
    elif result.get("safetyFixes") is None:
        lines.append(
            "Safety fixes: not checked (could not fetch the list from GitHub)."
        )
    return lines


def run(args: argparse.Namespace) -> None:
    result = asyncio.run(gather(offline=args.offline))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n".join(format_lines(result)))
    if result.get("safetyFixes"):
        sys.exit(SAFETY_EXIT_CODE)
