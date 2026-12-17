"""
axol agent.script: run an approved agent script on a running Axol.

    axol agent.script --list                         the scripts and their status
    axol agent.script NAME --input label="Cafe Jelly Estop" --input pull_cm=6

A script is Python the chat agent wrote (agent/scripts.py). It runs only
once you approved it on the Teleop page's agent Memory view, and its steps
show in the agent chat. Ctrl-C stops it. The command talks to ``axol serve``
on this computer unless --url names another.
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_URL = "https://localhost:8001"
# How often to check whether the run ended (s).
POLL_S = 1.0


def _request(
    url: str, path: str, method: str = "GET", body: dict[str, Any] | None = None
) -> Any:
    # axol serve uses a self-signed certificate.
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, context=context, timeout=30) as res:
            return json.loads(res.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read()).get("error") or str(exc)
        except ValueError:
            message = str(exc)
        raise SystemExit(message) from None
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Axol isn't answering at {url} ({exc.reason}). Start it, or give --url."
        ) from None


def parse_inputs(pairs: list[str]) -> dict[str, Any]:
    """``key=value`` pairs; a value that reads as JSON (a number, true, a
    list) is taken as that, anything else as text."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--input takes key=value, not {pair!r}.")
        try:
            out[key.strip()] = json.loads(value)
        except ValueError:
            out[key.strip()] = value
    return out


def _list(url: str) -> None:
    scripts = _request(url, "/api/agent/scripts").get("scripts", [])
    if not scripts:
        print("No scripts yet.")
        return
    for s in scripts:
        inputs = ", ".join(s.get("inputs") or {}) or "none"
        print(f"{s['name']}  [{s['status']}]  inputs: {inputs}")
        if s.get("description"):
            print(f"    {s['description']}")


def _run(url: str, name: str, inputs: dict[str, Any], wait: bool) -> int:
    quoted = urllib.parse.quote(name, safe="")
    _request(url, f"/api/agent/scripts/{quoted}/run", "POST", {"inputs": inputs})
    print(f"Running {name}. Its steps show in the agent chat. Ctrl-C stops it.")
    if not wait:
        return 0
    try:
        time.sleep(POLL_S)
        while _request(url, "/api/agent/status").get("busy"):
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        _request(url, "/api/agent/scripts/stop", "POST", {})
        print("Stopped.")
        return 130
    last = _request(url, f"/api/agent/scripts/{quoted}").get("last") or {}
    if last.get("finished"):
        print(f"{name} finished ({last.get('calls', 0)} tool calls).")
        return 0
    print(f"{name} stopped: {last.get('why') or 'see the agent chat.'}")
    return 1


def run(args: argparse.Namespace) -> None:
    if args.list or not args.name:
        _list(args.url)
        return
    code = _run(args.url, args.name, parse_inputs(args.input or []), not args.no_wait)
    if code:
        sys.exit(code)


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = subparsers.add_parser(
        "agent.script",
        help="Run an approved agent script on a running Axol, or list them.",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("name", nargs="?", help="The script to run.")
    p.add_argument(
        "--input",
        action="append",
        metavar="KEY=VALUE",
        help="An input for the script (repeat for each).",
    )
    p.add_argument("--list", action="store_true", help="List the scripts.")
    p.add_argument(
        "--url", default=DEFAULT_URL, help=f"Where axol serve runs ({DEFAULT_URL})."
    )
    p.add_argument(
        "--no-wait", action="store_true", help="Start it and return at once."
    )
    p.set_defaults(func=run)
