"""The simulator from a shell.

Start one scene, use the chat agent's tools on it, and check the result::

    python -m almond_axol.simlab start desk --seed 1
    python -m almond_axol.simlab task
    python -m almond_axol.simlab tools              # names and what they do
    python -m almond_axol.simlab tools pick_item    # one tool's arguments
    python -m almond_axol.simlab tool look '{"camera": "overhead"}'
    python -m almond_axol.simlab score
    python -m almond_axol.simlab reset desk --seed 2
    python -m almond_axol.simlab stop

``tool`` prints one JSON object: ``ok``, the ``result`` the agent gets, and
``images``, the files its pictures were saved in. A tool that refuses or fails
says so in ``result`` with ``ok`` false, and the exit code is 1.

Every simulator has a name (``--name``, or ``AXOL_SIMLAB``), so several can
run side by side. Its files are in ``<temp>/axol-simlab/<name>``: images,
``transcript.jsonl`` and ``server.log``.

The simulator runs on a MuJoCo of its own (:mod:`.runtime`), installed on first
use. The robot's pinned one isn't touched.

At a station (``solder``, ``wire``, ``printer``) the parts repeat::

    python -m almond_axol.simlab operator next      # the next identical part
    python -m almond_axol.simlab operator park 3    # the base parked again, 3 mm off

``score`` then has the first go and every one after it.

For debugging only, since no robot knows them: ``state`` (where everything
really is) and ``view`` (a picture from outside).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .runtime import RuntimeMissing, environment

START_S = 300.0


def folder_of(name: str) -> Path:
    base = os.environ.get("AXOL_SIMLAB_DIR")
    return (Path(base) if base else Path(tempfile.gettempdir()) / "axol-simlab") / name


class SimlabError(Exception):
    """A problem to show the caller in one line."""


def _session(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((folder / "session.json").read_text())
    except (OSError, ValueError):
        return {}


def _alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def ask(name: str, request: dict[str, Any], timeout: float = 660.0) -> dict[str, Any]:
    """One request to the simulator called ``name``, and its answer."""
    folder = folder_of(name)
    session = _session(folder)
    if not session or not _alive(session.get("pid")):
        raise SimlabError(
            f"No simulator {name!r} is running. Start one: python -m "
            "almond_axol.simlab start desk --seed 1"
        )
    link = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    link.settimeout(timeout)
    try:
        link.connect(str(folder / "socket"))
        link.sendall(json.dumps(request).encode() + b"\n")
        parts = []
        while chunk := link.recv(1 << 16):
            parts.append(chunk)
    except TimeoutError:
        raise SimlabError(f"The simulator didn't answer in {timeout:.0f} s.") from None
    except OSError as exc:
        raise SimlabError(
            f"The simulator can't be reached ({exc}). See {folder}/server.log."
        ) from None
    finally:
        link.close()
    if not parts:
        raise SimlabError(f"The simulator stopped. See {folder}/server.log.")
    return json.loads(b"".join(parts))


def stop(name: str) -> bool:
    """Stop the simulator called ``name``; False when none was running."""
    pid = _session(folder_of(name)).get("pid")
    if not _alive(pid):
        return False
    with contextlib.suppress(SimlabError):
        ask(name, {"command": "stop"}, timeout=10.0)
    end = time.monotonic() + 15.0
    while _alive(pid) and time.monotonic() < end:
        time.sleep(0.1)
    if _alive(pid):
        with contextlib.suppress(OSError):
            os.kill(int(pid), signal.SIGKILL)
    return True


def start(
    name: str, scene: str, seed: int, options: dict[str, Any], *,
    config: dict[str, Any] | None = None, mistakes: dict[str, Any] | None = None,
    keep_memory: bool = False,
    patches: list[str] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Start a simulator and wait until its tools work."""
    from .scenes import make_scene  # noqa: PLC0415

    # A bad scene or option is said here, not in a log.
    make_scene(scene, seed, **options)
    stop(name)
    folder = folder_of(name)
    home = folder / "home"
    if folder.exists():
        for old in folder.iterdir():
            if old == home and keep_memory:
                continue
            if old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
            else:
                old.unlink(missing_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    job = {
        "scene": scene, "seed": seed, "options": options, "config": config or {},
        "mistakes": mistakes or {},
        "patches": patches or [],
    }  # fmt: skip
    (folder / "job.json").write_text(json.dumps(job))
    env = {
        **os.environ,
        **environment(),
        # The agent keeps its notes, moves and heights in the home directory.
        "HOME": str(home),
        "ALMOND_HOME": str(home / ".almond"),
        "PYTHONUNBUFFERED": "1",
    }
    log = (folder / "server.log").open("w")
    process = subprocess.Popen(
        [sys.executable, "-m", "almond_axol.simlab", "--name", name, "_serve"],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
        cwd=str(folder), start_new_session=True,
    )  # fmt: skip
    end = time.monotonic() + START_S
    while time.monotonic() < end:
        session = _session(folder)
        if session.get("state") == "ready":
            return ask(name, {"command": "status"})
        if process.poll() is not None or session.get("state") == "failed":
            why = session.get("error") or "it ended at once"
            raise SimlabError(f"The simulator didn't start: {why}. See {log.name}.")
        time.sleep(0.2)
    process.kill()
    raise SimlabError(
        f"The simulator took over {START_S:.0f} s to start. See {log.name}."
    )


def _serve(name: str) -> None:
    """The simulator's own process."""
    import asyncio  # noqa: PLC0415
    import logging  # noqa: PLC0415

    # Before anything of the robot's: some of it keeps the clock it finds.
    from .clock import install, wall  # noqa: PLC0415

    install()
    # The server itself goes by the wall clock: it answers while time stands.
    asyncio.BaseEventLoop.time = lambda _self: wall()  # type: ignore[method-assign]

    from .patches import put_on  # noqa: PLC0415
    from .runtime import check  # noqa: PLC0415
    from .scenes import make_scene  # noqa: PLC0415
    from .segmenter import Mistakes  # noqa: PLC0415
    from .server import Simulator, serve  # noqa: PLC0415
    from .world import WorldConfig  # noqa: PLC0415

    check()
    # Many threads take turns here: a shorter turn keeps the physics steady.
    sys.setswitchinterval(0.001)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    folder = folder_of(name)
    job = json.loads((folder / "job.json").read_text())
    put_on(job.get("patches", []))

    def make() -> Simulator:
        scene = make_scene(job["scene"], job["seed"], **job["options"])
        config = WorldConfig(**{"seed": job["seed"], **job["config"]})
        return Simulator(scene, config, Mistakes(**job["mistakes"]), folder)

    asyncio.run(serve(make, folder))


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _pairs(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SimlabError(f"Give an option as name=value, not {item!r}.")
        out[key] = _value(value)
    return out


def _print(answer: Any) -> int:
    print(json.dumps(answer, indent=1, ensure_ascii=False))
    return 0 if not isinstance(answer, dict) or answer.get("ok", True) else 1


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m almond_axol.simlab",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--name", default=os.environ.get("AXOL_SIMLAB", "default"))
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    for verb, about in (
        ("start", "start a scene (stops the one running under this name)"),
        ("reset", "start over: another scene, seed or options"),
    ):
        s = sub.add_parser(verb, help=about)
        s.add_argument("scene", nargs="?" if verb == "reset" else None)
        s.add_argument("--seed", type=int)
        s.add_argument("--set", action="append", default=[], metavar="OPTION=VALUE",
                       help="a scene option, such as parts=1")  # fmt: skip
        s.add_argument("--robot", action="append", default=[], metavar="FIELD=VALUE",
                       help="a WorldConfig field, such as joint_zero_deg=0")  # fmt: skip
        s.add_argument("--vision", action="append", default=[], metavar="FIELD=VALUE",
                       help="a Mistakes field of the vision model, such as miss=0.2")  # fmt: skip
        s.add_argument(
            "--patch", action="append", default=[], metavar="NAME",
            help="a fix being tried (see patches.py), such as depth-coverage",
        )  # fmt: skip
        s.add_argument("--keep-memory", action="store_true",
                       help="keep the agent's notes, skills and measured heights")  # fmt: skip
    sub.add_parser("scenes", help="list the scenes and their options")
    s = sub.add_parser("tools", help="list the agent's tools, or show one")
    s.add_argument("tool", nargs="?")
    s.add_argument("--json", action="store_true", help="everything, schemas included")
    s = sub.add_parser("tool", help="run one of the agent's tools")
    s.add_argument("tool")
    s.add_argument("args", nargs="?", default="{}", help="its arguments as JSON, or -")
    s.add_argument("--timeout", type=float, default=600.0)
    sub.add_parser("task", help="what to do in this scene")
    sub.add_parser("score", help="check the task from the physics")
    sub.add_parser("status", help="how the simulator is doing")
    sub.add_parser("state", help="where everything really is (debugging only)")
    s = sub.add_parser("view", help="a picture from outside (debugging only)")
    s.add_argument("--at", type=float, nargs=3, metavar=("X", "Y", "Z"))
    s.add_argument("--distance", type=float)
    s.add_argument("--azimuth", type=float)
    s.add_argument("--elevation", type=float)
    s = sub.add_parser("wait", help="let time pass")
    s.add_argument("seconds", type=float)
    s = sub.add_parser("operator", help="what a person there could do")
    s.add_argument("action", choices=("next", "park", "hold", "grip-torque"))
    s.add_argument("value", nargs="?", type=float)
    sub.add_parser("interrupt", help="stop what moves, as the page's Stop")
    s = sub.add_parser("transcript", help="the calls so far")
    s.add_argument("--full", action="store_true")
    sub.add_parser("stop", help="stop the simulator")
    sub.add_parser("_serve")
    return p


def _start(name: str, o: argparse.Namespace) -> int:
    scene, seed, options = o.scene, o.seed, _pairs(o.set)
    if o.command == "reset":
        try:
            before = json.loads((folder_of(name) / "job.json").read_text())
        except (OSError, ValueError):
            before = {}
        if scene is None:
            scene = before.get("scene")
            if scene is None:
                raise SimlabError("Nothing to reset. Name a scene.")
            options = {**before.get("options", {}), **options}
        seed = before.get("seed") if seed is None else seed
    answer = start(
        name, scene, int(seed or 0), options, config=_pairs(o.robot),
        mistakes=_pairs(o.vision), keep_memory=o.keep_memory,
    )  # fmt: skip
    return _print(answer)


def _scenes() -> int:
    import importlib  # noqa: PLC0415

    from .scenes import SCENES  # noqa: PLC0415

    for key, (module, cls) in SCENES.items():
        mod = importlib.import_module(f"almond_axol.simlab.scenes.{module}")
        kind = getattr(mod, cls)
        doc = (kind.__doc__ or mod.__doc__ or "").strip()
        print(f"{key}\n  {doc}\n  options: {kind.options or 'none'}\n")
    return 0


def _tools(name: str, o: argparse.Namespace) -> int:
    answer = ask(name, {"command": "tools", "name": o.tool})
    if o.json or o.tool or not answer.get("ok"):
        return _print(answer)
    for t in answer["tools"]:
        first = t["description"].split(". ")[0].rstrip(".")
        args = ", ".join(
            k if k in t["schema"].get("required", []) else f"[{k}]"
            for k in t["schema"].get("properties", {})
        )
        print(f"{t['name']}({args})\n    {first}.")
    print("\n`tools <name>` shows one in full.")
    return 0


def _transcript(name: str, full: bool) -> int:
    path = folder_of(name) / "transcript.jsonl"
    if not path.exists():
        raise SimlabError("No calls yet.")
    for line in path.read_text().splitlines():
        call = json.loads(line)
        result = call.get("result")
        text = result if isinstance(result, str) else json.dumps(result)
        if not full and len(text) > 240:
            text = text[:240] + "..."
        mark = "ok" if call["ok"] else "FAILED"
        print(f"{call['n']:3d} {call['tool']} {json.dumps(call['args'])} "
              f"[{mark}, {call['seconds']} s]\n      {text}")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    o = _parser().parse_args(argv)
    name = o.name
    try:
        if o.command == "_serve":
            _serve(name)
            return 0
        if o.command in ("start", "reset"):
            return _start(name, o)
        if o.command == "scenes":
            return _scenes()
        if o.command == "stop":
            was = stop(name)
            print("Stopped." if was else "No simulator was running.")
            return 0
        if o.command == "tools":
            return _tools(name, o)
        if o.command == "transcript":
            return _transcript(name, o.full)
        if o.command == "task":
            print(ask(name, {"command": "status"})["task"])
            return 0
        if o.command == "tool":
            text = sys.stdin.read() if o.args == "-" else o.args
            try:
                args = json.loads(text)
            except ValueError as exc:
                raise SimlabError(
                    f"The arguments aren't JSON ({exc}): {text}"
                ) from None
            return _print(
                ask(
                    name,
                    {"command": "tool", "name": o.tool, "args": args,
                     "timeout": o.timeout},
                    timeout=o.timeout + 60.0,
                )
            )  # fmt: skip
        request = {k: v for k, v in vars(o).items() if v is not None and k != "name"}
        return _print(ask(name, request))
    except (SimlabError, RuntimeMissing, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stdout)
        return 2
    except KeyboardInterrupt:
        with contextlib.suppress(SimlabError):
            ask(name, {"command": "interrupt"}, timeout=20.0)
        return 130
