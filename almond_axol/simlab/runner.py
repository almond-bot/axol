"""Scripted baselines: a list of tool calls for a scene, run over some seeds.

::

    python -m almond_axol.simlab.runner desk --seeds 1 2 3

A script gets a ``call(tool, **arguments)`` that runs one of the agent's tools
as the driver does, and the scene's task. It may read what the tools return,
and nothing else: no script looks at the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

from .cli import SimlabError, ask, start, stop

Call = Callable[..., dict[str, Any]]


def desk(call: Call, task: str) -> None:
    """Survey what the task names, then one ``pick_and_place`` for each."""
    pairs = []
    for part in (
        task.removeprefix("Put ").rstrip(".").replace(" and the ", ", the ").split(", ")
    ):
        item, _, container = part.partition(" in the ")
        pairs.append((item.removeprefix("the "), container))
    things: list[dict[str, Any]] = [
        {"name": i, "words": i, "what": i.split()[-1], "looks": i} for i, _ in pairs
    ]
    things += [
        {"name": c, "words": c, "container": True}
        for c in dict.fromkeys(c for _, c in pairs)
    ]
    call("survey", things=things, fresh=True)
    for item, container in pairs:
        if not call("pick_and_place", item=item, container=container)["ok"]:
            call("go_to_rest")
            call("survey", things=[t for t in things if t["name"] in (item, container)])
            call("pick_and_place", item=item, container=container)
    call("go_to_rest")


def stack(call: Call, task: str) -> None:  # noqa: ARG001
    """Pick the red block by name and place it on the blue one."""
    call("look", camera="overhead")
    call("pick", camera="overhead", object="red block", approach="above")
    call("look", camera="overhead")
    call("place", camera="overhead", object="blue block", arm="left")
    call("go_to_rest")


SCRIPTS: dict[str, Callable[[Call, str], None]] = {"desk": desk, "stack": stack}


def run(
    scene: str, seed: int, *, name: str = "runner", **options: Any
) -> dict[str, Any]:
    """One run of ``scene``'s script; its score, with the calls it made."""
    task = start(name, scene, seed, options)["task"]
    calls: list[dict[str, Any]] = []

    def call(tool: str, **args: Any) -> dict[str, Any]:
        answer = ask(name, {"command": "tool", "name": tool, "args": args})
        calls.append({"tool": tool, "ok": answer["ok"], "s": answer.get("sim_seconds")})
        return answer

    try:
        SCRIPTS[scene](call, task)
        score = ask(name, {"command": "score"})
    finally:
        stop(name)
    return {**score, "calls": calls}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=sorted(SCRIPTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    o = p.parse_args()
    done = 0
    for seed in o.seeds:
        try:
            out = run(o.scene, seed)
        except SimlabError as exc:
            print(json.dumps({"seed": seed, "error": str(exc)}))
            continue
        done += bool(out["done"])
        print(json.dumps(out))
    print(f"{done} of {len(o.seeds)} done", file=sys.stderr)
    return 0 if done == len(o.seeds) else 1


if __name__ == "__main__":
    sys.exit(main())
