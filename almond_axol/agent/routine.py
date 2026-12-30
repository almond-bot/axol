"""A skill's routine: the tool calls that do its task again.

A skill's procedure is prose the agent reads and follows (:mod:`.memory`).
A routine is the same task as data: a list of steps, each one tool call,
which ``run_skill`` runs in order without a round trip to the model between
them. A routine repeats because its steps name things in words ("the black
box", a saved pose, a waypoint) and never a pixel: each run finds them
again.

The format, as the agent writes it and as it is kept (JSON)::

    {
      "inputs": {"object": "what to pick up, in a few words"},
      "steps": [
        {"tool": "go_to_pose", "args": {"name": "over the table"}},
        {"tool": "pick",
         "args": {"camera": "overhead", "object": "{object}"},
         "expect": {"holding": "yes"},
         "note": "the fingers close across its narrow side"},
        {"tool": "place",
         "args": {"camera": "overhead", "object": "tray", "arm": "$2.arm"}}
      ]
    }

- ``inputs`` are what a run is given, each with a line on what it is.
  ``{name}`` in a step's string argument stands for one. An argument that is
  only ``{name}`` takes the input as it is (a number stays a number).
- ``$N.key`` (the whole argument) stands for a value in step ``N``'s result,
  counting from 1; ``$2.arm`` is the arm step 2 picked with. Dots go into
  nested values and list positions.
- ``expect`` checks a step's result before the next step: each key is a path
  into the result, each value what it must be, or a list of the values it
  may be. A step that fails, or whose result isn't the expected one, ends
  the run there.

A step may also be a **loop**, for a task that is done over and over::

    {"repeat": "{count}", "as": "n", "steps": [
      {"tool": "wait_for", "args": {"camera": "overhead", "see": "bare wire"}},
      {"tool": "go_to_point", "args": {"station": "jig", "point": "joint {n}"}},
      {"tool": "find_station", "args": {"station": "jig", "check": true},
       "every": 10}
    ]}

- ``repeat`` is how many times: a number or an input. ``as`` names the round
  (from 1), used like an input in the loop's steps. Loops go into each other.
- ``every`` runs a step in every so-many-th round only.
- ``$N`` still counts the steps as they are written; inside a loop it is that
  step's newest result.

:func:`expand` makes the plain list of steps a run goes through, and
``from_step`` counts those. A step whose result has ``paused`` ends the run
there without failing: it waits for the operator.

Nothing here touches the robot: :func:`parse` checks a routine against the
tools it may call, :func:`fill` makes one step's arguments, and
:func:`unmet` checks a result. ``chat.py`` runs the steps.

``do_steps`` runs a list of steps the same way, once, in the reply that
gives them: a chunk of tool calls with no round trip to the model between
them. A chunk has no inputs, may use pixels (its images are still the
newest) and is short (:data:`MAX_CHUNK_STEPS`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any

# Most steps a routine has, and inputs it takes.
MAX_STEPS = 40
MAX_INPUTS = 8
# Most steps one do_steps chunk has.
MAX_CHUNK_STEPS = 12
# Most steps a routine's loops come to, and loops into each other.
MAX_EXPANDED = 3000
MAX_DEPTH = 3
# The longest routine as JSON (characters).
MAX_ROUTINE_CHARS = 12_000
# Tools a routine never calls: what the agent keeps and reads between
# tasks, and running or recording a task itself.
NOT_IN_ROUTINES = frozenset(
    {
        "remember",
        "recall",
        "forget",
        "past_attempts",
        "save_skill",
        "list_skills",
        "use_skill",
        "run_skill",
        "watch_operator",
        "save_pose",
        "do_steps",
        "teach_point",
        "teach_pattern",
        "run_station",
        "stations",
        "check_repeat",
    }
)
# Tools a do_steps chunk never calls: running or recording a task itself,
# and reading what was kept (the model reads that between chunks).
NOT_IN_CHUNKS = frozenset(
    {
        "do_steps",
        "run_skill",
        "watch_operator",
        "save_skill",
        "list_skills",
        "use_skill",
        "recall",
        "forget",
        "past_attempts",
        "run_station",
        "check_repeat",
    }
)

_INPUT = re.compile(r"\{([a-z][a-z0-9_]*)\}")
_WHOLE_INPUT = re.compile(r"^\{([a-z][a-z0-9_]*)\}$")
_REF = re.compile(r"^\$(\d+)((?:\.[A-Za-z0-9_]+)+)$")
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class RoutineProblem(ValueError):
    """Why a routine can't be kept or run, in a sentence the agent can act on."""


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    expect: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    number: int = 0
    """Which written step it is, from 1."""
    every: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"tool": self.tool, "args": self.args}
        if self.expect:
            out["expect"] = self.expect
        if self.note:
            out["note"] = self.note
        if self.every > 1:
            out["every"] = self.every
        return out


@dataclass(frozen=True)
class Loop:
    """Steps run over and over (see the module docs)."""

    times: int | str
    steps: tuple[Step | Loop, ...]
    name: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"repeat": self.times}
        if self.name:
            out["as"] = self.name
        out["steps"] = [s.to_dict() for s in self.steps]
        return out


@dataclass(frozen=True)
class Routine:
    steps: tuple[Step | Loop, ...]
    inputs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": dict(self.inputs),
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def _strings(value: Any) -> list[str]:
    """Every string inside ``value`` (dicts and lists walked)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def parse(
    raw: Any,
    tools: dict[str, dict[str, Any]] | None = None,
    *,
    chunk: bool = False,
) -> Routine:
    """The routine in ``raw`` (a dict, or its JSON), checked.

    ``tools`` maps each tool a routine may call to its input schema; with
    it, every step's tool and arguments are checked against the tool. Raises
    :class:`RoutineProblem` saying which step is wrong and how.

    ``chunk``: the steps are a ``do_steps`` chunk (see the module docs).
    """
    most = MAX_CHUNK_STEPS if chunk else MAX_STEPS
    what = "A chunk" if chunk else "A routine"
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise RoutineProblem(f"The routine isn't valid JSON: {exc}.") from None
    if isinstance(raw, list):
        raw = {"steps": raw}
    if not isinstance(raw, dict):
        raise RoutineProblem('A routine is {"inputs": {...}, "steps": [...]}.')
    unknown = set(raw) - {"inputs", "steps"}
    if unknown:
        raise RoutineProblem(
            f"A routine has inputs and steps, not {', '.join(sorted(unknown))}."
        )
    inputs_raw = raw.get("inputs") or {}
    if isinstance(inputs_raw, list):
        inputs_raw = {str(name): "" for name in inputs_raw}
    if not isinstance(inputs_raw, dict):
        raise RoutineProblem("inputs is an object: each input's name and what it is.")
    if len(inputs_raw) > MAX_INPUTS:
        raise RoutineProblem(f"A routine takes at most {MAX_INPUTS} inputs.")
    inputs: dict[str, str] = {}
    for name, about in inputs_raw.items():
        if not isinstance(name, str) or not _NAME.match(name):
            raise RoutineProblem(
                f"Input name {name!r}: use lower case letters, digits and _."
            )
        inputs[name] = " ".join(str(about or "").split())[:200]
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise RoutineProblem(f"{what} needs at least one step.")
    if _count(steps_raw) > most:
        raise RoutineProblem(f"{what} has at most {most} steps.")
    steps, _ = _steps(steps_raw, inputs, tools, chunk=chunk)
    routine = Routine(steps, inputs)
    if len(routine.to_json()) > MAX_ROUTINE_CHARS:
        raise RoutineProblem(
            f"Keep the routine under {MAX_ROUTINE_CHARS} characters of JSON."
        )
    return routine


def _count(items: list[Any]) -> int:
    return sum(
        _count(i["steps"])
        if isinstance(i, dict) and isinstance(i.get("steps"), list)
        else 1
        for i in items
    )


def _steps(
    items: list[Any],
    names: dict[str, str],
    tools: dict[str, dict[str, Any]] | None,
    *,
    chunk: bool = False,
    done: int = 0,
    depth: int = 0,
) -> tuple[tuple[Step | Loop, ...], int]:
    """``items`` checked, the first being written step ``done + 1``; and how
    many steps are written so far."""
    out: list[Step | Loop] = []
    for item in items:
        if not (isinstance(item, dict) and "repeat" in item):
            done += 1
            out.append(_step(done, item, names, tools, chunk=chunk))
            continue
        where = f"The loop before step {done + 1}"
        if chunk or depth >= MAX_DEPTH:
            raise RoutineProblem(
                "do_steps takes no loops. Save a skill with a routine instead."
                if chunk
                else f"{where}: at most {MAX_DEPTH} loops go into each other."
            )
        unknown = set(item) - {"repeat", "as", "steps"}
        if unknown:
            raise RoutineProblem(
                f"{where} has repeat, as and steps, not {', '.join(sorted(unknown))}."
            )
        times = item.get("repeat")
        whole = _WHOLE_INPUT.match(times) if isinstance(times, str) else None
        if whole is not None and whole.group(1) not in names:
            raise RoutineProblem(f"{where} repeats {times}, which isn't an input.")
        if whole is None and (
            isinstance(times, bool) or not isinstance(times, int) or times < 1
        ):
            raise RoutineProblem(f"{where}: repeat is a whole number or an input.")
        name = item.get("as") or ""
        if name and (not isinstance(name, str) or not _NAME.match(name)):
            raise RoutineProblem(f"{where}: as is a name in lower case letters.")
        if name in names:
            raise RoutineProblem(f"{where}: {name} is used already. Name it anew.")
        body = item.get("steps")
        if not isinstance(body, list) or not body:
            raise RoutineProblem(f"{where} needs at least one step.")
        inner = {**names, name: "the round"} if name else names
        steps, done = _steps(body, inner, tools, done=done, depth=depth + 1)
        out.append(Loop(times, steps, name))
    return tuple(out), done


def expand(routine: Routine, inputs: dict[str, Any] | None = None) -> tuple[Step, ...]:
    """The steps a run goes through, loops written out. A step's ``{name}`` of
    a loop is put in; inputs stay for :func:`fill`."""
    out: list[Step] = []

    def walk(items: tuple[Step | Loop, ...], names: dict[str, Any], turn: int) -> None:
        for item in items:
            if isinstance(item, Step):
                if turn % item.every == 0:
                    args = _bind(item.args, names) if names else item.args
                    expect = _bind(item.expect, names) if names else item.expect
                    out.append(replace(item, args=args, expect=expect))
                    if len(out) > MAX_EXPANDED:
                        raise RoutineProblem(
                            f"The loops come to over {MAX_EXPANDED} steps. Run "
                            "fewer rounds at a time."
                        )
                continue
            times = item.times
            if isinstance(times, str):
                name = _WHOLE_INPUT.match(times)
                assert name is not None
                times = (inputs or {}).get(name.group(1))
                if isinstance(times, float) and times.is_integer():
                    times = int(times)
                if isinstance(times, bool) or not isinstance(times, int) or times < 1:
                    raise RoutineProblem(
                        f"{name.group(1)} must be a whole number of rounds."
                    )
            for k in range(1, times + 1):
                walk(item.steps, {**names, item.name: k} if item.name else names, k)

    walk(routine.steps, {}, 0)
    return tuple(out)


def _bind(value: Any, names: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _bind(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_bind(v, names) for v in value]
    if not isinstance(value, str):
        return value
    whole = _WHOLE_INPUT.match(value)
    if whole is not None and whole.group(1) in names:
        return names[whole.group(1)]
    return _INPUT.sub(lambda m: str(names.get(m.group(1), m.group(0))), value)


def _step(
    n: int,
    item: Any,
    inputs: dict[str, str],
    tools: dict[str, dict[str, Any]] | None,
    *,
    chunk: bool = False,
) -> Step:
    if not isinstance(item, dict):
        raise RoutineProblem(f'Step {n} must be {{"tool": ..., "args": {{...}}}}.')
    every = item.get("every", 1)
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise RoutineProblem(f"Step {n}: every is a whole number of rounds.")
    unknown = set(item) - {"tool", "args", "expect", "note", "every"}
    if unknown:
        raise RoutineProblem(
            f"Step {n} has tool, args, expect and note, not "
            f"{', '.join(sorted(unknown))}."
        )
    tool = item.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        raise RoutineProblem(f"Step {n} doesn't say which tool to call.")
    tool = tool.strip().rsplit("__", 1)[-1]
    if tool in (NOT_IN_CHUNKS if chunk else NOT_IN_ROUTINES):
        what = "do_steps" if chunk else "a routine"
        raise RoutineProblem(f"Step {n}: {what} can't call {tool}.")
    args = item.get("args")
    args = {} if args is None else args
    if not isinstance(args, dict):
        raise RoutineProblem(f"Step {n}: args is an object of the tool's arguments.")
    expect = item.get("expect")
    expect = {} if expect is None else expect
    if not isinstance(expect, dict):
        raise RoutineProblem(
            f"Step {n}: expect is an object, each key a value in the result."
        )
    for text in _strings(args):
        for name in _INPUT.findall(text):
            if name not in inputs:
                raise RoutineProblem(
                    f"Step {n} uses {{{name}}}, which isn't one of the inputs "
                    f"({', '.join(inputs) or 'none'})."
                )
        ref = _REF.match(text)
        if text.startswith("$") and ref is None:
            raise RoutineProblem(
                f"Step {n}: write a value from an earlier step as $N.key, "
                f"such as $1.arm, not {text!r}."
            )
        if ref is not None and not (1 <= int(ref.group(1)) < n):
            raise RoutineProblem(
                f"Step {n} uses {text}, but only earlier steps have a result."
            )
    if tools is not None:
        schema = tools.get(tool)
        if schema is None:
            raise RoutineProblem(
                f"Step {n}: there is no tool called {tool}. A routine calls "
                f"{', '.join(sorted(tools))}."
            )
        props = schema.get("properties") or {}
        extra = set(args) - set(props)
        if extra:
            raise RoutineProblem(
                f"Step {n}: {tool} takes no {', '.join(sorted(extra))}. It takes "
                f"{', '.join(props) or 'no arguments'}."
            )
        missing = [k for k in schema.get("required") or [] if k not in args]
        if missing:
            raise RoutineProblem(f"Step {n}: {tool} needs {', '.join(missing)}.")
        for key, value in args.items():
            if not chunk and _is_pixel(key) and isinstance(value, (int, float)):
                raise RoutineProblem(
                    f"Step {n}: {key} is a pixel of one image, which the next "
                    "run won't have. Name the object in words instead "
                    '("object": "black box"), or take the pixel from an '
                    "earlier step ($N.fingers.0.0)."
                )
    note = " ".join(str(item.get("note") or "").split())[:300]
    return Step(tool=tool, args=args, expect=expect, note=note, number=n, every=every)


def _is_pixel(key: str) -> bool:
    return key in {"x", "y", "x1", "y1", "x2", "y2", "xa", "ya", "xb", "yb"}


def check_inputs(routine: Routine, given: dict[str, Any] | None) -> dict[str, Any]:
    """``given`` as the run's inputs. Raises when one is missing, isn't a
    word or a number, or isn't an input of the routine."""
    given = dict(given or {})
    unknown = set(given) - set(routine.inputs)
    if unknown:
        raise RoutineProblem(
            f"This skill takes {', '.join(routine.inputs) or 'no inputs'}, not "
            f"{', '.join(sorted(unknown))}."
        )
    missing = [k for k in routine.inputs if k not in given]
    if missing:
        about = "; ".join(f"{k}: {routine.inputs[k] or 'a value'}" for k in missing)
        raise RoutineProblem(f"This skill needs inputs. {about}.")
    for key, value in given.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise RoutineProblem(f"Input {key} must be words or a number.")
    return given


def lookup(result: Any, path: str) -> Any:
    """The value at ``path`` (``a.b.0``) in ``result``. Raises ``KeyError``
    when it isn't there."""
    value = result
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(path)
    return value


def fill(args: Any, inputs: dict[str, Any], results: list[Any]) -> Any:
    """``args`` with its inputs and earlier results put in. ``results`` are
    the earlier steps' results, in order. Raises :class:`RoutineProblem`
    when an earlier result doesn't have a value a step asks for."""
    if isinstance(args, dict):
        return {k: fill(v, inputs, results) for k, v in args.items()}
    if isinstance(args, list):
        return [fill(v, inputs, results) for v in args]
    if not isinstance(args, str):
        return args
    whole = _WHOLE_INPUT.match(args)
    if whole is not None:
        return inputs[whole.group(1)]
    ref = _REF.match(args)
    if ref is not None:
        n = int(ref.group(1))
        path = ref.group(2)[1:]
        if n > len(results):
            raise RoutineProblem(f"Step {n} has no result yet.")
        if results[n - 1] is None:
            raise RoutineProblem(
                f"Step {n} didn't run this time, so its {path} isn't known. "
                f'Give it to run_skill in results, as {{"{n}": {{"{path}": ...}}}}.'
            )
        try:
            return lookup(results[n - 1], path)
        except KeyError:
            raise RoutineProblem(
                f"Step {n}'s result has no {path}. It has: {_keys(results[n - 1])}."
            ) from None
    return _INPUT.sub(lambda m: str(inputs[m.group(1)]), args)


def _keys(result: Any) -> str:
    if isinstance(result, dict):
        return ", ".join(str(k) for k in result) or "nothing"
    return "no named values"


def unmet(expect: dict[str, Any], result: Any) -> str | None:
    """Why ``result`` isn't what a step expects, or None when it is."""
    for path, wanted in expect.items():
        try:
            got = lookup(result, str(path))
        except KeyError:
            return f"The result has no {path} (expected {json.dumps(wanted)})."
        allowed = wanted if isinstance(wanted, list) else [wanted]
        if str(path).rsplit(".", 1)[-1] == "holding":
            # Skills saved when holding was true or false.
            words = {True: "yes", False: "no"}
            allowed = [words[w] if isinstance(w, bool) else w for w in allowed]
            got = words[got] if isinstance(got, bool) else got
        if not any(_same(got, w) for w in allowed):
            want = " or ".join(json.dumps(w) for w in allowed)
            return f"{path} is {json.dumps(got)}, expected {want}."
    return None


def _same(got: Any, wanted: Any) -> bool:
    if isinstance(got, bool) or isinstance(wanted, bool):
        return got is wanted
    if isinstance(got, (int, float)) and isinstance(wanted, (int, float)):
        return abs(float(got) - float(wanted)) < 1e-9
    return got == wanted
