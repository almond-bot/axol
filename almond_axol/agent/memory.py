"""What the robot agent keeps between tasks: notes, past attempts and skills.

Everything lives in plain files in the agent's folder (``~/.almond/agent``
on the robot, :func:`~almond_axol.utils.paths.almond_path`), so an operator
can read it and a bad file never stops the agent: a file that can't be read
counts as empty, and only the operator's own changes report a problem.

**Notes** (``notes.json``) are short lessons, each under a topic: an object
("black box"), a place ("HQ desk") or a task. The agent writes them with
``remember``; the operator adds and deletes them on the chat's **Memory**
view. A new conversation starts with them in the agent's instructions
(:meth:`AgentMemory.prompt_section`).

**Attempts** (``attempts.jsonl``) are every tool call the agent made: the
operator's task, the tool, its arguments and a short result, one JSON line
each, and a line for how each reply ended. ``past_attempts`` finds the
earlier tries at a task.

**Skills** (``skills/<slug>/``) are procedures the agent wrote down after a
task that worked, as a ``SKILL.md`` with front matter. The agent only ever
writes ``DRAFT.md``; the operator approves a draft (it becomes ``SKILL.md``)
or deletes the skill. A new draft of an approved skill waits beside it until
the operator approves it, and the agent keeps using the approved one.

A skill may carry a **routine** (:mod:`.routine`): its steps as tool calls
that ``run_skill`` runs in order (``ROUTINE.json`` approved, ``DRAFT.json``
beside a draft). Each run adds a line to the skill's ``runs.jsonl`` (did it
finish, and where it stopped), so a skill shows how often it works.

**Poses** (``poses.json``) are arm poses kept by name: both arms' joint
angles, the grippers' openings and the lift's height, as ``save_pose`` read
them. ``go_to_pose`` goes back to one, joint for joint, so a task can start
from the same pose every time.

**While a task runs.** The agent doesn't only write at the end. The tools
keep what they learn as they go (:meth:`AgentMemory.learn`: a short note
under a key, so the same lesson is kept once and the newest wins), and each
message from the operator starts with the notes, poses and skills that
match its words (:meth:`AgentMemory.brief`).

**Setups.** A note or pose carries the setup it was learned on
(:func:`.workspace.stamp`: the robot's model, gripper and wrist camera, the
lift's height, and where the base stood on the map). On another setup, or
with the base somewhere else, it is shown as a hint to verify, not a fact.

**Software versions.** A note also carries the software it was written on
(:attr:`AgentMemory.version`). What the agent wrote about a tool that failed
(:func:`about_a_failure`) may be a bug that an update fixed: on another
version, the notes the tools kept by themselves are left out, and the agent's
own say that the software changed since.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

# Most notes kept; a new one past this drops the oldest the agent wrote.
MAX_NOTES = 200
# Most notes the tools keep by themselves (learn); past this the oldest of
# them goes.
MAX_LEARNED = 30
# What a message's brief carries at most: notes, poses, skills, characters.
BRIEF_NOTES = 12
BRIEF_POSES = 6
BRIEF_SKILLS = 5
BRIEF_CHARS = 4000
# Longest note text and topic (characters).
MAX_NOTE_CHARS = 500
MAX_TOPIC_CHARS = 60
# Notes the agent's instructions carry at most (the newest), and their
# characters at most; past these, it reads the rest with recall.
PROMPT_NOTES = 60
PROMPT_NOTE_CHARS = 12_000
# Attempt lines kept, and the file size (bytes) that trims it back to them.
ATTEMPTS_KEPT = 2000
ATTEMPTS_TRIM_BYTES = 3_000_000
# How much of a tool's arguments and result an attempt line keeps (chars).
ATTEMPT_ARGS_CHARS = 400
ATTEMPT_RESULT_CHARS = 600
# Most skills, and the longest skill name, description and procedure (chars).
MAX_SKILLS = 50
MAX_SKILL_NAME_CHARS = 60
MAX_SKILL_DESCRIPTION_CHARS = 300
MAX_SKILL_STEPS_CHARS = 8000
# Run lines kept per skill.
RUNS_KEPT = 200
# Most poses, and the longest pose name (chars).
MAX_POSES = 50
MAX_POSE_NAME_CHARS = 40
# Words too common to tell attempts apart.
_STOP_WORDS = frozenset(
    "the a an and or of to in on at for with from up it its is was this that "
    "then into by off as be".split()
)
# Words of a task that say what to do, not what with: they match everything.
_TASK_VERBS = frozenset(
    "pick put place move take get grab bring them all please go do can you "
    "now again continue".split()
)

OUTDATED = (
    " (the robot's software changed since: this may work now, so try the tool first)"
)

APPROVED = "SKILL.md"
DRAFT = "DRAFT.md"
ROUTINE = "ROUTINE.json"
DRAFT_ROUTINE = "DRAFT.json"
RUNS = "runs.jsonl"


# What makes a note one about a tool that failed: a tool's name (or what the
# agent calls one), and a word for failing.
_TOOLS = re.compile(
    r"\b(servo_to|pick_item|pick_and_place|place_in|line_up|align|grasp|survey|"
    r"pick|place|go_to_rest|set_gripper|move_gripper|matcher|matching|"
    r"contact guard|vision model)\b",
    re.IGNORECASE,
)
_FAILED = re.compile(
    r"(refused|fail|stopped on|stops on|missed|misses|no match|couldn't|could not|"
    r"can't|cannot|doesn't work|didn't work|unreliable|only the|wrong|recorded as)",
    re.IGNORECASE,
)


def about_a_failure(note: dict[str, Any]) -> bool:
    """Whether ``note`` is the agent's own about a tool that failed."""
    if note.get("author") == "operator":
        return False
    if str(note.get("key") or "").startswith("refused:"):
        return True
    text = str(note.get("text", ""))
    return bool(_TOOLS.search(text) and _FAILED.search(text))


class MemoryProblem(ValueError):
    """A change that can't be made, in a sentence the reader can act on."""


@dataclass(frozen=True)
class Skill:
    """One skill: its approved procedure and any draft waiting for the
    operator."""

    slug: str
    name: str
    description: str
    approved: str | None
    """The approved procedure (markdown), or None before the operator approves one."""
    draft: str | None
    """A draft waiting for the operator, or None."""
    draft_description: str | None
    created: str | None
    updated: str | None
    author: str | None
    routine: dict[str, Any] | None = None
    """The approved routine (:mod:`.routine`), or None: the agent follows
    the procedure by hand."""
    draft_routine: dict[str, Any] | None = None
    """The routine of the draft waiting for the operator, or None."""
    runs: int = 0
    """How many times ``run_skill`` ran the routine."""
    worked: int = 0
    """How many of those runs finished every step."""
    last_failure: str | None = None
    """Where the newest run that stopped early stopped, or None."""

    @property
    def status(self) -> str:
        """``approved``, ``draft``, or ``revised`` (approved, with a new
        draft waiting)."""
        if self.approved is None:
            return "draft"
        return "revised" if self.draft is not None else "approved"

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "approved": self.approved,
            "draft": self.draft,
            "draftDescription": self.draft_description,
            "created": self.created,
            "updated": self.updated,
            "author": self.author,
            "routine": self.routine,
            "draftRoutine": self.draft_routine,
            "runs": self.runs,
            "worked": self.worked,
            "lastFailure": self.last_failure,
        }


def slug(name: str) -> str:
    """A skill's folder name: lower case words joined by dashes."""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return words[:MAX_SKILL_NAME_CHARS].strip("-")


def _stamp(t: float | None = None) -> str:
    return time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t)
    )


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    """A skill file's front matter and its body."""
    if not text.startswith("---\n"):
        return {}, text.strip()
    end = text.find("\n---", 4)
    if end < 0:
        return {}, text.strip()
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    body = text[end + 4 :]
    return meta, body.lstrip("\n").strip()


def _skill_file(meta: dict[str, str], body: str) -> str:
    keys = ("name", "description", "status", "author", "created", "updated")
    head = "\n".join(f"{k}: {_one_line(meta[k])}" for k in keys if meta.get(k))
    return f"---\n{head}\n---\n\n{body.strip()}\n"


class AgentMemory:
    """The agent's notes, attempts and skills in ``root`` (module docs).

    Reading never raises: a missing or broken file counts as empty. Changes
    raise :class:`MemoryProblem` with a sentence to show, or ``OSError``
    when the disk refuses.
    """

    def __init__(self, root: Path, *, clock: Any = time.time) -> None:
        self.root = Path(root)
        self._clock = clock
        self._lock = threading.Lock()
        self.version: Callable[[], str | None] = lambda: None
        """The robot's software version now (``axol serve`` sets it); None:
        not known, and no note counts as from another one."""

    def _version(self) -> str | None:
        try:
            return self.version()
        except Exception:  # noqa: BLE001 - a note without its version
            return None

    def outdated(self, note: dict[str, Any]) -> bool:
        """Whether ``note`` is about a tool's failure on another version."""
        now = self._version()
        return now is not None and note.get("version") != now and about_a_failure(note)

    def age(self, note: dict[str, Any]) -> str:
        """What to add to a note the agent reads: "" or that the software
        changed since it was written."""
        return OUTDATED if self.outdated(note) else ""

    def _current(self) -> list[dict[str, Any]]:
        """The notes to act on: without what the tools kept of failures on
        another version."""
        return [n for n in self.notes() if not (n.get("key") and self.outdated(n))]

    @property
    def notes_path(self) -> Path:
        return self.root / "notes.json"

    @property
    def attempts_path(self) -> Path:
        return self.root / "attempts.jsonl"

    @property
    def poses_path(self) -> Path:
        return self.root / "poses.json"

    @property
    def skills_dir(self) -> Path:
        return self.root / "skills"

    # -- notes -------------------------------------------------------------------

    def _read_notes(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.notes_path.read_text())
        except (OSError, ValueError):
            return []
        notes = data.get("notes") if isinstance(data, dict) else None
        if not isinstance(notes, list):
            return []
        out = []
        for n in notes:
            if (
                isinstance(n, dict)
                and isinstance(n.get("id"), int)
                and isinstance(n.get("topic"), str)
                and isinstance(n.get("text"), str)
            ):
                out.append(n)
        return out

    def _write_notes(self, notes: list[dict[str, Any]]) -> None:
        _write_atomic(self.notes_path, json.dumps({"notes": notes}, indent=1))

    def notes(self) -> list[dict[str, Any]]:
        """Every note, oldest first."""
        with self._lock:
            return self._read_notes()

    def remember(
        self,
        topic: str,
        text: str,
        *,
        author: str = "agent",
        setup: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> dict[str, Any]:
        """Keep a note under ``topic``; the note as kept. ``setup`` is the
        setup it was learned on (:func:`.workspace.stamp`). ``key`` marks a
        note a tool keeps by itself (:meth:`learn`)."""
        topic, text = _one_line(topic), str(text).strip()
        if not topic:
            raise MemoryProblem("Give the note a topic: an object, a place or a task.")
        if not text:
            raise MemoryProblem("The note is empty.")
        if len(topic) > MAX_TOPIC_CHARS:
            raise MemoryProblem(f"Keep the topic under {MAX_TOPIC_CHARS} characters.")
        if len(text) > MAX_NOTE_CHARS:
            raise MemoryProblem(f"Keep a note under {MAX_NOTE_CHARS} characters.")
        with self._lock:
            notes = self._read_notes()
            note = {
                "id": max((n["id"] for n in notes), default=0) + 1,
                "topic": topic,
                "text": text,
                "author": "operator" if author == "operator" else "agent",
                "created": _stamp(self._clock()),
            }
            version = self._version()
            if version:
                note["version"] = version
            if setup:
                note["setup"] = dict(setup)
            if key:
                note["key"] = key
                # The same lesson again: the newest replaces it.
                notes = [n for n in notes if n.get("key") != key]
                learned = [i for i, n in enumerate(notes) if n.get("key")]
                for i in reversed(learned[: max(0, len(learned) - MAX_LEARNED + 1)]):
                    notes.pop(i)
            notes.append(note)
            while len(notes) > MAX_NOTES:
                # The oldest note the agent wrote goes first; the operator's stay.
                oldest = next(
                    (i for i, n in enumerate(notes) if n.get("author") != "operator"), 0
                )
                notes.pop(oldest)
            self._write_notes(notes)
        return note

    def learn(
        self,
        topic: str,
        text: str,
        *,
        key: str,
        setup: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Keep a short note a tool learned by itself, under ``key``: a note
        with the same key is replaced, and only the newest
        :data:`MAX_LEARNED` of them stay. Never raises: None when it
        couldn't be kept."""
        try:
            return self.remember(
                _one_line(topic)[:MAX_TOPIC_CHARS] or "task",
                _one_line(text)[:MAX_NOTE_CHARS],
                setup=setup,
                key=_one_line(key)[:120],
            )
        except Exception:  # noqa: BLE001 - a lesson never stops the agent
            _logger.warning("agent: keeping a lesson failed", exc_info=True)
            return None

    def recall(self, topic: str | None = None) -> list[dict[str, Any]]:
        """The notes whose topic or text has ``topic``'s words, or all of
        them; sorted by topic."""
        notes = self.notes()
        words = _words(topic or "")
        if words:
            notes = [n for n in notes if _matches(f"{n['topic']} {n['text']}", words)]
        return sorted(notes, key=lambda n: (n["topic"].lower(), n["id"]))

    def forget(self, note_id: int, *, author: str | None = None) -> bool:
        """Delete note ``note_id``. With ``author``, only a note that author
        wrote; raises :class:`MemoryProblem` for another's. False when there
        is no such note."""
        with self._lock:
            notes = self._read_notes()
            for i, n in enumerate(notes):
                if n["id"] != int(note_id):
                    continue
                if author is not None and n.get("author", "agent") != author:
                    raise MemoryProblem(
                        "The operator wrote that note. Only the operator can delete it."
                    )
                notes.pop(i)
                self._write_notes(notes)
                return True
        return False

    # -- attempts ------------------------------------------------------------------

    def log_attempt(
        self,
        *,
        turn: str,
        task: str,
        tool: str,
        args: dict[str, Any] | None,
        result: str | None,
        failed: bool,
    ) -> None:
        """Add one tool call to the attempt log. Never raises."""
        try:
            line = {
                "at": round(float(self._clock()), 3),
                "turn": turn,
                "task": _one_line(task)[:300],
                "tool": tool,
                "args": _short_json(args or {}, ATTEMPT_ARGS_CHARS),
                "result": _one_line(result or "")[:ATTEMPT_RESULT_CHARS],
                "failed": bool(failed),
            }
            self._append(line)
        except Exception:  # noqa: BLE001 - the log never stops the agent
            _logger.warning("agent: logging an attempt failed", exc_info=True)

    def log_end(self, *, turn: str, task: str, reply: str, stopped: bool) -> None:
        """Add how a reply to the operator ended. Never raises."""
        try:
            self._append(
                {
                    "at": round(float(self._clock()), 3),
                    "turn": turn,
                    "task": _one_line(task)[:300],
                    "end": _one_line(reply)[:ATTEMPT_RESULT_CHARS],
                    "stopped": bool(stopped),
                }
            )
        except Exception:  # noqa: BLE001 - the log never stops the agent
            _logger.warning("agent: logging a reply failed", exc_info=True)

    def _append(self, line: dict[str, Any]) -> None:
        path = self.attempts_path
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(json.dumps(line) + "\n")
            try:
                big = path.stat().st_size > ATTEMPTS_TRIM_BYTES
            except OSError:
                big = False
            if big:
                kept = path.read_text().splitlines()[-ATTEMPTS_KEPT:]
                _write_atomic(path, "\n".join(kept) + "\n")

    def attempts(self) -> list[dict[str, Any]]:
        """Every logged line, oldest first (broken lines left out)."""
        with self._lock:
            try:
                text = self.attempts_path.read_text()
            except OSError:
                return []
        out = []
        for raw in text.splitlines():
            with contextlib.suppress(ValueError):
                line = json.loads(raw)
                if isinstance(line, dict) and isinstance(line.get("turn"), str):
                    out.append(line)
        return out[-ATTEMPTS_KEPT:]

    def past_attempts(
        self, query: str = "", limit: int = 20, *, skip_turn: str | None = None
    ) -> str:
        """The earlier tries whose task, tool, arguments or result have
        ``query``'s words, as text: the newest task first, each task's calls
        in order, at most ``limit`` calls. ``skip_turn`` leaves out the
        reply that asks."""
        limit = max(1, min(int(limit), 100))
        words = _words(query)
        turns: dict[str, list[dict[str, Any]]] = {}
        for line in self.attempts():
            if line["turn"] != skip_turn:
                turns.setdefault(line["turn"], []).append(line)
        picked: list[list[dict[str, Any]]] = []
        for lines in reversed(list(turns.values())):
            text = " ".join(
                f"{ln.get('task', '')} {ln.get('tool', '')} {ln.get('args', '')} "
                f"{ln.get('result', '')} {ln.get('end', '')}"
                for ln in lines
            )
            if not words or _matches(text, words):
                picked.append(lines)
        if not picked:
            return (
                "No earlier attempts match that."
                if words
                else "No earlier attempts yet."
            )
        out: list[str] = []
        shown = 0
        for lines in picked:
            if shown >= limit:
                break
            first = lines[0]
            when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(first["at"]))
            out.append(f'Task "{first.get("task", "")}" ({when}):')
            for ln in lines:
                if shown >= limit:
                    out.append("  ...")
                    break
                if "end" in ln:
                    how = "stopped by the operator" if ln.get("stopped") else "ended"
                    out.append(f"  {how}: {ln['end']}")
                    continue
                mark = "FAILED " if ln.get("failed") else ""
                out.append(
                    f"  - {ln.get('tool')} {ln.get('args', '')} -> {mark}{ln.get('result', '')}"
                )
                shown += 1
        return "\n".join(out)

    # -- skills ----------------------------------------------------------------------

    def _skill(self, folder: Path) -> Skill | None:
        approved = draft = None
        meta_a: dict[str, str] = {}
        meta_d: dict[str, str] = {}
        with contextlib.suppress(OSError):
            meta_a, approved = _front_matter((folder / APPROVED).read_text())
        with contextlib.suppress(OSError):
            meta_d, draft = _front_matter((folder / DRAFT).read_text())
        if approved is None and draft is None:
            return None
        meta = meta_a if approved is not None else meta_d
        runs, worked, last_failure = _run_stats(folder / RUNS)
        return Skill(
            routine=_read_routine(folder / ROUTINE) if approved is not None else None,
            draft_routine=(
                _read_routine(folder / DRAFT_ROUTINE) if draft is not None else None
            ),
            runs=runs,
            worked=worked,
            last_failure=last_failure,
            slug=folder.name,
            name=meta.get("name") or folder.name.replace("-", " "),
            description=meta.get("description", ""),
            approved=approved,
            draft=draft,
            draft_description=meta_d.get("description") if draft is not None else None,
            created=meta.get("created"),
            updated=(meta_d if draft is not None else meta).get("updated"),
            author=meta.get("author"),
        )

    def skills(self) -> list[Skill]:
        """Every skill, by name."""
        with self._lock:
            try:
                folders = sorted(p for p in self.skills_dir.iterdir() if p.is_dir())
            except OSError:
                return []
            found = [self._skill(p) for p in folders]
        return sorted((s for s in found if s is not None), key=lambda s: s.name.lower())

    def skill(self, name: str) -> Skill | None:
        key = slug(name)
        if not key:
            return None
        with self._lock:
            return self._skill(self.skills_dir / key)

    def save_skill(
        self,
        name: str,
        description: str,
        steps: str,
        *,
        author: str = "agent",
        routine: dict[str, Any] | None = None,
    ) -> Skill:
        """Write a draft of skill ``name``: a new skill, a new version of
        its draft, or a new draft beside its approved version. ``routine``
        is the draft's routine (:meth:`.routine.Routine.to_dict`, already
        checked), or None for a skill the agent follows by hand."""
        name, description, steps = (
            _one_line(name),
            _one_line(description),
            str(steps).strip(),
        )
        key = slug(name)
        if not key:
            raise MemoryProblem("Give the skill a name of a few words.")
        if len(name) > MAX_SKILL_NAME_CHARS:
            raise MemoryProblem(
                f"Keep the name under {MAX_SKILL_NAME_CHARS} characters."
            )
        if not description:
            raise MemoryProblem("Say in one sentence when to use the skill.")
        if len(description) > MAX_SKILL_DESCRIPTION_CHARS:
            raise MemoryProblem(
                f"Keep the description under {MAX_SKILL_DESCRIPTION_CHARS} characters."
            )
        if not steps:
            raise MemoryProblem("Write the steps that worked.")
        if len(steps) > MAX_SKILL_STEPS_CHARS:
            raise MemoryProblem(
                f"Keep the steps under {MAX_SKILL_STEPS_CHARS} characters."
            )
        folder = self.skills_dir / key
        now = _stamp(self._clock())
        with self._lock:
            known = self._skill(folder)
            if known is None:
                try:
                    count = sum(1 for p in self.skills_dir.iterdir() if p.is_dir())
                except OSError:
                    count = 0
                if count >= MAX_SKILLS:
                    raise MemoryProblem(
                        f"There are {MAX_SKILLS} skills already. Ask the operator "
                        "to delete some on the Memory view."
                    )
            meta = {
                "name": name,
                "description": description,
                "status": "draft",
                "author": "operator" if author == "operator" else "agent",
                "created": known.created if known and known.created else now,
                "updated": now,
            }
            _write_atomic(folder / DRAFT, _skill_file(meta, steps))
            if routine is None:
                with contextlib.suppress(FileNotFoundError):
                    (folder / DRAFT_ROUTINE).unlink()
            else:
                _write_atomic(folder / DRAFT_ROUTINE, json.dumps(routine, indent=2))
            saved = self._skill(folder)
        assert saved is not None
        return saved

    def approve_skill(self, name: str) -> Skill:
        """The operator approves skill ``name``'s draft: it becomes the
        skill the agent uses."""
        folder = self.skills_dir / slug(name)
        with self._lock:
            try:
                meta, body = _front_matter((folder / DRAFT).read_text())
            except OSError:
                known = self._skill(folder)
                if known is None:
                    raise MemoryProblem("There is no skill with that name.") from None
                raise MemoryProblem("That skill has no draft to approve.") from None
            meta["status"] = "approved"
            meta["updated"] = _stamp(self._clock())
            _write_atomic(folder / APPROVED, _skill_file(meta, body))
            # The draft's routine becomes the skill's; a draft without one
            # leaves a skill the agent follows by hand.
            try:
                os.replace(folder / DRAFT_ROUTINE, folder / ROUTINE)
            except FileNotFoundError:
                with contextlib.suppress(FileNotFoundError):
                    (folder / ROUTINE).unlink()
            with contextlib.suppress(FileNotFoundError):
                (folder / DRAFT).unlink()
            saved = self._skill(folder)
        assert saved is not None
        return saved

    def delete_skill(self, name: str) -> bool:
        """The operator deletes skill ``name`` (its draft too). False when
        there is no such skill."""
        key = slug(name)
        if not key:
            return False
        folder = self.skills_dir / key
        with self._lock:
            if not folder.is_dir():
                return False
            shutil.rmtree(folder)
        return True

    def use_skill(self, name: str) -> str:
        """Skill ``name``'s procedure for the agent to follow."""
        skill = self.skill(name)
        if skill is None:
            names = ", ".join(s.name for s in self.skills()) or "none yet"
            raise MemoryProblem(f"No skill called {name!r}. Skills: {names}.")
        if skill.approved is not None:
            text = f"Skill: {skill.name}\nWhen: {skill.description}\n\n{skill.approved}"
            text += _routine_text(skill.routine, skill, draft=False)
            if skill.draft is not None:
                text += (
                    "\n\n(A newer draft of this skill waits for the operator. "
                    "Follow the approved steps above.)"
                )
            return text
        return (
            f"Skill: {skill.name} (draft: the operator hasn't approved it; follow "
            "it only with care and tell the operator you are using a draft)\n"
            f"When: {skill.description}\n\n{skill.draft}"
            + _routine_text(skill.draft_routine, skill, draft=True)
        )

    def routine_of(self, name: str, *, draft: bool = False) -> dict[str, Any]:
        """Skill ``name``'s routine to run: the approved one, or with
        ``draft`` the one waiting for the operator (to try it out)."""
        skill = self.skill(name)
        if skill is None:
            names = ", ".join(s.name for s in self.skills()) or "none yet"
            raise MemoryProblem(f"No skill called {name!r}. Skills: {names}.")
        if draft:
            if skill.draft is None:
                raise MemoryProblem(f"{skill.name} has no draft to try.")
            routine = skill.draft_routine
        else:
            if skill.approved is None:
                raise MemoryProblem(
                    f"The operator hasn't approved {skill.name} yet. To try "
                    "your draft once, run it with draft true and tell the "
                    "operator it is a draft."
                )
            routine = skill.routine
        if routine is None:
            raise MemoryProblem(
                f"{skill.name} has no routine to run. Read it with use_skill "
                "and follow its steps, or save it again with a routine."
            )
        return routine

    def log_run(
        self,
        name: str,
        *,
        ok: bool,
        steps: int,
        stopped_at: int | None = None,
        message: str = "",
        inputs: dict[str, Any] | None = None,
        draft: bool = False,
    ) -> None:
        """Add one run of skill ``name``'s routine to its record. Never
        raises."""
        folder = self.skills_dir / slug(name)
        try:
            line = json.dumps(
                {
                    "at": round(float(self._clock()), 3),
                    "ok": bool(ok),
                    "steps": int(steps),
                    "stopped_at": stopped_at,
                    "message": _one_line(message)[:ATTEMPT_RESULT_CHARS],
                    "inputs": _short_json(inputs or {}, ATTEMPT_ARGS_CHARS),
                    "draft": bool(draft),
                }
            )
            with self._lock:
                if not folder.is_dir():
                    return
                path = folder / RUNS
                try:
                    kept = path.read_text().splitlines()
                except OSError:
                    kept = []
                kept = (kept + [line])[-RUNS_KEPT:]
                _write_atomic(path, "\n".join(kept) + "\n")
        except Exception:  # noqa: BLE001 - the record never stops the agent
            _logger.warning("agent: recording a skill's run failed", exc_info=True)

    # -- poses -------------------------------------------------------------------------

    def poses(self) -> dict[str, dict[str, Any]]:
        """Every kept pose by name (a broken file counts as none)."""
        with self._lock:
            return self._read_poses()

    def _read_poses(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.poses_path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            str(k): v
            for k, v in data.items()
            if isinstance(v, dict) and isinstance(v.get("arms"), dict)
        }

    def pose(self, name: str) -> dict[str, Any]:
        """The pose kept as ``name``."""
        poses = self.poses()
        key = _pose_key(name)
        for known, pose in poses.items():
            if _pose_key(known) == key:
                return {"name": known, **pose}
        names = ", ".join(sorted(poses)) or "none yet"
        raise MemoryProblem(f"No pose called {name!r}. Poses: {names}.")

    def save_pose(
        self, name: str, pose: dict[str, Any], *, author: str = "agent"
    ) -> dict[str, Any]:
        """Keep ``pose`` (``arms``: each arm's joint angles in radians,
        ``grip``, ``lift``) as ``name``, replacing a pose of that name."""
        name = _one_line(name)
        key = _pose_key(name)
        if not key:
            raise MemoryProblem("Give the pose a name of a few words.")
        if len(name) > MAX_POSE_NAME_CHARS:
            raise MemoryProblem(
                f"Keep the name under {MAX_POSE_NAME_CHARS} characters."
            )
        with self._lock:
            poses = self._read_poses()
            same = [k for k in poses if _pose_key(k) == key]
            if not same and len(poses) >= MAX_POSES:
                raise MemoryProblem(
                    f"There are {MAX_POSES} poses already. Ask the operator to "
                    "delete some on the Memory view."
                )
            for k in same:
                del poses[k]
            poses[name] = {
                **pose,
                "saved": _stamp(self._clock()),
                "author": "operator" if author == "operator" else "agent",
            }
            _write_atomic(self.poses_path, json.dumps(poses, indent=2))
            return {"name": name, **poses[name]}

    def delete_pose(self, name: str) -> bool:
        """The operator deletes pose ``name``. False when there is none."""
        key = _pose_key(name)
        with self._lock:
            poses = self._read_poses()
            same = [k for k in poses if _pose_key(k) == key]
            if not same:
                return False
            for k in same:
                del poses[k]
            _write_atomic(self.poses_path, json.dumps(poses, indent=2))
        return True

    # -- what the agent starts with --------------------------------------------------

    def brief(self, task: str, setup: dict[str, Any] | None = None) -> str:
        """What the agent kept that matches ``task``'s words, to start a
        message with: notes, poses and skills, each marked as a hint to
        verify when it was learned on another setup than ``setup``. "" when
        nothing matches."""
        from .workspace import hint  # noqa: PLC0415

        stems = _stems(task)
        if not stems:
            return ""
        parts: list[str] = []
        lines: list[str] = []
        for n in reversed(self._current()):
            topic, text = _stems(n["topic"]), _stems(n["text"])
            if not (stems & topic or len(stems & text) >= 2):
                continue
            who = " (from the operator)" if n.get("author") == "operator" else ""
            flag = self.age(n) + ("" if who else hint(n.get("setup"), setup))
            lines.append(f"- [{n['topic']}] {n['text']}{who} (note {n['id']}){flag}")
            if len(lines) >= BRIEF_NOTES:
                break
        if lines:
            parts.append("Notes:\n" + "\n".join(lines))
        lines = []
        for name, pose in sorted(self.poses().items(), key=lambda kv: kv[0].lower()):
            about = pose.get("for") if isinstance(pose.get("for"), dict) else {}
            words = _stems(f"{name} {about.get('container', '')}")
            if not stems & words:
                continue
            what = (
                f", above the opening of {about['container']} for the "
                f"{about.get('arm')} arm"
                if about.get("container")
                else ""
            )
            lines.append(f"- {name}{what}{hint(pose.get('setup'), setup)}")
            if len(lines) >= BRIEF_POSES:
                break
        if lines:
            parts.append("Poses for go_to_pose:\n" + "\n".join(lines))
        lines = []
        for s in self.skills():
            if not (stems & _stems(s.name) or len(stems & _stems(s.description)) >= 2):
                continue
            routine = s.routine if s.approved is not None else s.draft_routine
            lines.append(_skill_line(s, routine) + f" ({s.status})")
            if len(lines) >= BRIEF_SKILLS:
                break
        if lines:
            parts.append("Skills:\n" + "\n".join(lines))
        if not parts:
            return ""
        head = (
            "Memory that matches this task. Read it before you act. An entry "
            "marked as a hint was learned on another setup: verify it first."
        )
        return (head + "\n" + "\n".join(parts))[:BRIEF_CHARS]

    def prompt_section(self, setup: dict[str, Any] | None = None) -> str:
        """The notes and skills for the agent's instructions, the same text
        for the same files (sorted), or "" when there are none. With
        ``setup`` (the setup now), a note the agent learned on another one
        is marked as a hint to verify."""
        from .workspace import hint  # noqa: PLC0415

        parts: list[str] = []
        current = self._current()
        notes = current[-PROMPT_NOTES:]
        lines, size = [], 0
        for n in sorted(notes, key=lambda n: (n["topic"].lower(), n["id"])):
            who = " (from the operator)" if n.get("author") == "operator" else ""
            flag = self.age(n)
            flag += "" if who or setup is None else hint(n.get("setup"), setup)
            line = f"- [{n['topic']}] {n['text']}{who} (note {n['id']}){flag}"
            size += len(line)
            if size > PROMPT_NOTE_CHARS:
                break
            lines.append(line)
        if lines:
            total = len(current)
            more = (
                f"\n({total - len(lines)} more: call recall with a topic.)"
                if total > len(lines)
                else ""
            )
            parts.append(
                "Notes you kept from earlier tasks. Check them before you act; "
                "they can be wrong:\n" + "\n".join(lines) + more
            )
        skills = self.skills()
        approved = [s for s in skills if s.approved is not None]
        drafts = [s for s in skills if s.approved is None]
        if approved:
            parts.append(
                "Skills the operator approved. Call use_skill before a task that "
                "matches one; run_skill runs one that has a routine:\n"
                + "\n".join(_skill_line(s, s.routine) for s in approved)
            )
        if drafts:
            parts.append(
                "Draft skills the operator hasn't approved yet:\n"
                + "\n".join(_skill_line(s, s.draft_routine) for s in drafts)
            )
        poses = self.poses()
        if poses:
            parts.append(
                "Arm poses kept by name, for go_to_pose: "
                + ", ".join(sorted(poses, key=str.lower))
                + "."
            )
        if not parts:
            return ""
        return "\n\n" + "\n\n".join(parts) + "\n"


def _words(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9_.]+", text.lower())
        if len(w) > 1 and w not in _STOP_WORDS
    ]


def _stems(text: str) -> set[str]:
    """``text``'s telling words without a plural's s ("resistors" and
    "resistor" are one), for matching a task to what was kept."""
    out = set()
    for w in _words(text):
        if w in _TASK_VERBS or w.isdigit():
            continue
        if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def _matches(text: str, words: list[str]) -> bool:
    """Whether ``text`` has at least half of ``words`` (at least one)."""
    low = text.lower()
    hits = sum(1 for w in words if w in low)
    return hits >= max(1, (len(words) + 1) // 2)


def _short_json(value: Any, limit: int) -> str:
    try:
        text = json.dumps(value, separators=(",", ":"), sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _pose_key(name: str) -> str:
    return " ".join(str(name).lower().split())


def _read_routine(path: Path) -> dict[str, Any] | None:
    """A kept routine, or None when there is none or it can't be read."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None
    return data


def _run_stats(path: Path) -> tuple[int, int, str | None]:
    """How many runs a skill's record has, how many finished, and where the
    newest one that stopped early stopped."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return 0, 0, None
    runs = worked = 0
    last_failure = None
    for raw in lines:
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(line, dict):
            continue
        runs += 1
        if line.get("ok"):
            worked += 1
            last_failure = None
        else:
            at = line.get("stopped_at")
            where = f"step {at}: " if isinstance(at, int) else ""
            last_failure = f"{where}{line.get('message') or 'stopped'}"
    return runs, worked, last_failure


def _record(skill: Skill) -> str:
    """A skill's runs in a few words, or "" before any."""
    if not skill.runs:
        return ""
    text = f"ran {skill.runs} times, finished {skill.worked}"
    if skill.last_failure:
        text += f"; the last run stopped at {skill.last_failure}"
    return text


def _skill_line(skill: Skill, routine: dict[str, Any] | None) -> str:
    line = f"- {skill.name}: {skill.description}"
    if routine is None:
        return line
    inputs = ", ".join(routine.get("inputs") or {})
    line += f" (routine{': inputs ' + inputs if inputs else ''}"
    record = _record(skill)
    return line + (f"; {record})" if record else ")")


def _routine_text(routine: dict[str, Any] | None, skill: Skill, *, draft: bool) -> str:
    """What use_skill adds about a skill's routine."""
    if routine is None:
        return ""
    how = (
        "run_skill runs it with draft true, to try it" if draft else "run_skill runs it"
    )
    text = f"\n\nRoutine ({how}):\n{json.dumps(routine, indent=2)}"
    record = _record(skill)
    if record:
        text += f"\nSo far it {record}."
    return text
