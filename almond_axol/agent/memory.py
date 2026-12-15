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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

# Most notes kept; a new one past this drops the oldest the agent wrote.
MAX_NOTES = 200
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
# Words too common to tell attempts apart.
_STOP_WORDS = frozenset(
    "the a an and or of to in on at for with from up it its is was this that "
    "then into by off as be".split()
)

APPROVED = "SKILL.md"
DRAFT = "DRAFT.md"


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

    @property
    def notes_path(self) -> Path:
        return self.root / "notes.json"

    @property
    def attempts_path(self) -> Path:
        return self.root / "attempts.jsonl"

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
        self, topic: str, text: str, *, author: str = "agent"
    ) -> dict[str, Any]:
        """Keep a note under ``topic``; the note as kept."""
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
            notes.append(note)
            while len(notes) > MAX_NOTES:
                # The oldest note the agent wrote goes first; the operator's stay.
                oldest = next(
                    (i for i, n in enumerate(notes) if n.get("author") != "operator"), 0
                )
                notes.pop(oldest)
            self._write_notes(notes)
        return note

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
        return Skill(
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
        self, name: str, description: str, steps: str, *, author: str = "agent"
    ) -> Skill:
        """Write a draft of skill ``name``: a new skill, a new version of
        its draft, or a new draft beside its approved version."""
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
        )

    # -- what the agent starts with --------------------------------------------------

    def prompt_section(self) -> str:
        """The notes and skills for the agent's instructions, the same text
        for the same files (sorted), or "" when there are none."""
        parts: list[str] = []
        notes = self.notes()[-PROMPT_NOTES:]
        lines, size = [], 0
        for n in sorted(notes, key=lambda n: (n["topic"].lower(), n["id"])):
            who = " (from the operator)" if n.get("author") == "operator" else ""
            line = f"- [{n['topic']}] {n['text']}{who} (note {n['id']})"
            size += len(line)
            if size > PROMPT_NOTE_CHARS:
                break
            lines.append(line)
        if lines:
            total = len(self.notes())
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
                "matches one:\n"
                + "\n".join(f"- {s.name}: {s.description}" for s in approved)
            )
        if drafts:
            parts.append(
                "Draft skills the operator hasn't approved yet:\n"
                + "\n".join(f"- {s.name}: {s.description}" for s in drafts)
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
