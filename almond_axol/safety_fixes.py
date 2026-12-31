"""The releases that carry a safety fix, and which of them an install lacks.

``safety_fixes.json`` next to this module lists every release with a fix that
prevents injury or damage to the robot: one entry per fix, with the release
that first carries it, what could go wrong without it, and what to do until
the update is installed. It is the single place a safety fix is marked:

- The docs page ``docs/safety-fixes.mdx`` shows the same list to operators
  (``tests/test_safety_fixes.py`` keeps the two in step).
- A release's notes on GitHub start with a **Safety** section naming the fix.
- The self-updater (:mod:`almond_axol.serve.update`) fetches the newest
  release's copy of this file and reports the fixes the installed version
  lacks, so the control panel and the agent page can warn before the update,
  and ``axol serve`` logs the warning.
- ``axol version`` prints the same warning on the command line.

The file is fetched from the repository at the release tag rather than read
from the install: an older install cannot know about fixes released after it.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_PATH = Path(__file__).with_name("safety_fixes.json")
# Where the file lives in the repository, for the raw fetch.
REPO_PATH = "almond_axol/safety_fixes.json"
# Where a release's notes live.
RELEASES_URL = "https://github.com/almond-bot/axol/releases"
_FETCH_TIMEOUT_S = 10.0
_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)*)$")
_GITHUB_RE = re.compile(
    r"^(?:https?://|ssh://git@|git@)github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$"
)


@dataclass(frozen=True)
class SafetyFix:
    """One safety fix: the release that first carries it and what it prevents."""

    version: str
    title: str
    action: str
    pr: int | None = None

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    @property
    def url(self) -> str:
        """The release notes of the release that carries the fix."""
        return f"{RELEASES_URL}/tag/{self.tag}"

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "title": self.title,
            "action": self.action,
            "pr": self.pr,
            "url": self.url,
        }

    def line(self) -> str:
        """One line for a log or the terminal."""
        return f"{self.tag}: {self.title} {self.action}"


def parse_version(text: str) -> tuple[int, ...] | None:
    """``(0, 2, 59)`` for ``"0.2.59"`` or ``"v0.2.59"``; ``None`` otherwise."""
    match = _VERSION_RE.match(text.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def load(text: str) -> list[SafetyFix]:
    """The fixes in a ``safety_fixes.json`` document, oldest release first.

    Entries that don't have a release version, a title and an action are
    skipped, so a newer file with fields this version doesn't know still
    reads. Raises ``ValueError`` when the document is not a JSON object with
    a ``fixes`` list.
    """
    document = json.loads(text)
    if not isinstance(document, dict) or not isinstance(document.get("fixes"), list):
        raise ValueError("safety_fixes.json must be an object with a 'fixes' list")
    fixes: list[SafetyFix] = []
    for entry in document["fixes"]:
        if not isinstance(entry, dict):
            continue
        version = entry.get("version")
        title = entry.get("title")
        action = entry.get("action")
        if not (isinstance(version, str) and parse_version(version)):
            continue
        if not (
            isinstance(title, str) and title and isinstance(action, str) and action
        ):
            continue
        pr = entry.get("pr")
        fixes.append(
            SafetyFix(
                version=version.lstrip("v"),
                title=title,
                action=action,
                pr=pr if isinstance(pr, int) and not isinstance(pr, bool) else None,
            )
        )
    fixes.sort(key=lambda fix: parse_version(fix.version) or ())
    return fixes


def bundled() -> list[SafetyFix]:
    """The fixes this install knows about: its own copy of the file."""
    return load(DATA_PATH.read_text(encoding="utf-8"))


def raw_url(repo_url: str, ref: str) -> str | None:
    """Where to fetch the repository's copy of the file at ``ref``.

    Only GitHub repositories have a raw file URL; ``None`` for any other
    host, so a fork elsewhere skips the check instead of failing it.
    """
    match = _GITHUB_RE.match(repo_url.strip())
    if match is None:
        return None
    owner, name = match.groups()
    return f"https://raw.githubusercontent.com/{owner}/{name}/{ref}/{REPO_PATH}"


def fetch(
    repo_url: str, ref: str, *, timeout: float = _FETCH_TIMEOUT_S
) -> list[SafetyFix] | None:
    """The repository's list at ``ref``; ``None`` when it can't be fetched or read.

    A 404 is ``None`` too: every release since the file exists carries it,
    so a miss is a fork without the file or the raw host not yet serving a
    new tag, and the caller retries later rather than caching an empty list.
    """
    url = raw_url(repo_url, ref)
    if url is None:
        return None
    request = urllib.request.Request(url, headers={"User-Agent": "almond-axol"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException, ValueError):
        # HTTPError and URLError are OSErrors; a truncated body raises
        # IncompleteRead.
        return None
    try:
        return load(text)
    except ValueError:
        return None


def missing(
    fixes: list[SafetyFix],
    installed: str | None,
    latest: str | None = None,
) -> list[SafetyFix]:
    """The fixes an install at ``installed`` lacks, oldest first.

    A fix is missing when its release is newer than ``installed``. With
    ``latest`` (the newest release the updater offers), fixes in releases
    newer than that are left out: nothing installable carries them yet.
    Unknown versions match nothing.
    """
    current = parse_version(installed) if installed else None
    if current is None:
        return []
    ceiling = parse_version(latest) if latest else None
    out: list[SafetyFix] = []
    for fix in fixes:
        version = parse_version(fix.version)
        if version is None or version <= current:
            continue
        if ceiling is not None and version > ceiling:
            continue
        out.append(fix)
    return out


def warning_lines(fixes: list[SafetyFix]) -> list[str]:
    """What to print or log when an install lacks ``fixes``; empty when none."""
    if not fixes:
        return []
    count = "a safety fix" if len(fixes) == 1 else f"{len(fixes)} safety fixes"
    lines = [f"SAFETY: the installed version is missing {count}. Update Axol."]
    lines.extend(f"  {fix.line()}" for fix in fixes)
    lines.append(f"  Release notes: {RELEASES_URL}")
    return lines
