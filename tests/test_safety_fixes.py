"""The list of releases with a safety fix, and the warnings built from it.

Covers ``almond_axol/safety_fixes.json`` (well formed, in step with the docs
page and the release tags), the helpers in :mod:`almond_axol.safety_fixes`
and the ``axol version`` command.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from almond_axol import safety_fixes
from almond_axol.cli import version as version_cmd
from almond_axol.serve import update

REPO = Path(__file__).resolve().parents[1]
DOCS_PAGE = REPO / "docs" / "safety-fixes.mdx"


def _fix(
    version: str, title: str = "Something could go wrong."
) -> safety_fixes.SafetyFix:
    return safety_fixes.SafetyFix(version=version, title=title, action="Take care.")


class TestBundledList:
    def test_the_file_is_well_formed_and_sorted(self) -> None:
        document = json.loads(safety_fixes.DATA_PATH.read_text())
        entries = document["fixes"]
        fixes = safety_fixes.bundled()
        assert len(fixes) == len(entries), (
            "every entry must have a version, title and action"
        )
        assert [f.version for f in fixes] == [e["version"] for e in entries], (
            "keep the file oldest first"
        )
        for entry, fix in zip(entries, fixes, strict=True):
            assert set(entry) == {"version", "pr", "title", "action"}, entry
            assert re.fullmatch(r"\d+\.\d+\.\d+", fix.version), fix
            assert fix.title.endswith("."), fix
            assert fix.action.endswith("."), fix
            assert isinstance(fix.pr, int), fix
        versions = [safety_fixes.parse_version(f.version) for f in fixes]
        assert versions == sorted(set(versions)), "one entry per fix, oldest first"

    def test_the_lift_fix_is_marked(self) -> None:
        by_pr = {fix.pr: fix for fix in safety_fixes.bundled()}
        assert 563 in by_pr
        assert by_pr[563].version == "0.2.59"
        assert "lift" in by_pr[563].title.lower()

    def test_the_docs_page_lists_every_fix(self) -> None:
        page = DOCS_PAGE.read_text()
        rows = [line for line in page.splitlines() if line.startswith("| v")]
        listed = {row.split("|")[1].strip() for row in rows}
        assert listed == {fix.tag for fix in safety_fixes.bundled()}
        for fix in safety_fixes.bundled():
            assert f"/pull/{fix.pr}" in page, f"link #{fix.pr} from the docs page"

    def test_the_bundled_version_is_not_behind_the_list(self) -> None:
        # A fix must name a release that exists, or the one being cut.
        newest = max(
            safety_fixes.parse_version(f.version) or () for f in safety_fixes.bundled()
        )
        installed = safety_fixes.parse_version(update.installed_version() or "0")
        assert installed is not None
        assert newest <= installed


class TestHelpers:
    def test_load_skips_malformed_entries_and_sorts(self) -> None:
        text = json.dumps(
            {
                "fixes": [
                    {
                        "version": "v0.3.1",
                        "title": "Later.",
                        "action": "Update.",
                        "pr": 9,
                    },
                    {
                        "version": "0.2.59",
                        "title": "Earlier.",
                        "action": "Update.",
                        "pr": True,
                    },
                    {"version": "nope", "title": "Bad version.", "action": "Update."},
                    {"version": "0.2.60", "title": "", "action": "No title."},
                    {"version": "0.2.61", "title": "No action."},
                    "not an entry",
                ]
            }
        )
        fixes = safety_fixes.load(text)
        assert [(f.version, f.pr) for f in fixes] == [("0.2.59", None), ("0.3.1", 9)]
        assert fixes[0].tag == "v0.2.59"
        assert fixes[0].url.endswith("/releases/tag/v0.2.59")
        assert fixes[0].as_dict()["url"] == fixes[0].url
        for bad in ("[]", '{"fixes": {}}', "42"):
            with pytest.raises(ValueError):
                safety_fixes.load(bad)

    def test_raw_url_only_for_github(self) -> None:
        assert (
            safety_fixes.raw_url("https://github.com/almond-bot/axol", "v0.3.0")
            == "https://raw.githubusercontent.com/almond-bot/axol/v0.3.0/almond_axol/safety_fixes.json"
        )
        assert safety_fixes.raw_url("https://github.com/fork/axol.git", "main") == (
            "https://raw.githubusercontent.com/fork/axol/main/almond_axol/safety_fixes.json"
        )
        assert safety_fixes.raw_url("git@github.com:fork/axol.git", "main") is not None
        assert safety_fixes.raw_url("ssh://git@github.com/fork/axol.git", "main") == (
            "https://raw.githubusercontent.com/fork/axol/main/almond_axol/safety_fixes.json"
        )
        assert safety_fixes.raw_url("https://gitlab.example/axol.git", "main") is None

    def test_fetch_reads_the_file_and_fails_soft(self, monkeypatch) -> None:
        payload = json.dumps(
            {
                "fixes": [
                    {
                        "version": "0.2.59",
                        "title": "Lift.",
                        "action": "Wait.",
                        "pr": 563,
                    }
                ]
            }
        ).encode()

        class _Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()

        seen: list[str] = []

        def urlopen(request, timeout):
            seen.append(request.full_url)
            return _Response(payload)

        monkeypatch.setattr(safety_fixes.urllib.request, "urlopen", urlopen)
        fixes = safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.3.0")
        assert fixes is not None and [f.pr for f in fixes] == [563]
        assert seen == [
            "https://raw.githubusercontent.com/almond-bot/axol/v0.3.0/almond_axol/safety_fixes.json"
        ]

        def not_found(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

        monkeypatch.setattr(safety_fixes.urllib.request, "urlopen", not_found)
        assert (
            safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.2.1") is None
        )

        def server_error(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 503, "Busy", {}, None)

        monkeypatch.setattr(safety_fixes.urllib.request, "urlopen", server_error)
        assert (
            safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.3.0") is None
        )

        def truncated(request, timeout):
            raise http.client.IncompleteRead(b"{")

        monkeypatch.setattr(safety_fixes.urllib.request, "urlopen", truncated)
        assert (
            safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.3.0") is None
        )

        def offline(request, timeout):
            raise urllib.error.URLError("no route")

        monkeypatch.setattr(safety_fixes.urllib.request, "urlopen", offline)
        assert (
            safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.3.0") is None
        )

        monkeypatch.setattr(
            safety_fixes.urllib.request,
            "urlopen",
            lambda r, timeout: _Response(b"not json"),
        )
        assert (
            safety_fixes.fetch("https://github.com/almond-bot/axol", "v0.3.0") is None
        )
        assert safety_fixes.fetch("https://gitlab.example/axol", "v0.3.0") is None

    def test_missing_picks_fixes_between_installed_and_latest(self) -> None:
        fixes = [_fix("0.2.30"), _fix("0.2.59"), _fix("0.3.1")]
        assert [f.version for f in safety_fixes.missing(fixes, "0.2.58")] == [
            "0.2.59",
            "0.3.1",
        ]
        assert [f.version for f in safety_fixes.missing(fixes, "0.2.58", "0.3.0")] == [
            "0.2.59"
        ]
        assert safety_fixes.missing(fixes, "0.2.59") == [_fix("0.3.1")]
        assert safety_fixes.missing(fixes, "0.3.1") == []
        assert safety_fixes.missing(fixes, None) == []
        assert safety_fixes.missing(fixes, "dev") == []
        assert [f.version for f in safety_fixes.missing(fixes, "v0.2.1")] == [
            "0.2.30",
            "0.2.59",
            "0.3.1",
        ]

    def test_warning_lines(self) -> None:
        assert safety_fixes.warning_lines([]) == []
        one = safety_fixes.warning_lines([_fix("0.2.59", "The lift could twist.")])
        assert (
            one[0]
            == "SAFETY: the installed version is missing a safety fix. Update Axol."
        )
        assert one[1] == "  v0.2.59: The lift could twist. Take care."
        assert one[-1].startswith(
            "  Release notes: https://github.com/almond-bot/axol/releases"
        )
        two = safety_fixes.warning_lines([_fix("0.2.52"), _fix("0.2.59")])
        assert "missing 2 safety fixes" in two[0]
        assert len(two) == 4


class TestVersionCommand:
    @pytest.fixture
    def install(self, monkeypatch):
        """A release install at 0.2.58 whose repository's newest release is v0.3.0."""
        monkeypatch.setattr(update, "installed_origin", lambda: None)
        monkeypatch.setattr(update, "installed_channel", lambda: "release")
        monkeypatch.setattr(update, "installed_branch", lambda: None)
        monkeypatch.setattr(update, "installed_from_index", lambda: True)
        monkeypatch.setattr(update, "installed_version", lambda: "0.2.58")
        monkeypatch.setattr(update, "installed_commit", lambda: None)
        monkeypatch.setattr(update.shutil, "which", lambda name: f"/bin/{name}")

        state = {"latest": ("v0.3.0", "0.3.0"), "fetched": None, "fetch_calls": []}

        async def latest_release(self):
            return state["latest"]

        monkeypatch.setattr(update.SelfUpdater, "latest_release", latest_release)

        def fetch(repo_url, ref, **kwargs):
            state["fetch_calls"].append((repo_url, ref))
            return state["fetched"]

        monkeypatch.setattr(safety_fixes, "fetch", fetch)
        return state

    @staticmethod
    def _run(**flags) -> tuple[str, int | None]:
        args = argparse.Namespace(**{"offline": False, "json": False, **flags})
        out = io.StringIO()
        code: int | None = None
        with redirect_stdout(out):
            try:
                version_cmd.run(args)
            except SystemExit as exc:
                code = int(exc.code)
        return out.getvalue(), code

    def test_warns_and_exits_2_when_a_safety_fix_is_missing(self, install) -> None:
        install["fetched"] = [
            _fix("0.2.30", "Old, already installed."),
            _fix("0.2.59", "The lift could twist."),
            _fix("0.3.2", "Not released yet."),
        ]
        text, code = self._run()
        assert code == version_cmd.SAFETY_EXIT_CODE
        assert install["fetch_calls"] == [
            ("https://github.com/almond-bot/axol", "v0.3.0")
        ]
        lines = text.splitlines()
        assert lines[0] == "Axol 0.2.58 (release)"
        assert lines[1] == "Newest release: v0.3.0 (update available)"
        assert (
            "SAFETY: the installed version is missing a safety fix. Update Axol."
            in lines
        )
        assert "  v0.2.59: The lift could twist. Take care." in lines
        assert "0.2.30" not in text and "0.3.2" not in text

    def test_json_output(self, install) -> None:
        install["fetched"] = [_fix("0.2.59", "The lift could twist.")]
        text, code = self._run(json=True)
        assert code == version_cmd.SAFETY_EXIT_CODE
        result = json.loads(text)
        assert result["version"] == "0.2.58"
        assert result["latestVersion"] == "0.3.0"
        assert result["updateAvailable"] is True
        assert [f["version"] for f in result["safetyFixes"]] == ["0.2.59"]
        assert result["safetyFixes"][0]["url"].endswith("/releases/tag/v0.2.59")

    def test_up_to_date_and_clean_updates_exit_0(self, install) -> None:
        install["fetched"] = []
        text, code = self._run()
        assert code is None
        assert "Newest release: v0.3.0 (update available)" in text
        assert "SAFETY" not in text

        install["latest"] = ("v0.2.58", "0.2.58")
        text, code = self._run()
        assert code is None
        assert "Newest release: v0.2.58 (up to date)" in text
        assert len(install["fetch_calls"]) == 1, "no fetch when nothing newer exists"

    def test_offline_and_unreachable(self, install) -> None:
        text, code = self._run(offline=True)
        assert code is None
        assert text.strip() == "Axol 0.2.58 (release)"
        assert install["fetch_calls"] == []

        install["latest"] = None
        text, _ = self._run()
        assert "Newest release: not checked (no connection to GitHub)." in text

        install["latest"] = ("v0.3.0", "0.3.0")
        install["fetched"] = None
        text, code = self._run()
        assert code is None
        assert (
            "Safety fixes: not checked (could not fetch the list from GitHub)." in text
        )

    def test_describes_a_branch_install_and_a_dev_checkout(
        self, monkeypatch, install
    ) -> None:
        monkeypatch.setattr(update, "installed_channel", lambda: "main")
        monkeypatch.setattr(update, "installed_branch", lambda: "main")
        monkeypatch.setattr(update, "installed_commit", lambda: "abcdef1234567")
        text, _ = self._run(offline=True)
        assert text.strip() == "Axol 0.2.58 (main at abcdef1)"

        monkeypatch.setattr(update, "installed_channel", lambda: "release")
        monkeypatch.setattr(update, "installed_branch", lambda: None)
        monkeypatch.setattr(update, "installed_from_index", lambda: False)
        text, _ = self._run(offline=True)
        assert text.strip() == "Axol 0.2.58 (development checkout)"

    def test_registered_on_the_cli(self) -> None:
        from almond_axol import cli

        args = cli.build_parser().parse_args(["version", "--offline", "--json"])
        assert args.func is version_cmd.run
        assert args.offline and args.json
