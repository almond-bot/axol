"""``axol agent.script`` does what docs/cli/agent-script.mdx promises."""

from __future__ import annotations

import argparse
import contextlib
import io
import unittest
from typing import Any
from unittest.mock import patch

from almond_axol.cli import agent_script

SCRIPT = {
    "name": "take_box",
    "status": "approved",
    "description": "Take a labelled box out of the shelf.",
    "inputs": {"label": "the text on the box", "pull_cm": "how far to pull"},
}


class _Server:
    """Answers like ``axol serve``: busy for ``busy`` status polls."""

    def __init__(self, last: dict[str, Any], busy: int = 1) -> None:
        self.last = last
        self.busy = busy
        self.calls: list[tuple[str, str, str, Any]] = []

    def __call__(
        self, url: str, path: str, method: str = "GET", body: Any = None
    ) -> Any:
        self.calls.append((url, path, method, body))
        if path == "/api/agent/scripts":
            return {"scripts": [SCRIPT]}
        if path == "/api/agent/status":
            self.busy -= 1
            return {"busy": self.busy >= 0}
        if path == "/api/agent/scripts/take_box":
            return {**SCRIPT, "last": self.last}
        return {}

    def posts(self) -> list[tuple[str, Any]]:
        return [(p, b) for _u, p, m, b in self.calls if m == "POST"]


class AgentScriptCommandTest(unittest.TestCase):
    def run_command(
        self, argv: list[str], server: _Server, sleep: Any = None
    ) -> tuple[int, str]:
        parser = argparse.ArgumentParser()
        agent_script.add_parser(parser.add_subparsers())
        args = parser.parse_args(["agent.script", *argv])
        out = io.StringIO()
        code = 0
        with (
            patch.object(agent_script, "_request", server),
            patch.object(agent_script.time, "sleep", sleep or (lambda _s: None)),
            contextlib.redirect_stdout(out),
        ):
            try:
                args.func(args)
            except SystemExit as exc:
                code = int(exc.code or 0)
        return code, out.getvalue()

    def test_list_and_no_name_show_status_and_inputs_and_run_nothing(self) -> None:
        for argv in (["--list"], []):
            with self.subTest(argv=argv):
                server = _Server({})
                code, out = self.run_command(argv, server)
                self.assertEqual(code, 0)
                self.assertIn("take_box  [approved]  inputs: label, pull_cm", out)
                self.assertEqual(server.posts(), [])

    def test_a_run_sends_its_inputs_to_the_url_and_waits_for_the_end(self) -> None:
        server = _Server({"finished": True, "calls": 4}, busy=2)
        code, out = self.run_command(
            ["take_box", "--input", "label=spare parts", "--input", "pull_cm=6"]
            + ["--url", "https://192.168.1.50:8001"],
            server,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            server.posts(),
            [
                (
                    "/api/agent/scripts/take_box/run",
                    {"inputs": {"label": "spare parts", "pull_cm": 6}},
                )
            ],
        )
        self.assertEqual({c[0] for c in server.calls}, {"https://192.168.1.50:8001"})
        self.assertLess(server.busy, 0)
        self.assertIn("take_box finished", out)

    def test_a_run_that_stopped_says_why(self) -> None:
        server = _Server({"finished": False, "why": "No box in view."})
        code, out = self.run_command(["take_box"], server)
        self.assertEqual(code, 1)
        self.assertIn("take_box stopped: No box in view.", out)

    def test_ctrl_c_stops_the_script(self) -> None:
        def interrupt(_s: float) -> None:
            raise KeyboardInterrupt

        server = _Server({})
        code, _out = self.run_command(["take_box"], server, sleep=interrupt)
        self.assertEqual(code, 130)
        self.assertEqual(server.posts()[-1][0], "/api/agent/scripts/stop")

    def test_no_wait_returns_after_the_start(self) -> None:
        server = _Server({})
        code, _out = self.run_command(["take_box", "--no-wait"], server)
        self.assertEqual(code, 0)
        self.assertEqual([c[1] for c in server.calls][1:], [])


if __name__ == "__main__":
    unittest.main()
