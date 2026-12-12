"""``axol battery.*`` CLI: pairing file, ``--clear`` and the find result checks.

No Bluetooth: the pairing file goes to a temp dir and the load test is mocked.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.cli import battery as cli
from almond_axol.robot.battery_packs import LoadResponse, LoadTestResult, PackPairing

A = "C8:47:80:54:54:C3"
B = "C8:47:80:54:5B:3B"
C = "C8:47:80:54:60:01"


def _response(address: str, matched: bool) -> LoadResponse:
    return LoadResponse(
        address=address,
        step=0.85 if matched else 0.0,
        score=110.0 if matched else 0.0,
        correlation=1.0 if matched else 0.0,
        samples=20,
        matched=matched,
        mean_current=-1.0 if matched else 0.0,
    )


class BatteryCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "battery_packs.json"
        self._patch = patch.object(
            PackPairing, "default_path", staticmethod(lambda: self.path)
        )
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        self._tmp.cleanup()

    def _parse(self, *argv: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli.add_parser(parser.add_subparsers(dest="command"))
        return parser.parse_args(list(argv))

    def _run(self, *argv: str) -> str:
        args = self._parse(*argv)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args.func(args)
        return out.getvalue()

    def _saved(self) -> dict:
        return json.loads(self.path.read_text())

    def test_pair_by_address_saves_normalized(self) -> None:
        self._run("battery.pair", A.lower(), B)
        self.assertEqual(PackPairing.load().addresses, [A, B])
        self.assertTrue(self._saved()["auto_find"])

    def test_pair_lists_paired_packs(self) -> None:
        self._run("battery.pair", A)
        self.assertIn(A, self._run("battery.pair"))

    def test_pair_with_nothing_paired(self) -> None:
        self.assertIn("No battery packs paired", self._run("battery.pair"))

    def test_bad_address_fails(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._run("battery.pair", "not-a-mac")
        self.assertFalse(self.path.exists())

    def test_clear_forgets_packs_and_turns_auto_find_off(self) -> None:
        self._run("battery.pair", A, B)
        self._run("battery.pair", "--clear")
        pairing = PackPairing.load()
        self.assertEqual(pairing.packs, [])
        self.assertFalse(pairing.auto_find)

    def _find(
        self,
        responses: list[LoadResponse],
        *flags: str,
        rssi: dict[str, int | None] | None = None,
    ) -> str:
        result = LoadTestResult(responses=responses, names={}, unreachable={})
        names = {r.address: f"LT-{r.address[-5:]}" for r in responses}
        if rssi is None:
            rssi = {r.address: -70 for r in responses}

        async def fake_find():
            return result, names, {}, rssi

        with patch.object(cli, "_find", fake_find):
            return self._run("battery.find", *flags)

    def test_find_without_pair_saves_nothing(self) -> None:
        out = self._find([_response(A, True), _response(B, False)])
        self.assertIn("--pair", out)
        self.assertFalse(self.path.exists())

    def test_find_pair_one_pack(self) -> None:
        self._run("battery.pair", "--clear")
        self._find([_response(A, True), _response(B, False)], "--pair")
        pairing = PackPairing.load()
        self.assertEqual(pairing.addresses, [A])
        self.assertTrue(pairing.auto_find)

    def test_find_pair_two_packs(self) -> None:
        self._find([_response(A, True), _response(B, True)], "--pair")
        self.assertEqual(PackPairing.load().addresses, [A, B])

    def test_find_more_than_two_never_pairs(self) -> None:
        responses = [_response(A, True), _response(B, True), _response(C, True)]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                self._find(responses, "--pair")
        self.assertIn("one or two", err.getvalue())
        self.assertFalse(self.path.exists())

    def test_find_no_match_fails(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._find([_response(A, False)], "--pair")
        self.assertFalse(self.path.exists())

    def test_find_suggests_closest_packs_but_never_pairs(self) -> None:
        responses = [_response(A, False), _response(B, False), _response(C, False)]
        rssi = {A: -29, B: -31, C: -89}
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                self._find(responses, "--pair", rssi=rssi)
        self.assertIn(f"axol battery.pair {A} {B}", err.getvalue())
        self.assertFalse(self.path.exists())

    def test_find_no_suggestion_without_a_clear_gap(self) -> None:
        responses = [_response(A, False), _response(B, False), _response(C, False)]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                self._find(responses, rssi={A: -40, B: -45, C: -50})
        self.assertIn("unplug the charger", err.getvalue())


if __name__ == "__main__":
    unittest.main()
