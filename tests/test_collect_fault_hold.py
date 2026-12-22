"""A fault during data recording never sends the arms home on their own.

A capture fault that ends a take (a camera with no frame for a second, a
stalled control loop, a capture that fails to close) drops Axol's arms into
the limp gravity-comp hold until the operator presses reset. An error that
ends the whole session during a take leaves the motors holding instead of
parking. These tests pin the two decisions, the panel phase, the hold prompt
and the wiring in the session loop.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import threading
import unittest

import numpy as np

from almond_axol.cli import collect_data
from almond_axol.cli.collect_data import (
    _hold_after_session_error,
    _NullCollectControl,
    _QueueCollectControl,
    _take_ended_on_fault,
)
from almond_axol.teleop.config import VRTeleopConfig
from almond_axol.teleop.core import VRTeleopCore


class TakeEndedOnFaultTest(unittest.TestCase):
    def test_a_capture_fault_on_axol_holds_limp(self) -> None:
        self.assertTrue(
            _take_ended_on_fault(
                recording=True,
                capture_failure="camera 'overhead' produced no frame for 1.02s",
                mantis_mode=False,
            )
        )

    def test_a_clean_take_returns_to_rest(self) -> None:
        self.assertFalse(
            _take_ended_on_fault(
                recording=True, capture_failure=None, mantis_mode=False
            )
        )

    def test_nothing_was_recording(self) -> None:
        self.assertFalse(
            _take_ended_on_fault(
                recording=False, capture_failure="stale", mantis_mode=False
            )
        )

    def test_mantis_has_no_arms_to_hold(self) -> None:
        self.assertFalse(
            _take_ended_on_fault(
                recording=True, capture_failure="stale", mantis_mode=True
            )
        )


class HoldAfterSessionErrorTest(unittest.TestCase):
    def test_an_error_during_a_take_holds(self) -> None:
        self.assertTrue(
            _hold_after_session_error(
                session_error=RuntimeError("dataset write failed"),
                take_active=True,
                mantis_mode=False,
            )
        )

    def test_an_error_between_takes_parks(self) -> None:
        self.assertFalse(
            _hold_after_session_error(
                session_error=RuntimeError("boom"),
                take_active=False,
                mantis_mode=False,
            )
        )

    def test_ctrl_c_or_stop_mid_take_parks(self) -> None:
        # Ctrl+C and the panel's Stop leave no session error.
        self.assertFalse(
            _hold_after_session_error(
                session_error=None, take_active=True, mantis_mode=False
            )
        )

    def test_mantis_is_never_held(self) -> None:
        self.assertFalse(
            _hold_after_session_error(
                session_error=RuntimeError("boom"),
                take_active=True,
                mantis_mode=True,
            )
        )


class FaultHoldPanelTest(unittest.TestCase):
    def test_limp_phase_offers_return_to_rest(self) -> None:
        control = _QueueCollectControl(threading.Event())
        control.note_recording()
        control.note_rejected("Episode 3 was not saved: camera capture failed (x).")
        control.note_fault_hold()

        snap = control.snapshot()
        self.assertEqual(snap["phase"], "limp")
        self.assertIn("fault", snap["message"])
        self.assertEqual(
            [(c["command"], c["label"]) for c in snap["controls"]],
            [("continue", "Return to rest")],
        )
        # The reason the take was not saved stays visible during the hold.
        self.assertIn("camera capture failed", snap["notice"]["message"])

    def test_plain_cli_control_accepts_it(self) -> None:
        _NullCollectControl().note_fault_hold()


def _core() -> VRTeleopCore:
    return VRTeleopCore(
        VRTeleopConfig(frequency=2000.0),
        logging.getLogger("test"),
        broadcast_tracking=lambda _enabled: None,
    )


class FaultHoldCoreTest(unittest.TestCase):
    def _hold(self, **kwargs: object) -> tuple[VRTeleopCore, list[str], int]:
        core = _core()
        announced: list[str] = []
        hooks: list[None] = []
        gravity_calls = 0

        async def gravity_step() -> None:
            nonlocal gravity_calls
            gravity_calls += 1
            if gravity_calls == 50:
                core.request_reset()  # the operator presses X

        asyncio.run(
            core.contact_hold(
                gravity_step=gravity_step,
                reset_command_state=lambda: None,
                get_positions=lambda: (np.zeros(8), np.zeros(8)),
                stopped=lambda: False,
                announce=announced.append,
                on_contact=lambda: hooks.append(None),
                hold_tick=None,
                **kwargs,
            )
        )
        self.assertEqual(len(hooks), 1)
        return core, announced, gravity_calls

    def test_fault_hold_stays_limp_until_reset(self) -> None:
        core, announced, gravity_calls = self._hold(reason="fault")
        self.assertGreaterEqual(gravity_calls, 50)
        self.assertFalse(core.teleop_enabled)
        # The reset that ended the hold stays latched for the caller's return.
        self.assertTrue(core.reset_pending)
        self.assertIn("Recording stopped on a fault", announced[0])

    def test_contact_prompt_is_the_default(self) -> None:
        _core_, announced, _calls = self._hold()
        self.assertIn("hit something", announced[0])


class SessionWiringTest(unittest.TestCase):
    """The session loop routes a fault-ended take to the limp hold."""

    def _session(self) -> ast.FunctionDef:
        return ast.parse(inspect.getsource(collect_data._run_session)).body[0]

    def test_fault_branch_holds_limp_and_skips_the_return(self) -> None:
        session = self._session()
        branch = next(
            node
            for node in ast.walk(session)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and getattr(node.test.func, "id", None) == "_take_ended_on_fault"
        )
        body = ast.unparse(ast.Module(body=branch.body, type_ignores=[]))
        self.assertIn("_contact_hold_loop('fault')", body)
        self.assertNotIn("_return_home_loop", body)
        self.assertIsInstance(branch.body[-1], ast.Continue)

    def test_teardown_consults_the_session_error_hold(self) -> None:
        source = inspect.getsource(collect_data._run_session)
        self.assertIn("_hold_after_session_error(", source)
        self.assertIn("take_active.set()", source)
        self.assertIn("take_active.clear()", source)


if __name__ == "__main__":
    unittest.main()
