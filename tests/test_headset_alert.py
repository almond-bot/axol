"""In-headset fault alerts: the arms never stop tracking without saying so.

Whenever a fault, not the operator, stops the arms following the controllers
(a contact stop, a refused return path, a capture fault during recording, a
lost headset signal, a session error), the teleop core raises an alert. The
VR server stores it for headsets that connect later and pushes it to the
ones connected now. An engage, or the operator's reset, takes it down.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import unittest

import numpy as np

from almond_axol.cli import collect_data
from almond_axol.teleop.config import VRTeleopConfig
from almond_axol.teleop.core import _HOLD_ALERTS, VRTeleopCore
from almond_axol.vr.server import VRServer


class _FakeSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))


def _core(**config: object) -> tuple[VRTeleopCore, list[dict | None], list[bool]]:
    alerts: list[dict | None] = []
    tracking: list[bool] = []
    core = VRTeleopCore(
        VRTeleopConfig(frequency=2000.0, **config),
        logging.getLogger("test"),
        broadcast_tracking=tracking.append,
        broadcast_alert=alerts.append,
    )
    return core, alerts, tracking


class ServerAlertTest(unittest.TestCase):
    def test_alert_is_pushed_and_replayed_on_connect(self) -> None:
        server = VRServer()
        server.set_mode("data_collection")
        live = _FakeSocket()
        server._active_clients.add(live)
        alert = {"kind": "fault", "title": "Arms limp", "detail": "Press X."}

        server.set_alert(alert)
        asyncio.run(server.broadcast_alert())
        self.assertEqual(live.sent, [{"type": "alert", "value": alert}])

        # A headset that joins later gets it with the session config.
        late = _FakeSocket()
        asyncio.run(server._send_session_config(late))
        self.assertIn({"type": "alert", "value": alert}, late.sent)

    def test_cleared_alert_is_pushed_as_null_and_not_replayed(self) -> None:
        server = VRServer()
        live = _FakeSocket()
        server._active_clients.add(live)
        server.set_alert({"kind": "link", "title": "Tracking stopped", "detail": ""})
        server.set_alert(None)
        asyncio.run(server.broadcast_alert())
        self.assertEqual(live.sent, [{"type": "alert", "value": None}])

        late = _FakeSocket()
        asyncio.run(server._send_session_config(late))
        self.assertNotIn("alert", [m["type"] for m in late.sent])


class CoreAlertTest(unittest.TestCase):
    def test_raise_and_clear(self) -> None:
        core, alerts, _tracking = _core()
        core.raise_alert("link", "Tracking stopped", "Squeeze both grips.")
        core.raise_alert("link", "Tracking stopped", "Squeeze both grips.")
        self.assertEqual(len(alerts), 1)  # an unchanged alert is not re-sent
        self.assertEqual(core.alert["kind"], "link")

        core.clear_alert("contact")  # a different kind stays up
        self.assertIsNotNone(core.alert)
        core.clear_alert("link")
        self.assertIsNone(core.alert)
        self.assertEqual(alerts[-1], None)

    def test_engage_clears_the_alert(self) -> None:
        core, alerts, tracking = _core()
        core.raise_alert("contact", "Arms limp", "Press X.")
        core._broadcast(False)
        self.assertIsNotNone(core.alert)
        core._broadcast(True)
        self.assertIsNone(core.alert)
        self.assertEqual(tracking, [False, True])
        self.assertEqual(alerts[-1], None)

    def test_reset_press_clears_a_lost_link_alert_only(self) -> None:
        core, _alerts, _tracking = _core()
        core.raise_alert("link", "Tracking stopped", "")
        core.note_frame_reset(True)
        self.assertIsNone(core.alert)

        core, _alerts, _tracking = _core()
        core.raise_alert("contact", "Arms limp", "")
        core.request_reset()
        # The contact hold takes its own alert down when it ends.
        self.assertEqual(core.alert["kind"], "contact")

    def test_stale_pose_stream_raises_the_link_alert(self) -> None:
        core, alerts, _tracking = _core(disengage_timeout=0.01)
        core.left_enabled = core.right_enabled = True
        core._last_frame_time = time.perf_counter() - 1.0
        core._maybe_disengage_stale(
            conn=None, last_frame=None, process_alive=lambda: False
        )
        self.assertFalse(core.teleop_enabled)
        self.assertEqual(core.alert["kind"], "link")
        self.assertIn("holding where they are", core.alert["detail"])


class HoldAlertTest(unittest.TestCase):
    def _hold(self, reason: str, *, stop: bool = False) -> tuple[VRTeleopCore, list]:
        core, alerts, _tracking = _core()
        seen: list[dict | None] = []
        cycles = 0

        async def gravity_step() -> None:
            nonlocal cycles
            cycles += 1
            if cycles == 1:
                seen.append(core.alert)  # what the headset shows while limp
            if cycles == 20 and not stop:
                core.request_reset()

        asyncio.run(
            core._contact_hold_until_reset(
                gravity_step=gravity_step,
                reset_command_state=lambda: None,
                get_positions=lambda: (np.zeros(8), np.zeros(8)),
                stopped=lambda: stop and cycles >= 20,
                announce=lambda _msg: None,
                on_contact=None,
                hold_tick=None,
                reason=reason,
            )
        )
        return core, seen

    def test_every_hold_reason_shows_an_alert_until_reset(self) -> None:
        for reason in ("contact", "blocked", "fault"):
            with self.subTest(reason=reason):
                core, seen = self._hold(reason)
                title, detail = _HOLD_ALERTS[reason]
                self.assertEqual(
                    seen[0], {"kind": reason, "title": title, "detail": detail}
                )
                self.assertIn("press X", detail)
                self.assertIsNone(core.alert)  # reset took it down

    def test_a_stopped_hold_leaves_the_alert_for_teardown(self) -> None:
        core, _seen = self._hold("fault", stop=True)
        self.assertEqual(core.alert["kind"], "fault")


class SessionErrorAlertTest(unittest.TestCase):
    def test_wording_matches_what_the_arms_do(self) -> None:
        title, detail = collect_data._session_error_alert(hold=True, mantis_mode=False)
        self.assertIn("holding", title)
        self.assertIn("Gravity compensation", detail)
        title, detail = collect_data._session_error_alert(hold=False, mantis_mode=False)
        self.assertIn("parking", title)
        self.assertIn("Stand clear", detail)
        title, _detail = collect_data._session_error_alert(hold=False, mantis_mode=True)
        self.assertNotIn("arms", title)

    def test_teardown_raises_it_before_the_park(self) -> None:
        import inspect

        source = inspect.getsource(collect_data._run_session)
        alert_at = source.index('raise_alert("session"')
        park_at = source.index("_park_before_disconnect(park_abort)")
        self.assertLess(alert_at, park_at)


class TrackingLostTest(unittest.TestCase):
    """Faults no session can recover from latch tracking off with an alert."""

    def test_a_limp_core_stops_tracking_for_good(self) -> None:
        core, alerts, tracking = _core()
        core.left_enabled = core.right_enabled = True

        class _Robot:
            limp: str | None = None

        robot = _Robot()
        core.check_robot_limp(robot)
        self.assertIsNone(core.tracking_lost)  # healthy core: nothing

        robot.limp = "limp: motor 3 silent"
        core.check_robot_limp(robot)
        self.assertEqual(core.tracking_lost, "limp")
        self.assertFalse(core.teleop_enabled)
        self.assertTrue(core.ik_paused)
        self.assertEqual(core.alert["kind"], "limp")
        self.assertIn("weightless", core.alert["detail"])
        self.assertEqual(tracking[-1], False)

        # Nothing brings tracking back or hides why it stopped.
        core.resume_ik()
        self.assertTrue(core.ik_paused)
        core.raise_alert("contact", "Arms limp: contact stop", "")
        self.assertEqual(core.alert["kind"], "limp")
        core.clear_alert("contact")
        self.assertEqual(core.alert["kind"], "limp")
        # The session's own teardown message may still replace it.
        core.raise_alert("session", "Collection stopped", "")
        self.assertEqual(core.alert["kind"], "session")

    def test_the_sim_never_trips_it(self) -> None:
        core, _alerts, _tracking = _core()
        core.check_robot_limp(object())  # no ``limp`` attribute
        core.check_robot_limp(None)
        self.assertIsNone(core.tracking_lost)

    def test_latches_once(self) -> None:
        core, alerts, _tracking = _core()
        core.stop_tracking_for_good("ik", "Tracking stopped: IK failed", "x")
        core.stop_tracking_for_good("limp", "Arms limp: motor fault", "y")
        self.assertEqual(core.tracking_lost, "ik")
        self.assertEqual([a["kind"] for a in alerts if a], ["ik"])

    def test_dagger_link_alert_does_not_promise_a_hold(self) -> None:
        from almond_axol.teleop.dagger import DaggerTeleopCore

        title, detail = DaggerTeleopCore._LINK_ALERT
        self.assertNotIn("holding", detail)
        self.assertIn("intervention ended", detail)


class FaultedPanelTest(unittest.TestCase):
    def test_faulted_phase_outlasts_every_later_phase(self) -> None:
        import threading

        control = collect_data._QueueCollectControl(threading.Event())
        control.note_recording()
        control.note_faulted(collect_data._TRACKING_LOST_PANEL["limp"])
        control.note_ready(4)
        control.note_contact()

        snap = control.snapshot()
        self.assertEqual(snap["phase"], "faulted")
        self.assertIn("Guide the arms down", snap["message"])
        self.assertEqual(snap["controls"], [])  # Stop is the only way out
        collect_data._NullCollectControl().note_faulted("ignored")

    def test_tracking_lost_reads_only_a_reason_string(self) -> None:
        from unittest.mock import Mock

        self.assertIsNone(collect_data._tracking_lost(Mock()))
        self.assertIsNone(collect_data._tracking_lost(object()))
        teleop = Mock(tracking_lost="limp")
        self.assertEqual(collect_data._tracking_lost(teleop), "limp")


class TeleopErrorAlertTest(unittest.TestCase):
    def test_an_error_exit_alerts_before_disable(self) -> None:
        from unittest.mock import AsyncMock, Mock

        from almond_axol.teleop.teleop import VRTeleop

        order: list[str] = []
        teleop = VRTeleop.__new__(VRTeleop)
        teleop._core = Mock()
        teleop._core.raise_alert.side_effect = lambda *a: order.append("alert")
        teleop._broadcast_alert = Mock()
        teleop.disable = AsyncMock(side_effect=lambda: order.append("disable"))

        asyncio.run(teleop.__aexit__(RuntimeError, RuntimeError("bus"), None))
        self.assertEqual(order, ["alert", "disable"])
        self.assertEqual(teleop._core.raise_alert.call_args.args[0], "session")

        # Ctrl+C and the panel's Stop are not errors: no alert.
        order.clear()
        teleop._core.raise_alert.reset_mock()
        asyncio.run(teleop.__aexit__(KeyboardInterrupt, KeyboardInterrupt(), None))
        teleop._core.raise_alert.assert_not_called()
        self.assertEqual(order, ["disable"])


if __name__ == "__main__":
    unittest.main()
