"""Jelly command-source safety on the Python side of the bridge.

The wheel loop itself lives in the Rust core (``axol-rt jelly``); what Python
owns is the latched target's freshness and the lift. A dead command source
must suspend the lift (one STOP, then CAN silence so the jelly_legs deadman is
the safety layer), and a frame handed over twice must not count as fresh.
"""

from __future__ import annotations

import asyncio
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from almond_axol.constants import CAN_BASE, CAN_CHEST
from almond_axol.robot import jelly as jelly_module
from almond_axol.robot import lift as lift_module
from almond_axol.robot.jelly import Jelly, JellyConfig, _pack_config, detect_jelly
from almond_axol.robot.lift import STOP, UP


def _fast_config(**overrides) -> JellyConfig:
    """A config the bridge loop can be exercised against with real sleeps."""
    base = dict(
        channel=None,  # no Rust core: the bridge only drives the lift
        lift=False,
        yaw_hold_gain=0.0,
        frequency=200.0,  # 5 ms cycles
        command_timeout=0.04,
    )
    base.update(overrides)
    return JellyConfig(**base)


class JellyBridgeLiftStreamTest(unittest.IsolatedAsyncioTestCase):
    """Drive the real bridge loop against a mock lift."""

    def _start(self, jelly: Jelly, lift: SimpleNamespace) -> asyncio.Task:
        jelly._lift = lift
        return asyncio.create_task(jelly._bridge_loop())

    async def _settle(self, cycles: float, jelly: Jelly) -> None:
        await asyncio.sleep(cycles / jelly.config.frequency)

    async def test_no_lift_frames_without_a_command_source(self) -> None:
        jelly = Jelly(_fast_config())
        lift = SimpleNamespace(command=Mock(), suspend=Mock())
        task = self._start(jelly, lift)
        try:
            await self._settle(4, jelly)
            # Never attached: the lift is neither streamed nor suspended.
            lift.command.assert_not_called()
            lift.suspend.assert_not_called()
            self.assertEqual(jelly.lift_dir, STOP)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        # Teardown releases the lift once, so a held jog cannot outlive the
        # bridge (Lift._run would otherwise retransmit it forever).
        lift.command.assert_called_once_with(STOP)

    async def test_stale_edge_suspends_the_lift_then_stays_quiet(self) -> None:
        jelly = Jelly(_fast_config())
        lift = SimpleNamespace(command=Mock(), suspend=Mock())
        task = self._start(jelly, lift)
        try:
            jelly.set_command(0.0, 0.0, 0.0, UP)
            await self._settle(2, jelly)
            lift.command.assert_called_with(UP)
            lift.suspend.assert_not_called()
            self.assertEqual(jelly.lift_dir, UP)

            await asyncio.sleep(
                jelly.config.command_timeout + 4 / jelly.config.frequency
            )
            lift.suspend.assert_called_once()
            calls_after_edge = lift.command.call_count
            await self._settle(4, jelly)
            # Silent: not even command(STOP) is repeated to the lift.
            self.assertEqual(lift.command.call_count, calls_after_edge)
            self.assertEqual(jelly.lift_dir, STOP)

            # A returning source re-attaches the lift and streams again.
            jelly.set_command(0.0, 0.0, 0.0, UP)
            await self._settle(2, jelly)
            self.assertGreater(lift.command.call_count, calls_after_edge)
            lift.command.assert_called_with(UP)
            lift.suspend.assert_called_once()
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


class JellyVrFrameFreshnessTest(unittest.TestCase):
    def test_same_frame_object_does_not_refresh_the_deadline(self) -> None:
        jelly = Jelly(JellyConfig(lift=False, channel=None))
        frame = SimpleNamespace(
            reset=False,
            l_stick_x=0.0,
            l_stick_y=-1.0,
            r_stick_x=0.0,
            l_stick_click=False,
            r_stick_click=False,
        )
        with patch.object(jelly_module.time, "monotonic", return_value=100.0):
            jelly.apply_vr_frame(frame)
        self.assertEqual(jelly._target_time, 100.0)
        self.assertEqual(jelly._target[0], 1.0)

        # A poller handing the server's latest frame over again is not a
        # fresh command: the deadline stays where the real frame put it.
        with patch.object(jelly_module.time, "monotonic", return_value=100.5):
            jelly.apply_vr_frame(frame)
        self.assertEqual(jelly._target_time, 100.0)

        fresh = SimpleNamespace(**vars(frame))
        with patch.object(jelly_module.time, "monotonic", return_value=100.5):
            jelly.apply_vr_frame(fresh)
        self.assertEqual(jelly._target_time, 100.5)


class JellyCanTimeoutConfigTest(unittest.IsolatedAsyncioTestCase):
    """The wheel loss-of-comms alarm is the runaway safety layer: a config
    that disables it, or that the command stream cannot reliably feed, is
    refused before the Rust core (and any wheel) is touched."""

    async def _assert_refused(self, message: str, **overrides) -> None:
        cfg = JellyConfig(channel="can9", lift=False, **overrides)
        jelly = Jelly(cfg)
        with (
            patch.object(jelly_module.subprocess, "Popen") as popen,
            self.assertRaisesRegex(ValueError, message),
        ):
            await jelly.enable()
        popen.assert_not_called()

    async def test_zero_timeout_is_refused(self) -> None:
        await self._assert_refused("cannot be disabled", can_timeout_ms=0.0)

    async def test_negative_and_nan_timeouts_are_refused(self) -> None:
        await self._assert_refused("cannot be disabled", can_timeout_ms=-50.0)
        await self._assert_refused("cannot be disabled", can_timeout_ms=float("nan"))

    async def test_timeout_shorter_than_two_periods_is_refused(self) -> None:
        # 50 Hz → 20 ms period; 39 ms would trip on a single late cycle.
        await self._assert_refused(
            "at least twice the command period", frequency=50.0, can_timeout_ms=39.0
        )

    async def test_command_timeout_must_be_positive(self) -> None:
        await self._assert_refused("command_timeout", command_timeout=0.0)

    async def test_stop_slew_must_be_positive(self) -> None:
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            await self._assert_refused("stop_slew", stop_slew=bad)

    async def test_link_timeout_must_cover_the_command_timeout(self) -> None:
        await self._assert_refused(
            "link_timeout", command_timeout=0.2, link_timeout=0.1
        )
        await self._assert_refused("link_timeout", link_timeout=float("nan"))
        await self._assert_refused("link_timeout", link_timeout=float("inf"))

    async def test_a_long_command_timeout_alone_still_starts(self) -> None:
        jelly = Jelly(JellyConfig(channel=None, lift=False, command_timeout=1.5))
        await jelly.enable()
        await jelly.disable()
        self.assertEqual(jelly.config.link_timeout, 1.5)

    def test_default_timeout_is_200ms(self) -> None:
        self.assertEqual(JellyConfig().can_timeout_ms, 200.0)

    def test_default_gap_stops_and_holds_before_the_link_is_lost(self) -> None:
        cfg = JellyConfig()
        # A stale command stops the base with the wheels on; only a gap past
        # link_timeout lets the wheels' own CAN alarm torque them off.
        self.assertGreater(cfg.link_timeout, cfg.command_timeout)
        self.assertEqual(cfg.link_timeout, 1.0)
        # Full speed (1.0) to zero inside the gap, in well under 0.5 s.
        self.assertLessEqual(1.0 / cfg.stop_slew, 0.25)
        self.assertGreater(cfg.stop_slew, cfg.slew)


class JellyLiftBusTest(unittest.IsolatedAsyncioTestCase):
    """The lift follows the wiring ``can.setup`` found: its own chest bus, or
    the wheel bus it shares with the Damiao motors."""

    def test_lift_channel_defaults_to_auto(self) -> None:
        self.assertIsNone(JellyConfig().lift_channel)

    async def _enable_lift_only(self, present: tuple[str, ...]) -> str:
        opened: list[str] = []

        class FakeLift:
            def __init__(self, channel, jog_speed):  # noqa: ANN001
                self.channel = lift_module.resolve_lift_channel(channel)
                opened.append(self.channel)

            async def start(self) -> None:
                pass

            def command(self, direction) -> None:  # noqa: ANN001
                pass

            async def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as directory:
            for name in present:
                (Path(directory) / name).mkdir()
            with (
                patch.object(lift_module, "_SYS_NET", Path(directory)),
                patch.object(jelly_module, "Lift", FakeLift),
            ):
                jelly = Jelly(JellyConfig(channel=None, lift=True))
                await jelly.enable()
                try:
                    self.assertTrue(jelly.has_lift)
                finally:
                    await jelly.disable()
        self.assertEqual(len(opened), 1)
        return opened[0]

    async def test_lift_uses_its_own_chest_bus_when_present(self) -> None:
        self.assertEqual(await self._enable_lift_only((CAN_CHEST, CAN_BASE)), CAN_CHEST)

    async def test_lift_shares_the_wheel_bus_without_a_chest_bus(self) -> None:
        self.assertEqual(await self._enable_lift_only((CAN_BASE,)), CAN_BASE)


class JellyHardwareIdsTest(unittest.IsolatedAsyncioTestCase):
    """Enable reads the lift's firmware only for a session that records it."""

    async def _enable(self, read: bool) -> tuple[Jelly, int]:
        reads: list[str] = []

        class FakeLift:
            def __init__(self, channel, jog_speed):  # noqa: ANN001
                self.channel = channel

            async def start(self) -> None:
                pass

            async def read_firmware(self) -> dict:
                reads.append(self.channel)
                return {"firmware": "1.2.3"}

            def command(self, direction) -> None:  # noqa: ANN001
                pass

            async def close(self) -> None:
                pass

        with patch.object(jelly_module, "Lift", FakeLift):
            jelly = Jelly(JellyConfig(channel=None, lift=True, lift_channel=CAN_CHEST))
            jelly.read_hardware_ids = read
            await jelly.enable()
            await jelly.disable()
        return jelly, len(reads)

    async def test_enable_skips_the_reads_by_default(self) -> None:
        jelly, reads = await self._enable(read=False)
        self.assertEqual(reads, 0)
        self.assertEqual(jelly.hardware_ids, {})

    async def test_a_recording_session_reads_the_lift_firmware(self) -> None:
        jelly, reads = await self._enable(read=True)
        self.assertEqual(reads, 1)
        self.assertEqual(jelly.hardware_ids["lift"], {"firmware": "1.2.3"})


class DetectJellyTest(unittest.TestCase):
    """Jelly is inferred from the CAN interfaces attached, not enabled by hand.

    ``detect_jelly`` narrows the config to the wheel / lift buses that exist
    under ``/sys/class/net``; the ``wheels`` / ``lift`` switches (the control
    panel's Robot tab) are the opt-out for attached hardware.
    """

    def _detect(
        self, present: tuple[str, ...], cfg: JellyConfig | None = None
    ) -> JellyConfig | None:
        with tempfile.TemporaryDirectory() as directory:
            for name in present:
                (Path(directory) / name).mkdir()
            with (
                patch.object(lift_module, "_SYS_NET", Path(directory)),
                patch.object(jelly_module, "_SYS_NET", Path(directory)),
            ):
                return detect_jelly(cfg or JellyConfig())

    def test_defaults_use_attached_hardware(self) -> None:
        self.assertTrue(JellyConfig().wheels)
        self.assertTrue(JellyConfig().lift)
        self.assertFalse(hasattr(JellyConfig(), "enabled"))

    def test_no_jelly_bus_means_no_jelly(self) -> None:
        self.assertIsNone(self._detect(()))
        # Arm-hub interfaces alone are not Jelly.
        self.assertIsNone(self._detect(("can_alm_axol_l", "can_alm_axol_r")))

    def test_wheel_bus_alone_drives_wheels_and_the_shared_bus_lift(self) -> None:
        cfg = self._detect((CAN_BASE,))
        assert cfg is not None
        self.assertEqual(cfg.channel, CAN_BASE)
        # The lift may share the wheel bus, so it resolves there and stays on;
        # a missing board only disables the lift with a warning at enable.
        self.assertTrue(cfg.lift)

    def test_chest_bus_alone_is_a_lift_only_jelly(self) -> None:
        cfg = self._detect((CAN_CHEST,))
        assert cfg is not None
        self.assertIsNone(cfg.channel)
        self.assertTrue(cfg.lift)

    def test_both_buses_keep_both(self) -> None:
        cfg = self._detect((CAN_BASE, CAN_CHEST))
        assert cfg is not None
        self.assertEqual(cfg.channel, CAN_BASE)
        self.assertTrue(cfg.lift)

    def test_wheels_switch_off_keeps_attached_wheels_cold(self) -> None:
        cfg = self._detect((CAN_BASE, CAN_CHEST), JellyConfig(wheels=False))
        assert cfg is not None
        self.assertIsNone(cfg.channel)
        self.assertTrue(cfg.lift)

    def test_lift_switch_off_keeps_attached_lift_cold(self) -> None:
        cfg = self._detect((CAN_BASE, CAN_CHEST), JellyConfig(lift=False))
        assert cfg is not None
        self.assertEqual(cfg.channel, CAN_BASE)
        self.assertFalse(cfg.lift)

    def test_both_switches_off_is_no_jelly_even_when_attached(self) -> None:
        self.assertIsNone(
            self._detect((CAN_BASE, CAN_CHEST), JellyConfig(wheels=False, lift=False))
        )

    def test_explicit_channels_are_checked_as_given(self) -> None:
        cfg = self._detect(("can7",), JellyConfig(channel="can7", lift_channel="can8"))
        assert cfg is not None
        self.assertEqual(cfg.channel, "can7")
        self.assertFalse(cfg.lift)
        # The pinned wheel bus is not the configured one, so no wheels; with
        # the lift's auto channel resolving to that bus it is a lift-only Jelly.
        cfg = self._detect((CAN_BASE,), JellyConfig(channel="can7"))
        assert cfg is not None
        self.assertIsNone(cfg.channel)
        self.assertTrue(cfg.lift)
        self.assertIsNone(
            self._detect((CAN_BASE,), JellyConfig(channel="can7", lift=False))
        )

    def test_narrowing_preserves_the_other_parameters(self) -> None:
        cfg = self._detect((CAN_BASE,), JellyConfig(max_speed=3.5, imu=True))
        assert cfg is not None
        self.assertEqual(cfg.max_speed, 3.5)
        self.assertTrue(cfg.imu)


class JellyRustWireTest(unittest.IsolatedAsyncioTestCase):
    """The IPC layout shared with ``rust/axol-rt/src/jelly.rs``."""

    def test_config_message_carries_thirteen_values_ending_in_the_link_timeout(
        self,
    ) -> None:
        cfg = JellyConfig(
            frequency=50.0,
            command_timeout=0.2,
            can_timeout_ms=200.0,
            stop_slew=4.0,
            link_timeout=1.0,
        )
        payload = _pack_config(cfg)
        self.assertEqual(payload[:1], b"C")
        # 13 f64 = 104 bytes, the length the Rust ``parse_config`` insists on.
        self.assertEqual(len(payload) - 1, 104)
        values = struct.unpack("<13d", payload[1:])
        self.assertEqual(values[8:], (50.0, 0.2, 200.0, 4.0, 1.0))

    async def test_status_packet_exposes_link_and_wheel_fault_flags(self) -> None:
        jelly = Jelly(JellyConfig(lift=False, channel=None))
        reader = asyncio.StreamReader()
        jelly._reader = reader

        def status(flags: int) -> bytes:
            payload = b"U" + struct.pack("<10dB", *([0.0] * 10), flags)
            return struct.pack("<I", len(payload)) + payload

        # parked | linked, then wheel_fault alone (source gone, wheel tripped).
        reader.feed_data(status(1 | 8))
        reader.feed_data(status(16))
        reader.feed_eof()
        await jelly._rust_reader_loop()
        self.assertFalse(jelly.parked)
        self.assertFalse(jelly.linked)
        self.assertTrue(jelly.wheel_fault)

        jelly._reader = reader = asyncio.StreamReader()
        reader.feed_data(status(1 | 8))
        reader.feed_eof()
        await jelly._rust_reader_loop()
        self.assertTrue(jelly.parked)
        self.assertTrue(jelly.linked)
        self.assertFalse(jelly.wheel_fault)
        # An older core sends no wheel sample.
        self.assertIsNone(jelly.wheel_sample)

    async def test_status_packet_carries_the_wheel_sample(self) -> None:
        jelly = Jelly(JellyConfig(lift=False, channel=None))
        jelly._reader = reader = asyncio.StreamReader()
        payload = (
            b"U"
            + struct.pack("<10dB", *([0.0] * 10), 8)
            + struct.pack("<4d", 1.5, -2.0, 401.0, 0.25)
            + struct.pack("<4d", 3.0, -3.0, 0.0, 0.5)
            + struct.pack("<d", 1234.5)
        )
        reader.feed_data(struct.pack("<I", len(payload)) + payload)
        reader.feed_eof()
        await jelly._rust_reader_loop()
        self.assertTrue(jelly.linked)
        sample = jelly.wheel_sample
        assert sample is not None
        self.assertEqual(sample.positions, (1.5, -2.0, 401.0, 0.25))
        self.assertEqual(sample.velocities, (3.0, -3.0, 0.0, 0.5))
        self.assertEqual(sample.at, 1234.5)


if __name__ == "__main__":
    unittest.main()
