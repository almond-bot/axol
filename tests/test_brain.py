"""The Axol Brain's lights: the CAN driver, the server's link and its rules,
the firmware update's IDs, and the CLI."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from almond_axol.cli import brain as brain_cli
from almond_axol.robot import brain as brain_module
from almond_axol.robot import lift_firmware
from almond_axol.robot.brain import Brain, BrainError, Light, decode_status, light_name
from almond_axol.robot.brain_firmware import (
    BRAIN,
    BrainFirmwareUpdater,
    FirmwareUpdateError,
    parse_image,
)
from almond_axol.serve import brain_link as link_module
from almond_axol.serve.brain_link import (
    FAILED_SHOWN_S,
    FAULT_SETTLE_S,
    Activity,
    BrainLink,
    LightRules,
)
from tests.test_lift_firmware import FakeBoard, _image, _no_sleep


class FakeBus:
    """``CanBus`` wired to a board that follows the firmware README."""

    powered = True
    sent: list[bytes] = []
    config = (22, 0, 128, 0)
    config_result = 0
    current: FakeBus | None = None

    def __init__(self, channel: str, **_kwargs: object) -> None:
        self.channel = channel
        self.is_open = False
        self.light = 0x11
        self.listeners = []
        FakeBus.current = self

    @classmethod
    def reset(cls) -> None:
        cls.powered, cls.sent = True, []
        cls.config, cls.config_result = (22, 0, 128, 0), 0

    def _add_listener(self, listener) -> None:  # noqa: ANN001
        self.listeners.append(listener)

    def enable_observer_mode(self) -> None:
        pass

    async def start(self) -> None:
        self.is_open = True

    async def close(self) -> None:
        self.is_open = False

    def receive(self, can_id: int, data: bytes) -> None:
        for listener in self.listeners:
            listener(SimpleNamespace(arbitration_id=can_id, data=data))

    async def _send(self, can_id: int, data: bytes) -> bool:
        assert can_id == 0x480
        FakeBus.sent.append(data)
        if not self.powered:
            return True
        if data[0] in (6, 7):
            if data[0] == 6 and not self.config_result:
                leds, kind, brightness = struct.unpack("<HBB", data[1:5])
                old = self.config
                FakeBus.config = (
                    leds or old[0],
                    old[1] if kind == 0xFF else kind,
                    brightness or old[2],
                    1,
                )
            self.receive(
                0x482, struct.pack("<BHBBBH", self.config_result, *self.config, 300)
            )
            return True
        if data[0] == 1:
            self.light = data[1]
        elif data[0] == 2:
            self.light = 0x20
        self.receive(0x481, struct.pack("<BBBBHH", self.light, 0, 1, 128, 24100, 340))
        return True


class _WithBus(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        FakeBus.reset()
        for p in (
            patch.object(brain_module, "CanBus", FakeBus),
            patch("almond_axol.cli.can.setup.iface_up", return_value=True),
        ):
            p.start()
            self.addCleanup(p.stop)


class BrainDriverTest(_WithBus):
    async def test_status(self) -> None:
        async with Brain("can-test") as brain:
            await brain.set_light(Light.RECORDING)
            st = await brain.request_status()
        self.assertEqual(FakeBus.sent, [bytes([1, 3]), bytes([4])])
        self.assertEqual(st.light, Light.RECORDING)
        self.assertTrue(st.led_rail_ok and st.supply_ok)
        self.assertEqual((st.firmware_version, st.supply_volts), ("0.1", 24.1))
        self.assertEqual(st.strip_amps, 0.34)

    def test_faults_and_unknown_lights(self) -> None:
        st = decode_status(bytes([0x33, 3, 0x12, 1, 0, 0, 0, 0]))
        self.assertFalse(st.led_rail_ok or st.supply_ok)
        self.assertEqual(st.firmware_version, "1.2")
        self.assertEqual(light_name(st.light), "state 0x33")

    async def test_the_boards_own_lights_cannot_be_set(self) -> None:
        async with Brain("can-test") as brain:
            with self.assertRaises(ValueError):
                await brain.set_light(Light.BOOTING)
        self.assertEqual(FakeBus.sent, [])

    async def test_config_changes_only_what_is_given(self) -> None:
        async with Brain("can-test") as brain:
            cfg = await brain.write_config(leds=40)
            self.assertEqual(FakeBus.sent, [bytes([6, 40, 0, 0xFF, 0])])
            self.assertEqual((cfg.leds, cfg.strip, cfg.brightness), (40, "rgb", 128))
            self.assertTrue(cfg.saved)
            self.assertEqual(await brain.read_config(), cfg)
            for bad in ({"leds": 301}, {"leds": 0}, {"brightness": 256}):
                with self.assertRaises(ValueError):
                    await brain.write_config(**bad)

    async def test_refused_config(self) -> None:
        FakeBus.config_result = 2
        async with Brain("can-test") as brain:
            with self.assertRaisesRegex(BrainError, "updating its firmware"):
                await brain.write_config(leds=40)

    async def test_silent_board(self) -> None:
        FakeBus.powered = False
        async with Brain("can-test") as brain:
            with self.assertRaisesRegex(BrainError, "E-Stop"):
                await brain.request_status(timeout=0.05)

    async def test_notices_another_host(self) -> None:
        async with Brain("can-test") as brain:
            self.assertIsNone(brain.other_host_age)
            assert FakeBus.current is not None
            FakeBus.current.receive(0x480, bytes([4]))  # only asks for status
            self.assertIsNone(brain.other_host_age)
            FakeBus.current.receive(0x480, bytes([1, 2]))
            self.assertIsNotNone(brain.other_host_age)


class LightRulesTest(unittest.TestCase):
    def light(self, **kwargs: object) -> Light:
        return LightRules().choose(Activity(**kwargs), 0.0)  # type: ignore[arg-type]

    def test_operations(self) -> None:
        self.assertEqual(self.light(), Light.IDLE)
        self.assertEqual(self.light(running=True), Light.RUNNING)
        self.assertEqual(self.light(running=True, holding_still=True), Light.IDLE)
        self.assertEqual(self.light(helper_running=True), Light.RUNNING)

    def test_episodes(self) -> None:
        def during(command: str, phase: str, **snap: object) -> Light:
            return self.light(
                running=True, command=command, episode={"phase": phase, **snap}
            )

        self.assertEqual(during("collect-data", "ready"), Light.RUNNING)
        self.assertEqual(during("collect-data", "recording"), Light.RECORDING)
        self.assertEqual(during("collect-data", "saving"), Light.SAVING)
        self.assertEqual(during("collect-data", "faulted"), Light.ERROR)
        # A policy episode records only when it has a dataset.
        self.assertEqual(during("run-policy", "recording"), Light.RUNNING)
        self.assertEqual(during("run-policy", "recording", dataset={}), Light.RUNNING)
        self.assertEqual(
            during("run-policy", "recording", dataset={"repoId": "a"}), Light.RECORDING
        )

    def test_a_motor_fault_has_to_last(self) -> None:
        rules, fault = LightRules(), Activity(motor_fault=True)
        self.assertEqual(rules.choose(fault, 100.0), Light.IDLE)
        self.assertEqual(rules.choose(fault, 100.0 + FAULT_SETTLE_S), Light.ERROR)
        self.assertEqual(rules.choose(Activity(), 110.0), Light.IDLE)
        self.assertEqual(rules.choose(fault, 111.0), Light.IDLE)

    def test_a_failed_operation_shows_for_a_while(self) -> None:
        rules, failed = LightRules(), Activity(failed_id="a")
        self.assertEqual(rules.choose(failed, 5.0), Light.ERROR)
        self.assertEqual(rules.choose(failed, 5.0 + FAILED_SHOWN_S), Light.IDLE)
        self.assertEqual(rules.choose(Activity(failed_id="b"), 90.0), Light.ERROR)

    def test_lockout_wins(self) -> None:
        self.assertEqual(self.light(running=True, locked_out=True), Light.ERROR)


class BrainLinkTest(_WithBus):
    def setUp(self) -> None:
        super().setUp()
        self.now = 1000.0
        self.activity = Activity()
        self.link = BrainLink(lambda: self.activity, "can-test")
        self.link._lock = asyncio.Lock()
        clock = patch.object(brain_module.time, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    async def ticks(self, seconds: float) -> list[bytes]:
        """What the link sends over the next ``seconds``."""
        before = len(FakeBus.sent)
        for _ in range(int(seconds * 2)):
            await self.link._tick(self.now)
            self.now += 0.5
        return FakeBus.sent[before:]

    async def test_repeats_the_state_and_follows_it(self) -> None:
        self.assertEqual(await self.ticks(2), [bytes([1, 1])] * 4)
        self.activity = Activity(running=True)
        self.assertEqual(await self.ticks(1), [bytes([1, 2])] * 2)

    async def test_searches_slowly_where_there_is_no_board(self) -> None:
        FakeBus.powered = False
        self.assertEqual(len(await self.ticks(60)), 6)

    async def test_slows_down_through_an_estop_and_recovers(self) -> None:
        await self.ticks(2)
        FakeBus.powered = False
        await self.ticks(4)
        self.assertEqual(len(await self.ticks(20)), 10)
        FakeBus.powered = True
        await self.ticks(2)
        self.assertEqual(len(await self.ticks(2)), 4)

    async def test_yields_to_another_process(self) -> None:
        await self.ticks(1)
        for _ in range(6):
            assert FakeBus.current is not None
            FakeBus.current.receive(0x480, bytes([1, 5]))
            self.assertEqual(await self.ticks(0.5), [])
        self.assertGreater(len(await self.ticks(3)), 0)

    async def test_reopens_a_bus_that_went_away(self) -> None:
        await self.ticks(1)
        first = FakeBus.current
        assert first is not None
        first.is_open = False
        self.assertGreater(len(await self.ticks(3)), 0)
        self.assertIsNot(FakeBus.current, first)

    async def test_no_interface_opens_nothing(self) -> None:
        with patch("almond_axol.cli.can.setup.iface_up", return_value=False):
            self.assertEqual(await self.ticks(30), [])
        self.assertIsNone(self.link._brain)

    async def test_sends_nothing_when_the_state_is_unknown(self) -> None:
        def broken() -> Activity:
            raise RuntimeError("no idea")

        self.link._activity = broken
        with self.assertRaises(RuntimeError):
            await self.link._tick(self.now)
        self.assertEqual(FakeBus.sent, [])


class BrainLinkThreadTest(_WithBus):
    async def test_start_pause_resume_shutdown(self) -> None:
        with patch.object(link_module, "REPEAT_S", 0.01):
            link = BrainLink(Activity, "can-test")
            link.pause()  # before start: nothing to close
            link.resume()
            await asyncio.to_thread(link.start)
            try:
                for _ in range(200):
                    if link._detected:
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(link._detected)
                await asyncio.to_thread(link.pause)
                self.assertIsNone(link._brain)
                sent = len(FakeBus.sent)
                await asyncio.sleep(0.05)
                self.assertEqual(len(FakeBus.sent), sent)
                link.resume()
            finally:
                await asyncio.to_thread(link.shutdown)
        assert link._thread is not None
        link._thread.join(2.0)
        self.assertFalse(link._thread.is_alive())


class ServerActivityTest(unittest.TestCase):
    def test_the_server_reports_what_it_is_doing(self) -> None:
        """The link swallows errors, so a broken report would only show as a
        strip stuck on "no host"."""
        from almond_axol.serve import app as app_module
        from tests.safety_isolation import NoBrain

        made: list = []

        class Capture(NoBrain):
            def __init__(self, activity) -> None:  # noqa: ANN001
                made.append(activity)

        with patch.object(app_module, "BrainLink", Capture):
            app_module.create_app()
        activity = made[0]()
        self.assertIsInstance(activity, Activity)
        self.assertEqual(LightRules().choose(activity, 0.0), Light.IDLE)


def _brain_image() -> bytes:
    ident = BRAIN.ident_magic + bytes((0, 1)) + b"Dec 31 2026 00:51:08".ljust(22, b"\0")
    body = bytes(range(256)) * 12
    return body[:100] + ident + body[:2860]


class FakeBrainBoard(FakeBoard):
    ID_CMD, ID_REPLY, ID_DATA = 0x480, 0x483, 0x484
    SPEC = BRAIN


class BrainFirmwareTest(unittest.IsolatedAsyncioTestCase):
    async def test_flashes_and_confirms_on_its_own_ids(self) -> None:
        board, image = FakeBrainBoard(), parse_image(_brain_image())
        self.assertEqual((image.version, image.built), ("0.1", "Dec 31 2026 00:51:08"))
        with patch.object(lift_firmware.asyncio, "sleep", _no_sleep):
            info = await BrainFirmwareUpdater(board).flash(  # type: ignore[arg-type]
                image, log=lambda _m: None
            )
        assert info is not None
        self.assertEqual(info.build_id, image.build_id)
        self.assertEqual(bytes(board.image), image.data)

    def test_refuses_the_lifts_firmware(self) -> None:
        with self.assertRaisesRegex(FirmwareUpdateError, "Axol Brain"):
            parse_image(_image())


class BrainCliTest(_WithBus):
    def run_cli(self, *argv: str) -> str:
        parser = argparse.ArgumentParser()
        brain_cli.add_parser(parser.add_subparsers())
        args = parser.parse_args(list(argv))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args.func(args)
        return out.getvalue()

    async def cli(self, *argv: str) -> str:
        return await asyncio.to_thread(self.run_cli, *argv)

    async def test_status(self) -> None:
        out = await self.cli("brain.status")
        self.assertIn("lights: no host | supply 24.1 V", out)
        self.assertIn("22 LEDs, RGB, brightness 128 of 255 (defaults)", out)

    async def test_config(self) -> None:
        out = await self.cli("brain.config", "--leds", "40", "--strip", "rgbw")
        self.assertIn("40 LEDs, RGBW, brightness 128 of 255", out)
        with self.assertRaisesRegex(SystemExit, "leds must be 1 to 300"):
            await self.cli("brain.config", "--leds", "999")

    async def test_set_checks_for_a_board_first(self) -> None:
        FakeBus.powered = False
        with self.assertRaisesRegex(SystemExit, "not answering"):
            await self.cli("brain.set", "error")
        self.assertEqual({d[0] for d in FakeBus.sent}, {4})


if __name__ == "__main__":
    unittest.main()
