"""Hardware IDs: Damiao motors get an ID from their factory calibration
registers, and arms, grippers and Jelly's base get theirs from their motors."""

from __future__ import annotations

import asyncio
import struct
import unittest
from types import SimpleNamespace

from almond_axol.robot import hardware_ids as hw

REGISTERS = {
    17: 0.4312877,  # rs
    18: 1.02e-4,  # ls
    19: 0.00512,  # flux
    52: 123.25,  # k1
    53: -41.5,  # k2
    14: 5012,  # sw_ver
    36: 3,  # sub_ver
    13: 0,  # hw_ver
    15: 0,  # sn
    16: 14,  # npp
    20: 10.0,  # gr
}


def _f32(value: float) -> float:
    """The value as the motor's float32 register reads back."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _damiao(motor_id: int, registers: dict[int, float | int] | None) -> object:
    """A DamiaoMotor whose register reads come from ``registers`` (``None``:
    a motor that never answers)."""
    from almond_axol.motor.damiao import DamiaoMotor

    driver = object.__new__(DamiaoMotor)
    driver._motor_id = motor_id

    async def read(rid: int, timeout: float = 0.2, attempts: int = 5):
        if registers is None or rid not in registers:
            raise TimeoutError
        value = registers[rid]
        return _f32(value) if isinstance(value, float) else value

    driver._read_register = read  # type: ignore[method-assign]
    return driver


class DamiaoIdTest(unittest.TestCase):
    def _values(self, **change: float) -> dict[str, float]:
        names = dict(hw.DAMIAO_ID_REGISTERS)
        out = {name: _f32(REGISTERS[rid]) for name, rid in names.items()}
        out.update(change)
        return out

    def test_the_id_follows_the_calibration_registers(self) -> None:
        first = hw.damiao_id(self._values())
        self.assertRegex(first, r"^DM-[0-9A-F]{12}$")
        self.assertEqual(hw.damiao_id(self._values()), first)
        # Firmware and model registers are not part of it.
        self.assertEqual(hw.damiao_id({**self._values(), "sw_ver": 9999}), first)
        for name in ("rs", "ls", "flux", "k1", "k2"):
            other = self._values(**{name: self._values()[name] * 1.001 + 1e-6})
            self.assertNotEqual(hw.damiao_id(other), first, name)

    def test_missing_or_blank_registers(self) -> None:
        values = self._values()
        del values["k1"], values["k2"]
        # A firmware without k1/k2 still gets an ID from what it has.
        self.assertRegex(hw.damiao_id(values), r"^DM-")
        self.assertNotEqual(hw.damiao_id(values), hw.damiao_id(self._values()))
        self.assertEqual(hw.damiao_id({}), "")
        zeros = {name: 0.0 for name, _ in hw.DAMIAO_ID_REGISTERS}
        self.assertEqual(hw.damiao_id(zeros), "")

    def test_combined_ids(self) -> None:
        a = hw.combined_id("JB", ["DM-1", "DM-2", "DM-3", "DM-4"])
        self.assertRegex(a, r"^JB-[0-9A-F]{12}$")
        self.assertNotEqual(a, hw.combined_id("JB", ["DM-1", "DM-2", "DM-3", "DM-5"]))
        self.assertEqual(hw.combined_id("JB", ["DM-1", ""]), "")
        self.assertEqual(hw.combined_id("JB", []), "")


class ReadTest(unittest.TestCase):
    def test_read_damiao(self) -> None:
        entry = asyncio.run(hw.read_damiao(_damiao(8, REGISTERS)))
        self.assertEqual(entry["type"], "damiao")
        self.assertEqual(entry["can_id"], 8)
        self.assertRegex(entry["id"], r"^DM-")
        self.assertEqual(entry["firmware"], "5012.3")
        self.assertEqual(entry["registers"]["sw_ver"], 5012)
        self.assertNotIn("problem", entry)
        # The same motor read again gives the same ID.
        again = asyncio.run(hw.read_damiao(_damiao(8, REGISTERS)))
        self.assertEqual(again["id"], entry["id"])

    def test_a_silent_motor(self) -> None:
        entry = asyncio.run(hw.read_damiao(_damiao(3, None)))
        self.assertEqual(entry["id"], "")
        self.assertIn("did not answer", entry["problem"])

    def test_read_arm(self) -> None:
        from almond_axol.constants import Joint

        def myactuator(motor_id: int) -> object:
            return SimpleNamespace(
                _motor_id=motor_id, _model="RMD-X6-P20-60", _fw_version=2026052501
            )

        wrist_2 = {**REGISTERS, 52: 7.0}
        wrist_3 = {**REGISTERS, 52: 8.0}
        gripper = {**REGISTERS, 52: 9.0}
        motors = {
            Joint.SHOULDER_1: myactuator(1),
            Joint.WRIST_2: _damiao(6, wrist_2),
            Joint.WRIST_3: _damiao(7, wrist_3),
            Joint.GRIPPER: _damiao(8, gripper),
        }
        arm = SimpleNamespace(
            motors={j: SimpleNamespace(_driver=d) for j, d in motors.items()}
        )
        parts = asyncio.run(hw.read_arm(arm))
        shoulder = parts["arm"]["motors"]["shoulder_1"]
        self.assertEqual(shoulder["model"], "RMD-X6-P20-60")
        self.assertEqual(shoulder["firmware"], "2026052501")
        ids = [parts["arm"]["motors"][j]["id"] for j in ("wrist_2", "wrist_3")]
        self.assertEqual(parts["arm"]["id"], hw.combined_id("ARM", ids))
        self.assertRegex(parts["gripper"]["id"], r"^DM-")
        self.assertEqual(len({*ids, parts["gripper"]["id"]}), 3)
        self.assertNotIn("gripper", parts["arm"]["motors"])


class DocumentTest(unittest.TestCase):
    def test_metadata_and_duplicates(self) -> None:
        from almond_axol.synthetic.episode import synthetic_hardware

        doc = synthetic_hardware("HUB1")
        self.assertEqual(doc, synthetic_hardware("HUB1"))
        self.assertNotEqual(
            doc["left_gripper"]["id"], synthetic_hardware("HUB2")["left_gripper"]["id"]
        )
        meta = hw.episode_metadata(doc, "ab" * 32)
        self.assertEqual(meta["status"], "read")
        self.assertEqual(meta["left_gripper.id"], doc["left_gripper"]["id"])
        self.assertEqual(meta["left_gripper.type"], "parallel")
        self.assertEqual(meta["jelly_base.id"], doc["jelly_base"]["id"])
        self.assertIn("front_left=DM-", meta["jelly_base.wheels"])
        self.assertEqual(meta["lift.build_id"], "0x5eed0009")
        self.assertEqual(meta["synthetic"], "true")
        devices = dict(pair.split("=") for pair in meta["devices"].split(", "))
        self.assertEqual(devices["left_gripper"], doc["left_gripper"]["id"])
        self.assertEqual(devices["jelly"], doc["jelly_base"]["id"])
        self.assertEqual(devices["right_arm"], doc["right_arm"]["id"])
        self.assertNotIn("duplicate_ids", meta)
        self.assertTrue(all(isinstance(v, str) for v in meta.values()))

        doc["right_gripper"]["motor"]["id"] = doc["left_gripper"]["motor"]["id"]
        dupes = hw.duplicate_ids(doc)
        self.assertEqual(len(dupes), 1)
        self.assertIn("left gripper, right gripper", dupes[0])
        self.assertEqual(hw.episode_metadata(None), {"status": "not read"})


class LiftFirmwareTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_board_firmware_is_read_and_its_listener_removed(self) -> None:
        from almond_axol.robot import lift as lift_module
        from almond_axol.robot.lift_firmware import FirmwareInfo

        bus = SimpleNamespace(_listeners=[])
        bus._add_listener = bus._listeners.append
        lift = object.__new__(lift_module.Lift)
        lift._bus = bus

        async def info(self, timeout: float = 0.3, retries: int = 3):  # noqa: ANN001
            return FirmwareInfo(state=0, version="0.9", build_id=0x1234ABCD)

        from unittest import mock

        with mock.patch(
            "almond_axol.robot.lift_firmware.LiftFirmwareUpdater.info", info
        ):
            got = await lift.read_firmware()
        self.assertEqual(got, {"firmware": "0.9", "build_id": "0x1234abcd"})
        self.assertEqual(lift.firmware, got)
        self.assertEqual(bus._listeners, [])

        async def silent(self, timeout: float = 0.3, retries: int = 3):  # noqa: ANN001
            return None

        with mock.patch(
            "almond_axol.robot.lift_firmware.LiftFirmwareUpdater.info", silent
        ):
            self.assertEqual(await lift.read_firmware(), {})
        self.assertEqual(lift.firmware, {})


if __name__ == "__main__":
    unittest.main()
