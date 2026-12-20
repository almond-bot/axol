"""Jelly on the computer's own CAN interfaces (``axol can.setup``)."""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.cli.can import setup

B = setup.CAN_BASE
C = setup.CAN_CHEST
PORT0 = setup.DirectPort("81102f0000.mttcan", "0x0", "0")
PORT1 = setup.DirectPort("8110300000.mttcan", "0x0", "0")
PORTS = {"can0": PORT0, "can1": PORT1}


def _quiet() -> contextlib.AbstractContextManager[object]:
    return contextlib.redirect_stdout(io.StringIO())


class RulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = Path(tempfile.mkdtemp()) / "90-can-direct.rules"

    def test_rules_round_trip(self) -> None:
        assigned = {B: (PORT0, "can0"), C: (PORT1, "can1")}
        text = setup._direct_jelly_rules(assigned)
        self.assertIn(
            'KERNELS=="81102f0000.mttcan", ATTR{dev_id}=="0x0", '
            f'ATTR{{dev_port}}=="0", NAME="{B}"',
            text,
        )
        self.rules.write_text(text)
        self.assertEqual(setup.configured_direct_jelly(self.rules), assigned)

    def test_no_assignment_is_no_rules(self) -> None:
        self.assertEqual(setup._direct_jelly_rules({}), "")

    def test_missing_or_hand_edited_rules_are_ignored(self) -> None:
        self.assertEqual(setup.configured_direct_jelly(self.rules), {})
        self.rules.write_text(
            "# Jelly wheel bus on the computer's CAN interface can0\n"
            'SUBSYSTEM=="net", ACTION=="add", KERNELS=="x;y", '
            'ATTR{dev_id}=="0x0", ATTR{dev_port}=="0", NAME="can_alm_axol_b"\n'
            "# Jelly wheel bus on the computer's CAN interface can1\n"
            'SUBSYSTEM=="net", ACTION=="add", KERNELS=="dev", '
            'ATTR{dev_id}=="0x0", ATTR{dev_port}=="0", NAME="eth0"\n'
        )
        self.assertEqual(setup.configured_direct_jelly(self.rules), {})


class IdentifyDirectBusTest(unittest.TestCase):
    def _identify(self, *, arm: bool, shoulder: bool, jelly_found, was_up=False):
        with (
            patch.object(setup, "iface_up", return_value=was_up),
            patch.object(setup, "_can_bitrate", return_value=setup._BITRATE),
            patch.object(setup, "bring_up_interfaces"),
            patch.object(setup, "_probe_axol_shoulder", return_value=shoulder),
            patch.object(
                setup, "_probe_jelly_bus", return_value=jelly_found
            ) as jelly_probe,
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            found = setup._identify_direct_bus("can0", arm=arm, jelly=True)
        return found, jelly_probe, root

    def test_jelly_found_stays_up(self) -> None:
        found, _probe, root = self._identify(
            arm=False, shoulder=False, jelly_found="shared"
        )
        self.assertEqual(found, "shared")
        root.assert_not_called()

    def test_arm_is_asked_first_and_never_probed_for_jelly(self) -> None:
        found, jelly_probe, _root = self._identify(
            arm=True, shoulder=True, jelly_found="wheels"
        )
        self.assertEqual(found, "arm")
        jelly_probe.assert_not_called()

    def test_silent_interface_is_taken_down_again(self) -> None:
        found, _probe, root = self._identify(arm=True, shoulder=False, jelly_found=None)
        self.assertIsNone(found)
        root.assert_called_once_with(["ip", "link", "set", "can0", "down"], check=False)


class FindDirectBusesTest(unittest.TestCase):
    def test_hub_attached_probes_only_built_in_ports_for_jelly(self) -> None:
        ports = {**PORTS, B: setup.DirectPort("8110330000.mttcan", "0x0", "0")}
        answers = {"can0": None, "can1": "wheels", B: "chest"}
        calls = []

        def identify(name: str, *, arm: bool, jelly: bool):
            calls.append((name, arm, jelly))
            return answers[name]

        with (
            patch.object(
                setup, "_direct_arm_candidates", return_value=["can0", "can1", "usb0"]
            ),
            patch.object(setup, "_direct_port", side_effect=ports.get),
            patch.object(setup, "_identify_direct_bus", side_effect=identify),
            _quiet(),
        ):
            arms, jelly = setup._find_direct_buses(set(), arms=False, jelly=True)
        self.assertEqual(arms, (None, None))
        self.assertEqual(jelly, [("can1", "wheels"), (B, "chest")])
        # The USB adapter is left to the serial-based detection.
        self.assertEqual(
            calls,
            [("can0", False, True), ("can1", False, True), (B, False, True)],
        )

    def test_nothing_to_look_for_probes_nothing(self) -> None:
        with patch.object(setup, "_direct_arm_candidates") as candidates:
            self.assertEqual(
                setup._find_direct_buses(set(), arms=False, jelly=False),
                ((None, None), []),
            )
        candidates.assert_not_called()


class AssignDirectJellyTest(unittest.TestCase):
    def _assign(self, found, roles, verified=(), configured=None, present=True):
        with (
            patch.object(
                setup, "configured_direct_jelly", return_value=configured or {}
            ),
            patch.object(setup, "_direct_port", side_effect=lambda n: PORTS.get(n)),
            patch.object(
                setup,
                "_iface_of_direct_port",
                return_value="can0" if present else None,
            ),
            _quiet() as output,
        ):
            assigned, left = setup._assign_direct_jelly(
                found, setup.SingleBusRoles(*roles), set(verified)
            )
        return assigned, left, output.getvalue()

    def test_shared_bus_on_can0_takes_the_wheel_name(self) -> None:
        assigned, roles, _ = self._assign([("can0", "shared")], (None, None, False))
        self.assertEqual(assigned, {B: (PORT0, "can0")})
        self.assertEqual(roles, (None, None, True))

    def test_answering_usb_adapter_keeps_the_role(self) -> None:
        assigned, roles, output = self._assign(
            [("can0", "wheels")], ("USB", None, False), verified={"wheels"}
        )
        self.assertEqual(assigned, {})
        self.assertEqual(roles, ("USB", None, False))
        self.assertIn("Using the USB adapter", output)

    def test_built_in_port_replaces_a_stale_usb_pin(self) -> None:
        assigned, roles, _ = self._assign([("can0", "wheels")], ("OLD", None, False))
        self.assertEqual(assigned, {B: (PORT0, "can0")})
        self.assertEqual(roles.wheels, None)

    def test_shared_bus_drops_an_unverified_chest_pin(self) -> None:
        _, roles, _ = self._assign([("can0", "shared")], (None, "CHEST", False))
        self.assertEqual(roles, (None, None, True))

    def test_lift_on_its_own_port(self) -> None:
        assigned, _, _ = self._assign(
            [("can0", "wheels"), ("can1", "chest")], (None, None, False)
        )
        self.assertEqual(assigned, {B: (PORT0, "can0"), C: (PORT1, "can1")})

    def test_renamed_port_keeps_its_kernel_name(self) -> None:
        with patch.dict(PORTS, {B: PORT0}):
            assigned, _, _ = self._assign(
                [(B, "wheels")], (None, None, False), configured={B: (PORT0, "can0")}
            )
        self.assertEqual(assigned, {B: (PORT0, "can0")})

    def test_silent_configured_port_is_kept(self) -> None:
        assigned, _, output = self._assign(
            [], (None, None, False), configured={B: (PORT0, "can0")}
        )
        self.assertEqual(assigned, {B: (PORT0, "can0")})
        self.assertIn("nothing answered on can0", output)

    def test_configured_port_yields_to_a_usb_wheel_adapter(self) -> None:
        assigned, _, _ = self._assign(
            [], ("USB", None, False), configured={B: (PORT0, "can0")}
        )
        self.assertEqual(assigned, {})


class ApplyDirectJellyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.rules = self.dir / "90-can-direct.rules"
        self.cron = self.dir / "startup.sh"
        self.cron.touch()

    def _apply(self, assigned, current_name="can0", taken=False):
        published: dict[Path, str] = {}

        def publish(path: Path, content: str, **_kwargs: object) -> None:
            published[path] = content
            path.write_text(content)

        with (
            patch.object(setup, "_DIRECT_RULES_FILE", self.rules),
            patch.object(setup, "_CRON_SCRIPT", self.cron),
            patch.object(setup, "_publish_privileged_text", side_effect=publish),
            patch.object(setup, "_iface_of_direct_port", return_value=current_name),
            patch.object(setup, "_iface_present", return_value=True),
            patch.object(setup, "_interface_name_taken", return_value=taken),
            patch.object(setup, "_write_modules_load") as modules,
            patch.object(setup, "_register_cron") as cron,
            patch.object(setup, "bring_up_interfaces") as bring_up,
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            setup._apply_direct_jelly(assigned)
        return published, modules, cron, bring_up, root

    def test_renames_persists_and_brings_up(self) -> None:
        published, modules, cron, bring_up, root = self._apply({B: (PORT0, "can0")})
        self.assertIn(f'NAME="{B}"', published[self.rules])
        commands = [call.args[0] for call in root.call_args_list]
        self.assertIn(["udevadm", "control", "--reload-rules"], commands)
        self.assertIn(["ip", "link", "set", "can0", "down"], commands)
        self.assertIn(["ip", "link", "set", "can0", "name", B], commands)
        modules.assert_called_once()
        cron.assert_called_once()
        bring_up.assert_called_once_with([B], force_cycle=True)

    def test_taken_name_stops_setup(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            _published, _modules, _cron, _bring_up, root = self._apply(
                {B: (PORT0, "can0")}, taken=True
            )

    def test_unchanged_setup_writes_no_rules(self) -> None:
        self.rules.write_text(setup._direct_jelly_rules({B: (PORT0, "can0")}))
        published, _modules, _cron, _bring_up, root = self._apply(
            {B: (PORT0, "can0")}, current_name=B
        )
        self.assertEqual(published, {})
        root.assert_not_called()

    def test_dropped_assignment_removes_the_rules(self) -> None:
        self.rules.write_text(setup._direct_jelly_rules({B: (PORT0, "can0")}))
        _published, modules, _cron, bring_up, root = self._apply({})
        root.assert_any_call(["rm", "-f", str(self.rules)], check=True)
        modules.assert_called_once()
        bring_up.assert_not_called()


class ReleaseDirectJellyTest(unittest.TestCase):
    def test_port_losing_its_jelly_name_gets_its_kernel_name_back(self) -> None:
        with (
            patch.object(
                setup, "configured_direct_jelly", return_value={B: (PORT0, "can0")}
            ),
            patch.object(setup, "_iface_of_direct_port", return_value=B),
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            setup._release_direct_jelly({})
        root.assert_any_call(["ip", "link", "set", B, "name", "can0"], check=True)

    def test_port_whose_kernel_name_a_usb_adapter_took_moves_to_a_free_name(
        self,
    ) -> None:
        # A USB wheel adapter plugged in while the built-in port held
        # can_alm_axol_b came up as can0, the port's kernel name. The port
        # must still give up can_alm_axol_b, or the adapter can't take it.
        taken = {B, "can0", "can1", "can2", "can3"}
        with (
            patch.object(
                setup, "configured_direct_jelly", return_value={B: (PORT0, "can0")}
            ),
            patch.object(setup, "_iface_of_direct_port", return_value=B),
            patch.object(
                setup, "_interface_name_taken", side_effect=lambda n: n in taken
            ),
            patch.object(setup, "run_root") as root,
            _quiet(),
        ):
            setup._release_direct_jelly({})
        root.assert_any_call(["ip", "link", "set", B, "down"], check=True)
        root.assert_any_call(["ip", "link", "set", B, "name", "can4"], check=True)

    def test_port_keeping_its_name_is_left_alone(self) -> None:
        with (
            patch.object(
                setup, "configured_direct_jelly", return_value={B: (PORT0, "can0")}
            ),
            patch.object(setup, "_iface_of_direct_port", return_value=B),
            patch.object(setup, "run_root") as root,
        ):
            setup._release_direct_jelly({B: (PORT0, "can0")})
        root.assert_not_called()


class ModulesLoadTest(unittest.TestCase):
    def test_jelly_port_driver_loads_at_boot(self) -> None:
        published: dict[Path, str] = {}
        with (
            patch.object(
                setup, "configured_direct_jelly", return_value={B: (PORT0, "can0")}
            ),
            patch.object(setup, "_iface_of_direct_port", return_value=B),
            patch.object(setup, "_driver_module", return_value="mttcan"),
            patch.object(setup, "_MODULES_LOAD_FILE", Path("/nonexistent/axol.conf")),
            patch.object(
                setup,
                "_publish_privileged_text",
                side_effect=lambda path, content, **_: published.update(
                    {path: content}
                ),
            ),
        ):
            setup._write_modules_load(())
        self.assertIn("mttcan\n", published[Path("/nonexistent/axol.conf")])


class FindSingleSerialsVerifiedTest(unittest.TestCase):
    def _find(self, *, attached, identity, configured):
        verified: set[str] = set()
        with (
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: configured if name == B else None,
            ),
            patch.object(setup, "_mantis_claimed_serials", return_value=set()),
            patch.object(setup, "_detect_single_serials", return_value=attached),
            patch.object(setup, "_scan_adapters", return_value={}),
            patch.object(setup, "_identify_adapter", return_value=identity),
            _quiet(),
        ):
            roles = setup._find_single_serials(
                None, interactive=False, verified=verified
            )
        return roles, verified

    def test_answering_adapter_is_verified(self) -> None:
        roles, verified = self._find(
            attached=["S1"], identity="wheels", configured=None
        )
        self.assertEqual(roles.wheels, "S1")
        self.assertEqual(verified, {"wheels"})

    def test_kept_unplugged_pin_is_not_verified(self) -> None:
        roles, verified = self._find(attached=[], identity=None, configured="OLD")
        self.assertEqual(roles.wheels, "OLD")
        self.assertEqual(verified, set())


class RunWithJellyOnTheComputerTest(unittest.TestCase):
    def test_hub_arms_and_jelly_on_can0(self) -> None:
        with (
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_find_dual_serials", return_value=("HUB", None)),
            patch.object(
                setup,
                "_find_single_serials",
                return_value=setup.SingleBusRoles(None, None),
            ),
            patch.object(
                setup, "_attached_supported_usb_serials", return_value={"HUB"}
            ),
            patch.object(
                setup,
                "_find_direct_buses",
                return_value=((None, None), [("can0", "shared")]),
            ) as find,
            patch.object(setup, "configured_direct_jelly", return_value={}),
            patch.object(setup, "_direct_port", side_effect=PORTS.get),
            patch.object(setup, "_release_direct_jelly") as release,
            patch.object(setup, "_apply_setup") as apply_setup,
            patch.object(setup, "_apply_direct_jelly") as apply_jelly,
            patch.object(setup, "_forget_direct_arms"),
            patch.object(setup, "_pull_factory_calibration"),
            _quiet() as output,
        ):
            setup._run_locked(argparse.Namespace(left=None, right=None))
        self.assertEqual(find.call_args.kwargs, {"arms": False, "jelly": True})
        release.assert_called_once_with({B: (PORT0, "can0")})
        apply_setup.assert_called_once_with("HUB", None, None)
        apply_jelly.assert_called_once_with({B: (PORT0, "can0")})
        text = output.getvalue()
        self.assertIn(f"Wheels   : {B} (the computer's can0)", text)
        self.assertIn("Jelly lift shares the wheel bus", text)


if __name__ == "__main__":
    unittest.main()


class Mic74xTransceiverTest(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.version = root / "version"
        self.controller = root / "c610000.i2c"
        (self.controller / "i2c-3").mkdir(parents=True)
        patches = (
            patch.object(setup, "_ADVANTECH_VERSION_FILE", self.version),
            patch.object(setup, "_MIC74X_I2C_CONTROLLER", self.controller),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _enable(self) -> list[list[str]]:
        with patch.object(setup, "run_root") as run_root:
            setup._enable_board_can_transceivers()
        return [call.args[0] for call in run_root.call_args_list]

    def test_mic742_switches_the_transceivers_on(self) -> None:
        self.version.write_text("MIC-742_Thor_7.2_V1.0.0, 1:168198a\n")
        self.assertEqual(
            self._enable(),
            [
                ["i2cset", "-f", "-y", "3", "0x74", "0x03", "0x0f"],
                ["i2cset", "-f", "-y", "3", "0x74", "0x07", "0x0f"],
            ],
        )

    def test_other_boards_are_left_alone(self) -> None:
        self.assertEqual(self._enable(), [])
        for other in ("MIC-7420_Orin_V1\n", "MIC-713_OrinNX_6.0\n"):
            self.version.write_text(other)
            self.assertEqual(self._enable(), [])

    def test_bringup_script_switches_them_on(self) -> None:
        text = setup._mic74x_transceiver_script()
        self.assertIn(f"grep -qsE '^MIC-74[23]' {self.version}", text)
        self.assertIn(f"for BUS in {self.controller}/i2c-*; do", text)
        self.assertIn('i2cset -f -y "${BUS##*/i2c-}" 0x74 0x07 0x0f || true', text)
