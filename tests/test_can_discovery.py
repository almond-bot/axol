from __future__ import annotations

import asyncio
import contextlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from almond_axol.cli.can import setup
from almond_axol.serve import app as app_module
from almond_axol.serve.manager import Session
from almond_axol.serve.settings import SettingsStore
from tests.safety_isolation import setUpModule, tearDownModule  # noqa: F401
from tests.test_serve_session_reservation import (
    _Jelly,
    _Manager,
    _Robot,
    _Runner,
    _test_app,
)


def _adapter(
    serial: str,
    identity: str,
    names: tuple[str, ...],
    dev_ids: tuple[int, ...],
    *,
    vid: str = setup._VID,
    pid: str = setup._PID,
) -> dict:
    del serial
    return {
        "vid": vid,
        "pid": pid,
        "dev_ids": set(dev_ids),
        "interfaces": list(zip(names, dev_ids, strict=True)),
        "physical_identities": [
            (name, dev_id, identity)
            for name, dev_id in zip(names, dev_ids, strict=True)
        ],
    }


def _state(
    *,
    profiles: set[str] | frozenset[str] = frozenset(),
    candidates: tuple[tuple[str, str], ...] = (),
    validation: tuple[tuple[str, ...], ...] = (),
    jelly_bus_unresolved: bool = True,
) -> setup.AttachedHubState:
    return setup.AttachedHubState(
        configured_profiles=frozenset(profiles),
        candidate_identities=candidates,
        validation_identity=validation,
        jelly_bus_unresolved=jelly_bus_unresolved,
    )


class AttachedHubStateTest(unittest.TestCase):
    def _snapshot(
        self,
        *,
        devices: tuple[tuple[str, str], ...],
        adapters: dict[str, dict],
        dual: dict[str, str | None] | None = None,
        wheels: str | None = None,
        chest: str | None = None,
    ) -> setup.AttachedHubState:
        claims = dual or {"axol": None, "mantis": None}
        singles = {setup.CAN_BASE: wheels, setup.CAN_CHEST: chest}
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup, "_configured_profile_usb_serials", return_value=claims),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: singles[name],
            ),
            patch.object(setup, "_scan_adapters", return_value=adapters),
        ):
            return setup.attached_hub_state()

    def test_wheel_and_chest_only_are_not_unassigned_hubs(self) -> None:
        for role in ("wheel", "chest"):
            with self.subTest(role=role):
                state = self._snapshot(
                    devices=(("1-1", "SINGLE"),),
                    adapters={"SINGLE": _adapter("SINGLE", "1-1", ("can0",), (0,))},
                    wheels="SINGLE" if role == "wheel" else None,
                    chest="SINGLE" if role == "chest" else None,
                )
                self.assertEqual(state.candidate_count, 0)
                self.assertEqual(state.configured_profiles, frozenset())
                # Checked once all the same: its cable may have moved.
                self.assertTrue(state.validation_identity)

    def test_unpinned_single_channel_adapter_starts_discovery(self) -> None:
        # A fresh Jelly wheel-bus or chest-bus adapter enumerates as an
        # anonymous canX; hosted discovery must probe and pin it just like a
        # fresh hub, so it is a candidate with a validation epoch.
        state = self._snapshot(
            devices=(("1-1", "SINGLE"),),
            adapters={"SINGLE": _adapter("SINGLE", "1-1", ("can0",), (0,))},
        )
        self.assertEqual(state.candidate_identities, (("1-1", "SINGLE"),))
        self.assertTrue(state.validation_identity)

        # Pinned to both buses at once is a conflict that also needs a pass.
        conflict = self._snapshot(
            devices=(("1-1", "SINGLE"),),
            adapters={"SINGLE": _adapter("SINGLE", "1-1", (setup.CAN_BASE,), (0,))},
            wheels="SINGLE",
            chest="SINGLE",
        )
        self.assertEqual(conflict.candidate_count, 1)

    def test_axol_plus_wheel_has_one_trusted_profile_and_no_candidate(self) -> None:
        state = self._snapshot(
            devices=(("1-1", "AXOL"), ("1-2", "WHEEL")),
            adapters={
                "AXOL": _adapter(
                    "AXOL", "1-1", (setup.CAN_LEFT, setup.CAN_RIGHT), (0, 1)
                ),
                "WHEEL": _adapter("WHEEL", "1-2", (setup.CAN_BASE,), (0,)),
            },
            dual={"axol": "AXOL", "mantis": None},
            wheels="WHEEL",
        )
        self.assertEqual(state.configured_profiles, frozenset({"axol"}))
        self.assertEqual(state.candidate_count, 0)
        self.assertTrue(state.validation_identity)

    def test_silent_hub_with_pinned_wheel_leaves_the_jelly_bus_resolved(
        self,
    ) -> None:
        # Axol on Jelly with the arms unpowered: only the hub is unresolved,
        # so retrying it has no reason to touch the pinned wheel bus.
        hub_only = self._snapshot(
            devices=(("1-1", "HUB"), ("1-2", "WHEEL")),
            adapters={
                "HUB": _adapter("HUB", "1-1", ("can1", "can2"), (0, 1)),
                "WHEEL": _adapter("WHEEL", "1-2", (setup.CAN_BASE,), (0,)),
            },
            wheels="WHEEL",
        )
        self.assertEqual(hub_only.candidate_identities, (("1-1", "HUB"),))
        self.assertFalse(hub_only.jelly_bus_unresolved)

        nothing = self._snapshot(
            devices=(("1-2", "WHEEL"),),
            adapters={"WHEEL": _adapter("WHEEL", "1-2", (setup.CAN_BASE,), (0,))},
            wheels="WHEEL",
        )
        self.assertFalse(nothing.jelly_bus_unresolved)

    def test_unresolved_single_or_reclaimed_pin_marks_the_jelly_bus(self) -> None:
        fresh_single = self._snapshot(
            devices=(("1-1", "HUB"), ("1-2", "SINGLE")),
            adapters={
                "HUB": _adapter("HUB", "1-1", ("can1", "can2"), (0, 1)),
                "SINGLE": _adapter("SINGLE", "1-2", ("can0",), (0,)),
            },
        )
        self.assertTrue(fresh_single.jelly_bus_unresolved)

        # A dual hub enumerating under a serial pinned as the wheel bus: its
        # identity rewrites the wheel assignment, so Jelly is at stake too.
        reclaimed = self._snapshot(
            devices=(("1-1", "HUB"),),
            adapters={"HUB": _adapter("HUB", "1-1", ("can1", "can2"), (0, 1))},
            wheels="HUB",
        )
        self.assertTrue(reclaimed.jelly_bus_unresolved)

        before_driver = self._snapshot(devices=(("1-1", "RAW"),), adapters={})
        self.assertTrue(before_driver.jelly_bus_unresolved)

    def test_cross_role_or_duplicate_physical_claim_is_never_trusted(self) -> None:
        overlap = self._snapshot(
            devices=(("1-1", "SHARED"),),
            adapters={
                "SHARED": _adapter(
                    "SHARED", "1-1", (setup.CAN_LEFT, setup.CAN_RIGHT), (0, 1)
                )
            },
            dual={"axol": "SHARED", "mantis": None},
            wheels="SHARED",
        )
        self.assertFalse(overlap.configured_profiles)
        self.assertEqual(overlap.candidate_count, 1)

        duplicate = self._snapshot(
            devices=(("1-1", "DUP"), ("1-2", "DUP")),
            adapters={
                "DUP": _adapter("DUP", "1-1", (setup.CAN_LEFT, setup.CAN_RIGHT), (0, 1))
            },
            dual={"axol": "DUP", "mantis": None},
        )
        self.assertFalse(duplicate.configured_profiles)
        self.assertEqual(duplicate.candidate_count, 2)

    def test_profile_names_must_belong_to_the_claimed_serial(self) -> None:
        state = self._snapshot(
            devices=(("1-1", "AXOL"),),
            adapters={
                "AXOL": _adapter("AXOL", "1-1", ("can2", "can3"), (0, 1)),
                "STALE": _adapter(
                    "STALE",
                    "9-9",
                    (setup.CAN_LEFT, setup.CAN_RIGHT),
                    (0, 1),
                    vid="1209",
                    pid="2323",
                ),
            },
            dual={"axol": "AXOL", "mantis": None},
        )
        self.assertFalse(state.configured_profiles)
        self.assertEqual(state.candidate_identities, (("1-1", "AXOL"),))

    def test_predriver_bootstrap_rejects_names_occupied_by_another_serial(
        self,
    ) -> None:
        state = self._snapshot(
            devices=(("1-1", "AXOL"),),
            adapters={
                "STALE": _adapter(
                    "STALE",
                    "9-9",
                    (setup.CAN_LEFT, setup.CAN_RIGHT),
                    (0, 1),
                    vid="1209",
                    pid="2323",
                )
            },
            dual={"axol": "AXOL", "mantis": None},
        )
        self.assertFalse(state.configured_profiles)
        self.assertEqual(state.candidate_identities, (("1-1", "AXOL"),))

    def test_generic_non_hub_single_channel_adapter_remains_detectable(self) -> None:
        generic = _adapter("GENERIC", "2-1", ("can7",), (0,), vid="1209", pid="2323")
        with (
            patch.object(setup, "_attached_supported_usb_devices", return_value=()),
            patch.object(setup, "_scan_adapters", return_value={"GENERIC": generic}),
        ):
            self.assertEqual(setup._detect_single_serials(set()), ["GENERIC"])


class HeadlessHubResolverTest(unittest.TestCase):
    def setUp(self) -> None:
        # The refresh compares against the host's installed scripts, so on a
        # set-up robot it would try to rewrite them through sudo.
        refresh = patch.object(setup, "_refresh_generated_can_scripts")
        refresh.start()
        self.addCleanup(refresh.stop)

    def _run(
        self,
        observations: dict[str, setup.DualHubIdentity | None],
        *,
        strict_axol: str | None = None,
        strict_mantis: str | None = None,
        live_axol: str | None = None,
        live_mantis: str | None = None,
        wheels: str | None = None,
        chest: str | None = None,
        candidates_before: tuple[str, ...] | None = None,
        candidates_after: tuple[str, ...] = (),
        profiles_after: set[str] | frozenset[str] = frozenset(),
        second_topology: object | None = None,
        legacy_mantis: bool = False,
        raw_names: frozenset[str] = frozenset(),
        single_adapters: dict[str, setup.SingleBusIdentity | None] | None = None,
        probe_pinned_single: bool = True,
        before_single_bus_reset: Mock | None = None,
    ) -> tuple[setup.HeadlessHubSetupResult, dict[str, Mock]]:
        # Dual-channel hubs first, then single-channel (wheel/chest-class)
        # adapters; every serial is one attached supported USB device.
        single_observations = single_adapters or {}
        serials = tuple(observations) + tuple(single_observations)
        devices = tuple(
            (f"1-{index + 1}", serial) for index, serial in enumerate(serials)
        )

        def interface_names(serial: str, index: int) -> tuple[str, str]:
            if serial not in raw_names and serial == strict_axol:
                return setup.CAN_LEFT, setup.CAN_RIGHT
            if serial not in raw_names and serial == strict_mantis:
                return setup.CAN_MANTIS_LEFT, setup.CAN_MANTIS_RIGHT
            return f"can{index * 2}", f"can{index * 2 + 1}"

        def single_name(serial: str, index: int) -> str:
            if serial not in raw_names and serial == wheels:
                return setup.CAN_BASE
            if serial not in raw_names and serial == chest:
                return setup.CAN_CHEST
            return f"can{index * 2}"

        records = tuple(
            (
                serial,
                setup._VID,
                setup._PID,
                (
                    ((single_name(serial, index), 0, identity),)
                    if serial in single_observations
                    else (
                        (interface_names(serial, index)[0], 0, identity),
                        (interface_names(serial, index)[1], 1, identity),
                    )
                ),
            )
            for index, (identity, serial) in enumerate(devices)
        )
        topology = (devices, records)
        before_serials = candidates_before if candidates_before is not None else serials
        states = [
            _state(
                candidates=tuple(
                    next(device for device in devices if device[1] == serial)
                    for serial in before_serials
                )
            ),
            _state(
                profiles=profiles_after,
                candidates=tuple(
                    next(device for device in devices if device[1] == serial)
                    for serial in candidates_after
                ),
            ),
        ]
        strict = {"axol": strict_axol, "mantis": strict_mantis}
        live = {
            "axol": live_axol if live_axol is not None else strict_axol,
            "mantis": live_mantis if live_mantis is not None else strict_mantis,
        }
        singles = {setup.CAN_BASE: wheels, setup.CAN_CHEST: chest}

        def persisted_rule(path: object, _left: str, _right: str) -> str | None:
            if path == setup._MANTIS_PROFILE.rules_file:
                return None if legacy_mantis else strict_mantis
            if path == setup._PRE_MANTIS_RULES_FILE:
                return strict_mantis if legacy_mantis else None
            return strict_axol

        operations = {
            "apply": Mock(),
            "mantis": Mock(),
            "rules": Mock(),
            "reload": Mock(),
            "rename": Mock(),
            "remove_legacy": Mock(),
            "identify_single": Mock(
                side_effect=lambda serial, **_kwargs: single_observations[serial]
            ),
        }
        topology_sequence = [topology, second_topology or topology]
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_refresh_generated_can_scripts"),
            patch.object(setup, "_wait_for_dual_channel_serial", return_value=True),
            patch.object(
                setup, "_headless_topology_snapshot", side_effect=topology_sequence
            ),
            patch.object(setup, "_configured_profile_usb_serials", return_value=strict),
            patch.object(
                setup,
                "_configured_serial",
                side_effect=lambda profile=setup._AXOL_PROFILE: live[
                    "mantis" if profile is setup._MANTIS_PROFILE else "axol"
                ],
            ),
            patch.object(
                setup,
                "_configured_named_serial",
                side_effect=lambda name: singles[name],
            ),
            patch.object(
                setup, "_dual_channel_rule_serial", side_effect=persisted_rule
            ),
            patch.object(setup, "attached_hub_state", side_effect=states),
            patch.object(
                setup,
                "_identify_dual_adapter",
                side_effect=lambda serial, **_kwargs: observations[serial],
            ),
            patch.object(setup, "_identify_adapter", operations["identify_single"]),
            patch.object(setup, "_apply_setup", operations["apply"]),
            patch.object(setup, "_configure_mantis", operations["mantis"]),
            patch.object(setup, "_write_udev_rules", operations["rules"]),
            patch.object(setup, "_reload_udev", operations["reload"]),
            patch.object(setup, "_rename_interfaces", operations["rename"]),
            patch.object(
                setup, "_remove_pre_mantis_config", operations["remove_legacy"]
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = setup._setup_detected_hubs_locked(
                probe_pinned_single=probe_pinned_single,
                before_single_bus_reset=before_single_bus_reset,
            )
        return result, operations

    def test_fresh_axol_and_mantis_are_assigned_only_by_positive_identity(self) -> None:
        result, calls = self._run({"A": "axol", "M": "mantis"})
        self.assertEqual(result.status, "configured")
        calls["apply"].assert_called_once_with("A", None, None)
        calls["mantis"].assert_called_once_with("M")

    def test_silence_conflict_and_duplicate_fresh_role_never_guess(self) -> None:
        result, calls = self._run({"S": "silent"}, candidates_after=("S",))
        self.assertEqual(result.status, "unidentified")
        calls["apply"].assert_not_called()
        calls["mantis"].assert_not_called()

        with self.assertRaisesRegex(RuntimeError, "both Axol and Mantis"):
            self._run({"C": "conflict"}, candidates_after=("C",))

        duplicate, calls = self._run(
            {"A": "axol", "B": "axol"}, candidates_after=("A", "B")
        )
        self.assertEqual(duplicate.status, "unidentified")
        calls["apply"].assert_not_called()

    def test_exact_axol_mantis_swap_rewrites_both_targets(self) -> None:
        result, calls = self._run(
            {"A": "mantis", "B": "axol"},
            strict_axol="A",
            strict_mantis="B",
        )
        self.assertEqual(result.status, "configured")
        calls["apply"].assert_called_once_with("B", None, None)
        calls["mantis"].assert_called_once_with("A")

    def test_attached_silent_incumbent_is_not_replaced_by_same_role(self) -> None:
        result, calls = self._run(
            {"A": "silent", "C": "axol"},
            strict_axol="A",
            candidates_before=("C",),
            candidates_after=("C",),
        )
        self.assertEqual(result.status, "unidentified")
        calls["apply"].assert_not_called()

    def test_attached_silent_incumbent_remains_unverified_without_candidates(
        self,
    ) -> None:
        result, calls = self._run(
            {"A": "silent"},
            strict_axol="A",
            profiles_after={"axol"},
        )

        self.assertEqual(result.status, "unidentified")
        self.assertIn("saved Axol CAN assignment", result.message or "")
        calls["apply"].assert_not_called()

    def test_existing_proven_profile_stays_usable_with_unidentified_second_hub(
        self,
    ) -> None:
        result, calls = self._run(
            {"A": "axol", "B": "silent"},
            strict_axol="A",
            candidates_before=("B",),
            candidates_after=("B",),
            profiles_after={"axol"},
        )

        self.assertEqual(result.status, "partial")
        self.assertEqual(result.configured_count, 0)
        calls["apply"].assert_not_called()

    def test_positive_opposite_clears_stale_claim_even_if_incumbent_retains_role(
        self,
    ) -> None:
        result, calls = self._run(
            {"A": "mantis", "B": "silent"},
            strict_axol="A",
            strict_mantis="B",
            candidates_after=("A",),
        )
        self.assertEqual(result.status, "unidentified")
        calls["rules"].assert_called_once_with(None, None, None)
        calls["rename"].assert_called_once_with(None, None, None)
        calls["mantis"].assert_not_called()

    def test_same_serial_dual_claim_reapplies_surviving_profile(self) -> None:
        _, mantis = self._run({"A": "mantis"}, strict_axol="A", strict_mantis="A")
        mantis["rules"].assert_called_once_with(None, None, None)
        mantis["rename"].assert_called_once_with(None, None, None)
        mantis["mantis"].assert_called_once_with("A")

        _, axol = self._run({"A": "axol"}, strict_axol="A", strict_mantis="A")
        axol["apply"].assert_called_once_with("A", None, None)
        axol["rules"].assert_called_once_with(None, profile=setup._MANTIS_PROFILE)
        axol["rename"].assert_called_once_with(None, profile=setup._MANTIS_PROFILE)

    def test_selected_mantis_reapplies_after_stale_auxiliary_claim_is_cleared(
        self,
    ) -> None:
        _, calls = self._run({"M": "mantis"}, strict_mantis="M", chest="M")
        calls["rules"].assert_called_once_with(None, None, None)
        calls["rename"].assert_called_once_with(None, None, None)
        calls["mantis"].assert_called_once_with("M")

    def test_strict_rule_wins_over_transient_live_managed_name(self) -> None:
        _, calls = self._run(
            {"LIVE": "mantis"},
            strict_axol="SAVED",
            live_axol="LIVE",
        )
        calls["apply"].assert_not_called()
        calls["mantis"].assert_called_once_with("LIVE")

    def test_raw_named_strict_profile_is_idempotently_repaired(self) -> None:
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            candidates_before=("A",),
            raw_names=frozenset({"A"}),
        )
        calls["apply"].assert_called_once_with("A", None, None)

    def test_legacy_mantis_is_migrated_even_when_serial_is_unchanged(self) -> None:
        _, calls = self._run(
            {"M": "mantis"},
            strict_mantis="M",
            candidates_before=(),
            legacy_mantis=True,
        )
        calls["mantis"].assert_called_once_with("M")

    def test_topology_change_aborts_before_any_write(self) -> None:
        changed = ((("9-9", "A"),), ())
        with self.assertRaisesRegex(RuntimeError, "topology changed"):
            self._run({"A": "axol"}, second_topology=changed)

    # -- Jelly base (wheel bus) and lift (chest bus) single-channel adapters --

    def test_fresh_base_and_lift_adapters_are_pinned_with_the_axol_hub(self) -> None:
        result, calls = self._run(
            {"A": "axol"},
            single_adapters={"W": "wheels", "C": "chest"},
        )
        self.assertEqual(result.status, "configured")
        self.assertEqual(result.configured_count, 3)
        calls["apply"].assert_called_once_with("A", "W", "C")
        # Unknown adapters get exactly one non-disruptive probe pass.
        for serial in ("W", "C"):
            calls["identify_single"].assert_any_call(serial, recover_silence=False)

    def test_base_only_host_is_pinned_without_any_hub(self) -> None:
        result, calls = self._run({}, single_adapters={"W": "wheels"})
        self.assertEqual(result.status, "configured")
        self.assertEqual(result.configured_count, 1)
        calls["apply"].assert_called_once_with(None, "W", None)
        calls["mantis"].assert_not_called()

    def test_shared_wheel_lift_bus_takes_wheel_role_and_drops_stale_chest_pin(
        self,
    ) -> None:
        # The lift answered on the wheel bus; the old chest adapter (attached
        # but silent) no longer carries it and must not revive can_alm_axol_c.
        result, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            chest="OLDC",
            single_adapters={"W": "shared", "OLDC": None},
            candidates_after=("OLDC",),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "partial")
        calls["apply"].assert_called_once_with("A", "W", None)

        # An unplugged chest pin is dropped the same way.
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            chest="GONE",
            single_adapters={"W": "shared"},
        )
        calls["apply"].assert_called_once_with("A", "W", None)

    def test_silent_fresh_single_adapter_is_never_guessed(self) -> None:
        result, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            single_adapters={"S": None},
            candidates_before=("S",),
            candidates_after=("S",),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "partial")
        self.assertIn("Jelly base/lift", result.message or "")
        calls["apply"].assert_not_called()

        alone, calls = self._run(
            {}, single_adapters={"S": None}, candidates_after=("S",)
        )
        self.assertEqual(alone.status, "unidentified")
        self.assertIn("Jelly base/lift", alone.message or "")
        calls["apply"].assert_not_called()

    def test_attached_silent_pinned_base_keeps_its_role_without_rewrite(self) -> None:
        # An unpowered Jelly on a bench: the pin stays, nothing is rewritten,
        # and the arms' automatic connection is not held up.
        result, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="W",
            single_adapters={"W": None},
            candidates_before=(),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "ready")
        calls["apply"].assert_not_called()
        # A pinned adapter is re-probed with bounded silence recovery.
        calls["identify_single"].assert_called_once_with("W")

    def test_hub_only_retry_never_probes_or_rewrites_a_pinned_jelly_bus(
        self,
    ) -> None:
        # The arms stay silent: the live wheel bus is neither probed nor
        # reset, nothing is written, and Jelly's links are never released.
        release = Mock()
        result, calls = self._run(
            {"A": "silent"},
            strict_axol="A",
            wheels="W",
            single_adapters={"W": "wheels"},
            candidates_before=("A",),
            candidates_after=("A",),
            probe_pinned_single=False,
            before_single_bus_reset=release,
        )
        self.assertEqual(result.status, "unidentified")
        calls["identify_single"].assert_not_called()
        calls["apply"].assert_not_called()
        release.assert_not_called()

    def test_hub_only_retry_releases_jelly_before_the_bring_up_that_cycles_it(
        self,
    ) -> None:
        # The arms answer this time: the robot profile is rewritten and its
        # bring-up cycles the wheel bus, so the caller releases Jelly first.
        # How many times the (patched) rewrite had run when Jelly was released.
        applies_at_release: list[int] = []
        release = Mock(
            side_effect=lambda: applies_at_release.append(
                setup._apply_setup.call_count  # type: ignore[attr-defined]
            )
        )
        result, calls = self._run(
            {"A": "axol"},
            wheels="W",
            single_adapters={"W": "wheels"},
            candidates_before=("A",),
            profiles_after={"axol"},
            probe_pinned_single=False,
            before_single_bus_reset=release,
        )
        self.assertEqual(result.status, "configured")
        calls["identify_single"].assert_not_called()
        # The unprobed pin keeps its role in the rewritten assignment.
        calls["apply"].assert_called_once_with("A", "W", None)
        release.assert_called_once_with()
        self.assertEqual(applies_at_release, [0])

    def test_failed_jelly_release_aborts_before_anything_is_written(self) -> None:
        release = Mock(side_effect=RuntimeError("Jelly link did not release CAN"))
        with self.assertRaises(RuntimeError):
            self._run(
                {"A": "axol"},
                wheels="W",
                single_adapters={"W": "wheels"},
                candidates_before=("A",),
                profiles_after={"axol"},
                probe_pinned_single=False,
                before_single_bus_reset=release,
            )

    def test_silent_pinned_base_is_not_replaced_by_a_second_wheel_responder(
        self,
    ) -> None:
        result, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="W",
            single_adapters={"W": None, "W2": "wheels"},
            candidates_before=("W2",),
            candidates_after=("W2",),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "partial")
        calls["apply"].assert_not_called()

    def test_unassigned_shared_responder_does_not_drop_a_live_chest_pin(
        self,
    ) -> None:
        # The pinned wheel adapter W is attached but silent, so it keeps its
        # role and the fresh shared responder S is left unassigned. S proving
        # "wheels + lift on one bus" says nothing about the *assigned* wheel
        # bus, so the silent chest pin C must survive — no rewrite at all.
        result, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="W",
            chest="C",
            single_adapters={"W": None, "C": None, "S": "shared"},
            candidates_before=("S",),
            candidates_after=("S",),
            profiles_after={"axol"},
        )
        self.assertEqual(result.status, "partial")
        calls["apply"].assert_not_called()

    def test_shared_response_on_the_assigned_wheel_bus_drops_a_silent_chest_pin(
        self,
    ) -> None:
        # The pinned wheel adapter itself answers shared: the lift has moved
        # onto the wheel bus, so a chest pin no board backs is dropped.
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="W",
            chest="C",
            single_adapters={"W": "shared", "C": None},
        )
        calls["apply"].assert_called_once_with("A", "W", None)

    def test_positive_response_corrects_swapped_base_and_lift_pins(self) -> None:
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="X",
            chest="Y",
            single_adapters={"X": "chest", "Y": "wheels"},
        )
        calls["apply"].assert_called_once_with("A", "Y", "X")

    def test_raw_named_pinned_base_is_repaired_in_place(self) -> None:
        # Rules pin W as the wheel bus but its live netdev is still canN.
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="W",
            single_adapters={"W": "wheels"},
            raw_names=frozenset({"W"}),
        )
        calls["apply"].assert_called_once_with("A", "W", None)

    def test_unplugged_pinned_base_is_preserved_when_lift_is_pinned(self) -> None:
        _, calls = self._run(
            {"A": "axol"},
            strict_axol="A",
            wheels="GONE",
            single_adapters={"C": "chest"},
        )
        calls["apply"].assert_called_once_with("A", "GONE", "C")

    def test_single_adapter_pinned_to_both_buses_and_silent_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "both the wheel and chest"):
            self._run(
                {"A": "axol"},
                strict_axol="A",
                wheels="S",
                chest="S",
                single_adapters={"S": None},
            )

    def test_hub_reclaiming_a_stale_single_pin_frees_the_role(self) -> None:
        # Serial M was pinned as the chest bus but is a live Mantis hub: the
        # aux pin is cleared and a fresh chest adapter can take the role.
        _, calls = self._run(
            {"M": "mantis"},
            chest="M",
            single_adapters={"C": "chest"},
        )
        calls["apply"].assert_called_once_with(None, None, "C")
        calls["mantis"].assert_called_once_with("M")

    def test_fresh_silent_ensure_setup_never_defaults_to_axol(self) -> None:
        apply = Mock()
        with (
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_attached_configured_hub_serials", return_value={}),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_mantis_claimed_serials", return_value=set()),
            patch.object(setup, "_detect_serials", return_value=["SILENT"]),
            patch.object(setup, "_identify_dual_adapter", return_value="silent"),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_apply_setup", apply),
            self.assertRaisesRegex(RuntimeError, "Axol not identified"),
        ):
            setup._ensure_setup_locked(
                hub_serial=None, wheels_serial=None, chest_serial=None
            )
        apply.assert_not_called()

    def test_unsafe_serial_is_rejected_before_root_publication(self) -> None:
        publish = Mock()
        with (
            patch.object(setup, "_publish_privileged_text", publish),
            self.assertRaisesRegex(ValueError, "safe ASCII"),
        ):
            setup._write_udev_rules('bad"\\\nserial', None, None)
        publish.assert_not_called()

    def test_duplicate_physical_serial_is_rejected_before_probe_or_write(
        self,
    ) -> None:
        devices = (("1-1", "DUP"), ("1-2", "DUP"))
        topology = (
            devices,
            (
                (
                    "DUP",
                    setup._VID,
                    setup._PID,
                    (("can0", 0, "1-1"), ("can1", 1, "1-1")),
                ),
            ),
        )
        identify = Mock()
        apply_setup = Mock()
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_wait_for_dual_channel_serial", return_value=True),
            patch.object(setup, "_headless_topology_snapshot", return_value=topology),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": None, "mantis": None},
            ),
            patch.object(setup, "_configured_serial", return_value=None),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_identify_dual_adapter", identify),
            patch.object(setup, "_apply_setup", apply_setup),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "Duplicate CAN adapter serials"),
        ):
            setup._setup_detected_hubs_locked()
        identify.assert_not_called()
        apply_setup.assert_not_called()

    def test_malformed_persisted_dual_topology_is_rejected_before_probe(
        self,
    ) -> None:
        devices = (("1-1", "AXOL"),)
        topology = (
            devices,
            (("AXOL", setup._VID, setup._PID, (("can0", 0, "1-1"),)),),
        )
        identify = Mock()
        with (
            patch.object(
                setup, "_attached_supported_usb_devices", return_value=devices
            ),
            patch.object(setup.driver, "ensure_driver", return_value=False),
            patch.object(setup, "_wait_for_dual_channel_serial", return_value=False),
            patch.object(setup, "_headless_topology_snapshot", return_value=topology),
            patch.object(
                setup,
                "_configured_profile_usb_serials",
                return_value={"axol": "AXOL", "mantis": None},
            ),
            patch.object(
                setup,
                "_configured_serial",
                side_effect=lambda profile=setup._AXOL_PROFILE: (
                    "AXOL" if profile is setup._AXOL_PROFILE else None
                ),
            ),
            patch.object(setup, "_configured_named_serial", return_value=None),
            patch.object(setup, "_identify_dual_adapter", identify),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "incomplete or ambiguous"),
        ):
            setup._setup_detected_hubs_locked()
        identify.assert_not_called()


class CanDiscoveryCacheTest(unittest.TestCase):
    def test_generation_tracks_candidate_and_validation_epoch(self) -> None:
        cache = app_module._CanDiscoveryCache()
        first = _state(
            candidates=(("usb-1", "SECRET-A"),),
            validation=(("usb", "usb-1", "SECRET-A"),),
        )
        cache.observe(first)
        self.assertEqual(
            cache.payload(),
            {
                "status": "needed",
                "candidateCount": 1,
                "generation": 1,
            },
        )

        cache.finish(first, status="unidentified", message="power hardware")
        cache.observe(first)
        self.assertEqual(cache.payload()["status"], "unidentified")
        self.assertEqual(cache.payload()["generation"], 1)

        changed_validation = _state(
            candidates=(("usb-1", "SECRET-A"),),
            validation=(("usb", "usb-1@dev2", "SECRET-A"),),
        )
        cache.observe(changed_validation)
        self.assertEqual(cache.payload()["status"], "needed")
        self.assertEqual(cache.payload()["generation"], 2)

        changed_candidate = _state(
            candidates=(("usb-2", "SECRET-B"),),
            validation=changed_validation.validation_identity,
        )
        cache.observe(changed_candidate)
        self.assertEqual(cache.payload()["generation"], 3)
        self.assertNotIn("SECRET", repr(cache.payload()))

    def test_finish_does_not_validate_hardware_that_arrived_after_setup(self) -> None:
        cache = app_module._CanDiscoveryCache()
        classified = _state(
            profiles={"axol"},
            validation=(("claim", "axol", "A"),),
        )
        refreshed = _state(
            profiles={"axol"},
            candidates=(("usb-2", "B"),),
            validation=(
                ("claim", "axol", "A"),
                ("usb", "usb-2", "B"),
            ),
        )

        cache.finish(
            refreshed,
            status="configured",
            message=None,
            validated_identity=classified.validation_identity,
        )

        self.assertEqual(cache.payload()["status"], "needed")
        self.assertEqual(cache.payload()["candidateCount"], 1)
        self.assertEqual(cache.validated_identity, classified.validation_identity)


class CanDiscoveryApiTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _transport(
        *,
        robot: _Robot | None = None,
        runner: _Runner | None = None,
        manager: _Manager | None = None,
        settings: SettingsStore | None = None,
    ) -> tuple[object, _Robot, _Runner, _Manager, httpx.ASGITransport]:
        robot = robot or _Robot()
        runner = runner or _Runner()
        manager = manager or _Manager()
        app = _test_app(manager, runner, robot, settings=settings)
        return app, robot, runner, manager, httpx.ASGITransport(app=app)

    async def test_inventory_exposes_only_count_generation_and_root_needs_validation(
        self,
    ) -> None:
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "PRIVATE-SERIAL"),),
        )
        _app, _robot, _runner, _manager, transport = self._transport()
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.get("/api/can/interfaces")

        self.assertEqual(response.status_code, 200)
        discovery = response.json()["discovery"]
        instance_id = response.json()["serverInstanceId"]
        self.assertEqual(len(instance_id), 32)
        self.assertTrue(
            all(character in "0123456789abcdef" for character in instance_id)
        )
        self.assertEqual(discovery["status"], "needed")
        self.assertEqual(discovery["candidateCount"], 0)
        self.assertGreater(discovery["generation"], 0)
        self.assertNotIn("PRIVATE-SERIAL", response.text)

    async def test_nonroot_trusted_profile_is_ready_but_discovery_is_forbidden(
        self,
    ) -> None:
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        _app, robot, _runner, _manager, transport = self._transport()
        discover = Mock()
        with (
            patch.object(app_module.os, "geteuid", return_value=1000),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                inventory = await client.get("/api/can/interfaces")
                forbidden = await client.post("/api/can/discover")

        self.assertEqual(inventory.json()["discovery"]["status"], "ready")
        self.assertEqual(forbidden.status_code, 403)
        self.assertEqual(robot.disconnects, 0)
        discover.assert_not_called()

    async def test_nonroot_profile_with_unresolved_candidate_stays_needed(
        self,
    ) -> None:
        attached = _state(
            profiles={"axol"},
            candidates=(("usb-2", "UNRESOLVED"),),
            validation=(
                ("usb", "usb-1", "AXOL"),
                ("usb", "usb-2", "UNRESOLVED"),
            ),
        )
        _app, robot, _runner, _manager, transport = self._transport()
        discover = Mock()
        with (
            patch.object(app_module.os, "geteuid", return_value=1000),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                inventory = await client.get("/api/can/interfaces")
                forbidden = await client.post("/api/can/discover")

        self.assertEqual(inventory.json()["discovery"]["status"], "needed")
        self.assertEqual(inventory.json()["discovery"]["candidateCount"], 1)
        self.assertEqual(forbidden.status_code, 403)
        self.assertEqual(robot.disconnects, 0)
        discover.assert_not_called()

    async def test_success_is_single_epoch_and_delayed_second_post_is_noop(
        self,
    ) -> None:
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        final = _state(
            profiles={"axol"},
            validation=(
                ("usb", "usb-1", "SERIAL"),
                ("claim", "axol", "SERIAL"),
            ),
        )
        current = {"state": initial}
        _app, robot, _runner, _manager, transport = self._transport()

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        discover = Mock(side_effect=discover_hubs)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                first = await client.post("/api/can/discover")
                robot.connect()
                second = await client.post("/api/can/discover")

        self.assertEqual(first.json()["discovery"]["status"], "configured")
        self.assertEqual(second.json()["discovery"]["status"], "configured")
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(robot.disconnects, 1)
        self.assertEqual(robot.connects, 1)

    async def test_a_failed_safety_pause_still_resumes_the_link(self) -> None:
        events: list[str] = []

        class _FlakySafety:
            def __init__(self) -> None:
                self.paused = False

            def pause(self) -> None:
                events.append("pause")
                self.paused = True
                raise TimeoutError

            def resume(self) -> None:
                events.append("resume")
                self.paused = False

            def shutdown(self) -> None:
                pass

        safety = _FlakySafety()
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        discover = Mock()
        with (
            patch.object(app_module, "SafetyLink", lambda: safety),
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=initial),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            _app, _robot, _runner, _manager, transport = self._transport()
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                await client.post("/api/can/discover")

        discover.assert_not_called()
        self.assertEqual(events, ["pause", "resume"])
        self.assertFalse(safety.paused)

    async def test_app_restart_changes_inventory_instance_id(self) -> None:
        attached = _state()
        _first, _robot, _runner, _manager, first_transport = self._transport()
        _second, _robot, _runner, _manager, second_transport = self._transport()
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
        ):
            async with (
                httpx.AsyncClient(
                    transport=first_transport, base_url="http://first"
                ) as first,
                httpx.AsyncClient(
                    transport=second_transport, base_url="http://second"
                ) as second,
            ):
                first_id = (await first.get("/api/can/interfaces")).json()[
                    "serverInstanceId"
                ]
                second_id = (await second.get("/api/can/interfaces")).json()[
                    "serverInstanceId"
                ]

        self.assertNotEqual(first_id, second_id)

    async def test_force_retries_unidentified_same_usb_attachment(self) -> None:
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        final = _state(
            profiles={"axol"},
            validation=(("claim", "axol", "SERIAL"),),
        )
        current = {"state": initial}
        _app, robot, _runner, _manager, transport = self._transport()

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            if discover.call_count == 1:
                return setup.HeadlessHubSetupResult(
                    "unidentified",
                    0,
                    message="power hardware",
                    validation_identity=initial.validation_identity,
                )
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        discover = Mock(side_effect=discover_hubs)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                unidentified = await client.post("/api/can/discover")
                normal_noop = await client.post("/api/can/discover")
                retried = await client.post("/api/can/discover?force=true")

        self.assertEqual(unidentified.json()["discovery"]["status"], "unidentified")
        self.assertEqual(normal_noop.json()["discovery"]["status"], "unidentified")
        self.assertEqual(retried.json()["discovery"]["status"], "configured")
        self.assertEqual(discover.call_count, 2)
        self.assertEqual(robot.disconnects, 2)

    async def test_force_retry_is_rate_limited_across_tabs(self) -> None:
        attached = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        result = setup.HeadlessHubSetupResult(
            "unidentified",
            0,
            message="power hardware",
            validation_identity=attached.validation_identity,
        )
        _app, robot, _runner, _manager, transport = self._transport()
        discover = Mock(return_value=result)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                await client.post("/api/can/discover")
                first_retry = await client.post("/api/can/discover?force=true")
                limited = await client.post("/api/can/discover?force=true")

        self.assertEqual(first_retry.status_code, 200)
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.headers["Retry-After"], "2")
        self.assertTrue(limited.json()["retryable"])
        self.assertEqual(discover.call_count, 2)
        self.assertEqual(robot.disconnects, 2)

    async def test_fresh_raw_mantis_is_discovered_then_connected_by_profile(
        self,
    ) -> None:
        initial = _state(
            candidates=(("usb-1", "MANTIS"),),
            validation=(("usb", "usb-1", "MANTIS"),),
        )
        final = _state(
            profiles={"mantis"},
            validation=(
                ("usb", "usb-1", "MANTIS"),
                ("claim", "mantis", "MANTIS"),
            ),
        )
        current = {"state": initial}
        robot = _Robot(state="disconnected")
        _app, _robot, _runner, _manager, transport = self._transport(robot=robot)

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", side_effect=discover_hubs),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                discovered = await client.post("/api/can/discover")
                connected = await client.post(
                    "/api/robot/connect",
                    json={"profile": "mantis", "automatic": True},
                )

        self.assertEqual(discovered.json()["discovery"]["status"], "configured")
        self.assertEqual(connected.status_code, 200)
        self.assertTrue(connected.json()["connected"])
        self.assertEqual(connected.json()["profile"], "mantis")
        self.assertEqual(robot.connects, 1)

    async def test_partial_discovery_allows_existing_proven_profile_connect(
        self,
    ) -> None:
        attached = _state(
            profiles={"axol"},
            candidates=(("usb-2", "UNIDENTIFIED"),),
            validation=(
                ("usb", "usb-1", "AXOL"),
                ("usb", "usb-2", "UNIDENTIFIED"),
                ("claim", "axol", "AXOL"),
            ),
        )
        result = setup.HeadlessHubSetupResult(
            "partial",
            0,
            message="another adapter remains unassigned",
            validation_identity=attached.validation_identity,
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(
                channels=settings.can_channels(), profile="axol", state="disconnected"
            )
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", return_value=result),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    discovered = await client.post("/api/can/discover")
                    connected = await client.post(
                        "/api/robot/connect",
                        json={"profile": "axol", "automatic": True},
                    )

        self.assertEqual(discovered.json()["discovery"]["status"], "partial")
        self.assertEqual(connected.status_code, 200)
        self.assertTrue(connected.json()["connected"])
        self.assertEqual(robot.connects, 1)

    async def test_hardware_arriving_after_setup_requires_another_discovery(
        self,
    ) -> None:
        initial = _state(
            candidates=(("usb-1", "A"),),
            validation=(("usb", "usb-1", "A"),),
        )
        classified = _state(
            profiles={"axol"},
            validation=(("claim", "axol", "A"),),
        )
        changed = _state(
            profiles={"axol"},
            candidates=(("usb-2", "B"),),
            validation=(
                ("claim", "axol", "A"),
                ("usb", "usb-2", "B"),
            ),
        )
        states = iter((initial, changed, changed))
        robot = _Robot(state="disconnected")
        _app, _robot, _runner, _manager, transport = self._transport(robot=robot)
        result = setup.HeadlessHubSetupResult(
            "configured", 1, validation_identity=classified.validation_identity
        )
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", side_effect=states),
            patch.object(setup, "setup_detected_hubs", return_value=result),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post("/api/can/discover")

        self.assertEqual(response.json()["discovery"]["status"], "needed")
        self.assertEqual(response.json()["discovery"]["candidateCount"], 1)
        self.assertEqual(robot.connects, 0)

    async def test_direct_automatic_custom_connect_observes_raw_usb_first(
        self,
    ) -> None:
        attached = _state(
            candidates=(("usb-1", "RAW"),),
            validation=(("usb", "usb-1", "RAW"),),
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            settings.update(
                values={
                    "robot.left_channel": "can0",
                    "robot.right_channel": "null",
                }
            )
            robot = _Robot(
                channels=settings.can_channels(), profile="axol", state="disconnected"
            )
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    response = await client.post(
                        "/api/robot/connect",
                        json={"profile": "axol", "automatic": True},
                    )

        self.assertEqual(response.status_code, 409)
        self.assertIn("hardware discovery", response.json()["error"])
        self.assertEqual(robot.connects, 0)

    async def test_cancelled_request_leaves_singleflight_worker_running(self) -> None:
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        final = _state(
            profiles={"mantis"},
            validation=(("claim", "mantis", "SERIAL"),),
        )
        current = {"state": initial}
        entered = threading.Event()
        release = threading.Event()
        _app, robot, _runner, _manager, transport = self._transport()

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("test discovery gate timed out")
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        discover = Mock(side_effect=discover_hubs)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                request = asyncio.create_task(client.post("/api/can/discover"))
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                request.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await request

                running = await client.get("/api/can/interfaces")
                self.assertEqual(running.json()["discovery"]["status"], "running")
                joined = asyncio.create_task(client.post("/api/can/discover"))
                release.set()
                completed = await joined

        self.assertEqual(completed.json()["discovery"]["status"], "configured")
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(robot.disconnects, 1)

    async def test_busy_operation_returns_authoritative_retryable_inventory(
        self,
    ) -> None:
        attached = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        runner = _Runner(running=True)
        _app, robot, _runner, _manager, transport = self._transport(runner=runner)
        discover = Mock()
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post("/api/can/discover")

        self.assertEqual(response.status_code, 409)
        self.assertTrue(response.json()["retryable"])
        self.assertEqual(response.json()["discovery"]["status"], "needed")
        self.assertEqual(robot.disconnects, 0)
        discover.assert_not_called()

    async def test_diagnostic_ownership_blocks_discovery(
        self,
    ) -> None:
        attached = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        diagnostic = Session("motor.info", {})
        diagnostic.status = "running"
        _app, robot, _runner, _manager, transport = self._transport(
            manager=_Manager([diagnostic])
        )
        discover = Mock()
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                diagnostic_block = await client.post("/api/can/discover")

        self.assertEqual(diagnostic_block.status_code, 409)
        self.assertTrue(diagnostic_block.json()["retryable"])
        self.assertEqual(robot.disconnects, 0)
        discover.assert_not_called()

    async def test_disconnect_must_be_proven_before_setup(self) -> None:
        attached = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        robot = _Robot()
        robot.disconnect = Mock(return_value=robot.status())  # type: ignore[method-assign]
        _app, _robot, _runner, _manager, transport = self._transport(robot=robot)
        discover = Mock()
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post("/api/can/discover")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["discovery"]["status"], "error")
        discover.assert_not_called()

    async def test_error_link_is_cleaned_up_before_discovery(self) -> None:
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        robot = _Robot(state="error")
        _app, _robot, _runner, _manager, transport = self._transport(robot=robot)
        discover = Mock(
            return_value=setup.HeadlessHubSetupResult(
                "ready", 0, validation_identity=attached.validation_identity
            )
        )
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                response = await client.post("/api/can/discover")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["discovery"]["status"], "ready")
        self.assertEqual(robot.disconnects, 1)
        discover.assert_called_once_with()

    async def test_manual_managed_connect_runs_root_validation_first(self) -> None:
        # After a serve restart (an update, a reinstall) a root serve must
        # revalidate the saved hub; the operator's Connect runs that pass.
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(channels=settings.can_channels(), profile="axol")
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            discover = Mock(
                return_value=setup.HeadlessHubSetupResult(
                    "ready", 0, validation_identity=attached.validation_identity
                )
            )
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", discover),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    connected = await client.post("/api/robot/connect")
                    again = await client.post("/api/robot/connect")

        self.assertEqual(connected.status_code, 200)
        self.assertTrue(connected.json()["connected"])
        self.assertEqual(again.status_code, 200)
        # Validated once per epoch: the second Connect does not re-probe.
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(robot.disconnects, 1)

    async def test_manual_connect_retries_unidentified_discovery(self) -> None:
        # Discovery ran while the motors were unpowered. Powering them changes
        # nothing USB-visible, so Connect itself must re-run the pass.
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        results = iter(
            [
                setup.HeadlessHubSetupResult(
                    "unidentified",
                    0,
                    "Power its Axol motors and retry identification",
                    validation_identity=attached.validation_identity,
                ),
                setup.HeadlessHubSetupResult(
                    "ready", 0, validation_identity=attached.validation_identity
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(channels=settings.can_channels(), profile="axol")
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            discover = Mock(side_effect=lambda: next(results))
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", discover),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    silent = await client.post("/api/can/discover")
                    connected = await client.post(
                        "/api/robot/connect", json={"profile": "axol"}
                    )

        self.assertEqual(silent.json()["discovery"]["status"], "unidentified")
        self.assertEqual(connected.status_code, 200)
        self.assertTrue(connected.json()["connected"])
        self.assertEqual(discover.call_count, 2)
        self.assertEqual(robot.connects, 1)

    async def test_manual_connect_explains_a_discovery_that_still_fails(
        self,
    ) -> None:
        attached = _state(
            profiles={"axol"},
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        result = setup.HeadlessHubSetupResult(
            "unidentified",
            0,
            "Power its Axol motors and retry identification",
            validation_identity=attached.validation_identity,
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(channels=settings.can_channels(), profile="axol")
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            discover = Mock(return_value=result)
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", discover),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    blocked = await client.post("/api/robot/connect")

        self.assertEqual(blocked.status_code, 409)
        self.assertEqual(
            blocked.json()["error"], "Power its Axol motors and retry identification"
        )
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(robot.connects, 0)

    async def test_manual_custom_channel_connect_never_starts_discovery(
        self,
    ) -> None:
        # Discovery may rename raw interfaces; a Connect on hand-picked
        # channels must not rename them out from under itself.
        attached = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        discover = Mock()
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(state="disconnected")
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", discover),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    connected = await client.post(
                        "/api/robot/connect",
                        json={
                            "profile": "axol",
                            "channelsSet": True,
                            "leftChannel": "can0",
                            "rightChannel": "can1",
                        },
                    )

        self.assertEqual(connected.status_code, 200)
        discover.assert_not_called()

    async def test_manual_jelly_connect_runs_pending_discovery_first(self) -> None:
        initial = _state(
            candidates=(("usb-3", "BASE"),),
            validation=(("usb", "usb-3", "BASE"),),
        )
        final = _state(validation=(("claim", "wheels", "BASE"),))
        current = {"state": initial}
        events: list[str] = []
        _app, _robot, _runner, _manager, transport = self._transport()

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            events.append("discover")
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", side_effect=discover_hubs),
            patch.object(
                app_module,
                "device_presence",
                side_effect=lambda device: (
                    events.append(f"connect:{device}")
                    or {"channel": "can_alm_axol_b", "present": True, "up": True}
                ),
            ),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                connected = await client.post("/api/jelly/wheels/connect")

        self.assertEqual(connected.status_code, 200)
        self.assertEqual(events[:2], ["discover", "connect:wheels"])

    async def _silent_hub_session(
        self, *, jelly_bus_unresolved: bool
    ) -> tuple[_Jelly, Mock, list[str], dict[str, httpx.Response]]:
        """Axol on Jelly with the arms unpowered, driven through the panel's calls.

        A first (full) pass finds the hub silent, Jelly auto-connects if it
        may, then the panel's automatic re-check retries the hub.
        """
        attached = _state(
            candidates=(("usb-1", "HUB"),),
            validation=(("usb", "usb-1", "HUB"), ("claim", "wheels", "WHEEL")),
            jelly_bus_unresolved=jelly_bus_unresolved,
        )
        result = setup.HeadlessHubSetupResult(
            "unidentified",
            0,
            message="power the arms",
            validation_identity=attached.validation_identity,
        )
        events: list[str] = []

        class _Safety:
            def pause(self) -> None:
                events.append("pause")

            def resume(self) -> None:
                events.append("resume")

            def shutdown(self) -> None:
                pass

        jelly = _Jelly()
        discover = Mock(return_value=result)
        responses: dict[str, httpx.Response] = {}
        with (
            patch.object(app_module, "SafetyLink", _Safety),
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            app = _test_app(_Manager(), _Runner(), _Robot(), jelly=jelly)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                responses["first"] = await client.post("/api/can/discover")
                events.append("first pass done")
                responses["auto_jelly"] = await client.post(
                    "/api/jelly/wheels/connect", json={"automatic": True}
                )
                responses["inventory"] = await client.get("/api/can/interfaces")
                events.append("retry")
                responses["retry"] = await client.post("/api/can/discover?force=true")
        return jelly, discover, events, responses

    async def test_silent_arm_retry_leaves_a_pinned_jelly_connected(self) -> None:
        jelly, discover, events, responses = await self._silent_hub_session(
            jelly_bus_unresolved=False
        )

        self.assertEqual(
            responses["first"].json()["discovery"]["status"], "unidentified"
        )
        # Jelly connects although the arms are still unidentified.
        self.assertEqual(responses["auto_jelly"].status_code, 200)
        devices = responses["inventory"].json()["devices"]
        self.assertFalse(devices["wheels"]["discoveryBlocked"])
        self.assertFalse(devices["lift"]["discoveryBlocked"])
        # The first pass of the epoch is full; the retry probes the hub only.
        self.assertEqual(discover.call_count, 2)
        self.assertEqual(discover.call_args_list[0].kwargs, {})
        retry = discover.call_args_list[1].kwargs
        self.assertFalse(retry["probe_pinned_single"])
        self.assertTrue(callable(retry["before_single_bus_reset"]))
        # The retry neither disconnects Jelly nor pauses the safety board.
        self.assertEqual(jelly.states["wheels"], "connected")
        self.assertEqual(jelly.connects, ["wheels"])
        self.assertEqual(events, ["pause", "resume", "first pass done", "retry"])
        self.assertEqual(
            responses["retry"].json()["discovery"]["status"], "unidentified"
        )

    async def test_jelly_waits_while_its_own_bus_is_unresolved(self) -> None:
        jelly, discover, events, responses = await self._silent_hub_session(
            jelly_bus_unresolved=True
        )

        self.assertEqual(responses["auto_jelly"].status_code, 409)
        self.assertIn("hardware discovery", responses["auto_jelly"].json()["error"])
        devices = responses["inventory"].json()["devices"]
        self.assertTrue(devices["wheels"]["discoveryBlocked"])
        # Both passes are full: the retry may probe and rename the Jelly bus.
        self.assertEqual([call.kwargs for call in discover.call_args_list], [{}, {}])
        self.assertEqual(
            events,
            ["pause", "resume", "first pass done", "retry", "pause", "resume"],
        )
        self.assertEqual(jelly.connects, [])

    async def test_manual_jelly_connect_skips_a_silent_arm_retry(self) -> None:
        attached = _state(
            candidates=(("usb-1", "HUB"),),
            validation=(("usb", "usb-1", "HUB"),),
            jelly_bus_unresolved=False,
        )
        result = setup.HeadlessHubSetupResult(
            "unidentified",
            0,
            message="power the arms",
            validation_identity=attached.validation_identity,
        )
        jelly = _Jelly()
        discover = Mock(return_value=result)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", return_value=attached),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            app = _test_app(_Manager(), _Runner(), _Robot(), jelly=jelly)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                await client.post("/api/can/discover")
                connected = await client.post("/api/jelly/wheels/connect")

        self.assertEqual(connected.status_code, 200)
        # No second pass: probing the arms again cannot help the base.
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(jelly.connects, ["wheels"])

    async def test_automatic_managed_connect_rejects_unidentified_epoch(self) -> None:
        attached = _state(
            profiles={"axol"},
            candidates=(("usb-2", "UNKNOWN"),),
            validation=(
                ("claim", "axol", "AXOL"),
                ("usb", "usb-2", "UNKNOWN"),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            settings = SettingsStore(Path(directory) / "settings.json")
            robot = _Robot(channels=settings.can_channels(), profile="axol")
            _app, _robot, _runner, _manager, transport = self._transport(
                robot=robot, settings=settings
            )
            result = setup.HeadlessHubSetupResult(
                "unidentified",
                0,
                "power the hardware",
                validation_identity=attached.validation_identity,
            )
            with (
                patch.object(app_module.os, "geteuid", return_value=0),
                patch.object(app_module, "_list_can_interfaces", return_value=[]),
                patch.object(app_module, "_attached_hub_state", return_value=attached),
                patch.object(setup, "setup_detected_hubs", return_value=result),
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    discovered = await client.post("/api/can/discover")
                    blocked = await client.post(
                        "/api/robot/connect",
                        json={"profile": "axol", "automatic": True},
                    )

        self.assertEqual(discovered.json()["discovery"]["status"], "unidentified")
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("hardware discovery", blocked.json()["error"])
        self.assertEqual(robot.connects, 0)

    async def test_shutdown_waits_for_discovery_worker(self) -> None:
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        final = _state(validation=(("claim", "axol", "SERIAL"),))
        current = {"state": initial}
        entered = threading.Event()
        release = threading.Event()
        app, _robot, _runner, _manager, transport = self._transport()

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("test discovery gate timed out")
            current["state"] = final
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        async def run_shutdown_handlers() -> None:
            for handler in app.router.on_shutdown:  # type: ignore[attr-defined]
                await handler()

        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(
                app_module,
                "_attached_hub_state",
                side_effect=lambda: current["state"],
            ),
            patch.object(setup, "setup_detected_hubs", side_effect=discover_hubs),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                request = asyncio.create_task(client.post("/api/can/discover"))
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                shutdown = asyncio.create_task(run_shutdown_handlers())
                await asyncio.sleep(0)
                self.assertFalse(shutdown.done())
                release.set()
                response, _ = await asyncio.gather(request, shutdown)

        self.assertEqual(response.json()["discovery"]["status"], "configured")

    async def test_running_inventory_cannot_overwrite_finished_cache(self) -> None:
        initial = _state(
            candidates=(("usb-1", "SERIAL"),),
            validation=(("usb", "usb-1", "SERIAL"),),
        )
        final = _state(
            profiles={"axol"},
            validation=(("claim", "axol", "SERIAL"),),
        )
        setup_entered = threading.Event()
        release_setup = threading.Event()
        stale_scan_entered = threading.Event()
        release_stale_scan = threading.Event()
        state_calls = 0
        state_lock = threading.Lock()

        def attached_state() -> setup.AttachedHubState:
            nonlocal state_calls
            with state_lock:
                state_calls += 1
                call = state_calls
            if call == 1:
                return initial
            if call == 2:
                stale_scan_entered.set()
                if not release_stale_scan.wait(timeout=5):
                    raise RuntimeError("test stale scan gate timed out")
                return initial
            return final

        def discover_hubs() -> setup.HeadlessHubSetupResult:
            setup_entered.set()
            if not release_setup.wait(timeout=5):
                raise RuntimeError("test setup gate timed out")
            return setup.HeadlessHubSetupResult(
                "configured", 1, validation_identity=final.validation_identity
            )

        _app, robot, _runner, _manager, transport = self._transport()
        discover = Mock(side_effect=discover_hubs)
        with (
            patch.object(app_module.os, "geteuid", return_value=0),
            patch.object(app_module, "_list_can_interfaces", return_value=[]),
            patch.object(app_module, "_attached_hub_state", side_effect=attached_state),
            patch.object(setup, "setup_detected_hubs", discover),
        ):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                discovery = asyncio.create_task(client.post("/api/can/discover"))
                self.assertTrue(await asyncio.to_thread(setup_entered.wait, 2))
                stale_get = asyncio.create_task(client.get("/api/can/interfaces"))
                self.assertTrue(await asyncio.to_thread(stale_scan_entered.wait, 2))
                release_setup.set()
                finished = await discovery
                release_stale_scan.set()
                stale = await stale_get
                repeated = await client.post("/api/can/discover")

        self.assertEqual(finished.json()["discovery"]["status"], "configured")
        self.assertEqual(stale.json()["discovery"]["status"], "configured")
        self.assertEqual(repeated.json()["discovery"]["status"], "configured")
        self.assertEqual(discover.call_count, 1)
        self.assertEqual(robot.disconnects, 1)


if __name__ == "__main__":
    unittest.main()
