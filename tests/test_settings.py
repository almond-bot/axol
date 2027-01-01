from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.constants import CAN_LEFT, CAN_RIGHT
from almond_axol.serve.commands import COMMANDS, build_argv, normalize_boolean_args
from almond_axol.serve.settings import SettingsStore, settings_schema
from almond_axol.utils import certs, state_files


class DiagnosticSettingsTest(unittest.TestCase):
    def test_web_catalog_includes_motor_flash(self) -> None:
        self.assertIn("motor.flash", COMMANDS)
        self.assertEqual(COMMANDS["motor.flash"].hardware_profiles, ("axol",))

    def test_boolean_args_are_canonical_before_argv_emission(self) -> None:
        args = normalize_boolean_args(
            "teleop",
            {
                "mantis": "yes",
                "sim": "OFF",
                "arms": "no",
                "axol.has_gripper": "on",
            },
        )

        self.assertEqual(
            args,
            {
                "mantis": True,
                "sim": False,
                "arms": False,
                "axol.has_gripper": True,
            },
        )
        self.assertEqual(
            build_argv("teleop", args),
            [
                "--mantis",
                "true",
                "--sim",
                "false",
                "--arms",
                "false",
                "--axol.has_gripper",
                "true",
            ],
        )

    def test_boolean_args_reject_ambiguous_values(self) -> None:
        for value in (1, 0, "1", "0", "maybe", [], {}):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "mantis must be a boolean"),
            ):
                normalize_boolean_args("teleop", {"mantis": value})

    def test_argparse_side_flags_use_the_same_boolean_parser(self) -> None:
        args = normalize_boolean_args(
            "diag.lift-cycle", {"no_left": "on", "no_right": "off"}
        )

        self.assertEqual(args, {"no_left": True, "no_right": False})
        self.assertEqual(build_argv("diag.lift-cycle", args), ["--no-left"])

    def test_boolean_settings_are_canonical_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"axol.has_gripper": "yes"})
            self.assertIs(store.snapshot()["values"]["axol.has_gripper"], True)
            self.assertTrue(store.has_gripper())

            store.update(values={"axol.has_gripper": "off"})
            self.assertIs(store.snapshot()["values"]["axol.has_gripper"], False)
            self.assertFalse(store.has_gripper())

            with self.assertRaisesRegex(
                ValueError, "axol.has_gripper must be a boolean"
            ):
                store.update(values={"axol.has_gripper": 1})

    def test_file_is_a_nested_tree_of_canonical_sections(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update(
                values={
                    "axol.left_stiffness": 0.7,
                    "axol.left.elbow.kp": 60,
                    "teleop.rest_pose_left": [0, 0.1, 0, 0, 0, 0, 0],
                    "robot.right_channel": "null",
                    "recording.root": "/data",
                },
                cameras={"serials": {"overhead": "1"}},
            )

            document = json.loads(path.read_text())
            self.assertEqual(
                document,
                {
                    "version": 2,
                    "axol": {
                        "left": {"elbow": {"kp": 60}},
                        "left_stiffness": 0.7,
                    },
                    "teleop": {"rest_pose_left": [0, 0.1, 0, 0, 0, 0, 0]},
                    "robot": {"right_channel": "null"},
                    "recording": {"root": "/data"},
                    "cameras": {"serials": {"overhead": "1"}},
                },
            )
            # The file leads with the version and follows the section order
            # the registry declares, so it reads top-down like a config.
            self.assertEqual(
                list(document),
                ["version", "axol", "teleop", "robot", "recording", "cameras"],
            )
            self.assertEqual(store.document(), document)

            reloaded = SettingsStore(path)
            self.assertEqual(reloaded.snapshot(), store.snapshot())
            self.assertNotIn("advanced", reloaded.snapshot())
            # The teleop subtree is the same shape as TeleopCmdConfig, so the
            # merged args are just the flattened file.
            merged = reloaded.merged_args("teleop", {})
            self.assertEqual(merged["axol.left.elbow.kp"], 60)
            self.assertEqual(merged["axol.left_stiffness"], 0.7)
            self.assertEqual(merged["right_channel"], "null")
            self.assertNotIn("root", merged)

    def test_version_one_file_migrates_to_canonical_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "values": {
                            "robot.left_stiffness": 0.7,
                            "robot.gripper_torque_limit": 0.4,
                            "robot.has_gripper": False,
                            "robot.gravity_kd": 0.9,
                            "teleop.mantis_source": "quest",
                            "teleop.frequency": 240,
                            "recording.observe_torques": True,
                            "teleop.id": "op",
                        },
                        "advanced": {
                            "axol.left.elbow.kp": 60,
                            "vr_teleop.frequency": 120,
                            "vr_teleop.hold_to_engage": True,
                            "lerobot.id": "robot-one",
                        },
                        "cameras": None,
                    }
                )
            )
            store = SettingsStore(path)

            self.assertEqual(
                store.snapshot()["values"],
                {
                    "axol.left_stiffness": 0.7,
                    "axol.left.gripper.torque_limit": 0.4,
                    "axol.right.gripper.torque_limit": 0.4,
                    "axol.has_gripper": False,
                    "gravity.kd": 0.9,
                    "mantis.source": "quest",
                    # The visible curated value wins over the hidden one.
                    "teleop.frequency": 240,
                    "lerobot.observe_torques": True,
                    "lerobot_teleop.id": "op",
                    "axol.left.elbow.kp": 60,
                    "teleop.hold_to_engage": True,
                    "lerobot.id": "robot-one",
                },
            )
            self.assertFalse(store.has_gripper())
            collect = store.merged_args("collect-data", {"mantis": True})
            self.assertEqual(collect["mantis_source"], "quest")
            self.assertEqual(collect["teleop_hz"], 240)
            self.assertEqual(collect["teleop_config.vr_teleop_config.frequency"], 240)
            self.assertEqual(collect["robot_config.observe_torques"], True)
            self.assertEqual(collect["teleop_config.id"], "op")
            self.assertEqual(
                collect["robot_config.axol_config.right.gripper.torque_limit"], 0.4
            )
            self.assertEqual(store.merged_args("gravity-comp", {})["kd"], 0.9)

            # The next save rewrites the file in the nested layout.
            store.update(values={"kinematics.pos_weight": 99})
            document = json.loads(path.read_text())
            self.assertEqual(document["version"], 2)
            self.assertNotIn("values", document)
            self.assertNotIn("advanced", document)
            self.assertEqual(
                document["teleop"], {"frequency": 240, "hold_to_engage": True}
            )
            self.assertEqual(document["kinematics"], {"pos_weight": 99})

    def test_retired_jelly_switch_is_dropped_and_hardware_toggles_fold(self) -> None:
        # Jelly used to be opted into by hand (``jelly.enabled``, earlier
        # ``robot.jelly_enabled``); it is now inferred from the attached CAN
        # devices, so a saved switch is dropped on load, whatever its value,
        # and a cached panel sending it is not an error.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "jelly": {"enabled": True, "max_speed": 4.0},
                        "robot": {"jelly_enabled": False},
                    }
                )
            )
            store = SettingsStore(path)
            self.assertEqual(store.snapshot()["values"], {"jelly.max_speed": 4.0})
            store.update(values={"jelly.enabled": False, "robot.jelly_enabled": True})
            self.assertEqual(store.snapshot()["values"], {"jelly.max_speed": 4.0})
            self.assertNotIn("enabled", json.loads(path.read_text())["jelly"])

            # The Robot tab's three switches: arms is teleop's top-level
            # ``arms`` (and nothing else's), wheels / lift ride the jelly
            # subtree into teleop and data collection.
            store.update(
                values={"robot.arms": "off", "jelly.wheels": False, "jelly.lift": "no"}
            )
            teleop = store.merged_args("teleop", {})
            self.assertIs(teleop["arms"], False)
            self.assertIs(teleop["jelly.wheels"], False)
            self.assertIs(teleop["jelly.lift"], False)
            collect = store.merged_args("collect-data", {})
            self.assertNotIn("arms", collect)
            self.assertNotIn("robot_config.arms", collect)
            self.assertIs(collect["teleop_config.jelly.wheels"], False)
            self.assertIs(collect["teleop_config.jelly.lift"], False)
            self.assertNotIn("arms", store.merged_args("gravity-comp", {}))
            argv = build_argv("teleop", teleop)
            pairs = {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}
            self.assertEqual(pairs["--arms"], "false")
            self.assertEqual(pairs["--jelly.wheels"], "false")
            self.assertEqual(pairs["--jelly.lift"], "false")
            self.assertEqual(pairs["--jelly.max_speed"], "4.0")

    def test_robot_tab_offers_arms_wheels_and_lift_and_no_jelly_only_run_field(
        self,
    ) -> None:
        from almond_axol.serve.settings import advanced_schema, settings_schema

        schema = settings_schema()
        robot = next(c for c in schema if c["key"] == "robot")
        robot_keys = [s["key"] for s in robot["settings"]]
        self.assertIn("robot.arms", robot_keys)
        # The Jelly switches have their own category (the panel's Jelly
        # scope), not the Axol robot tab.
        self.assertNotIn("jelly.wheels", robot_keys)
        self.assertNotIn("jelly.lift", robot_keys)
        jelly_category = next(c for c in schema if c["key"] == "jelly")
        jelly_keys = [s["key"] for s in jelly_category["settings"]]
        self.assertEqual(jelly_keys, ["jelly.design", "jelly.wheels", "jelly.lift"])
        self.assertNotIn("jelly.enabled", robot_keys + jelly_keys)
        for setting in (*robot["settings"], *jelly_category["settings"]):
            if setting["key"] in ("robot.arms", "jelly.wheels", "jelly.lift"):
                self.assertEqual(setting["type"], "boolean")
                self.assertIs(setting["default"], True)
        # Curated keys have one home: the Advanced → Jelly tree no longer
        # lists the lift switch (nor the retired enable).
        jelly = next(s for s in advanced_schema() if s["key"] == "jelly")

        def leaves(nodes):  # noqa: ANN001, ANN202
            for node in nodes:
                if node["kind"] == "field":
                    yield node["key"]
                else:
                    yield from leaves(node["children"])

        advanced = set(leaves(jelly["nodes"]))
        self.assertNotIn("jelly.lift", advanced)
        self.assertNotIn("jelly.wheels", advanced)
        self.assertNotIn("jelly.enabled", advanced)
        self.assertIn("jelly.max_speed", advanced)

        teleop = COMMANDS["teleop"]
        self.assertEqual(teleop.per_run_fields, ("sim",))
        self.assertEqual(teleop.arms_flag, "arms")
        self.assertNotIn("jelly_only", teleop.robot_free_flags)

    def test_update_accepts_pre_v2_names_from_cached_panels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(
                values={
                    "robot.gripper_max_speed": 3,
                    "teleop.mantis_source": "quest",
                },
                advanced={"vr_teleop.position_multiplier": 1.5},
            )
            values = store.snapshot()["values"]
            self.assertEqual(values["axol.left.gripper.max_speed"], 3)
            self.assertEqual(values["axol.right.gripper.max_speed"], 3)
            self.assertEqual(values["mantis.source"], "quest")
            self.assertEqual(values["teleop.position_multiplier"], 1.5)

            store.update(values={"robot.gripper_max_speed": None})
            values = store.snapshot()["values"]
            self.assertNotIn("axol.left.gripper.max_speed", values)
            self.assertNotIn("axol.right.gripper.max_speed", values)

    def test_a_saved_scene_depth_choice_is_dropped(self) -> None:
        # The scene always uses neural depth: a saved stereo/neural choice is
        # dropped on load and never reaches teleop's argv.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {"version": 2, "teleop": {"scene_depth": "stereo", "frequency": 90}}
                )
            )
            store = SettingsStore(path)
            self.assertNotIn("teleop.scene_depth", store.snapshot()["values"])
            argv = build_argv("teleop", store.merged_args("teleop", {}))
            self.assertFalse(any("scene_depth" in arg for arg in argv))
            store.update(values={"teleop.scene_depth": "neural"})
            self.assertNotIn("teleop.scene_depth", store.snapshot()["values"])

    def test_mantis_source_rejects_and_drops_retired_ultimate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            with self.assertRaisesRegex(ValueError, "mantis.source"):
                store.update(values={"mantis.source": "ultimate"})
            self.assertNotIn("mantis.source", store.snapshot()["values"])

            path.write_text(
                json.dumps({"version": 2, "mantis": {"source": "ultimate"}})
            )
            for strict in (False, True):
                with self.subTest(strict=strict):
                    values = SettingsStore(path, strict=strict).snapshot()["values"]
                    self.assertNotIn("mantis.source", values)
                    merged = SettingsStore(path, strict=strict).merged_args(
                        "collect-data", {}
                    )
                    self.assertNotIn("mantis_source", merged)

    def test_gripper_saved_under_its_earlier_name_reads_as_parcel_v1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"version": 2, "axol": {"gripper": "parcel"}}))
            for strict in (False, True):
                with self.subTest(strict=strict):
                    store = SettingsStore(path, strict=strict)
                    self.assertEqual(
                        store.snapshot()["values"]["axol.gripper"], "parcel_v1"
                    )
                    merged = store.merged_args("teleop", {})
                    self.assertEqual(merged["axol.gripper"], "parcel_v1")

            store = SettingsStore(path)
            store.update(values={"axol.gripper": "parcel"})
            self.assertEqual(store.snapshot()["values"]["axol.gripper"], "parcel_v1")
            store.update(values={"axol.gripper": "parcel_v2"})
            self.assertEqual(
                json.loads(path.read_text())["axol"]["gripper"], "parcel_v2"
            )
            with self.assertRaisesRegex(ValueError, "axol.gripper"):
                store.update(values={"axol.gripper": "claw"})
            self.assertEqual(store.snapshot()["values"]["axol.gripper"], "parcel_v2")
            store.update(values={"axol.gripper": None})
            self.assertNotIn("axol.gripper", store.snapshot()["values"])

    def test_jelly_saved_as_standard_reads_as_v1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"version": 2, "jelly": {"design": "standard"}}))
            store = SettingsStore(path)
            self.assertEqual(store.snapshot()["values"]["jelly.design"], "v1")

    def test_jelly_saved_under_its_earlier_name_reads_as_v2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"version": 2, "jelly": {"design": "parcel"}}))
            for strict in (False, True):
                with self.subTest(strict=strict):
                    store = SettingsStore(path, strict=strict)
                    self.assertEqual(store.snapshot()["values"]["jelly.design"], "v2")
            store = SettingsStore(path)
            store.update(values={"jelly.design": "parcel"})
            self.assertEqual(json.loads(path.read_text())["jelly"]["design"], "v2")
            with self.assertRaisesRegex(ValueError, "jelly.design"):
                store.update(values={"jelly.design": "v3"})

    def test_wrist_camera_is_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = SettingsStore(path)
            store.update(values={"axol.wrist_camera": "zed_x_nano"})
            self.assertEqual(
                json.loads(path.read_text())["axol"]["wrist_camera"], "zed_x_nano"
            )
            with self.assertRaisesRegex(ValueError, "axol.wrist_camera"):
                store.update(values={"axol.wrist_camera": "gopro"})
            self.assertEqual(
                store.snapshot()["values"]["axol.wrist_camera"], "zed_x_nano"
            )

    def test_update_rejects_unknown_sections_and_curated_only_leaves(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            with self.assertRaisesRegex(KeyError, "nope.x"):
                store.update(values={"nope.x": 1})
            # Sections whose leaves carry explicit per-op targets accept only
            # their curated keys …
            with self.assertRaisesRegex(KeyError, "recording.bogus"):
                store.update(values={"recording.bogus": 1})
            with self.assertRaisesRegex(KeyError, "axol"):
                store.update(values={"axol": 1})
            # … while any leaf of a grafted subsystem is fine: the op schemas
            # decide what it means and build_argv drops what they don't know.
            store.update(values={"axol.left.wrist.kp": 5, "axol.not_a_field": 1})
            merged = store.merged_args("run-policy", {})
            self.assertEqual(merged["robot_config.axol_config.left.wrist.kp"], 5)
            self.assertNotIn(
                "--robot_config.axol_config.not_a_field",
                build_argv("run-policy", merged),
            )

    def test_dataset_root_setting_resolves_to_the_dataset_folder(self) -> None:
        # ``recording.root`` is the folder datasets live in (what the
        # Datasets page lists); every dataset command's ``root`` is one
        # dataset's own folder. The merge resolves ``<root>/<repo_id>``, as
        # an unset root resolves to ``$HF_LEROBOT_HOME/<repo_id>``.
        with tempfile.TemporaryDirectory() as directory:
            datasets = Path(directory) / "datasets"
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"recording.root": str(datasets)})

            for operation in (
                "collect-data",
                "collect-dagger",
                "run-policy",
                "replay-dataset",
            ):
                with self.subTest(operation=operation):
                    merged = store.merged_args(operation, {"repo_id": "somm/pour"})
                    self.assertEqual(merged["root"], str(datasets / "somm" / "pour"))
                    # The argv carries the dataset folder, never the parent.
                    argv = build_argv(operation, merged)
                    self.assertEqual(
                        argv[argv.index("--root") + 1], str(datasets / "somm" / "pour")
                    )

            # A second repo id gets its own folder under the same root.
            merged = store.merged_args("collect-data", {"repo_id": "somm/stir"})
            self.assertEqual(merged["root"], str(datasets / "somm" / "stir"))
            # A run that records nothing (run-policy without a repo id) has
            # no dataset folder to name.
            self.assertNotIn("root", store.merged_args("run-policy", {}))
            self.assertNotIn("root", store.merged_args("run-policy", {"repo_id": ""}))
            # The request's own ``root`` already names a dataset's folder.
            merged = store.merged_args(
                "replay-dataset", {"repo_id": "x", "root": "/mnt/usb/take"}
            )
            self.assertEqual(merged["root"], "/mnt/usb/take")
            # ``~`` in the setting is the operator's home.
            store.update(values={"recording.root": "~/datasets"})
            merged = store.merged_args("collect-data", {"repo_id": "somm/pour"})
            self.assertEqual(
                merged["root"], str(Path("~/datasets").expanduser() / "somm" / "pour")
            )
            # Operations without a dataset never see the setting.
            self.assertNotIn("root", store.merged_args("teleop", {}))

    def test_dataset_root_that_is_itself_a_dataset_stays_reachable(self) -> None:
        # Before the panel resolved each dataset's folder, every panel
        # recording landed in the root folder itself. That dataset is listed
        # under its folder name, and choosing that name continues it, while
        # any other repo id gets its own folder under it.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "lerobot"
            (root / "meta").mkdir(parents=True)
            (root / "meta" / "info.json").write_text(
                json.dumps({"total_episodes": 4, "fps": 30})
            )
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"recording.root": str(root)})

            for operation in ("collect-data", "replay-dataset", "run-policy"):
                with self.subTest(operation=operation):
                    merged = store.merged_args(operation, {"repo_id": "lerobot"})
                    self.assertEqual(merged["root"], str(root))
            merged = store.merged_args("collect-data", {"repo_id": "somm/pour"})
            self.assertEqual(merged["root"], str(root / "somm" / "pour"))

            # Once a real ``<root>/lerobot`` dataset exists, the name means it.
            (root / "lerobot" / "meta").mkdir(parents=True)
            (root / "lerobot" / "meta" / "info.json").write_text("{}")
            merged = store.merged_args("collect-data", {"repo_id": "lerobot"})
            self.assertEqual(merged["root"], str(root / "lerobot"))

    def test_lift_cycle_does_not_inherit_gripper_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"robot.has_gripper": False})

            args = store.merged_args("diag.lift-cycle", {"cycles": 3})

        self.assertEqual(args, {"cycles": 3})
        self.assertEqual(build_argv("diag.lift-cycle", args), ["--cycles", "3"])

    def test_park_to_zero_reaches_every_parking_operation(self) -> None:
        # The panel's "Park to zero on stop" is one setting with a different
        # field path per op (a top-level field where there's no teleop tree).
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"teleop.park_to_zero": False})

            expected = {
                "teleop": "teleop.park_to_zero",
                "collect-data": "teleop_config.vr_teleop_config.park_to_zero",
                "collect-dagger": "teleop_config.vr_teleop_config.park_to_zero",
                "run-policy": "park_to_zero",
                "replay-dataset": "park_to_zero",
            }
            for op, key in expected.items():
                with self.subTest(op=op):
                    self.assertEqual(store.merged_args(op, {}), {key: False})

    def test_ik_backend_is_one_switch_for_every_operation(self) -> None:
        # The panel's "IK solver" sets every config field that names the
        # backend, so robot and teleop can never disagree.
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"kinematics.backend": "mink"})

            both = {
                "teleop_config.kinematics_config.backend": "mink",
                "robot_config.cartesian_controller": "mink",
            }
            expected = {
                "teleop": {"kinematics.backend": "mink"},
                "collect-data": both,
                "collect-dagger": both,
                "run-policy": {"robot_config.cartesian_controller": "mink"},
                "replay-dataset": {"robot_config.cartesian_controller": "mink"},
            }
            for op, want in expected.items():
                with self.subTest(op=op):
                    args = store.merged_args(op, {})
                    self.assertEqual(
                        {k: v for k, v in args.items() if v == "mink"}, want
                    )
                    argv = build_argv(op, args)
                    for key in want:
                        self.assertIn(f"--{key}", argv)

        (entry,) = [
            setting
            for category in settings_schema()
            for setting in category["settings"]
            if setting["key"] == "kinematics.backend"
        ]
        self.assertEqual(entry["options"], ["jax", "mink"])
        self.assertEqual(entry["default"], "jax")

    def test_lift_cycle_inherits_axol_channels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(
                values={
                    "robot.left_channel": "can-custom-left",
                    "robot.right_channel": "can-custom-right",
                }
            )

            args = store.merged_args("diag.lift-cycle", {"cycles": 1})

        self.assertEqual(args["left_channel"], "can-custom-left")
        self.assertEqual(args["right_channel"], "can-custom-right")

    def test_lift_cycle_translates_disabled_channel_to_skip_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"robot.left_channel": "null"})

            args = store.merged_args("diag.lift-cycle", {"cycles": 1})

        self.assertNotIn("left_channel", args)
        self.assertTrue(args["no_left"])
        self.assertIn("--no-left", build_argv("diag.lift-cycle", args))

    def test_axol_channels_must_be_distinct_when_both_active(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            with self.assertRaisesRegex(ValueError, "distinct interfaces"):
                store.update(
                    values={
                        "robot.left_channel": "can-shared",
                        "robot.right_channel": "can-shared",
                    }
                )
            self.assertEqual(store.snapshot()["values"], {})

            store.update(values={"robot.left_channel": "null"})
            self.assertIsNone(store.can_channels()[0])

    def test_invalid_persisted_axol_channels_do_not_prevent_startup(self) -> None:
        # A file saved before the pair was validated (or hand-edited since)
        # can map both arms to one interface; serve must still come up so
        # the operator can fix it from Settings.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "robot": {"left_channel": "can0", "right_channel": "can0"},
                        "teleop": {"frequency": 120},
                    }
                )
            )

            with self.assertLogs("almond_axol.serve.settings", level="ERROR") as logs:
                store = SettingsStore(path)
            self.assertIn("both 'can0'", "\n".join(logs.output))
            self.assertEqual(store.can_channels(), (CAN_LEFT, CAN_RIGHT))
            self.assertNotIn("robot.left_channel", store.snapshot()["values"])
            self.assertEqual(store.snapshot()["values"]["teleop.frequency"], 120)
            # Not rewritten behind the operator's back until the next save.
            self.assertEqual(
                json.loads(path.read_text())["robot"]["left_channel"], "can0"
            )

            # The strict CLI/SDK store keeps the saved values and fails on use.
            strict = SettingsStore(path, strict=True)
            with self.assertRaisesRegex(ValueError, "distinct interfaces"):
                strict.can_channels()

    def test_effective_axol_channels_match_direct_and_nested_operation_args(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(
                values={
                    "robot.left_channel": "can-saved-left",
                    "robot.right_channel": "can-saved-right",
                }
            )

            self.assertEqual(
                store.effective_axol_can_channels(
                    "teleop", {"left_channel": "can-run-left"}
                ),
                ("can-run-left", "can-saved-right"),
            )
            self.assertEqual(
                store.effective_axol_can_channels(
                    "collect-dagger",
                    {"robot_config.right_channel": "can-run-right"},
                ),
                ("can-saved-left", "can-run-right"),
            )

    def test_effective_axol_channels_follow_build_argv_null_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"robot.left_channel": "can-saved-left"})

            self.assertEqual(
                store.effective_axol_can_channels("teleop", {"left_channel": None})[0],
                CAN_LEFT,
            )
            self.assertIsNone(
                store.effective_axol_can_channels("teleop", {"left_channel": "null"})[0]
            )

    def test_hosted_request_cannot_override_tls_or_calibration_paths(self) -> None:
        cases = {
            "teleop": {
                "vr_server.certfile": "/etc/host-cert",
                "vr_server.keyfile": "/etc/host-key",
            },
            "collect-data": {
                "teleop_config.vr_server_config.certfile": "/etc/data-cert",
                "teleop_config.vr_server_config.keyfile": "/etc/data-key",
                "robot_config.calibration_dir": "/etc/data-robot",
                "robot_config.id": "../../data-robot",
                "teleop_config.calibration_dir": "/etc/data-teleop",
                "teleop_config.id": "../../data-teleop",
            },
            "collect-dagger": {
                "teleop_config.vr_server_config.certfile": "/etc/dagger-cert",
                "teleop_config.vr_server_config.keyfile": "/etc/dagger-key",
                "robot_config.calibration_dir": "/etc/dagger-robot",
                "robot_config.id": "../../dagger-robot",
                "teleop_config.calibration_dir": "/etc/dagger-teleop",
                "teleop_config.id": "../../dagger-teleop",
                "policy_path": "operator/policy",
                "rerun_ip": "192.0.2.10",
            },
            "replay-dataset": {
                "robot_config.calibration_dir": "/etc/replay-robot",
                "robot_config.id": "../../replay-robot",
            },
            "run-policy": {
                "robot_config.calibration_dir": "/etc/policy-robot",
                "robot_config.id": "../../policy-robot",
                "policy_path": "operator/policy",
                "server_host": "192.0.2.20",
                "rerun_ip": "192.0.2.21",
            },
        }
        calibration_fields = {
            "robot_config.calibration_dir",
            "robot_config.id",
            "teleop_config.calibration_dir",
            "teleop_config.id",
        }

        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            with patch.object(
                state_files, "privileged_service_active", return_value=True
            ):
                merged = {
                    operation: store.merged_args(operation, request)
                    for operation, request in cases.items()
                }

        self.assertEqual(merged["teleop"]["vr_server.certfile"], certs.CERTFILE)
        self.assertEqual(merged["teleop"]["vr_server.keyfile"], certs.KEYFILE)
        for operation in ("collect-data", "collect-dagger"):
            self.assertEqual(
                merged[operation]["teleop_config.vr_server_config.certfile"],
                certs.CERTFILE,
            )
            self.assertEqual(
                merged[operation]["teleop_config.vr_server_config.keyfile"],
                certs.KEYFILE,
            )
        for operation in (
            "collect-data",
            "collect-dagger",
            "replay-dataset",
            "run-policy",
        ):
            self.assertTrue(calibration_fields.isdisjoint(merged[operation]))

        # Hosted path confinement must not remove intentional model/network
        # selections that are independent of local filesystem ownership.
        self.assertEqual(merged["collect-dagger"]["policy_path"], "operator/policy")
        self.assertEqual(merged["collect-dagger"]["rerun_ip"], "192.0.2.10")
        self.assertEqual(merged["run-policy"]["policy_path"], "operator/policy")
        self.assertEqual(merged["run-policy"]["server_host"], "192.0.2.20")
        self.assertEqual(merged["run-policy"]["rerun_ip"], "192.0.2.21")

    def test_hosted_saved_advanced_paths_are_confined_for_every_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(
                values={
                    "lerobot_teleop.id": "../../saved-teleop",
                    "lerobot_teleop.calibration_dir": "/etc/saved-teleop",
                    "vr_server.certfile": "/etc/saved-cert",
                    "vr_server.keyfile": "/etc/saved-key",
                    "lerobot.id": "../../saved-robot",
                    "lerobot.calibration_dir": "/etc/saved-robot",
                },
            )
            with patch.object(
                state_files, "privileged_service_active", return_value=True
            ):
                merged = {
                    operation: store.merged_args(operation, {})
                    for operation in (
                        "teleop",
                        "collect-data",
                        "collect-dagger",
                        "replay-dataset",
                        "run-policy",
                    )
                }

        self.assertEqual(merged["teleop"]["vr_server.certfile"], certs.CERTFILE)
        self.assertEqual(merged["teleop"]["vr_server.keyfile"], certs.KEYFILE)
        for operation in ("collect-data", "collect-dagger"):
            self.assertEqual(
                merged[operation]["teleop_config.vr_server_config.certfile"],
                certs.CERTFILE,
            )
            self.assertEqual(
                merged[operation]["teleop_config.vr_server_config.keyfile"],
                certs.KEYFILE,
            )
            self.assertNotIn("teleop_config.id", merged[operation])
            self.assertNotIn("teleop_config.calibration_dir", merged[operation])
        for operation in (
            "collect-data",
            "collect-dagger",
            "replay-dataset",
            "run-policy",
        ):
            self.assertNotIn("robot_config.id", merged[operation])
            self.assertNotIn("robot_config.calibration_dir", merged[operation])

    def test_non_root_serve_preserves_custom_runtime_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            with patch.object(
                state_files, "privileged_service_active", return_value=False
            ):
                teleop = store.merged_args(
                    "teleop",
                    {
                        "vr_server.certfile": "/srv/custom-cert",
                        "vr_server.keyfile": "/srv/custom-key",
                    },
                )
                collection = store.merged_args(
                    "collect-dagger",
                    {
                        "teleop_config.vr_server_config.certfile": "/srv/data-cert",
                        "teleop_config.vr_server_config.keyfile": "/srv/data-key",
                        "robot_config.calibration_dir": "/srv/robot-calibration",
                        "robot_config.id": "robot-one",
                        "teleop_config.calibration_dir": "/srv/teleop-calibration",
                        "teleop_config.id": "teleop-one",
                    },
                )
                policy = store.merged_args(
                    "run-policy",
                    {
                        "robot_config.calibration_dir": "/srv/policy-calibration",
                        "robot_config.id": "policy-robot",
                    },
                )

        self.assertEqual(teleop["vr_server.certfile"], "/srv/custom-cert")
        self.assertEqual(teleop["vr_server.keyfile"], "/srv/custom-key")
        self.assertEqual(
            collection["teleop_config.vr_server_config.certfile"], "/srv/data-cert"
        )
        self.assertEqual(
            collection["teleop_config.vr_server_config.keyfile"], "/srv/data-key"
        )
        self.assertEqual(
            collection["robot_config.calibration_dir"], "/srv/robot-calibration"
        )
        self.assertEqual(collection["robot_config.id"], "robot-one")
        self.assertEqual(
            collection["teleop_config.calibration_dir"], "/srv/teleop-calibration"
        )
        self.assertEqual(collection["teleop_config.id"], "teleop-one")
        self.assertEqual(
            policy["robot_config.calibration_dir"], "/srv/policy-calibration"
        )
        self.assertEqual(policy["robot_config.id"], "policy-robot")


if __name__ == "__main__":
    unittest.main()
