"""``axol reforge.setup`` / ``reforge.calibrate``: env, robot ID and model save."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from almond_axol.cli import reforge
from almond_axol.serve.commands import COMMANDS, get_schema
from almond_axol.utils import reforge_license


def _args(*, calibrate: bool, robot_id: str | None = "HUB1") -> argparse.Namespace:
    return argparse.Namespace(calibrate=calibrate, robot_id=robot_id)


def _bundles(root: Path) -> dict[str, Path]:
    folders = reforge.model_dirs(root)
    for folder in folders.values():
        folder.mkdir(parents=True)
        (folder / "model_bundle.json").write_text("{}")
    return folders


def _gains(root: Path, side: str, *, accepted: bool = True, kp: float = 200.0) -> Path:
    path = reforge.gain_files(root)[side]
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = [
        {"axis": i, "tuned_gains": {"kp": kp + i, "kd": 1.0 + i / 10}} for i in range(7)
    ]
    path.write_text(json.dumps({"acceptance": {"accepted": accepted}, "axes": axes}))
    return path


def _config() -> mock.MagicMock:
    """A resolved AxolConfig with kd_host 7.0 on every joint."""
    from types import SimpleNamespace

    from almond_axol.constants import ARM_JOINTS

    arm = SimpleNamespace(**{j.value: SimpleNamespace(kd_host=7.0) for j in ARM_JOINTS})
    config = mock.MagicMock()
    config.resolved.return_value = SimpleNamespace(left=arm, right=arm)
    return config


class FakeStore:
    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update(self, values: dict) -> None:
        self.updates.append(values)


class ScriptTest(unittest.TestCase):
    def test_script_ships_and_parses(self) -> None:
        self.assertTrue(reforge.SCRIPT.is_file())
        subprocess.run(["bash", "-n", str(reforge.SCRIPT)], check=True)

    def test_script_leaves_settings_to_the_caller(self) -> None:
        self.assertNotIn(
            "settings.json", reforge.SCRIPT.read_text().split("set -euo")[1]
        )


class RunAccountTest(unittest.TestCase):
    def test_non_root_runs_as_itself(self) -> None:
        with (
            mock.patch("os.geteuid", return_value=1000),
            mock.patch(
                "pwd.getpwuid",
                return_value=mock.Mock(pw_name="op", pw_dir="/home/op"),
            ),
        ):
            self.assertEqual(reforge.run_account(), ("op", Path("/home/op")))

    def test_root_uses_the_run_user(self) -> None:
        with (
            mock.patch("os.geteuid", return_value=0),
            mock.patch.dict(os.environ, {"AXOL_RUN_USER": "robot"}),
            mock.patch(
                "pwd.getpwnam", return_value=mock.Mock(pw_dir="/home/robot")
            ) as getpwnam,
        ):
            self.assertEqual(reforge.run_account(), ("robot", Path("/home/robot")))
        getpwnam.assert_called_once_with("robot")

    def test_root_defaults_to_the_installing_user(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            cache = Path(home) / ".cache" / "huggingface" / "lerobot"
            cache.mkdir(parents=True)
            env = {"HF_LEROBOT_HOME": str(cache)}
            with (
                mock.patch.dict(os.environ, env),
                mock.patch("pwd.getpwuid", return_value=mock.Mock(pw_name="almond")),
            ):
                os.environ.pop("AXOL_RUN_USER", None)
                self.assertEqual(reforge_license.installing_user(), "almond")
                with (
                    mock.patch("os.geteuid", return_value=0),
                    mock.patch(
                        "pwd.getpwnam", return_value=mock.Mock(pw_dir="/home/almond")
                    ) as getpwnam,
                ):
                    self.assertEqual(
                        reforge.run_account(), ("almond", Path("/home/almond"))
                    )
            getpwnam.assert_called_once_with("almond")

    def test_installing_user_ignores_a_root_owned_cache(self) -> None:
        with mock.patch.dict(os.environ, {"HF_LEROBOT_HOME": "/root/.cache/x"}):
            with mock.patch.object(Path, "stat", return_value=mock.Mock(st_uid=0)):
                self.assertIsNone(reforge_license.installing_user())

    def test_root_with_unknown_run_user_says_what_to_set(self) -> None:
        with (
            mock.patch("os.geteuid", return_value=0),
            mock.patch.dict(os.environ, {"AXOL_RUN_USER": "nobody-here"}),
            mock.patch("pwd.getpwnam", side_effect=KeyError),
        ):
            with self.assertRaises(SystemExit) as ctx:
                reforge.run_account()
        self.assertIn("AXOL_RUN_USER", str(ctx.exception))


class RobotIdTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.license = Path(tmp.name) / "robot.env"

    def _resolve(
        self,
        *,
        saved: str | None = None,
        recorded: str | None = None,
        read: str | None = None,
        read_motors: bool = False,
        attached: tuple[str, ...] = ("HUB",),
    ) -> str:
        if saved:
            self.license.write_text(
                f"REFORGE_ORG_ID=x\nREFORGE_PROFILE_AXOL_EXT_ROBOT_ID={saved}\n"
            )
        identity = "almond_axol.robot.identity"
        ids = "almond_axol.robot.robot_id"
        with (
            mock.patch(f"{identity}.hub_serial", return_value="HUB"),
            mock.patch(f"{identity}.attached_hub_serials", return_value=list(attached)),
            mock.patch(f"{ids}.known_robot_id", return_value=recorded),
            mock.patch(
                f"{ids}.identify_attached", mock.AsyncMock(return_value=read)
            ) as identify,
        ):
            try:
                return reforge.resolve_robot_id(
                    None, self.license, read_motors=read_motors
                )
            finally:
                self.motors_read = identify.await_count

    def test_explicit_id_wins(self) -> None:
        self.assertEqual(
            reforge.resolve_robot_id(" ABC ", self.license, read_motors=True), "ABC"
        )

    def test_setup_uses_the_recorded_motor_id_without_the_bus(self) -> None:
        self.assertEqual(self._resolve(recorded="AX-1"), "AX-1")
        self.assertEqual(self.motors_read, 0)

    def test_calibrate_reads_the_motors(self) -> None:
        self.assertEqual(self._resolve(read="AX-1", read_motors=True), "AX-1")

    def test_hub_serial_until_the_motors_were_read(self) -> None:
        self.assertEqual(self._resolve(), "HUB")

    def test_robot_registered_under_its_hub_keeps_that_id(self) -> None:
        for read_motors in (False, True):
            with self.subTest(read_motors=read_motors):
                found = self._resolve(
                    saved="HUB", recorded="AX-1", read="AX-1", read_motors=read_motors
                )
                self.assertEqual(found, "HUB")

    def test_registered_motor_id(self) -> None:
        self.assertEqual(self._resolve(saved="AX-1", recorded="AX-1"), "AX-1")
        # Motors never read by this account: the registered ID stands.
        self.assertEqual(self._resolve(saved="AX-1"), "AX-1")
        self.assertEqual(self._resolve(saved="'AX-1'"), "AX-1")

    def test_another_id_than_the_registered_one_is_refused(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self._resolve(saved="AX-1", read="AX-2", read_motors=True)
        self.assertIn("AX-1", str(ctx.exception))
        self.assertIn("AX-2", str(ctx.exception))

    def test_pinned_but_detached_hub_is_refused(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self._resolve(attached=())
        self.assertIn("No Axol hub found", str(ctx.exception))

    def test_saved_id_key_is_the_one_the_script_writes(self) -> None:
        self.assertIn(f'"{reforge.SAVED_ID_KEY}": serial', reforge.SCRIPT.read_text())


class ScriptEnvTest(unittest.TestCase):
    def test_shared_values_and_uv(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/local/bin/uv"):
            env = reforge.script_env(
                robot_id="HUB",
                run_user="op",
                interface_dir=Path("/home/op/reforge-interface"),
                base={"PATH": "/usr/bin", "REFORGE_API_KEY": "k"},
            )
        self.assertEqual(env["AXOL_SERIAL"], "HUB")
        self.assertEqual(env["AXOL_RUN_USER"], "op")
        self.assertEqual(env["REFORGE_INTERFACE_DIR"], "/home/op/reforge-interface")
        self.assertEqual(env["UV_BIN"], "/usr/local/bin/uv")
        self.assertEqual(env["REFORGE_API_KEY"], "k")

    def test_axol_uv_folders_are_dropped(self) -> None:
        env = reforge.script_env(
            robot_id="HUB",
            run_user="op",
            interface_dir=Path("/x"),
            base={
                "UV_BIN": "/opt/uv",
                "UV_TOOL_DIR": "/opt/axol/uv/tools",
                "UV_TOOL_BIN_DIR": "/usr/local/bin",
                "UV_PYTHON_INSTALL_DIR": "/opt/axol/uv/python",
                "HF_LEROBOT_HOME": "/home/op/lerobot",
            },
        )
        for key in ("UV_TOOL_DIR", "UV_TOOL_BIN_DIR", "UV_PYTHON_INSTALL_DIR"):
            self.assertNotIn(key, env)
        self.assertEqual(env["HF_LEROBOT_HOME"], "/home/op/lerobot")

    def test_existing_uv_bin_is_kept(self) -> None:
        env = reforge.script_env(
            robot_id="HUB",
            run_user="op",
            interface_dir=Path("/x"),
            base={"UV_BIN": "/opt/uv"},
        )
        self.assertEqual(env["UV_BIN"], "/opt/uv")


class RunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "reforge-interface"
        env = mock.patch.dict(
            os.environ,
            {"REFORGE_API_KEY": "key", "REFORGE_INTERFACE_DIR": str(self.root)},
        )
        env.start()
        self.addCleanup(env.stop)
        account = mock.patch.object(
            reforge, "run_account", return_value=("op", Path(self.tmp.name))
        )
        account.start()
        self.addCleanup(account.stop)
        # Not on Jelly unless a test says so.
        wheels = mock.patch(
            "almond_axol.robot.jelly_hold.wheels_config", return_value=None
        )
        self.wheels_config = wheels.start()
        self.addCleanup(wheels.stop)
        # reforge-core installed unless a test says otherwise.
        installed = mock.patch.object(
            reforge, "joint_tracker_installed", return_value=True
        )
        self.installed = installed.start()
        self.addCleanup(installed.stop)

    def _jelly(self, *, fails: bool = False) -> mock.MagicMock:
        jelly = mock.MagicMock()
        jelly.enable = mock.AsyncMock(
            side_effect=RuntimeError("no bus") if fails else None
        )
        jelly.disable = mock.AsyncMock()
        self.wheels_config.return_value = object()
        patcher = mock.patch("almond_axol.robot.jelly.Jelly", return_value=jelly)
        patcher.start()
        self.addCleanup(patcher.stop)
        return jelly

    def test_calibration_holds_jelly_wheels_around_the_script(self) -> None:
        _bundles(self.root)
        jelly = self._jelly()
        order: list[str] = []
        jelly.enable.side_effect = lambda: order.append("enable")
        jelly.disable.side_effect = lambda: order.append("disable")

        def call(argv, env):
            order.append("script")
            return 0

        with (
            mock.patch("subprocess.call", side_effect=call),
            mock.patch("almond_axol.settings.load_store", return_value=FakeStore()),
        ):
            reforge.run(_args(calibrate=True))
        self.assertEqual(order, ["enable", "script", "disable"])

    def test_wheels_that_dont_start_stop_before_the_script(self) -> None:
        self._jelly(fails=True)
        with mock.patch("subprocess.call") as call:
            with self.assertRaises(SystemExit) as ctx:
                reforge.run(_args(calibrate=True))
        call.assert_not_called()
        self.assertIn("Nothing moved", str(ctx.exception))

    def test_license_setup_leaves_the_wheels_alone(self) -> None:
        jelly = self._jelly()
        with mock.patch("subprocess.call", return_value=0):
            reforge.run(_args(calibrate=False))
        jelly.enable.assert_not_called()

    def test_missing_api_key(self) -> None:
        with mock.patch.dict(os.environ, {"REFORGE_API_KEY": " "}):
            with self.assertRaises(SystemExit) as ctx:
                reforge.run(_args(calibrate=False))
        self.assertIn("REFORGE_API_KEY", str(ctx.exception))

    def test_setup_runs_the_script_without_calibrate(self) -> None:
        with (
            mock.patch("subprocess.call", return_value=0) as call,
            mock.patch.object(reforge, "save_model_dirs") as save,
        ):
            reforge.run(_args(calibrate=False))
        argv = call.call_args.args[0]
        self.assertEqual(argv, ["bash", str(reforge.SCRIPT)])
        env = call.call_args.kwargs["env"]
        self.assertEqual(env["AXOL_SERIAL"], "HUB1")
        self.assertEqual(env["REFORGE_INTERFACE_DIR"], str(self.root))
        save.assert_not_called()

    def test_calibrate_saves_both_model_folders(self) -> None:
        folders = _bundles(self.root)
        store = FakeStore()
        with (
            mock.patch("subprocess.call", return_value=0) as call,
            mock.patch("almond_axol.settings.load_store", return_value=store),
        ):
            reforge.run(_args(calibrate=True))
        self.assertEqual(call.call_args.args[0][-1], "--calibrate")
        self.assertEqual(
            store.updates,
            [
                {
                    "axol.left.joint_tracker_model_dir": str(folders["left"]),
                    "axol.right.joint_tracker_model_dir": str(folders["right"]),
                }
            ],
        )

    def _calibrate_with_store(self) -> FakeStore:
        store = FakeStore()
        with (
            mock.patch("subprocess.call", return_value=0),
            mock.patch("almond_axol.settings.load_store", return_value=store),
            mock.patch(
                "almond_axol.settings.shared_axol_config", return_value=_config()
            ),
            # The run starts after the files the tests write as "this run's"
            # and after one they date to 1970 as "an earlier run's".
            mock.patch.object(reforge.time, "time", return_value=100.0),
        ):
            reforge.run(_args(calibrate=True))
        return store

    def test_calibrate_saves_accepted_gains_with_the_models(self) -> None:
        _bundles(self.root)
        _gains(self.root, "left")
        _gains(self.root, "right", kp=100.0)
        store = self._calibrate_with_store()
        self.assertEqual(len(store.updates), 1)
        values = store.updates[0]
        self.assertEqual(values["axol.left.shoulder_1.kp"], 200.0)
        self.assertEqual(values["axol.left.wrist_3.kp"], 206.0)
        self.assertAlmostEqual(values["axol.left.wrist_3.kd"], 1.6)
        self.assertEqual(values["axol.right.elbow.kp"], 103.0)
        self.assertEqual(values["axol.right.elbow.kd_host"], 7.0)
        self.assertEqual(values["axol.left_stiffness"], 1.0)
        self.assertEqual(values["axol.right_stiffness"], 1.0)
        self.assertIn("axol.left.joint_tracker_model_dir", values)

    def test_gains_from_an_earlier_run_are_not_saved(self) -> None:
        _bundles(self.root)
        old = _gains(self.root, "left")
        os.utime(old, (1, 1))
        _gains(self.root, "right")
        values = self._calibrate_with_store().updates[0]
        self.assertNotIn("axol.left.shoulder_1.kp", values)
        self.assertNotIn("axol.left_stiffness", values)
        self.assertIn("axol.right.shoulder_1.kp", values)

    def test_gains_reforge_did_not_accept_are_not_saved(self) -> None:
        _bundles(self.root)
        _gains(self.root, "left", accepted=False)
        _gains(self.root, "right", kp=600.0)  # above Axol's limit
        values = self._calibrate_with_store().updates[0]
        self.assertEqual(
            sorted(values),
            [
                "axol.left.joint_tracker_model_dir",
                "axol.right.joint_tracker_model_dir",
            ],
        )

    def test_script_failure_saves_nothing(self) -> None:
        with (
            mock.patch("subprocess.call", return_value=3),
            mock.patch.object(reforge, "save_model_dirs") as save,
        ):
            with self.assertRaises(SystemExit) as ctx:
                reforge.run(_args(calibrate=True))
        self.assertEqual(ctx.exception.code, 3)
        save.assert_not_called()

    def test_calibrate_without_reforge_core_stops_before_moving(self) -> None:
        self.installed.return_value = False
        jelly = self._jelly()
        with (
            mock.patch("subprocess.call", return_value=0) as call,
            mock.patch.object(reforge, "save_model_dirs") as save,
        ):
            with self.assertRaises(SystemExit) as ctx:
                reforge.run(_args(calibrate=True))
        self.assertIn("Nothing moved", str(ctx.exception))
        self.assertIn("#install", str(ctx.exception))
        call.assert_not_called()
        jelly.enable.assert_not_called()
        save.assert_not_called()

    def test_license_setup_without_reforge_core_says_to_install(self) -> None:
        self.installed.return_value = False
        with (
            mock.patch("subprocess.call", return_value=0) as call,
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            reforge.run(_args(calibrate=False))
        call.assert_called_once()
        self.assertIn("install Joint Tracker", out.getvalue())

    def test_missing_bundle_is_refused(self) -> None:
        folders = reforge.model_dirs(self.root)
        folders["left"].mkdir(parents=True)
        (folders["left"] / "model_bundle.json").write_text("{}")
        store = FakeStore()
        with self.assertRaises(SystemExit) as ctx:
            reforge.save_model_dirs(folders, store)
        self.assertIn("right arm", str(ctx.exception))
        self.assertEqual(store.updates, [])


class CatalogTest(unittest.TestCase):
    def test_both_commands_offer_only_the_robot_id(self) -> None:
        for cmd_id in ("reforge.setup", "reforge.calibrate"):
            with self.subTest(cmd_id):
                schema = get_schema(cmd_id)
                names = [node["key"] for node in schema.nodes]
                self.assertEqual(names, ["robot_id"])

    def test_only_calibrate_moves_the_arms(self) -> None:
        self.assertFalse(COMMANDS["reforge.setup"].drives_motors)
        self.assertFalse(COMMANDS["reforge.setup"].uses_can_bus)
        self.assertTrue(COMMANDS["reforge.calibrate"].drives_motors)
        self.assertTrue(COMMANDS["reforge.calibrate"].uses_can_bus)


if __name__ == "__main__":
    unittest.main()


class AxolRequirementTest(unittest.TestCase):
    """Reforge's venv gets the almond-axol build this robot runs."""

    def _requirement(self, direct_url: str | None, version: str = "0.2.55"):
        dist = mock.Mock(version=version)
        dist.read_text.return_value = direct_url
        with mock.patch("importlib.metadata.distribution", return_value=dist):
            return reforge.axol_requirement()

    def test_git_install_pins_the_commit(self) -> None:
        raw = (
            '{"url": "https://github.com/almond-bot/axol", "vcs_info": '
            '{"vcs": "git", "commit_id": "abc123", "requested_revision": "x"}}'
        )
        self.assertEqual(
            self._requirement(raw),
            "almond-axol[sim] @ git+https://github.com/almond-bot/axol@abc123",
        )

    def test_index_install_pins_the_version(self) -> None:
        self.assertEqual(self._requirement(None), "almond-axol[sim]==0.2.55")

    def test_dev_checkout_uses_its_path(self) -> None:
        raw = '{"url": "file:///home/op/axol", "dir_info": {"editable": true}}'
        self.assertEqual(
            self._requirement(raw), "almond-axol[sim] @ file:///home/op/axol"
        )

    def test_unknown_metadata_installs_nothing(self) -> None:
        self.assertIsNone(self._requirement("{not json"))

    def test_env_carries_the_requirement(self) -> None:
        env = reforge.script_env(
            robot_id="HUB",
            run_user="op",
            interface_dir=Path("/x"),
            base={},
            requirement="almond-axol[sim]==0.2.55",
        )
        self.assertEqual(env["AXOL_REQUIREMENT"], "almond-axol[sim]==0.2.55")

    def test_script_installs_it_over_the_pin(self) -> None:
        text = reforge.SCRIPT.read_text()
        pin = text.index("-e src/robot")
        override = text.index('"$AXOL_REQUIREMENT"')
        self.assertLess(pin, override)
