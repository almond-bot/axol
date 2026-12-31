from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from almond_axol.cli import serve
from almond_axol.diagnostics.zed import cable
from almond_axol.serve.settings import SettingsStore
from almond_axol.serve.telemetry import DiagnosticsRunStore, TelemetryHub
from almond_axol.utils import certs, state_files


class SecureStateFileTest(unittest.TestCase):
    def test_predictable_temp_and_final_symlinks_never_touch_their_victims(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "settings.json"
            predictable = root / "settings.json.tmp"
            predictable_victim = root / "predictable-victim"
            final_victim = root / "final-victim"
            predictable_victim.write_text("keep predictable")
            final_victim.write_text("keep final")
            predictable.symlink_to(predictable_victim)
            destination.symlink_to(final_victim)

            with self.assertRaisesRegex(
                state_files.UnsafeStatePathError, "non-regular"
            ):
                state_files.secure_atomic_write_text(destination, "new")

            self.assertEqual(predictable_victim.read_text(), "keep predictable")
            self.assertEqual(final_victim.read_text(), "keep final")
            self.assertTrue(predictable.is_symlink())
            self.assertTrue(destination.is_symlink())
            self.assertEqual(
                sorted(path.name for path in root.iterdir()),
                [
                    "final-victim",
                    "predictable-victim",
                    "settings.json",
                    "settings.json.tmp",
                ],
            )

    def test_parent_symlink_and_hard_link_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            linked_parent = root / "linked-parent"
            linked_parent.symlink_to(outside, target_is_directory=True)
            with self.assertRaises(OSError):
                state_files.secure_atomic_write_text(
                    linked_parent / "state.json", "unsafe"
                )
            self.assertFalse((outside / "state.json").exists())

            victim = root / "victim"
            victim.write_text("keep")
            hard_link = root / "state.json"
            os.link(victim, hard_link)
            with self.assertRaisesRegex(
                state_files.UnsafeStatePathError, "hard-linked"
            ):
                state_files.secure_atomic_write_text(hard_link, "unsafe")
            self.assertEqual(victim.read_text(), "keep")
            self.assertEqual(hard_link.read_text(), "keep")

    def test_atomic_write_preserves_owner_mode_and_existing_shared_directory(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = root / "shared"
            shared.mkdir(mode=0o775)
            shared.chmod(0o2775)
            before_directory = shared.stat()
            destination = shared / "nested" / "state.json"

            state_files.secure_atomic_write_json(destination, {"ok": True})

            after_directory = shared.stat()
            nested = destination.parent.stat()
            self.assertEqual(
                stat.S_IMODE(after_directory.st_mode),
                stat.S_IMODE(before_directory.st_mode),
            )
            self.assertEqual(
                (after_directory.st_uid, after_directory.st_gid),
                (before_directory.st_uid, before_directory.st_gid),
            )
            self.assertEqual(
                (nested.st_uid, nested.st_gid), (root.stat().st_uid, root.stat().st_gid)
            )
            self.assertEqual(stat.S_IMODE(nested.st_mode), 0o2770)
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
            self.assertEqual(json.loads(destination.read_text()), {"ok": True})

    def test_file_and_directory_are_fsynced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "state.json"
            real_fsync = os.fsync
            fsync = Mock(side_effect=real_fsync)
            with patch.object(state_files.os, "fsync", fsync):
                state_files.secure_atomic_write_text(destination, "durable")
            self.assertGreaterEqual(fsync.call_count, 2)

    def test_failed_created_directory_initialization_closes_child_fd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "new" / "state.json"
            before_fds = len(list(Path("/proc/self/fd").iterdir()))
            with (
                patch.object(
                    state_files.os,
                    "fchmod",
                    side_effect=OSError("simulated directory mode failure"),
                ),
                self.assertRaisesRegex(OSError, "simulated directory mode failure"),
            ):
                state_files.secure_atomic_write_text(destination, "never published")

            self.assertFalse(destination.exists())
            self.assertEqual(len(list(Path("/proc/self/fd").iterdir())), before_fds)

    def test_substituted_staging_payload_is_never_published(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "state.json"
            real_stat = os.stat

            def mismatched_payload(path: object, *args: object, **kwargs: object):
                result = real_stat(path, *args, **kwargs)
                if path == "payload" and kwargs.get("follow_symlinks") is False:
                    values = list(result)
                    values[1] += 1  # st_ino
                    return os.stat_result(values)
                return result

            with (
                patch.object(state_files.os, "stat", side_effect=mismatched_payload),
                self.assertRaisesRegex(
                    state_files.UnsafeStatePathError, "staging file was substituted"
                ),
            ):
                state_files.secure_atomic_write_text(destination, "untrusted")

            self.assertFalse(destination.exists())
            self.assertEqual(list(destination.parent.glob("*.stage")), [])

    def test_exclusive_create_failure_closes_fd_and_removes_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "capture.csv"
            before_fds = len(list(Path("/proc/self/fd").iterdir()))
            with (
                patch.object(
                    state_files.os,
                    "fsync",
                    side_effect=OSError("simulated directory fsync failure"),
                ),
                self.assertRaisesRegex(OSError, "simulated directory fsync failure"),
            ):
                state_files.secure_open_new_text(destination)

            self.assertFalse(destination.exists())
            self.assertEqual(len(list(Path("/proc/self/fd").iterdir())), before_fds)

    def test_recursive_chown_stays_on_pinned_tree_after_ancestor_swap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "parent"
            tree = parent / "dataset"
            tree.mkdir(parents=True)
            (tree / "data").write_text("dataset")
            outside = root / "outside"
            outside.mkdir()
            victim = outside / "data"
            victim.write_text("outside")
            victim_before = victim.stat()
            detached = root / "detached-parent"
            real_open_directory = state_files._open_directory  # noqa: SLF001

            def open_then_swap(path: str | Path):
                target, descriptor = real_open_directory(path)
                parent.rename(detached)
                parent.symlink_to(outside, target_is_directory=True)
                return target, descriptor

            with patch.object(
                state_files, "_open_directory", side_effect=open_then_swap
            ):
                state_files.secure_chown_tree(
                    tree,
                    os.geteuid(),
                    os.getegid(),
                )

            self.assertEqual((detached / "dataset" / "data").read_text(), "dataset")
            self.assertEqual(victim.read_text(), "outside")
            victim_after = victim.stat()
            self.assertEqual(
                (victim_after.st_uid, victim_after.st_gid),
                (victim_before.st_uid, victim_before.st_gid),
            )

    def test_dataset_tree_normalizes_to_group_read_only_modes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            nested = root / "meta"
            nested.mkdir(parents=True)
            payload = nested / "info.json"
            payload.write_text("{}")
            root.chmod(0o777)
            nested.chmod(0o777)
            payload.chmod(0o600)

            state_files.secure_chown_tree(
                root,
                os.geteuid(),
                os.getegid(),
                directory_mode=0o2750,
                file_mode=0o640,
            )

            self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o2750)
            self.assertEqual(stat.S_IMODE(nested.stat().st_mode), 0o2750)
            self.assertEqual(stat.S_IMODE(payload.stat().st_mode), 0o640)

    def test_secure_read_rejects_final_symlink_and_hard_link(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            victim = root / "victim"
            victim.write_text("secret")
            symlink = root / "symlink"
            hard_link = root / "hard-link"
            symlink.symlink_to(victim)
            os.link(victim, hard_link)

            with self.assertRaises(OSError):
                state_files.secure_read_text(symlink)
            with self.assertRaisesRegex(
                state_files.UnsafeStatePathError, "unsafe state file"
            ):
                state_files.secure_read_text(hard_link)

    def test_privileged_path_allowlist_rejects_escape_and_existing_symlink(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "datasets"
            root.mkdir()
            self.assertEqual(
                state_files.require_path_beneath(
                    root / "owner" / "dataset", root, label="dataset"
                ),
                root / "owner" / "dataset",
            )
            with self.assertRaisesRegex(OSError, "must stay below"):
                state_files.require_path_beneath(
                    root.parent / "escape", root, label="dataset"
                )
            outside = root.parent / "outside"
            outside.mkdir()
            (root / "linked").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(OSError, "contains a symlink"):
                state_files.require_path_beneath(
                    root / "linked" / "dataset", root, label="dataset"
                )


class StateWriterIntegrationTest(unittest.TestCase):
    def test_root_serve_needs_no_operator_identity(self) -> None:
        # The installed systemd unit runs ``axol serve`` as root with neither
        # SUDO_USER nor an operator flag; startup must not depend on either.
        parser = argparse.ArgumentParser()
        serve.add_parser(parser.add_subparsers(dest="command", required=True))
        with self.assertRaises(SystemExit):
            parser.parse_args(["serve", "--operator", "robot-op"])
        for name in (
            "configure_root_service_dataset",
            "validated_service_dataset_root",
            "confine_service_dataset_path",
            "require_service_dataset_configuration",
            "service_dataset_path_for_repo_id",
            "HOSTED_DATASET_ROOT",
        ):
            self.assertFalse(hasattr(state_files, name), name)

    def test_hosted_dataset_operations_keep_the_configured_root(self) -> None:
        # Panel runs record under ``recording.root`` (default: HF_LEROBOT_HOME,
        # the operator's ~/.cache/huggingface/lerobot): the command's ``root``
        # is the dataset's own folder there, as ``$HF_LEROBOT_HOME/<repo_id>``
        # is when the setting is unset.
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            store.update(values={"recording.root": "/home/operator/datasets"})
            with patch.object(
                state_files, "privileged_service_active", return_value=True
            ):
                for operation in (
                    "collect-data",
                    "collect-dagger",
                    "run-policy",
                    "replay-dataset",
                ):
                    with self.subTest(operation=operation):
                        merged = store.merged_args(
                            operation, {"repo_id": "owner/dataset"}
                        )
                        self.assertEqual(
                            merged["root"], "/home/operator/datasets/owner/dataset"
                        )

    def test_root_recorded_dataset_is_handed_back_to_the_operator(self) -> None:
        from almond_axol.recording import ownership

        dataset_root = Path("/home/operator/.cache/huggingface/lerobot/org/ds")
        owners = {
            dataset_root.parent: 0,  # HuggingFace "<org>/" created by LeRobot
            dataset_root.parents[1]: 1000,  # the operator's lerobot home
        }

        def fake_stat(path: Path) -> SimpleNamespace:
            return SimpleNamespace(st_uid=owners.get(path, 0), st_gid=1000)

        with (
            patch.object(ownership.os, "geteuid", return_value=0),
            patch.object(ownership, "secure_directory_stat", side_effect=fake_stat),
            patch.object(ownership, "secure_chown_tree") as chown_tree,
            patch.object(ownership, "secure_chown_directory") as chown_dir,
        ):
            ownership.restore_dataset_ownership(dataset_root)

        chown_tree.assert_called_once_with(dataset_root, 1000, 1000)
        self.assertEqual(
            chown_dir.call_args_list, [call(dataset_root.parent, 1000, 1000)]
        )

    def test_hosted_zed_cable_output_is_rejected_before_camera_access(self) -> None:
        with (
            patch.object(state_files, "privileged_service_active", return_value=True),
            patch.object(cable, "restart_zed_daemon") as restart,
            self.assertRaisesRegex(cable.CableTestError, "--output is disabled"),
        ):
            cable.run("/etc/cron.d/axol.png")

        restart.assert_not_called()

    def test_settings_store_refuses_preplanted_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            victim = root / "victim.json"
            victim.write_text('{"keep": true}')
            settings = root / "settings.json"
            settings.symlink_to(victim)
            store = SettingsStore(settings)

            with self.assertRaises(state_files.UnsafeStatePathError):
                store.update(values={})

            self.assertEqual(victim.read_text(), '{"keep": true}')
            self.assertTrue(settings.is_symlink())

    def test_cert_generation_stages_before_rejecting_state_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            victim = root / "victim"
            victim.write_text("keep")
            cert = root / "cert.pem"
            key = root / "key.pem"
            cert.symlink_to(victim)

            def fake_openssl(command: list[str], **_kwargs: object) -> Mock:
                Path(command[command.index("-out") + 1]).write_bytes(b"certificate")
                Path(command[command.index("-keyout") + 1]).write_bytes(b"private-key")
                return Mock(returncode=0)

            with (
                patch.object(certs.subprocess, "run", side_effect=fake_openssl),
                self.assertRaises(state_files.UnsafeStatePathError),
            ):
                certs.create_self_signed_cert(str(cert), str(key))

            self.assertEqual(victim.read_text(), "keep")
            self.assertFalse(key.exists())

    def test_root_tls_snapshot_rejects_symlinks_before_uvicorn_can_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            victim = root / "operator-target"
            victim.write_text("not a certificate")
            cert = root / "cert.pem"
            key = root / "key.pem"
            cert.symlink_to(victim)
            key.write_text("private key")

            with (
                patch.object(certs, "privileged_service_active", return_value=True),
                self.assertRaises(OSError),
            ):
                certs.prepare_tls_files(str(cert), str(key))

            self.assertTrue(cert.is_symlink())
            self.assertEqual(victim.read_text(), "not a certificate")

    def test_root_tls_snapshot_pins_bytes_until_server_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cert = root / "cert.pem"
            key = root / "key.pem"
            cert.write_bytes(b"original certificate")
            key.write_bytes(b"original private key")

            with patch.object(certs, "privileged_service_active", return_value=True):
                prepared = certs.prepare_tls_files(str(cert), str(key))
            prepared_cert = Path(prepared.certfile)
            prepared_key = Path(prepared.keyfile)
            self.assertNotEqual(prepared_cert, cert)
            self.assertNotEqual(prepared_key, key)
            self.assertEqual(prepared_cert.read_bytes(), b"original certificate")
            self.assertEqual(prepared_key.read_bytes(), b"original private key")
            self.assertEqual(prepared_key.stat().st_mode & 0o777, 0o600)

            cert.write_bytes(b"replacement certificate")
            key.write_bytes(b"replacement private key")
            self.assertEqual(prepared_cert.read_bytes(), b"original certificate")
            self.assertEqual(prepared_key.read_bytes(), b"original private key")

            snapshot_directory = prepared_cert.parent
            prepared.close()
            self.assertFalse(snapshot_directory.exists())

    def test_direct_caller_retains_custom_certificate_symlink_compatibility(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_cert = root / "archive-cert.pem"
            real_key = root / "archive-key.pem"
            real_cert.write_text("certificate")
            real_key.write_text("private key")
            cert = root / "cert.pem"
            key = root / "key.pem"
            cert.symlink_to(real_cert)
            key.symlink_to(real_key)

            with (
                patch.object(certs, "privileged_service_active", return_value=False),
                patch.object(certs.os, "geteuid", return_value=0),
            ):
                prepared = certs.prepare_tls_files(str(cert), str(key))

            self.assertEqual(prepared.certfile, str(cert))
            self.assertEqual(prepared.keyfile, str(key))
            prepared.close()

    def test_direct_root_vr_snapshots_the_shared_default_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cert = Path(directory) / "cert.pem"
            key = Path(directory) / "key.pem"
            cert.write_text("certificate")
            key.write_text("private key")

            with (
                patch.object(certs, "CERTFILE", str(cert)),
                patch.object(certs, "KEYFILE", str(key)),
                patch.object(certs, "privileged_service_active", return_value=False),
                patch.object(certs.os, "geteuid", return_value=0),
            ):
                prepared = certs.prepare_tls_files(str(cert), str(key))

            self.assertNotEqual(prepared.certfile, str(cert))
            self.assertNotEqual(prepared.keyfile, str(key))
            prepared.close()

    def test_diagnostics_clear_never_unlinks_forged_external_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            victim = root / "external.csv"
            victim.write_text("keep")
            run_id = "012345abcdef"
            (runs / f"{run_id}.meta.json").write_text(
                json.dumps({"telemetryCsv": str(victim)})
            )
            (runs / f"{run_id}.data.json").write_text("{}")
            store = DiagnosticsRunStore(TelemetryHub(), runs)

            self.assertEqual(store.clear(), 1)

            self.assertEqual(victim.read_text(), "keep")
            self.assertEqual(list(runs.iterdir()), [])

    def test_diagnostics_load_rejects_path_shaped_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = DiagnosticsRunStore(TelemetryHub(), Path(directory))
            self.assertIsNone(store.load("../../etc/passwd"))


if __name__ == "__main__":
    unittest.main()
