"""``axol web.install``: build the web UI for git (main channel) installs."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from almond_axol.cli import provision, web_install

COMMIT = "5344412bf67b7b9ad77b357645aa8fbdc34d047a"
GIT_URL = {
    "url": "https://github.com/almond-bot/axol",
    "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": "main"},
}


class _FakeDist:
    def __init__(self, direct_url: dict | None) -> None:
        self._direct_url = direct_url

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return None if self._direct_url is None else json.dumps(self._direct_url)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        serve_dir = self.tmp / "pkg" / "serve"
        serve_dir.mkdir(parents=True)
        for name, value in (
            ("_UI_DIR", serve_dir / "ui"),
            ("_STAMP", serve_dir / ".ui-commit"),
            ("_SRC_CACHE", self.tmp / "web-src"),
            ("_NODE_ROOT", self.tmp / "node"),
        ):
            p = patch.object(web_install, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(web_install, "_dev_checkout", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def _dist(self, direct_url: dict | None):
        return patch.object(
            web_install, "distribution", return_value=_FakeDist(direct_url)
        )

    def _built_dist(self, marker: str) -> Path:
        dist = self.tmp / f"dist-{marker}"
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text(marker)
        return dist

    def _run(self) -> str:
        out = io.StringIO()
        with redirect_stdout(out):
            web_install.run()
        return out.getvalue()


class OriginTest(_Base):
    def test_git_install_returns_url_and_commit(self) -> None:
        with self._dist(GIT_URL):
            self.assertEqual(
                web_install._install_origin(),
                ("https://github.com/almond-bot/axol", COMMIT),
            )

    def test_git_prefix_is_stripped(self) -> None:
        data = {"url": "git+https://example.com/axol", "vcs_info": {"commit_id": "abc"}}
        with self._dist(data):
            self.assertEqual(
                web_install._install_origin(), ("https://example.com/axol", "abc")
            )

    def test_index_install(self) -> None:
        with self._dist(None):
            self.assertEqual(web_install._install_origin(), web_install._INDEX)

    def test_directory_install_has_nothing_to_build(self) -> None:
        data = {"url": "file:///home/me/axol", "dir_info": {}}
        with self._dist(data):
            self.assertEqual(web_install._install_origin(), web_install._OTHER)


class RunTest(_Base):
    def test_release_install_never_builds(self) -> None:
        with (
            self._dist(None),
            patch.object(web_install, "_ensure_node") as node,
            patch.object(web_install, "_fetch_sources") as fetch,
        ):
            out = self._run()
        node.assert_not_called()
        fetch.assert_not_called()
        self.assertIn("axol.almond.bot", out)

    def test_dev_checkout_never_builds(self) -> None:
        with (
            patch.object(web_install, "_dev_checkout", return_value=True),
            self._dist(GIT_URL),
            patch.object(web_install, "_ensure_node") as node,
        ):
            self._run()
        node.assert_not_called()

    def test_git_install_builds_and_stamps(self) -> None:
        web = self.tmp / "web"
        dist = self._built_dist("new")
        with (
            self._dist(GIT_URL),
            patch.object(web_install, "_ensure_node", return_value=self.tmp / "bin"),
            patch.object(web_install, "_fetch_sources", return_value=web) as fetch,
            patch.object(web_install, "_build", return_value=dist) as build,
        ):
            self._run()
        fetch.assert_called_once_with("https://github.com/almond-bot/axol", COMMIT)
        build.assert_called_once_with(web, self.tmp / "bin", COMMIT)
        self.assertEqual((web_install._UI_DIR / "index.html").read_text(), "new")
        self.assertEqual(web_install._STAMP.read_text().strip(), COMMIT)

    def test_same_commit_is_a_no_op(self) -> None:
        shutil.copytree(self._built_dist("old"), web_install._UI_DIR)
        web_install._STAMP.write_text(COMMIT + "\n")
        with (
            self._dist(GIT_URL),
            patch.object(web_install, "_ensure_node") as node,
        ):
            out = self._run()
        node.assert_not_called()
        self.assertIn("already built", out)

    def test_new_commit_replaces_the_bundle(self) -> None:
        old = self._built_dist("old")
        (old / "assets" / "stale.js").write_text("")
        shutil.copytree(old, web_install._UI_DIR)
        web_install._STAMP.write_text("0" * 40 + "\n")
        with (
            self._dist(GIT_URL),
            patch.object(web_install, "_ensure_node", return_value=self.tmp),
            patch.object(web_install, "_fetch_sources", return_value=self.tmp),
            patch.object(web_install, "_build", return_value=self._built_dist("new")),
        ):
            self._run()
        self.assertEqual((web_install._UI_DIR / "index.html").read_text(), "new")
        self.assertFalse((web_install._UI_DIR / "assets" / "stale.js").exists())
        self.assertFalse((web_install._UI_DIR.parent / "ui.old").exists())
        self.assertEqual(web_install._STAMP.read_text().strip(), COMMIT)

    def test_reinstall_without_bundle_rebuilds(self) -> None:
        # A reinstall at the same commit leaves no bundle; a stale stamp alone
        # must not count as built.
        web_install._STAMP.write_text(COMMIT + "\n")
        with (
            self._dist(GIT_URL),
            patch.object(web_install, "_ensure_node", return_value=self.tmp),
            patch.object(web_install, "_fetch_sources", return_value=self.tmp),
            patch.object(
                web_install, "_build", return_value=self._built_dist("new")
            ) as build,
        ):
            self._run()
        build.assert_called_once()

    def test_unwritable_package_fails_before_building(self) -> None:
        with (
            self._dist(GIT_URL),
            patch.object(web_install.os, "access", return_value=False),
            patch.object(web_install, "_ensure_node") as node,
            self.assertRaisesRegex(RuntimeError, "sudo axol web.install"),
        ):
            self._run()
        node.assert_not_called()


class BuildEnvTest(_Base):
    def test_build_bakes_the_installed_commit(self) -> None:
        web = self.tmp / "web"
        (web / "app" / "dist").mkdir(parents=True)
        (web / "app" / "dist" / "index.html").write_text("")
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))

        with patch.object(web_install.subprocess, "run", side_effect=fake_run):
            dist = web_install._build(web, Path("/opt/node/bin"), COMMIT)
        self.assertEqual(dist, web / "app" / "dist")
        self.assertEqual(
            [c[0] for c in calls],
            [
                ["/opt/node/bin/npm", "ci", "--no-progress"],
                ["/opt/node/bin/npm", "run", "build"],
            ],
        )
        for _, kwargs in calls:
            self.assertEqual(kwargs["cwd"], web)
            self.assertEqual(kwargs["env"]["AXOL_BUILD_COMMIT"], COMMIT)
            self.assertTrue(kwargs["env"]["PATH"].startswith("/opt/node/bin"))

    def test_vite_reads_the_commit_override(self) -> None:
        vite = Path(__file__).resolve().parents[1] / "web" / "app" / "vite.config.ts"
        self.assertIn("process.env.AXOL_BUILD_COMMIT", vite.read_text())


class NodeTest(_Base):
    def _tarball(self, arch: str) -> bytes:
        name = f"node-v{web_install._NODE_VERSION}-linux-{arch}"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:xz") as tar:
            data = b"#!/bin/sh\necho v24.0.0\n"
            info = tarfile.TarInfo(f"{name}/bin/node")
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    def _urlopen(self, payload: bytes):
        # BytesIO is its own context manager, like the urlopen response.
        return patch.object(
            web_install.urllib.request, "urlopen", return_value=io.BytesIO(payload)
        )

    def test_download_verifies_checksum(self) -> None:
        payload = self._tarball("arm64")
        dest = self.tmp / "node" / "home"
        with (
            self._urlopen(payload),
            patch.dict(web_install._NODE_SHA256, {"arm64": "0" * 64}),
            self.assertRaisesRegex(RuntimeError, "checksum"),
        ):
            web_install._download_node("arm64", dest)
        self.assertFalse(dest.exists())

    def test_download_unpacks_a_verified_tarball(self) -> None:
        payload = self._tarball("x64")
        dest = self.tmp / "node" / "home"
        with (
            self._urlopen(payload),
            patch.dict(
                web_install._NODE_SHA256, {"x64": hashlib.sha256(payload).hexdigest()}
            ),
            redirect_stdout(io.StringIO()),
        ):
            web_install._download_node("x64", dest)
        self.assertTrue((dest / "bin" / "node").is_file())

    def test_pinned_hashes_cover_both_linux_arches(self) -> None:
        self.assertEqual(set(web_install._NODE_SHA256), {"arm64", "x64"})
        for digest in web_install._NODE_SHA256.values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_old_path_node_is_refused_off_linux(self) -> None:
        with (
            patch.object(web_install.sys, "platform", "darwin"),
            patch.object(web_install.shutil, "which", return_value="/usr/bin/node"),
            patch.object(web_install, "_node_major", return_value=18),
            self.assertRaisesRegex(RuntimeError, "Node.js 22"),
        ):
            web_install._ensure_node()


class ProvisionTest(unittest.TestCase):
    def test_provision_runs_web_install_as_an_optional_step(self) -> None:
        source = inspect.getsource(provision._run_locked)
        self.assertIn("web_install.run", source)
        self.assertNotIn("web.install", " ".join(provision.REQUIRED_STEPS))


if __name__ == "__main__":
    unittest.main()
