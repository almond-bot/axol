"""The agent's saved state and helpers: store, skills, memory, code runner,
color finder, plugins and sim worlds."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from almond_axol.agent import (
    builtin,
    code,
    memory,
    perception,
    plugins,
    skills,
    store,
    worlds,
)
from almond_axol.agent.robot import CameraFrame, Stopped
from almond_axol.agent.tools import ToolContext, ToolRegistry


class _AlmondHomeCase(unittest.TestCase):
    """Point ``ALMOND_HOME`` at a fresh directory for each test."""

    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.environ.get("ALMOND_HOME")
        os.environ["ALMOND_HOME"] = tmp.name
        self.home = Path(tmp.name)

        def restore() -> None:
            if old is None:
                os.environ.pop("ALMOND_HOME", None)
            else:
                os.environ["ALMOND_HOME"] = old

        self.addCleanup(restore)


class FakeRobot:
    """The little of a Robot that the code runner and skills touch."""

    mode = "sim"

    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.moves: list[Any] = []

    def move(self, value: Any) -> Any:
        if self.cancel.is_set():
            raise Stopped()
        self.moves.append(value)
        return value

    def sleep(self, seconds: float) -> None:
        if self.cancel.wait(seconds):
            raise Stopped()


SKILL = '''"""Say hello.

Args:
    who: who to greet.
"""


def run(robot, who="world"):
    return f"hello {who}"
'''


# -- store ----------------------------------------------------------------------------


class StoreTest(_AlmondHomeCase):
    def test_check_name(self) -> None:
        for good in ("a", "pick_block", "World-2", "a" + "b" * 63):
            self.assertEqual(store.check_name(good), good)
        for bad in (
            "",
            "1abc",
            "_x",
            "-x",
            "a/b",
            "../etc",
            "a.b",
            "a b",
            "a" * 65,
            None,
            3,
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(store.StoreError, "Invalid skill name"),
            ):
                store.check_name(bad, "skill name")

    def test_files_live_below_almond_home(self) -> None:
        path = store.write_text("skills", "one", ".py", "x = 1\n")
        self.assertEqual(path, self.home / "agent" / "skills" / "one.py")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.home / "agent").stat().st_mode), 0o700)
        self.assertEqual(store.read_text("skills", "one", ".py"), "x = 1\n")

        store.write_json("worlds", "room", {"a": [1, 2]})
        self.assertEqual(store.read_json("worlds", "room"), {"a": [1, 2]})
        (self.home / "agent" / "worlds" / "broken.json").write_text("{nope")
        with self.assertRaisesRegex(store.StoreError, "not valid JSON"):
            store.read_json("worlds", "broken")

    def test_names_cannot_leave_the_folder(self) -> None:
        for name in ("../escape", "/etc/passwd", "a/b"):
            with self.subTest(name=name):
                with self.assertRaises(store.StoreError):
                    store.write_text("skills", name, ".py", "x")
                with self.assertRaises(store.StoreError):
                    store.read_text("skills", name, ".py")
                with self.assertRaises(store.StoreError):
                    store.delete("skills", name, ".py")
        self.assertFalse((self.home / "escape.py").exists())

    def test_list_and_delete(self) -> None:
        self.assertEqual(store.list_names("skills", ".py"), [])
        for name in ("b", "a"):
            store.write_text("skills", name, ".py", "")
        folder = self.home / "agent" / "skills"
        (folder / "notes.txt").write_text("")
        (folder / "9bad.py").write_text("")
        self.assertEqual(store.list_names("skills", ".py"), ["a", "b"])
        self.assertTrue(store.delete("skills", "a", ".py"))
        self.assertFalse(store.delete("skills", "a", ".py"))
        self.assertEqual(store.list_names("skills", ".py"), ["b"])
        with self.assertRaisesRegex(store.StoreError, "No saved skill named 'a'"):
            store.read_text("skills", "a", ".py")


# -- skills ---------------------------------------------------------------------------


class SkillsTest(_AlmondHomeCase):
    STARTER = "pick_and_place_color"

    def test_check_skill_code(self) -> None:
        self.assertEqual(skills.check_skill_code(SKILL), "Say hello.")
        cases = {
            "no run": ('"""Doc."""\n\ndef go(robot):\n    pass\n', "must define run"),
            "nested run only": (
                '"""Doc."""\n\nclass A:\n    def run(robot):\n        pass\n',
                "must define run",
            ),
            "first param": (
                '"""Doc."""\n\ndef run(arm, robot):\n    pass\n',
                "first parameter must be robot",
            ),
            "no params": (
                '"""Doc."""\n\ndef run():\n    pass\n',
                "first parameter must be robot",
            ),
            "no docstring": ("def run(robot):\n    pass\n", "docstring"),
            "syntax error": (
                '"""Doc."""\n\ndef run(robot:\n',
                r"SyntaxError: .* \(line 3\)",
            ),
        }
        for label, (source, message) in cases.items():
            with (
                self.subTest(label),
                self.assertRaisesRegex(skills.SkillError, message),
            ):
                skills.check_skill_code(source)

    def test_save_read_list_delete(self) -> None:
        result = skills.save_skill("greet", SKILL.rstrip("\n"), session="s1")
        self.assertEqual(
            result, {"name": "greet", "summary": "Say hello.", "replaced": False}
        )
        self.assertEqual(skills.read_skill("greet"), SKILL)  # a newline is added
        listed = {s["name"]: s for s in skills.list_skills()}
        self.assertEqual(listed["greet"]["summary"], "Say hello.")
        self.assertFalse(listed["greet"]["builtin"])
        self.assertEqual(listed["greet"]["session"], "s1")
        self.assertTrue(skills.save_skill("greet", SKILL)["replaced"])

        with self.assertRaisesRegex(skills.SkillError, "letters, digits and _"):
            skills.save_skill("greet-me", SKILL)
        with self.assertRaises(store.StoreError):
            skills.save_skill("../greet", SKILL)
        with self.assertRaises(skills.SkillError):
            skills.save_skill("bad", "def run(robot):\n    pass\n")
        self.assertNotIn("bad", [s["name"] for s in skills.list_skills()])

        self.assertTrue(skills.delete_skill("greet"))
        self.assertFalse(skills.delete_skill("greet"))
        self.assertFalse((self.home / "agent" / "skills" / "greet.json").exists())
        with self.assertRaisesRegex(store.StoreError, "No skill named 'greet'"):
            skills.read_skill("greet")

    def test_starter_skills(self) -> None:
        listed = {s["name"]: s for s in skills.list_skills()}
        self.assertIn(self.STARTER, listed)
        self.assertTrue(listed[self.STARTER]["builtin"])
        self.assertFalse(listed[self.STARTER]["summary"].startswith("(invalid"))
        starter_code = skills.read_skill(self.STARTER)
        self.assertEqual(
            skills.check_skill_code(starter_code),
            "Pick up an item of one color and put it on an item of another color.",
        )
        for path in skills.STARTER_DIR.glob("*.py"):
            with self.subTest(starter=path.stem):
                skills.check_skill_code(path.read_text())

        # A saved copy overrides the starter.
        self.assertTrue(skills.save_skill(self.STARTER, SKILL)["replaced"])
        listed = {s["name"]: s for s in skills.list_skills()}
        self.assertFalse(listed[self.STARTER]["builtin"])
        self.assertEqual(listed[self.STARTER]["summary"], "Say hello.")
        self.assertEqual(skills.read_skill(self.STARTER), SKILL)

        # Deleting the copy brings the starter back; the starter itself stays.
        self.assertTrue(skills.delete_skill(self.STARTER))
        listed = {s["name"]: s for s in skills.list_skills()}
        self.assertTrue(listed[self.STARTER]["builtin"])
        self.assertEqual(skills.read_skill(self.STARTER), starter_code)
        with self.assertRaisesRegex(skills.SkillError, "starter skill"):
            skills.delete_skill(self.STARTER)

    def test_record_run_counts(self) -> None:
        skills.save_skill("greet", SKILL)
        skills.record_run("greet", "sim", True, "ok")
        skills.record_run("greet", "sim", False, "x" * 500)
        skills.record_run("greet", "robot", True, "ok")
        meta = store.read_json("skills", "greet")
        self.assertEqual(meta["runs"], {"sim": 2, "robot": 1})
        self.assertEqual(meta["worked"], {"sim": 1, "robot": 1})
        self.assertEqual(meta["lastRun"]["mode"], "robot")
        self.assertTrue(meta["lastRun"]["ok"])

        skills.record_run("greet", "sim", False, "x" * 500)
        meta = store.read_json("skills", "greet")
        self.assertEqual(len(meta["lastRun"]["summary"]), 300)
        self.assertEqual(meta["runs"]["sim"], 3)
        self.assertEqual(meta["worked"]["sim"], 1)

        # Saving the skill again clears the last run but keeps the counts.
        skills.save_skill("greet", SKILL)
        meta = store.read_json("skills", "greet")
        self.assertNotIn("lastRun", meta)
        self.assertEqual(meta["runs"], {"sim": 3, "robot": 1})

    def test_record_run_replaces_an_old_timestamp(self) -> None:
        skills.save_skill("greet", SKILL)
        meta = store.read_json("skills", "greet")
        meta["runs"] = {"sim": 4}
        meta["worked"] = {"sim": time.time(), "robot": 2}
        store.write_json("skills", "greet", meta)
        skills.record_run("greet", "sim", True, "ok")
        meta = store.read_json("skills", "greet")
        self.assertEqual(meta["runs"]["sim"], 5)
        self.assertEqual(meta["worked"]["sim"], 1)
        self.assertIsInstance(meta["worked"]["sim"], int)
        self.assertEqual(meta["worked"]["robot"], 2)

    def test_skill_tools_with_a_robot(self) -> None:
        reg = ToolRegistry()
        builtin.register(reg)
        robot = FakeRobot()
        ctx = ToolContext(robot=robot, mode="sim", session_id="s1")
        helper = '"""Times ten."""\n\ndef run(robot, k=1):\n    robot.move(k)\n    return k * 10\n'
        outer = '"""Calls helper."""\n\ndef run(robot, n=1):\n    print("n is", n)\n    return skills.helper(k=n) + 1\n'
        failing = (
            '"""Fails."""\n\ndef run(robot):\n    raise RuntimeError("dropped it")\n'
        )
        for name, source in (
            ("helper", helper),
            ("outer", outer),
            ("failing", failing),
        ):
            out = reg.run("skill_save", {"name": name, "code": source}, ctx)
            self.assertFalse(out.is_error, out.summary())

        out = reg.run("skill_run", {"name": "outer", "args": {"n": 2}}, ctx)
        self.assertFalse(out.is_error, out.summary())
        self.assertIn("n is 2", out.summary())
        self.assertIn("Result: 21", out.summary())
        self.assertEqual(robot.moves, [2])

        out = reg.run("skill_run", {"name": "failing"}, ctx)
        self.assertTrue(out.is_error)
        self.assertIn("RuntimeError: dropped it", out.summary())

        meta = {s["name"]: s for s in skills.list_skills()}
        self.assertEqual(
            (meta["outer"]["runs"], meta["outer"]["worked"]), ({"sim": 1}, {"sim": 1})
        )
        self.assertEqual(meta["failing"]["runs"], {"sim": 1})
        self.assertEqual(meta["failing"]["worked"].get("sim", 0), 0)
        self.assertFalse(meta["failing"]["lastRun"]["ok"])
        self.assertEqual(meta["outer"]["session"], "s1")

        self.assertEqual(
            reg.run("skill_read", {"name": "helper"}, ctx).summary(), helper
        )
        self.assertTrue(reg.run("skill_run", {"name": "missing"}, ctx).is_error)
        self.assertTrue(
            reg.run("skill_save", {"name": "x", "code": "pass"}, ctx).is_error
        )
        self.assertEqual(
            reg.run("skill_delete", {"name": "helper"}, ctx).summary(),
            "Deleted helper.",
        )
        self.assertTrue(reg.run("skill_delete", {"name": self.STARTER}, ctx).is_error)


# -- memory ---------------------------------------------------------------------------


class MemoryTest(_AlmondHomeCase):
    def run_memory(self, **command: Any) -> str:
        return memory.run_memory(command)

    def test_create_view_edit(self) -> None:
        self.assertEqual(
            self.run_memory(command="view"), "Directory /memories:\n(empty)"
        )
        self.assertEqual(
            self.run_memory(
                command="create",
                path="/memories/site/layout.md",
                file_text="one\ntwo\nthree\n",
            ),
            "Saved /memories/site/layout.md.",
        )
        self.assertTrue(
            (self.home / "agent" / "memory" / "site" / "layout.md").is_file()
        )
        (self.home / "agent" / "memory" / ".hidden").write_text("x")
        listing = self.run_memory(command="view", path="/memories")
        self.assertIn("/memories/site/", listing)
        self.assertIn("/memories/site/layout.md", listing)
        self.assertNotIn(".hidden", listing)

        self.assertEqual(
            self.run_memory(
                command="view", path="/memories/site/layout.md", view_range=[2, -1]
            ),
            "/memories/site/layout.md:\n     2\ttwo\n     3\tthree",
        )
        self.run_memory(
            command="str_replace",
            path="/memories/site/layout.md",
            old_str="two",
            new_str="TWO",
        )
        self.run_memory(
            command="insert",
            path="/memories/site/layout.md",
            insert_line=1,
            insert_text="one and a half",
        )
        self.assertEqual(
            memory.read_file("/memories/site/layout.md"),
            "one\none and a half\nTWO\nthree\n",
        )

        with self.assertRaisesRegex(memory.MemoryError_, "appears 0 times"):
            self.run_memory(
                command="str_replace",
                path="/memories/site/layout.md",
                old_str="four",
                new_str="",
            )
        self.run_memory(command="create", path="/memories/dup.md", file_text="a a")
        with self.assertRaisesRegex(memory.MemoryError_, "appears 2 times"):
            self.run_memory(
                command="str_replace", path="/memories/dup.md", old_str="a", new_str="b"
            )
        with self.assertRaisesRegex(memory.MemoryError_, "insert_line must be 0 to 4"):
            self.run_memory(
                command="insert",
                path="/memories/site/layout.md",
                insert_line=9,
                insert_text="x",
            )
        with self.assertRaisesRegex(memory.MemoryError_, "too long"):
            self.run_memory(
                command="create",
                path="/memories/big.md",
                file_text="x" * (memory.MAX_FILE_CHARS + 1),
            )

    def test_rename_delete_and_errors(self) -> None:
        self.run_memory(command="create", path="/memories/a.md", file_text="A")
        self.run_memory(command="create", path="/memories/b.md", file_text="B")
        with self.assertRaisesRegex(memory.MemoryError_, "already exists"):
            self.run_memory(
                command="rename", old_path="/memories/a.md", new_path="/memories/b.md"
            )
        self.assertEqual(
            self.run_memory(
                command="rename",
                old_path="/memories/a.md",
                new_path="/memories/old/a.md",
            ),
            "Renamed to /memories/old/a.md.",
        )
        self.assertEqual(
            [f["path"] for f in memory.list_files()],
            ["/memories/b.md", "/memories/old/a.md"],
        )
        self.assertEqual(
            self.run_memory(command="delete", path="/memories/old"),
            "Deleted /memories/old.",
        )
        memory.delete_file("/memories/b.md")
        self.assertEqual(memory.list_files(), [])

        with self.assertRaisesRegex(
            memory.MemoryError_, "/memories/gone.md does not exist"
        ):
            self.run_memory(command="view", path="/memories/gone.md")
        with self.assertRaisesRegex(memory.MemoryError_, "does not exist"):
            self.run_memory(command="delete", path="/memories/gone.md")
        with self.assertRaisesRegex(memory.MemoryError_, "can't be deleted"):
            self.run_memory(command="delete", path="/memories")
        with self.assertRaisesRegex(memory.MemoryError_, "can't be deleted"):
            self.run_memory(command="delete", path="/memories/sub/..")
        with self.assertRaisesRegex(memory.MemoryError_, "needs path"):
            self.run_memory(command="create", file_text="x")
        with self.assertRaisesRegex(
            memory.MemoryError_, "Unknown memory command 'format'"
        ):
            self.run_memory(command="format", path="/memories")

    def test_paths_stay_in_the_memory_folder(self) -> None:
        outside = self.home / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        root = memory.memory_root()
        (root / "link").symlink_to(outside, target_is_directory=True)
        cases = {
            "/memories/../outside/secret.txt": "leaves the memory directory",
            "/memories/a/../../x": "leaves the memory directory",
            "/memories/link/secret.txt": "leaves the memory directory",
            str(outside / "secret.txt"): "Paths start with /memories",
            "/etc/passwd": "Paths start with /memories",
            "memories/x": "Paths start with /memories",
            "/memoriesx/y": "Paths start with /memories",
        }
        for path, message in cases.items():
            with self.subTest(path=path):
                for command in (
                    {"command": "view", "path": path},
                    {"command": "create", "path": path, "file_text": "pwned"},
                    {"command": "delete", "path": path},
                ):
                    with self.assertRaisesRegex(memory.MemoryError_, message):
                        memory.run_memory(command)
        with self.assertRaises(memory.MemoryError_):
            memory.run_memory(
                {
                    "command": "rename",
                    "old_path": "/memories/x",
                    "new_path": "/memories/../y",
                }
            )
        self.assertEqual((outside / "secret.txt").read_text(), "secret")
        self.assertEqual(sorted(p.name for p in outside.iterdir()), ["secret.txt"])
        self.assertFalse((self.home / "agent" / "x").exists())


# -- code runner ------------------------------------------------------------------------


class CodeTest(_AlmondHomeCase):
    def test_value_prints_and_numpy(self) -> None:
        r = code.run_code("print('hi', 2)\nx = 3\nx * 2", None)
        self.assertTrue(r.ok)
        self.assertEqual((r.output, r.value, r.error), ("hi 2\n", 6, None))
        self.assertTrue(r.to_text().startswith("Output:\nhi 2\n\nResult: 6\n("))
        self.assertEqual(
            code.run_code("np.arange(3) * 1.5", None).value, [0.0, 1.5, 3.0]
        )
        self.assertEqual(code.run_code("np.float32(2.5)", None).value, 2.5)
        self.assertIsNone(code.run_code("x = 1", None).value)
        r = code.run_code("[robot, skills, math.pi > 3, top_down().shape]", None)
        self.assertEqual(r.value, [None, None, True, (4,)])

    def test_errors(self) -> None:
        r = code.run_code("def f():\n    raise ValueError('boom')\n\nf()", None)
        self.assertFalse(r.ok)
        self.assertTrue(r.error.endswith("ValueError: boom"))
        self.assertIn('File "<agent>", line 2, in f', r.error)
        self.assertNotIn(code.__file__, r.error)
        r = code.run_code("x = (", None)
        self.assertEqual(
            (r.ok, r.error), (False, "SyntaxError: '(' was never closed (line 1)")
        )

    def test_errors_drop_the_runner_frames_whole(self) -> None:
        # No trace of the runner's frames is left, not even the "~~~^^^"
        # marker line Python 3.11+ prints under a frame.
        r = code.run_code("raise ValueError('boom')", None)
        self.assertEqual(
            r.error,
            'Traceback (most recent call last):\n  File "<agent>", line 1, in <module>\nValueError: boom',
        )

    def test_timeout_and_cancel(self) -> None:
        # The time limit is at least 1 s; agent code can't catch the timeout.
        for source in (
            "while True:\n    pass",
            "while True:\n    try:\n        pass\n    except Exception:\n        pass",
        ):
            with self.subTest(source=source):
                started = time.monotonic()
                r = code.run_code(source, None, timeout=0.2)
                self.assertEqual((r.ok, r.error), (False, "Timed out after 1 s."))
                self.assertLess(time.monotonic() - started, 4.0)

        cancel = threading.Event()
        timer = threading.Timer(0.2, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        r = code.run_code("while True:\n    pass", None, cancel=cancel)
        self.assertEqual((r.ok, r.error), (False, "Stopped: Stopped by the operator."))

    def test_robot_stop_flag(self) -> None:
        robot = FakeRobot()
        r = code.run_code("robot.move(1)\nrobot.sleep(30)", robot, timeout=1.0)
        self.assertFalse(r.ok)
        self.assertEqual(robot.moves, [1])
        # The timeout stops the robot, then clears the flag for the next run.
        self.assertFalse(robot.cancel.is_set())
        self.assertEqual(code.run_code("robot.move(2)", robot).value, 2)

        cancel = threading.Event()
        cancel.set()
        robot.cancel.set()
        r = code.run_code("robot.move(3)", robot, cancel=cancel)
        self.assertEqual((r.ok, r.error), (False, "Stopped: Stopped by the operator."))
        # An operator stop leaves the robot's flag set.
        self.assertTrue(robot.cancel.is_set())

    def test_show_and_find_color(self) -> None:
        img = np.zeros((60, 80, 3), np.uint8)
        img[10:30, 10:40] = (220, 20, 20)
        frame = CameraFrame("head", img, (100.0, 100.0, 40.0, 30.0))
        r = code.run_code(
            "show(frame)\nshow(frame.rgb)\nfind_color(frame, 'red')[0]['box'], find_color(frame, rgb=[220, 20, 20])[0]['area']",
            None,
            extra={"frame": frame},
        )
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.value, ([10, 10, 40, 30], 600))
        self.assertEqual(len(r.images), 2)
        for image in r.images:
            self.assertEqual(image[:3], b"\xff\xd8\xff")
        r = code.run_code("find_color(frame, 'mauve')", None, extra={"frame": frame})
        self.assertFalse(r.ok)
        self.assertIn("Unknown color 'mauve'", r.error)

    def test_output_is_capped(self) -> None:
        r = code.run_code("for i in range(100000):\n    print('x' * 50)", None)
        self.assertTrue(r.output.endswith("\n... (output cut)"))
        self.assertLessEqual(len(r.output), code.MAX_OUTPUT_CHARS + 100)


# -- perception -------------------------------------------------------------------------


class FindColorTest(_AlmondHomeCase):
    def setUp(self) -> None:
        super().setUp()
        img = np.zeros((60, 80, 3), np.uint8)
        img[10:30, 10:40] = (220, 20, 20)  # red, 600 px
        img[40:50, 50:60] = (230, 25, 25)  # red, 100 px
        img[40:44, 5:9] = (220, 20, 20)  # red, 16 px: below min_area
        img[35:55, 65:75] = (30, 40, 220)  # blue, 200 px
        self.img = img

    def test_named_colors(self) -> None:
        frame = CameraFrame("head", self.img, (100.0, 100.0, 40.0, 30.0))
        red = perception.find_color(frame, "Red")
        self.assertEqual([b["area"] for b in red], [600, 100])
        self.assertEqual(
            red[0], {"pixel": [24.5, 19.5], "box": [10, 10, 40, 30], "area": 600}
        )
        self.assertEqual(len(perception.find_color(frame, "red", min_area=10)), 3)
        self.assertEqual(len(perception.find_color(frame, "red", max_blobs=1)), 1)
        self.assertEqual(
            [b["box"] for b in perception.find_color(frame, "blue")], [[65, 35, 75, 55]]
        )
        self.assertEqual(perception.find_color(frame, "green"), [])
        self.assertEqual(
            [b["area"] for b in perception.find_color(frame, rgb=(30, 40, 220))], [200]
        )
        with self.assertRaisesRegex(ValueError, "Unknown color"):
            perception.find_color(frame, "mauve")
        with self.assertRaisesRegex(ValueError, "Give a color name"):
            perception.find_color(frame)

    def test_depth_gives_a_torso_point(self) -> None:
        depth = np.full((60, 80), 2.0, np.float32)
        depth[10:20, 10:40] = np.nan  # half the blob has no depth
        T = np.eye(4)
        T[:3, 3] = (0.1, 0.0, 0.5)
        frame = CameraFrame(
            "head", self.img, (100.0, 100.0, 40.0, 30.0), depth=depth, T_torso_cam=T
        )
        blob = perception.find_color(frame, "red")[0]
        u, v = blob["pixel"]
        expected = [
            round((u - 40.0) / 100.0 * 2.0 + 0.1, 4),
            round((v - 30.0) / 100.0 * 2.0, 4),
            2.5,
        ]
        np.testing.assert_allclose(blob["pointTorso"], expected, atol=1e-4)
        self.assertAlmostEqual(blob["topZTorso"], 2.5, places=4)


# -- plugins ----------------------------------------------------------------------------

GOOD_PLUGIN = '''
from pydantic import BaseModel


class Args(BaseModel):
    n: int = 1


def register(api):
    @api.tool("good_double", group="sensors", effect="read")
    def good_double(ctx, args: Args):
        """Double a number."""
        return {"double": args.n * 2}

    api.camera("bench", lambda: "frame")
'''


class PluginsTest(_AlmondHomeCase):
    def setUp(self) -> None:
        super().setUp()
        self.folder = store.agent_dir("plugins")
        self.folder.mkdir(parents=True)
        self.addCleanup(plugins.PLUGIN_CAMERAS.clear)
        self.addCleanup(self._forget_modules)

    @staticmethod
    def _forget_modules() -> None:
        for name in [m for m in sys.modules if m.startswith("axol_agent_plugin_")]:
            del sys.modules[name]

    def write(self, name: str, source: str) -> None:
        (self.folder / f"{name}.py").write_text(source)

    def test_loads_a_plugin(self) -> None:
        self.write("a_good", GOOD_PLUGIN)
        self.write("_private", "raise RuntimeError('never imported')\n")
        reg = ToolRegistry()
        self.assertEqual(plugins.load_plugins(reg), [])
        tool = reg.get("good_double")
        self.assertEqual(
            (tool.source, tool.group, tool.effect), ("plugin:a_good", "sensors", "read")
        )
        out = reg.run("good_double", {"n": 4}, ToolContext(robot=None))
        self.assertEqual(out.data, {"double": 8})
        self.assertEqual(plugins.PLUGIN_CAMERAS["bench"](), "frame")

    def test_broken_register_is_reported(self) -> None:
        self.write("a_good", GOOD_PLUGIN)
        self.write(
            "b_raises", "def register(api):\n    raise RuntimeError('no sensor')\n"
        )
        self.write("c_empty", "X = 1\n")
        self.write(
            "d_clash",
            GOOD_PLUGIN.replace('api.camera("bench", lambda: "frame")', "pass"),
        )
        reg = ToolRegistry()
        with self.assertLogs("almond_axol.agent.plugins", "ERROR"):
            errors = plugins.load_plugins(reg)
        self.assertEqual(
            errors,
            [
                {"source": "plugin:b_raises", "error": "RuntimeError: no sensor"},
                {
                    "source": "plugin:c_empty",
                    "error": "It has no register(api) function.",
                },
                {
                    "source": "plugin:d_clash",
                    "error": "ValueError: tool 'good_double' from plugin:d_clash clashes with the one from plugin:a_good",
                },
            ],
        )
        self.assertEqual([t.name for t in reg.tools()], ["good_double"])

    def test_plugin_that_does_not_import_is_reported(self) -> None:
        self.write("b_broken", "import nonexistent_module_for_axol_tests\n")
        reg = ToolRegistry()
        with self.assertLogs("almond_axol.agent.plugins", "ERROR"):
            errors = plugins.load_plugins(reg)
        self.assertEqual(len(errors), 1)
        self.assertIn("ModuleNotFoundError", errors[0]["error"])

    def test_plugin_that_does_not_import_does_not_stop_the_others(self) -> None:
        # A file that fails to import is reported, and the others still load.
        self.write("a_good", GOOD_PLUGIN)
        self.write("b_broken", "import nonexistent_module_for_axol_tests\n")
        reg = ToolRegistry()
        with self.assertLogs("almond_axol.agent.plugins", "ERROR"):
            plugins.load_plugins(reg)
        self.assertIsNotNone(reg.get("good_double"))


# -- worlds -----------------------------------------------------------------------------


class WorldsTest(_AlmondHomeCase):
    def test_builtin_worlds(self) -> None:
        listed = worlds.list_worlds()
        self.assertEqual([w["name"] for w in listed], list(worlds.BUILTIN))
        self.assertTrue(all(w["source"] == "builtin" for w in listed))
        table = worlds.load_world("tabletop")
        names = {o.name for o in table.objects}
        self.assertTrue(
            {"table", "red_block", "green_box", "blue_can", "yellow_tray"} <= names
        )
        self.assertTrue(table.object("red_block").movable)
        self.assertFalse(table.object("table").movable)
        with self.assertRaisesRegex(
            store.StoreError, "built-in world and can't be deleted"
        ):
            worlds.delete_world("tabletop")
        with self.assertRaisesRegex(
            store.StoreError, "built-in world. Save it under another name"
        ):
            worlds.save_world(table)

    def test_save_load_delete(self) -> None:
        spec = worlds.load_world("tabletop")
        spec.add_object(
            worlds.ObjectSpec(
                name="cup",
                position=(0.5, 0.0, 0.73),
                size=(0.08, 0.08, 0.1),
                movable=True,
            )
        )
        self.assertEqual(worlds.save_world(spec, "my_room"), "my_room")
        saved = json.loads(
            (self.home / "agent" / "worlds" / "my_room.json").read_text()
        )
        self.assertEqual((saved["name"], saved["source"]), ("my_room", "custom"))

        loaded = worlds.load_world("my_room")
        self.assertEqual(loaded.object("cup").size, (0.08, 0.08, 0.1))
        self.assertEqual(len(loaded.objects), len(spec.objects))
        self.assertEqual(
            worlds.list_worlds()[-1],
            {"name": "my_room", "source": "custom", "description": spec.description},
        )
        self.assertEqual(
            worlds.load_world("tabletop").source, "builtin"
        )  # the input was not changed

        # A saved file named like a built-in never shadows it.
        store.write_json("worlds", "empty", {"description": "fake"})
        self.assertNotEqual(worlds.load_world("empty").description, "fake")
        self.assertEqual([w["name"] for w in worlds.list_worlds()].count("empty"), 1)

        (self.home / "agent" / "worlds" / "broken.json").write_text("{nope")
        self.assertIn(
            {"name": "broken", "source": "custom", "description": "(unreadable)"},
            worlds.list_worlds(),
        )

        self.assertTrue(worlds.delete_world("my_room"))
        self.assertFalse(worlds.delete_world("my_room"))
        with self.assertRaises(store.StoreError):
            worlds.load_world("my_room")
        with self.assertRaises(store.StoreError):
            worlds.save_world(spec, "../escape")

    def test_object_validation(self) -> None:
        spec = worlds.WorldSpec()
        spec.add_object(
            worlds.ObjectSpec(name="box", position=(0, 0, 0), size=(1, 1, 1))
        )
        with self.assertRaisesRegex(ValueError, "already in the world"):
            spec.add_object(
                worlds.ObjectSpec(name="box", position=(0, 0, 0), size=(1, 1, 1))
            )
        with self.assertRaisesRegex(ValueError, "between 0 and 20"):
            worlds.ObjectSpec(name="flat", position=(0, 0, 0), size=(1, 0, 1))
        with self.assertRaisesRegex(KeyError, "objects: box"):
            spec.object("ghost")
        self.assertEqual(spec.support_height(0.2, 0.2, below=2.0), 1.0)
        self.assertEqual(spec.support_height(0.2, 0.2, below=0.5), 0.0)
        self.assertEqual(spec.remove_object("box").name, "box")


if __name__ == "__main__":
    unittest.main()
