"""The agent's tool registry: declaration, schemas, approvals and running tools."""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import unittest
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from almond_axol.agent import builtin
from almond_axol.agent import tools as T
from almond_axol.agent.session import AgentSession


class _AlmondHomeCase(unittest.TestCase):
    """Point ``ALMOND_HOME`` at a fresh directory for each test."""

    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.environ.get("ALMOND_HOME")
        os.environ["ALMOND_HOME"] = tmp.name

        def restore() -> None:
            if old is None:
                os.environ.pop("ALMOND_HOME", None)
            else:
                os.environ["ALMOND_HOME"] = old

        self.addCleanup(restore)


class MoveArgs(BaseModel):
    arm: Literal["left", "right"] = Field(description="Which arm.")
    x: float = 0.0


class Inner(BaseModel):
    v: int


class NestedArgs(BaseModel):
    inner: Inner


class TitledArgs(BaseModel):
    title: str
    body: str = ""


def _registry() -> T.ToolRegistry:
    reg = T.ToolRegistry()

    @reg.tool("nudge", group="arms", effect="act")
    def nudge(ctx: T.ToolContext, args: MoveArgs) -> dict:
        """Nudge an arm forward."""
        return {"arm": args.arm, "x": args.x}

    @reg.tool("nested", group="sim", effect="read", modes=["sim"])
    def nested(ctx: T.ToolContext, args: NestedArgs) -> None:
        """A sim-only tool with a nested input."""
        return None

    return reg


class ToolDeclarationTest(_AlmondHomeCase):
    def test_decorator_builds_definition_from_docstring_and_model(self) -> None:
        reg = _registry()
        (defn,) = reg.definitions("robot")
        self.assertEqual(defn["name"], "nudge")
        self.assertEqual(defn["description"], "Nudge an arm forward.")
        schema = defn["input_schema"]
        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["required"], ["arm"])
        self.assertEqual(schema["properties"]["arm"]["enum"], ["left", "right"])
        self.assertEqual(schema["properties"]["arm"]["description"], "Which arm.")
        self.assertEqual(schema["properties"]["x"], {"default": 0.0, "type": "number"})
        self.assertIs(defn["eager_input_streaming"], True)

    def test_eager_input_streaming_can_be_left_out(self) -> None:
        reg = _registry()
        for defn in reg.definitions("sim", eager=False):
            self.assertNotIn("eager_input_streaming", defn)
        for defn in reg.definitions_all():
            self.assertIs(defn["eager_input_streaming"], True)

    def test_schema_inlines_refs_and_drops_titles(self) -> None:
        schema = T.json_schema(NestedArgs)
        self.assertNotIn("$defs", schema)
        self.assertEqual(
            schema,
            {
                "type": "object",
                "properties": {
                    "inner": {
                        "type": "object",
                        "properties": {"v": {"type": "integer"}},
                        "required": ["v"],
                    }
                },
                "required": ["inner"],
            },
        )
        no_args = T.json_schema(T.NoArgs)
        self.assertEqual((no_args["type"], no_args["properties"]), ("object", {}))
        self.assertIs(no_args["additionalProperties"], False)
        self.assertNotIn("title", no_args)

    def test_schema_keeps_a_field_named_title(self) -> None:
        # Schema titles are dropped, but a field called "title" stays.
        schema = T.json_schema(TitledArgs)
        self.assertIn("title", schema["properties"])

    def test_modes_filter_tools_in_registration_order(self) -> None:
        reg = _registry()
        self.assertEqual([t.name for t in reg.tools()], ["nudge", "nested"])
        self.assertEqual([t.name for t in reg.tools("sim")], ["nudge", "nested"])
        self.assertEqual([t.name for t in reg.tools("robot")], ["nudge"])
        self.assertEqual(
            [d["name"] for d in reg.definitions_all()], ["nudge", "nested"]
        )
        info = reg.get("nested").info()
        self.assertEqual(info["modes"], ["sim"])
        self.assertEqual(info["source"], "builtin")
        self.assertFalse(info["external"])

    def test_names_clash_and_remove(self) -> None:
        reg = _registry()
        with self.assertRaisesRegex(ValueError, "clashes"):

            @reg.tool("nudge", group="arms", effect="read", source="plugin:x")
            def again(ctx: T.ToolContext, args: MoveArgs) -> None:
                """Again."""

        reg.remove("nudge")
        self.assertIsNone(reg.get("nudge"))
        reg.remove("nudge")  # removing a missing tool is fine

    def test_tool_rejects_bad_declarations(self) -> None:
        def handler(ctx: T.ToolContext, args: MoveArgs) -> None:
            return None

        base = dict(
            description="d", params=MoveArgs, handler=handler, group="g", effect="read"
        )
        for bad in (
            {"name": "1bad"},
            {"name": "has-dash"},
            {"name": "x" * 65},
            {"name": "ok", "effect": "explode"},
            {"name": "ok", "modes": frozenset({"space"})},
            {"name": "ok", "modes": frozenset()},
            {"name": "ok", "description": "   "},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                T.Tool(**{**base, **bad})

    def test_handler_signature_is_checked(self) -> None:
        reg = T.ToolRegistry()
        with self.assertRaisesRegex(TypeError, "must take"):

            @reg.tool("one_arg", group="g", effect="read")
            def one_arg(ctx: T.ToolContext) -> None:
                """One."""

        with self.assertRaisesRegex(TypeError, "pydantic"):

            @reg.tool("not_pydantic", group="g", effect="read")
            def not_pydantic(ctx: T.ToolContext, args: dict) -> None:
                """Two."""

        self.assertEqual(reg.tools(), [])


class ApprovalTest(_AlmondHomeCase):
    def _tool(
        self, effect: str, *, external: bool = False, always_allowed: bool = False
    ) -> T.Tool:
        return T.Tool(
            name="t",
            description="d",
            params=T.NoArgs,
            handler=lambda ctx, args: None,
            group="g",
            effect=effect,
            external=external,
            always_allowed=always_allowed,
        )

    def test_needs_approval_matrix(self) -> None:
        self.assertEqual(T.GATED_EFFECTS, frozenset({"act", "config", "code"}))
        for effect in T.EFFECTS:
            gated = effect in ("act", "config", "code")
            for external in (False, True):
                tool = self._tool(effect, external=external)
                with self.subTest(effect=effect, external=external):
                    self.assertEqual(tool.needs_approval("robot"), gated)
                    self.assertEqual(tool.needs_approval("sim"), gated and external)
                    allowed = self._tool(effect, external=external, always_allowed=True)
                    self.assertFalse(allowed.needs_approval("robot"))
                    self.assertFalse(allowed.needs_approval("sim"))

    def test_builtin_tools(self) -> None:
        reg = T.ToolRegistry()
        builtin.register(reg)
        stop = reg.get("stop")
        self.assertTrue(stop.always_allowed)
        self.assertFalse(stop.needs_approval("robot"))
        code = reg.get("python_run")
        self.assertEqual(code.effect, "code")
        self.assertFalse(code.needs_approval("sim"))
        self.assertTrue(code.needs_approval("robot"))
        settings = reg.get("settings_set")
        self.assertTrue(settings.external)
        self.assertTrue(settings.needs_approval("sim"))
        self.assertTrue(reg.get("arm_move_to").needs_approval("robot"))
        self.assertFalse(reg.get("arm_move_to").needs_approval("sim"))
        for tool in reg.tools():
            with self.subTest(tool=tool.name):
                self.assertIn(tool.effect, T.EFFECTS)
                if tool.effect not in T.GATED_EFFECTS:
                    self.assertFalse(tool.needs_approval("robot"))
                if tool.modes != T.MODES:
                    # Only the sim group has sim-only tools, and only turning
                    # the real robot on and off is robot-only.
                    expected = (
                        ("system", {"robot"})
                        if tool.name in ("robot_enable", "robot_disable")
                        else ("sim", {"sim"})
                    )
                    self.assertEqual((tool.group, set(tool.modes)), expected)
        self.assertNotIn("sim_add_object", [t.name for t in reg.tools("robot")])
        self.assertNotIn("robot_enable", [t.name for t in reg.tools("sim")])
        self.assertTrue(reg.get("robot_enable").needs_approval("robot"))
        self.assertFalse(reg.get("scene_obstacles").needs_approval("robot"))
        for defn in reg.definitions_all():
            self.assertIs(defn["eager_input_streaming"], True)


class SessionApprovalTest(_AlmondHomeCase):
    def _session(self, mode: str) -> tuple[AgentSession, T.ToolRegistry]:
        reg = T.ToolRegistry()
        builtin.register(reg)
        session = AgentSession(
            "s_test",
            registry=reg,
            robots=lambda *_a, **_k: None,
            client=lambda: None,
            mode=mode,
        )
        return session, reg

    def test_code_asks_after_outside_input_in_sim(self) -> None:
        session, reg = self._session("sim")
        code, read, stop = (
            reg.get("python_run"),
            reg.get("robot_state"),
            reg.get("stop"),
        )
        self.assertFalse(session._needs_approval(code))
        session.outside_input = True
        self.assertTrue(session._needs_approval(code))
        self.assertTrue(session._needs_approval(reg.get("skill_run")))
        self.assertFalse(session._needs_approval(read))
        self.assertFalse(session._needs_approval(stop))
        allowed_code = T.Tool(
            name="code_ok",
            description="d",
            params=T.NoArgs,
            handler=lambda c, a: None,
            group="code",
            effect="code",
            always_allowed=True,
        )
        self.assertFalse(session._needs_approval(allowed_code))

    def test_robot_mode_gates_without_outside_input(self) -> None:
        session, reg = self._session("robot")
        self.assertFalse(session.outside_input)
        self.assertTrue(session._needs_approval(reg.get("python_run")))
        self.assertTrue(session._needs_approval(reg.get("arm_move_to")))
        self.assertFalse(session._needs_approval(reg.get("robot_state")))

    def test_declared_tools_stream_eagerly_and_include_memory(self) -> None:
        session, _reg = self._session("sim")
        defs = session._tools()
        self.assertEqual(defs[-1], {"type": "memory_20250818", "name": "memory"})
        for defn in defs[:-1]:
            self.assertIs(defn["eager_input_streaming"], True)


class RunTest(_AlmondHomeCase):
    def setUp(self) -> None:
        super().setUp()
        self.reg = _registry()
        self.ctx = T.ToolContext(robot=None, mode="robot")

    def test_runs_and_wraps_results(self) -> None:
        out = self.reg.run("nudge", {"arm": "left", "x": 1}, self.ctx)
        self.assertFalse(out.is_error)
        self.assertEqual(out.data, {"arm": "left", "x": 1.0})
        self.assertIn('"arm": "left"', out.summary())

        reg = T.ToolRegistry()

        @reg.tool("none", group="g", effect="read")
        def none(ctx: T.ToolContext, args: T.NoArgs) -> None:
            """Returns None."""

        @reg.tool("text", group="g", effect="read")
        def text(ctx: T.ToolContext, args: T.NoArgs) -> str:
            """Returns text."""
            return "hello"

        @reg.tool("arrays", group="g", effect="read")
        def arrays(ctx: T.ToolContext, args: T.NoArgs) -> dict:
            """Returns numpy values."""
            return {"a": np.arange(3), "f": np.float32(0.5), "m": MoveArgs(arm="right")}

        @reg.tool("output", group="g", effect="read")
        def output(ctx: T.ToolContext, args: T.NoArgs) -> T.ToolOutput:
            """Returns a ToolOutput."""
            return T.ToolOutput.text("as is", {"k": 1})

        self.assertEqual(reg.run("none", {}, self.ctx).summary(), "Done.")
        self.assertEqual(reg.run("text", {}, self.ctx).summary(), "hello")
        self.assertEqual(
            reg.run("arrays", {}, self.ctx).summary(),
            '{\n "a": [\n  0,\n  1,\n  2\n ],\n "f": 0.5,\n "m": {\n  "arm": "right",\n  "x": 0.0\n }\n}',
        )
        out = reg.run("output", {}, self.ctx)
        self.assertEqual((out.summary(), out.data), ("as is", {"k": 1}))
        # NoArgs forbids extra fields.
        self.assertTrue(reg.run("none", {"extra": 1}, self.ctx).is_error)

    def test_bad_input_comes_back_as_an_error(self) -> None:
        cases = {
            "wrong enum": (
                {"arm": "middle"},
                "Invalid input for nudge: arm: Input should be 'left' or 'right'",
            ),
            "missing": ({}, "Invalid input for nudge: arm: Field required"),
            "bad JSON": ("{bad", '{"INVALID_JSON": "{bad"}'),
            "not an object": ([1, 2], "nudge: the input must be a JSON object."),
        }
        for label, (raw, message) in cases.items():
            with self.subTest(label):
                out = self.reg.run("nudge", raw, self.ctx)
                self.assertTrue(out.is_error)
                self.assertEqual(out.summary(), message)
                self.assertEqual(out.data, {"error": message})
        self.assertEqual(
            self.reg.run("nope", {}, self.ctx).summary(),
            "There is no tool named 'nope'.",
        )
        with self.assertRaises(T.ToolInputError):
            self.reg.validate("nudge", {"arm": 3})

    def test_mode_errors_and_failures(self) -> None:
        out = self.reg.run("nested", {"inner": {"v": 1}}, self.ctx)
        self.assertEqual(
            (out.is_error, out.summary()),
            (True, "nested is not available in robot mode."),
        )

        reg = T.ToolRegistry()

        @reg.tool("explodes", group="g", effect="read")
        def explodes(ctx: T.ToolContext, args: T.NoArgs) -> None:
            """Raises."""
            raise ValueError("boom")

        @reg.tool("refuses", group="g", effect="read")
        def refuses(ctx: T.ToolContext, args: T.NoArgs) -> None:
            """Raises a ToolError."""
            raise T.ToolError("No camera named x.")

        @reg.tool("needs_robot", group="g", effect="read")
        def needs_robot(ctx: T.ToolContext, args: T.NoArgs) -> None:
            """Needs a robot."""
            ctx.require_robot()

        with self.assertLogs("almond_axol.agent.tools", "ERROR"):
            out = reg.run("explodes", {}, self.ctx)
        self.assertEqual(
            (out.is_error, out.summary()), (True, "explodes failed: ValueError: boom")
        )
        self.assertEqual(
            reg.run("refuses", {}, self.ctx).summary(), "No camera named x."
        )
        self.assertEqual(
            reg.run("needs_robot", {}, self.ctx).summary(),
            "No robot is connected to this session.",
        )

    def test_cancel_stops_a_tool(self) -> None:
        reg = T.ToolRegistry()
        ran = []

        @reg.tool("slow", group="g", effect="read")
        def slow(ctx: T.ToolContext, args: T.NoArgs) -> str:
            """Sleeps."""
            ran.append(True)
            ctx.sleep(10)
            return "slept"

        ctx = T.ToolContext(robot=None, mode="sim")
        ctx.cancel.set()
        out = reg.run("slow", {}, ctx)
        self.assertEqual(
            (out.is_error, out.summary()), (True, "Stopped by the operator.")
        )
        self.assertEqual(ran, [])

        ctx = T.ToolContext(robot=None, mode="sim")
        timer = threading.Timer(0.1, ctx.cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        out = reg.run("slow", {}, ctx)
        self.assertEqual(
            (out.is_error, out.summary()), (True, "Stopped by the operator.")
        )
        self.assertEqual(ran, [True])


class ToolOutputTest(_AlmondHomeCase):
    def test_text_is_cut_and_never_empty(self) -> None:
        out = T.ToolOutput.text("x" * (T.MAX_TEXT_CHARS + 5))
        text = out.content[0]["text"]
        self.assertTrue(text.startswith("x" * T.MAX_TEXT_CHARS))
        self.assertTrue(text.endswith("\n... (5 more characters cut)"))
        self.assertEqual(
            T.ToolOutput.text("").content, [{"type": "text", "text": "(empty)"}]
        )

    def test_images_errors_and_json(self) -> None:
        out = T.ToolOutput.text("look").add_image(b"\xff\xd8jpeg", label="Head camera")
        self.assertEqual([b["type"] for b in out.content], ["text", "text", "image"])
        source = out.content[2]["source"]
        self.assertEqual(source["media_type"], "image/jpeg")
        self.assertEqual(base64.b64decode(source["data"]), b"\xff\xd8jpeg")
        self.assertEqual(out.summary(), "look\nHead camera")

        err = T.ToolOutput.error("Nope.")
        self.assertTrue(err.is_error)
        self.assertEqual(err.data, {"error": "Nope."})

        out = T.ToolOutput.json({"a": 1}, note="State:")
        self.assertEqual(out.summary(), 'State:\n{\n "a": 1\n}')
        self.assertEqual(out.data, {"a": 1})
        self.assertIsInstance(T.ToolCancelled(), T.ToolError)


if __name__ == "__main__":
    unittest.main()
