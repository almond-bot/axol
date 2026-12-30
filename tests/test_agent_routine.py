"""Skills that run again: a skill's routine (agent/routine.py), how it is
kept with the skill and its runs counted (agent/memory.py), the poses the
agent keeps by name, and ``run_skill`` running a routine's steps through the
chat's own tools.

The chat runs on the fake Teleop session and table scene of
``tests/test_agent.py``; no request goes to a model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import routine as r
from almond_axol.agent.chat import server_tools, tool_label
from almond_axol.agent.memory import AgentMemory, MemoryProblem
from almond_axol.agent.robot import RobotTools
from tests.test_agent import (
    _camera_cloud,
    _chat,
    _Clock,
    _FakeSession,
    _looking_down,
    _TableHub,
)

TOOLS = {
    "pick": {
        "properties": {"camera": {}, "object": {}, "x1": {}, "arm": {}},
        "required": ["camera"],
    },
    "place": {
        "properties": {"camera": {}, "object": {}, "arm": {}, "x": {}, "y": {}},
        "required": ["camera", "arm"],
    },
    "go_to_pose": {"properties": {"name": {}}, "required": ["name"]},
}

ROUTINE = {
    "inputs": {"object": "what to pick up, in a few words"},
    "steps": [
        {"tool": "go_to_pose", "args": {"name": "over the table"}},
        {
            "tool": "pick",
            "args": {"camera": "overhead", "object": "the {object}"},
            "expect": {"holding": [True, "unsure"]},
            "note": "across its narrow side",
        },
        {
            "tool": "place",
            "args": {"camera": "overhead", "object": "tray", "arm": "$2.arm"},
        },
    ],
}


# -- the routine itself ------------------------------------------------------------


def test_a_routine_is_checked_against_the_tools_it_calls() -> None:
    routine = r.parse(ROUTINE, TOOLS)
    assert [s.tool for s in routine.steps] == ["go_to_pose", "pick", "place"]
    assert routine.inputs == {"object": "what to pick up, in a few words"}
    # It reads back as it was written, and from its JSON.
    assert r.parse(routine.to_json(), TOOLS) == routine
    # A bare list of steps is a routine without inputs.
    assert (
        r.parse([{"tool": "go_to_pose", "args": {"name": "rest"}}], TOOLS).inputs == {}
    )


@pytest.mark.parametrize(
    ("steps", "says"),
    [
        ([{"tool": "fly", "args": {}}], "no tool called fly"),
        ([{"tool": "pick", "args": {}}], "pick needs camera"),
        (
            [{"tool": "pick", "args": {"camera": "overhead", "speed": 2}}],
            "takes no speed",
        ),
        (
            [{"tool": "pick", "args": {"camera": "overhead", "x1": 310}}],
            "pixel of one image",
        ),
        (
            [{"tool": "pick", "args": {"camera": "overhead", "object": "{thing}"}}],
            "{thing}, which isn't one of the inputs",
        ),
        (
            [{"tool": "place", "args": {"camera": "overhead", "arm": "$1.arm"}}],
            "only earlier steps have a result",
        ),
        (
            [{"tool": "place", "args": {"camera": "overhead", "arm": "$arm"}}],
            "$N.key",
        ),
        ([{"tool": "save_skill", "args": {}}], "can't call save_skill"),
        ([{"tool": "run_skill", "args": {}}], "can't call run_skill"),
        ([], "at least one step"),
        ([{"args": {}}], "doesn't say which tool"),
    ],
)
def test_a_routine_that_cant_run_says_which_step_and_why(
    steps: list[dict[str, Any]], says: str
) -> None:
    with pytest.raises(r.RoutineProblem) as err:
        r.parse({"inputs": {"object": ""}, "steps": steps}, TOOLS)
    assert says in str(err.value)


def test_a_pixel_taken_from_an_earlier_step_is_allowed() -> None:
    tools = {
        **TOOLS,
        "find": {"properties": {"camera": {}, "text": {}}, "required": ["camera"]},
    }
    routine = r.parse(
        [
            {"tool": "find", "args": {"camera": "overhead", "text": "red block"}},
            {"tool": "pick", "args": {"camera": "overhead", "x1": "$1.fingers.0.0"}},
        ],
        tools,
    )
    filled = r.fill(routine.steps[1].args, {}, [{"fingers": [[310, 200], [330, 200]]}])
    assert filled == {"camera": "overhead", "x1": 310}


def test_a_steps_arguments_take_the_inputs_and_earlier_results() -> None:
    routine = r.parse(ROUTINE, TOOLS)
    inputs = r.check_inputs(routine, {"object": "black box"})
    assert r.fill(routine.steps[1].args, inputs, []) == {
        "camera": "overhead",
        "object": "the black box",
    }
    results = [{"done": True}, {"arm": "left", "holding": True}]
    assert r.fill(routine.steps[2].args, inputs, results)["arm"] == "left"
    # An input alone keeps its type.
    assert r.fill({"percent": "{height}"}, {"height": 40}, []) == {"percent": 40}
    with pytest.raises(r.RoutineProblem, match="has no arm"):
        r.fill(routine.steps[2].args, inputs, [{"done": True}, {"holding": True}])
    with pytest.raises(r.RoutineProblem, match="needs inputs. object"):
        r.check_inputs(routine, {})
    with pytest.raises(r.RoutineProblem, match="not colour"):
        r.check_inputs(routine, {"object": "box", "colour": "red"})


def test_a_steps_result_is_checked_against_what_it_expects() -> None:
    assert r.unmet({"holding": [True, "unsure"]}, {"holding": True}) is None
    assert r.unmet({"holding": [True, "unsure"]}, {"holding": "unsure"}) is None
    why = r.unmet({"holding": True}, {"holding": False}) or ""
    assert 'holding is "no"' in why
    # A skill saved when holding was true or false reads today's words.
    assert r.unmet({"holding": [True, "unsure"]}, {"holding": "yes"}) is None
    assert r.unmet({"pick.holding": True}, {"pick": {"holding": "no"}}) is not None
    # true is not 1, and a missing value is not met.
    assert r.unmet({"holding": True}, {"holding": 1}) is not None
    assert "no touched" in (r.unmet({"touched": True}, {"done": True}) or "")
    assert r.unmet({"arms.left.ok": 1}, {"arms": {"left": {"ok": 1.0}}}) is None
    assert r.unmet({"holding": True}, "it failed") is not None


# -- kept with the skill -----------------------------------------------------------


def test_a_routine_is_kept_with_its_skill_and_approved_with_it(tmp_path: Path) -> None:
    memory = AgentMemory(tmp_path)
    routine = r.parse(ROUTINE, TOOLS).to_dict()
    skill = memory.save_skill(
        "Box to tray", "Put a box on the tray.", "1. pick", routine=routine
    )
    assert skill.status == "draft" and skill.routine is None
    assert skill.draft_routine == routine
    with pytest.raises(MemoryProblem, match="hasn't approved"):
        memory.routine_of("box to tray")
    assert memory.routine_of("box to tray", draft=True) == routine
    assert "run_skill runs it with draft true" in memory.use_skill("box to tray")

    approved = memory.approve_skill("box to tray")
    assert approved.routine == routine and approved.draft_routine is None
    assert memory.routine_of("Box to tray") == routine
    assert "(routine: inputs object)" in memory.prompt_section()
    assert approved.to_dict()["routine"] == routine

    # A new draft without a routine, once approved, leaves a skill to follow by hand.
    memory.save_skill("Box to tray", "Put a box on the tray.", "1. pick by hand")
    assert memory.skill("box to tray").routine == routine  # still the approved one
    memory.approve_skill("box to tray")
    with pytest.raises(MemoryProblem, match="no routine to run"):
        memory.routine_of("box to tray")


def test_a_skill_counts_its_runs_and_says_where_the_last_one_stopped(
    tmp_path: Path,
) -> None:
    memory = AgentMemory(tmp_path)
    routine = r.parse(ROUTINE, TOOLS).to_dict()
    memory.save_skill(
        "Box to tray", "Put a box on the tray.", "1. pick", routine=routine
    )
    memory.approve_skill("box to tray")
    memory.log_run("box to tray", ok=True, steps=3)
    memory.log_run(
        "box to tray", ok=False, steps=3, stopped_at=2, message="holding is false"
    )
    skill = memory.skill("box to tray")
    assert (skill.runs, skill.worked) == (2, 1)
    assert skill.last_failure == "step 2: holding is false"
    assert "ran 2 times, finished 1" in memory.prompt_section()
    assert "stopped at step 2" in memory.use_skill("box to tray")
    # A run that finishes clears the last failure.
    memory.log_run("box to tray", ok=True, steps=3)
    assert memory.skill("box to tray").last_failure is None
    # A run of a skill that is gone is dropped, not an error.
    memory.log_run("no such skill", ok=True, steps=1)


def test_poses_are_kept_by_name_replaced_and_deleted(tmp_path: Path) -> None:
    memory = AgentMemory(tmp_path)
    pose = {
        "arms": {"left": [0.1] * 7, "right": [0.2] * 7},
        "grip": {"left": 1.0, "right": 0.0},
        "lift": 0.4,
    }
    saved = memory.save_pose("Over the table", pose)
    assert saved["name"] == "Over the table" and saved["author"] == "agent"
    assert memory.pose("over  the TABLE")["arms"]["left"] == [0.1] * 7
    memory.save_pose("over the table", {**pose, "lift": 0.6})
    assert list(memory.poses()) == ["over the table"]
    assert memory.pose("Over the table")["lift"] == 0.6
    assert "over the table" in memory.prompt_section()
    with pytest.raises(
        MemoryProblem, match="No pose called 'shelf'. Poses: over the table"
    ):
        memory.pose("shelf")
    assert memory.delete_pose("OVER THE TABLE") and not memory.delete_pose(
        "over the table"
    )
    assert memory.poses() == {}
    # A broken file counts as no poses.
    memory.poses_path.write_text("{not json")
    assert memory.poses() == {}


# -- run_skill ---------------------------------------------------------------------

AT = np.array([0.5, 0.25, 0.2])


def _setup(tmp_path: Path) -> tuple[Any, _FakeSession, dict[str, Any]]:
    session = _FakeSession()
    session.measured_grip = lambda: (0.3, 0.3)  # type: ignore[attr-defined]
    hub = _TableHub(_camera_cloud(_looking_down(AT, 1.0), 1.0), z=0.2)
    clock = _Clock()
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    chat = _chat(tmp_path, tools)
    by_name = {t.name: t for t in server_tools(chat)}
    return chat, session, by_name


def _json(reply: dict[str, Any]) -> dict[str, Any]:
    text = next(c["text"] for c in reply["content"] if c["type"] == "text")
    return json.loads(text)


LIFT_AND_OPEN = {
    "inputs": {"arm": "which arm", "up_cm": "how far up"},
    "steps": [
        {"tool": "set_gripper", "args": {"arm": "{arm}", "opening": 1}},
        {
            "tool": "move_gripper",
            "args": {"arm": "{arm}", "dz_cm": "{up_cm}"},
            "expect": {"done": True},
        },
        {"tool": "set_gripper", "args": {"arm": "$2.arm", "opening": 0}},
    ],
}


def test_run_skill_runs_each_step_through_its_tool_and_records_the_run(
    tmp_path: Path,
) -> None:
    chat, session, by_name = _setup(tmp_path)
    saved = asyncio.run(
        by_name["save_skill"].handler(
            {
                "name": "Lift and close",
                "description": "Lift a gripper and close it.",
                "steps": "1. open 2. up 3. close",
                "routine": LIFT_AND_OPEN,
            }
        )
    )
    assert "draft true" in _json(saved)["next"]

    # An unapproved skill runs only as a draft.
    refused = asyncio.run(by_name["run_skill"].handler({"name": "lift and close"}))
    assert refused["is_error"] and "hasn't approved" in refused["content"][0]["text"]

    reply = asyncio.run(
        by_name["run_skill"].handler(
            {
                "name": "lift and close",
                "draft": True,
                "inputs": {"arm": "left", "up_cm": 5},
            }
        )
    )
    out = _json(reply)
    assert out["finished"] is True and not reply.get("is_error")
    assert [s["tool"] for s in out["ran"]] == [
        "set_gripper",
        "move_gripper",
        "set_gripper",
    ]
    # The robot did the three steps, the last with the arm the second reported.
    assert session.grips == [("left", 1.0), ("left", 0.0)]
    assert session.moves[-1][1][2] == pytest.approx(0.4 + 0.05)
    # Each step shows on the page as its own line, done.
    steps = [i for i in chat._items if i.get("skill") == "lift and close"]  # noqa: SLF001
    assert [i["label"] for i in steps] == [
        "Step 1 of 3: Opening the left gripper",
        "Step 2 of 3: Moving the left gripper",
        "Step 3 of 3: Closing the left gripper",
    ]
    assert {i["status"] for i in steps} == {"done"}
    skill = chat.memory.skill("lift and close")
    assert (skill.runs, skill.worked) == (1, 1)
    # The steps are in the attempt log too.
    assert [a["tool"] for a in chat.memory.attempts()] == [
        "set_gripper",
        "move_gripper",
        "set_gripper",
    ]

    # A later step reads an earlier one's result. When the agent did the
    # earlier steps by hand, it says what they returned.
    asked = asyncio.run(
        by_name["run_skill"].handler(
            {
                "name": "lift and close",
                "draft": True,
                "inputs": {"arm": "left", "up_cm": 5},
                "from_step": 3,
            }
        )
    )
    assert asked["is_error"] and "didn't run this time" in _json(asked)["why"]
    assert len(session.grips) == 2
    resumed = asyncio.run(
        by_name["run_skill"].handler(
            {
                "name": "lift and close",
                "draft": True,
                "inputs": {"arm": "left", "up_cm": 5},
                "from_step": 3,
                "results": {"2": {"arm": "right"}},
            }
        )
    )
    assert _json(resumed)["finished"] is True
    assert session.grips[-1] == ("right", 0.0)
    skill = chat.memory.skill("lift and close")
    assert (skill.runs, skill.worked) == (3, 2)


def test_run_skill_stops_at_the_step_that_fails_and_goes_on_from_a_step(
    tmp_path: Path,
) -> None:
    chat, session, by_name = _setup(tmp_path)
    routine = {
        "steps": [
            {
                "tool": "set_gripper",
                "args": {"arm": "left", "opening": 0},
                "expect": {"holding": True},
            },
            {"tool": "move_gripper", "args": {"arm": "left", "dz_cm": 10}},
        ]
    }
    asyncio.run(
        by_name["save_skill"].handler(
            {
                "name": "Close and lift",
                "description": "Close, then lift.",
                "steps": "1.",
                "routine": routine,
            }
        )
    )
    chat.memory.approve_skill("close and lift")
    # The jaws close on nothing: the first step's result isn't the expected one.
    session.measured_grip = lambda: (0.0, 0.0)  # type: ignore[attr-defined]
    reply = asyncio.run(by_name["run_skill"].handler({"name": "close and lift"}))
    out = _json(reply)
    assert reply["is_error"] and out["finished"] is False
    assert out["stopped_at"] == 1 and 'holding is "no"' in out["why"]
    assert "from_step 2" in out["next"]
    assert session.moves == []  # the lift never ran
    skill = chat.memory.skill("close and lift")
    assert (skill.runs, skill.worked) == (1, 0)
    assert skill.last_failure.startswith('step 1: holding is "no"')

    # After doing the first step by hand, the rest runs from step 2.
    reply = asyncio.run(
        by_name["run_skill"].handler({"name": "close and lift", "from_step": 2})
    )
    assert _json(reply)["finished"] is True
    assert len(session.moves) == 1
    assert chat.memory.skill("close and lift").worked == 1

    # A tool that fails ends the run with what it said.
    session.short = True
    reply = asyncio.run(
        by_name["run_skill"].handler({"name": "close and lift", "from_step": 2})
    )
    out = _json(reply)
    assert out["stopped_at"] == 2 and reply["is_error"]
    bad = asyncio.run(
        by_name["run_skill"].handler({"name": "close and lift", "from_step": 5})
    )
    assert "from_step is 1 to 2" in bad["content"][0]["text"]


def test_save_skill_refuses_a_routine_that_cant_run(tmp_path: Path) -> None:
    chat, _session, by_name = _setup(tmp_path)
    reply = asyncio.run(
        by_name["save_skill"].handler(
            {
                "name": "Bad",
                "description": "Never runs.",
                "steps": "1.",
                "routine": {
                    "steps": [{"tool": "pick", "args": {"camera": "overhead", "x1": 5}}]
                },
            }
        )
    )
    assert reply["is_error"] and "pixel of one image" in reply["content"][0]["text"]
    assert chat.memory.skill("bad") is None
    assert (
        tool_label("run_skill", {"name": "Box to tray"})
        == "Running the skill Box to tray"
    )
    assert tool_label("pick", {"object": "black box"}) == "Picking up black box"
