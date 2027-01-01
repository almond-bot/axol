"""The robot agent (almond_axol/agent): its pick math, robot actions and chat.

The robot actions run on the sim robot (a real Teleop session on the sim
backend) with a synthetic camera looking down at a table top, so a pixel the
agent picks becomes a gripper move that ends on that spot. The chat runs
against a fake Agent SDK client that replays what Claude Code sends; no
request goes to Claude.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import feel
from almond_axol.agent import grasp as g
from almond_axol.agent.chat import (
    AgentChat,
    AgentKeys,
    AgentSettings,
    server_tools,
    tool_label,
)
from almond_axol.agent.robot import (
    LIFT_M,
    PARALLEL,
    PARCEL,
    PICK_CLEAR_M,
    PICK_MAX_IN_M,
    STANDOFF_M,
    AgentError,
    RobotTools,
)
from almond_axol.jog.session import JogError
from almond_axol.jog.stops import stopped
from almond_axol.scene import clouds as live_clouds

# -- the pick math (as web/app/src/lib/grasp.test.ts) ------------------------------


def _axes(q: list[float]) -> np.ndarray:
    return np.column_stack(g.quat_axes(q))


def test_grasp_from_above_points_the_fingers_down_and_keeps_the_turn() -> None:
    turned = g.axes_quat(
        np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    got = g.grasp_from_hit(
        np.array([0.4, 0.1, 0.0]),
        np.array([0.3, 0.0, 0.95]),
        turned,
        np.eye(4),
        approach="above",
        standoff=0.1,
        depth=0.01,
    )
    R = _axes(got.grasp[1])
    assert np.allclose(R[:, 2], [0, 0, 1], atol=1e-9)
    assert np.allclose(R[:, 0], [0, 1, 0], atol=1e-9)
    assert np.allclose(got.approach[0], [0.4, 0.1, 0.1])
    assert np.allclose(got.grasp[0], [0.4, 0.1, -0.01])


def test_grasp_along_the_surface_and_at_an_angle() -> None:
    down = g.axes_quat(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
    )
    side = g.grasp_from_hit(
        np.array([0.6, 0.0, 0.2]), np.array([-1.0, 0.0, 0.0]), down, np.eye(4),
        approach="surface", standoff=0.05,
    )  # fmt: skip
    assert np.allclose(side.approach[0], [0.55, 0.0, 0.2])
    assert np.allclose(_axes(side.grasp[1])[:, 2], [-1, 0, 0], atol=1e-9)
    for angle in (0.0, math.pi / 2):
        q = g.grasp_from_hit(
            np.zeros(3), np.array([0.0, 0.0, 1.0]), [0, 0, 0, 1], np.eye(4), angle=angle
        ).grasp[1]
        x = _axes(q)[:, 0]
        want = np.array([math.cos(angle), math.sin(angle), 0.0])
        assert abs(abs(float(x @ want)) - 1.0) < 1e-9


def test_grasp_places_the_point_through_the_scene_pose() -> None:
    T = np.eye(4)
    T[:3, 3] = (1.0, 0.0, 0.0)
    got = g.grasp_from_hit(
        np.array([0.2, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), [0, 0, 0, 1], T
    )
    assert np.allclose(got.point, [1.2, 0.0, 0.0])
    assert g.closest_arm(np.array([0.0, -0.3, 0.0]), np.eye(4)) == "right"
    assert g.closest_arm(np.array([0.0, 0.3, 0.0]), np.eye(4)) == "left"


# -- a camera over a table -------------------------------------------------------

_W, _H = 320, 200
_K = (300.0, 300.0, 159.5, 99.5)


def _camera_cloud(T_scene_cam: np.ndarray, distance: float, epoch: int = 3) -> bytes:
    import cv2

    img = np.full((_H * 2, _W * 2, 3), 120, np.uint8)
    ok, jpeg = cv2.imencode(".jpg", img)
    assert ok
    depth = np.full((_H, _W), distance, np.float32)
    return live_clouds.encode_cloud(
        epoch,
        1,
        0.0,
        "overhead",
        _K,
        T_scene_cam,
        depth,
        jpeg.tobytes(),
        (_W * 2, _H * 2),
    )


def _looking_down(at: np.ndarray, height: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = at + (0.0, 0.0, height)
    return T


def _pixel_ray(x: float, y: float) -> np.ndarray:
    """The ray (camera frame, z = 1) through pixel (x, y) of the 640 x 400 image."""
    gx = (x + 0.5) * _W / (_W * 2) - 0.5
    gy = (y + 0.5) * _H / (_H * 2) - 0.5
    return np.array([(gx - _K[2]) / _K[0], (gy - _K[3]) / _K[1], 1.0])


class _TableHub:
    """The scene hub's part the agent uses: one camera's cloud, and picks
    that hit a flat table top at ``z`` (scene frame)."""

    def __init__(
        self, cloud: bytes, z: float, torso: Any = None, epoch: int = 3
    ) -> None:
        self.cloud = cloud
        self.z = z
        self.epoch = epoch
        self.torso = torso or (lambda: np.eye(4))
        self.picks: list[tuple[np.ndarray, np.ndarray]] = []

    def latest_cloud(self, slot: str) -> bytes | None:
        return self.cloud if slot == "overhead" else None

    def cloud_slots(self) -> list[str]:
        return ["overhead"]

    def torso_from_scene(self) -> np.ndarray:
        return self.torso()

    def obstacles(self) -> None:
        return None

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        self.picks.append((origin, direction))
        t = (self.z - origin[2]) / direction[2]
        point = origin + direction * t
        T = self.torso_from_scene()
        return {
            "type": "pick",
            "hit": {"point": point.tolist(), "normal": [0.0, 0.0, 1.0]},
            "T_torso_scene": T[:3, :4].reshape(-1).tolist(),
        }


def _width(xa: float, xb: float, distance: float) -> float:
    """How far apart two pixels on one image row are, on a plane
    ``distance`` from the camera."""
    return float(abs(_pixel_ray(xb, 0.0)[0] - _pixel_ray(xa, 0.0)[0]) * distance)


def test_a_pixel_becomes_the_table_point_under_it() -> None:
    at = np.array([0.5, 0.1, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    tools = RobotTools(lambda: None, hub)
    jpeg, info = tools.look("overhead")
    assert jpeg[:2] == b"\xff\xd8" and (info["width"], info["height"]) == (640, 400)
    point, normal, T = tools.locate("overhead", 400.0, 250.0)
    d = _pixel_ray(400.0, 250.0)
    # Camera x is scene x, camera y is scene -y; 1 m down to the table.
    assert np.allclose(point, [0.5 + d[0], 0.1 - d[1], 0.2], atol=1e-6)
    assert np.allclose(normal, [0, 0, 1]) and np.allclose(T, np.eye(4))
    # The marked image is the same size, and the pixel must be in it.
    assert tools.marked("overhead", 400.0, 250.0)[:2] == b"\xff\xd8"
    with pytest.raises(AgentError, match="outside"):
        tools.locate("overhead", 700.0, 10.0)
    # A pixel refers to the image the agent saw: a new scene asks for a new look.
    hub.epoch = 4
    with pytest.raises(AgentError, match="Look again"):
        tools.locate("overhead", 400.0, 250.0)
    with pytest.raises(AgentError, match="Cameras: overhead"):
        tools.look("wrist")


def test_without_a_scene_hit_the_image_depth_places_the_point() -> None:
    at = np.array([0.0, 0.0, 0.0])
    hub = _TableHub(_camera_cloud(_looking_down(at, 0.8), 0.8), z=0.0)
    hub.pick = lambda o, d: {
        "hit": None,
        "T_torso_scene": np.eye(4)[:3, :4].reshape(-1).tolist(),
    }  # type: ignore[method-assign]
    tools = RobotTools(lambda: None, hub)
    tools.look("overhead")
    point, normal, _ = tools.locate("overhead", 319.5, 199.5)
    assert np.allclose(point, [0.0, 0.0, 0.0], atol=0.01)
    assert normal[2] > 0.99


# -- moves, with a fake Teleop session ---------------------------------------------


class _FakeSession:
    """Plans every target, runs each plan at once, and records them."""

    def __init__(self, short: bool = False) -> None:
        self.short = short
        self.moves: list[tuple[str, list[float]]] = []
        self.speeds: list[float] = []
        self.grips: list[tuple[str, float]] = []
        self.cancelled = 0
        self._id = 0
        self._last: dict[str, Any] | None = None
        self.tip = {"position": [0.3, 0.2, 0.4], "quaternion": [0.0, 0.0, 0.0, 1.0]}
        self.plan_grips: list[Any] = []
        self.targets: list[tuple[list[float], list[float]]] = []
        # No lift or base to reach further with; fingers that open 9.5 cm.
        self.controller = SimpleNamespace(
            reach_blocker=lambda: "No lift.",
            refresh_tips=lambda: None,
            current_q=lambda: [0.0] * 16,
            lift_raised=lambda: None,
            gripper_joints=SimpleNamespace(max_width=lambda arm: 0.095),
        )

    def lift_raised(self) -> float | None:
        return None

    def state(self) -> dict[str, Any]:
        return {
            "ready": True,
            "hasArms": True,
            "tips": {"left": self.tip, "right": self.tip},
            "grip": [0.5, 0.5],
            "lastExecution": self._last,
            "reach": None,
        }

    def plan_arms(
        self, targets: dict[str, Any], grips: Any, obstacles: Any = None
    ) -> dict[str, Any]:
        self._id += 1
        ((arm, (position, quaternion)),) = targets.items()
        self._pending = (arm, list(position))
        self.plan_grips.append(grips)
        self.targets.append((list(position), list(quaternion)))
        error = 0.05 if self.short else 0.001
        return {
            "id": self._id,
            "arms": {arm: {"reachable": not self.short, "positionError": error}},
        }

    def execute(self, plan_id: int, *, speed: float = 1.0) -> dict[str, Any]:
        self.speeds.append(speed)
        self.moves.append(self._pending)
        self.tip = {"position": self._pending[1], "quaternion": [0.0, 0.0, 0.0, 1.0]}
        self._last = {"id": plan_id, "arm": self._pending[0], "status": "done"}
        return {"id": plan_id}

    def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
        self.grips.append((arm, opening))
        return {"arm": arm, "opening": opening}

    def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
        self._id += 1
        self._last = {"id": self._id, "status": "done"}
        return {"id": self._id, "reached": True}

    def cancel(self) -> bool:
        self.cancelled += 1
        return True


def _tools(session: Any, hub: Any) -> RobotTools:
    return RobotTools(lambda: session, hub, grip_s=0.0, sleep=lambda s: None)


def test_pick_lines_up_goes_in_closes_and_lifts() -> None:
    at = np.array([0.5, 0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession()
    tools = _tools(session, hub)
    tools.look("overhead")
    out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert out["arm"] == "left"
    zs = [m[1][2] for m in session.moves]
    # The point picked is on the table itself (the overhead depth is one
    # flat plane): the fingers stop PICK_CLEAR_M above it. The parallel
    # fingers end 5 mm past the tip frame.
    tip_in = -PICK_CLEAR_M - (PARALLEL.reach_m - 0.145)
    assert np.allclose(
        zs, [0.2 + STANDOFF_M, 0.2 - tip_in, 0.2 - tip_in + LIFT_M], atol=2e-3
    )
    assert np.allclose(session.moves[0][1][:2], [0.5, 0.25], atol=1e-6)
    assert [o for _, o in session.grips] == [0.0]
    assert out["steps"][-1].startswith("lifted")
    # Placing comes down 2 cm over the spot, opens, and backs off.
    session.moves.clear()
    tools.place("overhead", 319.5, 199.5, arm="left")
    assert np.allclose([m[1][2] for m in session.moves], [0.32, 0.22, 0.32])
    # It opens 2 cm wider than the jaws were (half of 9.5 cm), not all the way.
    assert session.grips[-1] == ("left", pytest.approx(0.5 + 0.02 / 0.095))


def test_a_move_that_falls_short_is_refused_and_stop_stops() -> None:
    at = np.array([0.5, -0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession(short=True)
    tools = _tools(session, hub)
    tools.look("overhead")
    with pytest.raises(AgentError, match="can't reach"):
        tools.reach_point("overhead", 319.5, 199.5)
    assert session.moves == []
    tools.interrupt()
    assert session.cancelled == 1
    with pytest.raises(AgentError, match="Stopped"):
        tools.rest()
    tools.resume()
    assert tools.rest()["done"]
    assert RobotTools(lambda: None, hub).state()["teleop"] == "not running"
    with pytest.raises(AgentError, match="Teleop isn't running"):
        RobotTools(lambda: None, hub).rest()


def test_rest_says_when_it_stopped_short_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short of rest isn't done. The answer names what is in the way. When a
    higher lift opens the way, the lift goes up and the arms go on. Every
    move to rest is kept, as the other moves are."""
    import pickle

    from almond_axol.agent import robot as agent_robot

    monkeypatch.setattr(agent_robot, "MOVES_DIR", tmp_path)
    hub = _TableHub(_camera_cloud(_looking_down(np.zeros(3), 1.0), 1.0), z=0.2)
    session = _FakeSession()
    session.controller = None  # nothing of the arms to keep with the move
    tools = _tools(session, hub)
    why = "The right arm found no clear way there: something is at (1, 2, 3) cm."
    answers = [{"reached": False, "problem": why}]

    def go_to_rest(*, obstacles: Any = None) -> dict[str, Any]:
        out = _FakeSession.go_to_rest(session, obstacles=obstacles)
        return {**out, **answers.pop(0)}

    monkeypatch.setattr(session, "go_to_rest", go_to_rest)
    out = tools.rest()
    assert out["done"] is False and why in out["note"]
    kept = sorted(tmp_path.glob("*-rest.pkl"))
    assert len(kept) == 1
    with kept[0].open("rb") as f:
        move = pickle.load(f)
    assert move["rest"] and move["outcome"].startswith("short of rest")

    lifts: list[float] = []
    monkeypatch.setattr(
        tools, "set_lift", lambda percent: lifts.append(percent) or {"lift_percent": 95}
    )
    answers = [{"reached": False, "problem": why, "lift": 0.95}, {"reached": True}]
    out = tools.rest()
    assert out == {"done": True, "lift_percent": 95}
    assert lifts == [pytest.approx(95.0)]
    # A search that ran out of time is made once more.
    answers = [{"reached": False, "problem": why, "timedOut": True}, {"reached": True}]
    assert tools.rest() == {"done": True}
    # The lift is tried once.
    answers = [{"reached": False, "problem": why, "lift": 0.95}] * 2
    assert tools.rest()["done"] is False


def test_the_guard_leaves_out_what_the_plan_did() -> None:
    """The arms' own trace where they hang at rest doesn't stop the move to
    rest. Anything else near it does."""
    from almond_axol.agent.guard import MoveGuard, Watch
    from almond_axol.kinematics.arm_ik import Obstacles

    trace = np.array([[0.1, -0.2, 0.1], [0.12, -0.2, 0.1]])
    real = np.array([[0.1, -0.2, 0.14]])
    seen: list[np.ndarray] = []

    class _Kin:
        def scene_obstacles(self, raw: Any, *_a: Any, **_k: Any) -> Any:
            seen.append(raw.points)
            return raw

    class _Scene:
        def obstacles(self) -> Any:
            return Obstacles(np.vstack([trace, real]))

        def torso_from_scene(self) -> None:
            return None

    for ignore, count in ((None, 3), (trace.tolist(), 1)):
        guard = MoveGuard(None, _Scene(), Watch(arm="both", ignore=ignore))
        guard._kin = _Kin()  # noqa: SLF001
        guard._refresh(np.zeros(14))  # noqa: SLF001
        assert len(seen[-1]) == count


# -- the whole pick on the sim robot -------------------------------------------------


def test_a_pick_at_a_pixel_runs_on_the_sim_robot_and_ends_over_the_spot() -> None:
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.jog.session import JogSession
    from tests.test_jog import _kinematics, _start, _wait
    from tests.test_jog_reach import _Hub

    planner = JogPlanner(_kinematics())
    session = JogSession(SimBackend("mobile"), lambda: planner, rate=200.0)
    session.controller._sim_navigation = True  # noqa: SLF001
    thread, stop = _start(session)
    holding = threading.Event()

    def hold() -> None:
        while not holding.is_set():
            session.hold(0.0, 0.0, 0.0, 0)
            time.sleep(0.05)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert _wait(lambda: session.state()["ready"], 20.0)
        torso = _Hub(session)
        T0 = torso.torso_from_scene()
        # A spot in front of the left arm, in the torso frame, then the scene's.
        spot_torso = np.array([0.45, 0.25, 0.45, 1.0])
        spot = (np.linalg.inv(T0) @ spot_torso)[:3]
        hub = _TableHub(
            _camera_cloud(_looking_down(spot, 1.0), 1.0, epoch=1),
            z=float(spot[2]),
            torso=torso.torso_from_scene,
            epoch=1,
        )
        tools = RobotTools(lambda: session, hub, grip_s=0.3)
        tools.look("overhead")
        # The fingers touch 40 px either side of the middle: 6.7 cm apart.
        out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5, arm="left")
        assert out["steps"][-1].startswith("lifted"), out
        assert abs(out["width_cm"] - 100 * _width(299.5, 339.5, 1.0)) < 0.1
        # The sim has nothing between the fingers: they close all the way.
        assert out["holding"] == "no" and out["jaws_stopped_cm"] < 0.2, out
        (tip, R), _ = planner.tips(session.current_q())
        in_scene = (np.linalg.inv(torso.torso_from_scene()) @ [*tip, 1.0])[:3]
        tip_in = -PICK_CLEAR_M - (PARALLEL.reach_m - 0.145)
        want = spot + (0.0, 0.0, LIFT_M - tip_in)
        assert np.linalg.norm(in_scene - want) < 0.02, (in_scene, want)
        # The fingers close along the tip's X: the line between the points,
        # which runs along the scene's x (the camera's image x).
        along = np.linalg.inv(torso.torso_from_scene())[:3, :3] @ np.asarray(R)[:, 0]
        assert abs(along[0]) > 0.98, along
        assert session.state()["grip"][0] < 0.05

        # The lift goes down to 90% and stays there.
        assert tools.set_lift(90.0)["lift_percent"] == pytest.approx(90.0, abs=2.0)
        assert session.state()["reach"]["state"] == "done"

        # A drawing of the robot as it stands, and its numbers.
        jpeg, info = tools.robot_picture()
        assert jpeg[:2] == b"\xff\xd8"
        assert info["lift_percent"] == pytest.approx(90.0, abs=2.0)
        assert info["arms"]["left"]["gripper_opening"] < 0.05
        assert np.allclose(
            np.array(info["arms"]["left"]["gripper_cm"]) / 100.0,
            planner.tips(session.current_q())[0][0],
            atol=0.002,
        )
        assert tools.rest()["done"]
    finally:
        holding.set()
        holder.join(2)
        stop.set()
        thread.join(5)


# -- the API key ---------------------------------------------------------------------------


def test_the_key_is_saved_for_its_owner_only_and_never_shown(tmp_path: Path) -> None:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    assert keys.status() == {
        "configured": False,
        "source": None,
        "hint": None,
        "provider": "anthropic",
    }
    with pytest.raises(ValueError, match="sk-ant-"):
        keys.save("hello")
    keys.save("  sk-ant-api03-abcdefghijklmnop1234  ")
    assert keys.key() == "sk-ant-api03-abcdefghijklmnop1234"
    assert keys.status() == {
        "configured": True,
        "source": "saved",
        "hint": "…1234",
        "provider": "anthropic",
    }
    mode = stat.S_IMODE(os.stat(tmp_path / "agent.json").st_mode)
    assert mode == 0o600
    keys.forget()
    assert keys.key() is None
    env_keys = AgentKeys(
        tmp_path / "agent.json", env={"ANTHROPIC_API_KEY": "sk-ant-envkey9876"}
    )
    assert env_keys.status()["source"] == "environment"


# -- the chat, against a fake client ----------------------------------------------------------


class _FakeClient:
    """Replays one turn of Claude Code's messages, running the tool in it."""

    def __init__(self, chat: AgentChat, turns: list[list[Any]]) -> None:
        self.chat = chat
        self.turns = turns
        self.queries: list[str] = []
        self.interrupted = False
        self.disconnected = False

    async def query(self, text: str) -> None:
        self.queries.append(text)

    async def receive_response(self) -> Any:
        for message in self.turns.pop(0):
            if callable(message):
                message = await message()
            yield message

    async def interrupt(self) -> None:
        self.interrupted = True

    async def disconnect(self) -> None:
        self.disconnected = True


def _chat(tmp_path: Path, tools: RobotTools, **kw: Any) -> AgentChat:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    keys.save("sk-ant-api03-testkey000000000000")
    kw.setdefault("settings", AgentSettings(tmp_path / "agent-settings.json"))
    kw.setdefault("reachable", lambda: True)
    return AgentChat(tools, keys=keys, workdir=tmp_path / "work", **kw)


async def _settle(chat: AgentChat) -> None:
    for _ in range(200):
        if not chat.status()["busy"]:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the reply never finished")


def test_the_chat_shows_text_tool_calls_their_images_and_results(
    tmp_path: Path,
) -> None:
    from claude_agent_sdk import (
        AssistantMessage,
        ResultMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    at = np.array([0.5, 0.1, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    tools = RobotTools(lambda: None, hub)
    clients: list[_FakeClient] = []

    async def factory(options: Any) -> _FakeClient:
        assert options.tools == [] and options.permission_mode == "dontAsk"
        assert "mcp__axol__pick" in options.allowed_tools
        assert options.env["ANTHROPIC_API_KEY"].startswith("sk-ant-")
        assert options.setting_sources == []
        client = _FakeClient(chat, [turn])
        clients.append(client)
        return client

    async def run_look() -> UserMessage:
        result = await chat.look("overhead")
        return UserMessage(
            content=[ToolResultBlock("t1", result["content"][1:], None)],
        )

    turn = [
        AssistantMessage(
            content=[
                TextBlock("I'll look at the table."),
                ToolUseBlock("t1", "mcp__axol__look", {"camera": "overhead"}),
            ],
            model="claude-opus-5-5",
        ),
        run_look,
        AssistantMessage(
            content=[TextBlock("I see the table.")], model="claude-opus-5-5"
        ),
        ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=2,
            session_id="s",
        ),  # fmt: skip
    ]
    chat = _chat(tmp_path, tools, client_factory=factory)

    async def main() -> list[dict[str, Any]]:
        queue = chat.subscribe()
        await chat.handle({"type": "send", "text": "What's on the table?"})
        await _settle(chat)
        out = []
        while not queue.empty():
            out.append(queue.get_nowait())
        return out

    messages = asyncio.run(main())
    assert clients[0].queries == ["What's on the table?"]
    items = {m["item"]["id"]: m["item"] for m in messages if m["type"] == "item"}
    kinds = [items[i]["kind"] for i in sorted(items)]
    assert kinds == ["user", "assistant", "tool", "assistant"]
    tool_item = items[3]
    assert tool_item["label"] == "Looking through the overhead camera"
    assert tool_item["status"] == "done"
    assert tool_item["image"].startswith("data:image/jpeg;base64,")
    assert "640 x 400" in tool_item["result"]
    assert json.dumps(messages)  # all of it goes to the page as JSON
    assert messages[-1] == chat.status()
    assert messages[-1]["settings"] == {"model": "claude-opus-5-5", "effort": "high"}


def test_the_chat_needs_a_key_and_one_task_at_a_time_and_stop_ends_it(
    tmp_path: Path,
) -> None:
    hub = _TableHub(_camera_cloud(_looking_down(np.zeros(3), 1.0), 1.0), z=0.0)
    session = _FakeSession()
    tools = _tools(session, hub)
    release = asyncio.Event()

    async def wait() -> Any:
        await release.wait()
        from claude_agent_sdk import AssistantMessage, TextBlock

        return AssistantMessage(content=[TextBlock("done")], model="m")

    async def factory(options: Any) -> _FakeClient:
        return _FakeClient(chat, [[wait]])

    chat = _chat(tmp_path, tools, client_factory=factory)

    async def main() -> list[dict[str, Any]]:
        await chat.send("pick up the cup")
        await asyncio.sleep(0.05)
        await chat.send("and another")
        stopping = asyncio.create_task(chat.stop())
        await asyncio.sleep(0.05)
        release.set()
        await stopping
        await _settle(chat)
        return list(chat._items)  # noqa: SLF001

    items = asyncio.run(main())
    assert [i["kind"] for i in items][:2] == ["user", "error"]
    assert "Wait for the current task" in items[1]["text"]
    assert items[-1] == {**items[-1], "kind": "note", "text": "Stopped."}
    assert session.cancelled == 1

    no_key = AgentChat(tools, keys=AgentKeys(tmp_path / "none.json", env={}))

    async def without_key() -> list[dict[str, Any]]:
        await no_key.send("hello")
        return list(no_key._items)  # noqa: SLF001

    assert without_key_items(asyncio.run(without_key())) == [
        "Add an Anthropic API key to start."
    ]


def without_key_items(items: list[dict[str, Any]]) -> list[str]:
    return [i["text"] for i in items]


def test_a_move_still_planning_when_stop_is_pressed_never_starts(
    tmp_path: Path,
) -> None:
    from almond_axol.agent.chat import server_tools

    planning, planned = threading.Event(), threading.Event()

    class SlowSession(_FakeSession):
        def go_to_rest(self, *, obstacles: Any = None) -> dict[str, Any]:
            planning.set()
            planned.wait(5.0)
            if stopped():  # as the jog controller does when it starts a move
                raise JogError("Stopped.")
            self.moves.append(("both", []))
            return super().go_to_rest(obstacles=obstacles)

        def set_grip(self, arm: str, opening: float) -> dict[str, Any]:
            assert not stopped()
            return super().set_grip(arm, opening)

    session = SlowSession()
    hub = _TableHub(_camera_cloud(_looking_down(np.zeros(3), 1.0), 1.0), z=0.0)
    tools = _tools(session, hub)
    started: list[asyncio.Task[Any]] = []

    async def call_rest() -> Any:
        # The SDK runs a tool as a task of its own and ends the reply on
        # interrupt without waiting for its thread.
        handler = {t.name: t for t in server_tools(chat)}["go_to_rest"].handler
        started.append(asyncio.create_task(handler({})))
        while not client.interrupted:
            await asyncio.sleep(0.01)
        return SimpleNamespace()

    async def nothing() -> Any:
        return SimpleNamespace()

    chat = _chat(tmp_path, tools)
    client = _FakeClient(chat, [[call_rest], [nothing]])

    async def factory(options: Any) -> _FakeClient:
        return client

    chat._client_factory = factory  # noqa: SLF001

    async def main() -> dict[str, Any]:
        await chat.send("go to rest")
        assert await asyncio.to_thread(planning.wait, 5.0)
        await chat.stop()
        await _settle(chat)
        # A new request, while the old plan still runs.
        await chat.send("open the gripper")
        await _settle(chat)
        planned.set()
        result = await started[0]
        # The new request's own tools work.
        by_name = {t.name: t for t in server_tools(chat)}
        await by_name["set_gripper"].handler({"arm": "left", "opening": 1.0})
        return result

    result = asyncio.run(main())
    assert session.moves == []
    assert result.get("is_error") and "Stopped" in json.dumps(result)
    assert session.grips and session.grips[0][0] == "left"


def test_navigate_drives_to_the_waypoint_and_reports_failures(tmp_path: Path) -> None:
    tools = RobotTools(lambda: None, None)
    states = iter(["driving", "driving", "arrived"])
    requests: list[dict[str, Any]] = []

    def nav_request(message: dict[str, Any]) -> str | None:
        requests.append(message)
        return (
            None if message["targets"][0]["waypoint"] == "table" else "No waypoint 'x'."
        )

    chat = _chat(
        tmp_path,
        tools,
        nav_request=nav_request,
        nav_now=lambda: {"state": next(states), "waypoints": [{"name": "table"}]},
    )

    async def main() -> tuple[dict[str, Any], dict[str, Any]]:
        return await chat.navigate("table"), await chat.navigate("x")

    ok, bad = asyncio.run(main())
    assert json.loads(ok["content"][0]["text"]) == {"arrived": "table"}
    assert bad["is_error"] and "No waypoint" in bad["content"][0]["text"]
    assert requests[0] == {"type": "nav-goto", "targets": [{"waypoint": "table"}]}


def test_the_tool_server_lists_the_robot_tools_with_plain_labels(
    tmp_path: Path,
) -> None:
    chat = _chat(tmp_path, RobotTools(lambda: None, None))
    names = [t.name for t in server_tools(chat)]
    assert names == [
        "robot_state", "workspace", "survey", "pick_and_place", "pick_item",
        "place_in", "do_steps", "look", "find", "see_robot", "sensors",
        "check_heights", "surface", "measure", "heights", "triangulate", "preview", "line_up", "align", "grasp",
        "pick", "servo_to", "place", "reach_point", "move_gripper",
        "move_gripper_to", "move_joints", "set_gripper", "push", "pull", "twist",
        "slide", "insert", "set_down", "weigh", "take_hold",
        "hold_with_both", "move_both", "let_go_with_both", "clearance", "hook_edge",
        "unhook", "drag", "pinch_edge", "support_under", "carry_out",
        "take_from_shelf",
        "pull_by_wall",
        "find_color", "read_text", "detect",
        "scan_scene", "make_twin", "twin_view", "twin_segment", "twin_infer",
        "twin_check", "twin_info",
        "set_lift",
        "go_to_rest", "save_pose", "go_to_pose", "navigate", "move_base",
        "face_point", "see_map", "watch_operator",
        "remember", "recall", "forget", "past_attempts", "save_skill",
        "list_skills", "use_skill", "run_skill",
        "teach_point", "teach_pattern", "find_station", "go_to_point", "nudge",
        "measure_tool", "run_station", "wait_for", "stations", "check_repeat",
        "write_script", "list_scripts", "run_script",
    ]  # fmt: skip
    assert tool_label("set_lift", {"percent": 40}) == "Moving the lift to 40%"
    assert (
        tool_label("move_base", {"forward_cm": 50, "turn_deg": -90})
        == "Moving the base 50 cm forward, turning 90° right"
    )
    assert tool_label("face_point", {}) == "Turning to face a point"
    assert tool_label("see_robot", {}) == "Checking the robot's pose"
    assert tool_label("check_heights", {"arm": "left"}) == (
        "Checking the left arm's height by touch"
    )
    assert tool_label("see_map", {}) == "Looking at the map"
    assert (
        tool_label("line_up", {"arm": "right"})
        == "Lining up the right gripper for a closer look"
    )
    # The pick tools take finger pixels, the object in words, or a surveyed
    # item's name (which needs no camera).
    for name in ("line_up", "pick"):
        spec = next(t for t in server_tools(chat) if t.name == name).input_schema
        assert spec["required"] == []
        assert {"x1", "y1", "x2", "y2", "object", "item"} <= set(spec["properties"])
    assert tool_label("pick", {"item": "resistor 1"}) == "Picking up resistor 1"
    assert tool_label("pick_and_place", {"item": "screw", "container": "box"}) == (
        "Moving screw in box"
    )
    assert tool_label("place_in", {"container": "white box"}) == (
        "Putting it in white box"
    )
    assert tool_label("do_steps", {"steps": [{}, {}]}) == "Running 2 steps"
    assert tool_label("survey", {}) == "Finding the task's objects"
    assert tool_label("pick", {"object": "black box"}) == "Picking up black box"
    assert tool_label("find", {"camera": "overhead", "text": "red block"}) == (
        "Finding red block in the overhead camera"
    )
    assert tool_label("go_to_pose", {"name": "over the table"}) == (
        "Going to the pose over the table"
    )
    assert tool_label("watch_operator", {}) == "Watching you do the task"
    assert (
        tool_label("mcp__axol__pick", {"arm": "left"})
        == "Picking with the left gripper"
    )
    assert (
        tool_label("set_gripper", {"arm": "right", "opening": 0})
        == "Closing the right gripper"
    )
    assert tool_label("navigate", {"waypoint": "Kitchen"}) == "Driving to Kitchen"
    assert (
        tool_label("align", {"arm": "left"})
        == "Lining up the left gripper on the wrist camera"
    )
    assert tool_label("measure", {"camera": "overhead"}) == (
        "Measuring in the overhead camera"
    )
    assert tool_label("preview", {"action": "reach_point"}) == (
        "Planning a reach point without moving"
    )
    options = chat._options()  # noqa: SLF001
    assert options.model == "claude-opus-5-5"
    assert set(options.allowed_tools) == {f"mcp__axol__{n}" for n in names}


def test_a_robot_without_the_agent_installed_says_so() -> None:
    from almond_axol.agent.chat import _problem

    assert "isn't installed" in _problem(ModuleNotFoundError("claude_agent_sdk"))
    assert "can't reach Claude" in _problem(OSError("Cannot connect to host"))


# -- picking between two finger points ----------------------------------------------


def test_the_two_finger_points_set_the_turn_width_and_opening() -> None:
    from almond_axol.agent.robot import OPEN_MARGIN_M

    # The image's own depth is the floor far below (3 m): the finger points
    # are placed on the plane through the picked middle, not on their depth.
    at = np.array([0.5, 0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 3.0), z=0.2)
    # The overhead depth is the floor far below: the table is in the scene.
    hub.obstacles = lambda: _Obstacles(_table(0.2, (0.5, 0.25)))
    session = _FakeSession()
    tools = _tools(session, hub)
    tools.look("overhead")
    # Two points on one image column: the fingers close along the scene's y.
    side, grasp, width, closing = tools.finger_grasp(
        "overhead", 319.5, 179.5, 319.5, 219.5
    )
    assert side == "left"
    assert width == pytest.approx(_width(179.5, 219.5, 1.0), abs=1e-6)
    assert abs(closing[1]) == pytest.approx(1.0, abs=1e-6)
    x_axis, _y, z_axis = g.quat_axes(grasp.grasp[1])
    assert np.allclose(z_axis, [0, 0, 1], atol=1e-9)
    assert abs(float(x_axis @ [0.0, 1.0, 0.0])) == pytest.approx(1.0, abs=1e-9)
    # The middle pixel's point is the centre.
    assert np.allclose(grasp.point, [0.5, 0.25, 0.2], atol=1e-3)

    out = tools.pick("overhead", 319.5, 179.5, 319.5, 219.5)
    assert out["width_cm"] == pytest.approx(width * 100, abs=0.1)
    # Open a little wider than the object before going in.
    assert session.plan_grips[0] == {
        "left": pytest.approx((width + OPEN_MARGIN_M) / 0.095)
    }
    assert np.allclose(g.quat_axes(session.targets[0][1])[0], x_axis, atol=1e-9)
    assert tools.marked_pair("overhead", 319.5, 179.5, 319.5, 219.5)[:2] == b"\xff\xd8"

    with pytest.raises(AgentError, match="opens only 9.5 cm"):
        tools.pick("overhead", 200.0, 199.5, 440.0, 199.5)
    with pytest.raises(AgentError, match="too close together"):
        tools.pick("overhead", 319.5, 199.5, 320.0, 199.5)
    with pytest.raises(AgentError, match="outside"):
        tools.marked_pair("overhead", 319.5, 199.5, 900.0, 199.5)
    # Without a known stroke, the gripper opens fully.
    session.controller.gripper_joints = None
    session.plan_grips.clear()
    tools.pick("overhead", 319.5, 179.5, 319.5, 219.5)
    assert session.plan_grips[0] == {"left": 1.0}


def test_the_stroke_comes_from_the_urdf() -> None:
    from almond_axol.constants import urdf_path
    from almond_axol.kinematics.gripper_joints import gripper_joints

    parallel = gripper_joints(urdf_path("mobile", gripper="parallel"))
    assert parallel.max_width("left") == pytest.approx(0.095)
    parcel = gripper_joints(urdf_path("mobile", gripper="parcel", jelly="v2"))
    assert parcel.max_width("left") is None


# -- the lift --------------------------------------------------------------------


class _LiftSession(_FakeSession):
    """A robot with a lift: a thread steps the lift toward the autopilot's
    command, as the control loop does."""

    def __init__(self, raised: float = 1.0, stuck: bool = False) -> None:
        from almond_axol.jog.controller import JogError

        super().__init__()
        self.raised = raised
        self.stuck = stuck
        self.autopilot: Any = None
        self.job: Any = None
        session = self

        class _Controller:
            def reach_blocker(self) -> str | None:
                return None

            def attach_reach(self, job: Any) -> None:
                if session.job is not None and session.job.running:
                    raise JogError("A move is already running.")
                session.job = job

            def refresh_tips(self) -> None:
                pass

        self.controller = _Controller()
        self._run = threading.Event()
        self._thread = threading.Thread(target=self._tick, daemon=True)
        self._thread.start()

    def _tick(self) -> None:
        while not self._run.is_set():
            pilot = self.autopilot
            if pilot is not None:
                pilot.base_command(0.0)
                step = pilot.lift_command(0.0)
                if step and not self.stuck:
                    self.raised = min(1.0, max(0.0, self.raised + 0.01 * step))
            time.sleep(0.002)

    def close(self) -> None:
        self._run.set()
        self._thread.join(2)

    def lift_raised(self) -> float | None:
        return self.raised

    def base_speed(self) -> tuple[float, float]:
        return (0.5, 1.0)

    def set_autopilot(self, autopilot: Any) -> None:
        self.autopilot = autopilot

    def clear_autopilot(self, autopilot: Any) -> None:
        if self.autopilot is autopilot:
            self.autopilot = None

    def cancel(self) -> bool:
        self.cancelled += 1
        if self.job is not None and self.job.running and not self.job.stopping:
            self.job.stop()
        return True


def test_set_lift_moves_the_lift_and_waits_and_stop_stops_it() -> None:
    hub = _TableHub(_camera_cloud(_looking_down(np.zeros(3), 1.0), 1.0), z=0.0)
    session = _LiftSession(raised=1.0)
    try:
        tools = RobotTools(lambda: session, hub, sleep=time.sleep)
        out = tools.set_lift(40.0)
        assert out["lift_percent"] == pytest.approx(40.0, abs=2.0)
        assert session.job.status()["state"] == "done"
        assert session.autopilot is None

        # A lift that doesn't move: Stop ends the wait and the job.
        session.stuck = True
        result: dict[str, Any] = {}

        def run() -> None:
            try:
                tools.set_lift(90.0)
            except AgentError as exc:
                result["error"] = str(exc)

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(0.2)
        tools.interrupt()
        worker.join(5)
        assert result["error"] == "Stopped by the operator."
        session.job.join(2)
        assert session.job.status()["state"] == "stopped"
        assert session.autopilot is None
    finally:
        session.close()
    no_lift = _tools(_FakeSession(), hub)
    with pytest.raises(AgentError, match="no lift"):
        no_lift.set_lift(50.0)


def test_set_lift_can_be_called_again_as_soon_as_it_returns() -> None:
    hub = _TableHub(_camera_cloud(_looking_down(np.zeros(3), 1.0), 1.0), z=0.0)
    session = _LiftSession(raised=1.0)
    clear = session.clear_autopilot

    def slow_clear(autopilot: Any) -> None:
        # The job says it is done before it lets go of the lift.
        time.sleep(0.3)
        clear(autopilot)

    session.clear_autopilot = slow_clear  # type: ignore[method-assign]
    try:
        tools = RobotTools(lambda: session, hub, sleep=time.sleep)
        tools.set_lift(60.0)
        assert session.autopilot is None
        out = tools.set_lift(40.0)
        assert out["lift_percent"] == pytest.approx(40.0, abs=2.0)
    finally:
        session.close()


# -- moving the base -----------------------------------------------------------------


class _Nav:
    """The map's navigation as the chat sees it: goals arrive at once."""

    def __init__(self, pose: tuple[float, float, float] | None) -> None:
        self.pose = pose
        self.requests: list[dict[str, Any]] = []
        self.state = "idle"
        self.map = True
        self.block: str | None = None
        self.arrive = True

    def request(self, message: dict[str, Any]) -> str | None:
        self.requests.append(message)
        if message["type"] == "nav-goto":
            if self.block:
                return self.block
            goal = message["targets"][0]
            if self.arrive:
                self.pose = (goal["x"], goal["y"], goal["yaw"])
                self.state = "arrived"
            else:
                self.state = "driving"
        elif message["type"] == "nav-stop":
            self.state = "stopped"
        return None

    def now(self) -> dict[str, Any] | None:
        if not self.map:
            return None
        return {"state": self.state, "message": None, "waypoints": []}


def _nav_chat(tmp_path: Path, nav: _Nav, tools: Any = None, **kw: Any) -> AgentChat:
    return _chat(
        tmp_path,
        tools or RobotTools(lambda: None, None),
        nav_request=nav.request,
        nav_now=nav.now,
        nav_pose=lambda: nav.pose,
        **kw,
    )


@pytest.fixture
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    from almond_axol.agent import chat as chat_module

    monkeypatch.setattr(chat_module, "NAV_POLL_S", 0.001)


def _result(reply: dict[str, Any]) -> Any:
    text = reply["content"][-1]["text"]
    return text if reply.get("is_error") else json.loads(text)


@pytest.mark.usefixtures("fast_polls")
def test_a_short_base_move_asks_to_end_near_where_it_was_sent(tmp_path: Path) -> None:
    """Backing a box out of a shelf: navigation's own tolerance would call a
    16 cm move done 8 cm short."""
    nav = _Nav((1.0, 2.0, 0.0))
    chat = _nav_chat(tmp_path, nav, has_lidar=lambda: True)
    asyncio.run(chat.move_base(-16.0, 0.0, 0.0))
    (short,) = [r for r in nav.requests if r["type"] == "nav-goto"]
    assert short["tolerance_m"] == pytest.approx(chat_module_short_tol())
    nav.requests.clear()
    asyncio.run(chat.move_base(80.0, 0.0, 0.0))
    (far,) = [r for r in nav.requests if r["type"] == "nav-goto"]
    assert "tolerance_m" not in far


def chat_module_short_tol() -> float:
    from almond_axol.agent import chat as chat_module

    return chat_module.SHORT_MOVE_TOLERANCE_M


@pytest.mark.usefixtures("fast_polls")
def test_move_base_drives_relative_to_the_map_pose(tmp_path: Path) -> None:
    nav = _Nav((1.0, 2.0, math.pi / 2))
    chat = _nav_chat(tmp_path, nav, has_lidar=lambda: True)
    out = _result(asyncio.run(chat.move_base(50.0, 20.0, 90.0)))
    goal = nav.requests[-1]["targets"][0]
    # Facing +y: forward is +y, left is -x.
    assert goal["x"] == pytest.approx(0.8) and goal["y"] == pytest.approx(2.5)
    assert goal["yaw"] == pytest.approx(math.pi)
    assert out == {
        "arrived": True,
        "moved_forward_cm": 50.0,
        "moved_left_cm": 20.0,
        "turned_deg": 90.0,
    }

    def error(reply: dict[str, Any]) -> str:
        assert reply["is_error"]
        return reply["content"][0]["text"]

    assert "at most 1 m" in error(asyncio.run(chat.move_base(90.0, 50.0, 0.0)))
    assert "at most 180" in error(asyncio.run(chat.move_base(0.0, 0.0, 200.0)))
    nav.block = "The goal is too close to an obstacle or outside the mapped area."
    assert "too close" in error(asyncio.run(chat.move_base(10.0, 0.0, 0.0)))
    nav.block = None
    # A drive the operator stops ends the call.
    nav.arrive = False

    async def stopped() -> dict[str, Any]:
        task = asyncio.create_task(chat.move_base(30.0, 0.0, 0.0))
        await asyncio.sleep(0.02)
        nav.request({"type": "nav-stop"})
        return await task

    nav.state = "idle"
    reply = asyncio.run(stopped())
    assert reply["is_error"] and "stopped" in reply["content"][0]["text"].lower()
    # No base moves without a lidar, a saved map or a pose on it.
    nav.pose = None
    assert "isn't found" in error(asyncio.run(chat.move_base(10.0, 0.0, 0.0)))
    nav.map = False
    assert "saved map" in error(asyncio.run(chat.move_base(10.0, 0.0, 0.0)))
    no_lidar = _nav_chat(tmp_path, nav, has_lidar=lambda: False)
    assert "no lidar" in error(asyncio.run(no_lidar.move_base(10.0, 0.0, 0.0)))
    assert "no lidar" in error(
        asyncio.run(no_lidar.face_point({"camera": "overhead", "x": 1, "y": 1}))
    )
    assert no_lidar.state()["base_moves"].startswith("This robot has no lidar")
    bare = _chat(tmp_path, RobotTools(lambda: None, None))
    assert "no lidar" in error(asyncio.run(bare.move_base(10.0, 0.0, 0.0)))


class _LostNav(_Nav):
    """A robot lost on the map: nav-find finds it after a few polls, or not."""

    def __init__(self, finds: bool) -> None:
        super().__init__(None)
        self.finds = finds
        self.finding = False
        self.polls = 0

    def request(self, message: dict[str, Any]) -> str | None:
        if message["type"] == "nav-find":
            self.requests.append(message)
            self.finding = True
            return None
        return super().request(message)

    def now(self) -> dict[str, Any] | None:
        out = super().now()
        if self.finding:
            self.polls += 1
            if self.polls >= 3:
                self.finding = False
                if self.finds:
                    self.pose = (1.0, 2.0, 0.0)
                else:
                    out["message"] = (
                        "Couldn't find the robot on the map: the best match is "
                        "54%, and it needs 80%."
                    )
        assert out is not None
        out["finding"] = self.finding
        out["localization"] = {"state": "lost" if self.pose is None else "ok"}
        why = getattr(self, "why", None)
        if why and self.pose is None and not out.get("message"):
            out["message"] = why
        return out


@pytest.mark.usefixtures("fast_polls")
def test_base_moves_find_a_lost_robot_first(tmp_path: Path) -> None:
    nav = _LostNav(finds=True)
    chat = _nav_chat(tmp_path, nav, has_lidar=lambda: True)
    # Lost on the map: the agent can still ask for a move, and sees why.
    nav.why = "Still looking for the robot on the map: the best match is 57%."
    assert chat.state()["base_moves"] == "available"
    assert chat.state()["map"]["found"] is False
    assert chat.state()["map"]["why"] == nav.why
    out = _result(asyncio.run(chat.move_base(20.0, 0.0, 0.0)))
    assert out["arrived"] is True
    kinds = [r["type"] for r in nav.requests]
    assert kinds == ["nav-find", "nav-goto"]
    # Found: no search before the next move.
    asyncio.run(chat.move_base(10.0, 0.0, 0.0))
    assert [r["type"] for r in nav.requests][2:] == ["nav-goto"]

    nav = _LostNav(finds=True)
    nav.request = lambda m, base=nav.request: (  # type: ignore[method-assign]
        nav.requests.append(m) if m["type"] == "nav-goto" else base(m)
    )
    chat = _nav_chat(tmp_path, nav, has_lidar=lambda: True)
    asyncio.run(chat.navigate("bench"))
    assert [r["type"] for r in nav.requests] == ["nav-find", "nav-goto"]

    # Not found: it says why, and drives nowhere.
    nav = _LostNav(finds=False)
    chat = _nav_chat(tmp_path, nav, has_lidar=lambda: True)
    reply = asyncio.run(chat.move_base(20.0, 0.0, 0.0))
    assert reply["is_error"]
    assert "best match is 54%" in reply["content"][0]["text"]
    assert [r["type"] for r in nav.requests] == ["nav-find"]
    reply = asyncio.run(chat.navigate("bench"))
    assert reply["is_error"]
    assert all(r["type"] == "nav-find" for r in nav.requests)


@pytest.mark.usefixtures("fast_polls")
def test_face_point_turns_until_the_point_is_ahead(tmp_path: Path) -> None:
    nav = _Nav((0.0, 0.0, 0.0))
    # The scene is the map's frame; the torso sits 11 cm ahead of the base
    # centre, which the turn is about.
    offset = 0.11

    def torso() -> np.ndarray:
        x, y, yaw = nav.pose
        T = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:2, 3] = (x + c * offset, y + s * offset)
        return np.linalg.inv(T)

    # A camera looking down on a spot 1 m ahead and 1 m to the left.
    spot = np.array([1.0, 1.0, 0.0])
    hub = _TableHub(_camera_cloud(_looking_down(spot, 1.0), 1.0), z=0.0, torso=torso)
    tools = RobotTools(lambda: None, hub)
    tools.look("overhead")
    chat = _nav_chat(tmp_path, nav, tools, has_lidar=lambda: True)
    out = _result(
        asyncio.run(chat.face_point({"camera": "overhead", "x": 319.5, "y": 199.5}))
    )
    want = math.degrees(math.atan2(1.0, 1.0))
    assert nav.pose[2] == pytest.approx(math.radians(want), abs=math.radians(6.0))
    assert abs(out["point_off_straight_ahead_deg"]) <= 6.0
    assert out["turned_deg"] == pytest.approx(math.degrees(nav.pose[2]), abs=0.2)
    # Every goal turns in place.
    for request in nav.requests:
        goal = request["targets"][0]
        assert goal["x"] == pytest.approx(0.0) and goal["y"] == pytest.approx(0.0)


# -- seeing the map ----------------------------------------------------------------


def _room(size: float = 6.0) -> np.ndarray:
    t = np.linspace(0.0, size, 200)
    walls = [
        np.stack([t, np.zeros_like(t)], 1),
        np.stack([t, np.full_like(t, size)], 1),
        np.stack([np.zeros_like(t), t], 1),
        np.stack([np.full_like(t, size), t], 1),
    ]
    xy = np.concatenate(walls)
    return np.concatenate([xy, np.full((len(xy), 1), 1.0)], 1).astype(np.float32)


def test_the_map_picture_shows_the_room_robot_and_waypoints(tmp_path: Path) -> None:
    from almond_axol.agent.render import map_view, pixel_xy

    pose = np.eye(4)
    pose[:2, 3] = (2.0, 3.0)
    img, layout = map_view(
        _room(),
        pose=pose,
        scan=np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
        waypoints=[{"name": "table", "x": 5.0, "y": 5.0, "yaw": 0.0}],
        path=[[2.0, 3.0], [5.0, 5.0]],
    )
    assert img.dtype == np.uint8 and img.shape[2] == 3
    assert layout["grid_m"] >= 1.0
    # The robot's pixel maps back to where it is.
    m = layout["metres_per_pixel"]
    px = 20 + (2.0 - layout["x_range"][0]) / m
    py = 30 + (layout["y_range"][1] - 3.0) / m
    assert pixel_xy(layout, px, py) == pytest.approx((2.0, 3.0), abs=1e-6)
    r, g_, b = img[round(py), round(px)]
    assert b > 150 and r < 80  # the blue robot marker

    nav = _Nav((2.0, 3.0, 0.0))
    snapshot = {
        "points": _room(),
        "pose": pose,
        "state": "ok",
        "source": "office",
        "scan": None,
        "nav": {
            "waypoints": [{"name": "table", "x": 5.0, "y": 5.0, "yaw": 1.0}],
            "path": [],
            "localization": {"state": "ok"},
        },
        "obstacles": None,
    }
    chat = _nav_chat(
        tmp_path, nav, map_snapshot=lambda: snapshot, has_lidar=lambda: True
    )
    reply = asyncio.run(chat.see_map())
    assert reply["content"][0]["type"] == "image"
    info = json.loads(reply["content"][1]["text"])
    assert info["robot"] == {"x_m": 2.0, "y_m": 3.0, "heading_deg": 0.0}
    assert info["waypoints"][0]["name"] == "table"
    assert info["map"] == "office" and info["localization"] == "ok"
    near = json.loads(asyncio.run(chat.see_map(2.0))["content"][1]["text"])
    assert near["x_range"] == [0.0, 4.0]
    gone = _nav_chat(tmp_path, nav, map_snapshot=lambda: None, has_lidar=lambda: True)
    assert "isn't running" in asyncio.run(gone.see_map())["content"][0]["text"]
    blind = _nav_chat(tmp_path, nav, map_snapshot=lambda: None, has_lidar=lambda: False)
    assert "no lidar" in asyncio.run(blind.see_map())["content"][0]["text"]


def test_the_lidar_hub_gives_the_map_pose_and_a_snapshot() -> None:
    from almond_axol.nav.geometry import Pose2D
    from almond_axol.serve.lidar_link import LidarHub

    hub = LidarHub()
    assert hub.nav_pose() is None and hub.map_snapshot() is None
    pose = np.eye(4)
    hub._map = SimpleNamespace(  # noqa: SLF001
        all_points=lambda: _room(), pose=pose, state="mapping", nav=None
    )
    hub._last_scan = (time.monotonic(), np.ones((3, 3), np.float32))  # noqa: SLF001
    snap = hub.map_snapshot()
    assert snap is not None and len(snap["points"]) == len(_room())
    assert snap["source"] is None and snap["nav"] is None and snap["scan"] is not None
    assert hub.nav_pose() is None  # a live map: no driving
    status = SimpleNamespace(state="idle", pose=Pose2D(1.0, 2.0, 0.5))
    hub._map = SimpleNamespace(nav=SimpleNamespace(status=lambda: status))  # noqa: SLF001
    assert hub.nav_pose() == (1.0, 2.0, 0.5)
    status.state = "not localized"
    assert hub.nav_pose() is None


# -- seeing the robot --------------------------------------------------------------


def test_the_robot_drawing_shows_the_urdf_from_three_sides() -> None:
    from almond_axol.agent.render import VIEW_PX, Marker, robot_model, robot_views
    from almond_axol.constants import urdf_path

    model = robot_model(urdf_path("mobile", gripper="parallel"))
    # Thinned well below the meshes' own detail, but still the whole robot.
    assert 2_000 < model.triangles < 60_000
    raised = model.torso(model.lift_q(1.0))[2, 3]
    lowered = model.torso(model.lift_q(0.0))[2, 3]
    assert raised > lowered + 0.3
    q = model.lift_q(0.5)
    tip = model.torso(q)[:3, 3]
    img = robot_views(model, q, markers=[Marker(tip, "L tip", (214, 39, 40))])
    assert img.shape == (VIEW_PX, 3 * VIEW_PX, 3)
    for k in range(3):
        view = img[:, k * VIEW_PX : (k + 1) * VIEW_PX]
        drawn = np.any(np.abs(view.astype(int) - (246, 246, 244)) > 40, axis=2)
        assert drawn.mean() > 0.03, k


def test_without_a_lidar_a_reach_that_drives_the_base_is_refused() -> None:
    at = np.array([0.9, 0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession(short=True)

    def plan_reach(arm: str, *args: Any, **kw: Any) -> dict[str, Any]:
        session._id += 1  # noqa: SLF001
        return {
            "id": session._id,  # noqa: SLF001
            "arms": {arm: {"reachable": True, "positionError": 0.001}},
            "reach": {"lift": 0.5, "liftFrom": 1.0, "base": [0.3, 0.0]},
        }

    session.controller = SimpleNamespace(
        reach_blocker=lambda: None,
        refresh_tips=lambda: None,
        gripper_joints=None,
        plan_reach=plan_reach,
    )
    blind = _tools(session, hub)
    blind.look("overhead")
    with pytest.raises(AgentError, match="only on a robot with a lidar"):
        blind.reach_point("overhead", 319.5, 199.5)
    assert session.moves == []
    seeing = RobotTools(
        lambda: session, hub, grip_s=0.0, sleep=lambda s: None, has_lidar=lambda: True
    )
    seeing.look("overhead")
    out = seeing.reach_point("overhead", 319.5, 199.5)
    assert out["base_moved_cm"] == [30.0, 0.0]


# -- model and effort ---------------------------------------------------------------


def test_the_model_and_effort_are_saved_and_checked(tmp_path: Path) -> None:
    settings = AgentSettings(tmp_path / "agent-settings.json")
    assert settings.get() == {"model": "claude-opus-5-5", "effort": "high"}
    assert settings.save(model="claude-haiku-5-5") == {
        "model": "claude-haiku-5-5",
        "effort": "high",
    }
    assert settings.save(effort="max")["effort"] == "max"
    assert AgentSettings(tmp_path / "agent-settings.json").get() == {
        "model": "claude-haiku-5-5",
        "effort": "max",
    }
    with pytest.raises(ValueError, match="Opus 5.5"):
        settings.save(model="gpt-4")
    with pytest.raises(ValueError, match="effort"):
        settings.save(effort="extreme")
    # A file edited by hand to something unknown falls back to the defaults.
    (tmp_path / "agent-settings.json").write_text('{"model": "x", "effort": 3}')
    assert settings.get() == {"model": "claude-opus-5-5", "effort": "high"}
    labels = [m["label"] for m in AgentSettings.choices()["models"]]
    assert labels == [
        "Fable 5.2", "Opus 5.5", "Sonnet 5.5", "Haiku 5.5",
        "GPT-6.3 Astra", "GPT-6.2 Sol", "GPT-6.1 Terra", "GPT-6 Luna",
    ]  # fmt: skip


def test_a_new_model_applies_from_the_next_message_in_the_same_chat(
    tmp_path: Path,
) -> None:
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    def turn(text: str) -> list[Any]:
        return [
            AssistantMessage(content=[TextBlock(text)], model="m"),
            ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=1,
                is_error=False,
                num_turns=1,
                session_id="s-1",
            ),
        ]

    made: list[Any] = []
    clients: list[_FakeClient] = []

    async def factory(options: Any) -> _FakeClient:
        made.append(options)
        client = _FakeClient(chat, [turn("one"), turn("two"), turn("three")])
        clients.append(client)
        return client

    chat = _chat(tmp_path, RobotTools(lambda: None, None), client_factory=factory)

    async def main() -> None:
        await chat.send("first")
        await _settle(chat)
        await chat.send("second")
        await _settle(chat)
        chat.settings.save(model="claude-sonnet-5-5", effort="low")
        await chat.send("third")
        await _settle(chat)

    asyncio.run(main())
    # One client for the first two messages; a new one for the new model,
    # picking up the same conversation.
    assert len(made) == 2
    assert (made[0].model, made[0].effort, made[0].resume) == (
        "claude-opus-5-5",
        "high",
        None,
    )
    assert (made[1].model, made[1].effort, made[1].resume) == (
        "claude-sonnet-5-5",
        "low",
        "s-1",
    )
    assert clients[0].disconnected and clients[1].queries == ["third"]

    async def reset() -> None:
        await chat.reset()

    asyncio.run(reset())
    assert chat._options().resume is None  # noqa: SLF001


def test_the_panel_changes_the_model_and_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.agent import chat as chat_module
    from almond_axol.serve import app as app_module

    monkeypatch.setattr(chat_module, "SETTINGS_PATH", tmp_path / "s.json")
    with TestClient(app_module.create_app()) as client:
        ok = client.put("/api/agent/settings", json={"model": "claude-haiku-5-5"})
        assert ok.status_code == 200
        assert ok.json() == {"model": "claude-haiku-5-5", "effort": "high"}
        status = client.get("/api/agent/status").json()
        assert status["settings"]["model"] == "claude-haiku-5-5"
        assert status["choices"]["efforts"][-1] == "max"
        bad = client.put("/api/agent/settings", json={"effort": "huge"})
        assert bad.status_code == 422 and "effort" in bad.json()["error"]


def test_the_panel_saves_and_removes_each_providers_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from almond_axol.agent import chat as chat_module
    from almond_axol.serve import app as app_module

    monkeypatch.setattr(chat_module, "KEY_PATH", tmp_path / "agent.json")
    monkeypatch.setattr(chat_module, "SETTINGS_PATH", tmp_path / "s.json")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    claude = "sk-ant-api03-testkey000000000000"
    openai = "sk-proj-testkey0000000000001111"
    with TestClient(app_module.create_app()) as client:
        keys = client.get("/api/agent/status").json()["keys"]
        assert not keys["anthropic"]["configured"] and not keys["openai"]["configured"]
        # Each box takes its own provider's key only.
        wrong = client.put("/api/agent/key", json={"key": claude, "provider": "openai"})
        assert wrong.status_code == 422
        assert wrong.json()["error"] == (
            "That is an Anthropic API key. Paste it in the Anthropic API key box."
        )
        unknown = client.put("/api/agent/key", json={"key": claude, "provider": "x"})
        assert unknown.status_code == 422
        for key, provider in ((claude, "anthropic"), (openai, "openai")):
            ok = client.put("/api/agent/key", json={"key": key, "provider": provider})
            assert ok.status_code == 200, ok.text
        status = client.get("/api/agent/status").json()
        assert status["keys"]["anthropic"]["hint"] == "…0000"
        assert status["keys"]["openai"]["hint"] == "…1111"
        assert status["key"]["provider"] == "anthropic"
        assert claude not in json.dumps(status) and openai not in json.dumps(status)
        # Removing one leaves the other, and the chat moves to a model with a key.
        gone = client.delete("/api/agent/key", params={"provider": "anthropic"})
        assert gone.status_code == 200 and gone.json()["provider"] == "openai"
        status = client.get("/api/agent/status").json()
        assert not status["keys"]["anthropic"]["configured"]
        assert status["keys"]["openai"]["configured"]
        assert status["settings"]["model"].startswith("gpt-")
        assert (
            client.delete("/api/agent/key", params={"provider": "x"}).status_code == 422
        )
        # With no provider named: the chosen model's key.
        assert client.delete("/api/agent/key").status_code == 200
        assert not client.get("/api/agent/status").json()["keys"]["openai"][
            "configured"
        ]


# -- how deep a pick goes, and where the object sits between the fingers -----------


def _gripper_extent(gripper: str, jelly: str, side: str, closed: dict[str, float]):
    """The gripper's meshes in its mount frame: how far the fingers reach
    past the mount, and the X of each mesh's last 2 cm."""
    import yourdfpy

    from almond_axol.constants import urdf_path

    u = yourdfpy.URDF.load(
        str(urdf_path("mobile", gripper=gripper, jelly=jelly)),
        load_meshes=True,
        build_scene_graph=True,
    )
    u.update_cfg(closed)
    graph = u.scene.graph
    mount = np.linalg.inv(graph.get(f"{side}_gripper")[0])
    reach, ends = 0.0, []
    for node in graph.nodes_geometry:
        T, geom = graph.get(node)
        if "wrist_nano" in graph.transforms.parents.get(node, ""):
            continue  # the wrist camera's marker, not a finger
        v = u.scene.geometry[geom].vertices
        p = (mount @ T @ np.c_[v, np.ones(len(v))].T)[:3].T
        # The fingers: meshes near the mount axis that reach 9 to 16 cm out.
        if not (-0.16 < p[:, 2].min() < -0.09 and np.abs(p[:, :2]).max() < 0.08):
            continue
        reach = max(reach, -float(p[:, 2].min()))
        far = p[p[:, 2] < p[:, 2].min() + 0.02]
        ends.append((float(far[:, 0].min()), float(far[:, 0].max())))
    return reach, ends


def test_the_gripper_shapes_match_the_urdf() -> None:
    reach, ends = _gripper_extent(
        "parallel", "v1", "left", {"left_finger_1_joint": 0.0}
    )
    assert reach == pytest.approx(PARALLEL.reach_m, abs=0.002)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        reach, ends = _gripper_extent(
            "parcel", "v2", side, {f"{side}_plate_joint": 0.0}
        )
        assert reach == pytest.approx(PARCEL.reach_m, abs=0.002)
        # The blade is the end farthest off the axis; its inner face is the
        # side nearer the axis.
        blade = max(ends, key=lambda e: abs(e[0] + e[1]))
        inner = min(blade, key=abs)
        assert inner == pytest.approx(PARCEL.jaw_x_m[side], abs=0.002)
        assert math.copysign(1.0, inner) == sign


class _Obstacles:
    def __init__(self, points: np.ndarray) -> None:
        self.points = points


def _table(z: float, centre: tuple[float, float], radius: float = 0.3) -> np.ndarray:
    g = np.arange(-radius, radius, 0.01)
    xx, yy = np.meshgrid(g + centre[0], g + centre[1])
    return np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, z)]


def test_a_pick_goes_down_to_just_above_the_surface_under_the_object() -> None:
    tools = RobotTools(lambda: None, None)
    top = np.array([0.5, 0.2, 0.03])
    up = np.array([0.0, 0.0, 1.0])

    class Hub:
        points: np.ndarray | None = None

        def obstacles(self) -> Any:
            return None if self.points is None else _Obstacles(self.points)

    hub = Hub()
    tools._scene = hub  # noqa: SLF001
    # Nothing seen around it: no guess at a depth that could hit the table.
    with pytest.raises(AgentError, match="can't see the surface"):
        tools.fingers_in(top, up, 0.04)
    # Glasses 3 cm tall on a table: the fingers stop PICK_CLEAR_M above it,
    # with the glasses' own top points and a wall farther off left out.
    glasses = _table(0.03, (0.5, 0.2), radius=0.07)
    wall = np.c_[np.full(40, 0.75), np.full(40, 0.2), np.linspace(0.0, 0.4, 40)]
    hub.points = np.concatenate([_table(0.0, (0.5, 0.2)), glasses, wall])
    assert tools.fingers_in(top, up, 0.04) == pytest.approx(0.03 - PICK_CLEAR_M)
    # A tall object: at most PICK_MAX_IN_M below its top.
    assert tools.fingers_in(top + (0, 0, 0.2), up, 0.04) == PICK_MAX_IN_M
    # The point found is the table itself (through a clear lens): the fingers
    # stop above the table, never below it.
    on_table = np.array([0.5, 0.2, 0.0])
    assert tools.fingers_in(on_table, up, 0.04) == pytest.approx(
        -PICK_CLEAR_M, abs=3e-3
    )
    # The point found a bit below the table (depth noise): still above it.
    assert tools.fingers_in(on_table - (0, 0, 0.01), up, 0.04) < -0.01


def test_the_overhead_depth_finds_the_table_before_the_scene() -> None:
    # The overhead camera sees a table at z = 0.2; the fused scene, with
    # misplaced wrist depth, has a phantom surface 5 cm lower.
    at = np.array([0.5, 0.25, 0.23])
    hub = _TableHub(
        _camera_cloud(_looking_down(np.array([0.5, 0.25, 0.2]), 1.0), 1.0), z=0.2
    )
    hub.obstacles = lambda: _Obstacles(_table(0.15, (0.5, 0.25)))
    tools = _tools(_FakeSession(), hub)
    up = np.array([0.0, 0.0, 1.0])
    assert tools.support_below(at, up, 0.04) == pytest.approx(0.03, abs=3e-3)


def test_the_real_robot_moves_to_no_wrist_camera_pixel() -> None:
    from types import SimpleNamespace

    at = np.array([0.5, 0.25, 0.2])
    hub = _WristHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession()
    tools = _tools(session, hub)
    tools.look("left_arm")
    session.controller._robot = SimpleNamespace(mode="hardware")  # noqa: SLF001
    with pytest.raises(AgentError, match="overhead camera"):
        tools.pick("left_arm", 319.5, 179.5, 319.5, 219.5)
    with pytest.raises(AgentError, match="overhead camera"):
        tools.place("left_arm", 319.5, 199.5, arm="left")
    assert session.moves == []
    # The simulator's wrist cameras are where the model says.
    session.controller._robot = SimpleNamespace(mode="sim")  # noqa: SLF001
    tools.pick("left_arm", 319.5, 179.5, 319.5, 219.5)
    assert session.moves


def test_a_parcel_pick_puts_the_object_against_the_fixed_blade() -> None:
    from types import SimpleNamespace

    from almond_axol.agent.robot import JAW_GAP_M

    at = np.array([0.5, 0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 3.0), z=0.2)
    hub.obstacles = lambda: _Obstacles(_table(0.2, (0.5, 0.25)))
    session = _FakeSession()
    tools = _tools(session, hub)
    tools.look("overhead")
    _side, parallel, width, _ = tools.finger_grasp(
        "overhead", 319.5, 179.5, 319.5, 219.5
    )
    # The parallel gripper: the object in the middle, the tip frame deeper
    # than the fingers by how far they end past it.
    assert np.allclose(parallel.grasp[0][:2], [0.5, 0.25], atol=1e-6)
    tip_in = -PICK_CLEAR_M - (PARALLEL.reach_m - 0.145)
    assert parallel.grasp[0][2] == pytest.approx(0.2 - tip_in, abs=2e-3)

    session.controller.gripper_joints = SimpleNamespace(
        drivers=(("left", "left_plate_joint", 0.0, -math.pi),),
        max_width=lambda side: None,
    )
    _side, parcel, width, closing = tools.finger_grasp(
        "overhead", 319.5, 179.5, 319.5, 219.5
    )
    x_axis = np.asarray(g.quat_axes(parcel.grasp[1])[0])
    # Across: the object's centre sits where its side is JAW_GAP_M from the
    # left blade's inner face (+X in the tip frame).
    centre = float((np.asarray(at) - np.asarray(parcel.grasp[0])) @ x_axis)
    assert centre == pytest.approx(PARCEL.jaw_x_m["left"] - width / 2 - JAW_GAP_M)
    # Down: the plate and blade end 7 mm short of the tip frame, so it goes
    # that much deeper for the same finger depth.
    tip_in = -PICK_CLEAR_M - (PARCEL.reach_m - 0.145)
    assert parcel.grasp[0][2] == pytest.approx(0.2 - tip_in, abs=2e-3)
    # The approach is straight above the grasp.
    assert np.allclose(parcel.approach[0][:2], parcel.grasp[0][:2])


# -- where the jaws stopped, and a close look before a pick --------------------------


class _Clock:
    """A clock that a sleep moves on."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def test_a_pick_from_above_leans_back_when_straight_down_is_out_of_reach() -> None:
    """On the Thor the glasses lay 24 cm onto a desk the base stood against:
    straight down, the pose 10 cm above them was 5 cm out of the arm's
    reach, and leaning back toward the shoulder reaches it."""
    from almond_axol.agent.robot import PICK_TILTS_DEG
    from almond_axol.jog.backends import SimBackend
    from almond_axol.jog.planner import JogPlanner
    from almond_axol.jog.session import JogSession
    from tests.test_jog import _kinematics, _start, _wait
    from tests.test_jog_reach import _Hub

    planner = JogPlanner(_kinematics())
    session = JogSession(SimBackend("mobile"), lambda: planner, rate=200.0)
    thread, stop = _start(session)
    try:
        assert _wait(lambda: session.state()["ready"], 20.0)
        torso = _Hub(session)
        T0 = torso.torso_from_scene()
        for x in (0.45, 0.5, 0.55, 0.6):
            spot = (np.linalg.inv(T0) @ np.array([x, -0.12, 0.35, 1.0]))[:3]
            hub = _TableHub(
                _camera_cloud(_looking_down(spot, 1.0), 1.0, epoch=1),
                z=float(spot[2]),
                torso=torso.torso_from_scene,
                epoch=1,
            )
            tools = RobotTools(lambda: session, hub, grip_s=0.3)
            tools.look("overhead")
            # The points run across the robot (image y), so it can lean
            # back about the fingers' line.
            chosen = tools._finger_grasp(  # noqa: SLF001
                "overhead", 319.5, 179.5, 319.5, 219.5, arm="right"
            )
            z = g.quat_axes(chosen.grasp.grasp[1])[2]
            if z[2] < 0.999:
                break
        else:
            raise AssertionError("every spot was in reach straight down")
        # The gripper leans by one of the steps, back toward the right
        # shoulder (behind the spot), and reaches both poses.
        tilt = math.degrees(math.acos(float(z[2])))
        assert any(abs(tilt - t) < 0.5 for t in PICK_TILTS_DEG[1:]), tilt
        assert z[0] < 0.0, z
        assert tools._in_reach(session, chosen)  # noqa: SLF001
        # Only the gripper turns: the grasp point, the axis the tracker and
        # the lift use, and the fingers' level closing line stay those of
        # the straight-down pick.
        up = np.array([0.0, 0.0, 1.0])
        tools._in_reach = lambda *_a: True  # type: ignore[method-assign]
        straight = tools._finger_grasp(  # noqa: SLF001
            "overhead", 319.5, 179.5, 319.5, 219.5, arm="right"
        )
        assert np.allclose(chosen.grasp.grasp[0], straight.grasp.grasp[0])
        assert np.allclose(chosen.grasp.point, straight.grasp.point)
        assert np.allclose(chosen.grasp.axis, up)
        x = g.quat_axes(chosen.grasp.grasp[1])[0]
        assert np.allclose(x, chosen.closing, atol=1e-6)
        assert abs(float(chosen.closing[2])) < 1e-6
        # The line-up pose is back along the leaned gripper from the grasp.
        back = np.asarray(chosen.grasp.approach[0]) - np.asarray(chosen.grasp.grasp[0])
        assert np.allclose(back / np.linalg.norm(back), z, atol=1e-6)
    finally:
        stop.set()
        thread.join(5)


def test_a_pick_says_whether_the_jaws_stopped_on_something() -> None:
    from almond_axol.agent import hold
    from almond_axol.agent.robot import _holding

    at = hold.empty([])
    unread = _holding(None, 0.02, None, at)
    assert unread["holding"] == "unsure" and "wrist camera" in unread["check"]
    missed = _holding(0.0, 0.03, None, at)
    assert missed["holding"] == "no" and "missed" in missed["check"]
    firm = _holding(0.019, 0.02, 0.019, at)
    assert firm["holding"] == "yes" and "wrist camera" in firm["check"]
    assert firm["jaws_stopped_cm"] == 1.9 and "grip" not in firm
    # A rim 7 mm thick on glasses 7.7 cm wide: look before trusting it ...
    thin = _holding(0.007, 0.077, 0.007, at)
    assert thin["holding"] == "unsure" and "thin edge" in thin["check"]
    # ... and gone once the jaws close on the lift.
    slipped = _holding(0.007, 0.077, 0.003, at)
    assert slipped["holding"] == "no" and "slipped out" in slipped["check"]
    assert slipped["jaws_after_lift_cm"] == 0.3 and "lift" in slipped["lost"]


def test_a_pick_shows_the_wrist_camera_after_the_lift(tmp_path: Path) -> None:
    """The arm hides its gripper from the head camera, so a pick's result
    comes with that arm's wrist camera image, to check the grasp in."""
    tools = RobotTools(lambda: None, None)
    shown: list[str] = []

    def wrist_view(arm: str) -> tuple[bytes, dict[str, Any]]:
        shown.append(arm)
        return b"jpeg", {"camera": f"{arm}_arm", "width": 4, "height": 3}

    tools.wrist_view = wrist_view  # type: ignore[method-assign]
    chat = _chat(tmp_path, tools)
    out = asyncio.run(chat.pick(lambda: {"arm": "right", "holding": True}))
    image, text = out["content"]
    assert image["type"] == "image" and shown == ["right"]
    result = json.loads(text["text"])
    assert "right_arm camera after the lift" in result["wrist_camera"]
    # Without a wrist camera, the result alone.
    tools.wrist_view = lambda arm: None  # type: ignore[method-assign]
    out = asyncio.run(chat.pick(lambda: {"arm": "left", "holding": False}))
    assert [c["type"] for c in out["content"]] == ["text"]


def test_a_grip_waits_until_the_jaws_stop_moving() -> None:
    clock = _Clock()
    session = _FakeSession()
    # The jaws close from open and stop at 0.3 after about half a second.
    session.measured_grip = lambda: (max(0.3, 1.0 - 1.5 * clock.t), None)
    tools = RobotTools(
        lambda: session, None, clock=clock, sleep=clock.sleep, grip_s=0.0
    )
    out = tools.grip("left", 0.0)
    assert out["measured_opening"] == pytest.approx(0.3, abs=0.01)
    assert 0.4 < clock.t < 1.2
    # A robot that doesn't report its grippers: no measured opening.
    session.measured_grip = lambda: (None, None)
    assert "measured_opening" not in tools.grip("left", 0.0)
    # Jaws that never settle: given up on after GRIP_SETTLE_S.
    from almond_axol.agent.robot import GRIP_SETTLE_S

    clock.t = 0.0
    session.measured_grip = lambda: (0.5 + 0.4 * math.sin(clock.t * 40), None)
    tools.grip("left", 0.0)
    assert clock.t == pytest.approx(GRIP_SETTLE_S, abs=0.1)


class _WristHub(_TableHub):
    """The table hub plus a left wrist camera whose frames keep coming."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.wrist_seq = 0

    def latest_cloud(self, slot: str) -> bytes | None:
        if slot != "left_arm":
            return super().latest_cloud(slot)
        self.wrist_seq += 1
        cloud = live_clouds.decode_cloud(self.cloud)
        return live_clouds.encode_cloud(
            cloud.epoch,
            self.wrist_seq // 3,
            0.0,
            "left_arm",
            cloud.K,
            cloud.T_scene_cam,
            cloud.depth,
            cloud.jpeg,
            cloud.image_size,
        )

    def cloud_slots(self) -> list[str]:
        return ["overhead", "left_arm"]


def test_lining_up_stops_short_and_shows_the_wrist_camera() -> None:
    at = np.array([0.5, 0.25, 0.2])
    hub = _WristHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession()
    clock = _Clock()
    tools = RobotTools(lambda: session, hub, clock=clock, sleep=clock.sleep, grip_s=0.0)
    tools.look("overhead")
    jpeg, out = tools.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"
    assert out["camera"] == "left_arm" and out["arm"] == "left"
    # The fingers' closing points are marked on the wrist image, and the
    # next step is grasp, or align on that image.
    assert out["marks"] is not None and "grasp" in out["next"]
    assert "align" in out["next"]
    # One move: the pick's approach pose, turned and open, and no grip.
    _side, grasp, width, _ = tools.finger_grasp("overhead", 319.5, 179.5, 319.5, 219.5)
    assert len(session.moves) == 1
    assert np.allclose(session.moves[0][1], grasp.approach[0], atol=1e-6)
    assert session.grips == []
    assert out["width_cm"] == pytest.approx(width * 100, abs=0.1)
    # It waited for wrist frames taken after the move.
    assert hub.wrist_seq >= 6
    # The wrist image is now the one pick's pixels refer to.
    assert tools.last_look("left_arm").camera == "left_arm"

    # No wrist camera in the scene: it lines up and says to pick as planned.
    hub2 = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    tools2 = RobotTools(lambda: _FakeSession(), hub2, clock=clock, sleep=clock.sleep)
    tools2.look("overhead")
    jpeg, out = tools2.line_up("overhead", 319.5, 179.5, 319.5, 219.5)
    assert jpeg is None and out["wrist_camera"] is None


# -- without internet ----------------------------------------------------------------


def test_without_internet_a_message_fails_at_once(tmp_path: Path) -> None:
    made: list[Any] = []

    async def factory(options: Any) -> Any:
        made.append(options)
        raise AssertionError("the CLI must not start")

    chat = _chat(
        tmp_path,
        RobotTools(lambda: None, None),
        client_factory=factory,
        reachable=lambda: False,
    )

    async def main() -> list[dict[str, Any]]:
        await chat.send("pick up the cup")
        await _settle(chat)
        return list(chat._items)  # noqa: SLF001

    items = asyncio.run(main())
    assert [i["kind"] for i in items] == ["user", "error"]
    assert items[1]["text"] == (
        "The robot can't reach Claude. Check the robot's internet connection."
    )
    assert made == [] and not chat.status()["busy"]


def test_a_slow_reply_says_once_that_it_waits_and_stop_still_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_agent_sdk import AssistantMessage, TextBlock

    from almond_axol.agent import chat as chat_module

    monkeypatch.setattr(chat_module, "WAIT_NOTE_S", 0.05)
    release = asyncio.Event()

    async def slow() -> Any:
        await release.wait()
        return AssistantMessage(content=[TextBlock("done")], model="m")

    async def factory(options: Any) -> _FakeClient:
        return _FakeClient(chat, [[slow], [slow]])

    chat = _chat(tmp_path, RobotTools(lambda: None, None), client_factory=factory)

    async def main() -> list[dict[str, Any]]:
        await chat.send("first")
        await asyncio.sleep(0.3)
        release.set()
        await _settle(chat)
        release.clear()
        await chat.send("second")
        await asyncio.sleep(0.2)
        stopping = asyncio.create_task(chat.stop())
        await asyncio.sleep(0.05)
        release.set()
        await stopping
        await _settle(chat)
        return list(chat._items)  # noqa: SLF001

    items = asyncio.run(main())
    texts = [(i["kind"], i.get("text")) for i in items]
    # One note per message, however long the wait.
    assert texts[:3] == [
        ("user", "first"),
        ("note", "Still waiting for Claude…"),
        ("assistant", "done"),
    ]
    assert texts[3:5] == [("user", "second"), ("note", "Still waiting for Claude…")]
    assert texts[-1] == ("note", "Stopped.")


def test_the_api_address_follows_the_base_url() -> None:
    from almond_axol.agent.chat import api_address

    assert api_address({}) == ("api.anthropic.com", 443)
    assert api_address({"ANTHROPIC_BASE_URL": "https://proxy.example:8443/v1"}) == (
        "proxy.example",
        8443,
    )
    assert api_address({"ANTHROPIC_BASE_URL": "http://10.1.2.3"}) == ("10.1.2.3", 80)


def test_an_address_that_routes_nowhere_fails_within_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from almond_axol.agent import chat as chat_module

    # A port nothing listens on, on this computer: refused at once.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"https://127.0.0.1:{port}")
    start = time.monotonic()
    assert chat_module.can_reach_api(timeout=1.0) is False
    assert time.monotonic() - start < 2.0


def test_a_refused_move_keeps_what_the_planner_saw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pickle

    from almond_axol.agent import robot as agent_robot

    monkeypatch.setattr(agent_robot, "FAILED_MOVES_DIR", tmp_path)
    monkeypatch.setattr(agent_robot, "FAILED_MOVES_KEPT", 2)
    session = _FakeSession(short=True)
    session.controller.current_q = lambda: np.zeros(14)
    session.controller.lift_raised = lambda: 0.99
    session.controller.reach_blocker = lambda: None
    hub = _TableHub(
        _camera_cloud(_looking_down(np.array([0.5, 0.25, 0.2]), 1.0), 1.0), z=0.2
    )
    tools = RobotTools(lambda: session, hub)
    for _ in range(3):
        with pytest.raises(AgentError):
            tools.move_to("left", [0.9, 0.2, 0.1], [1.0, 0.0, 0.0, 0.0], reach=False)
    kept = sorted(tmp_path.glob("*-left.pkl"))
    # Only the newest are kept.
    assert 1 <= len(kept) <= 2
    snap = pickle.loads(kept[-1].read_bytes())
    assert snap["arm"] == "left" and snap["position"] == [0.9, 0.2, 0.1]
    assert snap["lift"] == 0.99 and snap["q"].shape == (14,)
    assert snap["plan"]["arms"]["left"]["reachable"] is False
    assert np.allclose(snap["T_torso_scene"], np.eye(4))


# -- guarded moves on the sim robot (agent/guard.py, agent/track.py) -----------------


class _SimRobot:
    """A Teleop session on the sim backend, its planner and the torso's pose
    in the scene (as the scene hub gives it), running until :meth:`close`."""

    def __init__(self, rate: float = 200.0) -> None:
        from almond_axol.jog.backends import SimBackend
        from almond_axol.jog.planner import JogPlanner
        from almond_axol.jog.session import JogSession
        from tests.test_jog import _kinematics, _start, _wait
        from tests.test_jog_reach import _Hub

        self.planner = JogPlanner(_kinematics())
        self.backend = SimBackend("mobile")
        self.session = JogSession(self.backend, lambda: self.planner, rate=rate)
        self.session.controller._sim_navigation = True  # noqa: SLF001
        self._thread, self._stop = _start(self.session)
        self._holding = threading.Event()

        def hold() -> None:
            # The page, connected and holding nothing.
            while not self._holding.is_set():
                self.session.hold(0.0, 0.0, 0.0, 0)
                time.sleep(0.05)

        self._holder = threading.Thread(target=hold, daemon=True)
        self._holder.start()
        assert _wait(lambda: self.session.state()["ready"], 20.0)
        self.torso = _Hub(self.session)

    def tip(self, arm: str = "left") -> np.ndarray:
        (left, _), (right, _) = self.planner.tips(self.session.current_q())
        return np.asarray(left if arm == "left" else right, np.float64)

    def close(self) -> None:
        self._holding.set()
        self._holder.join(2)
        self._stop.set()
        self._thread.join(5)


def _cube(centre: np.ndarray, half: float, step: float = 0.01) -> np.ndarray:
    r = np.arange(-half, half + 1e-9, step)
    grid = np.stack(np.meshgrid(r, r, r), -1).reshape(-1, 3)
    return np.asarray(centre, np.float64) + grid


class _BoxWorld:
    """The scene hub's part for a box on a table, seen by an overhead camera
    1 m straight above it: its depth, picks on it, and the table top and
    the box as the scene's obstacles. The scene frame is the sim robot's
    world. Setting ``box`` (x, y) slides the box: the depth and the
    obstacles follow."""

    def __init__(self, robot: _SimRobot, top_torso: np.ndarray) -> None:
        self.robot = robot
        self.epoch = 1
        self._seq = 0
        T0 = robot.torso.torso_from_scene()
        top = (np.linalg.inv(T0) @ [*top_torso, 1.0])[:3]
        self.half = 0.025
        self.height = 0.05
        self.table_z = float(top[2]) - self.height
        self.box = np.array(top[:2], np.float64)
        self.camera = _looking_down(top, 1.0)
        self._cache: tuple[Any, Any] | None = None

    def torso_from_scene(self) -> np.ndarray:
        return self.robot.torso.torso_from_scene()

    def cloud_slots(self) -> list[str]:
        return ["overhead"]

    def latest_cloud(self, slot: str) -> bytes | None:
        import cv2

        if slot != "overhead":
            return None
        self._seq += 1
        img = np.full((_H * 2, _W * 2, 3), 120, np.uint8)
        ok, jpeg = cv2.imencode(".jpg", img)
        assert ok
        return live_clouds.encode_cloud(
            self.epoch, self._seq, 0.0, "overhead", _K, self.camera,
            self.depth(), jpeg.tobytes(), (_W * 2, _H * 2),
        )  # fmt: skip

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
        d = direction / np.linalg.norm(direction)
        top = self.table_z + self.height
        p = origin + d * (top - origin[2]) / d[2]
        if np.any(np.abs(p[:2] - self.box) > self.half):
            p = origin + d * (self.table_z - origin[2]) / d[2]
        T = self.torso_from_scene()
        return {
            "type": "pick",
            "hit": {"point": p.tolist(), "normal": [0.0, 0.0, 1.0]},
            "T_torso_scene": T[:3, :4].reshape(-1).tolist(),
        }

    def obstacles(self) -> Any:
        from almond_axol.kinematics.arm_ik import Obstacles

        T = self.torso_from_scene()
        key = (tuple(self.box), tuple(np.round(T[:3, 3], 4)))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        # The table's edge is 15 cm in front of the box.
        gx, gy = np.meshgrid(np.arange(-0.15, 0.3, 0.01), np.arange(-0.3, 0.3, 0.01))
        table = np.c_[
            gx.ravel() + self.box[0],
            gy.ravel() + self.box[1],
            np.full(gx.size, self.table_z),
        ]
        b = np.arange(-self.half, self.half + 1e-9, 0.01)
        bz = np.arange(0.0, self.height + 1e-9, 0.01)
        box = np.stack(np.meshgrid(b, b, bz), -1).reshape(-1, 3)
        box += [self.box[0], self.box[1], self.table_z]
        points = np.concatenate([table, box])
        value = Obstacles(points @ T[:3, :3].T + T[:3, 3], radius=0.005)
        self._cache = (key, value)
        return value

    def depth(self) -> np.ndarray:
        gx = (np.arange(_W) - _K[2]) / _K[0]
        gy = (np.arange(_H) - _K[3]) / _K[1]
        dx, dy = np.meshgrid(gx, gy)
        cam = self.camera[:3, 3]
        z_top = cam[2] - (self.table_z + self.height)
        # Looking down: camera x is scene x, camera y is scene -y.
        x, y = cam[0] + dx * z_top, cam[1] - dy * z_top
        on_box = (np.abs(x - self.box[0]) <= self.half) & (
            np.abs(y - self.box[1]) <= self.half
        )
        return np.where(on_box, z_top, cam[2] - self.table_z).astype(np.float32)

    def pixels(self) -> tuple[float, float, float, float]:
        """Two finger points either side of the box along the scene's x, on
        the shown (640 x 400) image: 3.5 cm from its centre, at its top."""
        cam = self.camera[:3, 3]
        z_top = cam[2] - (self.table_z + self.height)
        out: list[float] = []
        for side in (-1.0, 1.0):
            gx = _K[0] * (self.box[0] + side * 0.035 - cam[0]) / z_top + _K[2]
            gy = _K[1] * -(self.box[1] - cam[1]) / z_top + _K[3]
            out += [(gx + 0.5) * 2 - 0.5, (gy + 0.5) * 2 - 0.5]
        return out[0], out[1], out[2], out[3]


def _guards(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every MoveGuard the agent makes, kept for the test to read."""
    from almond_axol.agent import robot as agent_robot

    made: list[Any] = []
    real = agent_robot.MoveGuard

    def keep(*args: Any, **kw: Any) -> Any:
        guard = real(*args, **kw)
        made.append(guard)
        return guard

    monkeypatch.setattr(agent_robot, "MoveGuard", keep)
    return made


def _cost(guards: list[Any]) -> dict[str, float]:
    """What the guards' checks took on their thread (ms)."""
    samples = [s for g in guards for s in g.cost.samples]
    reads = sum(g.cost.scene_reads for g in guards)
    tracks = sum(g.cost.track_reads for g in guards)
    return {
        "ticks": len(samples),
        "mean_ms": round(1e3 * float(np.mean(samples)), 3) if samples else 0.0,
        "p99_ms": round(1e3 * float(np.percentile(samples, 99)), 3) if samples else 0.0,
        "worst_ms": round(1e3 * max(samples, default=0.0), 3),
        "scene_read_ms": round(
            1e3 * sum(g.cost.scene_s for g in guards) / max(1, reads), 3
        ),
        "track_read_ms": round(
            1e3 * sum(g.cost.track_s for g in guards) / max(1, tracks), 3
        ),
    }


def test_a_move_stops_when_something_appears_in_its_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scene was clear when the move was planned. Part way, a box shows
    up on the path ahead: the guard stops the arm before it gets there and
    the agent reads why."""
    from almond_axol.kinematics.arm_ik import Obstacles

    guards = _guards(monkeypatch)
    robot = _SimRobot()
    try:
        appeared: list[np.ndarray] = []

        class _Hub:
            def torso_from_scene(self) -> np.ndarray:
                return robot.torso.torso_from_scene()

            def obstacles(self) -> Any:
                move = robot.session.controller.running_move()
                if move is not None and not appeared and move[3] > 40:
                    _id, _arm, trajectory, sent = move
                    ahead = trajectory[min(len(trajectory) - 1, sent + 100)]
                    (tip, _), _ = robot.planner.tips(ahead)
                    appeared.append(np.asarray(tip, np.float64))
                if not appeared:
                    return None
                return Obstacles(_cube(appeared[0], 0.02), radius=0.005)

        tools = RobotTools(lambda: robot.session, _Hub(), grip_s=0.2)
        _, down = tools._tip(robot.session, "left")  # noqa: SLF001
        target = [0.3, 0.25, 0.25]
        with pytest.raises(AgentError, match="3D scene shows something") as err:
            tools.move_to("left", target, down, reach=False)
        assert "Look again" in str(err.value)
        assert appeared
        assert robot.session.state()["lastExecution"]["status"] == "stopped"
        # It stopped short of the box and of the target.
        tip = robot.tip()
        assert np.linalg.norm(tip - target) > 0.05
        assert np.linalg.norm(tip - appeared[0]) > 0.03
        assert guards[-1].verdict.kind == "obstacle" and guards[-1].watched > 5
        print("guard cost (obstacle stop):", _cost(guards))
    finally:
        robot.close()


def test_a_pick_still_reaches_an_object_on_a_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the table and the box in the scene, every step of a pick runs
    to the end under its guard: lining up keeps clear of them, and going in
    comes down round the box to just above the table."""
    guards = _guards(monkeypatch)
    robot = _SimRobot()
    try:
        hub = _BoxWorld(robot, np.array([0.3, 0.25, 0.2]))
        tools = RobotTools(lambda: robot.session, hub, grip_s=0.3)
        tools.look("overhead")
        out = tools.pick("overhead", *hub.pixels(), arm="left")
        assert out["steps"][-1].startswith("lifted"), out
        assert "touched" not in out and "object_moved_cm" not in out
        assert [g.verdict for g in guards] == [None] * len(guards)
        assert len(guards) == 3 and all(g.watched > 0 for g in guards)
        # Lining up kept clear of the box and the table; going in didn't.
        assert guards[0].watch.target_m == (0.03, 0.06)
        assert guards[1].watch.touch and guards[1].watch.target_m == (0.08, 0.14)
        # The fingers went down to 6 mm above the table, round the box.
        went = out["steps"][1]
        assert went.startswith("went in, fingers"), out
        assert float(went.split()[3]) == pytest.approx(4.4, abs=0.3), went
        # The guard followed the box in the overhead depth while lining up.
        assert guards[0].cost.track_reads > 0
        print("guard cost (pick):", _cost(guards))
    finally:
        robot.close()


def test_going_down_ends_at_contact_and_a_contact_on_the_way_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sim's made-up touch (jog/touch.py) is a table top. Going down
    onto it ends at the contact, as done. A move that runs into it on the
    way (no scene to plan round it) stops with the reason."""
    from almond_axol.jog.touch import SimTouch, Solid

    guards = _guards(monkeypatch)
    robot = _SimRobot()
    try:
        table_z = 0.15
        slab = Solid(
            np.array([0.3, 0.25, table_z - 0.05]), np.eye(3), np.array([0.2, 0.3, 0.05])
        )
        solids: list[Solid] = []
        robot.backend.touch = SimTouch(robot.planner.tips, lambda: list(solids))

        class _NoScene:
            def obstacles(self) -> None:
                return None

            def torso_from_scene(self) -> None:
                return None

        tools = RobotTools(lambda: robot.session, _NoScene(), grip_s=0.2)
        _, down = tools._tip(robot.session, "left")  # noqa: SLF001
        tools.move_to("left", [0.3, 0.25, table_z + 0.08], down, reach=False)
        solids.append(slab)
        out = tools.move_by("left", 0.0, 0.0, -0.15)
        assert out["touched"] is True
        tip = robot.tip()
        # Stopped at the table top (the fingers end 5 mm past the tip), far
        # above where the move was going.
        assert table_z - 0.02 < tip[2] < table_z + 0.01, tip
        print("contact: tip stopped", round((tip[2] - table_z) * 1000, 1), "mm above")
        assert robot.session.state()["lastExecution"]["status"] == "stopped"
        assert guards[-1].verdict.kind == "contact"

        # Without a scene, a move through the table runs into it and stops.
        solids.clear()
        tools.move_to("left", [0.3, 0.25, table_z + 0.08], down, reach=False)
        solids.append(slab)
        with pytest.raises(AgentError, match="pushed against something"):
            tools.move_to("left", [0.3, 0.15, table_z - 0.05], down, reach=False)
        assert robot.tip()[2] > table_z - 0.03
        assert robot.session.state()["lastExecution"]["status"] == "stopped"
        print("guard cost (contact):", _cost(guards))
    finally:
        robot.close()


def test_the_guard_stops_an_arm_that_sags_toward_the_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A move between surfaces passes a few centimetres over a desk, and its
    plan is clear. On the robot the arm can lag or sag below the plan: the
    guard checks the measured arm against the scene as it was when the move
    started, and stops it before it touches. What lay on the arm where the
    move started is the scene's ghost of the arm, not in the way."""
    from almond_axol.agent.guard import ARM_GAP_M, MoveGuard, Watch
    from almond_axol.kinematics.arm_ik import Obstacles

    robot = _SimRobot()
    try:
        q0 = np.asarray(robot.session.current_q(), np.float64)
        rest_tip = robot.tip("left")
        planner = robot.planner
        # Where the arm will be part way: its tip over the desk.
        over = np.asarray(
            planner.solve(q0, "left", (np.array([0.3, 0.25, 0.2]), np.eye(3))).q,
            np.float64,
        )
        (tip, _), _ = planner.tips(over)
        tip = np.asarray(tip, np.float64)
        desk = _cube(tip - [0.0, 0.0, 0.08], 0.03)
        ghost = _cube(rest_tip, 0.01)

        class _Scene:
            def obstacles(self) -> Any:
                return Obstacles(np.concatenate([desk, ghost]), radius=0.005)

            def torso_from_scene(self) -> None:
                return None

        guard = MoveGuard(robot.session, _Scene(), Watch(arm="left"))
        measured = {"q": q0}
        monkeypatch.setattr(guard, "_measured", lambda: measured["q"])
        trajectory = [q0.astype(np.float32), over.astype(np.float32)]
        monkeypatch.setattr(
            robot.session.controller,
            "running_move",
            lambda: (1, "left", trajectory, 1),
        )
        # At the start, next to the ghost: nothing to stop for.
        assert guard.tick() is None
        # On its plan over the desk, 5 cm clear: still nothing.
        measured["q"] = over
        assert guard._arm_check(("left",)) is None  # noqa: SLF001
        # Sagged: the desk's edge is right under the forearm.
        kin = planner.kinematics
        a, b, r, _hand = kin.capsules(over[kin.indices("left")], "left")
        k = int(np.argmax(r))
        sag = ((a[k] + b[k]) / 2 - [0.0, 0.0, r[k] + ARM_GAP_M / 2])[None]
        guard._at_start = Obstacles(np.concatenate([desk, sag]), radius=0.005)  # noqa: SLF001
        verdict = guard._arm_check(("left",))  # noqa: SLF001
        assert verdict is not None and verdict.kind == "obstacle"
        assert "left arm came" in verdict.message
        # A move meant to touch is left to the contact check.
        touching = MoveGuard(robot.session, _Scene(), Watch(arm="left", touch=True))
        monkeypatch.setattr(touching, "_measured", lambda: measured["q"])
        touching._at_start = guard._at_start  # noqa: SLF001
        assert touching.tick() is None
    finally:
        robot.close()


def test_lining_up_follows_an_object_that_moved_a_little_and_stops_for_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the gripper comes to line up, the box slides 2 cm: the move is
    planned again and ends over the box's new place. When it slides 4.5 cm
    instead, the move stops and the agent is told."""
    guards = _guards(monkeypatch)
    robot = _SimRobot()
    try:
        hub = _BoxWorld(robot, np.array([0.3, 0.25, 0.2]))
        tools = RobotTools(lambda: robot.session, hub, grip_s=0.2)
        start = hub.box.copy()

        def slide(by: tuple[float, float]) -> None:
            def push() -> None:
                end = time.monotonic() + 10
                while time.monotonic() < end:
                    move = robot.session.controller.running_move()
                    if move is not None and move[3] > 20:
                        hub.box = start + by
                        return
                    time.sleep(0.005)

            threading.Thread(target=push, daemon=True).start()

        tools.look("overhead")
        pixels = hub.pixels()
        _side, grasp, _w, _ = tools.finger_grasp("overhead", *pixels, arm="left")
        slide((0.02, 0.0))
        _jpeg, out = tools.line_up("overhead", *pixels, arm="left")
        moved = np.asarray(out["object_moved_cm"]) / 100.0
        assert np.linalg.norm(moved - [0.02, 0.0, 0.0]) < 0.006, moved
        assert any(g.verdict and g.verdict.kind == "follow" for g in guards)
        # Lined up over the box's new place (it slid along the torso's x).
        want = np.asarray(grasp.approach[0]) + [0.02, 0.0, 0.0]
        assert np.linalg.norm(robot.tip() - want) < 0.01, (robot.tip(), want)

        # Back to rest with the box where it was, a new look, a bigger slide.
        tools.rest()
        hub.box = start.copy()
        tools.look("overhead")
        slide((0.045, 0.0))
        with pytest.raises(AgentError, match="object moved 4"):
            tools.line_up("overhead", *pixels, arm="left")
        assert robot.session.state()["lastExecution"]["status"] == "stopped"
        assert guards[-1].verdict.kind == "moved"
        print("guard cost (tracking):", _cost(guards))
    finally:
        robot.close()


def test_a_window_of_the_depth_matches_the_whole_decode() -> None:
    """The guard's follow reads a few rows of the overhead depth; they are
    the same numbers the full decode gives."""
    rng = np.random.default_rng(3)
    depth = rng.uniform(0.3, 4.0, (_H, _W)).astype(np.float32)
    depth[rng.random((_H, _W)) < 0.1] = 0.0
    msg = live_clouds.encode_cloud(
        3, 9, 1.5, "overhead", _K, _looking_down(np.zeros(3), 1.0), depth,
        b"\xff\xd8", (_W * 2, _H * 2),
    )  # fmt: skip
    whole = live_clouds.decode_cloud(msg)
    info = live_clouds.cloud_info(msg)
    assert (info.epoch, info.seq, info.slot, info.grid) == (3, 9, "overhead", (_W, _H))
    window = live_clouds.cloud_depth_window(msg, (40, 90), (100, 180))
    assert window.shape == (50, 80)
    assert np.allclose(window, whole.depth[40:90, 100:180], atol=1e-6)
    assert live_clouds.cloud_depth_window(msg, (10, 10), (0, 5)).size == 0


def test_a_slowed_move_takes_longer_on_the_same_path() -> None:
    from almond_axol.jog.controller import _slowed

    path = [np.full(14, i / 10.0, np.float32) for i in range(11)]
    slow = _slowed(path, 0.25)
    assert len(slow) == 41
    assert np.allclose(slow[0], path[0]) and np.allclose(slow[-1], path[-1])
    steps = np.diff(np.asarray(slow)[:, 0])
    assert np.allclose(steps, 0.025, atol=1e-6)
    assert len(_slowed(path[:1], 0.25)) == 1


# -- visual servoing (almond_axol/servo) ---------------------------------------------


class _Servo:
    """The servo runner's part the agent uses: records each servo and ends it
    with ``outcome``, putting the fake session's tip on the goal when done."""

    def __init__(self, session: _FakeSession, outcome: str = "done") -> None:
        self.session = session
        self.outcome = outcome
        self.runs: list[dict[str, Any]] = []
        self.missing: str | None = None
        self.prompts: list[Any] = []
        self.followed = [0.0, 0.0, 0.0]

    def unavailable(self, *, sim: bool) -> str | None:
        return self.missing

    def find(self, packet: Any, prompt: Any, **kw: Any) -> Any:
        """A part 2 cm wide and 5 cm long, where the hub's table is."""
        from almond_axol.servo.types import TargetEstimate

        self.prompts.append(prompt)
        return TargetEstimate(
            seq=1, t=0.0, found=True, confidence=0.9, box=[300, 190, 340, 210],
            top=[0.5, 0.25, 0.22], normal=[0, 0, 1], grasp_axis=[1, 0, 0],
            width_m=0.02, length_m=0.05,
        )  # fmt: skip

    def run(self, session, arm, camera, prompt, target, **kw: Any) -> Any:
        from almond_axol.servo.control import ServoResult

        self.runs.append(
            {"arm": arm, "camera": camera, "prompt": prompt, "target": target, **kw}
        )
        if self.outcome == "done" and target.pose is not None:
            self.session.tip = {
                "position": [
                    float(v) + by
                    for v, by in zip(target.pose[0], self.followed, strict=True)
                ],
                "quaternion": [0.0, 0.0, 0.0, 1.0],
            }
        messages = {
            "done": "The gripper is lined up on the object.",
            "lost": "Lost sight of the object for 1.5 s. Look again.",
            "stopped": "Stopped by the operator.",
            "failed": "Visual servoing needs SAM 3.",
        }
        return ServoResult(
            self.outcome, messages[self.outcome], error_m=0.002, shift_m=0.012,
            duration_s=2.0,
        )  # fmt: skip


def _servo_tools(outcome: str = "done") -> tuple[RobotTools, _FakeSession, _Servo]:
    at = np.array([0.5, 0.25, 0.2])
    hub = _TableHub(_camera_cloud(_looking_down(at, 1.0), 1.0), z=0.2)
    session = _FakeSession()
    servo = _Servo(session, outcome)
    tools = RobotTools(
        lambda: session, hub, grip_s=0.0, sleep=lambda s: None, servo=servo
    )
    tools.look("overhead")
    return tools, session, servo


def test_a_pick_goes_in_with_the_servo_watching_the_object() -> None:
    tools, session, servo = _servo_tools()

    def guard(status: Any) -> None:
        return None

    tools.servo_guards.append(guard)
    out = tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    # The servo brings the gripper to just above the object. The way down from
    # there is the guarded move that ends at a touch.
    zs = [m[1][2] for m in session.moves]
    tip_in = -PICK_CLEAR_M - (PARALLEL.reach_m - 0.145)
    down = 0.2 - tip_in
    assert np.allclose(zs, [0.2 + STANDOFF_M, down, down + LIFT_M], atol=2e-3)
    (run,) = servo.runs
    assert run["arm"] == "left" and run["camera"] == "overhead"
    assert run["until"] == "aligned" and guard in run["guards"]
    # The prompt is the two points' middle, in the camera image's pixels
    # (the image is shown at its own size here).
    assert np.allclose(run["prompt"].point, (319.5, 199.5))
    assert np.allclose(run["target"].approach, [0, 0, 1], atol=1e-6)
    above = down + feel.SLOW_UNKNOWN_M
    assert np.allclose(run["target"].pose[0], [0.5, 0.25, above], atol=2e-3)
    assert np.allclose(run["target"].pose[1][:, 2], [0, 0, 1], atol=1e-6)
    steps = " ".join(out["steps"])
    assert "watching the overhead camera" in steps
    assert "following the object 1.2 cm" in steps
    assert out["servo"]["result"] == "done"


@pytest.mark.parametrize("by", [(0.01, -0.02, 0.004), (0.05, 0.02, 0.0)])
def test_a_pick_goes_down_where_the_servo_followed_the_object(by: Any) -> None:
    tools, session, servo = _servo_tools()
    servo.followed = list(by)
    tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    # Across with the object; the height is the plan's, for the touch to settle.
    _up, down, lift = (np.asarray(m[1]) for m in session.moves)
    above = servo.runs[0]["target"].pose[0]
    want = np.asarray(above) + [by[0], by[1], -feel.SLOW_UNKNOWN_M]
    assert np.allclose(down, want, atol=1e-6)
    assert np.allclose(lift[:2], want[:2], atol=1e-6)


def test_what_the_servo_followed_is_counted_once() -> None:
    tools, session, _servo = _servo_tools()
    track = type("T", (), {"applied": np.array([0.002, 0.0, 0.0])})()
    chosen = tools._finger_grasp("overhead", 299.5, 199.5, 339.5, 199.5, arm="left")  # noqa: SLF001
    chosen = dataclasses.replace(chosen, track=track)
    for by, kept in (([0.01, 0.0, 0.0], True), ([0.05, 0.0, 0.0], False)):
        tools._servo.followed = by  # noqa: SLF001
        session.tip = {
            "position": list(chosen.grasp.approach[0]),
            "quaternion": [0.0, 0.0, 0.0, 1.0],
        }
        was = track.applied.copy()
        camera, prompt = tools._overhead_servo("overhead", 319.5, 199.5)  # noqa: SLF001
        _did, after = tools._servo_in(  # noqa: SLF001
            session, "left", camera, prompt, chosen, None, was
        )
        # Where the way down goes: the pick's place and what the track says
        # was followed, together the one movement.
        goes = np.asarray(after.grasp.grasp[0]) + (track.applied if kept else 0.0)
        assert (after.track is track) is kept
        assert np.allclose(goes, np.asarray(chosen.grasp.grasp[0]) + was + by)


def test_a_pick_without_a_servo_moves_in_as_planned() -> None:
    tools, session, servo = _servo_tools("failed")
    tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert len(session.moves) == 3  # the servo couldn't start: planned
    servo.missing = "No SAM 3."
    session.moves.clear()
    tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert len(session.moves) == 3 and len(servo.runs) == 1


def test_a_servo_that_loses_the_object_or_is_stopped_ends_the_pick() -> None:
    tools, session, _servo = _servo_tools("lost")
    with pytest.raises(AgentError, match="on its way in, open.*Lost sight"):
        tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)
    assert len(session.moves) == 1 and session.grips == []  # never closed
    tools, session, _servo = _servo_tools("stopped")
    with pytest.raises(AgentError, match="Stopped"):
        tools.pick("overhead", 299.5, 199.5, 339.5, 199.5)


def test_servo_to_follows_a_pixel_a_box_or_words() -> None:
    tools, session, servo = _servo_tools()
    out = tools.servo_to("overhead", x=299.5, y=199.5, standoff_cm=8)
    run = servo.runs[-1]
    assert out["arm"] == "left" and out["result"] == "done" and out["ok"]
    assert out["target_moved_cm"] == 1.2 and out["off_by_cm"] == 0.2
    assert np.allclose(servo.prompts[0].point, (299.5, 199.5))
    # The fingertips 8 cm above its top; they end 5 mm past the tip frame.
    assert np.allclose(run["target"].pose[0], [0.5, 0.25, 0.22 + 0.08 + 0.005])
    # Planned first, 10 cm above it, and then followed by what was found there.
    assert session.moves[0][1][2] == pytest.approx(0.22 + STANDOFF_M + 0.005)
    assert run["prompt"].box == (300, 190, 340, 210)
    tools.servo_to("overhead", box=(280, 180, 340, 220))
    assert servo.prompts[-1].box == pytest.approx((280, 180, 340, 220))
    tools.servo_to("overhead", text="red block", arm="right")
    assert servo.prompts[-1].text == "red block"
    with pytest.raises(AgentError, match="outside"):
        tools.servo_to("overhead", x=900, y=10)
    with pytest.raises(AgentError, match="until"):
        tools.servo_to("overhead", x=10, y=10, until="never")
    with pytest.raises(AgentError, match="approach is one of"):
        tools.servo_to("overhead", x=10, y=10, approach="sideways")
    with pytest.raises(AgentError, match="can't feel contact"):
        tools.servo_to("overhead", x=10, y=10, until="contact")
    servo.missing = "Visual servoing needs SAM 3."
    with pytest.raises(AgentError, match="needs SAM 3"):
        tools.servo_to("overhead", x=10, y=10)
    with pytest.raises(AgentError, match="no visual servo"):
        RobotTools(lambda: _FakeSession(), None).servo_to("overhead", x=10, y=10)


def test_the_servo_tool_runs_from_the_chat(tmp_path: Path) -> None:
    tools, _session, servo = _servo_tools()
    chat = _chat(tmp_path, tools)
    tool = next(t for t in server_tools(chat) if t.name == "servo_to")
    assert tool.input_schema["required"] == ["camera"]
    args = {"camera": "overhead", "box": [280, 180, 340, 220], "approach": "front",
            "standoff_cm": 4, "offset_cm": [0, 0, 2]}  # fmt: skip
    out = _result(asyncio.run(chat.servo_to(args, "left")))
    assert out["result"] == "done"
    assert servo.prompts[-1].box == pytest.approx((280, 180, 340, 220))
    tip = servo.runs[-1]["target"].pose[0]
    assert np.allclose(tip, [0.5 - 0.04 - 0.005, 0.25, 0.22 + 0.02])
    reply = asyncio.run(chat.servo_to({"camera": "overhead"}, None))
    assert reply.get("is_error")
    assert tool_label("servo_to", {"arm": "left"}) == "Following with the left gripper"
    assert (
        tool_label("servo_to", {"text": "red block"})
        == "Following red block with a gripper"
    )
