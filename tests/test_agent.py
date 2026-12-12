"""The robot agent (almond_axol/agent): its pick math, robot actions and chat.

The robot actions run on the sim robot (a real Teleop session on the sim
backend) with a synthetic camera looking down at a table top, so a pixel the
agent picks becomes a gripper move that ends on that spot. The chat runs
against a fake Agent SDK client that replays what Claude Code sends; no
request goes to Claude.
"""

from __future__ import annotations

import asyncio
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

from almond_axol.agent import grasp as g
from almond_axol.agent.chat import AgentChat, AgentKeys, server_tools, tool_label
from almond_axol.agent.robot import (
    LIFT_M,
    PICK_DEPTH_M,
    STANDOFF_M,
    AgentError,
    RobotTools,
)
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
        self.grips: list[tuple[str, float]] = []
        self.cancelled = 0
        self._id = 0
        self._last: dict[str, Any] | None = None
        self.tip = {"position": [0.3, 0.2, 0.4], "quaternion": [0.0, 0.0, 0.0, 1.0]}
        # No lift or base to reach further with.
        self.controller = SimpleNamespace(
            reach_blocker=lambda: "No lift.", refresh_tips=lambda: None
        )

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
        ((arm, (position, _q)),) = targets.items()
        self._pending = (arm, list(position))
        error = 0.05 if self.short else 0.001
        return {
            "id": self._id,
            "arms": {arm: {"reachable": not self.short, "positionError": error}},
        }

    def execute(self, plan_id: int) -> dict[str, Any]:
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
    out = tools.pick("overhead", 319.5, 199.5)
    assert out["arm"] == "left"
    zs = [m[1][2] for m in session.moves]
    assert np.allclose(
        zs, [0.2 + STANDOFF_M, 0.2 - PICK_DEPTH_M, 0.2 - PICK_DEPTH_M + LIFT_M]
    )
    assert np.allclose(session.moves[0][1][:2], [0.5, 0.25], atol=1e-6)
    assert [o for _, o in session.grips] == [0.0]
    assert out["steps"][-1].startswith("lifted")
    # Placing comes down 2 cm over the spot, opens, and backs off.
    session.moves.clear()
    tools.place("overhead", 319.5, 199.5, arm="left")
    assert np.allclose([m[1][2] for m in session.moves], [0.32, 0.22, 0.32])
    assert session.grips[-1] == ("left", 1.0)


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
        out = tools.pick("overhead", 319.5, 199.5, arm="left")
        assert out["steps"][-1].startswith("lifted"), out
        tip = planner.tips(session.current_q())[0][0]
        in_scene = (np.linalg.inv(torso.torso_from_scene()) @ [*tip, 1.0])[:3]
        want = spot + (0.0, 0.0, LIFT_M - PICK_DEPTH_M)
        assert np.linalg.norm(in_scene - want) < 0.02, (in_scene, want)
        assert session.state()["grip"][0] < 0.05
        assert tools.rest()["done"]
    finally:
        holding.set()
        holder.join(2)
        stop.set()
        thread.join(5)


# -- the API key ---------------------------------------------------------------------------


def test_the_key_is_saved_for_its_owner_only_and_never_shown(tmp_path: Path) -> None:
    keys = AgentKeys(tmp_path / "agent.json", env={})
    assert keys.status() == {"configured": False, "source": None, "hint": None}
    with pytest.raises(ValueError, match="sk-ant-"):
        keys.save("hello")
    keys.save("  sk-ant-api03-abcdefghijklmnop1234  ")
    assert keys.key() == "sk-ant-api03-abcdefghijklmnop1234"
    assert keys.status() == {"configured": True, "source": "saved", "hint": "…1234"}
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
    assert messages[-1] == {"type": "status", "busy": False, "key": chat.keys.status()}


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
        "robot_state", "look", "pick", "place", "reach_point",
        "move_gripper", "set_gripper", "go_to_rest", "navigate",
    ]  # fmt: skip
    assert (
        tool_label("mcp__axol__pick", {"arm": "left"})
        == "Picking with the left gripper"
    )
    assert (
        tool_label("set_gripper", {"arm": "right", "opening": 0})
        == "Closing the right gripper"
    )
    assert tool_label("navigate", {"waypoint": "Kitchen"}) == "Driving to Kitchen"
    options = chat._options()  # noqa: SLF001
    assert options.model == "claude-opus-5-5"
    assert set(options.allowed_tools) == {f"mcp__axol__{n}" for n in names}


def test_a_robot_without_the_agent_installed_says_so() -> None:
    from almond_axol.agent.chat import _problem

    assert "isn't installed" in _problem(ModuleNotFoundError("claude_agent_sdk"))
    assert "can't reach Claude" in _problem(OSError("Cannot connect to host"))
