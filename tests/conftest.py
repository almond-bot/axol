from __future__ import annotations

import ctypes
import gc
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from almond_axol.vr.models import VRFrame, VRPose, VRPosition, VRQuaternion
from tests.safety_isolation import NoBrain, NoSafetyBoard

# A test process above this (MB) after a module drops its compiled solvers.
_MEMORY_LIMIT_MB = 2000


def _resident_mb() -> float:
    """This process's memory in use (0 where /proc doesn't say)."""
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return 0.0
    return next(
        (int(x.split()[1]) / 1024 for x in status.splitlines() if x[:6] == "VmRSS:"),
        0.0,
    )


@pytest.fixture(autouse=True, scope="module")
def _give_memory_back() -> Iterator[None]:
    """Keep a test process from growing until the system kills it.

    JAX keeps every function it compiles, and a module that builds many IK
    solvers leaves up to 3 GB behind.
    """
    yield
    jax = sys.modules.get("jax")
    if jax is None or _resident_mb() < _MEMORY_LIMIT_MB:
        return
    jax.clear_caches()
    gc.collect()
    # glibc keeps freed memory for itself until asked.
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)


@pytest.fixture(autouse=True)
def _ctrl_c_as_it_was() -> Iterator[None]:
    """Put Ctrl-C's handler back. Some commands leave it at the system's
    default when they end, and the next test that sends itself a Ctrl-C then
    kills the whole test process."""
    before = signal.getsignal(signal.SIGINT)
    yield
    if (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGINT) is not before
    ):
        signal.signal(signal.SIGINT, before)


@pytest.fixture(autouse=True)
def _isolated_libsurvive_config(tmp_path, monkeypatch) -> None:
    """Keep survive-cli launches in tests from creating ~/.config/libsurvive."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))


@pytest.fixture(autouse=True)
def _isolated_joint_zero_record(tmp_path, monkeypatch) -> None:
    """Keep zeroing tests from writing ~/.almond/joint_zero.json."""
    from almond_axol.robot import joint_zero

    monkeypatch.setattr(
        joint_zero, "default_path", lambda: tmp_path / "joint_zero.json"
    )


@pytest.fixture(autouse=True)
def _no_motorized_head(monkeypatch) -> None:
    """The robot's model without the motorized head, whatever this host has."""
    monkeypatch.setenv("AXOL_HEAD", "0")


@pytest.fixture(autouse=True)
def _isolated_agent_moves(tmp_path, monkeypatch) -> None:
    """Keep the robot agent's moves out of ~/.almond/agent."""
    from almond_axol.agent import robot as agent_robot

    monkeypatch.setattr(agent_robot, "MOVES_DIR", tmp_path / "agent-moves")
    monkeypatch.setattr(
        agent_robot, "FAILED_MOVES_DIR", tmp_path / "agent-failed-moves"
    )
    monkeypatch.setattr(agent_robot, "GRIP_CLOSED_PATH", tmp_path / "grip-closed.json")
    monkeypatch.setattr(agent_robot, "OFFSETS_PATH", tmp_path / "line-up-offsets.jsonl")
    monkeypatch.setattr(agent_robot, "HEIGHTS_PATH", tmp_path / "table-heights.json")
    monkeypatch.setattr(
        agent_robot, "CORRECTIONS_PATH", tmp_path / "height-corrections.json"
    )


@pytest.fixture(autouse=True)
def _no_robot_record(tmp_path, monkeypatch) -> None:
    """Keep the robot ID out of ~/.almond, and bring-up off the network."""
    from almond_axol.robot import robot_id
    from almond_axol.rt import robot as rt_robot

    monkeypatch.setattr(robot_id, "ROBOT_PATH", tmp_path / "robot.json")
    monkeypatch.setattr(rt_robot, "_download_calibration", lambda _hub: None)


@pytest.fixture(autouse=True)
def _no_live_safety_link(monkeypatch) -> None:
    """Keep apps built by tests off the real lift bus.

    The server's safety link connects on its own whenever the lift bus is up,
    so on a robot (or with a virtual bus named like one) every ``create_app``
    would open a real proxy and poll the board. Tests that exercise the link
    patch ``app.SafetyLink`` themselves, which overrides this.
    """
    from almond_axol.serve import app as app_module

    monkeypatch.setattr(app_module, "SafetyLink", NoSafetyBoard)
    # The Axol Brain's link connects on its own too, on the head's bus.
    monkeypatch.setattr(app_module, "BrainLink", NoBrain)


@pytest.fixture
def frame_factory() -> Callable[..., VRFrame]:
    def make(**overrides: object) -> VRFrame:
        pose = VRPose(
            position=VRPosition(x=0.0, y=0.0, z=0.0),
            quaternion=VRQuaternion(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        values: dict[str, object] = {
            "l_ee": pose,
            "r_ee": pose.model_copy(deep=True),
            "l_elbow": VRPosition(x=0.0, y=0.0, z=0.0),
            "r_elbow": VRPosition(x=0.0, y=0.0, z=0.0),
        }
        values.update(overrides)
        return VRFrame(**values)  # type: ignore[arg-type]

    return make


@pytest.fixture(autouse=True)
def _arm_searches_take_their_time(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The arm planner's searches end by the clock. Give them several times
    as long here, so a busy machine finds what an idle one does
    (``@pytest.mark.real_budgets`` keeps a robot's limits)."""
    if request.node.get_closest_marker("real_budgets") is not None:
        return
    from almond_axol.jog import controller, two_arms

    for module, name, seconds in (
        (controller, "PLAN_BUDGET_S", 12.0),
        (controller, "OTHER_ARM_BUDGET_S", 3.0),
        (controller, "REACH_BUDGET_S", 6.0),
        (controller, "REQUEST_S", 18.0),
        (controller, "ROUTE_BUDGET_S", 12.0),
        (controller, "ROUTE_LIFT_BUDGET_S", 3.0),
        (two_arms, "BOTH_BUDGET_S", 30.0),
    ):
        monkeypatch.setattr(module, name, seconds)
