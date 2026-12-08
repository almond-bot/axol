"""The robot lent to the agent outside an operation (``OperationRunner.hold_hardware``)."""

from __future__ import annotations

import pytest

from almond_axol.serve import runner
from tests.test_runner_lifecycle import _RobotLink, _Thread


class _JellyLink:
    def __init__(self, *, release_error: bool = False) -> None:
        self.released = 0
        self.reacquired = 0
        self.release_error = release_error

    def release(self) -> None:
        self.released += 1
        if self.release_error:
            raise RuntimeError("Jelly did not let go")

    def reacquire(self) -> None:
        self.reacquired += 1


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch) -> list[_Thread]:
    """Threads the runner starts, not run."""
    started: list[_Thread] = []

    def make(*args: object, **kwargs: object) -> _Thread:
        thread = _Thread(*args, **kwargs)
        started.append(thread)
        return thread

    monkeypatch.setattr(runner.threading, "Thread", make)
    return started


def test_a_hold_lends_the_links_and_keeps_operations_out(threads) -> None:
    link, jelly = _RobotLink(), _JellyLink()
    operation = runner.OperationRunner(link, jelly_link=jelly)
    hold = operation.hold_hardware("The agent")
    assert (link.released, jelly.released) == (1, 1)
    assert (hold.robot, hold.jelly) == (True, True)
    assert operation.holder() == "The agent"
    assert operation.is_running()
    # The bus stall watch runs while the hold is out.
    assert [t.target for t in threads] == [operation._watch_hold_stall]

    text = runner.held_text("The agent")
    assert text == (
        "The agent is using the robot. Press Turn off robot on the Agent page, "
        "then try again."
    )
    with pytest.raises(RuntimeError, match="The agent is using the robot"):
        operation.start("teleop", {})
    with pytest.raises(RuntimeError, match="The agent is using the robot"):
        operation.hold_hardware("The agent")

    assert operation.release_hardware(hold) is None
    assert (link.reacquired, jelly.reacquired) == (1, 1)
    assert operation.holder() is None
    assert not operation.is_running()
    # Releasing twice gives nothing back twice.
    assert operation.release_hardware(hold) is None
    assert (link.reacquired, jelly.reacquired) == (1, 1)


def test_a_hold_without_the_arms_leaves_the_robot_link(threads) -> None:
    link = _RobotLink()
    operation = runner.OperationRunner(link)
    hold = operation.hold_hardware("The agent", robot=False)
    assert link.released == 0
    assert not hold.robot
    assert threads == []
    operation.release_hardware(hold)
    assert link.reacquired == 0


def test_a_hold_is_refused_while_the_robot_is_locked_out(threads) -> None:
    operation = runner.OperationRunner(_RobotLink())
    operation._hardware_cleanup_uncertain = True
    with pytest.raises(RuntimeError, match="The robot is locked out"):
        operation.hold_hardware("The agent")
    assert operation.holder() is None


def test_a_link_that_does_not_let_go_gives_back_what_it_took(threads) -> None:
    link, jelly = _RobotLink(), _JellyLink(release_error=True)
    operation = runner.OperationRunner(link, jelly_link=jelly)
    with pytest.raises(RuntimeError, match="Jelly did not let go"):
        operation.hold_hardware("The agent")
    assert link.reacquired == 1
    assert operation.holder() is None
    assert not operation.is_running()


def test_motors_not_shown_off_lock_the_robot_out(threads, monkeypatch) -> None:
    link = _RobotLink()
    operation = runner.OperationRunner(link)
    hold = operation.hold_hardware("The agent")
    monkeypatch.setattr(
        runner,
        "prove_motors_torque_free",
        lambda robot_link, power_lost: "The left arm's motors still hold torque",
    )
    message = operation.release_hardware(hold, cleanup_uncertain=True)
    assert message == (
        "The left arm's motors still hold torque. The robot stays reserved. Cut "
        "motor power, then press Re-check motors on the control panel."
    )
    assert operation.hardware_cleanup_lockout()
    assert operation.holder() is None
    assert link.reacquired == 0
    assert operation.is_running()


def test_motors_shown_off_give_the_robot_back(threads, monkeypatch) -> None:
    link = _RobotLink()
    operation = runner.OperationRunner(link)
    hold = operation.hold_hardware("The agent")
    monkeypatch.setattr(runner, "prove_motors_torque_free", lambda *_: None)
    assert operation.release_hardware(hold, cleanup_uncertain=True) is None
    assert not operation.hardware_cleanup_lockout()
    assert link.reacquired == 1


def test_a_motor_power_loss_tells_the_holder(threads, monkeypatch) -> None:
    operation = runner.OperationRunner(_RobotLink())
    lost: list[str] = []
    hold = operation.hold_hardware("The agent", on_lost=lost.append)
    # Stalled from the second poll on; the first is what was already stalled.
    polls = iter([set(), set(), {"can_alm_axol_l"}])
    monkeypatch.setattr(
        runner, "stalled_channels", lambda: next(polls, {"can_alm_axol_l"})
    )
    monkeypatch.setattr(runner, "_STALL_POLL_S", 0.001)
    monkeypatch.setattr(runner, "STALL_DETECT_S", 0.01)
    operation._watch_hold_stall(hold)
    assert lost == [runner.HOLD_POWER_LOST]
    assert hold.lost.is_set()
    assert hold.power_lost == frozenset({"can_alm_axol_l"})
