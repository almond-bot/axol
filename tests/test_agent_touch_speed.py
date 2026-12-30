"""How fast a move that may touch goes: by its fingertips' speed.

On the robot every planned move takes a second or more, so a share of the
planned speed made short moves crawl: the last 1.2 cm of a pick took 4.4 s,
and a pick's three steps down from where its servo ended took 13 to 20 s.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from almond_axol.agent.robot import APPROACH_SPEED, APPROACH_TIP_M_S, RobotTools

RATE = 120.0


def _session(drop_m: float, seconds: float = 1.3) -> SimpleNamespace:
    """A plan straight down by ``drop_m`` in ``seconds``, smooth at both ends."""
    n = int(seconds * RATE)
    s = np.linspace(0.0, 1.0, n)
    z = drop_m * (10 * s**3 - 15 * s**4 + 6 * s**5)
    path = [np.array([v]) for v in z]
    kin = SimpleNamespace(tip=lambda q, arm: (np.array([0.4, 0.0, 0.3 - q[0]]), None))
    controller = SimpleNamespace(
        rate=RATE, planner=SimpleNamespace(kinematics=kin),
        planned_trajectory=lambda plan_id: path,
    )  # fmt: skip
    return SimpleNamespace(controller=controller)


def test_a_short_move_down_goes_at_the_tip_speed_not_a_crawl() -> None:
    # 1.2 cm in the planner's shortest move: slow already.
    share = RobotTools._share_for(_session(0.012), "right", 1, 0.02, 1.0)  # noqa: SLF001
    assert share == pytest.approx(1.0)
    # The old rule: 0.3 of the planned speed, 0.27 cm/s on average.
    assert 0.012 / (1.3 / APPROACH_SPEED) < 0.003


def test_a_long_move_down_is_held_to_the_tip_speed() -> None:
    session = _session(0.10)
    share = RobotTools._share_for(session, "right", 1, APPROACH_TIP_M_S, 1.0)  # noqa: SLF001
    # About what 0.3 of the planned speed was on such a move.
    assert 0.2 < share < 0.4
    fastest = 0.10 / 1.3 * 1.875
    assert fastest * share == pytest.approx(APPROACH_TIP_M_S, rel=0.05)


def test_an_unreadable_plan_goes_as_slowly_as_before() -> None:
    session = SimpleNamespace(controller=SimpleNamespace(rate=RATE, planner=None))
    share = RobotTools._share_for(  # noqa: SLF001
        session, "right", 1, APPROACH_TIP_M_S, 1.0, unread=APPROACH_SPEED
    )
    assert share == APPROACH_SPEED
