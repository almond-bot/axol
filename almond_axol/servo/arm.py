"""The arm the servo drives: the Teleop page's gripper jog.

:class:`SessionArm` drives one gripper of the running Teleop session (the
:class:`~almond_axol.teleop.page.TeleopArbiter`, or a Jog session) the way
the page's jog buttons do: as a held twist from its own command source
(:data:`SOURCE`). The control loop turns the held twist into one
:meth:`~almond_axol.kinematics.arm_ik.ArmKinematics.servo_step` per tick at
its full rate (120 Hz on Teleop): the Cartesian IK step that keeps each
joint in its limits and under its speed limit, and the arm clear of the
body and the other arm (:class:`~almond_axol.jog.servo.ArmJog`). So the
servo adds no motion path of its own, and everything that guards a page
jog guards it:

- The headset engaging takes the arms (the next command is refused).
- A contact trip leaves the arms limp and refuses the next command.
- A command source that goes quiet for ``HOLD_TIMEOUT_S`` (0.25 s) stops
  the arm in the same tick: a servo thread that dies stops the arm.
- The robot's E-stop cuts the motors as always.
- The page's **Stop motion** (and ``Esc``) stops the gripper and sets
  :attr:`SessionArm.cancelled`, which ends the servo as stopped
  (:meth:`SessionArm.watch_stop`).

The page's jog speeds cap the servo's: a twist is sent as a fraction of
them (``JogController.jog_limits``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .control import ArmBlocked
from .types import Pose

_logger = logging.getLogger(__name__)

SOURCE = "agent-servo"
"""The servo's command source name in the Teleop session."""


class SessionArm:
    """One gripper of a Teleop session, as the servo's
    :class:`~.control.ArmPort`."""

    def __init__(self, session: Any, arm: str) -> None:
        if arm not in ("left", "right"):
            raise ValueError("arm is left or right")
        self.session = session
        self.arm = arm
        controller = getattr(session, "controller", None)
        limits = getattr(controller, "jog_limits", None)
        self._linear = float(getattr(limits, "linear_speed", 0.06))
        self._angular = float(getattr(limits, "angular_speed", 0.5))
        self.cancelled = False
        self._unwatch: Any = None

    def watch_stop(self) -> None:
        """Stop with the page's Stop motion until :meth:`close`."""
        on_cancel = getattr(
            getattr(self.session, "controller", None), "on_cancel", None
        )
        if on_cancel is not None and self._unwatch is None:
            self._unwatch = on_cancel(self._on_stop)

    def _on_stop(self) -> bool:
        self.cancelled = True
        self.halt()
        return True

    def close(self) -> None:
        if self._unwatch is not None:
            self._unwatch()
            self._unwatch = None

    @property
    def speed_limits(self) -> tuple[float, float]:
        """The page jog's full speed: ``(m/s, rad/s)``."""
        return self._linear, self._angular

    def tip(self) -> Pose:
        controller = self.session.controller
        planner = controller.planner
        if planner is None:
            raise ArmBlocked("The arms are still starting. Try again in a moment.")
        left, right = planner.tips(self.session.current_q())
        pose = left if self.arm == "left" else right
        return np.asarray(pose[0], np.float64), np.asarray(pose[1], np.float64)

    def drive(self, linear: np.ndarray, angular: np.ndarray) -> None:
        from ..jog.controller import JogError  # noqa: PLC0415

        twist = np.concatenate(
            [np.asarray(linear) / self._linear, np.asarray(angular) / self._angular]
        )
        twist = [float(v) for v in np.clip(twist, -1.0, 1.0)]
        try:
            self.session.hold(
                0.0, 0.0, 0.0, 0, SOURCE, arms={self.arm: twist}, frame="torso"
            )
        except JogError as exc:
            raise ArmBlocked(str(exc)) from exc

    def release(self) -> None:
        try:
            self.session.release(SOURCE)
        except Exception:  # noqa: BLE001 - letting go must not fail
            _logger.exception("servo: releasing the arm failed")

    def halt(self) -> None:
        """Stop the gripper in this tick: drop the source, and freeze any jog."""
        try:
            self.session.disconnect(SOURCE)
        except Exception:  # noqa: BLE001 - stopping must not fail
            _logger.exception("servo: dropping the command source failed")
        freeze = getattr(getattr(self.session, "controller", None), "freeze", None)
        if freeze is not None:
            try:
                freeze()
            except Exception:  # noqa: BLE001 - stopping must not fail
                _logger.exception("servo: freezing the arm failed")
