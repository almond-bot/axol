"""The motorized head as the pages see it: held turns, centring and state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..robot.head import Head


class HeadJog:
    """Feeds a page's held head turns to a :class:`~almond_axol.robot.head.Head`.

    ``head`` is None on a robot without one, and every call is then a no-op.
    """

    def __init__(self, head: Head | None = None) -> None:
        self.head = head
        self._jogging = False

    def jog(self, command: tuple[float, float]) -> None:
        """Turn while held: pan (left) and tilt (up), each -1..1.

        A released head is left alone, so an idle page never stops it from
        following the headset.
        """
        head = self.head
        if head is None:
            return
        if any(command):
            head.jog(*command)
        elif self._jogging:
            head.jog(0.0, 0.0)
        self._jogging = any(command)

    def center(self) -> None:
        """Turn the head back to straight ahead."""
        if self.head is not None:
            self.head.look_forward()

    def state(self) -> dict[str, Any] | None:
        """The head's angles in rad, or None without a head."""
        from ..robot.head import AXES

        head = self.head
        if head is None or not (head.running or head.fault or head.watching):
            return None
        position, target = head.position, head.target
        return {
            "pan": position.pan,
            "tilt": position.tilt,
            "targetPan": target.pan,
            "targetTilt": target.tilt,
            "limits": {axis: list(head.config.limits(axis)) for axis in AXES},
            "powered": head.running,
            "fault": head.fault,
        }
