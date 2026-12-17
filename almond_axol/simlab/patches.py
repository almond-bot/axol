"""Fixes to the agent's code being tried in the simulator, off unless asked for.

The simulator runs the robot's code as it is. When that code has a fault that
hides everything behind it, a patch here lets work go on past it, and shows
whether the fix would do. ``start ... --patch NAME`` puts one on, in the
simulator's process only. A patch goes when its fix is in the code it names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def depth_coverage() -> None:
    """``servo/tracker.py``: a followed object counts as seen by the share of
    it that has depth, not by its mask alone. Beside an object the fingers' own
    band is cut out of the depth: 0 to 3 % of a block is left, and those few
    cells put it up to 1 cm off with a confidence of 0.93."""
    from ..servo import tracker  # noqa: PLC0415
    from ..servo.geometry import mask_on_grid  # noqa: PLC0415

    estimate = tracker.Tracker._estimate  # noqa: SLF001

    def covered(self: Any, frame: Any, seg: Any, ms: float, **kw: Any) -> Any:
        out = estimate(self, frame, seg, ms, **kw)
        if out.found and seg.mask is not None:
            mask = mask_on_grid(seg.mask, frame)
            share = float((frame.depth[mask] > 0).mean()) if mask.any() else 0.0
            # A thing always loses some at its edge.
            out.confidence *= min(1.0, share / 0.6)
        return out

    tracker.Tracker._estimate = covered  # noqa: SLF001


PATCHES: dict[str, Callable[[], None]] = {"depth-coverage": depth_coverage}


def put_on(names: list[str]) -> None:
    for name in names:
        if name not in PATCHES:
            raise ValueError(
                f"There is no patch {name!r}. Patches: {', '.join(PATCHES)}."
            )
        PATCHES[name]()
