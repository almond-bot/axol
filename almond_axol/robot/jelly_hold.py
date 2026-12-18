"""Hold Jelly's wheels in place while a calibration moves the arms.

With no Jelly driver the wheel motors are off, so the base can roll while
the arms swing. That spoils any measurement taken against the base: camera
calibration's board views, and the arm dynamics Factory calibration and
Joint Tracker calibration fit. Started with no command, the wheel core
anchors the wheels into its park hold on its first tick and keeps them
there. The lift isn't touched.

Used by ``camera_calibration.robot``, ``cli.tune.factory`` and
``cli.reforge``. The caller must own the CAN bus (the serve layer releases
its Jelly link for a ``uses_can_bus`` command).
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Callable
from typing import Any

HELD_MESSAGE = "Jelly's wheels are held in place until calibration ends."


class WheelsNotStarted(RuntimeError):
    """Jelly's wheel motors could not be enabled; nothing has moved yet."""


def wheels_config() -> Any:
    """This robot's Jelly settings with the wheels attached and the lift left
    alone, or ``None`` when there are no Jelly wheels."""
    from dataclasses import replace

    from ..settings import shared_config
    from .jelly import JellyConfig, detect_jelly

    cfg = detect_jelly(shared_config(JellyConfig, "teleop", "jelly"))
    if cfg is None or cfg.channel is None:
        return None
    return replace(cfg, lift=False)


@contextlib.asynccontextmanager
async def held_wheels(say: Callable[[str], None], cfg: Any) -> AsyncIterator[None]:
    """Hold the wheels for the body, or do nothing when ``cfg`` is ``None``.

    Raises :class:`WheelsNotStarted` before the body runs when the wheels
    don't start, so the caller can stop before anything moves.
    """
    if cfg is None:
        yield
        return
    from .jelly import Jelly

    jelly = Jelly(cfg)
    try:
        await jelly.enable()
    except Exception as exc:  # noqa: BLE001 - reported to the operator
        raise WheelsNotStarted(str(exc)) from exc
    say(HELD_MESSAGE)
    try:
        yield
    finally:
        await jelly.disable()
