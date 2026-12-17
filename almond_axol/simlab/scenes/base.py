"""What every scene has: things to build, a task in words, and a check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..builder import Builder
    from ..world import World


class Scene:
    """A task in the simulator.

    A subclass writes its furniture and things in :meth:`build`, says what to
    do in :attr:`task`, moves what moves by itself in :meth:`tick` (a machine's
    button, a part that breaks off), and checks the result in :meth:`checks`.
    Everything random comes from :attr:`rng`, so a seed gives the same scene.
    """

    name = "scene"
    lift = 1.0
    """The lift's height at the start (0 to 1)."""
    base = (0.0, 0.0, 0.0)
    options: dict[str, Any] = {}
    """What may be chosen beside the seed, with the usual values."""

    def __init__(self, seed: int = 0, **options: Any) -> None:
        unknown = set(options) - set(self.options)
        if unknown:
            known = ", ".join(self.options) or "none"
            raise ValueError(
                f"{self.name} has no option {', '.join(sorted(unknown))}. "
                f"Options: {known}."
            )
        self.seed = int(seed)
        self.rng = np.random.default_rng([self.seed, 11])
        self.chosen = {**self.options, **options}
        self.task = ""

    # -- for a subclass ----------------------------------------------------------------

    def build(self, b: Builder) -> None:
        raise NotImplementedError

    def attach(self, world: World) -> None:
        """The model is built: look up what :meth:`tick` needs."""

    def tick(self, world: World, dt: float) -> None:
        """Called after every control step (about 8 ms)."""

    def checks(self, world: World) -> dict[str, bool]:
        """Each thing that must hold for the task to be done."""
        raise NotImplementedError

    def truth(self, world: World) -> dict[str, Any]:
        """Anything more the ``state`` command shows."""
        return {}

    # -- the same for all ---------------------------------------------------------------

    def score(self, world: World) -> dict[str, Any]:
        with world.lock:
            checks = {k: bool(v) for k, v in self.checks(world).items()}
        met = sum(checks.values())
        return {
            "scene": self.name,
            "seed": self.seed,
            "task": self.task,
            "done": met == len(checks),
            "met": f"{met} of {len(checks)}",
            "checks": checks,
        }

    def choose(self, values: Sequence[Any]) -> Any:
        return values[int(self.rng.integers(len(values)))]


class Station(Scene):
    """A place whose points never change: a jig, a machine, a printer.

    Its points are found once. After that the work repeats on the next
    identical parts (:meth:`next_part`, the operator's ``next``), each seated a
    little differently, with the arm's own play and drift, and sometimes the
    base parked again. :attr:`cycles` keeps what came of each, and
    :meth:`repeated` scores them: the first is the finding, the rest the
    repeating.
    """

    repeats = 20
    """How many cycles after the first the repeating is scored on."""

    def __init__(self, seed: int = 0, **options: Any) -> None:
        super().__init__(seed, **options)
        self.cycles: list[dict[str, Any]] = []

    def cycle_result(self, world: World) -> dict[str, Any]:
        """How this cycle went: ``good`` and anything worth knowing."""
        raise NotImplementedError

    def seat(self, world: World) -> None:
        """Put the next parts in, seated as a person or a feeder would."""
        raise NotImplementedError

    def next_part(self, world: World) -> dict[str, Any]:
        """Close this cycle and set up the next one."""
        done = {"cycle": len(self.cycles) + 1, "s": round(world.time, 1),
                **self.cycle_result(world)}  # fmt: skip
        self.cycles.append(done)
        self.seat(world)
        return done

    def repeated(self, world: World) -> dict[str, Any]:
        """The first cycle and the ones after it, scored apart."""
        rows = [*self.cycles, self.cycle_result(world)]
        later = rows[1:] if len(rows) > 1 else []
        if later and not later[-1].get("started", True):
            later = later[:-1]
        good = sum(bool(r["good"]) for r in later)
        return {
            "found_once": bool(rows[0]["good"]),
            "repeats": len(later),
            "repeats_good": good,
            "repeats_wanted": self.repeats,
            "cycles": rows[-60:],
        }

    def score(self, world: World) -> dict[str, Any]:
        out = super().score(world)
        with world.lock:
            out["station"] = self.repeated(world)
        return out


def spread(
    rng: np.random.Generator,
    count: int,
    x: tuple[float, float],
    y: tuple[float, float],
    apart: Sequence[float],
    taken: Sequence[tuple[float, float, float]] = (),
) -> list[tuple[float, float]]:
    """``count`` places in a rectangle, each at least its own and the other's
    radius (``apart``) from the others and from ``taken`` (x, y, radius)."""
    for _ in range(400):
        held = list(taken)
        out: list[tuple[float, float]] = []
        for i in range(count):
            for _ in range(80):
                p = (float(rng.uniform(*x)), float(rng.uniform(*y)))
                if all(
                    np.hypot(p[0] - a, p[1] - c) >= apart[i] + r for a, c, r in held
                ):
                    break
            else:
                break
            held.append((*p, apart[i]))
            out.append(p)
        if len(out) == count:
            return out
    raise ValueError("the things don't fit on the table")


def still(world: World, body: str, speed: float = 0.02) -> bool:
    """Whether a free body has come to rest."""
    i = world.body(body)
    return float(np.linalg.norm(world.data.cvel[i][3:])) < speed


def held(world: World, body: str) -> bool:
    """Whether a gripper touches ``body``."""
    return world.touching(world.pads, world.geoms_under(body))


def within(
    world: World,
    body: str,
    container: str,
    half: tuple[float, float],
    height: float,
    *,
    round_: bool = False,
    base: float = 0.0,
) -> bool:
    """Whether ``body``'s middle is inside ``container``: within ``half`` of
    its middle (or the radius ``half[0]``) and between ``base`` and ``height``
    over its underside."""
    T = world.pose(container)
    p = T[:3, :3].T @ (world.at(body) - T[:3, 3])
    across = (
        float(np.hypot(p[0], p[1])) <= half[0]
        if round_
        else abs(p[0]) <= half[0] and abs(p[1]) <= half[1]
    )
    return bool(across and base - 0.005 <= p[2] <= height)
