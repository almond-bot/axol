"""Coming down onto a surface gently: feeling it, and remembering where it is.

**Feeling it.** A pick's fingers go down until they are just above the
table. How high the table is comes from a camera, and the arm's own model is
off too, so the fingers may meet it early. The guard's usual contact
threshold (6 Nm on a joint) is 12 to 15 N at the fingertips: the flexible
fingers have bent and slid off a small part by then. :class:`Feel` sees the
push along the approach axis at the fingertips instead. Each joint's torque
residual (measured less gravity) goes through the arm's Jacobian; the joints
that carry the push best, with the least noise, count most. What friction
and the model leave in free air is taken out with a baseline from the same
descent, moments before: it starts once the arm moves (friction jumps as it
sets off), lags behind (:data:`LAG_S`), so a push rising now isn't in it, and
stops while something seems to push. A push that grows too slowly for that
shows against the descent's first baseline, which stays.

The threshold is :data:`TOUCH_FORCE_N`, more when this descent's own noise
asks for it, and never over :data:`TOUCH_FORCE_MAX_N`, below what the guard's
6 Nm stands for. The guard keeps its own limits: this only stops sooner.

**Closing height.** The fingers close :func:`clearance` above what they
touched, so the tips are free to close square.

**Remembering it.** :class:`Heights` keeps where each arm touched the table,
in the 3D scene's frame, and what the cameras said the height was there. The
next pick on the same surface aims above that contact, never below it.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_logger = logging.getLogger(__name__)

# When this process started. Scene epochs count from zero again in the next
# one, so a contact from before it may be in another scene's frame.
_STARTED = time.time()

# The push at the fingertips that counts as touching (N), and on the slow part
# of the way down to a pick. From descents on a robot (left arm, parallel
# fingers): in free air the estimate reaches 3.1 N at speed and 2.0 N on the
# slow part. At 4 N the fingertips had stood on the table for a third of a
# second while the arm went on pushing, and a descent that ended at 2.9 N hadn't
# touched at all. Each descent's readings are kept with its move
# (:attr:`Feel.log`).
TOUCH_FORCE_N = 4.0
SLOW_FORCE_N = 2.8
# Set this in the environment of `axol serve` to try another (N).
TOUCH_FORCE_ENV = "AXOL_TOUCH_FORCE_N"
TOUCH_FORCE_MIN_N = 2.0
TOUCH_FORCE_MAX_N = 8.0
# The threshold is at least this many standard deviations of the estimate.
TOUCH_SIGMAS = 5.0
# A joint's noise is taken to be at least this (Nm).
TORQUE_NOISE_NM = 0.15
# Against the first baseline of the descent, this much more (N): what friction
# and the model may change by over the last few centimetres.
DRIFT_N = 2.0
# A push is taken to begin where the estimate was last under this share of the
# threshold: by the threshold itself the fingers have bent a little.
TOUCH_BEGINS = 0.25
# A descent that ends with a push over this share of the threshold ended on
# the surface too.
TOUCH_ENDS = 0.5
# The push must last this long (s).
TOUCH_S = 0.04
# The baseline: readings from this long ago (s) back to this long (s), at
# least this much of them (s), once the fingertips moved this far (m).
LAG_S = 0.15
BASELINE_S = 1.0
BASELINE_MIN_S = 0.25
MOVING_M = 0.002
# ... or this far (m) when it goes on from a descent that had one.
GOING_ON_M = 0.0005
# The fingers never move faster than this on the way to a touch (m/s): the
# guard needs about 0.1 s to see a push and stop, which is 2 mm.
TOUCH_SPEED_M_S = 0.02
# The slow part starts this far above where the surface should be (m): more
# while this arm hasn't touched it yet (the arm's model was 2 to 4 cm off).
SLOW_M = 0.03
# From this close above where the surface should be (m) it is slower still,
# so the fingers have hardly bent when the push is felt. More while this arm
# hasn't touched it yet: it met one 1.2 to 1.5 cm above where it was seen.
LAST_M = 0.012
LAST_UNKNOWN_M = 0.025
LAST_SPEED_M_S = 0.01
SLOW_UNKNOWN_M = 0.045
# Seconds for the fingers to relax after the arm stops pushing.
RELAX_S = 0.3

# How far above the surface the fingers close (m): for a part at most
# THIN_M thick, and for one at least TALL_M, in between in proportion.
CLEAR_THIN_M = 0.0025
CLEAR_TALL_M = 0.006
THIN_M = 0.010
TALL_M = 0.020
FLAT_M = 0.003
# ... at most half the part's thickness, but not less than this (m).
CLEAR_MIN_M = 0.0015
# A thin part has to be reached within a millimetre or two, closer than the
# cameras and the arm agree. With a feel for contact the fingers go on down
# to this far below the closing height (m) to find the surface.
SEEK_M = 0.010
# Rising from the surface: at most this fast at the fingertips (m/s).
RISE_SPEED_M_S = 0.01

# Contacts kept per arm.
HEIGHTS_KEPT = 12
# A contact is on the same surface when the cameras put the two heights this
# close (m) and it is this near across (m). Nearer ones win, the latest of
# those within the last (m).
SAME_SURFACE_M = 0.025
SAME_PLACE_M = 0.35
NEAR_PLACE_M = 0.03
# A contact this near across (m) says how low the table can be there: no
# measured height takes the fingers below it. Further off, a desk that leans 2
# to 4 degrees is several millimetres higher or lower.
LOWEST_PLACE_M = 0.06


def touch_force(usual: float | None = None) -> float:
    """``usual`` (default :data:`TOUCH_FORCE_N`), or what the environment asks
    for, in range."""
    usual = TOUCH_FORCE_N if usual is None else usual
    try:
        value = float(os.environ.get(TOUCH_FORCE_ENV, ""))
    except ValueError:
        return usual
    if not math.isfinite(value):
        return usual
    return min(TOUCH_FORCE_MAX_N, max(TOUCH_FORCE_MIN_N, value))


def _thick(height: float, width: float) -> float:
    """How thick a part ``height`` tall and ``width`` across is, taken as the
    smaller of the two: a small part's height is often read too large (a
    screw as 1.6 cm). Under FLAT_M it wasn't read at all (the camera saw the
    surface itself, past the part or through it): the width then."""
    return float(width) if height < FLAT_M else min(float(height), float(width))


def clearance(height: float, width: float) -> float:
    """How far above the surface the fingers close (m) on a part ``height``
    tall and ``width`` across."""
    thick = _thick(height, width)
    share = min(1.0, max(0.0, (thick - THIN_M) / (TALL_M - THIN_M)))
    clear = CLEAR_THIN_M + share * (CLEAR_TALL_M - CLEAR_THIN_M)
    return max(CLEAR_MIN_M, min(clear, thick / 2.0))


def is_thin(height: float, width: float) -> bool:
    """Whether a part is too thin to reach by a camera's height alone."""
    return _thick(height, width) <= THIN_M


class Feel:
    """The push along ``axis`` at one arm's fingertips (module docs).

    Args:
        kinematics: ``frames(q_arm, side)`` with a tip and a Jacobian.
        side:       The arm that comes down.
        axis:       Away from the surface (torso frame, unit).
        read:       The arm's torque residuals ``(7,)`` now (Nm), or None.
        force_n:    The smallest push that counts (N).
        after:      The descent this one goes on from, for its baseline: the
                    fingers may be on the surface already.
    """

    def __init__(
        self,
        kinematics: Any,
        side: str,
        axis: np.ndarray,
        read: Callable[[], np.ndarray | None],
        *,
        force_n: float | None = None,
        after: Feel | None = None,
    ) -> None:
        self._kin = kinematics
        self._side = side
        self._axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
        self._read = read
        self._least = touch_force() if force_n is None else float(force_n)
        self._start: np.ndarray | None = None
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._base: deque[tuple[float, np.ndarray]] = deque()
        self._after = None if after is None else list(after._base)
        # The first baseline (Nm per joint).
        self._anchor = None if after is None else after._anchor
        self._since: float | None = None
        self._free_q: np.ndarray | None = None
        self.force = 0.0
        """The last estimate (N, positive: the surface pushes back)."""
        self.threshold = self._least
        self.contact_q: np.ndarray | None = None
        """The joints the arm was sent to where the push that counted began.
        As sent, not as measured: the next moves are aimed the same way, so
        however far the arm sags under its command is in both."""
        self.log: list[tuple[float, ...]] = []
        """Each check: time, fingertip height along the axis (m), push (N),
        threshold (N) and the seven residuals (Nm)."""

    def update(
        self, q_arm: np.ndarray, now: float, sent: np.ndarray | None = None
    ) -> bool:
        """Check the push with the arm at ``q_arm``, sent to ``sent`` (None:
        the same); True at a touch."""
        values = self._read()
        if values is None:
            return False
        r = np.asarray(values, np.float64).reshape(-1)[:7]
        if r.shape != (7,):
            return False
        good = np.isfinite(r)
        r = np.where(good, r, 0.0)
        frames = self._kin.frames(np.asarray(q_arm, np.float64), self._side)
        tip = np.asarray(frames.tip[0], np.float64)
        if self._start is None:
            self._start = tip
            if self._after:
                # As if the arm hadn't paused in between.
                pause = now - self._after[-1][0]
                self._base.extend((t + pause, v) for t, v in self._after)
        # A push f along the axis costs each joint -lever * f.
        lever = np.where(good, frames.jacobian(tip)[:3].T @ self._axis, 0.0)
        set_off = GOING_ON_M if self._after else MOVING_M
        if float(np.linalg.norm(tip - self._start)) < set_off:
            if sent is not None or self._free_q is None:
                self._free_q = np.array(q_arm if sent is None else sent, np.float64)
            return False
        base = [v for _, v in self._base]
        spans = self._base[-1][0] - self._base[0][0] if len(base) > 1 else 0.0
        armed = len(base) >= 3 and spans >= BASELINE_MIN_S - 0.05
        if armed:
            stack = np.asarray(base)
            noise = np.maximum(stack.std(0), TORQUE_NOISE_NM)
            w = 1.0 / noise**2
            power = float((lever * w) @ lever)
            if power > 1e-9:
                base_now = np.median(stack, 0)
                if self._anchor is None:
                    self._anchor = base_now
                lately = -float((lever * w) @ (r - base_now)) / power
                in_all = -float((lever * w) @ (r - self._anchor)) / power
                self.force = max(lately, in_all - DRIFT_N)
                self.threshold = min(
                    TOUCH_FORCE_MAX_N,
                    max(self._least, TOUCH_SIGMAS / math.sqrt(power)),
                )
            else:  # the arm can't feel that way here
                armed = False
        if len(self.log) < 5000:
            self.log.append(
                (now, float(tip @ self._axis), self.force, self.threshold, *r.tolist())
            )
        rising = armed and self.force > self.threshold / 2.0
        self._recent.append((now, r))
        while self._recent and now - self._recent[0][0] >= LAG_S:
            old = self._recent.popleft()
            if not rising:
                self._base.append(old)
        if not rising:
            while self._base and now - self._base[0][0] > BASELINE_S:
                self._base.popleft()
        if not armed or self.force <= TOUCH_BEGINS * self.threshold:
            self._free_q = np.array(q_arm if sent is None else sent, np.float64)
        if not armed or self.force <= self.threshold:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        if now - self._since < TOUCH_S:
            return False
        self.contact_q = self._free_q
        return True

    @property
    def pressing(self) -> bool:
        """Whether the fingers were pushing at the last check: less than a
        touch that stops a descent, but on the surface."""
        return self.force > TOUCH_ENDS * self.threshold

    @property
    def began_q(self) -> np.ndarray | None:
        """The joints the arm was sent to where the push now began."""
        return self._free_q


@dataclass
class Contact:
    """Where an arm's fingertips touched a surface."""

    arm: str
    point: list[float]
    """The fingertips at the contact by the arm's model (scene frame, m)."""
    seen: float
    """The surface's height there by the cameras (scene frame z, m)."""
    epoch: int | None
    """The scene epoch both are in."""
    setup: str
    """The robot and calibration it holds for."""
    time: float = 0.0

    @property
    def error(self) -> float:
        """How far the arm found the surface above where it was seen (m)."""
        return self.point[2] - self.seen


class Heights:
    """Where each arm touched the table, the latest :data:`HEIGHTS_KEPT`
    each, kept in ``path()`` (module docs). Reading and writing never raise."""

    def __init__(self, path: Callable[[], Path]) -> None:
        self._path = path

    def _all(self) -> list[Contact]:
        try:
            data = json.loads(self._path().read_text())
            return [Contact(**d) for d in data]
        except (OSError, ValueError, TypeError):
            return []

    def _write(self, kept: list[Contact]) -> None:
        path = self._path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(c) for c in kept]))
            tmp.replace(path)
        except OSError:
            _logger.warning("agent: keeping a table height failed", exc_info=True)

    def add(self, contact: Contact) -> None:
        contact.time = contact.time or time.time()
        kept = [*self._all(), contact]
        mine = [c for c in kept if c.arm == contact.arm][-HEIGHTS_KEPT:]
        self._write([c for c in kept if c.arm != contact.arm] + mine)
        _logger.info(
            "agent: the %s arm touched the surface %.1f cm above where it was seen",
            contact.arm,
            contact.error * 100,
        )

    def forget(self, contact: Contact) -> None:
        """Drop a contact the surface turned out not to be at."""
        self._write([c for c in self._all() if c != contact])

    def near(
        self, arm: str, point: np.ndarray, seen: float, epoch: int | None, setup: str
    ) -> Contact | None:
        """The contact to aim by for a pick by ``arm`` at scene ``point``
        over a surface the cameras put at height ``seen``, or None. Only
        contacts since this process started count: the scene's epochs start
        over with it."""
        found = []
        for c in self._all():
            if c.time < _STARTED or (c.arm, c.epoch, c.setup) != (arm, epoch, setup):
                continue
            far = math.hypot(c.point[0] - point[0], c.point[1] - point[1])
            if far <= SAME_PLACE_M and abs(c.seen - seen) <= SAME_SURFACE_M:
                found.append((far, c))
        if not found:
            return None
        nearest = min(far for far, _ in found)
        close = [c for far, c in found if far <= max(nearest, NEAR_PLACE_M)]
        return max(close, key=lambda c: c.time)

    def lowest(
        self, arm: str, point: np.ndarray, seen: float, epoch: int | None, setup: str
    ) -> float | None:
        """The lowest height (scene frame, m) ``arm`` touched the surface the
        cameras put at ``seen`` at, within :data:`LOWEST_PLACE_M` of scene
        ``point``, in this scene."""
        found = [
            c.point[2]
            for c in self._all()
            if c.time >= _STARTED
            and (c.arm, c.epoch, c.setup) == (arm, epoch, setup)
            and math.hypot(c.point[0] - point[0], c.point[1] - point[1])
            <= LOWEST_PLACE_M
            and abs(c.seen - seen) <= SAME_SURFACE_M
        ]
        return min(found, default=None)
