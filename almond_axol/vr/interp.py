"""Time-based pose interpolation (jitter buffer) for VR teleoperation.

VR pose frames are produced by the headset at a steady rate (~72–90 Hz) but
arrive at the robot **batched and jittered** — over a relayed/Funnel path a
whole burst can land together after a ~150 ms gap. The old "latest-wins"
ingestion threw away every frame in a burst except the newest, so the IK target
jumped once per burst and sat still in between: the move-pause-jerk that makes
teleop feel jittery. The downstream One Euro / EMA / trapezoid filters can't fix
that because the jumps are a *network* artefact, not real hand motion — they're
driven by an irregular, lossy sample stream.

:class:`PoseInterpolator` reconstructs the original smooth motion: it buffers
recent frames stamped with the headset's **capture** time (``VRFrame.t``) and,
when the consumer asks for the current target, renders the pose at a playout
time held slightly in the past (``now - delay``). A whole 150 ms burst then
plays back as the smooth stream it originally was.

On top of the jitter buffer, the playout point is rendered as a **fixed-lag
smoother**: a Gaussian-weighted average over every buffered frame within
``smooth_window_s`` of the playout time (weighted mean for positions / grips,
weighted quaternion mean for orientation). Because the window extends into the
*future* relative to the playout point, this is zero-phase smoothing whose lag
is fixed (``delay + smooth_window_s / 2``) rather than growing with hand speed
the way a causal low-pass filter's does.

The buffered lookahead also enables **glitch rejection**, which no causal
filter can do (at the instant of a jump it cannot distinguish a tracking
glitch from the start of a fast intentional move). Before averaging, a Hampel
test — computed over a wider window (``_REJECT_WINDOW_MULT`` x the smoothing
window) so a glitch burst stays a minority for the median — drops frames whose
EE/elbow positions deviate from the window median by more than ``outlier_k``
robust standard deviations (with an absolute floor so a still hand's
micro-noise never flags). A tracking excursion that jumps away and comes back
within roughly the smoothing window is erased entirely instead of being
chased; while it lasts, the nearest clean frames dominate the renormalized
weights so the output bridges smoothly across it. A *sustained* jump
eventually wins the median and is followed normally after the fixed lag. When
the window holds too few frames (startup, sparse or unstamped streams),
rendering falls back to plain lerp/slerp between the two bracketing frames.

Frames also carry a **per-hand tracked flag** (``VRFrame.l_tracked`` /
``r_tracked``, from WebXR ``emulatedPosition``): the headset sets it False
while a controller's position is only inertially dead-reckoned (occluded, out
of camera view, whipped too fast) — the pose drifts while coasting and snaps
when optical tracking re-acquires. Unlike the Hampel test, this identifies the
bad samples *deterministically*, including drifts too long or too gentle for
the median to out-vote. Untracked frames are excluded from that hand's average
(each hand is gated independently, so one occluded controller never freezes
the other arm); if a hand's whole window is untracked, its last cleanly
tracked pose (EE + elbow) is held until tracking returns, and the downstream
velocity limits turn the eventual re-acquire step into a bounded catch-up.
Grip values keep flowing regardless — the trigger is electronic, not
optically tracked. Streams that never carried a tracked frame (older web
builds after an upgrade race, or a runtime that always reports emulation)
pass through un-gated, so the mechanism can only ever engage when real
tracked/untracked transitions are observed.

Buffering smooths jitter; it cannot recover a stream that is simply **late**.
When the headset's uplink stalls (a starved Wi-Fi link carrying a fraction
of the frames for seconds, then draining the backlog), every frame arrives
late, the short-window clock offset follows the growing transit, and playout
would perform the operator's motion seconds after it happened — after they
had already stopped. Each frame's transit is therefore also compared with an
on-time baseline: the minimum over a longer window
(``_LAG_BASELINE_WINDOW_S``), which may rise no faster than
``_LAG_BASELINE_RISE_PER_S``. A frame more than ``max_lag_s`` behind it keeps
its control state but is not played, so the arms hold through the stall and
then follow the current pose. The rise limit catches a queue that grows
slowly and never drains (a congested uplink whose sender keeps every frame):
a plain windowed minimum would follow that growth and let playout fall
further and further behind.

``delay`` is **adaptive**: it tracks the observed arrival jitter (clamped to
``[min_delay, max_delay]``), so a clean LAN adds almost no latency while a
jittery relay adds just enough to stay ahead of the bursts. Control-state fields
(locks / reset / session state, and a managed tracker's grips) are taken from
the *latest* received frame, not the delayed playout, so engage/disengage/reset
and the Mantis grippers stay responsive while only the motion is smoothed.

Transports that don't stamp ``t`` (the USB link, or an older web build) degrade
gracefully to the original latest-wins behaviour — capture time falls back to
server arrival time, where bursts can't be reconstructed but nothing breaks.
"""

from __future__ import annotations

import bisect
import collections
import logging
import threading
import time

import numpy as np

from .models import VRFrame, VRPose, VRPosition, VRQuaternion

_logger = logging.getLogger(__name__)

# Warn once per hold episode after this long, so an unexpectedly sticky hold
# (e.g. a controller left face-down on a table while engaged) is explained in
# the logs rather than looking like a dead arm.
_HOLD_WARN_AFTER_S = 1.0

# How far back the stream's normal transit (headset capture -> host arrival,
# clock offset included) is remembered for judging a frame late. Longer than
# the Wi-Fi stalls seen on stations (5-10 s) so a stall is still measured
# against the latency before it.
_LAG_BASELINE_WINDOW_S = 30.0

# How fast the on-time baseline may rise once higher transit fills the whole
# window (seconds of transit per second). Well above any drift between the
# headset's and the host's clocks, but far below a backlog that keeps growing:
# one that adds 1 s per minute is ~17x faster, so it trips the gate after
# about half a minute instead of being adopted as the new normal. A lasting
# jump above ``max_lag_s`` is adopted only gradually; a reconnect (or a pause
# in the stream long enough to start a fresh timing domain) resets it.
_LAG_BASELINE_RISE_PER_S = 1e-3


class PoseInterpolator:
    """Adaptive playout buffer that renders a smooth pose from jittery frames.

    Thread-safe: :meth:`push` is called from the VR server's asyncio thread as
    frames arrive; :meth:`sample` is called from the IK loop thread at its own
    cadence.

    Args:
        enabled: When ``False``, :meth:`sample` just returns the latest frame
            (pure latest-wins, the original behaviour).
        min_delay_s: Floor on the playout delay (seconds).
        max_delay_s: Cap on the playout delay (seconds) — bounds the added
            latency. Bursts longer than this still cause a small catch-up.
        window_s: Sliding window over which arrival jitter is measured.
        max_frames: Hard cap on buffered frames (safety bound).
        pos_eps: Position change (metres) below which a re-render is considered
            unchanged, so the consumer's identity check can skip redundant IK.
        smooth_window_s: Width (seconds) of the Gaussian fixed-lag smoothing
            window centred on the playout point. Adds ``smooth_window_s / 2``
            of fixed latency in exchange for zero-phase smoothing and glitch
            rejection. ``0`` disables smoothing (plain two-frame lerp).
        outlier_k: Hampel threshold in robust standard deviations (MAD-based).
            Frames whose EE/elbow positions deviate from the window median by
            more than this are excluded from the average, so transient
            tracking glitches are dropped rather than followed. ``<= 0``
            disables rejection.
        outlier_floor_m: Absolute floor (metres) on the Hampel threshold so a
            perfectly still hand's micro-noise is never flagged as outliers.
        max_lag_s: A client-stamped frame arriving more than this much later
            than the stream's normal transit is *late*: its control state
            (locks, reset, session state) still applies, but its poses are not
            played. The jitter buffer only reorders what it has; without this
            gate a network stall (the headset's Wi-Fi uplink starved for
            seconds, then draining its backlog) is played back in order, and
            the arms perform the operator's motion seconds after it happened,
            after the operator has already stopped. With it the arms hold the
            last on-time pose and move to the current one once on-time frames
            resume. ``<= 0`` disables the gate.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_delay_s: float = 0.0,
        max_delay_s: float = 0.15,
        window_s: float = 2.0,
        max_frames: int = 512,
        pos_eps: float = 1e-4,
        smooth_window_s: float = 0.12,
        outlier_k: float = 4.0,
        outlier_floor_m: float = 0.02,
        max_lag_s: float = 0.5,
    ) -> None:
        self.enabled = enabled
        self._min_delay = float(min_delay_s)
        self._max_delay = float(max_delay_s)
        self._window = float(window_s)
        self._max_frames = int(max_frames)
        self._pos_eps = float(pos_eps)
        self._half_smooth = max(0.0, float(smooth_window_s)) / 2.0
        self._outlier_k = float(outlier_k)
        self._outlier_floor = float(outlier_floor_m)
        self._max_lag = float(max_lag_s)

        self._lock = threading.Lock()
        # Incremented whenever buffered timing/ownership state is invalidated.
        # sample() performs its numpy work outside the lock; this generation
        # prevents an in-flight render from committing or returning the old
        # owner's pose after reset() has established a new domain.
        self._generation = 0
        # Buffer of (capture_time_s, frame), kept sorted by capture time.
        self._caps: list[float] = []
        self._frames: list[VRFrame] = []
        # Per-frame numeric vector (see _frame_vec), parallel to _caps/_frames.
        # Precomputed at push time (~90 Hz) so the smoothing render in sample()
        # is pure vectorized numpy — walking the pydantic models per sample was
        # ~0.8 ms/call on Jetson, enough to slow the IK dispatch loop it runs
        # on (in series with every solve) and cost more smoothness through a
        # coarser IK staircase than the smoothing itself bought.
        self._vecs: list[np.ndarray] = []
        # Recent (local_recv_s, transit_s) for jitter/offset estimation.
        self._transits: list[tuple[float, float]] = []
        self._clock_offset: float | None = None
        # Sliding minimum of (local_recv_s, transit_s) over
        # _LAG_BASELINE_WINDOW_S: the transit of an on-time frame. Monotonic
        # deque, so the minimum is its head.
        self._lag_min: collections.deque[tuple[float, float]] = collections.deque()
        # On-time baseline actually judged against: follows _lag_min's head
        # down at once but up no faster than _LAG_BASELINE_RISE_PER_S.
        # (local_recv_s, baseline_s), or None until the first stamped frame.
        self._lag_base: tuple[float, float] | None = None
        # Late frames dropped from playout in the current / last late spell.
        self._late_frames = 0
        self._late_since: float | None = None
        self._late_worst = 0.0
        self._delay: float = float(min_delay_s)
        # True once we've seen client timestamps; flipping source resets state.
        self._t_is_client: bool | None = None
        # Latest received frame (for responsive control-state passthrough).
        self._latest: VRFrame | None = None

        # Identity-stable output: return the same object when nothing moved, so
        # the IK loop's `frame is last_frame` check can skip redundant solves.
        self._last_out: VRFrame | None = None
        self._last_pos: np.ndarray | None = None

        # Last per-hand pose rendered from optically tracked frames, as a
        # (10,) vector [ee_pos(3), ee_quat(4), elbow(3)]. Substituted while a
        # hand's whole rejection window is untracked (WebXR emulatedPosition),
        # so the arm holds instead of chasing inertial drift. ``None`` until
        # the stream shows its first tracked frame — see the module docstring
        # for the pass-through this implies.
        self._held: dict[str, np.ndarray | None] = {"left": None, "right": None}
        # Hold-episode bookkeeping for the rate-limited log warning.
        self._hold_since: dict[str, float | None] = {"left": None, "right": None}
        self._hold_warned: dict[str, bool] = {"left": False, "right": False}
        # Raw tracked-state transitions are safety events, not pose samples to
        # be averaged away. Sequence counters make a brief false→true burst
        # sticky until sample() has emitted at least one false frame to the
        # teleop core, without losing a second dropout that races rendering.
        self._raw_tracking: dict[str, bool | None] = {"left": None, "right": None}
        self._tracking_loss_seq: dict[str, int] = {"left": 0, "right": 0}
        self._tracking_loss_delivered: dict[str, int] = {"left": 0, "right": 0}

    def reset(self) -> None:
        """Drop all buffered state (e.g. on reconnect)."""
        with self._lock:
            self._generation += 1
            self._caps.clear()
            self._frames.clear()
            self._vecs.clear()
            self._transits.clear()
            self._clock_offset = None
            self._lag_min.clear()
            self._lag_base = None
            self._late_frames = 0
            self._late_since = None
            self._late_worst = 0.0
            self._delay = self._min_delay
            self._t_is_client = None
            self._latest = None
            self._last_out = None
            self._last_pos = None
            self._held = {"left": None, "right": None}
            self._hold_since = {"left": None, "right": None}
            self._hold_warned = {"left": False, "right": False}
            self._raw_tracking = {"left": None, "right": None}
            self._tracking_loss_seq = {"left": 0, "right": 0}
            self._tracking_loss_delivered = {"left": 0, "right": 0}

    def push(self, frame: VRFrame, now: float | None = None) -> None:
        """Ingest a freshly received frame.

        Args:
            frame: The received pose frame.
            now: Local receive time (``time.perf_counter()`` seconds). Injectable
                for testing; defaults to the current monotonic clock.
        """
        local_recv = time.perf_counter() if now is None else now
        is_client = frame.t is not None
        cap_t = (frame.t / 1000.0) if is_client else local_recv

        with self._lock:
            # Reset estimation if the capture-time source changes (e.g. the
            # client transport switched between USB and network).
            if self._t_is_client is not None and is_client != self._t_is_client:
                self._generation += 1
                self._caps.clear()
                self._frames.clear()
                self._vecs.clear()
                self._transits.clear()
                self._clock_offset = None
                self._lag_min.clear()
                self._lag_base = None
                self._late_frames = 0
                self._late_since = None
                self._late_worst = 0.0
                self._delay = self._min_delay
                self._last_out = None
                self._last_pos = None
                self._raw_tracking = {"left": None, "right": None}
                self._tracking_loss_seq = {"left": 0, "right": 0}
                self._tracking_loss_delivered = {"left": 0, "right": 0}
            self._t_is_client = is_client
            self._latest = frame
            for side, tracked in (
                ("left", bool(frame.l_tracked)),
                ("right", bool(frame.r_tracked)),
            ):
                if not tracked and self._raw_tracking[side] is not False:
                    self._tracking_loss_seq[side] += 1
                self._raw_tracking[side] = tracked

            transit = local_recv - cap_t
            lag = self._note_transit(local_recv, transit) if is_client else 0.0
            if self._max_lag > 0.0 and lag > self._max_lag:
                # Late: keep the control state above, skip playout and the
                # jitter estimate (a stall is not jitter to smooth over).
                if self._late_since is None:
                    self._late_since = local_recv
                    self._late_frames = 0
                    self._late_worst = 0.0
                    announce = True
                else:
                    announce = False
                self._late_frames += 1
                self._late_worst = max(self._late_worst, lag)
                if self._clock_offset is not None:
                    frame.t_host = cap_t + self._clock_offset
                late_event: tuple[str, float, float, int] | None = (
                    ("late", lag, lag, 0) if announce else None
                )
            else:
                late_event = None
                if self._late_since is not None:
                    late_event = (
                        "recovered",
                        local_recv - self._late_since,
                        self._late_worst,
                        self._late_frames,
                    )
                    self._late_since = None
                self._accept(frame, local_recv, cap_t, transit)
        if late_event is not None:
            kind, value, worst, count = late_event
            if kind == "late":
                _logger.warning(
                    "VR pose stream arriving %.1fs late (source=%s; capture "
                    "or delivery delay); pose timestamps remain unchanged "
                    "for freshness checks",
                    value,
                    frame.pose_source_kind or "unspecified",
                )
            else:
                _logger.warning(
                    "VR pose stream on time again after %.1fs (worst %.1fs "
                    "late); dropped %d late frame(s), resuming from the "
                    "current pose",
                    value,
                    worst,
                    count,
                )

    def _note_transit(self, local_recv: float, transit: float) -> float:
        """Fold ``transit`` into the on-time baseline; return how late it is.

        Must be called with the lock held.
        """
        q = self._lag_min
        while q and q[-1][1] >= transit:
            q.pop()
        q.append((local_recv, transit))
        cutoff = local_recv - _LAG_BASELINE_WINDOW_S
        while q[0][0] < cutoff:
            q.popleft()
        window_min = q[0][1]
        if self._lag_base is None:
            base = window_min
        else:
            prev_t, prev_base = self._lag_base
            rise = _LAG_BASELINE_RISE_PER_S * max(0.0, local_recv - prev_t)
            base = min(window_min, prev_base + rise)
        self._lag_base = (local_recv, base)
        return transit - base

    def _accept(
        self, frame: VRFrame, local_recv: float, cap_t: float, transit: float
    ) -> None:
        """Buffer an on-time frame for playout. Must be called with the lock held."""
        # Jitter / clock-offset estimation over the sliding window.
        self._transits.append((local_recv, transit))
        cutoff = local_recv - self._window
        while len(self._transits) > 1 and self._transits[0][0] < cutoff:
            self._transits.pop(0)
        ts = [t for _, t in self._transits]
        self._clock_offset = min(ts)
        # Host-clock estimate of when this frame's poses were captured
        # (biased late by the minimum one-way transit, which the min-filter
        # can't separate from the clock offset — negligible on USB).
        frame.t_host = cap_t + self._clock_offset
        jitter = max(ts) - self._clock_offset
        target_delay = min(max(jitter, self._min_delay), self._max_delay)
        # Grow the delay immediately (don't let the buffer run dry), shrink
        # it slowly so we don't reintroduce jitter on a brief calm patch.
        if target_delay > self._delay:
            self._delay = target_delay
        else:
            self._delay += 0.05 * (target_delay - self._delay)

        # Insert in capture-time order (the datachannel may reorder).
        i = bisect.bisect_right(self._caps, cap_t)
        self._caps.insert(i, cap_t)
        self._frames.insert(i, frame)
        self._vecs.insert(i, _frame_vec(frame))

        # Prune: keep a little history behind the current playout point
        # (which is held an extra half smoothing-window in the past).
        play = (local_recv - self._clock_offset) - self._delay - self._half_smooth
        keep_before = play - 0.5
        drop = 0
        while drop < len(self._caps) - 2 and self._caps[drop] < keep_before:
            drop += 1
        if drop:
            del self._caps[:drop]
            del self._frames[:drop]
            del self._vecs[:drop]
        extra = len(self._caps) - self._max_frames
        if extra > 0:
            del self._caps[:extra]
            del self._frames[:extra]
            del self._vecs[:extra]

    def _update_hold(
        self,
        side: str,
        live: bool,
        held_prev: np.ndarray | None,
        out: np.ndarray,
        now: float,
    ) -> bool:
        """Advance one hand's hold bookkeeping after a smoothing render.

        Must be called with the lock held. ``live`` means the hand was rendered
        from optically tracked frames, so ``out`` becomes the new held pose.
        Returns True when a hold episode just crossed the warning threshold
        (the caller logs outside the lock).
        """
        if live:
            self._held[side] = out
            self._hold_since[side] = None
            self._hold_warned[side] = False
            return False
        if held_prev is None:
            return False  # pass-through: this stream has never been tracked
        if self._hold_since[side] is None:
            self._hold_since[side] = now
            return False
        if (
            not self._hold_warned[side]
            and now - self._hold_since[side] >= _HOLD_WARN_AFTER_S
        ):
            self._hold_warned[side] = True
            return True
        return False

    def sample(self, now: float | None = None) -> VRFrame | None:
        """Render the current smoothed target frame.

        Renders a Gaussian-weighted, outlier-rejected average of the buffered
        frames within the smoothing window around the playout point; falls back
        to plain lerp/slerp between the two bracketing frames when the window
        is too sparse (startup, unstamped transports, ``smooth_window_s == 0``).

        Returns ``None`` before any frame has been received, or when a concurrent
        :meth:`reset` invalidates an in-flight render. The returned object is
        *identity-stable*: when the rendered pose hasn't moved beyond ``pos_eps``
        and the control state is unchanged, the previous object is returned so
        the IK loop can skip a redundant solve.
        """
        if now is None:
            now = time.perf_counter()
        with self._lock:
            latest = self._latest
            if latest is None:
                return None
            generation = self._generation
            loss_seq_l = self._tracking_loss_seq["left"]
            loss_seq_r = self._tracking_loss_seq["right"]
            force_untracked_l = (
                loss_seq_l > self._tracking_loss_delivered["left"]
                or not latest.l_tracked
            )
            force_untracked_r = (
                loss_seq_r > self._tracking_loss_delivered["right"]
                or not latest.r_tracked
            )
            if not self.enabled or self._clock_offset is None or len(self._caps) < 2:
                # Passthrough: behave like latest-wins.
                output = latest
                if (not force_untracked_l) != latest.l_tracked or (
                    (not force_untracked_r) != latest.r_tracked
                ):
                    output = latest.model_copy(
                        update={
                            "l_tracked": not force_untracked_l,
                            "r_tracked": not force_untracked_r,
                        }
                    )
                self._tracking_loss_delivered["left"] = max(
                    self._tracking_loss_delivered["left"], loss_seq_l
                )
                self._tracking_loss_delivered["right"] = max(
                    self._tracking_loss_delivered["right"], loss_seq_r
                )
                if self._last_out is output:
                    return self._last_out
                self._last_out = output
                self._last_pos = None
                return output

            # The extra half-window playout shift only applies when smoothing
            # is active (client-stamped streams); unstamped streams keep the
            # undelayed playout point so they still render the latest frame.
            smoothing = self._half_smooth > 0.0 and bool(self._t_is_client)
            play = (now - self._clock_offset) - self._delay
            if smoothing:
                play -= self._half_smooth
            caps = self._caps
            frames = self._frames

            # Fixed-lag smoothing: snapshot the window slices under the lock
            # (frames are immutable models; slicing copies only the refs).
            # The slice spans the *rejection* window — wider than the Gaussian
            # smoothing window so the Hampel median sees enough clean frames to
            # out-vote a glitch burst, at no extra latency (the history side is
            # already buffered; the future side is capped by what has arrived).
            # Only client-stamped streams are smoothed: unstamped frames carry
            # arrival timestamps, so a delivery burst collapses distinct poses
            # onto near-identical time coordinates and the weighted average
            # would blend them into a false target. Unstamped streams fall
            # through to the lerp path, which renders the latest frame.
            win_caps: list[float] | None = None
            win_vecs: list[np.ndarray] | None = None
            if smoothing:
                half_rej = self._half_smooth * _REJECT_WINDOW_MULT
                lo = bisect.bisect_left(caps, play - half_rej)
                hi = bisect.bisect_right(caps, play + half_rej)
                if hi - lo >= 3:
                    win_caps = caps[lo:hi]
                    win_vecs = self._vecs[lo:hi]

            if win_vecs is None:
                if play <= caps[0]:
                    a = b = frames[0]
                    alpha = 0.0
                elif play >= caps[-1]:
                    a = b = frames[-1]
                    alpha = 0.0
                else:
                    j = bisect.bisect_right(caps, play)
                    a, b = frames[j - 1], frames[j]
                    span = caps[j] - caps[j - 1]
                    alpha = (play - caps[j - 1]) / span if span > 1e-9 else 0.0
            last_out = self._last_out
            last_pos = self._last_pos
            held_l = self._held["left"]
            held_r = self._held["right"]
            t_is_client = self._t_is_client
            # The rendered pose corresponds to headset-time ``play``. Clamp
            # its timestamp to the available capture range: when input stops,
            # a held last frame must not acquire an ever-newer timestamp and
            # masquerade as a live pose heartbeat.
            stamped_play = min(max(play, caps[0]), caps[-1])
            play_host = stamped_play + self._clock_offset

        if win_vecs is not None and win_caps is not None:
            rendered, pos, l_out, l_live, r_out, r_live = _smooth_window(
                win_vecs,
                win_caps,
                play,
                self._half_smooth,
                self._outlier_k,
                self._outlier_floor,
                latest,
                held_l,
                held_r,
                play_host,
                force_untracked_l=force_untracked_l,
                force_untracked_r=force_untracked_r,
            )
            # _smooth_window uses the unclamped play time for Gaussian
            # weighting; metadata still names the newest capture actually
            # available, never a fabricated time beyond the buffer.
            rendered.t = stamped_play * 1000.0
            with self._lock:
                if generation != self._generation:
                    return None
                warn_l = self._update_hold("left", l_live, held_l, l_out, now)
                warn_r = self._update_hold("right", r_live, held_r, r_out, now)
            for side, warn in (("left", warn_l), ("right", warn_r)):
                if warn:
                    _logger.warning(
                        "%s controller position untracked for %.1fs — holding "
                        "its last optically-tracked pose until tracking returns",
                        side,
                        _HOLD_WARN_AFTER_S,
                    )
        else:
            # Playout stamps are only meaningful for client-stamped streams;
            # unstamped frames keep their original (absent) stamp so the
            # worker's filters fall back to their fixed rate.
            rendered, pos = _interpolate(
                a,
                b,
                alpha,
                latest,
                stamped_play if t_is_client else None,
                play_host,
                force_untracked_l=force_untracked_l,
                force_untracked_r=force_untracked_r,
            )

        # Identity-stable: reuse the previous object when nothing moved and the
        # control state matches, so the consumer's `is` check skips the solve.
        if (
            last_out is not None
            and last_pos is not None
            and _same_control(last_out, rendered)
            and _same_motion(last_pos, pos, self._pos_eps)
        ):
            with self._lock:
                if generation != self._generation:
                    return None
                # Preserve identity for the IK skip while advancing the
                # capture heartbeat to this equal-valued rendered sample.
                # Diagnostics advance independently of motion; the raw frame
                # callback also delivers them without waiting for an IK solve.
                last_out.t = rendered.t
                last_out.t_host = rendered.t_host
                last_out.seq = rendered.seq
                last_out.tracking_quality = rendered.tracking_quality
                self._tracking_loss_delivered["left"] = max(
                    self._tracking_loss_delivered["left"], loss_seq_l
                )
                self._tracking_loss_delivered["right"] = max(
                    self._tracking_loss_delivered["right"], loss_seq_r
                )
            return last_out

        with self._lock:
            if generation != self._generation:
                return None
            self._last_out = rendered
            self._last_pos = pos
            self._tracking_loss_delivered["left"] = max(
                self._tracking_loss_delivered["left"], loss_seq_l
            )
            self._tracking_loss_delivered["right"] = max(
                self._tracking_loss_delivered["right"], loss_seq_r
            )
        return rendered


def _lerp(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return a + alpha * (b - a)


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path quaternion interpolation; ``q`` is ``[x, y, z, w]``."""
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1 = -q1
        d = -d
    if d > 0.9995:  # nearly colinear — nlerp is numerically safer
        q = q0 + alpha * (q1 - q0)
        n = np.linalg.norm(q)
        return q / n if n > 1e-12 else q0
    theta0 = np.arccos(d)
    theta = theta0 * alpha
    q2 = q1 - q0 * d
    n2 = np.linalg.norm(q2)
    if n2 < 1e-12:
        return q0
    q2 = q2 / n2
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def _pos(p: VRPosition) -> np.ndarray:
    return np.array([p.x, p.y, p.z], dtype=np.float64)


def _quat(q: VRQuaternion) -> np.ndarray:
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float64)


def _quat_weighted_mean(quats: np.ndarray, w: np.ndarray, ref_i: int) -> np.ndarray:
    """Weighted mean of ``(n, 4)`` quaternions, hemisphere-aligned to row ``ref_i``.

    Sign-aligning every quaternion to the reference before the weighted sum
    makes the normalized result a good mean for the small angular spreads seen
    within a smoothing window.
    """
    ref = quats[ref_i]
    sign = np.where(quats @ ref < 0.0, -1.0, 1.0)
    q = (w * sign) @ quats
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-12 else ref.copy()


# The Hampel rejection window is this multiple of the smoothing window, so a
# glitch burst as long as the whole smoothing window is still a minority for
# the median and gets rejected. Costs no latency: the extra frames come from
# history already buffered (and whatever future frames have arrived).
_REJECT_WINDOW_MULT = 2.5


# _frame_vec layout: 4 position streams, 2 quaternions, 2 grips, 2 tracked flags.
_VEC_LEE = slice(0, 3)
_VEC_REE = slice(3, 6)
_VEC_LEL = slice(6, 9)
_VEC_REL = slice(9, 12)
_VEC_LQ = slice(12, 16)
_VEC_RQ = slice(16, 20)
_VEC_LGRIP = 20
_VEC_RGRIP = 21
_VEC_LTRK = 22
_VEC_RTRK = 23


def _frame_vec(f: VRFrame) -> np.ndarray:
    """Flatten a frame's motion fields into a (24,) float64 vector.

    Computed once per received frame so the smoothing render never walks the
    pydantic models on the hot sampling path.
    """
    lp, rp, le, re = f.l_ee.position, f.r_ee.position, f.l_elbow, f.r_elbow
    lq, rq = f.l_ee.quaternion, f.r_ee.quaternion
    return np.array(
        [
            lp.x, lp.y, lp.z,
            rp.x, rp.y, rp.z,
            le.x, le.y, le.z,
            re.x, re.y, re.z,
            lq.x, lq.y, lq.z, lq.w,
            rq.x, rq.y, rq.z, rq.w,
            f.l_grip, f.r_grip,
            1.0 if f.l_tracked else 0.0,
            1.0 if f.r_tracked else 0.0,
        ],
        dtype=np.float64,
    )  # fmt: skip


def _hampel_mean(
    Vt: np.ndarray,
    gt: np.ndarray,
    ee_sl: slice,
    q_sl: slice,
    el_sl: slice,
    outlier_k: float,
    outlier_floor: float,
) -> np.ndarray:
    """Hampel-rejected Gaussian mean of one hand's streams over ``Vt``.

    Returns the (10,) vector ``[ee_pos(3), ee_quat(4), elbow(3)]``.
    """
    m = len(Vt)
    inlier = np.ones(m, dtype=bool)
    if outlier_k > 0.0 and m >= 3:
        # (m, 2, 3): this hand's EE + elbow position streams. Medians use
        # np.partition (upper median for even m) — np.median's generality is
        # ~10x the cost on windows this small, and robust statistics don't
        # care about the midpoint averaging.
        P = np.stack((Vt[:, ee_sl], Vt[:, el_sl]), axis=1)
        mid = m // 2
        med = np.partition(P, mid, axis=0)[mid]  # (2, 3)
        diff = P - med
        d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))  # (m, 2)
        mad = np.partition(d, mid, axis=0)[mid]  # (2,)
        thresh = np.maximum(outlier_k * 1.4826 * mad, outlier_floor)
        inlier = np.all(d <= thresh, axis=1)
        if int(inlier.sum()) < 2:
            # Degenerate (e.g. bimodal window mid-jump): rejecting almost
            # everything would leave a meaningless average, so keep all frames.
            inlier[:] = True

    w = gt * inlier
    w = w / w.sum()
    ref_i = int(np.argmax(w))
    out = np.empty(10)
    out[0:3] = w @ Vt[:, ee_sl]
    out[3:7] = _quat_weighted_mean(Vt[:, q_sl], w, ref_i)
    out[7:10] = w @ Vt[:, el_sl]
    return out


def _hand_mean(
    V: np.ndarray,
    g: np.ndarray,
    trk: np.ndarray,
    ee_sl: slice,
    q_sl: slice,
    el_sl: slice,
    outlier_k: float,
    outlier_floor: float,
    held: np.ndarray | None,
    force_untracked: bool = False,
) -> tuple[np.ndarray, bool]:
    """Weighted mean of one hand's streams over its tracked, inlier frames.

    Returns ``(out, live)`` where ``out`` is the (10,) vector
    ``[ee_pos(3), ee_quat(4), elbow(3)]`` rendered for this hand:

      - some frames tracked: Hampel-rejected Gaussian mean over the tracked
        frames only, ``live=True``;
      - none tracked, held pose available: the held pose, ``live=False`` —
        the arm holds instead of chasing inertial dead-reckoning drift;
      - none tracked, nothing held (the stream has never carried a tracked
        frame, e.g. a runtime that always reports emulated positions): the
        same Hampel-rejected mean over all frames, ``live=False`` — exactly
        the pre-gating behaviour rather than freezing teleop.
    """
    if force_untracked or not bool(trk.any()):
        if held is not None:
            return held, False
        visible = trk if bool(trk.any()) else np.ones(len(V), dtype=bool)
        return (
            _hampel_mean(
                V[visible],
                g[visible],
                ee_sl,
                q_sl,
                el_sl,
                outlier_k,
                outlier_floor,
            ),
            False,
        )

    all_tracked = bool(trk.all())
    Vt = V if all_tracked else V[trk]
    gt = g if all_tracked else g[trk]
    return _hampel_mean(Vt, gt, ee_sl, q_sl, el_sl, outlier_k, outlier_floor), True


def _smooth_window(
    vecs: list[np.ndarray],
    caps: list[float],
    play: float,
    half_window: float,
    outlier_k: float,
    outlier_floor: float,
    latest: VRFrame,
    held_l: np.ndarray | None,
    held_r: np.ndarray | None,
    t_host: float | None = None,
    *,
    force_untracked_l: bool = False,
    force_untracked_r: bool = False,
) -> tuple[VRFrame, np.ndarray, np.ndarray, bool, np.ndarray, bool]:
    """Render the Gaussian-weighted, outlier-rejected mean pose of a window.

    ``vecs`` (per-frame :func:`_frame_vec` vectors) spans the wide *rejection*
    window; the Gaussian sigma comes from the narrower smoothing
    ``half_window``, so frames beyond the smoothing window carry negligible
    weight — *unless* the frames near the playout point are rejected as
    glitches, in which case the nearest clean frames dominate the renormalized
    weights and the output bridges smoothly across the glitch.

    Each hand is rendered independently by :func:`_hand_mean`: frames the
    headset marked untracked (inertially dead-reckoned) are excluded outright,
    then Hampel rejection drops statistical outliers among the tracked frames
    — a frame whose EE or elbow position deviates from the tracked median by
    more than ``outlier_k * 1.4826 * MAD`` (floored at ``outlier_floor``
    metres) is excluded entirely, orientation included, since a glitched
    tracking sample corrupts position and orientation together. The MAD scale
    grows with genuine motion spread, so fast intentional moves are never
    flagged; only a minority cluster far from the median is. Grips are
    electronic reads, valid regardless of optical tracking, and are averaged
    over every frame. Control state comes from ``latest``, exactly like
    :func:`_interpolate`.

    Returns ``(frame, pos_vector, l_out, l_live, r_out, r_live)`` where
    ``l_out`` / ``r_out`` are each hand's rendered (10,) vectors and ``l_live``
    / ``r_live`` flag whether that hand was rendered from tracked frames (the
    caller adopts it as the new held pose) rather than held or passed through.
    """
    V = np.stack(vecs)  # (n, 24)
    t = np.array(caps, dtype=np.float64)

    # Gaussian weights centred on the playout point; smoothing-window edges sit
    # at ~2 sigma so the average is dominated by frames near the playout time.
    sigma = max(half_window / 2.0, 1e-6)
    g = np.exp(-0.5 * ((t - play) / sigma) ** 2)
    w_all = g / g.sum()

    l_grip = float(w_all @ V[:, _VEC_LGRIP])
    r_grip = float(w_all @ V[:, _VEC_RGRIP])

    l_out, l_live = _hand_mean(
        V,
        g,
        V[:, _VEC_LTRK] > 0.5,
        _VEC_LEE,
        _VEC_LQ,
        _VEC_LEL,
        outlier_k,
        outlier_floor,
        held_l,
        force_untracked_l,
    )
    r_out, r_live = _hand_mean(
        V,
        g,
        V[:, _VEC_RTRK] > 0.5,
        _VEC_REE,
        _VEC_RQ,
        _VEC_REL,
        outlier_k,
        outlier_floor,
        held_r,
        force_untracked_r,
    )

    frame, pos = _build_frame(
        l_out[0:3],
        l_out[3:7],
        r_out[0:3],
        r_out[3:7],
        l_out[7:10],
        r_out[7:10],
        l_grip,
        r_grip,
        latest,
        play,
        t_host,
        l_tracked=l_live,
        r_tracked=r_live,
    )
    return frame, pos, l_out, l_live, r_out, r_live


def _interpolate(
    a: VRFrame,
    b: VRFrame,
    alpha: float,
    latest: VRFrame,
    play: float | None,
    t_host: float | None = None,
    *,
    force_untracked_l: bool = False,
    force_untracked_r: bool = False,
) -> tuple[VRFrame, np.ndarray]:
    """Interpolate motion between ``a`` and ``b``; take control state from
    ``latest``. Returns ``(frame, pos_vector)`` where ``pos_vector`` is the
    concatenated EE+elbow positions used for the change/identity check."""
    l_ee_p = _lerp(_pos(a.l_ee.position), _pos(b.l_ee.position), alpha)
    r_ee_p = _lerp(_pos(a.r_ee.position), _pos(b.r_ee.position), alpha)
    l_ee_q = _slerp(_quat(a.l_ee.quaternion), _quat(b.l_ee.quaternion), alpha)
    r_ee_q = _slerp(_quat(a.r_ee.quaternion), _quat(b.r_ee.quaternion), alpha)
    l_el = _lerp(_pos(a.l_elbow), _pos(b.l_elbow), alpha)
    r_el = _lerp(_pos(a.r_elbow), _pos(b.r_elbow), alpha)
    l_grip = float(a.l_grip + alpha * (b.l_grip - a.l_grip))
    r_grip = float(a.r_grip + alpha * (b.r_grip - a.r_grip))
    return _build_frame(
        l_ee_p,
        l_ee_q,
        r_ee_p,
        r_ee_q,
        l_el,
        r_el,
        l_grip,
        r_grip,
        latest,
        play,
        t_host,
        l_tracked=(not force_untracked_l and a.l_tracked and b.l_tracked),
        r_tracked=(not force_untracked_r and a.r_tracked and b.r_tracked),
    )


def _build_frame(
    l_ee_p: np.ndarray,
    l_ee_q: np.ndarray,
    r_ee_p: np.ndarray,
    r_ee_q: np.ndarray,
    l_el: np.ndarray,
    r_el: np.ndarray,
    l_grip: float,
    r_grip: float,
    latest: VRFrame,
    play: float | None,
    t_host: float | None = None,
    *,
    l_tracked: bool,
    r_tracked: bool,
) -> tuple[VRFrame, np.ndarray]:
    """Assemble a rendered frame; motion from the args, control state from
    ``latest``. Returns ``(frame, pos_vector)`` where ``pos_vector`` is the
    concatenated EE+elbow positions used for the change/identity check.

    ``play`` is the playout time this pose was rendered at (client-clock
    seconds); it becomes the frame's ``t`` so downstream consumers timestamp
    the *motion* correctly — the IK worker's One Euro filters use consecutive
    ``t`` values as true sample spacing. ``None`` (unstamped stream) falls
    back to the latest arrival stamp.

    ``t_host`` is the same playout instant mapped onto the host clock
    (``time.perf_counter`` seconds); it becomes the frame's ``t_host`` for
    consumers that align dataset rows to capture time (Mantis recording).

    Uses ``model_construct`` (no validation) with explicit ``float()``
    conversion: this runs per sample on the IK dispatch thread and the fields
    are numerics we computed ourselves, so validation is pure overhead.

    Grips from a managed tracker bridge are control state too: they are the
    rig triggers' latest CAN reads, sampled independently of the tracker
    pose, and Mantis recording pairs them with the newest tracker pose rather
    than the delayed playout. Delaying and smoothing them like motion made the
    grippers lag the triggers by the full playout delay, and left the recorded
    grip command that far behind the recorded pose.
    """
    if latest.pose_source_kind == "tracker":
        l_grip, r_grip = latest.l_grip, latest.r_grip
    frame = VRFrame.model_construct(
        l_ee=VRPose.model_construct(
            position=VRPosition.model_construct(
                x=float(l_ee_p[0]), y=float(l_ee_p[1]), z=float(l_ee_p[2])
            ),
            quaternion=VRQuaternion.model_construct(
                x=float(l_ee_q[0]),
                y=float(l_ee_q[1]),
                z=float(l_ee_q[2]),
                w=float(l_ee_q[3]),
            ),
        ),
        r_ee=VRPose.model_construct(
            position=VRPosition.model_construct(
                x=float(r_ee_p[0]), y=float(r_ee_p[1]), z=float(r_ee_p[2])
            ),
            quaternion=VRQuaternion.model_construct(
                x=float(r_ee_q[0]),
                y=float(r_ee_q[1]),
                z=float(r_ee_q[2]),
                w=float(r_ee_q[3]),
            ),
        ),
        l_elbow=VRPosition.model_construct(
            x=float(l_el[0]), y=float(l_el[1]), z=float(l_el[2])
        ),
        r_elbow=VRPosition.model_construct(
            x=float(r_el[0]), y=float(r_el[1]), z=float(r_el[2])
        ),
        l_grip=float(l_grip),
        r_grip=float(r_grip),
        # Control state is responsive: always the latest received, never delayed.
        l_lock=latest.l_lock,
        r_lock=latest.r_lock,
        reset=latest.reset,
        state=latest.state,
        episode_outcome=latest.episode_outcome,
        episode_end_t_host=latest.episode_end_t_host,
        lock_release_id=latest.lock_release_id,
        t=(play * 1000.0) if play is not None else latest.t,
        seq=latest.seq,
        t_host=t_host,
        pose_source_id=latest.pose_source_id,
        pose_source_kind=latest.pose_source_kind,
        l_pose_profile=latest.l_pose_profile,
        r_pose_profile=latest.r_pose_profile,
        l_pose_space=latest.l_pose_space,
        r_pose_space=latest.r_pose_space,
        l_tracked=l_tracked,
        r_tracked=r_tracked,
        l_trigger_live=latest.l_trigger_live,
        r_trigger_live=latest.r_trigger_live,
        tracking_quality=latest.tracking_quality,
        # Cart input is control state, not delayed motion. Preserve the newest
        # thumbstick/click values exactly so interpolation cannot neutralize a
        # drive command or keep a stale lift command alive (the IK worker also
        # reads them from this rendered frame for box-mode width / tilt).
        l_stick_x=latest.l_stick_x,
        l_stick_y=latest.l_stick_y,
        r_stick_x=latest.r_stick_x,
        r_stick_y=latest.r_stick_y,
        l_stick_click=latest.l_stick_click,
        r_stick_click=latest.r_stick_click,
        stow=latest.stow,
        # The headset's own pose turns the motorized head, which smooths it
        # itself, so it is passed on as received.
        head=latest.head,
        head_neutral_yaw=latest.head_neutral_yaw,
        head_neutral_pitch=latest.head_neutral_pitch,
    )
    motion = np.concatenate(
        [
            l_ee_p,
            r_ee_p,
            l_el,
            r_el,
            l_ee_q,
            r_ee_q,
            np.array([l_grip, r_grip]),
        ]
    )
    return frame, motion


def _same_motion(a: np.ndarray, b: np.ndarray, eps: float) -> bool:
    """Whether position, orientation, and analog grips are all unchanged."""
    if a.shape != (22,) or b.shape != (22,):
        return False
    if float(np.max(np.abs(a[:12] - b[:12]))) >= eps:
        return False
    for q_slice in (slice(12, 16), slice(16, 20)):
        qa = a[q_slice]
        qb = b[q_slice]
        denom = float(np.linalg.norm(qa) * np.linalg.norm(qb))
        if denom <= 1e-12:
            return False
        dot = float(np.clip(abs(float(np.dot(qa, qb))) / denom, 0.0, 1.0))
        if 2.0 * float(np.arccos(dot)) >= eps:
            return False
    return float(np.max(np.abs(a[20:22] - b[20:22]))) < eps


# Thumbstick deflection below this is idle for the identity-stable check.
_STICK_IDLE = 0.05


def _same_control(a: VRFrame, b: VRFrame) -> bool:
    # A deflected stick is never "unchanged": box mode integrates the stick
    # (grip width / tilt) over time in the IK worker, which only runs on a fresh frame, so a
    # held stick with a still hand must keep producing new frames.
    if (
        abs(b.l_stick_x) > _STICK_IDLE
        or abs(b.l_stick_y) > _STICK_IDLE
        or abs(b.r_stick_x) > _STICK_IDLE
        or abs(b.r_stick_y) > _STICK_IDLE
    ):
        return False
    return (
        a.l_lock == b.l_lock
        and a.r_lock == b.r_lock
        and a.reset == b.reset
        and a.state == b.state
        and a.episode_outcome == b.episode_outcome
        and a.episode_end_t_host == b.episode_end_t_host
        and a.lock_release_id == b.lock_release_id
        and a.pose_source_id == b.pose_source_id
        and a.pose_source_kind == b.pose_source_kind
        and a.l_pose_profile == b.l_pose_profile
        and a.r_pose_profile == b.r_pose_profile
        and a.l_pose_space == b.l_pose_space
        and a.r_pose_space == b.r_pose_space
        and a.l_tracked == b.l_tracked
        and a.r_tracked == b.r_tracked
        and a.l_trigger_live == b.l_trigger_live
        and a.r_trigger_live == b.r_trigger_live
        and a.l_stick_x == b.l_stick_x
        and a.l_stick_y == b.l_stick_y
        and a.r_stick_x == b.r_stick_x
        and a.r_stick_y == b.r_stick_y
        and a.l_stick_click == b.l_stick_click
        and a.r_stick_click == b.r_stick_click
        and a.stow == b.stow
    )
