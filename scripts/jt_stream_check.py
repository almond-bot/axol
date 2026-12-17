"""Stream a CSV through motion_control and Joint Tracker over a noisy link and time it.

Each CSV row is resampled to ``--input-hz`` and delivered one point at a time,
the way a teleop link delivers targets. The link adds a half-normal delay per
point (``--jitter-ms``), drops points at random (``--drop-rate``) and goes
silent for ``--stall-ms`` every ``--stall-every-s`` seconds. Delays never
reorder points.

Without ``--skip-motion`` the run is:

1. Show the CSV's first point in a Viser preview (``http://<host>:<--viser-port>``).
   Each press of Enter plays the CSV there.
2. Wait for the operator to type ``MOVE``. Any other text stops with nothing moved.
3. Bring up both arms with the panel settings and the given Joint Tracker models,
   move to the CSV's first point, and check that the arms arrived.
4. Stream the CSV through ``Axol.motion_control``, so every point goes through
   ``AxolArm.motion_control``, ``JointTrackerShaper`` and out to the robot.
5. Return to rest, whatever happened, then disable.

With ``--skip-motion`` nothing connects to the robot: the same noisy stream
drives one ``JointTrackerShaper`` per arm, whose send only records each point.

Only the CSV stream is measured, not the moves to the start and back to rest.
Per arm, the report gives:

- solve compute time against the ``1 / --jt-hz`` budget (as in reforge-core's
  Joint Tracker speed benchmark),
- spacing between sends, which should sit at ``1 / --jt-hz``,
- latency from a point's arrival at the shaper to its compensated send,
- points delivered, solved, overwritten before a solve, filler solves and
  skipped intervals,
- with motion, measured minus target joint position at each send.

The report prints and is written as JSON (``--out``).

CSV format: a header, then one row per sample. Columns are ``time_s`` [s],
then for ``left`` and ``right`` in turn the seven arm joints
``<side>_shoulder_1`` ... ``<side>_wrist_3`` [rad, joint frame] and
``<side>_gripper`` (the value ``motion_control`` takes). ``time_s`` must
increase.

    uv run python scripts/jt_stream_check.py scripts/data/jt_stream_check.csv \
        --left-model-dir ~/joint-tracker/left \
        --right-model-dir ~/joint-tracker/right [--skip-motion]
    uv run python scripts/jt_stream_check.py --write-sample scripts/data/jt_stream_check.csv

Stop ``axol serve`` first (``sudo systemctl stop axol``): this script takes the
CAN buses itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from almond_axol.constants import ARM_JOINTS
from almond_axol.robot.config import ArmConfig

SIDES = ("left", "right")
ARM_WIDTH = len(ARM_JOINTS) + 1  # seven arm joints, then the gripper
COLUMNS = ["time_s"] + [
    f"{side}_{name}"
    for side in SIDES
    for name in [j.value for j in ARM_JOINTS] + ["gripper"]
]
SUMMARY_PERCENTILES = (50.0, 90.0, 99.0)
SHAPER_LOG = "almond_axol.robot.joint_tracker"
PLAN_SPEED_RAD_S = 0.1 * math.pi  # move to the start and back to rest, as tune.motion
PLAN_MIN_DURATION_S = 1.5
START_TOLERANCE_RAD = 0.05  # largest joint error accepted at the start pose
SETTLE_S = 0.5  # hold before the measured stream, and after its last point
DEFAULT_OUT_DIR = Path.home() / ".almond" / "jt_stream_check"

# Sample CSV: rest at the tuning start pose, then two raised-cosine excursions in
# which all seven joints of both arms move on every row. Offsets are for the
# right arm; the left arm mirrors them (every joint negated). wrist_2 stays on its
# outboard side, and the peak speed is SAMPLE_OFFSET_DEG * pi / period.
SAMPLE_RATE_HZ = 120.0
SAMPLE_OFFSET_DEG = (10.0, 10.0, -10.0, -10.0, -10.0, -10.0, -10.0)
SAMPLE_SEGMENTS_S = (("hold", 1.0), ("move", 4.0), ("hold", 0.5), ("move", 1.5))
SAMPLE_END_HOLD_S = 1.0


@dataclass
class ArmTrace:
    """Timing and error records for one arm over the measured stream."""

    side: str
    arrivals_s: list[float] = field(default_factory=list)  # per point index
    solves: list[tuple[float, float, int]] = field(default_factory=list)
    sends_s: list[float] = field(default_factory=list)
    errors_rad: list[list[float]] = field(default_factory=list)
    skipped_intervals: int = 0
    active: bool = False


class _SkipCounter(logging.Handler):
    """Count the intervals the shaper reports as skipped, per arm."""

    def __init__(self, traces: dict[str, ArmTrace]) -> None:
        super().__init__(logging.WARNING)
        self._traces = traces

    def emit(self, record: logging.LogRecord) -> None:
        if "skipped" not in record.msg or not isinstance(record.args, tuple):
            return
        side, skipped = record.args[0], record.args[1]
        trace = self._traces.get(str(side))
        if trace is not None and trace.active:
            trace.skipped_intervals += int(skipped)


def instrument(
    shaper: Any,
    trace: ArmTrace,
    measured_rad: Callable[[], np.ndarray] | None,
) -> None:
    """Wrap one shaper's submit, solve and send to record timing while active.

    The wrappers are instance attributes, so ``AxolArm.motion_control`` and the
    worker call them in place of the methods. A point is identified by the array
    ``submit`` stores, which the worker passes to the solve unchanged, so a
    repeated index is a filler.

    Args:
        shaper: The ``JointTrackerShaper`` to wrap.
        trace: Records for this arm. Nothing is recorded while it is inactive.
        measured_rad: Returns the arm's measured joint positions [rad, joint
            frame], or ``None`` with no robot.
    """
    submit, solve, send = shaper.submit, shaper._solve, shaper._send
    index_of: dict[int, int] = {}
    points: list[np.ndarray] = []  # keeps each array alive, so its id stays unique

    def timed_submit(q: np.ndarray) -> None:
        submit(q)
        if trace.active:
            index_of[id(shaper._latest)] = len(trace.arrivals_s)
            points.append(shaper._latest)
            trace.arrivals_s.append(time.monotonic())

    def timed_solve(generation: int, target: np.ndarray) -> np.ndarray | None:
        start_s = time.monotonic()
        out = solve(generation, target)
        if trace.active:
            trace.solves.append(
                (start_s, time.monotonic(), index_of.get(id(target), -1))
            )
        return out

    async def timed_send(q: np.ndarray) -> None:
        if trace.active:
            trace.sends_s.append(time.monotonic())
            index = trace.solves[-1][2] if trace.solves else -1
            if measured_rad is not None and index >= 0:
                error = measured_rad() - points[index][: len(ARM_JOINTS)]
                trace.errors_rad.append(error.tolist())
        await send(q)

    shaper.submit, shaper._solve, shaper._send = timed_submit, timed_solve, timed_send


def summarize_ms(values_s: np.ndarray) -> dict[str, float | int]:
    """Count, mean, std, min, p50, p90, p99 and max of durations, in ms."""
    if values_s.size == 0:
        return {"count": 0}
    values_ms = 1e3 * values_s
    p50, p90, p99 = np.percentile(values_ms, SUMMARY_PERCENTILES)
    return {
        "count": int(values_ms.size),
        "mean_ms": float(values_ms.mean()),
        "std_ms": float(values_ms.std()),
        "min_ms": float(values_ms.min()),
        "p50_ms": float(p50),
        "p90_ms": float(p90),
        "p99_ms": float(p99),
        "max_ms": float(values_ms.max()),
    }


def summarize_arm(trace: ArmTrace, budget_s: float) -> dict[str, Any]:
    """Reduce one arm's records to the report fields.

    Args:
        trace: The arm's records.
        budget_s: Joint Tracker interval [s], the compute budget per solve.
    Returns:
        Compute, send-spacing and latency distributions, counts and, with
        motion, per-joint error.
    """
    solves = np.array(trace.solves, dtype=float).reshape(-1, 3)
    compute_s = solves[:, 1] - solves[:, 0]
    indices = solves[:, 2].astype(int)
    sends_s = np.array(trace.sends_s)
    # The worker sends right after each solve, so solve i pairs with send i.
    paired = min(len(indices), len(sends_s))
    first = np.zeros(len(indices), dtype=bool)
    first[np.unique(indices, return_index=True)[1]] = True
    first &= indices >= 0
    arrivals_s = np.array(trace.arrivals_s)
    latency_s = np.array(
        [sends_s[i] - arrivals_s[indices[i]] for i in range(paired) if first[i]]
    )
    compute = summarize_ms(compute_s)
    over = int(np.count_nonzero(compute_s > budget_s))
    compute.update(
        budget_ms=1e3 * budget_s,
        margin_p99_ms=1e3 * budget_s - compute.get("p99_ms", 0.0),
        over_budget_count=over,
        over_budget_percent=100.0 * over / max(1, compute_s.size),
    )
    summary: dict[str, Any] = {
        "compute": compute,
        "send_spacing": summarize_ms(np.diff(sends_s)),
        "arrival_to_send_latency": summarize_ms(latency_s),
        "points_delivered": len(arrivals_s),
        "points_solved": int(np.count_nonzero(first)),
        "points_overwritten": len(arrivals_s) - int(np.count_nonzero(first)),
        "filler_solves": int(np.count_nonzero(~first & (indices >= 0))),
        "skipped_intervals": trace.skipped_intervals,
    }
    if trace.errors_rad:
        error_deg = np.degrees(np.array(trace.errors_rad))
        summary["tracking_error_deg"] = {
            j.value: {
                "rms": float(np.sqrt(np.mean(error_deg[:, k] ** 2))),
                "max_abs": float(np.max(np.abs(error_deg[:, k]))),
            }
            for k, j in enumerate(ARM_JOINTS)
        }
    return summary


def print_report(summaries: dict[str, dict[str, Any]]) -> None:
    """Print the per-arm report."""
    for side, s in summaries.items():
        c = s["compute"]
        print(f"\n{side} arm")
        for name in ("compute", "send_spacing", "arrival_to_send_latency"):
            d = s[name]
            if d["count"] == 0:
                print(f"  {name:<24} no samples")
                continue
            print(
                f"  {name:<24} n={d['count']:<5} p50 {d['p50_ms']:7.3f}  "
                f"p90 {d['p90_ms']:7.3f}  p99 {d['p99_ms']:7.3f}  "
                f"max {d['max_ms']:7.3f} ms"
            )
        print(
            f"  budget {c['budget_ms']:.3f} ms, budget - p99 "
            f"{c.get('margin_p99_ms', 0.0):.3f} ms, over budget "
            f"{c['over_budget_count']} ({c['over_budget_percent']:.2f}%)"
        )
        print(
            f"  points delivered {s['points_delivered']}, solved "
            f"{s['points_solved']}, overwritten {s['points_overwritten']}, "
            f"filler solves {s['filler_solves']}, skipped intervals "
            f"{s['skipped_intervals']}"
        )
        for joint, e in s.get("tracking_error_deg", {}).items():
            print(
                f"  error {joint:<11} rms {e['rms']:6.2f} deg  max {e['max_abs']:6.2f} deg"
            )


def load_csv(path: Path, input_hz: float) -> np.ndarray:
    """Load the CSV and resample it to the input rate.

    Returns:
        Points, shape ``(N, 2, 8)``: per point, the left and right ``(8,)`` targets.
    """
    with path.open() as handle:
        header = handle.readline().strip().split(",")
    if header != COLUMNS:
        raise SystemExit(f"{path}: the header must be {','.join(COLUMNS)}")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    t_s = data[:, 0]
    if t_s.size < 2 or np.any(np.diff(t_s) <= 0.0):
        raise SystemExit(f"{path}: time_s must increase over at least two rows")
    grid_s = np.arange(t_s[0], t_s[-1] + 0.5 / input_hz, 1.0 / input_hz)
    columns = [np.interp(grid_s, t_s, data[:, k]) for k in range(1, data.shape[1])]
    return np.stack(columns, axis=1).reshape(-1, 2, ARM_WIDTH)


def write_sample(path: Path) -> None:
    """Write the sample CSV described at ``SAMPLE_*``."""
    from almond_axol.tuning.motion import start_pose

    start_rad = start_pose().reshape(2, len(ARM_JOINTS))
    right_offset_rad = np.radians(SAMPLE_OFFSET_DEG)
    blend: list[float] = []
    for kind, duration_s in SAMPLE_SEGMENTS_S:
        phase = np.arange(int(round(duration_s * SAMPLE_RATE_HZ))) / (
            duration_s * SAMPLE_RATE_HZ
        )
        blend += list(
            np.zeros_like(phase)
            if kind == "hold"
            else 0.5 * (1 - np.cos(2 * np.pi * phase))
        )
    blend += [0.0] * int(round(SAMPLE_END_HOLD_S * SAMPLE_RATE_HZ))
    rows = []
    for k, b in enumerate(blend):
        left = start_rad[0] - b * right_offset_rad
        right = start_rad[1] + b * right_offset_rad
        rows.append([k / SAMPLE_RATE_HZ, *left, 0.0, *right, 0.0])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.array(rows),
        delimiter=",",
        header=",".join(COLUMNS),
        comments="",
        fmt="%.6f",
    )
    print(f"Wrote {len(rows)} rows to {path}")


def delivery_schedule(
    n_points: int, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray]:
    """Pick which points the noisy link delivers, and when.

    Returns:
        Indices of the delivered points and their delivery times [s] from the
        start of the stream. Times never decrease, so points stay in order.
    """
    rng = np.random.default_rng(args.seed)
    nominal_s = np.arange(n_points) / args.input_hz
    keep = rng.random(n_points) >= args.drop_rate
    if args.stall_every_s > 0.0 and args.stall_ms > 0.0:
        in_stall = (nominal_s >= args.stall_every_s) & (
            nominal_s % args.stall_every_s < args.stall_ms / 1e3
        )
        keep &= ~in_stall
    keep[0] = True  # the first point starts Joint Tracker's grid
    delay_s = np.abs(rng.normal(0.0, args.jitter_ms / 1e3, n_points))
    at_s = np.maximum.accumulate(nominal_s + delay_s)
    return np.flatnonzero(keep), at_s[keep]


async def stream(
    points: np.ndarray,
    args: argparse.Namespace,
    deliver: Callable[[np.ndarray, np.ndarray], Any],
    traces: dict[str, ArmTrace],
) -> None:
    """Deliver the points on the noisy schedule, recording while it runs.

    Args:
        points: Shape ``(N, 2, 8)`` left and right targets.
        args: Parsed command line, for the link settings.
        deliver: Sends one left and right target; may be a coroutine function.
        traces: Per-arm records, active only during this stream.
    """
    indices, at_s = delivery_schedule(len(points), args)
    loop = asyncio.get_running_loop()
    for trace in traces.values():
        trace.active = True
    start_s = loop.time()
    for index, offset_s in zip(indices, at_s):
        await asyncio.sleep(max(0.0, start_s + offset_s - loop.time()))
        result = deliver(points[index][0], points[index][1])
        if asyncio.iscoroutine(result):
            await result
    await asyncio.sleep(SETTLE_S)  # let the last point and a few fillers go out
    for trace in traces.values():
        trace.active = False
    print(
        f"Streamed {len(indices)} of {len(points)} points "
        f"({len(points) - len(indices)} dropped by the link)."
    )


async def preview(points: np.ndarray, args: argparse.Namespace) -> bool:
    """Play the CSV in a Viser preview on request, then ask the operator for MOVE.

    The viewer loads its model in the background and shows only what happens
    while a browser is connected, so playback waits for the operator: Enter
    plays the CSV, as often as wanted.

    Returns:
        Whether the operator typed MOVE.
    """
    from almond_axol.robot.sim import Sim

    sim = Sim(port=args.viser_port)
    await sim.enable()
    try:
        await sim.motion_control(left=points[0][0], right=points[0][1])
        print(f"Preview at http://{socket.gethostname()}:{args.viser_port}")
        prompt = "Open the preview, then press Enter to play the CSV: "
        while True:
            answer = (await asyncio.to_thread(input, prompt)).strip()
            if answer:
                return answer == "MOVE"
            period_s = 1.0 / args.input_hz
            for left, right in points:
                await sim.motion_control(left=left, right=right)
                await asyncio.sleep(period_s)
            prompt = (
                "Type MOVE to run this on the robot, press Enter to play it "
                "again, or type anything else to stop: "
            )
    finally:
        await sim.disable()


async def run_skip_motion(
    points: np.ndarray, args: argparse.Namespace, traces: dict[str, ArmTrace]
) -> None:
    """Drive one shaper per arm with the noisy stream; nothing is sent anywhere."""
    from almond_axol.robot.joint_tracker import JointTrackerShaper

    async def discard(_q: np.ndarray) -> None:
        return None

    shapers = {
        side: JointTrackerShaper(model_dir, 1.0 / args.jt_hz, discard, label=side)
        for side, model_dir in (
            ("left", args.left_model_dir),
            ("right", args.right_model_dir),
        )
    }
    for side, shaper in shapers.items():
        instrument(shaper, traces[side], None)

    def deliver(left: np.ndarray, right: np.ndarray) -> None:
        shapers["left"].submit(left)
        shapers["right"].submit(right)

    try:
        await stream(points, args, deliver, traces)
    finally:
        for shaper in shapers.values():
            await shaper.aclose()


async def run_motion(
    points: np.ndarray, args: argparse.Namespace, traces: dict[str, ArmTrace]
) -> None:
    """Move to the start, stream through Axol.motion_control, return to rest."""
    from almond_axol.kinematics.solver import KinematicsSolver
    from almond_axol.robot import Axol
    from almond_axol.settings import shared_axol_config
    from almond_axol.teleop.config import VRTeleopConfig
    from almond_axol.teleop.trajectory import plan_collision_aware_trajectory

    config = shared_axol_config()
    config = replace(
        config,
        left=replace(
            config.left,
            joint_tracker_model_dir=args.left_model_dir,
            joint_tracker_hz=args.jt_hz,
        ),
        right=replace(
            config.right,
            joint_tracker_model_dir=args.right_model_dir,
            joint_tracker_hz=args.jt_hz,
        ),
    )
    solver = KinematicsSolver()
    rest = VRTeleopConfig()
    q_rest = np.zeros(solver.num_joints, dtype=np.float32)
    q_rest[solver.left_indices] = rest.rest_pose_left
    q_rest[solver.right_indices] = rest.rest_pose_right
    q_start = q_rest.copy()
    q_start[solver.left_indices] = points[0][0][: len(ARM_JOINTS)]
    q_start[solver.right_indices] = points[0][1][: len(ARM_JOINTS)]

    def snapshot(axol: Any) -> np.ndarray:
        q = q_rest.copy()
        q[solver.left_indices] = axol.left.positions[: len(ARM_JOINTS)]
        q[solver.right_indices] = axol.right.positions[: len(ARM_JOINTS)]
        return q

    async def transit(axol: Any, q_to: np.ndarray) -> None:
        """Move along a collision-aware plan, paced at the input rate."""
        waypoints = plan_collision_aware_trajectory(
            solver,
            snapshot(axol),
            q_to,
            speed=PLAN_SPEED_RAD_S,
            rate=args.input_hz,
            min_duration=PLAN_MIN_DURATION_S,
        )
        left = np.array(points[0][0], dtype=np.float32)
        right = np.array(points[0][1], dtype=np.float32)
        deadline_s = time.monotonic()
        for q in waypoints:
            deadline_s += 1.0 / args.input_hz
            left[: len(ARM_JOINTS)] = np.asarray(q)[solver.left_indices]
            right[: len(ARM_JOINTS)] = np.asarray(q)[solver.right_indices]
            await axol.motion_control(left=left, right=right)
            await asyncio.sleep(max(0.0, deadline_s - time.monotonic()))
        await asyncio.sleep(SETTLE_S)

    robot = Axol(config=config)
    try:
        await robot.enable()
    except Exception:
        print(
            "Could not bring up the robot. If axol serve is running, stop it with "
            "`sudo systemctl stop axol` and try again."
        )
        raise
    try:
        for side, arm in (("left", robot.left), ("right", robot.right)):
            if arm is None or arm._joint_tracker is None:
                raise SystemExit(
                    f"The {side} arm has no Joint Tracker; check its model folder."
                )
            instrument(
                arm._joint_tracker,
                traces[side],
                lambda arm=arm: np.array(arm.positions[: len(ARM_JOINTS)], dtype=float),
            )
        try:
            print("Moving to the first CSV point ...")
            await transit(robot, q_start)
            error_rad = float(np.max(np.abs(snapshot(robot) - q_start)))
            if error_rad > START_TOLERANCE_RAD:
                raise SystemExit(
                    f"The arms stopped {math.degrees(error_rad):.1f} deg from the "
                    "first CSV point. Nothing was streamed."
                )
            print("Streaming the CSV ...")

            async def deliver(left: np.ndarray, right: np.ndarray) -> None:
                await robot.motion_control(left=left, right=right)

            await stream(points, args, deliver, traces)
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nInterrupted. Returning to rest before disabling ...")
        finally:
            current = asyncio.current_task()
            while current is not None and current.cancelling():
                current.uncancel()
            for trace in traces.values():
                trace.active = False
            print("Returning to rest ...")
            try:
                await transit(robot, q_rest)
            except Exception:  # noqa: BLE001 - disabling would drop the arms here
                logging.getLogger(__name__).exception("return to rest failed")
                print(
                    "The arms did not reach rest. Leaving them HOLDING where they "
                    "are and exiting. Power-cycle or re-enable to recover.",
                    flush=True,
                )
                await robot.disconnect()
                os._exit(4)
    finally:
        await robot.disable()


def build_parser() -> argparse.ArgumentParser:
    """Command-line flags."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("csv", type=Path, nargs="?", help="trajectory CSV (format above)")
    p.add_argument(
        "--write-sample", type=Path, help="write the sample CSV here and exit"
    )
    p.add_argument("--left-model-dir", help="left arm Joint Tracker model folder")
    p.add_argument("--right-model-dir", help="right arm Joint Tracker model folder")
    p.add_argument("--jt-hz", type=float, default=ArmConfig().joint_tracker_hz)
    p.add_argument("--input-hz", type=float, default=120.0, help="nominal link rate")
    p.add_argument("--jitter-ms", type=float, default=2.0, help="delay std per point")
    p.add_argument("--drop-rate", type=float, default=0.02, help="fraction dropped")
    p.add_argument(
        "--stall-every-s", type=float, default=3.0, help="0 turns stalls off"
    )
    p.add_argument("--stall-ms", type=float, default=150.0, help="length of each stall")
    p.add_argument("--seed", type=int, default=0, help="seed for the link noise")
    p.add_argument("--skip-motion", action="store_true", help="never touch the robot")
    p.add_argument("--viser-port", type=int, default=8012)
    p.add_argument("--out", type=Path, help="JSON report path")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the check and write the report."""
    args = build_parser().parse_args(argv)
    if args.write_sample is not None:
        write_sample(args.write_sample)
        return 0
    if args.csv is None or not args.left_model_dir or not args.right_model_dir:
        raise SystemExit("Give the CSV, --left-model-dir and --right-model-dir.")
    for name in ("jt_hz", "input_hz"):
        if not getattr(args, name) > 0.0:
            raise SystemExit(f"--{name.replace('_', '-')} must be above zero")
    if not 0.0 <= args.drop_rate < 1.0 or args.jitter_ms < 0.0:
        raise SystemExit("--drop-rate must be in [0, 1) and --jitter-ms at least 0")
    points = load_csv(args.csv, args.input_hz)
    traces = {side: ArmTrace(side) for side in SIDES}
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(SHAPER_LOG).addHandler(_SkipCounter(traces))

    if args.skip_motion:
        asyncio.run(run_skip_motion(points, args, traces))
    else:
        if not sys.stdin.isatty():
            raise SystemExit("Motion needs an interactive terminal to type MOVE.")
        if not asyncio.run(preview(points, args)):
            print("Nothing moved.")
            return 1
        asyncio.run(run_motion(points, args, traces))

    budget_s = 1.0 / args.jt_hz
    summaries = {side: summarize_arm(traces[side], budget_s) for side in SIDES}
    print_report(summaries)
    out = args.out or DEFAULT_OUT_DIR / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "csv": str(args.csv),
        "settings": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "motion": not args.skip_motion,
        "summary": summaries,
        "raw": {
            side: {
                "arrivals_s": t.arrivals_s,
                "solves": t.solves,
                "sends_s": t.sends_s,
                "errors_rad": t.errors_rad,
            }
            for side, t in traces.items()
        },
    }
    out.write_text(json.dumps(document, indent=2))
    print(f"\nReport written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
