"""The agent's built-in tools: arms, base, cameras, lidar, the sim world,
settings, Python and the skill library.

:func:`register` adds them to a :class:`~.tools.ToolRegistry`. Each tool's
docstring is the description the model reads.
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.spatial.transform import Rotation

from . import skills as skill_lib
from . import store
from . import worlds as world_lib
from .code import DEFAULT_TIMEOUT_S, MAX_TIMEOUT_S, run_code
from .perception import (
    COLOR_HUES,
    describe_frame,
    encode_jpeg,
    find_color,
    grid_overlay,
    lidar_image,
    mark_points,
)
from .robot import CameraFrame, Robot, RobotError, Stopped, top_down_quaternion
from .tools import NoArgs, ToolContext, ToolError, ToolOutput, ToolRegistry

ArmName = Literal["left", "right"]
Vec3 = list[float]
# A captured frame stays the one camera_point and camera_find_color use for
# this long, so pixels match the image the model saw.
FRAME_REUSE_S = 120.0

NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (200, 40, 40),
    "orange": (235, 130, 30),
    "yellow": (230, 200, 40),
    "green": (40, 170, 70),
    "cyan": (40, 190, 200),
    "blue": (40, 80, 200),
    "purple": (130, 60, 180),
    "pink": (230, 110, 170),
    "white": (235, 235, 235),
    "gray": (140, 140, 145),
    "black": (30, 30, 30),
    "brown": (140, 95, 55),
    "wood": (170, 120, 70),
}


# -- shared helpers -------------------------------------------------------------------


def _vec(values: list[float], n: int, what: str) -> np.ndarray:
    arr = np.asarray(values, float).reshape(-1)
    if arr.size != n or not np.all(np.isfinite(arr)):
        raise ToolError(f"{what} needs {n} finite numbers.")
    return arr


def _sim(ctx: ToolContext) -> Any:
    from .sim import SimRobot

    robot = ctx.require_robot()
    if not isinstance(robot, SimRobot):
        raise ToolError("This tool works in sim only.")
    return robot


def _robot(ctx: ToolContext) -> Robot:
    return ctx.require_robot()


def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a robot call, turning its errors into tool errors."""
    try:
        return fn(*args, **kwargs)
    except Stopped as exc:
        raise ToolError(str(exc)) from None
    except (RobotError, KeyError, ValueError) as exc:
        raise ToolError(str(exc).strip("'\"")) from None


def _frames(ctx: ToolContext) -> dict[str, CameraFrame]:
    return ctx.services.setdefault("frames", {})


def _frame(ctx: ToolContext, camera: str, fresh: bool = False) -> CameraFrame:
    """The last frame the model saw from ``camera``, or a fresh one."""
    from .plugins import PLUGIN_CAMERAS

    cached = _frames(ctx).get(camera)
    if not fresh and cached is not None and time.time() - cached.stamp < FRAME_REUSE_S:
        return cached
    plugin = PLUGIN_CAMERAS.get(camera)
    frame = _call(plugin) if plugin is not None else _call(_robot(ctx).capture, camera)
    _frames(ctx)[camera] = frame
    return frame


def _round(values: Any, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in np.asarray(values, float).reshape(-1)]


def _color(
    value: str | list[int] | None, default: tuple[int, int, int]
) -> tuple[int, int, int]:
    if value is None:
        return default
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in NAMED_COLORS:
            raise ToolError(
                f"Unknown color {value!r}. Use one of {', '.join(NAMED_COLORS)} or [r, g, b]."
            )
        return NAMED_COLORS[key]
    if len(value) != 3 or not all(0 <= int(v) <= 255 for v in value):
        raise ToolError("A color is a name or [r, g, b] with values 0 to 255.")
    return (int(value[0]), int(value[1]), int(value[2]))


# -- input models ---------------------------------------------------------------------


class WaitArgs(BaseModel):
    seconds: float = Field(gt=0, le=60, description="How long to wait (s).")


class MoveToArgs(BaseModel):
    arm: ArmName
    position: Vec3 = Field(
        description="Gripper tip target [x, y, z] in the torso frame (m)."
    )
    orientation: Literal["keep", "top_down", "quaternion", "rpy"] = Field(
        "keep",
        description=(
            "keep: the tip's current orientation. top_down: gripper pointing "
            "straight down, turned by yaw_deg. quaternion / rpy: an explicit "
            "orientation in the torso frame."
        ),
    )
    yaw_deg: float = Field(
        0.0,
        description=(
            "For top_down: turn about the vertical (deg). 0 closes the fingers "
            "along the torso's x (forward), 90 along y (sideways)."
        ),
    )
    tilt_deg: float = Field(
        0.0,
        ge=0,
        le=60,
        description=(
            "For top_down: lean the fingers forward, away from the robot (deg). "
            "20 to 30 reaches high table tops that straight down can't."
        ),
    )
    quaternion: list[float] | None = Field(
        None, description="[x, y, z, w], for orientation=quaternion."
    )
    rpy_deg: Vec3 | None = Field(
        None, description="Roll, pitch, yaw (deg, extrinsic xyz), for orientation=rpy."
    )


class MoveByArgs(BaseModel):
    arm: ArmName
    dx: float = Field(
        0.0, ge=-0.5, le=0.5, description="Forward (+) / back (m), torso frame."
    )
    dy: float = Field(0.0, ge=-0.5, le=0.5, description="Left (+) / right (m).")
    dz: float = Field(0.0, ge=-0.5, le=0.5, description="Up (+) / down (m).")


class MoveJointsArgs(BaseModel):
    arm: ArmName
    joints: list[float] = Field(
        description="The arm's 7 joint angles (rad), shoulder to wrist."
    )


class GripperArgs(BaseModel):
    arm: ArmName
    opening: float = Field(ge=0.0, le=1.0, description="0 is closed, 1 is fully open.")


class ReachArgs(BaseModel):
    arm: ArmName
    position: Vec3 = Field(description="Tip target [x, y, z] in the torso frame (m).")
    top_down: bool = Field(
        False, description="Check a top-down orientation instead of the current one."
    )
    yaw_deg: float = Field(0.0, description="Yaw for top_down (deg).")
    tilt_deg: float = Field(
        0.0, ge=0, le=60, description="Forward tilt for top_down (deg)."
    )


class DriveArgs(BaseModel):
    vx: float = Field(0.0, ge=-0.6, le=0.6, description="Forward speed (m/s).")
    vy: float = Field(0.0, ge=-0.6, le=0.6, description="Leftward speed (m/s).")
    turn_deg_s: float = Field(
        0.0, ge=-90, le=90, description="Turn rate, counter-clockwise (deg/s)."
    )
    seconds: float = Field(gt=0, le=10, description="How long to drive (s).")


class BaseMoveArgs(BaseModel):
    forward: float = Field(
        0.0, ge=-5, le=5, description="Distance forward (m), robot frame."
    )
    left: float = Field(0.0, ge=-5, le=5, description="Distance to the left (m).")
    turn_deg: float = Field(
        0.0, ge=-180, le=180, description="Turn, counter-clockwise (deg)."
    )


class GoToArgs(BaseModel):
    x: float = Field(description="World x (m).")
    y: float = Field(description="World y (m).")
    yaw_deg: float | None = Field(
        None, description="Final heading (deg); omit to keep the current one."
    )


class LiftArgs(BaseModel):
    raised: float = Field(
        ge=0.0,
        le=1.0,
        description="Lift height as a fraction of its travel (1 is fully raised).",
    )


class CaptureArgs(BaseModel):
    camera: str = Field(
        "overhead", description="overhead (head camera), left_arm or right_arm."
    )
    depth: bool = Field(
        False, description="Also return the depth image (false color, near is warm)."
    )
    grid: bool = Field(
        True, description="Draw a labelled pixel grid to help pick pixel coordinates."
    )


class PixelPoint(BaseModel):
    u: float = Field(description="Pixel column (x).")
    v: float = Field(description="Pixel row (y).")
    label: str = Field(
        "", max_length=24, description="Short label drawn next to the point."
    )


class PointArgs(BaseModel):
    camera: str = Field(
        "overhead", description="The camera of the image the pixels come from."
    )
    points: list[PixelPoint] = Field(min_length=1, max_length=12)


class FindColorArgs(BaseModel):
    camera: str = "overhead"
    color: str | None = Field(None, description=f"One of: {', '.join(COLOR_HUES)}.")
    rgb: list[int] | None = Field(None, description="Or a target color [r, g, b].")
    fresh: bool = Field(
        True, description="Capture a new frame (false reuses the last one)."
    )


class ObjectNameArgs(BaseModel):
    name: str


class AddObjectArgs(BaseModel):
    name: str = Field(description="Unique name, such as red_cup.")
    size: Vec3 = Field(
        description="Extent along x, y, z (m), such as [0.06, 0.06, 0.1]."
    )
    position: list[float] | None = Field(
        None,
        description="World [x, y] of the footprint centre, or [x, y, z] with z the bottom face height.",
    )
    on: str | None = Field(
        None,
        description="Put it on top of this object (centre unless position gives x, y).",
    )
    color: str | list[int] | None = Field(
        None, description=f"A name ({', '.join(NAMED_COLORS)}) or [r, g, b]."
    )
    movable: bool = Field(True, description="Whether a gripper can pick it up.")


class MoveObjectArgs(BaseModel):
    name: str
    position: list[float] | None = Field(
        None, description="World [x, y] or [x, y, z bottom]."
    )
    on: str | None = Field(None, description="Put it on top of this object.")


class WorldNameArgs(BaseModel):
    name: str = Field(
        description="A built-in world (tabletop, teleop, office, empty) or a saved one."
    )


class SaveWorldArgs(BaseModel):
    name: str = Field(description="Letters, digits, - and _ (start with a letter).")
    description: str | None = Field(None, max_length=300)


class RobotPoseArgs(BaseModel):
    x: float
    y: float
    yaw_deg: float = 0.0


class FromMapArgs(BaseModel):
    map: str = Field(description="A saved lidar map's name (see maps_list).")
    cell: float = Field(
        0.1,
        ge=0.05,
        le=0.5,
        description="Wall block size (m). Larger is coarser and faster.",
    )


class SettingsFindArgs(BaseModel):
    query: str = Field(
        "",
        description="Words to match in setting keys, labels and help. Empty lists categories.",
    )


class SettingsSetArgs(BaseModel):
    values: dict[str, Any] = Field(
        description="Setting key to new value. null resets a setting to its default."
    )


class PythonArgs(BaseModel):
    code: str = Field(
        description="Python source. The value of a final expression is returned."
    )
    timeout_s: float = Field(DEFAULT_TIMEOUT_S, ge=1, le=MAX_TIMEOUT_S)


class SkillNameArgs(BaseModel):
    name: str


class SkillSaveArgs(BaseModel):
    name: str = Field(description="snake_case name, such as pick_block.")
    code: str = Field(
        description="The module: a docstring, then def run(robot, **kwargs)."
    )


class SkillRunArgs(BaseModel):
    name: str
    args: dict[str, Any] = Field(
        default_factory=dict, description="Keyword arguments for run()."
    )
    timeout_s: float = Field(DEFAULT_TIMEOUT_S, ge=1, le=MAX_TIMEOUT_S)


# -- registration ---------------------------------------------------------------------


def register(registry: ToolRegistry) -> None:  # noqa: C901 - one block per tool
    """Add the built-in tools to ``registry``."""

    # ---- system --------------------------------------------------------------------

    @registry.tool("robot_info", group="system", effect="read")
    def robot_info(ctx: ToolContext, args: NoArgs) -> Any:
        """Describe the robot: model, gripper, cameras, whether it has a base, lift
        and lidar, and the frame conventions. Call this first in a session."""
        from .plugins import PLUGIN_CAMERAS

        info = _call(_robot(ctx).info)
        if PLUGIN_CAMERAS:
            info["cameras"] = [*info.get("cameras", []), *PLUGIN_CAMERAS]
        info["frames"] = (
            "Torso frame: +x forward, +y left, +z up, metres, origin at the torso. "
            "Arm targets, tip poses and camera points are in this frame. "
            "World frame: the sim world or the map; the base pose (x, y, yaw) is in it."
        )
        return info

    @registry.tool("robot_state", group="system", effect="read")
    def robot_state(ctx: ToolContext, args: NoArgs) -> Any:
        """The robot's current state: arm joints, gripper openings, gripper tip
        poses (torso frame), base pose, lift height, whether anything moves, and
        (in sim) what each gripper holds."""
        return _call(_robot(ctx).state)

    @registry.tool("robot_enable", group="system", effect="act", modes={"robot"})
    def robot_enable(ctx: ToolContext, args: NoArgs) -> Any:
        """Turn the real robot on: the motors hold the arms where they are,
        Jelly connects, and the cameras open with the head camera's depth.
        Call it before anything that moves or looks on the robot. It takes a
        few seconds. The robot turns off by itself after 10 minutes unused."""
        robot = _robot(ctx)
        return _call(robot.enable, cancel=ctx.cancel, notify=ctx.progress)

    @registry.tool("robot_disable", group="system", effect="act", modes={"robot"})
    def robot_disable(ctx: ToolContext, args: NoArgs) -> Any:
        """Turn the real robot off: the arms move to rest, then the motors turn
        off and the cameras close. Call it when the task is done and nothing
        else needs the robot."""
        return _call(_robot(ctx).disable)

    @registry.tool("wait", group="system", effect="read")
    def wait(ctx: ToolContext, args: WaitArgs) -> str:
        """Wait a number of seconds (for something to settle or finish)."""
        ctx.sleep(args.seconds)
        return f"Waited {args.seconds:g} s."

    @registry.tool("stop", group="system", effect="act", always_allowed=True)
    def stop(ctx: ToolContext, args: NoArgs) -> str:
        """Stop every motion (arms, grippers, base, lift) where it is."""
        _robot(ctx).stop()
        return "Stopped all motion."

    # ---- arms ----------------------------------------------------------------------

    def _target_quat(robot: Robot, args: MoveToArgs) -> np.ndarray | None:
        if args.orientation == "keep":
            return None
        if args.orientation == "top_down":
            return top_down_quaternion(
                math.radians(args.yaw_deg), math.radians(args.tilt_deg)
            )
        if args.orientation == "quaternion":
            if args.quaternion is None:
                raise ToolError(
                    "Give quaternion [x, y, z, w] with orientation=quaternion."
                )
            q = _vec(args.quaternion, 4, "quaternion")
            n = float(np.linalg.norm(q))
            if n < 1e-6:
                raise ToolError("The quaternion has zero length.")
            return q / n
        if args.rpy_deg is None:
            raise ToolError("Give rpy_deg [roll, pitch, yaw] with orientation=rpy.")
        return Rotation.from_euler(
            "xyz", _vec(args.rpy_deg, 3, "rpy_deg"), degrees=True
        ).as_quat()

    def _move_report(robot: Robot, arm: str, result: Any) -> dict[str, Any]:
        out = result.to_dict()
        out["tip"] = _call(robot.tip_pose, arm).to_dict()
        state_held = getattr(robot, "held", None)
        if callable(state_held):
            out["held"] = state_held()
        return out

    @registry.tool("arm_move_to", group="arms", effect="act")
    def arm_move_to(ctx: ToolContext, args: MoveToArgs) -> Any:
        """Move a gripper tip to a pose in the torso frame along a planned,
        collision-aware path, and wait until it arrives.

        The tip is the point between the fingertips. For a top-down grasp,
        aim at the object's top centre minus about 2 cm, with orientation
        top_down. When the target is out of reach the arm goes to the closest
        pose it can reach and the status is 'unreachable': read the errors."""
        robot = _robot(ctx)
        pos = _vec(args.position, 3, "position")
        quat = _target_quat(robot, args)
        result = _call(robot.move_tip, args.arm, pos, quat)
        return _move_report(robot, args.arm, result)

    @registry.tool("arm_move_by", group="arms", effect="act")
    def arm_move_by(ctx: ToolContext, args: MoveByArgs) -> Any:
        """Move a gripper tip by an offset in the torso frame, keeping its
        orientation (for approach and lift moves: dz=0.1 lifts 10 cm)."""
        robot = _robot(ctx)
        result = _call(robot.move_tip_relative, args.arm, args.dx, args.dy, args.dz)
        return _move_report(robot, args.arm, result)

    @registry.tool("arm_move_joints", group="arms", effect="act")
    def arm_move_joints(ctx: ToolContext, args: MoveJointsArgs) -> Any:
        """Move one arm to 7 joint angles (rad), shoulder (joint 1) to wrist
        (joint 7) as robot_state lists them, along a collision-aware path. If the angles would put the arm into
        the body or the other arm, it stops short and the status is unreachable."""
        robot = _robot(ctx)
        joints = _vec(args.joints, 7, "joints")
        result = _call(robot.move_joints, args.arm, joints)
        out = _move_report(robot, args.arm, result)
        out["joints"] = _round(_call(robot.joints, args.arm))
        return out

    @registry.tool("arms_rest", group="arms", effect="act")
    def arms_rest(ctx: ToolContext, args: NoArgs) -> Any:
        """Move both arms to the rest pose (tucked in front of the torso)."""
        result = _call(_robot(ctx).rest)
        return result.to_dict()

    @registry.tool("gripper_set", group="arms", effect="act")
    def gripper_set(ctx: ToolContext, args: GripperArgs) -> Any:
        """Open or close a gripper (0 closed, 1 fully open) and wait for it.

        Closing on an object stops at the object's width; the result says what
        the gripper holds (in sim)."""
        robot = _robot(ctx)
        _call(robot.set_gripper, args.arm, args.opening)
        out: dict[str, Any] = {
            "arm": args.arm,
            "opening": round(_call(robot.gripper, args.arm), 3),
        }
        held = getattr(robot, "held", None)
        if callable(held):
            out["holding"] = held().get(args.arm)
        return out

    @registry.tool("arm_check_reach", group="arms", effect="read")
    def arm_check_reach(ctx: ToolContext, args: ReachArgs) -> Any:
        """Check whether a gripper tip can reach a pose, without moving.
        Returns reachable, the closest reachable position and the errors."""
        robot = _robot(ctx)
        quat = (
            top_down_quaternion(math.radians(args.yaw_deg), math.radians(args.tilt_deg))
            if args.top_down
            else None
        )
        return _call(
            robot.check_reach, args.arm, _vec(args.position, 3, "position"), quat
        )

    # ---- base and lift -------------------------------------------------------------

    @registry.tool("base_drive", group="base", effect="act")
    def base_drive(ctx: ToolContext, args: DriveArgs) -> Any:
        """Drive Jelly at a body velocity for a few seconds (open loop), then
        stop. Jelly's omni wheels can strafe. Prefer base_move for distances."""
        return _call(
            _robot(ctx).drive,
            args.vx,
            args.vy,
            math.radians(args.turn_deg_s),
            args.seconds,
        )

    @registry.tool("base_move", group="base", effect="act")
    def base_move(ctx: ToolContext, args: BaseMoveArgs) -> Any:
        """Move Jelly by a distance and turn relative to where it is now
        (closed loop on the base pose). Forward and left are in the robot's
        current frame."""
        robot = _robot(ctx)
        pose = _call(robot.base_pose)
        if pose is None:
            raise ToolError("This robot has no wheeled base.")
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        gx = x + c * args.forward - s * args.left
        gy = y + s * args.forward + c * args.left
        return _call(robot.go_to, gx, gy, yaw + math.radians(args.turn_deg))

    @registry.tool("base_go_to", group="base", effect="act")
    def base_go_to(ctx: ToolContext, args: GoToArgs) -> Any:
        """Drive Jelly to a pose in the world frame. In sim the base drives
        straight there and stops if it bumps into something. On the robot it
        follows a planned path on the loaded map."""
        robot = _robot(ctx)
        yaw = None if args.yaw_deg is None else math.radians(args.yaw_deg)
        return _call(robot.go_to, args.x, args.y, yaw)

    @registry.tool("lift_set", group="base", effect="act")
    def lift_set(ctx: ToolContext, args: LiftArgs) -> Any:
        """Raise or lower Jelly's lift (0 is fully lowered, 1 fully raised).
        The torso, arms and head cameras move with it."""
        return _call(_robot(ctx).set_lift, args.raised)

    # ---- perception ----------------------------------------------------------------

    @registry.tool("camera_capture", group="perception", effect="read")
    def camera_capture(ctx: ToolContext, args: CaptureArgs) -> ToolOutput:
        """Take a picture with a camera and look at it. The overhead camera is
        on Axol's head; left_arm and right_arm are on the wrists. The image has
        a light pixel grid; use camera_point with pixel coordinates to get the
        3D point of anything in it."""
        frame = _frame(ctx, args.camera, fresh=True)
        info = describe_frame(frame)
        rgb = grid_overlay(frame.rgb) if args.grid else frame.rgb
        out = ToolOutput.json(
            info, f"{args.camera} camera, {info['width']}x{info['height']} px:"
        )
        out.add_image(encode_jpeg(rgb))
        if args.depth:
            depth = frame.depth_jpeg()
            if depth is not None:
                out.add_image(depth, label="Depth (near is warm, black is no data):")
        return out

    @registry.tool("camera_point", group="perception", effect="read")
    def camera_point(ctx: ToolContext, args: PointArgs) -> ToolOutput:
        """Turn pixels of the last image from a camera into 3D points in the
        torso frame, using its depth. Returns each point and the image marked
        with the pixels, so you can check they landed where you meant."""
        frame = _frame(ctx, args.camera)
        results = []
        marks = []
        for p in args.points:
            item: dict[str, Any] = {"u": p.u, "v": p.v, "label": p.label}
            try:
                item["pointTorso"] = _round(frame.point_in_torso(p.u, p.v))
            except RobotError as exc:
                item["error"] = str(exc)
            results.append(item)
            marks.append((p.u, p.v, p.label or str(len(marks) + 1)))
        out = ToolOutput.json({"camera": args.camera, "points": results})
        out.add_image(encode_jpeg(mark_points(frame.rgb, marks)))
        return out

    @registry.tool("camera_find_color", group="perception", effect="read")
    def camera_find_color(ctx: ToolContext, args: FindColorArgs) -> ToolOutput:
        """Find blobs of a color in a camera image, largest first, with their
        pixel centre, box and 3D point in the torso frame (centre and top z)."""
        if args.color is None and args.rgb is None:
            raise ToolError("Give a color name or rgb.")
        frame = _frame(ctx, args.camera, fresh=args.fresh)
        rgb = tuple(args.rgb) if args.rgb else None
        try:
            blobs = find_color(frame, args.color, rgb)  # type: ignore[arg-type]
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        out = ToolOutput.json({"camera": args.camera, "blobs": blobs})
        if blobs:
            marks = [
                (b["pixel"][0], b["pixel"][1], str(i + 1)) for i, b in enumerate(blobs)
            ]
            out.add_image(encode_jpeg(mark_points(frame.rgb, marks)))
        return out

    @registry.tool("scene_obstacles", group="perception", effect="read")
    def scene_obstacles(ctx: ToolContext, args: NoArgs) -> ToolOutput:
        """Show the obstacles planned arm moves keep clear of, as boxes in the
        torso frame (centre, size, top height), drawn on the head camera's
        picture. On the robot this looks with the head camera's depth: the
        table, what stands on it, and anything else in reach. Arm moves look
        again by themselves before they plan, so use this to check what they
        will avoid, or why a target is blocked."""
        robot = _robot(ctx)
        boxes = _call(robot.scene_obstacles)
        out = ToolOutput.json(
            {"obstacles": [b.to_dict() for b in boxes]},
            f"{len(boxes)} obstacles (torso frame):",
        )
        frame = None
        last = getattr(robot, "scene_frame", None)
        if callable(last):
            frame = last()
        if frame is None:
            try:
                frame = _frame(ctx, "overhead", fresh=True)
            except ToolError:
                frame = None
        if frame is not None and frame.T_torso_cam is not None:
            from .obstacles import draw_boxes

            out.add_image(encode_jpeg(draw_boxes(frame, boxes)))
        return out

    @registry.tool("lidar_scan", group="perception", effect="read")
    def lidar_scan(ctx: ToolContext, args: NoArgs) -> ToolOutput:
        """Scan with the lidar. Returns the nearest obstacle in each direction
        (heading 0 is forward, 90 is left) and a top-down picture with the
        robot at the centre, forward up, rings every metre."""
        scan = _call(_robot(ctx).lidar)
        out = ToolOutput.json(scan.summary(), "Lidar (base frame):")
        out.add_image(encode_jpeg(lidar_image(scan)))
        return out

    # ---- the sim world -------------------------------------------------------------

    @registry.tool("sim_world", group="sim", effect="read", modes={"sim"})
    def sim_world(ctx: ToolContext, args: NoArgs) -> Any:
        """The sim world: its objects (world frame centre, size, top height,
        color, movable), the robot's base pose and what the grippers hold."""
        sim = _sim(ctx)
        out = sim.world_copy().summary()
        pose = sim.base_pose()
        if pose is not None:
            out["base"] = [
                round(pose[0], 3),
                round(pose[1], 3),
                round(math.degrees(pose[2]), 1),
            ]
        out["torsoInWorld"] = _round(sim.t_world_torso()[:3, 3], 3)
        out["held"] = sim.held()
        return out

    @registry.tool("sim_object_pose", group="sim", effect="read", modes={"sim"})
    def sim_object_pose(ctx: ToolContext, args: ObjectNameArgs) -> Any:
        """Where an object really is, in the torso frame (centre and top).
        This is the simulator's ground truth: use it to check a result, and
        use the cameras to find things, as the real robot must."""
        return _call(_sim(ctx).object_in_torso, args.name)

    def _placement(
        sim: Any,
        world: world_lib.WorldSpec,
        size: Any,
        position: list[float] | None,
        on: str | None,
        exclude: str = "",
    ) -> tuple[float, float, float]:
        if position is not None and len(position) not in (2, 3):
            raise ToolError("position is [x, y] or [x, y, z].")
        if on is not None:
            base = world.object(on)
            x, y = (
                (position[0], position[1])
                if position
                else (base.position[0], base.position[1])
            )
            return float(x), float(y), base.top
        if position is None:
            raise ToolError("Give a position or an object to put it on.")
        if len(position) == 3:
            return float(position[0]), float(position[1]), float(position[2])
        x, y = float(position[0]), float(position[1])
        return x, y, world.support_height(x, y, 10.0, exclude=exclude)

    @registry.tool("sim_add_object", group="sim", effect="sim", modes={"sim"})
    def sim_add_object(ctx: ToolContext, args: AddObjectArgs) -> Any:
        """Add a box-shaped object to the sim world: on top of another object
        (on) or at a world position. Without z it rests on whatever is below."""
        sim = _sim(ctx)
        size = _vec(args.size, 3, "size")

        def edit(world: world_lib.WorldSpec) -> world_lib.ObjectSpec:
            pos = _placement(sim, world, size, args.position, args.on)
            obj = world_lib.ObjectSpec(
                name=args.name,
                position=pos,
                size=tuple(float(v) for v in size),  # type: ignore[arg-type]
                color=_color(args.color, (170, 120, 70)),
                movable=args.movable,
            )
            world.add_object(obj)
            return obj

        obj = _call(sim.edit_world, edit)
        return {
            "added": args.name,
            "center": _round(obj.center, 3),
            "top": round(obj.top, 3),
        }

    @registry.tool("sim_move_object", group="sim", effect="sim", modes={"sim"})
    def sim_move_object(ctx: ToolContext, args: MoveObjectArgs) -> Any:
        """Move an object in the sim world (to set up a test scene)."""
        sim = _sim(ctx)

        def edit(world: world_lib.WorldSpec) -> world_lib.ObjectSpec:
            obj = world.object(args.name)
            obj.position = _placement(
                sim, world, obj.size, args.position, args.on, exclude=obj.name
            )
            return obj

        obj = _call(sim.edit_world, edit)
        return {
            "moved": args.name,
            "center": _round(obj.center, 3),
            "top": round(obj.top, 3),
        }

    @registry.tool("sim_remove_object", group="sim", effect="sim", modes={"sim"})
    def sim_remove_object(ctx: ToolContext, args: ObjectNameArgs) -> str:
        """Remove an object from the sim world."""
        _call(_sim(ctx).edit_world, lambda w: w.remove_object(args.name))
        return f"Removed {args.name}."

    @registry.tool("sim_load_world", group="sim", effect="sim", modes={"sim"})
    def sim_load_world(ctx: ToolContext, args: WorldNameArgs) -> Any:
        """Load a world into the sim (built-in or saved). The robot goes to
        the world's start pose. Also resets a world to how it was saved."""
        sim = _sim(ctx)
        spec = _call(world_lib.load_world, args.name)
        sim.set_world(spec)
        _frames(ctx).clear()
        return spec.summary()

    @registry.tool("sim_save_world", group="sim", effect="config", modes={"sim"})
    def sim_save_world(ctx: ToolContext, args: SaveWorldArgs) -> str:
        """Save the current sim world (objects where they are now) under a name."""
        sim = _sim(ctx)
        spec = sim.world_copy()
        if args.description is not None:
            spec.description = args.description
        pose = sim.base_pose()
        if pose is not None:
            spec.robot_start = pose
        name = _call(world_lib.save_world, spec, args.name)
        return f"Saved the world as {name}."

    @registry.tool("sim_set_robot_pose", group="sim", effect="sim", modes={"sim"})
    def sim_set_robot_pose(ctx: ToolContext, args: RobotPoseArgs) -> str:
        """Put the robot's base at a world pose in the sim, without driving."""
        _sim(ctx).teleport_base(args.x, args.y, math.radians(args.yaw_deg))
        _frames(ctx).clear()
        return f"The robot is at ({args.x:.2f}, {args.y:.2f}), heading {args.yaw_deg:.0f} deg."

    @registry.tool("worlds_list", group="sim", effect="read")
    def worlds_list(ctx: ToolContext, args: NoArgs) -> Any:
        """List the sim worlds: built-in ones and saved ones (including
        worlds built from lidar maps)."""
        return world_lib.list_worlds()

    @registry.tool("maps_list", group="sim", effect="read")
    def maps_list(ctx: ToolContext, args: NoArgs) -> Any:
        """List the lidar maps saved on this computer (from mapping with
        Axol on Jelly)."""
        from ..nav.mapping import list_maps

        return {"maps": list_maps()}

    @registry.tool("sim_world_from_map", group="sim", effect="config", modes={"sim"})
    def sim_world_from_map(ctx: ToolContext, args: FromMapArgs) -> Any:
        """Build a sim world from a saved lidar map of a real room, save it
        and load it. Walls and furniture become grey blocks; the robot starts
        where the map started. Add objects to the world to rehearse tasks."""
        sim = _sim(ctx)
        try:
            spec = world_lib.world_from_map(args.map, cell=args.cell)
        except (FileNotFoundError, OSError) as exc:
            raise ToolError(f"Could not read the map {args.map!r}: {exc}") from None
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        name = _call(world_lib.save_world, spec)
        sim.set_world(spec)
        _frames(ctx).clear()
        summary = spec.summary()
        return {
            "world": name,
            "blocks": len(spec.objects),
            "robotStart": summary["robotStart"],
        }

    # ---- settings -----------------------------------------------------------------

    @registry.tool("settings_find", group="settings", effect="read")
    def settings_find(ctx: ToolContext, args: SettingsFindArgs) -> Any:
        """Find the robot's settings (the control panel's Settings page):
        each with its key, label, help, type, options, default and saved value.
        An empty query lists the categories."""
        from ..serve.settings import settings_schema

        store_ = ctx.services.get("settings")
        values = store_.snapshot()["values"] if store_ is not None else {}
        schema = settings_schema()
        query = args.query.strip().lower()
        if not query:
            return [
                {
                    "category": c["label"],
                    "description": c["description"],
                    "settings": len(c["settings"]),
                }
                for c in schema
            ]
        words = query.split()
        out = []
        for cat in schema:
            for s in cat["settings"]:
                text = " ".join(
                    str(s.get(k) or "") for k in ("key", "label", "help")
                ).lower()
                text += " " + cat["label"].lower()
                if all(w in text for w in words):
                    out.append(
                        {
                            "key": s["key"],
                            "label": s["label"],
                            "category": cat["label"],
                            "type": s["type"],
                            "help": s["help"],
                            "options": s["options"],
                            "default": s["default"],
                            "value": values.get(s["key"]),
                        }
                    )
        return out[:40] if out else f"No settings match {args.query!r}."

    # The settings belong to the real robot, so changing them asks first in
    # sim too.
    @registry.tool("settings_set", group="settings", effect="config", external=True)
    def settings_set(ctx: ToolContext, args: SettingsSetArgs) -> Any:
        """Change saved settings (the control panel's Settings page). Most take
        effect the next time an operation starts. null resets a setting."""
        store_ = ctx.services.get("settings")
        if store_ is None:
            raise ToolError(
                "Settings can be changed only while the agent runs in axol serve."
            )
        try:
            snap = store_.update(values=args.values)
        except (KeyError, ValueError) as exc:
            raise ToolError(str(exc).strip("'\"")) from None
        return {k: snap["values"].get(k) for k in args.values}

    # ---- code -----------------------------------------------------------------------

    def _code_output(result: Any) -> ToolOutput:
        out = ToolOutput.text(
            result.to_text(), {"ok": result.ok, "durationS": round(result.duration, 2)}
        )
        out.is_error = not result.ok
        for image in result.images[:4]:
            out.add_image(image)
        return out

    @registry.tool("python_run", group="code", effect="code")
    def python_run(ctx: ToolContext, args: PythonArgs) -> ToolOutput:
        """Run Python on the robot's computer with the robot SDK. Names:
        robot (the Robot: move_tip, move_tip_relative, check_reach, set_gripper,
        rest, tip_pose, joints, capture, pixel_to_point, lidar, drive, go_to,
        set_lift, base_pose, state, stop, sleep), skills (skills.NAME(**kwargs)
        runs a saved skill), np, math, time, top_down(yaw) (a top-down gripper
        quaternion), Pose, print, show(image) (returns an image to you).
        Prints and the value of a final expression come back. Use it for
        loops, sequences of moves and computing with camera data."""
        robot = ctx.robot
        result = run_code(args.code, robot, timeout=args.timeout_s, cancel=ctx.cancel)
        return _code_output(result)

    # ---- skills ---------------------------------------------------------------------

    @registry.tool("skill_list", group="skills", effect="read")
    def skill_list(ctx: ToolContext, args: NoArgs) -> Any:
        """List the saved skills: name, summary, and how often each ran in sim
        and on the robot. Check here before writing a new one."""
        return skill_lib.list_skills() or "No skills saved yet."

    @registry.tool("skill_read", group="skills", effect="read")
    def skill_read(ctx: ToolContext, args: SkillNameArgs) -> str:
        """Read a saved skill's code."""
        try:
            return skill_lib.read_skill(args.name)
        except store.StoreError as exc:
            raise ToolError(str(exc)) from None

    @registry.tool("skill_save", group="skills", effect="config")
    def skill_save(ctx: ToolContext, args: SkillSaveArgs) -> Any:
        """Save a skill: a reusable Python module with a docstring (first line
        is the summary, then Args) and def run(robot, **kwargs). It can use
        the python_run names (np, math, top_down, skills...). Test it with
        skill_run in sim before relying on it. Saving replaces a skill with
        the same name."""
        try:
            return skill_lib.save_skill(args.name, args.code, session=ctx.session_id)
        except (store.StoreError, skill_lib.SkillError) as exc:
            raise ToolError(str(exc)) from None

    @registry.tool("skill_run", group="skills", effect="code")
    def skill_run(ctx: ToolContext, args: SkillRunArgs) -> ToolOutput:
        """Run a saved skill with keyword arguments. Returns what run()
        returns, what it printed, or the error."""
        try:
            skill_lib.check_skill_code(skill_lib.read_skill(args.name))
        except (store.StoreError, skill_lib.SkillError) as exc:
            raise ToolError(str(exc)) from None
        result = run_code(
            "getattr(skills, __skill)(**__args)",
            ctx.robot,
            timeout=args.timeout_s,
            cancel=ctx.cancel,
            extra={"__skill": args.name, "__args": dict(args.args)},
        )
        summary = result.error or _short(result.value)
        skill_lib.record_run(args.name, ctx.mode, result.ok, summary)
        return _code_output(result)

    @registry.tool("skill_delete", group="skills", effect="config")
    def skill_delete(ctx: ToolContext, args: SkillNameArgs) -> str:
        """Delete a saved skill."""
        try:
            removed = skill_lib.delete_skill(args.name)
        except (store.StoreError, skill_lib.SkillError) as exc:
            raise ToolError(str(exc)) from None
        return (
            f"Deleted {args.name}."
            if removed
            else f"There is no skill named {args.name}."
        )


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 200 else text[:200] + "..."


def frame_image(frame: CameraFrame) -> bytes:
    """A camera frame as JPEG, for the page."""
    return frame.jpeg(quality=75, max_side=960)
