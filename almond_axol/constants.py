"""Shared constants and utilities for the Almond Axol robot."""

from enum import Enum
from pathlib import Path


class Joint(Enum):
    """All motor joints on one arm, in control order.

    The seven arm joints (``SHOULDER_1`` through ``WRIST_3``) are collected in
    ``ARM_JOINTS``. ``GRIPPER`` is the eighth entry and is handled separately
    from the arm joints throughout the control stack.
    """

    SHOULDER_1 = "shoulder_1"
    SHOULDER_2 = "shoulder_2"
    SHOULDER_3 = "shoulder_3"
    ELBOW = "elbow"
    WRIST_1 = "wrist_1"
    WRIST_2 = "wrist_2"
    WRIST_3 = "wrist_3"
    GRIPPER = "gripper"


CAN_LEFT = "can_alm_axol_l"
CAN_RIGHT = "can_alm_axol_r"
# The Jelly's wheel bus (its own single-channel adapter, separate from
# the arm hub), carrying the four Damiao wheel motors at IDs 0x01-0x04.
# NB: kernel interface names are capped at 15 chars (IFNAMSIZ), so this can't
# be the more readable "can_alm_axol_base".
CAN_BASE = "can_alm_axol_b"
# The chest bus (another single-channel adapter): the jelly_legs lift
# controller — our own PCB replacing the Jiecang control box, driving the
# telescoping lift legs (see almond_axol/robot/lift.py for the protocol).
# Optional: a Jelly may instead wire the lift controller onto the wheel bus
# (its IDs 0x420-0x422 are clear of every Damiao range), in which case this
# interface does not exist and the lift driver uses CAN_BASE — see
# almond_axol.robot.lift.resolve_lift_channel.
CAN_CHEST = "can_alm_axol_c"
# The motorized head's bus: two Damiao J4310 motors, pan at 0x01 and tilt at
# 0x02 (see almond_axol/robot/head.py). It is channel 2 of an Almond CAN Hub
# rev 2. The name exists on every such hub, head fitted or not, so its presence
# alone does not mean there is a head: detect_head() asks the motors.
CAN_HEAD = "can_alm_axol_h"

# CAN bring-up script written by `axol can.setup`. Runs at boot and on adapter
# hotplug, and is also the sanctioned way to reset the interfaces at runtime:
# it flaps both arm-hub channels *together* (flapping one at a time can wedge
# the adapter's RX path). The CAN bus layer reuses it to purge stale TX frames
# after an e-stop (see almond_axol/motor/bus.py). It is executed as root by
# cron/systemd, so it must live outside the operator-writable state tree.
CAN_BRINGUP_SCRIPT: Path = Path("/etc/almond-axol/can/startup.sh")

# USB-resets the arm hub, then runs CAN_BRINGUP_SCRIPT. The hub's firmware
# keeps up to 10 frames per channel through the driver's link-down reset and
# transmits them on the next open (kernel: "Unexpected unused echo id"), so a
# flap cannot purge frames queued behind a stalled bus; this is what the
# purge runs instead. Written by `axol can.setup`, root-owned like the above.
CAN_RESET_SCRIPT: Path = Path("/etc/almond-axol/can/reset_adapter.sh")

# Arm buses on a direct CAN interface instead of the arm hub (the Jetson's
# built-in controllers, a PCIe card, ...): one kernel interface name per line,
# written by `axol can.setup --left/--right`. CAN_BRINGUP_SCRIPT configures
# every interface listed here, so they come up at boot and the e-stop purge can
# flap them through the script's sudo grant. Root-owned like the scripts.
CAN_DIRECT_LIST: Path = Path("/etc/almond-axol/can/direct_interfaces")

# Mantis handheld data-collection rig: one dual-channel adapter, each channel
# wired to a single Damiao gripper (CAN ID 0x08, same as Joint.GRIPPER).
CAN_MANTIS_LEFT = "can_mantis_l"
CAN_MANTIS_RIGHT = "can_mantis_r"

# Hard ceiling (Nm) on gripper output torque. A configured torque_limit above
# it is rejected, and every POSITION_FORCE command is clamped to it (Python
# drivers here, the realtime core's GRIPPER_MAX_TORQUE in serve.rs), so no
# setting, CLI flag or code path can squeeze harder.
GRIPPER_MAX_TORQUE = 5.0

ARM_JOINTS: list[Joint] = [j for j in Joint if j != Joint.GRIPPER]

# Fields per joint slot in a realtime-core command tuple — what an
# ``AxolArm`` command sink hands to ``almond_axol.rt`` and what one ``T``
# target slot carries on the wire: ``(p_des, mode, kp, kd, t_ff, kd_host,
# damp_w0, damp_q, j_eff, tau_cap)``. The gripper slot repurposes the first
# three (target, max_speed, max_torque) and zero-pads the rest. Must match
# ``TARGET_FIELDS`` in ``rust/axol-rt/src/serve.rs``; the core's config
# handshake (``proto``, ``almond_axol.rt.link.CONFIG_PROTO``) rejects a
# mismatch, so bump that together with any change here.
RT_TARGET_FIELDS = 10

# Cap on the return-to-rest a flow plays while shutting down, before it torques
# the arms off. It has to cover the IK plan plus a full return from a raised
# pose at ``reset_speed`` (0.63 rad/s on average for the worst joint, slower
# where the way bends): 2-4 s from most poses, about 7 s for the longest way
# around a lowered Jelly. A park that overruns stops where it is and holds the
# arms up with the motors on, so the cap needs room to spare. A dead IK worker
# or a contact ends the park at once, whatever the cap.
PARK_TIMEOUT_S: float = 15.0

# Cap on the second leg of that shutdown park: rest to the all-zero joint
# pose (``VRTeleopConfig.park_to_zero``, see ``almond_axol.teleop.shutdown``).
# From rest the shoulders and elbows have ~1.4 rad to travel at
# ``reset_speed``, plus a second IK plan. The serve runner's stop grace for
# the teleop and collect-data ops (``_PARK_STOP_GRACE_S``) covers both legs
# so the IK worker survives until the second plan is made.
PARK_ZERO_TIMEOUT_S: float = 15.0


class AxolModel(str, Enum):
    """Which Axol hardware version a robot is — selects its URDF.

    Every version shares the same arms: link frames, joint axes and inertials
    are identical, so forward kinematics, recorded Cartesian frames and
    gravity compensation do not depend on the version. What differs is the
    body the arms must not collide with and a few joint limits:

    - ``CLASSIC``: the original (legacy) Axol model (``axol.urdf``).
    - ``STANDALONE``: Axol on its own — the shoulder bar and head camera,
      nothing below them (``axol_standalone.urdf``).
    - ``OX_CART``: Axol on the Ox cart's lift column (``axol_ox_cart.urdf``;
      the lift fully raised).
    - ``OWL``: Axol on the Owl mount, a column on a foot plate
      (``axol_owl.urdf``).
    - ``MOBILE``: Axol on the Jelly mobile base (``axol_jelly.urdf``). Jelly
      comes in two designs (:data:`JELLY_DESIGNS`, ``JellyConfig.design``):
      Jelly v2 is a smaller base with its own models.

    All but ``CLASSIC`` are generated by ``scripts/build_urdfs.py``
    from the Onshape exports, with the head camera and wrist cameras, and
    their elbows reach 24 degrees further past straight.

    A robot is the mobile Axol exactly when Jelly is enabled; otherwise it is
    the mount saved as ``kinematics.mount`` (:data:`MOUNTS`, legacy by
    default). See :func:`almond_axol.settings.resolve_robot_model`;
    ``KinematicsConfig.robot_model`` overrides both.
    """

    CLASSIC = "classic"
    STANDALONE = "standalone"
    OX_CART = "ox_cart"
    OWL = "owl"
    MOBILE = "mobile"


MOUNTS: tuple[AxolModel, ...] = (
    AxolModel.CLASSIC,
    AxolModel.STANDALONE,
    AxolModel.OX_CART,
    AxolModel.OWL,
)
"""The versions to choose from when Jelly is not enabled (``kinematics.mount``);
the mobile Axol is never chosen, it follows Jelly."""


URDF_DIR: Path = Path(__file__).resolve().parent / "kinematics" / "urdf"
URDF_PATH: Path = URDF_DIR / "axol.urdf"
"""The classic URDF. Prefer :func:`urdf_path` for the robot's own version."""

_URDF_FILES: dict[AxolModel, str] = {
    AxolModel.CLASSIC: "axol.urdf",
    AxolModel.STANDALONE: "axol_standalone.urdf",
    AxolModel.OX_CART: "axol_ox_cart.urdf",
    AxolModel.OWL: "axol_owl.urdf",
    AxolModel.MOBILE: "axol_jelly.urdf",
}
# The mobile Axol with a parcel gripper (AxolConfig.gripper in
# PARCEL_GRIPPERS): the same body and arms, the parcel gripper's jaw and
# hinged plate in place of the parallel gripper and its wrist camera.
_PARCEL_URDF = "axol_jelly_parcel.urdf"
# Axol on Jelly v2 (JellyConfig.design = "v2"): a smaller base on the same
# lift. With a parcel gripper, its model has a ZED X Nano on each wrist
# (the camera and its lens frames are where the gripper's CAD has them).
_JELLY_V2_URDF = "axol_jelly_v2.urdf"
_JELLY_V2_PARCEL_URDF = "axol_jelly_v2_parcel.urdf"

# The Jelly designs ``JellyConfig.design`` can name: Jelly v1, and Jelly v2
# (a smaller base with a housing behind the lift and a lidar).
JELLY_DESIGNS: tuple[str, ...] = ("v1", "v2")
# Names a Jelly design went by before, still accepted wherever one is read
# (a saved setting, ``--jelly.design``, a browser's stored sim pick).
JELLY_DESIGN_ALIASES: dict[str, str] = {"standard": "v1", "parcel": "v2"}


def normalize_jelly_design(design: object) -> str:
    """``design`` as one of :data:`JELLY_DESIGNS` (lower-cased, stripped,
    an earlier name (:data:`JELLY_DESIGN_ALIASES`) mapped onto its own).

    Raises:
        ValueError: If it names no Jelly design.
    """
    name = str(design).strip().lower()
    name = JELLY_DESIGN_ALIASES.get(name, name)
    if name not in JELLY_DESIGNS:
        raise ValueError(
            f"jelly design must be one of {list(JELLY_DESIGNS)}, got {design!r}"
        )
    return name


# The wrist cameras ``AxolConfig.wrist_camera`` can name, on the parallel
# gripper: the Camera Kit's ZED X One S on its mount, or a ZED X Nano on its
# own mount (``*_nano.urdf``: the same gripper plate, the Nano's optical
# centre on the One S's optical axis). The parcel grippers' models ignore it.
WRIST_CAMERAS: tuple[str, ...] = ("zed_x_one_s", "zed_x_nano")


def normalize_wrist_camera(camera: object) -> str:
    """``camera`` as one of :data:`WRIST_CAMERAS` (lower-cased, stripped).

    Raises:
        ValueError: If it names no wrist camera.
    """
    name = str(camera).strip().lower()
    if name not in WRIST_CAMERAS:
        raise ValueError(
            f"wrist camera must be one of {list(WRIST_CAMERAS)}, got {camera!r}"
        )
    return name


# The grippers ``AxolConfig.gripper`` can name. The two parcel grippers are
# one design (same model, stroke, mass and box mode) whose jaw motors are
# mounted opposite ways round, so they differ only in which way each jaw
# closes (``almond_axol.robot.config.gripper_close_direction``).
PARCEL_GRIPPERS: tuple[str, ...] = ("parcel_v1", "parcel_v2")
GRIPPER_TYPES: tuple[str, ...] = ("parallel", *PARCEL_GRIPPERS)
# Names a gripper went by before, still accepted wherever one is read (a
# saved setting, ``--axol.gripper``, a browser's stored sim pick): ``parcel``
# is what ``parcel_v1`` was called while it was the only parcel gripper.
GRIPPER_ALIASES: dict[str, str] = {"parcel": "parcel_v1"}


def normalize_gripper(gripper: object) -> str:
    """``gripper`` as one of :data:`GRIPPER_TYPES`.

    Lower-cases and strips it, and maps an earlier name
    (:data:`GRIPPER_ALIASES`) onto the current one.

    Raises:
        ValueError: If it names no gripper.
    """
    name = str(gripper).strip().lower()
    name = GRIPPER_ALIASES.get(name, name)
    if name not in GRIPPER_TYPES:
        raise ValueError(
            f"gripper must be one of {list(GRIPPER_TYPES)}, got {gripper!r}"
        )
    return name


def is_parcel_gripper(gripper: object) -> bool:
    """Whether ``gripper`` names a parcel gripper (either version, or the
    earlier ``parcel``). ``None`` and unknown names are not."""
    if gripper is None:
        return False
    name = str(gripper).strip().lower()
    return GRIPPER_ALIASES.get(name, name) in PARCEL_GRIPPERS


# Static body links the arms must not collide into, per version: the shoulder
# bar, the head-camera mount, the lift column's top plate and each of its
# sections, each with its own IK collision shapes (<ik_collision>; see
# almond_axol.kinematics.collision). (IK keeps the lifts fully raised, where
# the Ox cart's caster frame is out of reach — see the URDFs' headers.)
_TORSO_LINKS: dict[AxolModel, tuple[str, ...]] = {
    AxolModel.CLASSIC: ("base", "s1"),
    AxolModel.STANDALONE: ("s1", "head"),
    # The lift column (base) and its top plate; the caster frame is out of
    # reach with the lift raised.
    AxolModel.OX_CART: ("base", "s1", "lift_plate", "head"),
    # The mount's column (base) and its foot plate.
    AxolModel.OWL: ("base", "s1", "head", "foot"),
    # The lift column's sections and top plate, and the deck (in reach with
    # the lift lowered).
    AxolModel.MOBILE: (
        "base",
        "s1",
        "lift_plate",
        "head",
        "lift_stage",
        "jelly",
        "deck",
    ),
}


def urdf_path(
    model: AxolModel | str = AxolModel.CLASSIC,
    *,
    gripper: str = "parallel",
    jelly: str = "v1",
    wrist_camera: str = "zed_x_one_s",
    head: bool | None = None,
) -> Path:
    """The bundled URDF for ``model`` (meshes resolve relative to :data:`URDF_DIR`).

    On the mobile Axol, ``jelly`` (``JellyConfig.design``) picks the base
    and ``gripper`` (``AxolConfig.gripper``) the parcel-gripper model, the
    same for both parcel grippers. With the parallel gripper, on every
    version but ``CLASSIC``, ``wrist_camera`` (``AxolConfig.wrist_camera``)
    picks the ZED X One S model or the ZED X Nano one (``*_nano.urdf``).

    ``head`` picks the model with the motorized pan/tilt head
    (``*_head.urdf``), which every version but ``CLASSIC`` has. ``None`` asks
    whether this robot's head motors answer
    (:func:`almond_axol.robot.head_presence.attached`).

    Every version but ``CLASSIC`` is one full model — IK, the viewers and
    physics simulators all load it: every moving part (the Jelly base and
    lift, the Ox cart's lift, the fingers, the wheels) is a joint, and its
    links carry per-part contact hulls (``<collision>``), masses and drive
    gains. IK loads it through :func:`almond_axol.kinematics.model.ik_urdf`,
    which freezes the joints it does not solve and collides the
    fitted ``<ik_collision>`` boxes and capsules instead.
    """
    model = AxolModel(model)
    if model is AxolModel.CLASSIC:
        return URDF_DIR / _URDF_FILES[model]
    v2 = model is AxolModel.MOBILE and normalize_jelly_design(jelly) == "v2"
    if model is AxolModel.MOBILE and is_parcel_gripper(gripper):
        name = _JELLY_V2_PARCEL_URDF if v2 else _PARCEL_URDF
    else:
        name = _JELLY_V2_URDF if v2 else _URDF_FILES[model]
        if normalize_wrist_camera(wrist_camera) == "zed_x_nano":
            name = name.removesuffix(".urdf") + "_nano.urdf"
    if head is None:
        from .robot.head_presence import attached

        head = attached()
    return with_head(URDF_DIR / name) if head else URDF_DIR / name


def with_head(path: Path) -> Path:
    """The model at ``path`` with the motorized head, or ``path`` itself when
    it has one already or there is none (the classic model)."""
    if path.stem.endswith("_head"):
        return path
    head = path.with_name(f"{path.stem}_head.urdf")
    return head if head.is_file() else path


def has_wrist_depth(
    model: AxolModel | str,
    *,
    gripper: str = "parallel",
    jelly: str = "v1",
    wrist_camera: str = "zed_x_one_s",
) -> bool:
    """Whether :func:`urdf_path`'s model has a ZED X Nano on each wrist
    (``*_wrist_nano_left_optical``), whose depth the 3D scene can fuse."""
    model = AxolModel(model)
    if model is AxolModel.CLASSIC:
        return False
    if is_parcel_gripper(gripper):
        return model is AxolModel.MOBILE and normalize_jelly_design(jelly) == "v2"
    return normalize_wrist_camera(wrist_camera) == "zed_x_nano"


def camera_urdf_path(
    model: AxolModel | str,
    *,
    gripper: str = "parallel",
    jelly: str = "v1",
    wrist_camera: str = "zed_x_one_s",
    head: bool | None = None,
) -> Path:
    """The URDF the camera tools (MCAP recording, camera calibration) use
    for ``model``: its own (``jelly`` picks the Jelly it rides on, as in
    :func:`urdf_path`), except the classic model, which has no camera
    frames. The standalone model has the same arms, with the head and wrist
    cameras."""
    model = AxolModel(model)
    if model is AxolModel.CLASSIC:
        model = AxolModel.STANDALONE
    return urdf_path(
        model,
        gripper=gripper if model is AxolModel.MOBILE else "parallel",
        jelly=jelly,
        wrist_camera=wrist_camera,
        head=head,
    )


# The Owl mount's foot plate sits under the upper arms' path, behind them,
# not where an upper arm swings into the torso cross-body (what the hard
# upper-arm guard is for), so it is kept off the guard; the soft collision
# cost still keeps the arms off it. The Jelly deck likewise: it rises toward
# the arms as the lift lowers, and a hard stop there would pin an arm the
# lift brought down next to it rather than let the soft cost ease it away.
_UPPER_ARM_GUARD_EXEMPT = frozenset(("foot", "deck"))


def upper_arm_guard_links(
    model: AxolModel | str = AxolModel.CLASSIC,
) -> tuple[str, ...]:
    """The body links the solver hard-stops the upper arms (e1) against: the
    :func:`torso_links` but the Owl mount's foot and the Jelly deck."""
    return tuple(
        link for link in torso_links(model) if link not in _UPPER_ARM_GUARD_EXEMPT
    )


def torso_links(model: AxolModel | str = AxolModel.CLASSIC) -> tuple[str, ...]:
    """URDF links of ``model``'s body that arm links collide against."""
    return _TORSO_LINKS[AxolModel(model)]


# Where the fingers close, in the gripper link frame (metres, FLU). The URDF
# chain ends at the gripper mount, which is what forward kinematics and the IK
# solver report; the gripper mesh runs 145 mm out along that link's -Z. Any
# code that cares where the *tool* is — rather than where it is bolted on —
# needs this offset, and the distance is large enough that ignoring it turns a
# straight-line move into a visible arc as the wrist reorients.
GRIPPER_TIP_OFFSET: tuple[float, float, float] = (0.0, 0.0, -0.145)


# Single source of truth for URDF joint and body names. All helpers
# (gravity comp, IK solver, simulation) compose ``f"{side}_{suffix}"`` from
# these tables via the ``urdf_*_name`` helpers below.

# ``Joint.GRIPPER`` is intentionally absent: the gripper is a fixed URDF
# joint with no actuator counterpart.
_ARM_JOINT_URDF_SUFFIX: dict[Joint, str] = {
    Joint.SHOULDER_1: "s1_0",
    Joint.SHOULDER_2: "s2_0",
    Joint.SHOULDER_3: "s3_0",
    Joint.ELBOW: "e1_0",
    Joint.WRIST_1: "e2_0",
    Joint.WRIST_2: "w1_0",
    Joint.WRIST_3: "w2_0",
}

# Body driven by each joint. ``Joint.GRIPPER`` maps to the (fixed-jointed)
# gripper link itself; MuJoCo merges this body into ``*_w2`` at load time.
_BODY_URDF_SUFFIX: dict[Joint, str] = {
    Joint.SHOULDER_1: "s2",
    Joint.SHOULDER_2: "s3",
    Joint.SHOULDER_3: "e1",
    Joint.ELBOW: "e2",
    Joint.WRIST_1: "w0",
    Joint.WRIST_2: "w1",
    Joint.WRIST_3: "w2",
    Joint.GRIPPER: "gripper",
}


def urdf_joint_name(joint: Joint, *, is_left: bool) -> str:
    """URDF revolute-joint name driving ``joint`` on the given arm.

    Example::

        urdf_joint_name(Joint.SHOULDER_1, is_left=True) == "left_s1_0"

    Raises ``KeyError`` for ``Joint.GRIPPER`` (no actuator joint in the URDF).
    """
    side = "left" if is_left else "right"
    return f"{side}_{_ARM_JOINT_URDF_SUFFIX[joint]}"


def urdf_body_name(joint: Joint, *, is_left: bool) -> str:
    """URDF body driven by ``joint`` on the given arm.

    Example::

        urdf_body_name(Joint.SHOULDER_1, is_left=True) == "left_s2"
        urdf_body_name(Joint.GRIPPER,    is_left=True) == "left_gripper"
    """
    side = "left" if is_left else "right"
    return f"{side}_{_BODY_URDF_SUFFIX[joint]}"


def urdf_arm_joint_names(*, is_left: bool) -> list[str]:
    """URDF revolute-joint names for the 7 arm joints, in :data:`ARM_JOINTS` order."""
    return [urdf_joint_name(j, is_left=is_left) for j in ARM_JOINTS]


def urdf_arm_body_names(*, is_left: bool) -> list[str]:
    """URDF bodies driven by the 7 arm joints, in :data:`ARM_JOINTS` order."""
    return [urdf_body_name(j, is_left=is_left) for j in ARM_JOINTS]
