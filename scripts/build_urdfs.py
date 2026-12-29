"""
Build the bundled Axol URDFs from their Onshape exports: Axol on Jelly (with
the parallel or the parcel gripper), and Axol standalone, on the Ox cart and
on the Owl mount — one file per version.

An Onshape export (``almond_urdf/urdf/almond_urdf.urdf`` + ``meshes/``) is a
faithful CAD tree — ~140 links including every screw, prismatic lift stages
and fingers, wheel joints, and link frames wherever Onshape put them. None of
that matches what the control stack expects, so this script distils each
into one full model (``axol_jelly.urdf``, ``axol_jelly_parcel.urdf``,
``axol_standalone.urdf``, ``axol_ox_cart.urdf``, ``axol_owl.urdf``) that IK,
the viewers and physics simulators (Isaac Sim, MuJoCo) all load:

- **Arms are the classic arms.** Every arm link, joint name, joint frame and
  axis is copied verbatim from ``axol.urdf``; only the joint *limits* come
  from the export. The script first proves the two arm chains are the same
  mechanism (it fits the rigid transform between the exports' joint axes,
  checks every arm link moves identically under random joint angles, and
  reports the per-joint sign flips between the two naming schemes), so FK,
  IK targets and recorded Cartesian frames are unchanged between versions.
- **Every moving part is a joint:** the Jelly base in the plane (``base_x``
  / ``base_y`` / ``base_yaw``) and its two-stage lift (``lift``, ``lift_2``
  mimicking it), the Ox cart's lift, the fingers or parcel plate, and the
  wheels. With every body joint at zero the torso root is the world
  origin, so the world frame is the classic one.
- **Two collision sets** (see ``MODEL_NOTE``): one convex hull per part in
  ``<collision>``, for physics, and the custom ``<ik_collision>``, which IK
  (``almond_axol.kinematics.model``) collides with every joint but the arms'
  frozen: a box or capsule fitted to each part (see IK primitives).
- **Masses and drives** from :class:`~almond_axol.robot.config.AxolConfig`
  for the arms (wrist_3's lump split across the gripper parts), estimates
  elsewhere (``Body.masses``); friction and impedance gains on the arm
  joints.
- **Meshes are the export's**, re-expressed in the bundled link frames: each
  rigid group of export links (a link plus its fastened children) is merged
  per colour into one decimated visual STL. Fasteners and connector bits
  under ``--min-part-mm`` are dropped. The body and arms are the same in
  every export, so later exports reuse the first one's meshes
  (``meshes/jelly/``) wherever the source parts match and keep only their
  own under ``meshes/<version>/``. Mesh paths are relative.
- **Camera optical frames** for both wrist cameras and both head-camera
  lenses (``*_optical``: +z along the optical axis, +x image right, +y image
  down), from the CAD lens geometry — see :func:`camera_frames`.

Each export is a body (a :class:`Body`: Jelly, standalone, Ox cart, Owl) and
a gripper (a :class:`Variant`); the script tells them apart by their links.

Run (``fast-simplification`` is only needed here, not at runtime) with
every export at once, the Jelly parallel gripper's first, so the others
reuse its meshes::

    uv run --with fast-simplification python scripts/build_urdfs.py \\
        jelly/almond_urdf parcel/almond_urdf axol/almond_urdf \\
        owl/almond_urdf ox_cart/almond_urdf

Without the exports, ``--refit-ik`` refits a URDF's IK shapes from its own
part hulls (see :func:`refit_ik`; for the classic ``axol.urdf``, from its
meshes, see :func:`refit_classic_ik`)::

    uv run python scripts/build_urdfs.py --refit-ik \\
        almond_axol/kinematics/urdf/axol*.urdf

``--hidden-lift`` does the same for the part of Jelly v2's lift sections that
stays inside the section below (see :func:`draw_hidden_lift`; a build from
the export runs it)::

    uv run python scripts/build_urdfs.py --hidden-lift \\
        almond_axol/kinematics/urdf/axol_jelly_v2*.urdf

``--wheel-wells`` does the same for the room the Jellys' deck hulls leave
around the wheels (see :func:`cut_wheel_wells`; a build runs it too)::

    uv run python scripts/build_urdfs.py --wheel-wells \\
        almond_axol/kinematics/urdf/axol_jelly*.urdf

``--parcel-nano`` puts the parcel gripper that carries a ZED X Nano on Jelly
v2's parcel model (see :func:`fit_parcel_nano`; a build runs it too), from the
meshes in ``meshes/parcel_nano``. ``--parcel-cad`` makes those from the
gripper's STEP file first::

    uv run --with fast-simplification --with 'cadquery-ocp<7.9' \\
        python scripts/build_urdfs.py --parcel-nano --parcel-cad gripper.step

``--head`` makes the models with the motorized pan/tilt head
(``axol_*_head.urdf``) from all the others, so run it after any of the above
(see :func:`derive_head`). ``--head-export`` first makes the head's meshes from
the Onshape export of the robot that has one::

    uv run --with fast-simplification python scripts/build_urdfs.py \\
        --head --head-export head/almond_urdf
"""

from __future__ import annotations

import argparse
import copy
import io
import itertools
import re
import textwrap
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
import yourdfpy

REPO = Path(__file__).resolve().parents[1]
URDF_DIR = REPO / "almond_axol" / "kinematics" / "urdf"
CLASSIC_URDF = URDF_DIR / "axol.urdf"
MESH_SUBDIR = "meshes/jelly"
# Travel of each planar base joint (m): far beyond any single session.
BASE_TRAVEL = 10.0

# Classic arm joints (ARM_JOINTS order) and their export counterparts.
CLASSIC_JOINTS = ("s1_0", "s2_0", "s3_0", "e1_0", "e2_0", "w1_0", "w2_0")
EXPORT_JOINTS = ("s1", "s2", "s3", "e1", "w1", "w2", "w3")

# Export link -> bundled link. Every other export link joins the group of its
# nearest listed ancestor. The shoulder bar, head and arms, common to every
# export; each body's and each gripper's own links are in their Body and
# Variant.
ARM_ANCHORS: dict[str, str] = {
    "s1": "s1",
    "part_1": "head",
    "s2_left": "left_s2",
    "s3_left": "left_s3",
    "e1_left": "left_e1",
    "e2_left": "left_e2",
    "w0_left": "left_w0",
    "w1_left": "left_w1",
    "w2_1": "left_w2",
    "s2_right": "right_s2",
    "s3_right": "right_s3",
    "e1_right": "right_e1",
    "e2_right": "right_e2",
    "w0_right": "right_w0",
    "w1_right": "right_w1",
    "w2": "right_w2",
}

# Bundled links that are not in axol.urdf, and the classic link each is
# rigidly attached to with an identity origin (their meshes are placed in the
# parent's frame). Each Body and Variant adds its own.
HEAD_LINKS: dict[str, str] = {"head": "s1"}
# The parcel gripper's IK model only: a collision-only link per gripper
# holding its plate's swept volume (see Collision.plate_sweep).
FINGER_LINKS: dict[str, str] = {
    "left_fingers": "left_gripper",
    "right_fingers": "right_gripper",
}


@dataclass(frozen=True)
class Moving:
    """A bundled link that moves in the export: its frame and joint come from it."""

    export_link: str
    export_joint: str
    parent: str
    mimic: str | None = None


# Fingers and wheels keep the export's link frames (their joint frames), so
# the sim model can move them along the export's own axes. Each Body and
# Variant lists its moving parts.

# Collision pieces: each export mesh feeds the piece named after its group,
# unless split here by a mesh-local box ``(lo, hi)`` into the piece inside
# and the piece outside it. Each model builds its collision bodies from
# pieces (:func:`collision_plan`).
# - The top of the last lift stage is the bracket the shoulder bar bolts onto;
#   folded into the column's hull it would inflate the column capsule from
#   ~85 mm to ~120 mm, so it is its own piece (and link).
# - The Jelly base mesh includes the fixed bottom section of the lift column,
#   which is within reach at gripper height, separate from the deck.
_INF = np.inf
_ALL = ((-_INF,) * 3, (_INF,) * 3)
Split = tuple[tuple[float, ...], tuple[float, ...], str, str]
# A mesh may be cut by several boxes: each vertex goes to the inside piece
# of the first box holding it, and the rest to the last box's outside piece.
Splits = tuple[Split, ...]

# Collision body specs: a hull over pieces, a cylinder along a link axis over
# pieces (``stroke``: include the fingers fully open).
_ARM_PARTS = ("s2", "s3", "e1", "e2", "w0", "w1", "w2", "gripper")


@dataclass(frozen=True)
class Body:
    """What an export mounts the shoulder bar on, and how it collides.

    Collision pieces: each export mesh feeds the piece named after its group,
    unless ``splits`` splits it by mesh-local boxes ``(lo, hi)`` into the
    piece inside each and the piece outside them all. Each link gets two collision
    sets: ``sim_hulls`` (one convex hull per part, for physics) and
    ``ik_hulls`` (a box or capsule per piece, for IK; see IK primitives).
    """

    key: str  # AxolModel value
    marker: str | None  # an export link only this body has (None: no body)
    anchors: dict[str, str]  # its export links -> bundled links
    extra_links: dict[str, str]  # its fixed extra links (see HEAD_LINKS)
    moving: dict[str, Moving]  # its moving parts besides the lift (wheels)
    # Links world-aligned at the export root (the ground under the robot
    # when it stands on it).
    frame_links: tuple[str, ...]
    splits: dict[str, Splits]
    # IK body parts besides s1 and head: link -> pieces (a shape each).
    ik_hulls: dict[str, tuple[str, ...]]
    # Physics: link -> its parts' hulls (each a tuple of pieces).
    sim_hulls: dict[str, tuple[tuple[str, ...], ...]]
    # The lift: its export joints (equal stages, 0 = fully raised, lowering
    # along -z) and the bundled links it runs through, base to torso
    # ("root"); one stage per pair of neighbours, the later ones mimicking
    # the first. Empty: no lift.
    lift_joints: tuple[str, ...]
    lift_links: tuple[str, ...]
    # Masses (kg) of its links and s1 / head: ESTIMATES, not measured.
    masses: dict[str, float]
    # Whether the body stands on the ground: a floor link goes under its
    # lowest point (not the export root, which is not always there — the Ox
    # cart's is its frame, 112 mm above the casters' bottoms). The Owl mount
    # and standalone Axol stand on whatever they are bolted to, above where
    # the arms hang.
    floor: bool
    title: str  # what the URDF's header calls the robot
    # What IK keeps the arms clear of and how it treats the body's joints,
    # for the header (IK_SHAPES_NOTE follows it).
    note: str
    # The Jelly base drives in the plane: base_x / base_y / base_yaw joints
    # a simulator can drive.
    planar: bool = False
    # How far (m) each wheel axle sits from the base centre along x and y,
    # for bodies that share their marker link (the two Jellys): an export is
    # the body whose wheels are within 5 mm of it.
    wheel_offset: float | None = None
    # The lift's travel per stage (m), for an export that leaves its lift
    # stages unbounded (None: the export's limits).
    lift_travel: float | None = None
    # The lidar's optical origin, the origin of its point cloud: (parent
    # link, xyz in m, rpy in rad) in the parent's frame. None: no lidar.
    lidar: tuple[str, tuple[float, float, float], tuple[float, float, float]] | None = (
        None
    )

    # The lift's full travel (m) and full speed (m/s) at the torso, split
    # evenly over the stages. The export's stages must agree with the travel
    # (see check_lift). None keeps the export's travel and SIM_LIMITS' speed.
    lift_spec: tuple[float, float] | None = None
    # How far (m) the torso sits above where the export puts it with the
    # lift fully raised, measured on the robot. Split evenly over the stages,
    # and the base and floor move down by it, so the torso root stays the
    # world origin with every body joint at zero.
    lift_rise: float = 0.0
    # The links whose lift section slides inside the one below it, for an
    # export that models the sections without the part that stays inside.
    # Raised by lift_rise, they would be drawn apart: draw_hidden_lift adds
    # that part to what is drawn.
    lift_sections: tuple[str, ...] = ()
    # A planar base whose export root is not on the floor: build() drops the
    # base's frame (and the lift's) to the floor under its wheels.
    base_on_floor: bool = False
    # Room for the wheels in the deck's physics hull, in the jelly frame (m):
    # below height ``roof`` the deck stops at |x| + |y| = ``corner`` (see
    # cut_wheel_wells). None: the deck is one hull, wheels inside it.
    wheel_wells: tuple[float, float] | None = None  # (corner, roof)

    @property
    def links(self) -> frozenset[str]:
        """The bundled links this body adds below the torso."""
        return frozenset(
            (
                *self.anchors.values(),
                *self.extra_links,
                *self.moving,
                *self.frame_links,
                *(("world",) if self.lift_links else ()),
                *(("base_x_link", "base_y_link") if self.planar else ()),
                *((FLOOR_LINK,) if self.floor else ()),
                *((LIDAR_LINK,) if self.lidar else ()),
            )
        )

    def matches(self, export: yourdfpy.URDF) -> bool:
        """Whether ``export`` is this body's."""
        if self.marker is None:
            return True
        if self.marker not in export.link_map:
            return False
        if self.wheel_offset is None:
            return True
        _zero(export)
        return all(
            np.allclose(
                np.abs(export.get_transform(m.export_link, export.base_link)[:2, 3]),
                self.wheel_offset,
                atol=5e-3,
            )
            for m in self.moving.values()
        )


_TORSO_MASSES = {"s1": 3.0, "head": 0.3}

# Jelly's lift at the torso: 672 mm of travel (its stroke, measured on a
# Jelly from the floor to the top of the Axol mount plate: 590 mm fully
# lowered, 1262 mm fully raised) at 40 mm/s, so each of its two stages
# travels 336 mm at 20 mm/s. Jelly's export (export 18) has the lift's real
# height, so it needs no rise.
JELLY_LIFT_SPEC = (0.672, 0.04)
# Jelly v2's lift at the torso: 667 mm from 0 to 100 % as the lift
# reports it, measured with a tape on a Jelly v2 (floor to the head
# camera's lenses: 885 mm at 25 %, 1385 mm at 100 %; the head camera's floor
# fit agrees at 75 %), at 40 mm/s. Each of its two stages travels 333.5 mm
# at 20 mm/s.
PARCEL_JELLY_LIFT_SPEC = (0.667, 0.04)
# Fully raised, the lift holds the torso 74 mm higher than Jelly v2's
# export, which stacks the column's three 345 mm sections end to end: the
# head camera's lenses sit 1385 mm above the floor at 100 %, the export puts
# them at 1311 mm. With the rise its model agrees with Jelly's export 18
# within 10 mm (there the lenses sit 1395 mm above the floor fully raised).
PARCEL_JELLY_LIFT_RISE = 0.074
# How far (m) a drawn lift section still reaches into the one below it with
# the lift fully raised (see draw_hidden_lift).
LIFT_OVERLAP = 0.03

JELLY = Body(
    key="mobile",
    marker="jelly_base",
    anchors={
        "jelly_base": "jelly",
        "jelly_stage_2_1": "lift_stage",
        "jelly_stage_3": "base",
        "wheel": "wheel_1_link",
        "wheel_2": "wheel_2_link",
        "wheel_3": "wheel_3_link",
        "wheel_1": "wheel_4_link",
    },
    extra_links={"lift_plate": "base", "deck": "jelly"},
    moving={
        "wheel_1_link": Moving("wheel", "wheel_1", "jelly"),
        "wheel_2_link": Moving("wheel_2", "wheel_2", "jelly"),
        "wheel_3_link": Moving("wheel_3", "wheel_3", "jelly"),
        "wheel_4_link": Moving("wheel_1", "wheel_4", "jelly"),
    },
    frame_links=("jelly", "lift_stage"),
    # - The top of the last lift stage is the bracket the shoulder bar bolts
    #   onto; folded into the column's hull it would inflate the column
    #   capsule from ~85 mm to ~120 mm, so it is its own piece (and link).
    # - The Jelly base mesh includes the fixed bottom section of the lift
    #   column, which is within reach at gripper height, separate from the
    #   deck.
    splits={
        "Jelly_Stage_3.stl": (
            ((-_INF, -_INF, 1.22), (_INF,) * 3, "lift_plate", "column_top"),
        ),
        "Jelly_Base.stl": (
            ((-0.041, -0.073, 0.2), (0.041, 0.073, _INF), "column_stub", "deck"),
        ),
        "Jelly_Stage_2.stl": ((*_ALL, "column_mid", ""),),
    },
    # Each lift-column section rides its own stage. The deck stays on the
    # ground while the lift carries the arms down, so it is in reach with the
    # lift lowered (IK places it from the live lift height, see
    # almond_axol.kinematics.model.lift_link_shift); it is its own link, so
    # the upper-arm hard stop can leave it out.
    ik_hulls={
        "lift_plate": ("lift_plate",),
        "base": ("column_top",),
        "lift_stage": ("column_mid",),
        "jelly": ("column_stub",),
        "deck": ("deck",),
    },
    sim_hulls={
        "lift_plate": (("lift_plate",),),
        "base": (("column_top",),),
        "lift_stage": (("column_mid",),),
        "jelly": (("column_stub",), ("deck",)),
    },
    lift_joints=("stage_1", "stage_2"),
    lift_links=("jelly", "lift_stage", "root"),
    masses={
        **_TORSO_MASSES,
        "jelly": 40.0,  # drive base + two 24 V 50 Ah LiFePO4 packs
        "lift_stage": 3.0,
        "base": 4.0,  # top lift stage
        "lift_plate": 1.0,
        "wheel_1_link": 1.0,
        "wheel_2_link": 1.0,
        "wheel_3_link": 1.0,
        "wheel_4_link": 1.0,
    },
    floor=True,
    title="Axol on the Jelly mobile base",
    note=(
        "IK keeps the arms clear of the shoulder bar (s1), the head-camera "
        "mount (head), the lift column's top plate (lift_plate) and its three "
        "sections (base, lift_stage, jelly), and the deck (deck). It freezes "
        "the base and lift at zero, the lift fully raised, and moves the "
        "parts the lift leaves behind (the deck and the lower column) up to "
        "the arms by the live lift height. The deck has two physics hulls, "
        "which leave room for the wheels: its body, cut back at the corners, "
        "and its top over the whole outline (deck_body, deck_top)."
    ),
    planar=True,
    wheel_offset=0.2158,
    lift_spec=JELLY_LIFT_SPEC,
    base_on_floor=True,
    # The wheels' hulls turn within 64.8 mm of their axles (up to 128.3 mm
    # high) and reach in to |x| + |y| = 431.7 mm: 3.7 mm below the deck's top
    # piece and 5.4 mm outside its body.
    wheel_wells=(0.424, 0.132),
)

# Jelly v2: a smaller base (500 mm square, wheels 183.5 mm from the
# centre along x and y) on the same two-stage lift, with a housing on the
# deck behind the column. Its export carries only the body and arms (no
# head camera, the parallel gripper without wrist cameras); the shoulder bar,
# head camera, arms and parcel grippers come from the parcel gripper's model
# (see Variant.donor).
JELLY_V2 = replace(
    JELLY,
    # Jelly's links and wheel joints (each wheel link carries the export joint
    # that turns it). The lift's two posts: the export hangs the second one on
    # a loop-closure chain off the base.
    anchors={**JELLY.anchors, "jelly_stage_2": "lift_stage"},
    # - The top 17 mm of the last lift stage is the plate the shoulder bar
    #   bolts onto, as on Jelly.
    # - The base mesh: the fixed bottom section of the lift column (80 x
    #   144 mm, from the deck's top at 122 mm up to 472 mm), the housing
    #   behind it (205 x 284 mm, up to 436 mm), the lidar's dome through the
    #   front of the deck (51 mm across, 30 mm above it) and the deck below
    #   them. The housing and the dome get their own pieces, so they do not
    #   stretch the deck's shape up to their tops.
    splits={
        "Jelly_Stage_3.stl": (
            ((-_INF, -_INF, 1.143), (_INF,) * 3, "lift_plate", "column_top"),
        ),
        "Jelly_Base.stl": (
            ((-0.041, -0.073, 0.115), (0.041, 0.073, _INF), "column_stub", ""),
            ((-_INF, -0.143, 0.115), (-0.044, 0.143, _INF), "rear", ""),
            ((0.18, -0.03, 0.124), (_INF, 0.03, _INF), "lidar_dome", "deck"),
        ),
        "Jelly_Stage_2.stl": ((*_ALL, "column_mid", ""),),
    },
    # The housing and the dome stay on the ground with the deck, so they
    # ride on the deck link (see JELLY).
    ik_hulls={
        "lift_plate": ("lift_plate",),
        "base": ("column_top",),
        "lift_stage": ("column_mid",),
        "jelly": ("column_stub",),
        "deck": ("deck", "rear", "lidar_dome"),
    },
    sim_hulls={
        "lift_plate": (("lift_plate",),),
        "base": (("column_top",),),
        "lift_stage": (("column_mid",),),
        "jelly": (("column_stub",), ("deck",), ("rear",), ("lidar_dome",)),
    },
    # The torso's masses come with the donor's links.
    masses={k: v for k, v in JELLY.masses.items() if k not in _TORSO_MASSES},
    title="Axol on the Jelly v2 mobile base",
    note=(
        "IK keeps the arms clear of the shoulder bar (s1), the head-camera "
        "mount (head), the lift column's top plate (lift_plate) and its three "
        "sections (base, lift_stage, jelly), and the deck with the housing "
        "and the lidar dome on it (deck). It freezes the base and lift at "
        "zero, the lift fully raised, and moves the parts the lift leaves "
        "behind (the deck, its housing and dome, and the lower column) up to "
        "the arms by the live lift height. The *_hidden.stl visuals are the "
        "ends of the lift's sections that stay inside the section below, "
        "which the export leaves out: they are only drawn, and no collision "
        "shape or mass counts them. The deck has two physics hulls, which "
        "leave room for the wheels: its body, cut back at the corners, and "
        "its top over the whole outline (deck_body, deck_top)."
    ),
    wheel_offset=0.1835,
    # The export leaves the stages unbounded; they are Jelly's.
    lift_travel=PARCEL_JELLY_LIFT_SPEC[0] / 2,
    lift_spec=PARCEL_JELLY_LIFT_SPEC,
    lift_rise=PARCEL_JELLY_LIFT_RISE,
    lift_sections=("lift_stage", "base"),
    # Its export root is the jelly link, 10 mm below the floor under the
    # wheels; the lidar's pose is in that frame.
    base_on_floor=False,
    # The wheels' hulls turn within 64.8 mm of their axles (up to 138.3 mm
    # high) and reach in to |x| + |y| = 367 mm: 3.7 mm below the deck's top
    # piece and 4.9 mm outside its body.
    wheel_wells=(0.36, 0.142),
    # The Mid-360 at the front of the deck, centred, its dome through the
    # deck plate, which tilts it 8 degrees front down. It sits turned 90
    # degrees right on that plate (its +x to the right, +y forward): about
    # the plate's normal, so the tilt stays front down and becomes a roll in
    # its own frame. From the CAD, in the export root's frame (the jelly
    # link): its optical origin sits 14 mm below the top of the dome.
    lidar=(
        "jelly",
        (0.215231, 0.0, 0.163216),
        (np.radians(-8.0), 0.0, np.radians(-90.0)),
    ),
)

# Axol on its own: the shoulder bar and head, nothing below them.
STANDALONE = Body(
    key="standalone",
    marker=None,
    anchors={},
    extra_links={},
    moving={},
    frame_links=(),
    splits={},
    ik_hulls={},
    sim_hulls={},
    lift_joints=(),
    lift_links=(),
    masses=dict(_TORSO_MASSES),
    floor=False,
    title="Axol standalone",
    note=(
        "Nothing below the shoulder bar: IK keeps the arms clear of it (s1) "
        "and the head-camera mount (head)."
    ),
)

# The Owl mount: a column under the shoulder bar on a foot plate.
OWL = Body(
    key="owl",
    marker="owl_base",
    anchors={"owl_base": "base"},
    # The foot plate is its own link, so the upper-arm hard stop can leave it
    # out (see almond_axol.constants.upper_arm_guard_links).
    extra_links={"foot": "base"},
    moving={},
    frame_links=(),
    # The foot plate (255 x 275 mm, 22 mm thick) at the bottom of the column.
    splits={"Owl_Base.stl": (((-_INF, -_INF, -0.37), (_INF,) * 3, "base", "foot"),)},
    ik_hulls={"base": ("base",), "foot": ("foot",)},
    sim_hulls={"base": (("base",), ("foot",))},
    lift_joints=(),
    lift_links=(),
    masses={**_TORSO_MASSES, "base": 3.0},
    floor=False,
    title="Axol on the Owl mount",
    note=(
        "IK keeps the arms clear of the shoulder bar (s1), the head-camera "
        "mount (head), the mount's column (base) and its foot plate (foot)."
    ),
)

# The Ox cart: a lift column on a caster frame.
OX_CART = Body(
    key="ox_cart",
    marker="ox_cart_base",
    anchors={"ox_cart_lift": "base", "ox_cart_base": "cart"},
    extra_links={"lift_plate": "base"},
    moving={},
    frame_links=("cart",),
    # The cart's fixed column section, which the lift column rides on, apart
    # from the caster frame below it.
    # - The lift's top 38 mm is the plate the shoulder bar bolts onto,
    #   reaching 130 mm behind the 148 x 75 mm column: in the column's hull
    #   it tilts the fitted capsule off the vertical and widens it to 127 mm,
    #   so it is its own piece (and link), as on Jelly.
    # - The cart's fixed column section, which the lift column rides on,
    #   apart from the caster frame below it.
    splits={
        "Ox_Cart_Lift.stl": (
            ((-_INF, -_INF, 1.075), (_INF,) * 3, "lift_plate", "column_top"),
        ),
        "Ox_Cart_Base.stl": (
            ((-0.09, -0.08, 0.23), (0.09, 0.11, _INF), "column_stub", "cart_frame"),
        ),
    },
    # IK freezes the lift fully raised: the column and the stub it rides on
    # (in the torso's frame, valid at that height).
    ik_hulls={
        "lift_plate": ("lift_plate",),
        "base": ("column_top", "column_stub"),
    },
    sim_hulls={
        "lift_plate": (("lift_plate",),),
        "base": (("column_top",),),
        "cart": (("column_stub",), ("cart_frame",)),
    },
    lift_joints=("ox_lift",),
    lift_links=("cart", "root"),
    masses={**_TORSO_MASSES, "base": 5.0, "lift_plate": 1.0, "cart": 30.0},
    floor=True,
    title="Axol on the Ox cart",
    note=(
        "IK freezes the lift fully raised (its CAD pose), where the cart's "
        "caster frame sits below anything the arms can reach, and keeps the "
        "arms clear of the shoulder bar (s1), the head-camera mount (head), "
        "the lift column (base) and its top plate (lift_plate). Lowering the lift brings the frame up "
        "toward the hands, which IK does not see."
    ),
)
# Matched in order (Body.matches); standalone last.
BODIES = (JELLY, JELLY_V2, OX_CART, OWL, STANDALONE)


# ZED X One S fisheye: where the camera's rays converge, along its optical
# axis from the camera's CAD origin (m). From Stereolabs' model
# (ZED_X_ONE_S_Fisheye.step): the planes of its "Simple FOV" solid meet on the
# axis at z = 10.696 mm (2.2 mm behind the front glass). The export carries
# that CAD origin as the zed_x_one_gs_compact frame, 12.6 mm ahead of the
# body's seal ring.
PROJECTION_CENTRE_Z = 0.010696
# ZED X Mini Wide (head, stereo): the same, behind each lens's front cover
# (m). From Stereolabs' model (ZED_X_Mini_Wide.step): the planes of each
# lens's "FOV" solid meet on its axis 7.2 mm behind the mid-plane of its
# "Plastron v2" cover (the 22 x 22 x 1 mm part the export carries too).
HEAD_PROJECTION_BEHIND_COVER = 0.007205
# The wrist ZED X Nano (stereo) on Jelly v2's parcel grippers (no other robot
# has one): its left lens's optical frame in the gripper's frame, as (xyz m,
# rpy rad), where the gripper's CAD puts it (parcel_nano_meshes checks the left
# one against the STEP file). The camera is pitched 22.5 degrees toward the
# jaw's front and turned 10 degrees across it, its image upright as on the
# parallel gripper's mount (nano_lens_in_one_s), so the left lens is the one at
# the larger x on both. The model, its meshes and every reader of
# *_wrist_nano_left_optical follow this table.
#
# STILL TO CHECK on a robot with parcel grippers: the tilt. Frames fitted
# before on one robot (each Nano's depth on Jelly v2's deck, both arms at joint
# zero) were tilted 3.5 degrees (left) and 2.9 degrees (right) from these. That
# fit ties the tilt and z down well, but not x and y: it put the right lens
# 7.5 mm from here and the left one 17 mm, inside the gripper's body.
NANO_WRIST_FRAMES: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "left": ((-0.000389, -0.045923, -0.059260), (2.748894, -0.174533, np.pi)),
    "right": ((0.018116, -0.045923, -0.056135), (2.748894, 0.174533, np.pi)),
}

# What the viewers draw at each wrist Nano's frame, so an operator can check
# it against the real camera: a rod out of the left lens along its view (+z),
# as (radius, length) in m. The camera itself is on *_wrist_camera.
NANO_VIEW_ROD_M = (0.004, 0.10)


def nano_visuals(link: ET.Element) -> None:
    """Add the wrist Nano's view rod to its optical frame's link (visual only:
    nothing collides with it)."""
    radius, length = NANO_VIEW_ROD_M
    rgba = "1 0.45 0 1"
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", xyz=f"0 0 {length / 2:g}", rpy="0 0 0")
    ET.SubElement(
        ET.SubElement(visual, "geometry"),
        "cylinder",
        radius=f"{radius:g}",
        length=f"{length:g}",
    )
    material = ET.SubElement(visual, "material", name=f"nano_{rgba.replace(' ', '_')}")
    ET.SubElement(material, "color", rgba=rgba)


# Frame at the ground under the robot (the export's root).
FLOOR_LINK = "floor"
LIDAR_LINK = "lidar"

# One model serves IK, the viewers and physics simulators.
MODEL_NOTE = (
    "One model for IK, the viewers and physics simulators. Moving: the 14 "
    "arm joints, {body_joints}{gripper_joints}. "
    "With every body joint at zero the torso root (link root) is the "
    "world origin, so poses match the classic axol.urdf. IK "
    "(almond_axol.kinematics.model) freezes every joint but the arms' and "
    "collides the custom ik_collision elements instead of each part's "
    "collision hull; importers ignore them. {ik} "
    "Physics: arm joints carry AxolConfig's measured friction as <dynamics "
    "friction> (Coulomb, N·m) and damping (viscous, N·m·s/rad), per arm, and "
    "the motors' impedance gains as <drive stiffness> (kp, N·m/rad) and "
    "damping (kd, N·m·s/rad): a custom element no importer reads, so set "
    "them as each joint's position-drive gains after import. Arm masses and "
    "CoMs are AxolConfig's tuned gravity-comp values (the wrist-3 body is "
    "split so {wrist_parts} carry their share while the assembly's total "
    "mass and CoM stay as tuned); every other mass is an ESTIMATE (Body."
    "masses in the generator) - replace with measured values. Inertia "
    "tensors assume uniform density over each part's convex hull. "
    "Effort/velocity: arm joints keep axol.urdf's values; the rest are "
    "estimates. {sim}Camera frames (*_optical) use the ROS optical "
    "convention (+z forward, +x right, +y down); an Isaac Sim camera "
    "attached with ROS camera axes needs no extra rotation. Mesh paths are "
    "relative to this file."
)
# How IK collides, after each body's note.
IK_SHAPES_NOTE = (
    "Each body part is a box or capsule fitted to it, against a capsule "
    "fitted to each arm part (ik_collision cylinders are capsules: the "
    "radius, and the straight section's length along the origin's z)."
)
FINGER_IK_NOTE = (
    "IK freezes the finger joints at zero and moves the fingers by the live "
    "gripper opening."
)
PLATE_IK_NOTE = (
    "IK freezes the plate, so each gripper's collides as one body over its "
    "whole swing (left_fingers / right_fingers)."
)
# Per body: its joints, and what a simulator should know about them.
BODY_JOINTS_NOTE = {
    "mobile": (
        "the Jelly base in the plane (base_x, base_y, base_yaw about the "
        "Jelly centre, in the world frame), the lift (lift, 0 = fully raised, "
        "{lift_lowered} m = fully lowered, lowering each of the two stages; lift_2 "
        "mimics it, so the torso lowers twice the lift value), the four "
        "wheels (continuous), "
    ),
    "ox_cart": "the cart's lift (lift, 0 = fully raised, positive lowers), ",
}
SIM_BODY_NOTE = {
    "mobile": (
        "The x-drive's omni rollers are not modelled: plain wheels cannot "
        "strafe, so drive the base through base_x / base_y / base_yaw (or "
        "kinematically). "
    ),
}

LIDAR_NOTE = (
    "Lidar frame (lidar, Livox Mid-360): its optical origin, where its point "
    "cloud is measured from, {heading}, {tilt}."
)
HEAD_CAMERA_NOTE = (
    "Head camera frames (head_camera_*_optical, ZED X Mini Wide): each lens's "
    "projection centre from Stereolabs' model, 7.2 mm behind its front cover."
)
PAN_TILT_HEAD_NOTE = (
    "Motorized head: head_pan_0 (0 = straight ahead, positive left) turns the "
    "neck (head), head_tilt_0 (0 = level, positive up) the shell on it "
    "(head_tilt), as almond_axol.robot.head reports them. IK freezes both and "
    "keeps the arms clear of everywhere the head can reach (head's "
    "ik_collision). Head camera frames (head_camera_*_optical, ZED X Mini): "
    "an ESTIMATE, since the head's CAD is its outer shell and shows no "
    "camera; axol calibration.cameras measures the real one."
)
NANO_MOUNT_NOTE = (
    "Wrist camera frames (*_wrist_camera_optical, ZED X Nano on its 35 "
    "degree wrist mount): the left lens, placed from the mount's CAD (the "
    "Nano on the mount's shelf, NANO_SHELF, which pitches it 10 degrees "
    "further toward the fingers than the ZED X One S; the left lens half "
    "the 18 mm baseline to the left of the optical centre), the same frame "
    "as *_wrist_nano_left_optical. The mount and camera meshes and the "
    "wrist_camera links' hulls are the mount's; the links' masses are still "
    "the One S's. "
)
NANO_CAMERA_NOTE = (
    "Wrist camera frames (*_wrist_nano_left_optical, ZED X Nano): the left "
    "lens, where the gripper's CAD has it, as are the camera and its mount "
    "(*_wrist_camera). Still to check on a robot with parcel grippers: the "
    "tilt, which an earlier fit on one put about 3 degrees from the CAD's "
    "(NANO_WRIST_FRAMES in the generator). "
)
WRIST_CAMERA_NOTE = (
    "Wrist camera frames (*_wrist_camera_optical, ZED X One S fisheye): the "
    "origin is the projection centre from Stereolabs' model of the camera "
    "(its FOV solid's rays meet on the lens axis 2.2 mm behind the front "
    "glass); fitting real wrist images through each camera's factory "
    "calibration agrees within the fit's ~3 mm resolution. Roll puts the "
    "gripper at the bottom of the image, as in real frames. "
)

# Joint effort (N·m or N) / velocity (rad/s or m/s) in the sim model for the
# joints axol.urdf does not define: ESTIMATES.
SIM_LIMITS: dict[str, tuple[float, float]] = {
    "lift": (1000.0, 0.03),
    "finger": (50.0, 0.1),
    "plate": (5.0, 3.0),
    "wheel": (20.0, 30.0),
    "base": (1000.0, 1.0),
    "base_yaw": (1000.0, 1.0),
}


@dataclass(frozen=True)
class Variant:
    """One export — a body and a gripper: the links the gripper adds to the
    body and arms, and the URDFs and meshes made from it."""

    body: Body
    gripper: str  # AxolConfig.gripper
    marker: str  # an export link only this gripper's export has
    anchors: dict[str, str]  # its export links -> bundled links
    extra_links: dict[str, str]  # its fixed extra links (see BODY_EXTRA_LINKS)
    moving: dict[str, Moving]  # its moving parts (sim joints)
    hulls: tuple[str, ...]  # its per-side collision hulls besides _ARM_PARTS
    # Visual meshes simplified to the tight tolerance (link-name suffixes).
    tight: tuple[str, ...]
    # Masses (kg, ESTIMATES) carved out of AxolConfig's wrist_3 mass, which
    # lumps the whole gripper assembly, so they redistribute rather than add.
    wrist_parts: dict[str, float]
    output: Path
    mesh_subdir: str
    # Set to reference the meshes earlier exports in the run wrote from the
    # same parts instead of writing copies (the body and arms are the same in
    # every export): the first export's subdirectory, which they all share.
    share_subdir: str | None
    wrist_cameras: bool
    gripper_joints: str  # MODEL_NOTE's description of the gripper joints
    wrist_parts_note: str  # ... and of wrist_parts
    # A generated URDF to take everything above the body from (the shoulder
    # bar, head camera, arms and grippers, with their meshes, collision,
    # masses and frames), for an export that lacks parts of them. The export
    # then gives the body and the arms' joint limits. The arm links and
    # frames are the classic ones in every generated URDF, so they carry
    # over as they are.
    donor: Path | None = None
    # The parcel gripper with a ZED X Nano on it, on Jelly v2: adds the
    # NANO_WRIST_FRAMES, and the gripper, mount and camera of its CAD
    # (fit_parcel_nano).
    nano_wrists: bool = False
    # The parallel gripper's wrist camera and mount (AxolConfig.wrist_camera):
    # the ZED X One S of the export, or the ZED X Nano on its own mount
    # (derive_nano).
    wrist_camera: str = "zed_x_one_s"
    # A model made by --derive or --head from this generated URDF, not from an
    # export.
    derived_from: Path | None = None
    # The motorized pan/tilt head in place of the fixed head camera
    # (derive_head).
    head: bool = False

    @property
    def all_anchors(self) -> dict[str, str]:
        return {**ARM_ANCHORS, **self.body.anchors, **self.anchors}

    @property
    def all_extra_links(self) -> dict[str, str]:
        # The parallel gripper's fingers collide on their own links.
        fingers = {} if self.gripper == "parallel" else FINGER_LINKS
        return {
            **HEAD_LINKS,
            **self.body.extra_links,
            **self.extra_links,
            **fingers,
        }

    @property
    def all_moving(self) -> dict[str, Moving]:
        return {**self.moving, **self.body.moving}


PARALLEL = Variant(
    body=JELLY,
    gripper="parallel",
    marker="gripper_base",
    anchors={
        "gripper_base": "left_gripper",
        "gripper_tip_1": "left_finger_1",
        "gripper_tip": "left_finger_2",
        "wrist_mount": "left_wrist_camera",
        "gripper_base_1": "right_gripper",
        "gripper_tip_3": "right_finger_1",
        "gripper_tip_2": "right_finger_2",
        "wrist_mount_1": "right_wrist_camera",
    },
    # Split off the gripper so each part gets its own (much tighter) capsule.
    extra_links={
        "left_wrist_camera": "left_gripper",
        "right_wrist_camera": "right_gripper",
    },
    moving={
        "left_finger_1": Moving("gripper_tip_1", "gripper_tip_1", "left_gripper"),
        "left_finger_2": Moving(
            "gripper_tip", "gripper_tip_2", "left_gripper", "left_finger_1"
        ),
        "right_finger_1": Moving("gripper_tip_3", "gripper_tip_1_1", "right_gripper"),
        "right_finger_2": Moving(
            "gripper_tip_2", "gripper_tip_2_1", "right_gripper", "right_finger_1"
        ),
    },
    hulls=("wrist_camera",),
    # What the wrist cameras see up close (5-10 cm): renders from the wrist
    # should match real images.
    tight=("_gripper", "_finger_1", "_finger_2"),
    wrist_parts={
        "gripper": 0.25,
        "finger_1": 0.04,
        "finger_2": 0.04,
        "wrist_camera": 0.08,
    },
    output=URDF_DIR / "axol_jelly.urdf",
    mesh_subdir=MESH_SUBDIR,
    share_subdir=None,
    wrist_cameras=True,
    gripper_joints=(
        "each gripper's fingers (left_finger_1 / right_finger_1, the second "
        "finger mimics; 0 = closed, 0.0475 m = open)"
    ),
    wrist_parts_note="the gripper, fingers and wrist camera",
)

# The parcel gripper (AxolConfig.gripper = "parcel"): a fixed jaw and a plate
# hinged on it, no wrist camera. Its export's body and arms are the parallel
# export's, so its URDFs reuse those meshes.
PARCEL = Variant(
    body=JELLY,
    gripper="parcel",
    marker="thumb_l",
    anchors={
        "finger_l": "left_gripper",
        "thumb_l": "left_plate",
        "finger_r": "right_gripper",
        "thumb_r": "right_plate",
    },
    extra_links={},
    moving={
        "left_plate": Moving("thumb_l", "g_l", "left_gripper"),
        "right_plate": Moving("thumb_r", "g_r", "right_gripper"),
    },
    hulls=(),
    tight=("_gripper", "_plate"),
    wrist_parts={"gripper": 0.30, "plate": 0.08},
    output=URDF_DIR / "axol_jelly_parcel.urdf",
    mesh_subdir="meshes/jelly_parcel",
    share_subdir=MESH_SUBDIR,
    wrist_cameras=False,
    gripper_joints=(
        "each gripper's hinged plate (left_plate_joint / right_plate_joint, "
        "revolute over the export's half turn: left [-pi, 0], right [0, pi], "
        "0 = folded flat along the jaw)"
    ),
    wrist_parts_note="the jaw and plate",
)


def _mount(body: Body) -> Variant:
    """The parallel gripper on a non-Jelly body: its own body meshes, and
    everything else shared with Jelly's."""
    return replace(
        PARALLEL,
        body=body,
        output=URDF_DIR / f"axol_{body.key}.urdf",
        mesh_subdir=f"meshes/{body.key}",
        share_subdir=MESH_SUBDIR,
        # These exports place the fingers elsewhere in their stroke than
        # Jelly's.
        gripper_joints=(
            "each gripper's fingers (left_finger_1 / right_finger_1, the second "
            "finger mimics; over the export's range, 0 = the export's pose)"
        ),
    )


# The parcel gripper on Jelly v2. Its export has the parallel gripper
# without wrist cameras and no head camera, so it takes everything above the
# body from the parcel gripper's model on Jelly. Only this robot has a ZED X
# Nano on each wrist, so fit_parcel_nano then swaps in the grippers that carry
# them, and splits wrist_3's mass again with the mount and camera in it.
PARCEL_ON_JELLY_V2 = replace(
    PARCEL,
    body=JELLY_V2,
    marker="gripper_base",
    anchors={},
    moving={},
    output=URDF_DIR / "axol_jelly_v2_parcel.urdf",
    mesh_subdir="meshes/parcel_jelly",
    share_subdir=None,
    donor=PARCEL.output,
    nano_wrists=True,
    extra_links={
        "left_wrist_camera": "left_gripper",
        "right_wrist_camera": "right_gripper",
    },
    hulls=("wrist_camera",),
    wrist_parts={"gripper": 0.30, "plate": 0.08, "wrist_camera": 0.06},
    wrist_parts_note="the jaw, plate and wrist camera",
)


MOUNT_VARIANTS = tuple(_mount(b) for b in (STANDALONE, OWL, OX_CART))
VARIANTS = (PARALLEL, PARCEL, PARCEL_ON_JELLY_V2, *MOUNT_VARIANTS)

# Models made from the generated ones by --derive, not from an export (rerun
# it after a build):
# - The parallel gripper on Jelly v2: Jelly v2's body, and everything above
#   it from the parallel gripper's model on Jelly, as the parcel gripper's
#   model on Jelly v2 takes them from its model on Jelly.
# - Every parallel-gripper model with the ZED X Nano wrist mount in place of
#   the ZED X One S's (derive_nano).
PARALLEL_ON_JELLY_V2 = replace(
    PARALLEL,
    body=JELLY_V2,
    output=URDF_DIR / "axol_jelly_v2.urdf",
    mesh_subdir="meshes/parcel_jelly",
    share_subdir=None,
    donor=PARALLEL.output,
    derived_from=PARCEL_ON_JELLY_V2.output,
)


def _with_nano(variant: Variant) -> Variant:
    return replace(
        variant,
        output=variant.output.with_name(f"{variant.output.stem}_nano.urdf"),
        wrist_camera="zed_x_nano",
        derived_from=variant.output,
    )


NANO_VARIANTS = tuple(
    _with_nano(v) for v in (PARALLEL, PARALLEL_ON_JELLY_V2, *MOUNT_VARIANTS)
)
DERIVED = (PARALLEL_ON_JELLY_V2, *NANO_VARIANTS)


def _with_head(variant: Variant) -> Variant:
    return replace(
        variant,
        output=variant.output.with_name(f"{variant.output.stem}_head.urdf"),
        head=True,
        derived_from=variant.output,
    )


# Every model with the motorized head, made by --head (rerun it after a build
# or --derive). Any Axol can carry the head: which model a robot uses follows
# from whether its head motors answer (almond_axol.robot.head).
HEAD_VARIANTS = tuple(_with_head(v) for v in (*VARIANTS, *DERIVED))


# How far each finger slides from closed to fully open (m): half the
# parallel gripper's 95 mm opening, as both fingers move. The exports' finger
# ranges are the CAD's (44 mm), not the mechanism's.
FINGER_TRAVEL_M = 0.0475


def finger_range(lower: float, upper: float) -> tuple[float, float]:
    """A finger joint's limits: the export's closed end, and
    :data:`FINGER_TRAVEL_M` from it toward the export's open end.

    Every export's fingers sit at or near closed at zero, so the closed end is
    the limit nearer zero (``tests/test_ik_collision.py`` checks it against
    where the fingers' parts meet)."""
    if abs(lower) <= abs(upper):
        return lower, lower + FINGER_TRAVEL_M
    return upper - FINGER_TRAVEL_M, upper


def _load(path: Path) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(
        str(path), load_meshes=False, build_collision_scene_graph=False
    )


def _zero(urdf: yourdfpy.URDF, **overrides: float) -> None:
    cfg = {n: 0.0 for n in urdf.actuated_joint_names}
    cfg.update(overrides)
    urdf.update_cfg(cfg)


def _names(side: str) -> tuple[list[str], list[str]]:
    long = "left" if side == "l" else "right"
    return [f"{long}_{j}" for j in CLASSIC_JOINTS], [
        f"{j}_{side}" for j in EXPORT_JOINTS
    ]


def _axis_line(urdf: yourdfpy.URDF, joint: str) -> tuple[np.ndarray, np.ndarray]:
    j = urdf.joint_map[joint]
    tf = urdf.get_transform(j.parent, urdf.base_link) @ j.origin
    return tf[:3, 3], tf[:3, :3] @ np.asarray(j.axis, dtype=float)


def align(
    classic: yourdfpy.URDF, export: yourdfpy.URDF
) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform export-root -> classic-root, and per-joint sign flips.

    Fits the 14 arm joint axes as lines: rotation by Kabsch over the (sign
    resolved) axis directions, translation by least squares on the
    perpendicular offsets between corresponding lines.
    """
    _zero(classic)
    _zero(export)
    lines = []
    for side in "lr":
        c_names, e_names = _names(side)
        for c, e in zip(c_names, e_names):
            lines.append((*_axis_line(classic, c), *_axis_line(export, e)))
    d_c = np.array([ln[1] for ln in lines])
    d_e = np.array([ln[3] for ln in lines])
    fits = []
    for signs in itertools.product((1.0, -1.0), repeat=len(CLASSIC_JOINTS)):
        sg = np.array(signs * 2)
        u, _, vt = np.linalg.svd((d_e * sg[:, None]).T @ d_c)
        rot = (u @ vt).T
        if np.linalg.det(rot) < 0:
            continue
        err = np.linalg.norm((rot @ (d_e * sg[:, None]).T).T - d_c)
        fits.append((err, sg, rot))
    err = min(f[0] for f in fits)
    if err > 1e-3:
        raise SystemExit(
            f"arm joint axes do not match the classic arms (err {err:.2e})"
        )
    # Axis directions carry no sign, and the two arms mirror each other, so
    # the robot turned half a turn fits the axes as well; which of those
    # tied fits scores lowest is float noise. The export is level and faces
    # forward (checked below), so take the fit closest to no rotation.
    _, sg, rot = max(
        (f for f in fits if f[0] < err + 1e-6), key=lambda f: np.trace(f[2])
    )
    rows, rhs = [], []
    for p_c, d, p_e, _ in lines:
        m = np.eye(3) - np.outer(d, d)
        rows.append(m)
        rhs.append(m @ (p_c - rot @ p_e))
    t = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    tf = np.eye(4)
    tf[:3, :3] = rot
    tf[:3, 3] = t
    worst = max(
        np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p_c - (rot @ p_e + t)))
        for p_c, d, p_e, _ in lines
    )
    print(
        f"export -> classic root: t={np.round(t, 5)}, worst axis offset {worst * 1e3:.2f} mm"
    )
    if worst > 3e-3:
        raise SystemExit("arm joint axes are more than 3 mm from the classic arms")
    if not np.allclose(rot, np.eye(3), atol=1e-3):
        raise SystemExit("export root is not level with the classic world frame")
    # The export's root is level with the classic frame: keep only the offset
    # (the fit's residual rotation is CAD noise).
    tf[:3, :3] = np.eye(3)
    return tf, sg


def check_equivalent(
    classic: yourdfpy.URDF,
    export: yourdfpy.URDF,
    tf: np.ndarray,
    sg: np.ndarray,
    variant: Variant,
) -> None:
    """Every arm link must move identically in both models (within CAD slop)."""
    rng = np.random.default_rng(0)
    for side, off in (("l", 0), ("r", 7)):
        c_names, e_names = _names(side)
        prefix = "left_" if side == "l" else "right_"
        pairs = [
            (bundled, exported)
            for exported, bundled in variant.all_anchors.items()
            if bundled.startswith(prefix)
            and bundled not in variant.all_extra_links
            and bundled not in variant.all_moving
            and not bundled.endswith("_gripper")
        ]
        ref = None
        worst = 0.0
        for k in range(25):
            q = np.zeros(7) if k == 0 else rng.uniform(-1.5, 1.5, 7)
            _zero(classic, **dict(zip(c_names, q)))
            _zero(export, **dict(zip(e_names, sg[off : off + 7] * q)))
            xs = [
                np.linalg.inv(classic.get_transform(c, classic.base_link))
                @ tf
                @ export.get_transform(e, export.base_link)
                for c, e in pairs
            ]
            if ref is None:
                ref = xs
            worst = max(worst, max(float(np.abs(x - r).max()) for x, r in zip(xs, ref)))
        print(
            f"{side} arm: worst link deviation over random poses {worst * 1e3:.2f} mm"
        )
        if worst > 5e-3:
            raise SystemExit(f"{side} arm kinematics differ from the classic arm")
    _zero(classic)
    _zero(export)


# A limit beyond this (m) is no limit: Onshape exports an unlimited slider
# as +-10000.
_NO_LIMIT = 100.0


def _raised_zero(path: Path, names: tuple[str, ...]) -> yourdfpy.URDF:
    """The export with its lift stages zeroed fully raised.

    An export may sit anywhere in the lift's stroke (one Jelly export is
    fully lowered at zero and raises to -0.336 m). Each stage's origin moves
    to the stroke's raised end (its lower limit: the stages lower along -z),
    and every stage takes the one limited stage's range, from 0. Onshape's
    loop-closure helpers (massless links on their own sliders, closing the
    mechanism) are dropped when nothing in the model hangs off them. The
    Jelly v2's export hangs its second lift post on one, so a helper
    with a real link below it stays.
    """
    root = ET.parse(path).getroot()
    stages = [j for j in root.findall("joint") if j.get("name") in names]
    ranges = {
        (float(lim.get("lower")), float(lim.get("upper")))
        for j in stages
        if (lim := j.find("limit")) is not None
        and max(abs(float(lim.get("lower"))), abs(float(lim.get("upper")))) < _NO_LIMIT
    }
    if len(ranges) > 1:
        raise SystemExit(f"lift stages differ: {sorted(ranges)}")
    if ranges:
        lo, hi = ranges.pop()
        for j in stages:
            origin = j.find("origin")
            rot = trimesh.transformations.euler_matrix(
                *(float(v) for v in origin.get("rpy", "0 0 0").split()), axes="sxyz"
            )[:3, :3]
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
            origin.set("xyz", " ".join(f"{v:.9g}" for v in xyz + rot @ axis * lo))
            j.find("limit").set("lower", "0")
            j.find("limit").set("upper", f"{hi - lo:.9g}")
        if lo:
            print(f"lift: zeroed at the export's raised end ({lo:+.4f} m)")
    closures = {
        ln.get("name")
        for ln in root.findall("link")
        if "loop_closure" in ln.get("name")
    }
    edges = [
        (j.find("parent").get("link"), j.find("child").get("link"))
        for j in root.findall("joint")
    ]
    while kept := {p for p, c in edges if p in closures and c not in closures}:
        closures -= kept
    for el in list(root):
        if (el.tag == "link" and el.get("name") in closures) or (
            el.tag == "joint" and el.find("child").get("link") in closures
        ):
            root.remove(el)
    return yourdfpy.URDF.load(
        io.StringIO(ET.tostring(root, encoding="unicode")),
        load_meshes=False,
        build_collision_scene_graph=False,
    )


def check_lift(
    export: yourdfpy.URDF, names: tuple[str, ...], travel_override: float | None
) -> float:
    """The export's lift stages: same travel, each lowering along -z from 0
    (fully raised). Returns the travel per stage (0 without a lift):
    ``travel_override`` if given (Body.lift_travel), else the export's."""
    if not names:
        return 0.0
    stages = [export.joint_map[n] for n in names]
    travel = {round(float(j.limit.upper), 6) for j in stages}
    if travel_override is not None:
        travel = {travel_override}
    elif len(travel) != 1 or any(abs(float(j.limit.lower)) > 1e-6 for j in stages):
        raise SystemExit(f"lift stages differ: {travel}")
    _zero(export)
    for j in stages:
        axis = (
            export.get_transform(j.parent, export.base_link)[:3, :3]
            @ j.origin[:3, :3]
            @ j.axis
        )
        if not np.allclose(axis, [0, 0, -1], atol=1e-6):
            raise SystemExit(f"{j.name} does not lower along -z: {axis}")
    per_stage = travel.pop()
    print(f"lift: {len(stages)} stage(s) of {per_stage:.3f} m, 0 = fully raised")
    return float(per_stage)


def export_limits(
    export: yourdfpy.URDF, sg: np.ndarray
) -> dict[str, tuple[float, float]]:
    out = {}
    for side, off in (("l", 0), ("r", 7)):
        c_names, e_names = _names(side)
        for k, (c, e) in enumerate(zip(c_names, e_names)):
            lim = export.joint_map[e].limit
            lo, hi = float(lim.lower), float(lim.upper)
            if sg[off + k] < 0:
                lo, hi = -hi, -lo
            out[c] = (round(lo, 4), round(hi, 4))
    return out


def groups(export: yourdfpy.URDF, anchors: dict[str, str]) -> dict[str, str]:
    """Export link -> bundled link (nearest anchored ancestor)."""
    parent = {j.child: j.parent for j in export.robot.joints}
    out = {}
    for link in export.link_map:
        cur = link
        while cur not in anchors and cur in parent:
            cur = parent[cur]
        if cur in anchors:
            out[link] = anchors[cur]
    return out


def _mesh(export_dir: Path, filename: str) -> trimesh.Trimesh:
    rel = re.sub(r"^package://[^/]+/", "", filename)
    return trimesh.load(export_dir / rel, force="mesh")


def _cluster(mesh: trimesh.Trimesh, cell: float) -> trimesh.Trimesh:
    """Vertex clustering on a ``cell``-sized grid (drops collapsed faces)."""
    keys = np.round(mesh.vertices / cell).astype(np.int64)
    _, index, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[mesh.faces]
    ok = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    out = trimesh.Trimesh(mesh.vertices[index], faces[ok], process=False)
    out.update_faces(out.unique_faces())
    return out


def _simplify(mesh: trimesh.Trimesh, target: int) -> trimesh.Trimesh:
    """Quadric decimation, falling back to grid clustering where it stalls."""
    import fast_simplification

    if len(mesh.faces) <= target:
        return mesh
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, 1.0 - target / len(mesh.faces)
    )
    out = trimesh.Trimesh(v, f)
    cell = 5e-4
    while len(out.faces) > target * 1.2:
        out = _cluster(out, cell)
        cell *= 1.5
    return out


def _deviation(a: trimesh.Trimesh, b: trimesh.Trimesh, n: int = 4000) -> float:
    """Symmetric surface deviation (m, 99th percentile of sampled distances)."""
    pa = trimesh.sample.sample_surface(a, n, seed=0)[0]
    pb = trimesh.sample.sample_surface(b, n, seed=1)[0]
    d = np.r_[
        trimesh.proximity.closest_point(b, pa)[1],
        trimesh.proximity.closest_point(a, pb)[1],
    ]
    return float(np.percentile(d, 99))


def _decimate(
    mesh: trimesh.Trimesh, target: int, tolerance: float
) -> tuple[trimesh.Trimesh, float]:
    """The smallest simplification within ``tolerance`` of the CAD surface.

    Simplifying CAD parts is lossy in ways that matter at camera range (the
    wrist camera sees the gripper from 5-10 cm): an unchecked pass once left
    the gripper body 7 mm short and up to 27 mm off the CAD surface. The face
    budget doubles until the result is within ``tolerance``; parts that never
    get there keep their full CAD mesh.
    """
    budget = target
    while budget < len(mesh.faces):
        candidate = _simplify(mesh, budget)
        error = _deviation(mesh, candidate)
        if error <= tolerance:
            return candidate, error
        budget *= 2
    return mesh, 0.0


class Frames:
    """Bundled link frames in the classic root frame, every joint at zero."""

    def __init__(
        self,
        classic: yourdfpy.URDF,
        export: yourdfpy.URDF,
        tf: np.ndarray,
        variant: Variant,
    ) -> None:
        _zero(classic)
        _zero(export)
        self.classic, self.export, self.tf = classic, export, tf
        self.variant = variant
        # The export root in the classic frame: the ground under the robot
        # when its body stands on it (build() drops a planar base's to the
        # floor, for exports whose root is elsewhere).
        self.jelly_center = tf[:3, 3].copy()
        # The floor link's pose, if the body stands on the floor; set by build().
        self.floor: np.ndarray | None = None

    def __call__(self, link: str) -> np.ndarray:
        if link in self.variant.body.frame_links or link == "deck":
            frame = np.eye(4)
            frame[:3, 3] = self.jelly_center
            return frame
        moving = self.variant.all_moving
        if link in moving:
            return self.tf @ self.export.get_transform(
                moving[link].export_link, self.export.base_link
            )
        return self.classic.get_transform(
            self.variant.all_extra_links.get(link, link), self.classic.base_link
        )

    def relative(self, parent: str, child: str) -> np.ndarray:
        return np.linalg.inv(self(parent)) @ self(child)


# Every mesh written this run: file name -> [(source geometry, path)], so an
# export whose part matches one already written references it rather than
# writing a copy.
_WRITTEN: dict[str, list[tuple[tuple[np.ndarray, ...], str]]] = defaultdict(list)
# Sources closer than this are the same part: two exports of one assembly
# place it a few µm apart (their CAD poses are rounded differently).
SAME_SOURCE = 1e-4


def _offset(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> np.ndarray | None:
    """The translation taking source ``b`` onto ``a`` (zero for the same
    source), or None when they are not the same part. The first array is
    the vertices; the rest must match as they are."""
    if a[0].shape != b[0].shape or not all(
        x.shape == y.shape and np.allclose(x, y, rtol=0.0, atol=SAME_SOURCE)
        for x, y in zip(a[1:], b[1:], strict=True)
    ):
        return None
    shift = (a[0] - b[0]).mean(axis=0)
    if not np.allclose(a[0], b[0] + shift, rtol=0.0, atol=SAME_SOURCE):
        return None
    return np.where(np.abs(shift) < SAME_SOURCE, 0.0, shift)


def _write_mesh(
    name: str,
    source: tuple[np.ndarray, ...],
    variant: Variant,
    make: Callable[[], trimesh.Trimesh],
    shift: bool = False,
) -> tuple[str, np.ndarray]:
    """Write ``make()`` as ``variant``'s ``name``; returns its URDF-relative
    path and the offset to place it at (zero unless ``shift``).

    ``source`` is the geometry it is made from. When an earlier export in
    this run wrote the same file from the same source (and the variant
    shares, ``variant.share_subdir``) — the body and arms are the same in every export — that file is
    referenced instead (simplification and hulls are not bit-reproducible,
    so the outputs themselves cannot be compared). With ``shift``, a source
    that is the same part moved (the fingers: some exports put their link
    frames elsewhere on the finger) is referenced too, at the offset.
    """
    for other, path in _WRITTEN[name]:
        if variant.share_subdir is None or path.startswith(f"{variant.mesh_subdir}/"):
            continue
        offset = _offset(source, other)
        if offset is not None and (shift or not offset.any()):
            return path, offset
    path = f"{variant.mesh_subdir}/{name}"
    make().export(URDF_DIR / path)
    _WRITTEN[name].append((source, path))
    return path, np.zeros(3)


def build_meshes(
    export: yourdfpy.URDF,
    export_dir: Path,
    frames: Frames,
    min_part: float,
    visual_faces: int,
    tolerance: float,
    loose_tolerance: float,
) -> tuple[
    dict[str, list[tuple[str, tuple[float, ...], np.ndarray]]],
    dict[str, tuple[str, list[np.ndarray]]],
    dict[str, np.ndarray],
]:
    """Write the shared visual meshes.

    Returns them, the collision pieces (``{name: (link, [points in that
    link's frame])}``), and every export link's vertices in the classic root
    frame (for the camera frames).
    """
    variant = frames.variant
    owner = groups(export, variant.all_anchors)
    by_color: dict[tuple[str, tuple[float, ...]], list[trimesh.Trimesh]] = defaultdict(
        list
    )
    pieces: dict[str, tuple[str, list[np.ndarray]]] = {}
    in_root: dict[str, list[np.ndarray]] = defaultdict(list)

    def add(piece: str, link: str, pts: np.ndarray) -> None:
        if piece:
            pieces.setdefault(piece, (link, []))[1].append(pts)

    for link_name, link in export.link_map.items():
        target = owner.get(link_name)
        if target is None:
            continue
        if variant.donor is not None and target not in variant.body.links:
            continue  # the donor's
        in_target = np.linalg.inv(frames(target)) @ frames.tf
        for vis in link.visuals:
            mesh = _mesh(export_dir, vis.geometry.mesh.filename)
            origin = vis.origin if vis.origin is not None else np.eye(4)
            pose = export.get_transform(link_name, export.base_link)
            placed = mesh.copy().apply_transform(in_target @ pose @ origin)
            in_root[link_name].append(
                trimesh.transform_points(mesh.vertices, frames.tf @ pose @ origin)
            )
            splits = variant.body.splits.get(Path(vis.geometry.mesh.filename).name)
            if splits is None:
                add(target, target, placed.vertices)
            else:
                rest = np.ones(len(mesh.vertices), dtype=bool)
                for lo, hi, inside_piece, _ in splits:
                    inside = rest & np.all(
                        (mesh.vertices >= lo) & (mesh.vertices <= hi), axis=1
                    )
                    add(inside_piece, target, placed.vertices[inside])
                    rest &= ~inside
                add(splits[-1][3], target, placed.vertices[rest])
            if np.linalg.norm(mesh.extents) * 1e3 < min_part:
                continue
            rgba = (0.6, 0.6, 0.6, 1.0)
            if vis.material is not None and vis.material.color is not None:
                rgba = tuple(round(float(c), 4) for c in vis.material.color.rgba)
            by_color[(target, rgba)].append(placed)

    (URDF_DIR / variant.mesh_subdir).mkdir(parents=True, exist_ok=True)
    for old in (URDF_DIR / variant.mesh_subdir).glob("*.stl"):
        old.unlink()
    visuals: dict[str, list[tuple[str, tuple[float, ...], np.ndarray]]] = defaultdict(
        list
    )
    counters: dict[str, int] = defaultdict(int)
    worst = tight = (0.0, "")
    for (target, rgba), meshes in sorted(by_color.items()):
        merged = trimesh.util.concatenate(meshes)
        merged.merge_vertices()
        is_tight = target.endswith(variant.tight)
        tol = tolerance if is_tight else loose_tolerance
        name = f"{target}_{counters[target]}.stl"
        counters[target] += 1

        def make(merged=merged, target=target, is_tight=is_tight, tol=tol):
            nonlocal worst, tight
            out, error = _decimate(merged, visual_faces, tol)
            worst = max(worst, (error, target))
            if is_tight:
                tight = max(tight, (error, target))
            return out

        source = (merged.vertices, merged.faces, np.asarray(rgba))
        path, offset = _write_mesh(
            name, source, variant, make, shift=target in variant.moving
        )
        visuals[target].append((path, rgba, offset))
    print(
        f"visual meshes: worst deviation {worst[0] * 1e3:.2f} mm ({worst[1]}); "
        f"gripper {tight[0] * 1e3:.2f} mm ({tight[1]})"
    )
    return visuals, pieces, {k: np.vstack(v) for k, v in in_root.items()}


# -- camera frames -----------------------------------------------------------


def _frame(
    origin: np.ndarray,
    z: np.ndarray,
    x_hint: np.ndarray | None = None,
    y_hint: np.ndarray | None = None,
) -> np.ndarray:
    """Right-handed frame at ``origin`` with +z along ``z`` and +x ~ ``x_hint``
    (or +y ~ ``y_hint``)."""
    z = z / np.linalg.norm(z)
    frame = np.eye(4)
    if y_hint is not None:
        y = y_hint - (y_hint @ z) * z
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
    else:
        assert x_hint is not None
        x = x_hint - (x_hint @ z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = x, y, z, origin
    return frame


def _thin_normal(pts: np.ndarray) -> np.ndarray:
    centred = pts - pts.mean(axis=0)
    return np.linalg.eigh(centred.T @ centred)[1][:, 0]


def camera_frames(
    in_root: dict[str, np.ndarray], frames: Frames
) -> dict[str, tuple[str, np.ndarray]]:
    """Optical frames (ROS convention: +z out of the lens, +x image right,
    +y image down), as ``{link: (parent, pose in parent)}``.

    - Wrist ZED X One S (mono fisheye): at the projection centre from
      Stereolabs' model of the camera (``PROJECTION_CENTRE_Z``), on the lens
      axis 23.3 mm ahead of the body's seal ring and 2.2 mm behind the front
      glass; +z along the ring's normal away from the camera body. Fitting
      real wrist images through each camera's factory calibration agrees to
      within the fit's ~3 mm resolution. The sensor's roll
      cannot be read from the CAD (the body is square); it is set from real
      wrist images, which show the gripper at the bottom of the frame with
      the fingers pointing up into the scene: +y (image down) points from the
      lens toward that gripper's fingers.
    - Head ZED X Mini Wide (stereo): one frame per lens at its projection
      centre from Stereolabs' model (``HEAD_PROJECTION_BEHIND_COVER`` behind
      the centre of the lens's front cover, on its axis), +z out of the
      camera, +x from the left lens to the right one (the ZED convention:
      the right camera sits at +x of the left). The two covers are checked
      to be the 50 mm baseline apart.
    - Parcel gripper's wrist ZED X Nano: the left lens's frame, from its
      CAD (``NANO_WRIST_FRAMES``), as ``<side>_wrist_nano_left_optical``.

    The One S and head frames only for a variant without a donor (one with a
    donor takes them from it); the Nano frames only for a variant with
    ``nano_wrists``.
    """
    out: dict[str, tuple[str, np.ndarray]] = {}
    if frames.variant.nano_wrists:
        for side, (xyz, rpy) in NANO_WRIST_FRAMES.items():
            pose = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
            pose[:3, 3] = xyz
            out[f"{side}_wrist_nano_left_optical"] = (f"{side}_gripper", pose)
    if frames.variant.donor is not None:
        return out
    wrists = (
        (
            "camera_component___seal___zed_x_one",
            "fisheye_lens",
            "camera_component___body_zed_x_one___rear",
            ("gripper_tip", "gripper_tip_1"),
            "zed_x_one_gs_compact__1_",
        ),
        (
            "camera_component___seal___zed_x_one_1",
            "fisheye_lens_1",
            "camera_component___body_zed_x_one___rear_1",
            ("gripper_tip_2", "gripper_tip_3"),
            "zed_x_one_gs_compact__1__1",
        ),
    )
    for seal, lens, rear, fingers, camera_frame in (
        wrists if frames.variant.wrist_cameras else ()
    ):
        ring = in_root[seal]
        centre = (ring.min(axis=0) + ring.max(axis=0)) / 2
        z = _thin_normal(ring)
        outward = in_root[lens].mean(axis=0) - in_root[rear].mean(axis=0)
        if z @ outward < 0:
            z = -z
        side = "left" if centre[1] > 0 else "right"
        parent = f"{side}_wrist_camera"
        # The optical centre, from Stereolabs' own model of the camera
        # (ZED_X_ONE_S_Fisheye.step): its "Simple FOV" solid's rays converge
        # on the lens axis PROJECTION_CENTRE_Z ahead of the camera's CAD
        # origin, which the export carries as the camera sub-assembly frame.
        cam = frames.tf @ frames.export.get_transform(
            camera_frame, frames.export.base_link
        )
        if abs(cam[:3, 2] @ z) < 1 - 1e-6:
            raise SystemExit(f"{camera_frame}'s z is not the lens axis")
        lens_origin = cam[:3, 3] + cam[:3, 2] * PROJECTION_CENTRE_Z
        ahead = float((lens_origin - centre) @ z)
        off_axis = float(np.linalg.norm((lens_origin - centre) - ahead * z))
        if not (0.015 < ahead < 0.030) or off_axis > 5e-4:
            raise SystemExit(
                f"projection centre is not on the lens axis ahead of the seal "
                f"ring ({ahead * 1e3:.1f} mm ahead, {off_axis * 1e3:.2f} mm off axis)"
            )
        tips = np.vstack([in_root[f] for f in fingers]).mean(axis=0)
        world = _frame(lens_origin, z, y_hint=tips - centre)
        out[f"{side}_wrist_camera_optical"] = (
            parent,
            np.linalg.inv(frames(parent)) @ world,
        )
    covers = [
        in_root["_zedx_mini_rev2__plastron_v2"],
        in_root["_zedx_mini_rev2__plastron_v2_2"],
    ]
    centres = [(c.min(axis=0) + c.max(axis=0)) / 2 for c in covers]
    baseline = float(np.linalg.norm(centres[0] - centres[1]))
    if abs(baseline - 0.050) > 1e-3:
        raise SystemExit(f"head lens covers are {baseline * 1e3:.1f} mm apart, not 50")
    left, right = sorted(centres, key=lambda c: -c[1])  # robot left = +y
    case = in_root["_zedx_mini_rev2__upper_case_v8"].mean(axis=0)
    z = _thin_normal(covers[0])
    if z @ (left - case) < 0:
        z = -z
    for name, cover in (("left", left), ("right", right)):
        centre = cover - z * HEAD_PROJECTION_BEHIND_COVER
        depth = (in_root["_zedx_mini_rev2__upper_case_v8"] - centre) @ z
        if not depth.min() < 0 < depth.max():
            raise SystemExit("head projection centre is not inside the camera")
        world = _frame(centre, z, right - left)
        if world[:3, 1] @ np.array([0.0, 0.0, -1.0]) <= 0:
            raise SystemExit("head camera image-down does not point down")
        out[f"head_camera_{name}_optical"] = (
            "head",
            np.linalg.inv(frames("head")) @ world,
        )
    return out


# -- collision -----------------------------------------------------------------


Spec = tuple  # ("mesh", path) | ("cylinder", radius, length, xyz, rpy) | ("box", size, xyz, rpy)


# -- IK primitives ----------------------------------------------------------
# IK collides explicit shapes fitted to each part's convex hull rather than a
# mesh pyroki turns into one capsule per link (its bounding cylinder with a
# hemisphere added on each end, which overshoots every part by a radius at
# both ends and swallows flat ones):
# - arm links: capsules (<cylinder>: radius, and the straight section's
#   length along the origin's z), the axis searched for the smallest one;
# - body links: boxes (<box>, the hull's smallest oriented box) or capsules,
#   whichever is smaller.
# Every shape encloses its hull. (Cutting a part in two for two shapes buys
# under 15% on every Jelly part: the arm links are rounded boxes, which a
# capsule covers at about twice their volume.) See
# almond_axol.kinematics.collision.

# Clearance added to every fitted shape: covers the hull's 2 mm grid snap and
# the URDF's 6-digit rounding.
_IK_PAD = 1e-3
_Z = np.array([0.0, 0.0, 1.0])


def _ceil(x: float) -> float:
    """``x`` rounded up to 0.01 mm, as the URDF stores it."""
    return float(np.ceil(x * 1e5) / 1e5)


def _rotation_z_to(axis: np.ndarray) -> np.ndarray:
    """A rotation taking +z onto ``axis``."""
    a = axis / np.linalg.norm(axis)
    return trimesh.geometry.align_vectors(_Z, a)[:3, :3]


def _origin(rot: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, str]:
    return np.asarray(centre, dtype=float), _fmt(_rpy(rot))


def _capsule_along(pts: np.ndarray, axis: np.ndarray) -> tuple[float, Spec]:
    """The smallest capsule along ``axis`` enclosing ``pts``, and its volume.

    The axis line goes through the centre of the points' smallest enclosing
    circle across it; a larger radius sometimes buys a shorter straight
    section, so a few are tried.
    """
    rot = _rotation_z_to(axis)
    local = pts @ rot  # columns: across, across, along
    centre2, r_min = trimesh.nsphere.minimum_nsphere(local[:, :2])
    rho = np.linalg.norm(local[:, :2] - centre2, axis=1)
    t = local[:, 2]
    best: tuple[float, Spec] | None = None
    for scale in (1.0, 1.03, 1.07, 1.12, 1.2, 1.3, 1.45):
        r = float(r_min) * scale
        cap = np.sqrt(np.maximum(r**2 - rho**2, 0.0))
        # A point is covered when it is within its cap reach of the segment.
        lo, hi = float((t + cap).min()), float((t - cap).max())
        if hi < lo:
            lo = hi = (lo + hi) / 2
        length = hi - lo
        # The pad goes on after the fit, so the ends keep it too.
        r_out = _ceil(r + _IK_PAD)
        volume = np.pi * r_out**2 * length + 4 / 3 * np.pi * r_out**3
        if best is None or volume < best[0]:
            centre = rot @ np.array([centre2[0], centre2[1], (lo + hi) / 2])
            xyz, rpy = _origin(rot, centre)
            best = (volume, ("cylinder", r_out, _ceil(length), xyz, rpy))
    assert best is not None
    return best


def fit_capsule(pts: np.ndarray) -> tuple[float, Spec]:
    """The smallest capsule enclosing ``pts`` (volume, spec).

    Directions are searched in the points' principal axes, over a set closed
    under flipping any axis, then refined locally: the fit does not depend on
    the link's frame, so a part and a copy of it (the fingers, rotated rather
    than mirrored between the grippers) get the same capsule.
    """
    from scipy.optimize import minimize

    centred = pts - pts.mean(axis=0)
    _, basis = np.linalg.eigh(centred.T @ centred)
    golden = np.pi * (3 - np.sqrt(5))
    k = np.arange(40) + 0.5
    z = 1 - k / 40  # 40 directions over the upper hemisphere's first quadrant
    rho = np.sqrt(1 - z**2)
    octant = np.abs(np.c_[rho * np.cos(golden * k), rho * np.sin(golden * k), z])
    signs = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]])
    candidates = np.vstack([np.eye(3), *(octant * sg for sg in signs)])

    def along(a_local: np.ndarray) -> tuple[float, Spec]:
        return _capsule_along(pts, basis @ a_local)

    scored = sorted(candidates, key=lambda a: along(a)[0])

    def angles(a: np.ndarray) -> np.ndarray:
        a = a / np.linalg.norm(a)
        return np.array([np.arccos(np.clip(a[2], -1, 1)), np.arctan2(a[1], a[0])])

    def direction(x: np.ndarray) -> np.ndarray:
        return np.array(
            [np.sin(x[0]) * np.cos(x[1]), np.sin(x[0]) * np.sin(x[1]), np.cos(x[0])]
        )

    best = along(scored[0])
    for start in scored[:3]:
        res = minimize(
            lambda x: along(direction(x))[0],
            angles(start),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 200},
        )
        fit = along(direction(res.x))
        if fit[0] < best[0]:
            best = fit
    return best


def fit_box(pts: np.ndarray) -> tuple[float, Spec]:
    """The hull's smallest oriented box (volume, spec)."""
    to_box, extents = trimesh.bounds.oriented_bounds(pts)
    pose = np.linalg.inv(to_box)
    size = np.array([_ceil(e + 2 * _IK_PAD) for e in extents])
    xyz, rpy = _origin(pose[:3, :3], pose[:3, 3])
    return float(np.prod(size)), ("box", size, xyz, rpy)


def fit_ik_shape(hulls: list[trimesh.Trimesh], kinds: tuple[str, ...]) -> Spec:
    """The smallest shape of ``kinds`` (``"capsule"``, ``"box"``) enclosing a
    link's part hulls."""
    fitters = {"capsule": fit_capsule, "box": fit_box}
    pts = np.asarray(trimesh.util.concatenate(hulls).convex_hull.vertices)
    return min((fitters[k](pts) for k in kinds), key=lambda f: f[0])[1]


class Collision:
    """Builds collision bodies from pieces, sharing hull files across models."""

    def __init__(
        self,
        frames: Frames,
        pieces: dict[str, tuple[str, list[np.ndarray]]],
        export: yourdfpy.URDF,
    ) -> None:
        self.frames, self.pieces, self.export = frames, pieces, export
        self.written: dict[tuple[str, ...], str] = {}

    def points(self, link: str, names: tuple[str, ...]) -> np.ndarray:
        return np.vstack(
            [
                trimesh.transform_points(
                    np.vstack(self.pieces[n][1]),
                    self.frames.relative(link, self.pieces[n][0]),
                )
                for n in names
            ]
        )

    def hull(self, link: str, names: tuple[str, ...]) -> Spec:
        # Snapping to a 2 mm grid keeps the hull to a few hundred faces
        # (<= 1.7 mm of shape error, far inside the capsule fit's slack).
        key = (link, *names)
        if key not in self.written:
            snapped = np.unique(
                np.round(self.points(link, names) / 2e-3) * 2e-3, axis=0
            )
            stem = link if names == (link,) else "_".join(names)
            if stem != link:
                stem = f"{link}__{stem}"
            self.written[key], _ = _write_mesh(
                f"{stem}_collision.stl",
                (self.points(link, names),),
                self.frames.variant,
                lambda: trimesh.PointCloud(snapped).convex_hull,
            )
        return ("mesh", self.written[key])

    def plate_sweep(self, link: str, plate: str) -> Spec:
        """A capsule over a hinged plate's whole sweep, in ``link``'s frame
        (see :func:`plate_sweep`)."""
        joint = self.export.joint_map[self.frames.variant.moving[plate].export_joint]
        rel = self.frames.relative(link, plate)
        return plate_sweep(
            np.vstack(self.pieces[plate][1]),
            lambda angle: rel
            @ trimesh.transformations.rotation_matrix(angle, joint.axis),
            (joint.limit.lower, joint.limit.upper),
        )


def plate_sweep(
    rest: np.ndarray,
    at: Callable[[float], np.ndarray],
    limits: tuple[float, float],
    steps: int = 37,
) -> Spec:
    """The smallest capsule over a hinged plate's whole sweep: its points
    ``rest`` (plate frame) placed by ``at(angle)`` over ``limits``. IK
    freezes the plate, so it collides as this one body."""
    pts = [
        trimesh.transform_points(rest, at(angle))
        for angle in np.linspace(*limits, steps)
    ]
    # The steps are 5 degrees apart: a plate edge 0.1 m out sags 0.1 mm
    # between them, inside the pad.
    return fit_ik_shape([trimesh.PointCloud(np.vstack(pts)).convex_hull], ("capsule",))


def _spec_pose(spec: Spec) -> np.ndarray:
    pose = trimesh.transformations.euler_matrix(
        *(float(v) for v in spec[-1].split()), axes="sxyz"
    )
    pose[:3, 3] = spec[-2]
    return pose


def _mirrored_capsule(
    spec: Spec, left: np.ndarray, right: np.ndarray, hulls: list[trimesh.Trimesh]
) -> Spec | None:
    """The left arm's capsule ``spec`` mirrored through the torso's x-z
    plane onto the right link (``left`` / ``right``: the links' poses in the
    torso frame), or None if it does not enclose the right part's ``hulls``."""
    _, radius, length, _, _ = spec
    pose = left @ _spec_pose(spec)
    mirror = np.diag([1.0, -1.0, 1.0])
    centre = np.linalg.inv(right) @ np.append(mirror @ pose[:3, 3], 1.0)
    axis = np.linalg.inv(right)[:3, :3] @ (mirror @ pose[:3, 2])
    rot = _rotation_z_to(axis)
    # Enclosure check: every hull vertex within the radius of the segment.
    pts = np.vstack([h.vertices for h in hulls])
    a, b = centre[:3] - axis * length / 2, centre[:3] + axis * length / 2
    t = np.clip((pts - a) @ (b - a) / max(length**2, 1e-12), 0.0, 1.0)
    dist = np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1)
    if dist.max() > radius - _IK_PAD / 2:
        return None
    xyz, rpy = _origin(rot, centre[:3])
    return ("cylinder", radius, length, xyz, rpy)


def ik_primitive_plan(
    body_parts: dict[str, tuple[str, ...]],
    arm_parts: tuple[str, ...],
    hulls_of: Callable[[str, tuple[str, ...]], list[trimesh.Trimesh]],
    pose_of: Callable[[str], np.ndarray],
) -> dict[str, list[Spec]]:
    """The IK shapes (link -> specs): a box or capsule per body piece
    (``body_parts``: link -> pieces) and a capsule per arm part (``arm_parts``,
    each a ``left_`` / ``right_`` link pair). ``hulls_of(link, pieces)`` gives
    the pieces' convex hulls in ``link``'s frame, ``pose_of(link)`` the link's
    pose in the torso frame with every joint at zero. The right arm's
    capsules are the left's mirrored, so the two sides clear the body alike;
    a right part the mirror does not enclose (a finger) gets its own fit."""
    plan: dict[str, list[Spec]] = {}
    for link, pieces in body_parts.items():
        plan[link] = [
            fit_ik_shape(hulls_of(link, (piece,)), ("box", "capsule"))
            for piece in pieces
        ]
    for part in arm_parts:
        link = f"left_{part}"
        plan[link] = [fit_ik_shape(hulls_of(link, (link,)), ("capsule",))]
    for part in arm_parts:
        left, right = f"left_{part}", f"right_{part}"
        hulls = hulls_of(right, (right,))
        mirrored = _mirrored_capsule(
            plan[left][0], pose_of(left), pose_of(right), hulls
        )
        if mirrored is None:
            # The fingers: each gripper's are the other's turned, not
            # mirrored, so they get their own fit.
            print(f"  {right}: not the mirror of {left}, fitted on its own")
            mirrored = fit_ik_shape(hulls, ("capsule",))
        plan[right] = [mirrored]
    return plan


def variant_ik_parts(
    variant: Variant,
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """A generated model's :func:`ik_primitive_plan` parts: the shoulder bar,
    head and body's pieces, and the arm parts (with the parallel gripper's
    fingers, which IK moves by the live opening). The parcel gripper's plate
    sweep is the caller's."""
    body_parts = {
        "s1": ("s1",),
        **{h: (h,) for h in HEAD_LINKS},
        **variant.body.ik_hulls,
    }
    arm = [*_ARM_PARTS, *variant.hulls]
    if variant.gripper == "parallel":
        arm += [n.split("_", 1)[1] for n in variant.moving if n.startswith("left_")]
    return body_parts, tuple(arm)


def collision_plan(kind: str, col: Collision) -> dict[str, list[Spec]]:
    """The model's collision bodies (link -> specs): ``"ik"`` the fitted
    shapes IK collides (<ik_collision>), ``"sim"`` one hull per part for
    physics (<collision>)."""
    variant = col.frames.variant
    body = variant.body
    # Each gripper's moving parts (fingers or plate).
    jaws = {
        side: tuple(n for n in variant.moving if n.startswith(f"{side}_"))
        for side in ("left", "right")
    }
    if variant.donor is not None:
        # Only the body's: everything above it is the donor's.
        if kind == "ik":
            return ik_primitive_plan(
                body.ik_hulls,
                (),
                lambda link, pieces: [
                    trimesh.PointCloud(col.points(link, pieces)).convex_hull
                ],
                col.frames,
            )
        plan = {
            link: [col.hull(link, pieces) for pieces in parts]
            for link, parts in body.sim_hulls.items()
        }
        for wheel in body.moving:
            plan[wheel] = [col.hull(wheel, (wheel,))]
        return plan
    if kind == "ik":
        plan = ik_primitive_plan(
            *variant_ik_parts(variant),
            lambda link, pieces: [
                trimesh.PointCloud(col.points(link, pieces)).convex_hull
            ],
            col.frames,
        )
        if variant.gripper == "parcel":
            for side, parts in jaws.items():
                plan[f"{side}_fingers"] = [col.plate_sweep(f"{side}_gripper", *parts)]
        return plan
    hulls = (
        *(
            f"{side}_{part}"
            for side in ("left", "right")
            for part in (*_ARM_PARTS, *variant.hulls)
        ),
        *HEAD_LINKS,
        "s1",
    )
    plan: dict[str, list[Spec]] = {link: [col.hull(link, (link,))] for link in hulls}
    for link, parts in body.sim_hulls.items():
        plan[link] = [col.hull(link, pieces) for pieces in parts]
    for parts in jaws.values():
        for part in parts:
            plan[part] = [col.hull(part, (part,))]
    for wheel in body.moving:
        plan[wheel] = [col.hull(wheel, (wheel,))]
    return plan


def report(model: str, plan: dict[str, list[Spec]]) -> None:
    print(f"{model} collision:")
    for link, specs in sorted(plan.items()):
        for spec in specs:
            if spec[0] == "cylinder":
                print(
                    f"  {link:22s} cylinder r={spec[1] * 1e3:5.1f} mm h={spec[2] * 1e3:5.1f} mm"
                )
            elif spec[0] == "box":
                size = " x ".join(f"{v * 1e3:.0f}" for v in spec[1])
                print(f"  {link:22s} box {size} mm")
            else:
                hull = trimesh.load(URDF_DIR / spec[1])
                cyl = trimesh.bounds.minimum_cylinder(hull)
                print(
                    f"  {link:22s} hull {len(hull.faces):4d} faces, capsule "
                    f"r={cyl['radius'] * 1e3:5.1f} mm h={cyl['height'] * 1e3:5.1f} mm"
                )


# -- sim inertials ---------------------------------------------------------------


def _hull_inertia(hull: trimesh.Trimesh, mass: float, com: np.ndarray) -> np.ndarray:
    """The inertia about ``com`` of ``mass`` spread evenly through ``hull``."""
    hull.density = mass / max(hull.volume, 1e-9)
    # About the hull centroid, then moved to the given CoM.
    tensor = hull.moment_inertia
    d = com - hull.center_mass
    return tensor + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))


def sim_inertials(
    col: Collision, plan: dict[str, list[Spec]]
) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """``{link: (mass, com, inertia 3x3 about the com)}`` for the sim model."""
    from almond_axol.constants import ARM_JOINTS, urdf_body_name
    from almond_axol.robot.config import AxolConfig

    def hull_of(link: str) -> trimesh.Trimesh:
        meshes = [trimesh.load(URDF_DIR / s[1]) for s in plan[link] if s[0] == "mesh"]
        return trimesh.util.concatenate(meshes).convex_hull

    out: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    cfg = AxolConfig()
    # A variant with a donor takes the arms' from it.
    arms = (
        () if col.frames.variant.donor else (("left", cfg.left), ("right", cfg.right))
    )
    for side, arm in arms:
        is_left = side == "left"
        for joint in ARM_JOINTS:
            body = urdf_body_name(joint, is_left=is_left)
            jc = getattr(arm, joint.value)
            out[body] = (float(jc.mass), np.asarray(jc.com, dtype=float), None)
        # wrist_3's configured mass lumps the whole gripper assembly: carve the
        # gripper, fingers and camera out of it, keeping the total mass and
        # CoM (what gravity comp was tuned against) unchanged.
        w2 = f"{side}_w2"
        total, com_total, _ = out[w2]
        carved_mass, carved_moment = 0.0, np.zeros(3)
        for part, mass in col.frames.variant.wrist_parts.items():
            link = f"{side}_{part}"
            com_link = hull_of(link).center_mass
            com_w2 = trimesh.transform_points(
                com_link[None], col.frames.relative(w2, link)
            )[0]
            out[link] = (mass, com_link, None)
            carved_mass += mass
            carved_moment += mass * com_w2
        rest = total - carved_mass
        if rest <= 0:
            raise SystemExit(f"{w2}: wrist parts outweigh the tuned wrist_3 mass")
        out[w2] = (rest, (total * com_total - carved_moment) / rest, None)
    for link, mass in col.frames.variant.body.masses.items():
        out[link] = (mass, hull_of(link).center_mass, None)
    return {
        link: (mass, com, _hull_inertia(hull_of(link), mass, com))
        for link, (mass, com, _) in out.items()
    }


def sim_dynamics() -> dict[str, dict[str, float]]:
    """Per arm joint, from AxolConfig (the calibrated defaults, stiffness
    blend applied): measured friction and the motors' impedance gains.

    Only what a simulator can use as physics or as a joint drive goes in.
    The friction model's constant offset ``fo``, the acceleration
    feedforward ``j_eff`` (a controller term — as inertia it would count the
    links twice) and the host-side damping ``kd_host`` (a pose-scheduled,
    band-passed controller term) are left out.
    """
    from almond_axol.constants import ARM_JOINTS, urdf_joint_name
    from almond_axol.robot.config import AxolConfig

    cfg = AxolConfig().resolved()
    out: dict[str, dict[str, float]] = {}
    for arm, is_left in ((cfg.left, True), (cfg.right, False)):
        for joint in ARM_JOINTS:
            jc = getattr(arm, joint.value)
            out[urdf_joint_name(joint, is_left=is_left)] = {
                "friction": round(float(jc.friction.fc), 6),
                "damping": round(float(jc.friction.fv), 6),
                "stiffness": float(jc.kp),
                "drive_damping": float(jc.kd),
            }
    return out


# -- writer ----------------------------------------------------------------------


def _fmt(v: np.ndarray) -> str:
    return " ".join(f"{x:.6g}" if abs(x) > 1e-12 else "0" for x in v)


def _rpy(rot: np.ndarray) -> np.ndarray:
    """URDF rpy (fixed-axis x-y-z) of a rotation matrix."""
    pitch = np.arcsin(-np.clip(rot[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) < 1e-9:
        return np.array([np.arctan2(-rot[1, 2], rot[1, 1]), pitch, 0.0])
    return np.array(
        [np.arctan2(rot[2, 1], rot[2, 2]), pitch, np.arctan2(rot[1, 0], rot[0, 0])]
    )


def _joint(
    robot: ET.Element,
    name: str,
    kind: str,
    parent: str,
    child: str,
    pose: np.ndarray | None = None,
    axis: np.ndarray | None = None,
    limits: tuple[float, float] | None = None,
    mimic: str | None = None,
    effort_velocity: tuple[float, float] = (1.0, 1.0),
) -> None:
    joint = ET.SubElement(robot, "joint", name=name, type=kind)
    pose = np.eye(4) if pose is None else pose
    ET.SubElement(joint, "origin", xyz=_fmt(pose[:3, 3]), rpy=_fmt(_rpy(pose[:3, :3])))
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    if axis is not None:
        ET.SubElement(joint, "axis", xyz=_fmt(np.asarray(axis, dtype=float)))
    if limits is not None or kind == "continuous":
        attrs = dict(
            effort=f"{effort_velocity[0]:g}", velocity=f"{effort_velocity[1]:g}"
        )
        if limits is not None:
            attrs.update(lower=f"{limits[0]:.6g}", upper=f"{limits[1]:.6g}")
        ET.SubElement(joint, "limit", **attrs)
    if mimic is not None:
        ET.SubElement(joint, "mimic", joint=mimic, multiplier="1", offset="0")


def _translation(xyz: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = xyz
    return pose


def _collision(element: ET.Element, tag: str, spec: Spec) -> None:
    col = ET.SubElement(element, tag)
    if spec[0] == "mesh":
        ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
        geom = ET.SubElement(col, "geometry")
        ET.SubElement(geom, "mesh", filename=spec[1], scale="1 1 1")
    elif spec[0] == "box":
        _, size, xyz, rpy = spec
        ET.SubElement(col, "origin", xyz=_fmt(xyz), rpy=rpy)
        geom = ET.SubElement(col, "geometry")
        ET.SubElement(geom, "box", size=" ".join(f"{v:g}" for v in size))
    else:
        _, radius, length, xyz, rpy = spec
        ET.SubElement(col, "origin", xyz=_fmt(xyz), rpy=rpy)
        geom = ET.SubElement(col, "geometry")
        ET.SubElement(geom, "cylinder", radius=f"{radius:g}", length=f"{length:g}")


def _inertial(element: ET.Element, mass: float, com: np.ndarray, tensor) -> None:
    inertial = ET.Element("inertial")
    ET.SubElement(inertial, "origin", xyz=_fmt(com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass:.6g}")
    ET.SubElement(
        inertial,
        "inertia",
        ixx=f"{tensor[0, 0]:.6g}",
        ixy=f"{tensor[0, 1]:.6g}",
        ixz=f"{tensor[0, 2]:.6g}",
        iyy=f"{tensor[1, 1]:.6g}",
        iyz=f"{tensor[1, 2]:.6g}",
        izz=f"{tensor[2, 2]:.6g}",
    )
    element.insert(0, inertial)


# The planar base's two intermediate links carry no part; physics engines
# want some mass on every moving link.
_VIRTUAL_MASS = 0.01


def _lidar_note(body: Body) -> str:
    """The header's sentence on the body's lidar frame: which way its +x
    faces seen from above, and how far its +z leans off vertical."""
    rot = trimesh.transformations.euler_matrix(*body.lidar[2], axes="sxyz")[:3, :3]
    x_axis, z_axis = rot[:, 0], rot[:, 2]
    yaw = round(float(np.degrees(np.arctan2(x_axis[1], x_axis[0]))), 3)
    axes = {
        0.0: "(+x forward, +y left, +z up)",
        -90.0: "turned 90 degrees right (+x right, +y forward, +z up)",
        90.0: "turned 90 degrees left (+x left, +y back, +z up)",
        180.0: "turned around (+x back, +y right, +z up)",
        -180.0: "turned around (+x back, +y right, +z up)",
    }
    heading = axes.get(
        yaw, f"turned {abs(yaw):g} degrees {'left' if yaw > 0 else 'right'} (+z up)"
    )
    lean = float(np.degrees(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))
    if lean < 1e-6:
        tilt = "level"
    else:
        # Which way the top leans, in the parent's frame.
        fwd, left = float(z_axis[0]), float(z_axis[1])
        if abs(left) < 1e-9:
            side = "front down" if fwd > 0 else "front up"
        elif abs(fwd) < 1e-9:
            side = "left side down" if left > 0 else "right side down"
        else:
            side = f"toward {np.degrees(np.arctan2(left, fwd)):.0f} degrees"
        tilt = f"tilted {round(lean, 3):g} degrees {side}"
    return LIDAR_NOTE.format(heading=heading, tilt=tilt)


def _header(variant: Variant) -> str:
    """The generated file's header comment."""
    body = variant.body
    head_note = PAN_TILT_HEAD_NOTE if variant.head else HEAD_CAMERA_NOTE
    gripper = (
        "With the parcel gripper (AxolConfig.gripper = parcel): a fixed jaw "
        "and a plate hinged on it, "
        + (
            "a ZED X Nano on each wrist (the grippers, plates, mounts and "
            "cameras are fit_parcel_nano's, from the gripper's CAD). "
            if variant.nano_wrists
            else "no wrist cameras. "
        )
        if variant.gripper == "parcel"
        else ""
    )
    model_note = MODEL_NOTE.format(
        body_joints=BODY_JOINTS_NOTE.get(body.key, "").format(
            lift_lowered=(
                f"{body.lift_spec[0] / len(body.lift_joints):g}"
                if body.lift_spec
                else ""
            )
        ),
        gripper_joints=variant.gripper_joints
        + (", and the head's pan and tilt" if variant.head else ""),
        ik=" ".join(
            (
                body.note,
                IK_SHAPES_NOTE,
                PLATE_IK_NOTE if variant.gripper == "parcel" else FINGER_IK_NOTE,
            )
        ),
        wrist_parts=variant.wrist_parts_note,
        sim=SIM_BODY_NOTE.get(body.key, ""),
    )
    derived = (
        f"Derived (scripts/build_urdfs.py, {'derive_head' if variant.head else 'derive'}) "
        f"from {variant.derived_from.name}. "
        if variant.derived_from is not None
        else ""
    )
    donor = (
        f"The body is the export's; the shoulder bar, head camera"
        f"{' and arms' if variant.nano_wrists else ', arms and grippers'} "
        f"(meshes, collision, masses and frames) are "
        f"{variant.donor.name}'s, since the export lacks some of them. "
        if variant.donor is not None
        else ""
    )
    note = (
        f"{body.title}. GENERATED by scripts/build_urdfs.py "
        "from the Onshape export; do not edit by hand. "
        + gripper
        + derived
        + donor
        + "Arm links, joints and "
        "joint frames are the classic axol.urdf's, so FK and gravity "
        "compensation match it exactly; joint limits and meshes are the "
        "export's. "
        + model_note
        + " "
        + (
            (
                NANO_MOUNT_NOTE
                if variant.wrist_camera == "zed_x_nano"
                else WRIST_CAMERA_NOTE
                if variant.wrist_cameras
                else NANO_CAMERA_NOTE
                if variant.nano_wrists
                else ""
            )
            + head_note
        )
        + (" " + _lidar_note(body) if body.lidar is not None else "")
    )
    header = "<!-- " + textwrap.fill(note, 76, subsequent_indent="     ") + "\n-->\n"
    return header


def write_urdf(
    out_path: Path,
    visuals: dict[str, list[tuple[str, tuple[float, ...], np.ndarray]]],
    ik_plan: dict[str, list[Spec]],
    sim_plan: dict[str, list[Spec]],
    limits: dict[str, tuple[float, float]],
    frames: Frames,
    cameras: dict[str, tuple[str, np.ndarray]],
    export: yourdfpy.URDF,
    lift_travel: float,
    lift_velocity: float,
    inertials: dict[str, tuple[float, np.ndarray, np.ndarray]],
    dynamics: dict[str, dict[str, float]],
) -> None:
    """The variant's one model: every moving part a joint, both collision
    sets, masses and drives (see MODEL_NOTE)."""
    tree = ET.parse(CLASSIC_URDF)
    robot = tree.getroot()
    robot.set("name", "assembly")
    links = {ln.get("name"): ln for ln in robot.findall("link")}
    centre = frames.jelly_center
    variant = frames.variant
    body = variant.body

    def link(name: str) -> None:
        links[name] = ET.SubElement(robot, "link", name=name)

    for name, parent in variant.all_extra_links.items():
        link(name)
        _joint(robot, f"{name}_0", "fixed", parent, name)
    for name in (*body.frame_links, *variant.all_moving, *cameras):
        link(name)
    for name, (parent, pose) in cameras.items():
        _joint(robot, f"{name}_0", "fixed", parent, name, pose)
        if "_wrist_nano_" in name:
            nano_visuals(links[name])
    if body.lidar is not None:
        parent, xyz, rpy = body.lidar
        pose = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
        pose[:3, 3] = xyz
        link(LIDAR_LINK)
        _joint(robot, f"{LIDAR_LINK}_0", "fixed", parent, LIDAR_LINK, pose)

    # A body the torso rides on: world -> (planar base ->) the body's base
    # link -> lift stages -> the torso root (the classic tree). At every
    # body joint's zero, "root" is the world origin.
    if body.lift_links:
        base_link = body.lift_links[0]
        # The base and the floor sit the measured rise lower under the torso
        # than the export has them (Body.lift_rise).
        lowered = np.array([0.0, 0.0, body.lift_rise])
        link("world")
        if frames.floor is not None:
            link(FLOOR_LINK)
            floor = frames.floor.copy()
            floor[:3, 3] -= lowered
            _joint(robot, f"{FLOOR_LINK}_0", "fixed", "world", FLOOR_LINK, floor)
        if body.planar:
            for name in ("base_x_link", "base_y_link"):
                link(name)
            travel = (-BASE_TRAVEL, BASE_TRAVEL)
            planar = SIM_LIMITS["base"]
            _joint(
                robot,
                "base_x",
                "prismatic",
                "world",
                "base_x_link",
                _translation(centre - lowered),
                np.array([1.0, 0, 0]),
                travel,
                effort_velocity=planar,
            )
            _joint(
                robot,
                "base_y",
                "prismatic",
                "base_x_link",
                "base_y_link",
                None,
                np.array([0, 1.0, 0]),
                travel,
                effort_velocity=planar,
            )
            _joint(
                robot,
                "base_yaw",
                "revolute",
                "base_y_link",
                base_link,
                None,
                np.array([0, 0, 1.0]),
                (-2 * np.pi, 2 * np.pi),
                effort_velocity=SIM_LIMITS["base_yaw"],
            )
        else:
            _joint(
                robot,
                f"{base_link}_0",
                "fixed",
                "world",
                base_link,
                _translation(centre - lowered),
            )
        stages = list(zip(body.lift_links, body.lift_links[1:]))
        # Each stage rises its share of the measured rise (Body.lift_rise).
        rise = np.array([0.0, 0.0, body.lift_rise / len(stages)])
        for k, (parent, child) in enumerate(stages):
            _joint(
                robot,
                "lift" if k == 0 else f"lift_{k + 1}",
                "prismatic",
                parent,
                child,
                _translation(-centre + rise) if child == "root" else _translation(rise),
                np.array([0, 0, -1.0]),
                (0.0, lift_travel),
                mimic="lift" if k else None,
                effort_velocity=(SIM_LIMITS["lift"][0], lift_velocity),
            )
    elif frames.floor is not None:
        link(FLOOR_LINK)
        _joint(robot, f"{FLOOR_LINK}_0", "fixed", "root", FLOOR_LINK, frames.floor)

    for name, moving in variant.all_moving.items():
        joint = export.joint_map[moving.export_joint]
        pose = frames.relative(moving.parent, name)
        if name.startswith("wheel_"):
            _joint(
                robot,
                moving.export_joint,
                "continuous",
                moving.parent,
                name,
                pose,
                joint.axis,
                effort_velocity=SIM_LIMITS["wheel"],
            )
        elif joint.type == "revolute":
            # The parcel gripper's hinged plate: the export's range as is.
            _joint(
                robot,
                f"{name}_joint",
                "revolute",
                moving.parent,
                name,
                pose,
                joint.axis,
                (float(joint.limit.lower), float(joint.limit.upper)),
                effort_velocity=SIM_LIMITS["plate"],
            )
        else:
            # Fingers: 0 = the export's pose, from the export's closed end
            # over the gripper's travel, positive opening (an export that
            # opens toward negative gets its axis flipped).
            axis = np.asarray(joint.axis, dtype=float)
            lo, hi = finger_range(float(joint.limit.lower), float(joint.limit.upper))
            if abs(hi) < abs(lo):
                axis, lo, hi = -axis, -hi, -lo
            lo, hi = round(lo, 6) + 0.0, round(hi, 6) + 0.0  # no -0.0
            _joint(
                robot,
                f"{name}_joint",
                "prismatic",
                moving.parent,
                name,
                pose,
                axis,
                (lo, hi),
                mimic=f"{moving.mimic}_joint" if moving.mimic else None,
                effort_velocity=SIM_LIMITS["finger"],
            )

    virtual = {"base_x_link", "base_y_link"} & set(links)
    for name, element in links.items():
        for tag in ("visual", "collision", "ik_collision", "inertial"):
            for el in element.findall(tag):
                element.remove(el)
        if name in inertials:
            _inertial(element, *inertials[name])
        elif name in virtual:
            _inertial(element, _VIRTUAL_MASS, np.zeros(3), np.eye(3) * 1e-6)
        for path, rgba, offset in visuals.get(name, []):
            vis = ET.SubElement(element, "visual")
            ET.SubElement(vis, "origin", xyz=_fmt(offset), rpy="0 0 0")
            geom = ET.SubElement(vis, "geometry")
            ET.SubElement(geom, "mesh", filename=path, scale="1 1 1")
            mat = ET.SubElement(
                vis, "material", name="c_" + "_".join(f"{c:g}" for c in rgba)
            )
            ET.SubElement(mat, "color", rgba=" ".join(f"{c:g}" for c in rgba))
        for spec in sim_plan.get(name, []):
            _collision(element, "collision", spec)
        # Not URDF: importers ignore it; IK collides these instead.
        for spec in ik_plan.get(name, []):
            _collision(element, "ik_collision", spec)
    if variant.donor is not None:
        graft(robot, links, variant)
    for joint in robot.findall("joint"):
        lim = limits.get(joint.get("name", ""))
        if lim is not None:
            joint.find("limit").set("lower", f"{lim[0]:.4f}")
            joint.find("limit").set("upper", f"{lim[1]:.4f}")
        dyn = dynamics.get(joint.get("name", ""))
        if dyn is not None:
            ET.SubElement(
                joint,
                "dynamics",
                damping=f"{dyn['damping']:g}",
                friction=f"{dyn['friction']:g}",
            )
            # Not URDF: importers ignore it, so the gains travel with the
            # model and are applied as position-drive gains after import.
            ET.SubElement(
                joint,
                "drive",
                stiffness=f"{dyn['stiffness']:g}",
                damping=f"{dyn['drive_damping']:g}",
            )
    ET.indent(tree, space="    ")
    xml = ET.tostring(robot, encoding="unicode")
    header = _header(variant)
    out_path.write_text(header + xml + "\n")
    print(f"wrote {out_path.relative_to(REPO)}")


def graft(robot: ET.Element, links: dict[str, ET.Element], variant: Variant) -> None:
    """Fill every link above the body from ``variant.donor``: its visuals,
    collision, IK shapes and mass, and the links and joints only the donor
    has (the grippers' plates, the head camera's frames)."""
    donor = ET.parse(variant.donor).getroot()
    body = variant.body.links
    children = {j.find("child").get("link") for j in robot.findall("joint")}
    for theirs in donor.findall("link"):
        name = theirs.get("name")
        if name in body:
            continue
        if name not in links:
            links[name] = ET.SubElement(robot, "link", name=name)
        ours = links[name]
        for tag in ("visual", "collision", "ik_collision", "inertial"):
            for el in ours.findall(tag):
                ours.remove(el)
        for el in theirs:
            ours.append(copy.deepcopy(el))
    for joint in donor.findall("joint"):
        child = joint.find("child").get("link")
        if child not in body and child not in children:
            robot.append(copy.deepcopy(joint))
    print(f"took the links above the body from {variant.donor.name}")


def _lowest(export: yourdfpy.URDF, export_dir: Path, frames: Frames) -> float:
    """The body's lowest point (its wheels' bottoms) in the classic root
    frame, every joint at zero."""
    variant = frames.variant
    owner = groups(export, variant.all_anchors)
    lowest = np.inf
    for link_name, link in export.link_map.items():
        if owner.get(link_name) not in variant.body.anchors.values():
            continue
        pose = frames.tf @ export.get_transform(link_name, export.base_link)
        for vis in link.visuals:
            origin = vis.origin if vis.origin is not None else np.eye(4)
            pts = trimesh.transform_points(
                _mesh(export_dir, vis.geometry.mesh.filename).vertices, pose @ origin
            )
            lowest = min(lowest, float(pts[:, 2].min()))
    return lowest


def build(args: argparse.Namespace, export_dir: Path) -> None:
    """Every URDF of one export (its gripper's Variant)."""
    urdfs = sorted((export_dir / "urdf").glob("*.urdf"))
    if len(urdfs) != 1:
        raise SystemExit(f"expected one URDF under {export_dir / 'urdf'}")
    classic = _load(CLASSIC_URDF)
    export = _load(urdfs[0])
    body = next(b for b in BODIES if b.matches(export))
    if body.lift_joints:
        export = _raised_zero(urdfs[0], body.lift_joints)
    found = [v for v in VARIANTS if v.body is body and v.marker in export.link_map]
    if len(found) != 1:
        raise SystemExit(f"{export_dir}: not a known body and gripper's export")
    variant = found[0]
    print(f"== {export_dir} ({body.title}, {variant.gripper} gripper)")
    tf, sg = align(classic, export)
    check_equivalent(classic, export, tf, sg, variant)
    lift_travel = check_lift(export, body.lift_joints, body.lift_travel)
    lift_velocity = SIM_LIMITS["lift"][1]
    if body.lift_spec is not None:
        stages = len(body.lift_joints)
        if abs(lift_travel - body.lift_spec[0] / stages) > 1e-3:
            raise SystemExit(
                f"the export's lift stages travel {lift_travel:.4f} m, not "
                f"{body.lift_spec[0] / stages:.4f} m (Body.lift_spec)"
            )
        lift_travel = body.lift_spec[0] / stages
        lift_velocity = body.lift_spec[1] / stages
        print(
            f"lift: {stages} stage(s) of {lift_travel:.3f} m "
            f"at {lift_velocity:g} m/s (spec)"
        )
    limits = export_limits(export, sg)
    for name, (lo, hi) in limits.items():
        old = classic.joint_map[name].limit
        mark = (
            ""
            if (round(old.lower, 4), round(old.upper, 4)) == (lo, hi)
            else "  <- changed"
        )
        print(f"  {name:12s} [{lo:+.4f}, {hi:+.4f}]{mark}")
    frames = Frames(classic, export, tf, variant)
    if body.base_on_floor:
        # The base's frame (and the lift's) sits on the floor it drives on,
        # under the wheels, wherever the export puts its root.
        frames.jelly_center[2] = _lowest(export, export_dir, frames)
    visuals, pieces, in_root = build_meshes(
        export,
        export_dir,
        frames,
        args.min_part_mm,
        args.visual_faces,
        args.visual_tolerance_mm * 1e-3,
        args.loose_tolerance_mm * 1e-3,
    )
    if body.floor:
        # Under the export root, at the body's lowest point (the wheels' or
        # casters' bottoms).
        owner = groups(export, variant.all_anchors)
        mine = [
            pts for n, pts in in_root.items() if owner.get(n) in body.anchors.values()
        ]
        frames.floor = _translation(frames.jelly_center)
        frames.floor[2, 3] = float(np.vstack(mine)[:, 2].min())
    cameras = camera_frames(in_root, frames)
    col = Collision(frames, pieces, export)
    ik_plan = collision_plan("ik", col)
    sim_plan = collision_plan("sim", col)
    report("ik", ik_plan)
    report("sim", sim_plan)
    write_urdf(
        variant.output,
        visuals,
        ik_plan,
        sim_plan,
        limits,
        frames,
        cameras,
        export,
        lift_travel,
        lift_velocity,
        sim_inertials(col, sim_plan),
        sim_dynamics(),
    )
    if body.lift_sections:
        draw_hidden_lift(variant.output)
    if body.wheel_wells:
        cut_wheel_wells(variant.output)
    if variant.nano_wrists:
        fit_parcel_nano(variant)


# -- the lift's hidden sections ---------------------------------------------------


def _lengthened(section: trimesh.Trimesh, length: float) -> trimesh.Trimesh:
    """The ``length`` (m) of a lift section that follows on below its bottom
    end: each post's end face, carried straight down."""
    bottom = float(section.vertices[:, 2].min())
    on_end = np.abs(section.vertices[:, 2] - bottom) < 1e-5
    end = section.submesh([np.all(on_end[section.faces], axis=1)], append=True)
    posts = []
    for face in end.split(only_watertight=False):
        post = trimesh.convex.convex_hull(
            np.vstack([face.vertices, face.vertices - [0.0, 0.0, length]])
        )
        if not np.isclose(post.volume, face.area * length, rtol=1e-3):
            raise SystemExit("a lift section's end is not convex")
        posts.append(post)
    if not posts:
        raise SystemExit("a lift section has no flat end")
    return trimesh.util.concatenate(posts)


def draw_hidden_lift(path: Path) -> None:
    """Draw the part of each lift section that stays inside the section below
    (``Body.lift_sections``), in a generated URDF.

    The export's sections end where they meet with the lift fully raised in
    CAD, so a lift that rises further (``Body.lift_rise``) would be drawn in
    separate pieces. Each section gets a second visual,
    ``<link>_hidden.stl``: its own posts carried on down, in its own colour,
    to :data:`LIFT_OVERLAP` inside the section below at the top of the
    travel. Only drawn: collision, masses and joints stay as they are.
    Running it again replaces what it added."""
    variant = next(
        (v for v in (*VARIANTS, *DERIVED) if v.output == path.resolve()), None
    )
    if variant is None or not variant.body.lift_sections:
        raise SystemExit(f"{path}: not a generated URDF with hidden lift sections")
    body = variant.body
    length = body.lift_rise / len(body.lift_joints) + LIFT_OVERLAP
    root = _parse_generated(variant.output)
    links = {ln.get("name"): ln for ln in root.findall("link")}
    for name in body.lift_sections:
        link = links[name]
        ref = f"{variant.mesh_subdir}/{name}_hidden.stl"
        for vis in link.findall("visual"):
            if vis.find("geometry/mesh").get("filename") == ref:
                link.remove(vis)
        (section,) = link.findall("visual")  # one colour, so one mesh
        mesh = trimesh.load(
            URDF_DIR / section.find("geometry/mesh").get("filename"), force="mesh"
        )
        _lengthened(mesh, length).export(URDF_DIR / ref)
        hidden = copy.deepcopy(section)
        hidden.find("geometry/mesh").set("filename", ref)
        link.insert(list(link).index(section) + 1, hidden)
    print(f"lift: drew {length * 1e3:.0f} mm more of {', '.join(body.lift_sections)}")
    _write_generated(variant, root)


# -- the deck's wheel wells -------------------------------------------------------

# The deck's physics hulls once cut_wheel_wells has split it.
DECK_PIECES = ("deck_body", "deck_top")


def _deck_file(piece: str) -> str:
    return f"jelly__{piece}_collision.stl"


def _cut(
    hull: trimesh.Trimesh, planes: list[tuple[tuple[float, ...], tuple[float, ...]]]
) -> trimesh.Trimesh:
    """The part of a convex ``hull`` on the normal's side of every
    ``(normal, point)`` plane."""
    for normal, point in planes:
        hull = hull.slice_plane(point, normal).convex_hull
    # In a fixed order, so the same shape always writes the same file.
    corners = np.unique(np.round(hull.vertices, 6), axis=0)
    return trimesh.PointCloud(corners).convex_hull


def cut_wheel_wells(path: Path) -> None:
    """Split the deck's hull (``<collision>``) in a generated URDF so the
    wheels turn clear of it (``Body.wheel_wells``).

    The wheels sit inside the deck's outline, so one hull over the deck
    swallows them, and a simulator that lets a link touch its parent jams
    them. ``deck_top`` keeps the whole outline above the wheels, and
    ``deck_body`` is the deck below it with its corners cut back behind them.
    Masses and IK shapes stay those of the whole deck. Running it again
    changes nothing."""
    variant = next(
        (v for v in (*VARIANTS, *DERIVED) if v.output == path.resolve()), None
    )
    if variant is None or variant.body.wheel_wells is None:
        raise SystemExit(f"{path}: not a generated URDF with wheel wells")
    corner, roof = variant.body.wheel_wells
    root = _parse_generated(variant.output)
    jelly = next(ln for ln in root.findall("link") if ln.get("name") == "jelly")
    files = {_deck_file(piece) for piece in ("deck", *DECK_PIECES)}
    old = [
        col
        for col in jelly.findall("collision")
        if Path(col.find("geometry/mesh").get("filename")).name in files
    ]
    # Next to the deck's hull, which may be another variant's (share_subdir).
    folder = Path(old[0].find("geometry/mesh").get("filename")).parent
    deck = trimesh.util.concatenate(
        [
            trimesh.load(
                URDF_DIR / col.find("geometry/mesh").get("filename"), force="mesh"
            )
            for col in old
        ]
    ).convex_hull
    cuts = {
        "deck_body": [
            ((0.0, 0.0, -1.0), (0.0, 0.0, roof)),
            *(
                ((-x, -y, 0.0), (x * corner, 0.0, 0.0))
                for x in (1, -1)
                for y in (1, -1)
            ),
        ],
        "deck_top": [((0.0, 0.0, 1.0), (0.0, 0.0, roof))],
    }
    at = list(jelly).index(old[0])
    template = copy.deepcopy(old[0])
    for col in old:
        jelly.remove(col)
    for i, piece in enumerate(DECK_PIECES):
        ref = (folder / _deck_file(piece)).as_posix()
        _cut(deck, cuts[piece]).export(URDF_DIR / ref)
        col = copy.deepcopy(template)
        col.find("geometry/mesh").set("filename", ref)
        jelly.insert(at + i, col)
    _write_generated(variant, root)


def drop_whole_decks() -> None:
    """Delete the decks' uncut hulls that no URDF uses. Run it after every
    export is built: a later one may reuse an earlier one's hull."""
    urdfs = [path.read_text() for path in URDF_DIR.glob("*.urdf")]
    for variant in VARIANTS:
        ref = f"{variant.mesh_subdir}/{_deck_file('deck')}"
        if variant.body.wheel_wells and not any(ref in text for text in urdfs):
            (URDF_DIR / ref).unlink(missing_ok=True)


# -- refit ----------------------------------------------------------------------


def _origin_pose(element: ET.Element | None) -> np.ndarray:
    """An ``<origin>`` element's pose (identity if absent)."""
    pose = np.eye(4)
    if element is not None:
        pose = trimesh.transformations.euler_matrix(
            *(float(v) for v in element.get("rpy", "0 0 0").split()), axes="sxyz"
        )
        pose[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return pose


# Links of earlier IK models that the fitted shapes replace: the Jelly deck
# and Owl foot plate strips (refit_ik also drops the parallel gripper's
# FINGER_LINKS, which collide on the fingers' own links).
_LEGACY_IK_LINKS = frozenset(
    (*(f"deck_{i}" for i in range(3)), *(f"foot_{i}" for i in range(6)))
)


def refit_ik(path: Path, only: frozenset[str] | None = None) -> None:
    """Rewrite a generated URDF's IK collision as its
    :func:`ik_primitive_plan`, fitted to the file's own part hulls
    (``<collision>``), without the Onshape export. Everything else in the
    file is left as it is, except the links the plan adds or drops (strips
    become one link per part; the parallel gripper's ``*_fingers`` link
    goes) and the header. ``only``: the links whose shapes change (all of
    them if None)."""
    if path.resolve() == CLASSIC_URDF:
        refit_classic_ik()
        return
    variant = next(
        (
            v
            for v in (*VARIANTS, *DERIVED, *HEAD_VARIANTS)
            if v.output == path.resolve()
        ),
        None,
    )
    if variant is None:
        raise SystemExit(f"{path}: not a generated URDF")
    if variant.head:
        # Its shapes are the fixed-head model's, but the head's (head_sweep).
        raise SystemExit(f"{path}: refit {variant.derived_from.name}, then run --head")
    text = path.read_text()
    root = ET.fromstring(text[text.index("-->") + 4 :])

    # Every part hull in the file, by the piece it was built from (see
    # Collision.hull: "<link>__<pieces>_collision.stl", or "<link>_collision.stl"
    # for a link's own part).
    hulls: dict[str, tuple[str, trimesh.Trimesh]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            stem = Path(mesh.get("filename")).name.removesuffix("_collision.stl")
            piece = stem.split("__", 1)[1] if "__" in stem else stem
            hull = trimesh.load(path.parent / mesh.get("filename"), force="mesh")
            hulls[piece] = (
                name,
                hull.apply_transform(_origin_pose(col.find("origin"))),
            )

    if variant.body.wheel_wells and "deck" not in hulls:
        # IK's box goes around the whole deck (see cut_wheel_wells).
        cut = [hulls[piece] for piece in DECK_PIECES]
        whole = trimesh.util.concatenate([hull for _, hull in cut]).convex_hull
        hulls["deck"] = (cut[0][0], whole)

    # The links the plan adds and drops.
    dropped = set(_LEGACY_IK_LINKS)
    if variant.gripper == "parallel":
        dropped |= set(FINGER_LINKS)
    names = {ln.get("name") for ln in root.findall("link")}
    added = {n: p for n, p in variant.all_extra_links.items() if n not in names}
    for el in list(root):
        if el.tag == "link" and el.get("name") in dropped:
            root.remove(el)
        elif el.tag == "joint" and el.find("child").get("link") in dropped:
            root.remove(el)
    anchor = next(i for i, el in enumerate(root) if el.tag == "joint")
    for name, parent in added.items():
        root.insert(anchor, ET.Element("link", name=name))
        joint = ET.Element("joint", name=f"{name}_0", type="fixed")
        ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=name)
        root.insert(anchor + 1, joint)
        anchor += 2
    full = yourdfpy.URDF.load(
        io.StringIO(ET.tostring(root, encoding="unicode")),
        build_collision_scene_graph=False,
        load_meshes=False,
        mesh_dir=str(path.parent),
    )
    full.update_cfg({n: 0.0 for n in full.actuated_joint_names})

    def hulls_of(link: str, pieces: tuple[str, ...]) -> list[trimesh.Trimesh]:
        out = []
        for piece in pieces:
            owner, hull = hulls[piece]
            to_link = np.linalg.inv(full.get_transform(link)) @ full.get_transform(
                owner
            )
            out.append(hull.copy().apply_transform(to_link))
        return out

    plan = ik_primitive_plan(*variant_ik_parts(variant), hulls_of, full.get_transform)
    if variant.gripper == "parcel":
        for side in ("left", "right"):
            plate, gripper = f"{side}_plate", f"{side}_gripper"
            joint = full.joint_map[f"{plate}_joint"]

            def at(angle: float, plate=plate, gripper=gripper, joint=joint):
                cfg = {n: 0.0 for n in full.actuated_joint_names}
                cfg[joint.name] = angle
                full.update_cfg(cfg)
                return np.linalg.inv(full.get_transform(gripper)) @ full.get_transform(
                    plate
                )

            plan[f"{side}_fingers"] = [
                plate_sweep(
                    hulls_of(plate, (plate,))[0].vertices,
                    at,
                    (float(joint.limit.lower), float(joint.limit.upper)),
                )
            ]
        full.update_cfg({n: 0.0 for n in full.actuated_joint_names})
    for link in root.findall("link"):
        name = link.get("name")
        if only is not None and name not in only:
            continue
        for el in link.findall("ik_collision"):
            link.remove(el)
        for spec in plan.get(name, []):
            _collision(link, "ik_collision", spec)
    ET.indent(root, space="    ")
    path.write_text(_header(variant) + ET.tostring(root, encoding="unicode") + "\n")
    report(path.name, plan)
    print(f"refit {path.resolve().relative_to(REPO)}")


# The classic model's body links (it has no head-camera mount).
CLASSIC_BODY = {"base": ("base",), "s1": ("s1",)}


def refit_classic_ik() -> None:
    """Add IK shapes (:func:`ik_primitive_plan`) to the classic ``axol.urdf``,
    fitted to its collision meshes: the column (base), the shoulder bar (s1)
    and each arm part, its gripper with the fingers as the export placed
    them. Only the ``<ik_collision>`` elements change; the rest of the file
    (the Onshape export this script builds on) stays byte for byte."""
    text = CLASSIC_URDF.read_text()
    text = re.sub(r"\n[ \t]*<ik_collision>.*?</ik_collision>", "", text, flags=re.S)
    urdf = yourdfpy.URDF.load(
        io.StringIO(text), build_collision_scene_graph=False, load_meshes=False
    )
    urdf.update_cfg({n: 0.0 for n in urdf.actuated_joint_names})

    def hulls_of(link: str, pieces: tuple[str, ...]) -> list[trimesh.Trimesh]:
        out = []
        for piece in pieces:
            for col in urdf.link_map[piece].collisions:
                name = Path(col.geometry.mesh.filename).name
                mesh = trimesh.load(URDF_DIR / "meshes" / name, force="mesh")
                pose = np.eye(4) if col.origin is None else np.asarray(col.origin)
                to_link = np.linalg.inv(urdf.get_transform(link)) @ urdf.get_transform(
                    piece
                )
                out.append(mesh.convex_hull.apply_transform(to_link @ pose))
        return out

    plan = ik_primitive_plan(CLASSIC_BODY, _ARM_PARTS, hulls_of, urdf.get_transform)
    for name, specs in plan.items():
        link = ET.Element("link")
        for spec in specs:
            _collision(link, "ik_collision", spec)
        ET.indent(link, space="    ", level=1)
        block = "".join(
            "        " + ET.tostring(el, encoding="unicode").rstrip() + "\n"
            for el in link
        )
        # Before the link's closing tag.
        match = re.search(
            rf'<link name="{re.escape(name)}">.*?(\n[ \t]*</link>)', text, flags=re.S
        )
        if match is None:
            raise SystemExit(f"axol.urdf: no link {name}")
        at = match.start(1) + 1
        text = text[:at] + block + text[at:]
    CLASSIC_URDF.write_text(text)
    report(CLASSIC_URDF.name, plan)
    print(f"refit {CLASSIC_URDF.relative_to(REPO)}")


# The ZED X Nano wrist mount (zed_x_nano_wrist_mount.py, a build123d model
# of the ZED X One S mount's gripper plate with a shelf for the Nano; the
# mount in use is its 35 degree one, zed_x_nano_wrist_mount_35deg). Its
# frame: x across the gripper, y out of the plate's back face, z up the
# plate, in mm; in a gripper's frame (both grippers carry the One S the
# same way) that is x = x, y = -z, z = y - 45.3 mm.
NANO_SUBDIR = "meshes/nano"
NANO_PART_TO_GRIPPER = np.array(
    [
        [1e-3, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1e-3, 0.0],
        [0.0, 1e-3, 0.0, -0.0453],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# The first mount (a 25 degree shelf, NANO_SHELF_ON_AXIS) put the Nano's
# optical centre on the One S's optical axis, this far in front of the One
# S's (its report: "optical centre vs One S: 7.9 mm forward along the view
# axis, same height and pitch"), upright, so its image is the One S's turned
# no further. That holds with the ZED SDK's automatic image flip forced off
# (gst_zed, zed_sdk): left on Auto, the SDK turns a Nano's image half a turn
# at the rest pose and takes the "left" image from its other sensor. Fitting
# a Nano's depth at the rest pose (flip off) to the robot's own body and the
# floor: 96% of the points within 1.5 cm after a fit of at most 7 degrees.
NANO_LENS_ALONG_AXIS_M = 0.00789
# Half the Nano's baseline: its left lens is this far to the image's left
# of its optical centre (ZED convention: the right lens at +x of the left).
NANO_HALF_BASELINE_M = 0.009
# The shelf the Nano bolts to (44 x 30.35 mm, its two M3 holes 12.74 mm
# behind its front face), as (tilt degrees, top, front) in the mount's
# frame (mm): tilted about x, its top face is the plane n . p = top and its
# front face f . p = front, with n = (0, -sin, cos) and f = (0, -cos, -sin)
# of the tilt. The tilt is the Nano's pitch toward the fingers. Every mount
# has the same shelf, so the Nano sits on each the same way, and the lens's
# frame on the mount in use is the first mount's (above) carried from that
# mount's shelf to this one's (nano_shelf_move).
NANO_SHELF_ON_AXIS = (25.0, 68.0048, -4.7239)
NANO_SHELF = (35.0, 64.0044, -13.5970)
# How far (mm) a mount's shelf may sit from NANO_SHELF before --derive
# refuses the mount's mesh: the lens frame would be wrong for that mount.
NANO_SHELF_TOLERANCE_MM = 0.05
# What --derive reads from the mount's folder (the part and the Stereolabs
# camera placed on it, both in the mount's frame, mm), and what it writes.
# The 35 degree mount's part is its zed_x_nano_wrist_mount_35deg.stl, and
# its placed camera is the first mount's, moved from that mount's shelf to
# this one's (_shelf_frame of each, as in nano_shelf_move, in mm).
NANO_SOURCES = {
    "wrist_mount": "out/zed_x_nano_wrist_mount.stl",
    "wrist_camera": "refs/placed-zed-x-nano.stl",
}
# Largest deviation from the CAD of each simplified mesh (m): the mount's
# edge shows in wrist images, the camera's own body never does.
NANO_TOLERANCE = {"wrist_mount": 3e-4, "wrist_camera": 1e-3}
NANO_COLORS = {
    "wrist_mount": (0.82, 0.82, 0.8, 1.0),
    "wrist_camera": (0.1, 0.1, 0.1, 1.0),
}


def nano_lens_in_one_s() -> np.ndarray:
    """The Nano's left lens frame in the One S's optical frame (the image's
    flip forced off): upright, the left lens on the One S's -x side."""
    out = np.eye(4)
    out[:3, 3] = (-NANO_HALF_BASELINE_M, 0.0, NANO_LENS_ALONG_AXIS_M)
    return out


def _shelf_axes(tilt_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """A shelf's normal and its direction out of its front face (mount frame)."""
    tilt = np.radians(tilt_deg)
    return (
        np.array([0.0, -np.sin(tilt), np.cos(tilt)]),
        np.array([0.0, -np.cos(tilt), -np.sin(tilt)]),
    )


def _shelf_frame(tilt_deg: float, top: float, front: float) -> np.ndarray:
    """A shelf's frame in the mount's frame (mm): the origin on its top face's
    front edge at x = 0, x across, y back along the shelf, z its normal."""
    normal, forward = _shelf_axes(tilt_deg)
    out = np.eye(4)
    out[:3, 1] = -forward
    out[:3, 2] = normal
    out[:3, 3] = top * normal + front * forward
    return out


def nano_shelf_move() -> np.ndarray:
    """What carries the Nano from the first mount's shelf to the shelf of the
    mount in use, in a gripper's frame (m)."""
    move = _shelf_frame(*NANO_SHELF) @ np.linalg.inv(_shelf_frame(*NANO_SHELF_ON_AXIS))
    return NANO_PART_TO_GRIPPER @ move @ np.linalg.inv(NANO_PART_TO_GRIPPER)


def check_nano_shelf(mount: trimesh.Trimesh) -> None:
    """Stop unless ``mount`` (in its own frame, mm) has its shelf at
    :data:`NANO_SHELF`: the lens frame is placed from those numbers."""
    tilt, top, front = NANO_SHELF
    normal, forward = _shelf_axes(tilt)
    facing = mount.face_normals @ normal > 0.9995
    on_top = facing & (
        np.abs(mount.triangles_center @ normal - top) < NANO_SHELF_TOLERANCE_MM
    )
    area = float(mount.area_faces[on_top].sum())
    if area < 1000.0:
        raise SystemExit(
            f"the mount has no {tilt:g} degree shelf at {top} mm "
            f"({area:.0f} mm2 of it): update NANO_SHELF for this mount"
        )
    edge = float((mount.vertices[np.unique(mount.faces[on_top])] @ forward).max())
    if abs(edge - front) > NANO_SHELF_TOLERANCE_MM:
        raise SystemExit(
            f"the mount's shelf ends at {edge:.4f} mm, not {front}: "
            "update NANO_SHELF for this mount"
        )


def nano_meshes(mount_dir: Path | None) -> dict[str, trimesh.Trimesh]:
    """The Nano mount's meshes in a gripper's frame (m): the part, the
    camera, and their hull. From ``mount_dir`` when given (written to
    :data:`NANO_SUBDIR`), else the ones already there."""
    out_dir = URDF_DIR / NANO_SUBDIR
    if mount_dir is None:
        meshes = {
            name: trimesh.load(out_dir / f"{name}.stl", force="mesh")
            for name in NANO_SOURCES
        }
        in_mount_frame = meshes["wrist_mount"].copy()
        in_mount_frame.apply_transform(np.linalg.inv(NANO_PART_TO_GRIPPER))
        check_nano_shelf(in_mount_frame)
    else:
        meshes = {}
        for name, rel in NANO_SOURCES.items():
            mesh = trimesh.load(mount_dir / rel, force="mesh")
            if name == "wrist_mount":
                check_nano_shelf(mesh)
            mesh.apply_transform(NANO_PART_TO_GRIPPER)
            mesh, error = _decimate(mesh, 2000, NANO_TOLERANCE[name])
            print(f"nano {name}: {len(mesh.faces)} faces, {error * 1e3:.2f} mm off")
            meshes[name] = mesh
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, mesh in meshes.items():
            mesh.export(out_dir / f"{name}.stl")
    meshes["hull"] = trimesh.util.concatenate(list(meshes.values())).convex_hull
    if mount_dir is not None:
        for side in ("left", "right"):
            meshes["hull"].export(out_dir / f"{side}_wrist_camera_collision.stl")
    return meshes


def _parse_generated(path: Path) -> ET.Element:
    text = path.read_text()
    return ET.fromstring(text[text.index("-->") + 4 :])


def _write_generated(variant: Variant, root: ET.Element) -> None:
    ET.indent(root, space="    ")
    xml = ET.tostring(root, encoding="unicode")
    variant.output.write_text(_header(variant) + xml + "\n")
    print(f"wrote {variant.output.relative_to(REPO)}")


def derive_on_jelly_v2(variant: Variant) -> None:
    """A gripper on Jelly v2 from Jelly v2's model with the other gripper:
    its body (and the lidar), and every link above it from the donor."""
    root = _parse_generated(variant.derived_from)
    donor = {ln.get("name") for ln in ET.parse(variant.donor).getroot().findall("link")}
    keep = variant.body.links | donor | {LIDAR_LINK, FLOOR_LINK}
    # The parcel gripper's wrist cameras: the donor's take their place.
    keep -= set(PARCEL_ON_JELLY_V2.extra_links)
    gone = {ln.get("name") for ln in root.findall("link")} - keep
    for el in list(root):
        if el.tag == "link" and el.get("name") in gone:
            root.remove(el)
        elif el.tag == "joint" and el.find("child").get("link") in gone:
            root.remove(el)
    print(f"dropped {sorted(gone)}")
    graft(root, {ln.get("name"): ln for ln in root.findall("link")}, variant)
    _write_generated(variant, root)


def derive_nano(variant: Variant, meshes: dict[str, trimesh.Trimesh]) -> None:
    """A parallel-gripper model with the ZED X Nano wrist mount: each
    ``<side>_wrist_camera`` link's meshes and hull are the mount's, its
    optical frame moves to the Nano's left lens on the mount's shelf
    (:func:`nano_shelf_move`), and ``<side>_wrist_nano_left_optical`` (what
    the 3D scene reads wrist depth from) is the same frame."""
    root = _parse_generated(variant.derived_from)
    links = {ln.get("name"): ln for ln in root.findall("link")}
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    for side in ("left", "right"):
        name = f"{side}_wrist_camera"
        to_gripper = _origin_pose(joints[name].find("origin"))
        if not np.allclose(to_gripper, np.eye(4)):
            raise SystemExit(f"{name} is not at {side}_gripper's frame")
        link = links[name]
        for el in link.findall("visual") + link.findall("collision"):
            link.remove(el)
        anchor = (
            list(link).index(link.find("inertial"))
            if link.find("inertial") is not None
            else 0
        )
        for part in NANO_SOURCES:
            vis = ET.Element("visual")
            ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
            geom = ET.SubElement(vis, "geometry")
            ET.SubElement(
                geom, "mesh", filename=f"{NANO_SUBDIR}/{part}.stl", scale="1 1 1"
            )
            rgba = NANO_COLORS[part]
            mat = ET.SubElement(
                vis, "material", name="c_" + "_".join(f"{c:g}" for c in rgba)
            )
            ET.SubElement(mat, "color", rgba=" ".join(f"{c:g}" for c in rgba))
            link.insert(anchor + 1, vis)
            anchor += 1
        col = ET.Element("collision")
        ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(
            ET.SubElement(col, "geometry"),
            "mesh",
            filename=f"{NANO_SUBDIR}/{side}_wrist_camera_collision.stl",
            scale="1 1 1",
        )
        link.insert(anchor + 1, col)
        optical = joints[f"{side}_wrist_camera_optical"]
        pose = (
            nano_shelf_move()
            @ _origin_pose(optical.find("origin"))
            @ nano_lens_in_one_s()
        )
        origin = optical.find("origin")
        origin.set("xyz", _fmt(pose[:3, 3]))
        origin.set("rpy", _fmt(_rpy(pose[:3, :3])))
        nano = f"{side}_wrist_nano_left_optical"
        if nano not in links:
            at = list(root).index(optical)
            root.insert(at, ET.Element("link", name=nano))
            _joint(root, f"{nano}_0", "fixed", name, nano, pose)
    _write_generated(variant, root)
    refit_ik(variant.output)


def derive(mount_dir: Path | None) -> None:
    """Every model in :data:`DERIVED`, in order (the Nano models of Jelly v2
    need its parallel-gripper model first)."""
    meshes = nano_meshes(mount_dir)
    for variant in DERIVED:
        if variant.wrist_camera == "zed_x_nano":
            derive_nano(variant, meshes)
        else:
            derive_on_jelly_v2(variant)


# -- the parcel gripper that carries a ZED X Nano ----------------------------------
#
# The gripper's own CAD ("Parcel Gripper", a STEP file from Onshape, mm) has
# the jaw, plate and motor, the mount for the Nano and the camera on it. It is
# the left gripper. The right one is its mirror image: its motors close the
# other way (robot.config.gripper_close_direction), its export is the mirror
# of the left's, and its Nano sits where the mirrored mount puts it. The
# camera is the same part on both, so it is turned into place, never mirrored.

PARCEL_NANO_SUBDIR = "meshes/parcel_nano"
# The CAD in the left gripper's frame. The bracket the gripper bolts to (the
# wrist's, left_w2_0.stl) is the same part in both, and lines up within
# 0.006 mm (median) this way.
PARCEL_CAD_TO_GRIPPER = np.array(
    [
        [1e-3, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1e-3, -0.028264],
        [0.0, 1e-3, 0.0, 0.088671],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# The hinge (the gripper motor's axis) is 0.4 mm from where the Jelly model has
# it, in the left gripper's x (m); its y and z agree within 0.01 mm.
PARCEL_HINGE_X = -0.011092
# How far (degrees) the CAD's plate stands open from the joint's zero, where
# its blade is parallel to the gripper's z.
PARCEL_CAD_PLATE_DEG = 44.475
# How far (m, in the left gripper's +x) the Nano's mount and camera sit from
# where the STEP file has them: the complete robot's export (the pan/tilt head's,
# HEAD_EXPORT_PARTS) has the same mount with the same camera pitch, 5 mm
# further across the gripper on both sides.
PARCEL_MOUNT_SHIFT_X = 0.005
# The solids used, each by its volume (cm3) and centroid (mm), since the
# file's parts have no names. Fasteners and the wrist's own parts are left out.
PARCEL_CAD_SOLIDS: dict[str, tuple[tuple[float, tuple[float, float, float]], ...]] = {
    "jaw": ((104.725, (11.7, -137.4, -22.5)), (14.234, (33.0, -105.1, -28.4))),
    "motor": (
        (87.746, (-11.1, -128.7, -30.8)),
        (5.259, (-9.3, -129.3, -7.8)),
        (5.768, (-11.1, -128.7, -48.0)),
    ),
    "plate": ((40.463, (-14.0, -153.9, -43.1)),),
    "mount": ((12.999, (-8.9, -116.3, 11.7)),),
    # Front and rear case, face, connector and the two lenses.
    "camera": (
        (10.920, (-13.2, -140.8, 19.4)),
        (5.920, (-10.4, -124.5, 26.7)),
        (0.802, (-15.0, -150.9, 15.6)),
        (0.735, (-9.7, -120.6, 28.5)),
        (1.350, (-5.1, -146.7, 18.1)),
        (1.350, (-22.9, -143.5, 18.1)),
    ),
    # Each lens's field of view: its planes meet at the projection centre.
    "left_view": ((2975.062, (-23.4, -250.1, -25.5)),),
    "right_view": ((2975.062, (-41.1, -247.0, -25.5)),),
}
_MIRROR_X = np.diag([-1.0, 1.0, 1.0, 1.0])


def _frame_pose(xyz: tuple[float, ...], rpy: tuple[float, ...]) -> np.ndarray:
    pose = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")
    pose[:3, 3] = xyz
    return pose


def _parcel_camera_turn() -> np.ndarray:
    """What carries the camera from the left gripper's mount to the right's."""
    left, right = (_frame_pose(*NANO_WRIST_FRAMES[side]) for side in ("left", "right"))
    return right @ np.linalg.inv(left)


def _parcel_plate_frame(side: str) -> np.ndarray:
    """The plate link's frame in its gripper's, as in the model on Jelly but
    on the CAD's hinge."""
    joints = ET.parse(PARCEL.output).getroot().findall("joint")
    joint = next(j for j in joints if j.get("name") == f"{side}_plate_joint")
    pose = _origin_pose(joint.find("origin"))
    pose[0, 3] = PARCEL_HINGE_X if side == "left" else -PARCEL_HINGE_X
    return pose


def _step_solids(path: Path) -> list[tuple[float, np.ndarray, Callable]]:
    """Every solid of a STEP file as (volume cm3, centroid mm,
    mesh(tolerance mm)), in the file's frame (mm)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    def mesh(solid, tolerance: float) -> trimesh.Trimesh:
        BRepMesh_IncrementalMesh(solid, tolerance, False, 4 * tolerance, True)
        vertices: list[tuple[float, float, float]] = []
        faces: list[tuple[int, int, int]] = []
        walk = TopExp_Explorer(solid, TopAbs_FACE)
        while walk.More():
            face = TopoDS.Face_s(walk.Current())
            at = TopLoc_Location()
            part = BRep_Tool.Triangulation_s(face, at)
            if part is not None:
                base = len(vertices) - 1  # OCC counts from 1
                for i in range(1, part.NbNodes() + 1):
                    p = part.Node(i).Transformed(at.Transformation())
                    vertices.append((p.X(), p.Y(), p.Z()))
                step = -1 if face.Orientation() == TopAbs_REVERSED else 1
                for i in range(1, part.NbTriangles() + 1):
                    faces.append(
                        tuple(base + k for k in part.Triangle(i).Get()[::step])
                    )
            walk.Next()
        return trimesh.Trimesh(np.array(vertices), np.array(faces))

    reader = STEPControl_Reader()
    if int(reader.ReadFile(str(path))) != 1:
        raise SystemExit(f"{path}: not a readable STEP file")
    reader.TransferRoots()
    out = []
    walk = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
    while walk.More():
        solid = TopoDS.Solid_s(walk.Current())
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        c = props.CentreOfMass()
        out.append(
            (
                props.Mass() / 1e3,
                np.array([c.X(), c.Y(), c.Z()]),
                lambda tolerance, solid=solid: mesh(solid, tolerance),
            )
        )
        walk.Next()
    return out


def _view_apex(view: trimesh.Trimesh) -> np.ndarray:
    """Where the four side planes of a lens's field-of-view solid meet."""
    planes = sorted(view.facets, key=lambda f: -view.area_faces[f].sum())[1:5]
    normals = np.array([view.face_normals[f[0]] for f in planes])
    offsets = [view.face_normals[f[0]] @ view.triangles_center[f[0]] for f in planes]
    return np.linalg.lstsq(normals, np.array(offsets), rcond=None)[0]


def parcel_nano_meshes(step: Path) -> None:
    """Write :data:`PARCEL_NANO_SUBDIR` from the gripper's STEP file: per side
    the gripper (jaw, wrist cover and motor), plate, Nano mount and camera, and
    the hulls they collide as. The grippers, plates and mounts are the CAD's
    and its mirror image; the camera is moved as it is."""
    solids = _step_solids(step)
    parts: dict[str, list[trimesh.Trimesh]] = {}
    for role, wanted in PARCEL_CAD_SOLIDS.items():
        for volume, centroid in wanted:
            found = [
                mesh
                for v, c, mesh in solids
                if abs(v - volume) < 0.01 and np.abs(c - centroid).max() < 0.1
            ]
            if len(found) != 1:
                raise SystemExit(
                    f"{step}: {len(found)} solids match the {role} "
                    f"({volume} cm3): update PARCEL_CAD_SOLIDS for this file"
                )
            # The views fine: the lens's place comes from their planes.
            mesh = found[0](0.05 if role.endswith("view") else 0.2).apply_transform(
                PARCEL_CAD_TO_GRIPPER
            )
            if role not in ("jaw", "motor", "plate"):
                mesh.apply_translation((PARCEL_MOUNT_SHIFT_X, 0.0, 0.0))
            parts.setdefault(role, []).append(mesh)
    lens = _frame_pose(*NANO_WRIST_FRAMES["left"])
    for role, along_x in (("left_view", 0.0), ("right_view", 2 * NANO_HALF_BASELINE_M)):
        apex = _view_apex(parts[role][0])
        off = float(np.linalg.norm(apex - lens[:3, 3] - lens[:3, 0] * along_x))
        if off > 1e-4:
            raise SystemExit(
                f"{role} meets {off * 1e3:.2f} mm from NANO_WRIST_FRAMES: update it"
            )
    # The motor's and the camera's insides show nowhere, so each of their parts
    # is drawn as its outline.
    motor = trimesh.util.concatenate(parts["motor"]).convex_hull
    left_plate = _parcel_plate_frame("left")
    folded = np.linalg.inv(left_plate) @ trimesh.transformations.rotation_matrix(
        np.radians(-PARCEL_CAD_PLATE_DEG), (0.0, 1.0, 0.0), left_plate[:3, 3]
    )
    outlines = [part.convex_hull for part in parts["camera"]]
    # The jaw, plate and mount are drawn as meshed: simplifying their long
    # flat faces any further tears them.
    left = {
        "gripper": trimesh.util.concatenate(
            [*parts["jaw"], _decimate(motor, 250, 3e-4)[0]]
        ),
        "plate": parts["plate"][0].apply_transform(folded),
        "wrist_mount": parts["mount"][0],
        "wrist_camera": trimesh.util.concatenate(
            [_decimate(outline, 250, 1e-3)[0] for outline in outlines]
        ),
    }
    out_dir = URDF_DIR / PARCEL_NANO_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # A mirrored part keeps its link's frame, mirrored too, except the plate's,
    # whose axes are the same on both sides.
    to_right = {name: _MIRROR_X for name in left}
    to_right["plate"] = (
        np.linalg.inv(_parcel_plate_frame("right")) @ _MIRROR_X @ left_plate
    )
    to_right["wrist_camera"] = _parcel_camera_turn()
    right = {name: m.copy().apply_transform(to_right[name]) for name, m in left.items()}
    for side, meshes in (("left", left), ("right", right)):
        for name, mesh in meshes.items():
            print(f"parcel {side} {name}: {len(mesh.faces)} faces")
            stem = name if name.startswith("wrist") else f"{name}_0"
            mesh.export(out_dir / f"{side}_{stem}.stl")
        for name, drawn in (
            ("gripper", ("gripper",)),
            ("plate", ("plate",)),
            ("wrist_camera", ("wrist_mount", "wrist_camera")),
        ):
            points = np.vstack([meshes[part].vertices for part in drawn])
            snapped = np.unique(np.round(points / 2e-3) * 2e-3, axis=0)
            hull = trimesh.PointCloud(snapped).convex_hull
            hull.export(out_dir / f"{side}_{name}_collision.stl")


def _mesh_element(tag: str, ref: str, rgba: tuple[float, ...] | None) -> ET.Element:
    out = ET.Element(tag)
    ET.SubElement(out, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(out, "geometry"), "mesh", filename=ref, scale="1 1 1")
    if rgba is not None:
        name = "c_" + "_".join(f"{c:g}" for c in rgba)
        material = ET.SubElement(out, "material", name=name)
        ET.SubElement(material, "color", rgba=" ".join(f"{c:g}" for c in rgba))
    return out


def fit_parcel_nano(variant: Variant) -> None:
    """Put the gripper of :func:`parcel_nano_meshes` on a generated URDF: its
    jaw and plate in place of the donor's, the plate on its hinge, and the
    Nano's mount and camera on ``<side>_wrist_camera`` links (drawn, a hull for
    physics, a capsule for IK). The mount and camera take their share of
    wrist_3's mass out of ``<side>_w2``, so the wrist's total mass and CoM stay
    AxolConfig's. The left lens's optical frame goes where the camera has it
    (``NANO_WRIST_FRAMES``). Running it again changes nothing."""
    from almond_axol.robot.config import AxolConfig

    root = _parse_generated(variant.output)
    links = {ln.get("name"): ln for ln in root.findall("link")}
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    for side in ("left", "right"):
        camera, gripper = f"{side}_wrist_camera", f"{side}_gripper"
        if camera not in links:
            links[camera] = ET.Element("link", name=camera)
            root.insert(list(root).index(links[gripper]) + 1, links[camera])
            joint = ET.Element("joint", name=f"{camera}_0", type="fixed")
            ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(joint, "parent", link=gripper)
            ET.SubElement(joint, "child", link=camera)
            root.insert(list(root).index(joints[gripper]) + 1, joint)
            joints[camera] = joint
        hinge = joints[f"{side}_plate"].find("origin")
        hinge.set("xyz", _fmt(_parcel_plate_frame(side)[:3, 3]))
        color = links[gripper].find("visual/material/color").get("rgba")
        own = tuple(float(c) for c in color.split())
        looks = {
            "gripper": (("gripper_0", own),),
            "plate": (("plate_0", own),),
            "wrist_camera": tuple((p, NANO_COLORS[p]) for p in NANO_COLORS),
        }
        hulls = {}
        for part, drawn in looks.items():
            link = links[f"{side}_{part}"]
            for tag in ("inertial", "visual", "collision", "ik_collision"):
                for el in link.findall(tag):
                    link.remove(el)
            stem = f"{PARCEL_NANO_SUBDIR}/{side}"
            for mesh, rgba in drawn:
                link.append(_mesh_element("visual", f"{stem}_{mesh}.stl", rgba))
            ref = f"{stem}_{part}_collision.stl"
            link.append(_mesh_element("collision", ref, None))
            hulls[part] = trimesh.load(URDF_DIR / ref, force="mesh").convex_hull
        # As sim_inertials: wrist_3's mass and CoM, less the parts'.
        to_w2 = {"gripper": _origin_pose(joints[gripper].find("origin"))}
        for part in ("plate", "wrist_camera"):
            origin = joints[f"{side}_{part}"].find("origin")
            to_w2[part] = to_w2["gripper"] @ _origin_pose(origin)
        wrist = getattr(AxolConfig(), side).wrist_3
        rest = float(wrist.mass)
        moment = rest * np.asarray(wrist.com, dtype=float)
        for part, mass in variant.wrist_parts.items():
            com = hulls[part].center_mass
            tensor = _hull_inertia(hulls[part], mass, com)
            _inertial(links[f"{side}_{part}"], mass, com, tensor)
            rest -= mass
            moment -= mass * trimesh.transform_points(com[None], to_w2[part])[0]
        w2 = links[f"{side}_w2"]
        ref = w2.find("collision/geometry/mesh").get("filename")
        hull = trimesh.load(URDF_DIR / ref, force="mesh").convex_hull
        w2.remove(w2.find("inertial"))
        _inertial(w2, rest, moment / rest, _hull_inertia(hull, rest, moment / rest))
        lens = f"{side}_wrist_nano_left_optical"
        pose = _frame_pose(*NANO_WRIST_FRAMES[side])
        origin = joints[lens].find("origin")
        origin.set("xyz", _fmt(pose[:3, 3]))
        origin.set("rpy", _fmt(_rpy(pose[:3, :3])))
        optical = links[lens]
        for el in optical.findall("visual"):
            optical.remove(el)
        nano_visuals(optical)
    _write_generated(variant, root)
    refit_ik(
        variant.output,
        frozenset(
            f"{side}_{part}"
            for side in ("left", "right")
            for part in ("gripper", "wrist_camera", "fingers")
        ),
    )


# -- the motorized head -------------------------------------------------------------
#
# The export of Axol on Jelly v2 with the pan/tilt head has the neck (part_5,
# turned by the pan motor in the shoulder bar) and the head's shell (surface_1,
# tilted by the motor in the neck). The shoulder bar and the arms are the same
# as every other export's.

HEAD_SUBDIR = "meshes/head"
# The export's part and joint for each of the head's links.
HEAD_EXPORT_PARTS = {
    "neck": ("part_5", "revolute_7"),
    "shell": ("surface_1", "revolute_8"),
}
# The pan axis where it leaves the shoulder bar, and the tilt axis, in the
# torso's frame (m, +x forward, +z up) with the head straight ahead.
HEAD_PAN_AT = np.array([-0.00745, 0.0, 0.9211])
HEAD_TILT_AT = np.array([0.00255, 0.0, 0.9931])
# The CAD draws the shell with its face leaning this far down (degrees), where
# its tilt runs from -53 to +47. The head driver's zero is the face level, so
# the same stops read -60 and +40 (almond_axol.robot.head.STOPS_DEG).
HEAD_CAD_TILT_DEG = -7.0
# ESTIMATE: the head camera's left lens and half its baseline, in the tilt
# link's frame. The CAD has no camera in the shell: this puts a ZED X Mini
# behind the middle of its face.
HEAD_LENS = np.array([0.077, 0.025, 0.038])
# Masses (kg), ESTIMATES: the neck with the tilt motor, the shell with the
# camera.
HEAD_MASSES = {"neck": 0.4, "shell": 0.6}
HEAD_COLORS = {"neck": (0.302, 0.302, 0.302, 1.0), "shell": (0.82, 0.82, 0.8, 1.0)}
HEAD_EFFORT_VELOCITY = (7.0, 3.0)


def _tilted(degrees: float) -> np.ndarray:
    """The head's tilt as a transform about the tilt axis: positive is up."""
    return trimesh.transformations.rotation_matrix(
        np.radians(degrees), (0.0, -1.0, 0.0)
    )


def head_meshes(export_dir: Path) -> None:
    """Write :data:`HEAD_SUBDIR` from the head's export: the neck and the shell
    in their links' frames, and the hulls they collide as."""
    export = _load(next((export_dir / "urdf").glob("*.urdf")))
    tf, _ = align(_load(CLASSIC_URDF), export)
    _zero(export)
    at = {"neck": HEAD_PAN_AT, "shell": HEAD_TILT_AT}
    out_dir = URDF_DIR / HEAD_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (part, joint_name) in HEAD_EXPORT_PARTS.items():
        here = (tf @ export.get_transform(part, export.base_link))[:3, 3]
        # Where along the tilt axis the CAD puts its joint says nothing.
        apart = (here - at[name]) * (1.0, 0.0 if name == "shell" else 1.0, 1.0)
        off = float(np.linalg.norm(apart))
        if off > 5e-4:
            raise SystemExit(
                f"the head's {joint_name} is at {np.round(here, 5)}, "
                f"{off * 1e3:.2f} mm from where the generator has it"
            )
        limit = export.joint_map[joint_name].limit
        print(f"head {name}: {np.degrees([limit.lower, limit.upper]).round(1)} degrees")
        pose = np.linalg.inv(_translation(at[name]))
        if name == "shell":
            pose = _tilted(-HEAD_CAD_TILT_DEG) @ pose
        meshes = []
        for visual in export.link_map[part].visuals:
            mesh = _mesh(export_dir, visual.geometry.mesh.filename)
            to_root = tf @ export.get_transform(part, export.base_link)
            if visual.origin is not None:
                to_root = to_root @ visual.origin
            meshes.append(mesh.copy().apply_transform(pose @ to_root))
        mesh, error = _decimate(trimesh.util.concatenate(meshes), 2000, 1e-3)
        print(f"head {name}: {len(mesh.faces)} faces, {error * 1e3:.2f} mm off")
        mesh.export(out_dir / f"{name}.stl")
        snapped = np.unique(np.round(mesh.vertices / 2e-3) * 2e-3, axis=0)
        hull = trimesh.PointCloud(snapped).convex_hull
        hull.export(out_dir / f"{name}_collision.stl")


def head_sweep(neck: np.ndarray, shell: np.ndarray) -> Spec:
    """The smallest upright capsule on the pan axis, in the neck's frame, over
    the neck and the shell (their points, each in its link's frame) at every
    tilt. Panning turns it about its axis, so it covers every pan too."""
    from almond_axol.robot.head import STOPS_DEG

    to_neck = HEAD_TILT_AT - HEAD_PAN_AT
    points = [neck]
    for tilt in np.arange(STOPS_DEG["tilt"][0], STOPS_DEG["tilt"][1] + 1, 5.0):
        points.append(trimesh.transform_points(shell, _tilted(tilt)) + to_neck)
    pts = np.vstack(points)
    radial, z = np.hypot(pts[:, 0], pts[:, 1]), pts[:, 2]
    best = None
    for radius in np.arange(radial.max(), radial.max() + 0.05, 5e-4):
        # How far past an end of the straight section a point may be.
        past = np.sqrt(np.maximum(radius**2 - radial**2, 0.0))
        top, bottom = float((z - past).max()), float((z + past).min())
        length = max(top - bottom, 0.0)
        if length == 0.0:
            top = bottom = (top + bottom) / 2.0
        volume = np.pi * radius**2 * (length + 4.0 / 3.0 * radius)
        if best is None or volume < best[0]:
            best = (volume, radius, length, (top + bottom) / 2.0)
    _, radius, length, middle = best
    # An almost round sweep still needs a straight section to be a cylinder.
    return (
        "cylinder",
        _ceil(radius + _IK_PAD),
        max(_ceil(length), 1e-3),
        np.array([0.0, 0.0, middle]),
        "0 0 0",
    )


def derive_head(variant: Variant) -> None:
    """A generated model with the motorized head: the fixed camera and its
    bracket (the ``head`` link's parts) give way to the neck, which pans, and
    the shell on it (``head_tilt``) carries the head camera's frames."""
    from almond_axol.robot.head import JOINT_NAMES, STOPS_DEG

    root = _parse_generated(variant.derived_from)
    links = {ln.get("name"): ln for ln in root.findall("link")}
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    full = yourdfpy.URDF.load(
        io.StringIO(ET.tostring(root, encoding="unicode")),
        build_collision_scene_graph=False,
        load_meshes=False,
        mesh_dir=str(URDF_DIR),
    )
    _zero(full)
    head = links["head"]
    for el in list(head):
        head.remove(el)
    tilt_link = ET.Element("link", name="head_tilt")
    root.insert(list(root).index(head) + 1, tilt_link)
    points = {}
    for name, link in (("neck", head), ("shell", tilt_link)):
        mesh = f"{HEAD_SUBDIR}/{name}.stl"
        link.append(_mesh_element("visual", mesh, HEAD_COLORS[name]))
        ref = f"{HEAD_SUBDIR}/{name}_collision.stl"
        link.append(_mesh_element("collision", ref, None))
        hull = trimesh.load(URDF_DIR / ref, force="mesh").convex_hull
        points[name] = hull.vertices
        mass, com = HEAD_MASSES[name], hull.center_mass
        _inertial(link, mass, com, _hull_inertia(hull, mass, com))
    _collision(head, "ik_collision", head_sweep(points["neck"], points["shell"]))
    # After the links, in place of the fixed joint.
    at = list(root).index(joints["head"])
    parent = joints["head"].find("parent").get("link")
    root.remove(joints["head"])
    tail = list(root)[at:]
    for el in tail:
        root.remove(el)
    s1 = full.get_transform(parent, "root")
    for axis, name_parent, child, pose, turn in (
        (
            "pan",
            parent,
            "head",
            np.linalg.inv(s1) @ _translation(HEAD_PAN_AT),
            (0.0, 0.0, 1.0),
        ),
        (
            "tilt",
            "head",
            "head_tilt",
            _translation(HEAD_TILT_AT - HEAD_PAN_AT),
            (0.0, -1.0, 0.0),
        ),
    ):
        _joint(
            root,
            JOINT_NAMES[axis],
            "revolute",
            name_parent,
            child,
            pose,
            np.array(turn),
            tuple(np.radians(STOPS_DEG[axis])),
            effort_velocity=HEAD_EFFORT_VELOCITY,
        )
    for el in tail:
        root.append(el)
    for lens, side in (("left", 1.0), ("right", -1.0)):
        joint = joints[f"head_camera_{lens}_optical"]
        pose = _translation(HEAD_LENS * np.array([1.0, side, 1.0]))
        # Looking forward: +z ahead, +x right, +y down.
        pose[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        joint.find("parent").set("link", "head_tilt")
        origin = joint.find("origin")
        origin.set("xyz", _fmt(pose[:3, 3]))
        origin.set("rpy", _fmt(_rpy(pose[:3, :3])))
    _write_generated(variant, root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "export_dirs",
        type=Path,
        nargs="*",
        help="Onshape exports (each contains urdf/ and meshes/), one per "
        "gripper; the parallel gripper's first, since the others reuse its "
        "body meshes",
    )
    ap.add_argument("--min-part-mm", type=float, default=15.0)
    ap.add_argument("--visual-faces", type=int, default=2000)
    ap.add_argument(
        "--visual-tolerance-mm",
        type=float,
        default=0.3,
        help="largest deviation from the CAD of the grippers' visual meshes "
        "(what the wrist cameras see)",
    )
    ap.add_argument(
        "--loose-tolerance-mm",
        type=float,
        default=1.0,
        help="largest deviation from the CAD of every other visual mesh",
    )
    ap.add_argument(
        "--refit-ik",
        type=Path,
        nargs="+",
        default=[],
        metavar="URDF",
        help="refit these URDFs' IK collision from their own part hulls "
        "instead of building from exports (see refit_ik)",
    )
    ap.add_argument(
        "--hidden-lift",
        type=Path,
        nargs="+",
        default=[],
        metavar="URDF",
        help="redraw the hidden part of these URDFs' lift sections instead of "
        "building from exports (see draw_hidden_lift)",
    )
    ap.add_argument(
        "--wheel-wells",
        type=Path,
        nargs="+",
        default=[],
        metavar="URDF",
        help="cut room for the wheels into these URDFs' deck hulls instead of "
        "building from exports (see cut_wheel_wells)",
    )
    ap.add_argument(
        "--parcel-nano",
        action="store_true",
        help="put the parcel gripper that carries a ZED X Nano on Jelly v2's "
        "parcel model, instead of building from exports (see fit_parcel_nano)",
    )
    ap.add_argument(
        "--parcel-cad",
        type=Path,
        metavar="STEP",
        help="with --parcel-nano: that gripper's STEP file, to refresh "
        f"{PARCEL_NANO_SUBDIR} from",
    )
    ap.add_argument(
        "--derive",
        action="store_true",
        help="make the models in DERIVED from the generated ones: the parallel "
        "gripper on Jelly v2, and the ZED X Nano wrist mount models",
    )
    ap.add_argument(
        "--nano-mount",
        type=Path,
        metavar="DIR",
        help="with --derive: the Nano wrist mount's folder (with out/ and "
        f"refs/), to refresh {NANO_SUBDIR} from",
    )
    ap.add_argument(
        "--head",
        action="store_true",
        help="make the models with the motorized pan/tilt head from the "
        "generated ones (see derive_head)",
    )
    ap.add_argument(
        "--head-export",
        type=Path,
        metavar="DIR",
        help="with --head: the Onshape export of the robot with that head, to "
        f"refresh {HEAD_SUBDIR} from",
    )
    args = ap.parse_args()
    if not (
        args.export_dirs
        or args.refit_ik
        or args.hidden_lift
        or args.wheel_wells
        or args.parcel_nano
        or args.derive
        or args.head
    ):
        ap.error(
            "give Onshape exports, --refit-ik, --hidden-lift or --wheel-wells "
            "URDFs, --parcel-nano, --derive or --head"
        )
    for export_dir in args.export_dirs:
        build(args, export_dir)
    for path in args.refit_ik:
        refit_ik(path)
    for path in args.hidden_lift:
        draw_hidden_lift(path)
    for path in args.wheel_wells:
        cut_wheel_wells(path)
    if args.parcel_nano:
        if args.parcel_cad is not None:
            parcel_nano_meshes(args.parcel_cad)
        fit_parcel_nano(PARCEL_ON_JELLY_V2)
    if args.derive:
        derive(args.nano_mount)
    if args.head:
        if args.head_export is not None:
            head_meshes(args.head_export)
        for variant in HEAD_VARIANTS:
            derive_head(variant)
    if args.export_dirs or args.wheel_wells or args.derive:
        drop_whole_decks()


if __name__ == "__main__":
    main()
