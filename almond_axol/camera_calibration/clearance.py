"""What the arms keep clear of during the calibration's own moves: the table
top, the robot's body (its column, lift plate and head with its camera) and,
once the board has been taped on one, the wall in front of the robot.

Every arm part is its URDF ``<ik_collision>`` cylinder covered by a chain of
spheres along its axis, so gaps are measured from the parts' surfaces, not
their joint centres. The body parts are their URDF boxes. The table is a
plane at ``table_z`` in ``root``. A wall is the plane of the board taped on
it: every arm part keeps in front of it (on the robot's side), as above the
table.

A part that rests closer to a body part than the margin (the upper arm
hangs next to the column) only has to keep its rest gap less 1 cm there.
The shoulder mounts (``s2``, ``s3``) sit on the body by design and aren't
checked against it.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..recording.mcap.urdf_tree import rpy_matrix

# Gaps (m) to the table: every arm part's surface, and the tool point.
TABLE_PARTS_M = 0.10
TABLE_TOOL_M = 0.06
# Gaps (m) to a wall in front of the robot: every arm part's surface, and the
# tool point. The same as to the table.
WALL_PARTS_M = TABLE_PARTS_M
WALL_TOOL_M = TABLE_TOOL_M
# Gap (m) from every arm part's surface to the head (camera and mount), and
# to the rest of the body.
HEAD_M = 0.10
BODY_M = 0.05
# The body's links, where the URDF has them.
BODY_LINKS = ("head", "base", "s1", "lift_plate", "foot")
HEAD_LINKS = ("head",)
_SHOULDER_MOUNTS = ("_s2", "_s3")
# Parts the table check leaves out: the shoulder mounts and the upper arm,
# which hang beside the cart below the table's height (the table is known by
# its height only, not by where its edge is).
_NOT_OVER_TABLE = ("_s2", "_s3", "_e1")


@dataclass(frozen=True)
class Sphere:
    """A sphere in a link's frame."""

    link: str
    center: np.ndarray  # (3,)
    radius: float


@dataclass(frozen=True)
class Box:
    """A box in a link's frame."""

    link: str
    pose: np.ndarray  # 4x4: the box's centre and axes in the link frame
    half: np.ndarray  # (3,) half extents


def _origin(el: ET.Element | None) -> np.ndarray:
    pose = np.eye(4)
    if el is None:
        return pose
    xyz = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    pose[:3, :3] = rpy_matrix(*rpy)
    pose[:3, 3] = xyz
    return pose


def _cylinder_spheres(
    link: str, pose: np.ndarray, radius: float, length: float
) -> list[Sphere]:
    """Spheres along a cylinder's axis (its local z) that cover it."""
    count = max(1, math.ceil(length / max(radius, 1e-3)))
    covering = float(np.hypot(radius, length / (2 * count)))
    return [
        Sphere(link, pose[:3, :3] @ np.array([0.0, 0.0, z]) + pose[:3, 3], covering)
        for z in np.linspace(-length / 2, length / 2, count + 1)
    ]


def shapes(xml: str) -> dict[str, list[Sphere | Box]]:
    """Each link's ``<ik_collision>`` shapes: boxes as boxes, cylinders as
    chains of spheres, spheres as spheres."""
    out: dict[str, list[Sphere | Box]] = {}
    for link in ET.fromstring(xml).findall("link"):
        name = link.get("name") or ""
        for col in link.findall("ik_collision"):
            pose = _origin(col.find("origin"))
            geom = col.find("geometry")
            if geom is None or not len(geom):
                continue
            g = geom[0]
            found = out.setdefault(name, [])
            if g.tag == "box":
                size = np.array([float(v) for v in (g.get("size") or "0 0 0").split()])
                found.append(Box(name, pose, size / 2.0))
            elif g.tag in ("cylinder", "capsule"):
                found.extend(
                    _cylinder_spheres(
                        name,
                        pose,
                        float(g.get("radius") or 0.0),
                        float(g.get("length") or 0.0),
                    )
                )
            elif g.tag == "sphere":
                found.append(Sphere(name, pose[:3, 3], float(g.get("radius") or 0.0)))
    return out


def wall_planes(boards: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(point, normal)`` for each board on a wall (its pose in root): the
    board's plane, its normal out of the printed side, toward the robot."""
    return [
        (np.asarray(b, float)[:3, 3].copy(), -np.asarray(b, float)[:3, 2].copy())
        for b in boards
    ]


class Clearance:
    """An arm pose's gaps to the table, the body and any walls, against what
    each part needs.

    ``walls`` are boards taped on a wall, each as its pose in ``root``: see
    :func:`wall_planes`.
    """

    def __init__(
        self,
        kin: object,
        table_z: float,
        *,
        table_parts_m: float = TABLE_PARTS_M,
        table_tool_m: float = TABLE_TOOL_M,
        head_m: float = HEAD_M,
        body_m: float = BODY_M,
        walls: Sequence[np.ndarray] = (),
        wall_parts_m: float = WALL_PARTS_M,
        wall_tool_m: float = WALL_TOOL_M,
    ) -> None:
        self.kin = kin
        self.tree = kin.tree  # type: ignore[attr-defined]
        self.base = kin.base  # type: ignore[attr-defined]
        self.table_z = table_z
        self.table_parts_m = table_parts_m
        self.table_tool_m = table_tool_m
        self.walls = wall_planes(walls)
        self.wall_parts_m = wall_parts_m
        self.wall_tool_m = wall_tool_m
        found = shapes(self.tree.xml)
        # The body's shapes in the base frame, each with its margin: boxes,
        # and spheres (the motorized head's) as boxes of no size with a radius.
        self.body: list[tuple[np.ndarray, np.ndarray, float]] = []
        rounds: list[float] = []
        for link in BODY_LINKS:
            if not self.tree.has_link(link):
                continue
            in_base = self.tree.fk(self.base, link, {})
            margin = head_m if link in HEAD_LINKS else body_m
            for s in found.get(link, []):
                if isinstance(s, Box):
                    self.body.append((in_base @ s.pose, s.half, margin))
                    rounds.append(0.0)
                else:
                    pose = np.eye(4)
                    pose[:3, 3] = s.center
                    self.body.append((in_base @ pose, np.zeros(3), margin))
                    rounds.append(s.radius)
        self._box_round = np.array(rounds)
        self.parts: dict[str, list[Sphere]] = {
            side: [
                s
                for link, shapes_ in found.items()
                if link.startswith(f"{side}_") and self.tree.has_link(link)
                for s in shapes_
                if isinstance(s, Sphere)
            ]
            for side in ("left", "right")
        }
        # Per side: the joints from the base to each part's link, in an
        # order where a link's parent comes first, and the arrays the gap
        # sums run over.
        self._chains: dict[str, list[tuple[str, str, object]]] = {}
        self._link_index: dict[str, np.ndarray] = {}
        self._local: dict[str, np.ndarray] = {}
        self._radius: dict[str, np.ndarray] = {}
        self._mounted: dict[str, np.ndarray] = {}
        self._near_shoulder: dict[str, np.ndarray] = {}
        for side, parts in self.parts.items():
            steps: dict[str, tuple[str, str, object]] = {}
            for s in parts:
                for joint in self.tree.path(self.base, s.link):
                    steps.setdefault(joint.child, (joint.parent, joint.child, joint))
            self._chains[side] = list(steps.values())
            self._local[side] = np.array([s.center for s in parts]).reshape(-1, 3)
            self._radius[side] = np.array([s.radius for s in parts])
            self._mounted[side] = np.array(
                [s.link.endswith(_SHOULDER_MOUNTS) for s in parts], dtype=bool
            )
            self._near_shoulder[side] = np.array(
                [s.link.endswith(_NOT_OVER_TABLE) for s in parts], dtype=bool
            )
        self._box_rot = np.array([pose[:3, :3] for pose, _, _ in self.body]).reshape(
            -1, 3, 3
        )
        self._box_pos = np.array([pose[:3, 3] for pose, _, _ in self.body]).reshape(
            -1, 3
        )
        self._box_half = np.array([half for _, half, _ in self.body]).reshape(-1, 3)
        # What each part keeps from each body box: the margin, or its rest
        # gap less 1 cm when it rests closer than that.
        self.need: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            rest = {n: 0.0 for n in kin.joints[side]}  # type: ignore[attr-defined]
            gaps = self._body_gaps(side, self._centers(side, rest))
            margins = np.array([m for _, _, m in self.body])
            self.need[side] = np.minimum(margins[None, :], gaps - 0.01)

    def _centers(self, side: str, q: Mapping[str, float]) -> np.ndarray:
        """The parts' sphere centres in the base frame: each link's pose
        found once, down the chain."""
        poses: dict[str, np.ndarray] = {self.base: np.eye(4)}
        for parent, child, joint in self._chains[side]:
            poses[child] = poses[parent] @ joint.transform(self.tree.value(joint, q))  # type: ignore[attr-defined]
        out = np.empty((len(self.parts[side]), 3))
        for i, s in enumerate(self.parts[side]):
            t = poses[s.link]
            out[i] = t[:3, :3] @ s.center + t[:3, 3]
        return out

    def _body_gaps(self, side: str, centers: np.ndarray) -> np.ndarray:
        """(parts, body boxes) surface gaps; a shoulder mount's are inf."""
        if not len(self.body):
            return np.zeros((len(centers), 0))
        # Each centre in each box's frame: (parts, boxes, 3).
        local = np.einsum(
            "bji,pbj->pbi", self._box_rot, centers[:, None, :] - self._box_pos[None]
        )
        outside = np.maximum(np.abs(local) - self._box_half[None], 0.0)
        gaps = (
            np.linalg.norm(outside, axis=2)
            - self._radius[side][:, None]
            - self._box_round[None]
        )
        gaps[self._mounted[side]] = np.inf
        return gaps

    def gaps(self, side: str, q: Mapping[str, float]) -> tuple[float, float, float]:
        """``(table_parts, table_tool, body)``: each gap less what it needs
        (m). Non-negative means clear."""
        centers = self._centers(side, q)
        radii = self._radius[side]
        table = ~self._near_shoulder[side]
        lowest = (
            float(np.min(centers[table, 2] - radii[table])) if table.any() else np.inf
        )
        tool = float(self.kin.tcp(side, q)[2, 3])  # type: ignore[attr-defined]
        body = self._body_gaps(side, centers) - self.need[side]
        return (
            lowest - self.table_z - self.table_parts_m,
            tool - self.table_z - self.table_tool_m,
            float(np.min(body)) if body.size else np.inf,
        )

    def wall_gap(self, side: str, q: Mapping[str, float]) -> float:
        """The smallest gap to any wall less what it needs (m); inf without
        walls. Non-negative means clear."""
        if not self.walls:
            return np.inf
        centers = self._centers(side, q)
        radii = self._radius[side]
        tool = self.kin.tcp(side, q)[:3, 3]  # type: ignore[attr-defined]
        worst = np.inf
        for point, normal in self.walls:
            parts = (centers - point) @ normal - radii - self.wall_parts_m
            tip = float((tool - point) @ normal) - self.wall_tool_m
            worst = min(worst, float(np.min(parts)) if len(parts) else np.inf, tip)
        return float(worst)

    def margin(self, side: str, q: Mapping[str, float]) -> float:
        """The smallest of :meth:`gaps` and :meth:`wall_gap`: non-negative
        means clear."""
        return min(*self.gaps(side, q), self.wall_gap(side, q))


class TableClearance:
    """The table (and any walls) only, measured at the wrist links' origins
    (6 cm) and the tool point (3 cm): the sim's synthetic sessions."""

    def __init__(
        self, kin: object, table_z: float, walls: Sequence[np.ndarray] = ()
    ) -> None:
        self.kin = kin
        self.table_z = table_z
        self.walls = wall_planes(walls)

    def margin(self, side: str, q: Mapping[str, float]) -> float:
        tree = self.kin.tree  # type: ignore[attr-defined]
        base = self.kin.base  # type: ignore[attr-defined]
        links = [
            tree.fk(base, link, q)[:3, 3]
            for link in (f"{side}_w0", f"{side}_w1", f"{side}_w2", f"{side}_gripper")
            if tree.has_link(link)
        ]
        tool = self.kin.tcp(side, q)[:3, 3]  # type: ignore[attr-defined]
        gaps = [p[2] - self.table_z - 0.06 for p in links]
        gaps.append(tool[2] - self.table_z - 0.03)
        for point, normal in self.walls:
            gaps += [float((p - point) @ normal) - 0.06 for p in links]
            gaps.append(float((tool - point) @ normal) - 0.03)
        return float(min(gaps))
