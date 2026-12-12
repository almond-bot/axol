"""URDF joint values for each gripper's opening, on any bundled model.

The robot reports each gripper as an opening from 0 (closed) to 1 (fully
open). The viewers and the scene's robot mask pose the URDF from it:

* **Parallel gripper**: two fingers slide on prismatic joints; the first
  (``<side>_finger_1_joint``) drives and the second mimics it. Which limit
  is closed differs between exports (Jelly's fingers meet at the lower
  limit, the Owl's, Ox Cart's and standalone's at the upper one), so it is
  measured once per URDF: the limit where the two fingers' hulls come
  together (:func:`finger_gap`).
* **Parcel gripper**: a plate hinged on a fixed jaw
  (``<side>_plate_joint``), 0 alongside the jaw (closed), turning half a
  turn to fold back along the wrist (fully open, its open stop).

A model with neither (the classic URDF) has no gripper joints.

Needs only the URDF and its meshes (yourdfpy and trimesh), not the IK
stack, so the scene worker can use it.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIDES = ("left", "right")


@dataclass(frozen=True)
class GripperJoints:
    """How one URDF's gripper joints follow the openings."""

    drivers: tuple[tuple[str, str, float, float], ...]
    """``(side, joint, closed, opened)`` per driven joint (rad or m)."""
    mimics: tuple[tuple[str, str, float, float], ...]
    """``(joint, source, multiplier, offset)``: joints that follow a driver."""

    def values(self, left: float | None, right: float | None) -> dict[str, float]:
        """URDF joint values for openings ``left`` / ``right`` (0 closed, 1
        open). A side whose opening is None or not finite is left out."""
        grip = {"left": left, "right": right}
        out: dict[str, float] = {}
        for side, joint, closed, opened in self.drivers:
            g = grip[side]
            if g is None or not math.isfinite(g):
                continue
            g = min(max(float(g), 0.0), 1.0)
            out[joint] = closed + g * (opened - closed)
        for joint, source, multiplier, offset in self.mimics:
            if source in out:
                out[joint] = out[source] * multiplier + offset
        return out

    def max_width(self, side: str) -> float | None:
        """How far apart ``side``'s fingers get when fully open (m), from
        touching at closed. None for a gripper without sliding fingers."""
        for s, joint, closed, opened in self.drivers:
            if s != side or "_finger_" not in joint:
                continue
            width = abs(opened - closed)
            for _mimic, source, multiplier, _offset in self.mimics:
                if source == joint:
                    width += abs(opened - closed) * abs(multiplier)
            return width
        return None


def finger_gap(full, root: Path, driver: str, q: float, side: str = "left") -> float:  # noqa: ANN001 - yourdfpy.URDF, imported lazily
    """How far apart ``side``'s fingers' part hulls are (centroid to
    centroid, m) with the finger joint ``driver`` at ``q``."""
    import trimesh

    cfg = {n: 0.0 for n in full.actuated_joint_names}
    cfg[driver] = q
    full.update_cfg(cfg)
    centres = []
    for link in (f"{side}_finger_1", f"{side}_finger_2"):
        pts = []
        for col in full.link_map[link].collisions:
            mesh = trimesh.load(root / col.geometry.mesh.filename, force="mesh")
            pose = np.eye(4) if col.origin is None else np.asarray(col.origin)
            pts.append(
                trimesh.transform_points(mesh.vertices, full.get_transform(link) @ pose)
            )
        centres.append(np.vstack(pts).mean(axis=0))
    full.update_cfg({n: 0.0 for n in full.actuated_joint_names})
    return float(np.linalg.norm(centres[0] - centres[1]))


@functools.cache
def gripper_joints(path: Path) -> GripperJoints:
    """The gripper joints of the URDF at ``path`` (cached per path)."""
    import yourdfpy

    path = Path(path)
    full = yourdfpy.URDF.load(
        str(path), build_collision_scene_graph=False, load_meshes=False
    )
    joints = full.joint_map
    drivers: list[tuple[str, str, float, float]] = []
    for side in SIDES:
        finger = joints.get(f"{side}_finger_1_joint")
        plate = joints.get(f"{side}_plate_joint")
        if finger is not None and finger.type == "prismatic" and finger.mimic is None:
            ends = (float(finger.limit.lower), float(finger.limit.upper))
            closed, opened = sorted(
                ends, key=lambda q: finger_gap(full, path.parent, finger.name, q, side)
            )
            drivers.append((side, finger.name, closed, opened))
        elif plate is not None and plate.limit is not None:
            # Closed alongside the jaw (0), open at the far end of its turn.
            ends = (float(plate.limit.lower), float(plate.limit.upper))
            drivers.append((side, plate.name, 0.0, max(ends, key=abs)))
    names = {joint for _, joint, _, _ in drivers}
    mimics = tuple(
        (
            j.name,
            j.mimic.joint,
            float(j.mimic.multiplier if j.mimic.multiplier is not None else 1.0),
            float(j.mimic.offset if j.mimic.offset is not None else 0.0),
        )
        for j in joints.values()
        if j.mimic is not None and j.mimic.joint in names
    )
    return GripperJoints(tuple(drivers), mimics)
