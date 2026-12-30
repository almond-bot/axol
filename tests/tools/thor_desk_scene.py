"""Build ``tests/data/thor_desk_scene.npz`` from a head-camera capture.

The capture is one ZED X Mini depth frame (``thor_depth.npz`` and its
``.json``: ``depth_<serial>`` in metres, K) from Axol on Jelly v2 parked
against a desk, lift at 89.8%. It is fused the way the scene worker fuses a
frame (:class:`~almond_axol.scene.voxels.ChunkedScene`, the robot masked
out, the camera placed by the URDF), and the occupied cells are kept with a
coarse copy of the depth for the agent's overhead image::

    uv run python tests/tools/thor_desk_scene.py DATA_DIR SERIAL

The scene frame is the base's (the URDF's ``floor`` link, base at the
origin), as a scene with a fixed base has it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from almond_axol.constants import urdf_path
from almond_axol.jog.backends import _rest_pose
from almond_axol.scene import protocol as scn
from almond_axol.scene.posing import RobotPoser
from almond_axol.scene.voxels import ChunkedScene

LIFT = 0.898
OUT = Path(__file__).resolve().parents[1] / "data" / "thor_desk_scene.npz"
# The fused scene uses half the camera's resolution; the fixture's depth is
# a sixth (200 x 320), enough for the overhead image's surface search.
FUSE_STEP = 2
KEEP_STEP = 6


def main(data: Path, serial: str) -> None:
    path = urdf_path(
        "mobile", gripper="parallel", jelly="v2", wrist_camera="zed_x_nano"
    )
    poser = RobotPoser.from_urdf(path)
    left, right = _rest_pose()
    T_base_cam = poser.base_from("head_camera_left_optical", left, right, LIFT)
    meta = json.loads((data / "thor_depth.json").read_text())[serial]
    depth = np.load(data / "thor_depth.npz")[f"depth_{serial}"].astype(np.float32)
    depth[~np.isfinite(depth)] = 0.0
    fx, fy, cx, cy = meta["K"]

    def scaled(step: int) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        K = (fx / step, fy / step, (cx + 0.5) / step - 0.5, (cy + 0.5) / step - 0.5)
        d = depth[::step, ::step].copy()
        d[poser.robot_mask(d, K, T_base_cam, left, right, LIFT)] = 0.0
        return d, K

    fuse, K_fuse = scaled(FUSE_STEP)
    scene = ChunkedScene()
    rgb = np.zeros((*fuse.shape, 3), np.uint8)
    for i in range(12):
        scene.integrate(fuse, rgb, K_fuse, T_base_cam, float(i), max_range=3.0)
    cells = np.concatenate(
        [
            scn.chunk_points(scn.decode_chunk(scene.encode(k)), scene.voxel)
            for k in scene.keys()
        ]
    ).astype(np.float64)
    # Within the planning range of the torso (OBSTACLE_RANGE_M).
    T_base_torso = poser.base_from("root", left, right, LIFT)
    rel = cells - T_base_torso[:3, 3]
    cells = cells[(rel * rel).sum(1) <= 1.6**2]
    keep, K_keep = scaled(KEEP_STEP)
    np.savez_compressed(
        OUT,
        cells=np.round(cells / scene.voxel - 0.5).astype(np.int16),
        voxel=np.float64(scene.voxel),
        T_scene_cam=T_base_cam,
        K=np.asarray(K_keep),
        depth_mm=np.round(keep * 1000.0).astype(np.uint16),
        image_size=np.array(meta["size"][::-1]),
        lift=np.float64(LIFT),
    )
    print(f"{OUT}: {len(cells)} cells, depth {keep.shape}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
