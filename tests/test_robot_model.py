"""Axol version selection: inferred from Jelly, and each version's collision model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from almond_axol.constants import (
    MOUNTS,
    URDF_PATH,
    AxolModel,
    torso_links,
    upper_arm_guard_links,
    urdf_path,
)
from almond_axol.serve.commands import build_argv
from almond_axol.serve.settings import SettingsStore
from almond_axol.settings import (
    resolve_gripper,
    resolve_jelly_design,
    resolve_robot_model,
)


class JellyInfersRobotModelTest(unittest.TestCase):
    """Enabling Jelly (attached and not switched off) means the mobile Axol."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.store = SettingsStore(Path(self._dir.name) / "settings.json", strict=True)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _resolve(self, attached: bool, **kwargs: object) -> AxolModel:
        with patch("almond_axol.robot.jelly._iface_exists", return_value=attached):
            return resolve_robot_model(store=self.store, **kwargs)

    def test_attached_jelly_is_the_mobile_axol(self) -> None:
        self.assertIs(self._resolve(True), AxolModel.MOBILE)
        self.assertIs(self._resolve(False), AxolModel.CLASSIC)

    def test_switched_off_jelly_is_the_classic_axol(self) -> None:
        self.store.update(values={"jelly.wheels": False, "jelly.lift": False})
        self.assertIs(self._resolve(True), AxolModel.CLASSIC)
        # Either half enabled is enough.
        self.store.update(values={"jelly.lift": True})
        self.assertIs(self._resolve(True), AxolModel.MOBILE)

    def test_a_session_decision_skips_detection(self) -> None:
        self.assertIs(self._resolve(False, jelly_enabled=True), AxolModel.MOBILE)
        self.assertIs(self._resolve(True, jelly_enabled=False), AxolModel.CLASSIC)

    def test_without_jelly_the_saved_mount_decides(self) -> None:
        # Legacy until a mount is picked; then that mount, unless Jelly is on.
        self.assertIs(self._resolve(False), AxolModel.CLASSIC)
        self.store.update(values={"kinematics.mount": "owl"})
        self.assertIs(self._resolve(False), AxolModel.OWL)
        self.assertIs(self._resolve(True), AxolModel.MOBILE)
        self.assertIs(self._resolve(False, jelly_enabled=False), AxolModel.OWL)
        # A session's own mount wins over the saved one.
        self.assertIs(
            self._resolve(False, jelly_enabled=False, mount="ox_cart"),
            AxolModel.OX_CART,
        )

    def test_mount_is_validated(self) -> None:
        from almond_axol.settings import resolve_mount

        for mount in MOUNTS:
            self.assertIs(resolve_mount(mount.value), mount)
        self.assertIs(resolve_mount(None), AxolModel.CLASSIC)
        # Jelly is detected, never picked.
        for bad in ("mobile", "hover"):
            with self.assertRaises(ValueError):
                resolve_mount(bad)

    def test_explicit_model_wins_and_is_validated(self) -> None:
        self.assertIs(self._resolve(True, model="classic"), AxolModel.CLASSIC)
        self.assertIs(self._resolve(False, model="Mobile"), AxolModel.MOBILE)
        self.assertIs(resolve_robot_model(AxolModel.CLASSIC), AxolModel.CLASSIC)
        with self.assertRaises(ValueError):
            resolve_robot_model("hover")

    def test_explicit_setting_reaches_the_ik_configs(self) -> None:
        # kinematics.robot_model is an ordinary (Advanced) kinematics leaf.
        self.store.update(values={"kinematics.robot_model": "classic"})
        teleop = build_argv("teleop", self.store.merged_args("teleop", {}))
        self.assertEqual(
            teleop[teleop.index("--kinematics.robot_model") + 1], "classic"
        )
        collect = self.store.merged_args("collect-data", {})
        self.assertEqual(
            collect["teleop_config.kinematics_config.robot_model"], "classic"
        )
        self.assertIs(self._resolve(True), AxolModel.CLASSIC)


class GripperResolutionTest(unittest.TestCase):
    """The fitted gripper picks the mobile Axol's URDF: explicit, else saved."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.store = SettingsStore(Path(self._dir.name) / "settings.json", strict=True)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_saved_gripper_is_used(self) -> None:
        self.assertEqual(resolve_gripper(store=self.store), "parallel")
        self.store.update(values={"axol.gripper": "parcel_v2"})
        self.assertEqual(resolve_gripper(store=self.store), "parcel_v2")
        # The earlier name for parcel_v1.
        self.store.update(values={"axol.gripper": "parcel"})
        self.assertEqual(resolve_gripper(store=self.store), "parcel_v1")
        self.assertEqual(resolve_gripper("parcel", store=self.store), "parcel_v1")

    def test_explicit_gripper_wins_and_is_validated(self) -> None:
        self.store.update(values={"axol.gripper": "parcel"})
        self.assertEqual(resolve_gripper("Parallel", store=self.store), "parallel")
        with self.assertRaises(ValueError):
            resolve_gripper("claw", store=self.store)


class JellyDesignResolutionTest(unittest.TestCase):
    """Which Jelly picks the mobile Axol's URDF too: explicit, else saved."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.store = SettingsStore(Path(self._dir.name) / "settings.json", strict=True)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_saved_design_is_used(self) -> None:
        self.assertEqual(resolve_jelly_design(store=self.store), "standard")
        self.store.update(values={"jelly.design": "v2"})
        self.assertEqual(resolve_jelly_design(store=self.store), "v2")

    def test_explicit_design_wins_and_is_validated(self) -> None:
        self.store.update(values={"jelly.design": "v2"})
        self.assertEqual(
            resolve_jelly_design(" Standard ", store=self.store), "standard"
        )
        with self.assertRaises(ValueError):
            resolve_jelly_design("tiny", store=self.store)

    def test_the_store_refuses_an_unknown_design(self) -> None:
        with self.assertRaises(ValueError):
            self.store.update(values={"jelly.design": "tiny"})
        # The name Jelly v2 had first still saves as v2.
        self.store.update(values={"jelly.design": "Parcel"})
        self.assertEqual(self.store.snapshot()["values"]["jelly.design"], "v2")

    def test_runs_get_the_saved_design(self) -> None:
        self.store.update(values={"jelly.design": "v2"})
        teleop = build_argv("teleop", self.store.merged_args("teleop", {}))
        self.assertEqual(teleop[teleop.index("--jelly.design") + 1], "v2")
        collect = self.store.merged_args("collect-data", {})
        self.assertEqual(collect["teleop_config.jelly.design"], "v2")
        # A sim run's pick reaches the solver as the kinematics' own value.
        sim = build_argv(
            "teleop",
            self.store.merged_args("teleop", {"kinematics.jelly_design": "standard"}),
        )
        self.assertEqual(sim[sim.index("--kinematics.jelly_design") + 1], "standard")


# Every bundled IK model: (version, gripper, Jelly design).
_MODELS = (
    *((model, "parallel", "standard") for model in AxolModel),
    (AxolModel.MOBILE, "parcel", "standard"),
    (AxolModel.MOBILE, "parallel", "v2"),
    (AxolModel.MOBILE, "parcel", "v2"),
)


class UrdfSelectionTest(unittest.TestCase):
    def test_each_version_has_its_own_urdf(self) -> None:
        self.assertEqual(urdf_path(), URDF_PATH)
        self.assertEqual(urdf_path("classic"), URDF_PATH)
        self.assertEqual(urdf_path(AxolModel.MOBILE).name, "axol_jelly.urdf")
        self.assertEqual(urdf_path("owl").name, "axol_owl.urdf")
        paths = {urdf_path(model) for model in AxolModel}
        self.assertEqual(len(paths), len(AxolModel))
        self.assertTrue(all(p.is_file() for p in paths))

    def test_the_mobile_axol_has_a_urdf_per_gripper(self) -> None:
        path = urdf_path(AxolModel.MOBILE, gripper="parcel")
        self.assertEqual(path.name, "axol_jelly_parcel.urdf")
        self.assertTrue(path.is_file())
        # The other versions have one URDF, whatever their gripper.
        for model in MOUNTS:
            self.assertEqual(urdf_path(model, gripper="parcel"), urdf_path(model))

    def test_jelly_v2_has_a_urdf_per_gripper(self) -> None:
        path = urdf_path(AxolModel.MOBILE, gripper="parallel", jelly="v2")
        self.assertEqual(path.name, "axol_jelly_v2.urdf")
        self.assertTrue(path.is_file())
        for gripper in ("parcel_v1", "parcel_v2"):
            path = urdf_path(AxolModel.MOBILE, gripper=gripper, jelly="v2")
            self.assertEqual(path.name, "axol_jelly_v2_parcel.urdf")
        self.assertTrue(path.is_file())
        # The name Jelly v2 had first still picks it.
        self.assertEqual(
            urdf_path(AxolModel.MOBILE, jelly="parcel"),
            urdf_path(AxolModel.MOBILE, jelly="v2"),
        )
        # Only the mobile Axol rides on Jelly.
        for model in MOUNTS:
            self.assertEqual(urdf_path(model, jelly="v2"), urdf_path(model))
        with self.assertRaises(ValueError):
            urdf_path(AxolModel.MOBILE, jelly="tiny")

    def test_collision_is_arm_against_body_on_both_versions(self) -> None:
        from almond_axol.kinematics.model import shared_robot_collision

        for model, gripper, jelly in _MODELS:
            with self.subTest(model=model.value, gripper=gripper, jelly=jelly):
                rc = shared_robot_collision(model, gripper=gripper, jelly=jelly)
                torso = set(torso_links(model))
                self.assertTrue(torso <= set(rc.link_names))
                pairs = {
                    frozenset((rc.link_names[int(i)], rc.link_names[int(j)]))
                    for i, j in zip(rc.active_idx_i, rc.active_idx_j)
                }
                # Frame-only links (camera frames, finger frames) have no
                # geometry and take part in no pair.
                solid = rc.solid_links
                arms = {
                    n
                    for n in solid
                    if n.startswith(("left_", "right_"))
                    and not n.endswith(("_s2", "_s3"))
                }
                expected = {frozenset((t, a)) for t in torso for a in arms}
                self.assertEqual(pairs, expected)


class OverlayUrdfTest(unittest.TestCase):
    """The headset overlay loads the URDF the IK solver runs."""

    def _file(self, robot_model: str, gripper: str, jelly: str | None = None) -> str:
        import logging

        from almond_axol.teleop.config import VRTeleopConfig
        from almond_axol.teleop.core import VRTeleopCore

        core = VRTeleopCore(
            VRTeleopConfig(gripper=gripper),
            logging.getLogger("test"),
            broadcast_tracking=lambda _enabled: None,
            robot_model=robot_model,
            jelly_design=jelly,
        )
        return core._urdf_file

    def test_follows_the_version_and_gripper(self) -> None:
        self.assertEqual(self._file("mobile", "parcel"), "axol_jelly_parcel.urdf")
        self.assertEqual(self._file("mobile", "parallel"), "axol_jelly.urdf")
        self.assertEqual(self._file("classic", "parcel"), "axol.urdf")

    def test_follows_the_jelly_design(self) -> None:
        self.assertEqual(
            self._file("mobile", "parcel_v1", "parcel"), "axol_jelly_v2_parcel.urdf"
        )
        self.assertEqual(
            self._file("mobile", "parcel_v1", "standard"), "axol_jelly_parcel.urdf"
        )
        self.assertEqual(self._file("owl", "parallel", "parcel"), "axol_owl.urdf")


def _pair_distances(model: AxolModel, q_left, q_right) -> dict[tuple[str, str], float]:
    import jax.numpy as jnp
    import numpy as np

    from almond_axol.constants import urdf_arm_joint_names
    from almond_axol.kinematics.model import shared_robot, shared_robot_collision

    robot, rc = shared_robot(model), shared_robot_collision(model)
    names = list(robot.joints.actuated_names)
    q = np.zeros(len(names), dtype=np.float32)
    joints = urdf_arm_joint_names(is_left=True) + urdf_arm_joint_names(is_left=False)
    for name, value in zip(joints, list(q_left) + list(q_right)):
        q[names.index(name)] = value
    d = np.asarray(rc.compute_self_collision_distance(robot, jnp.asarray(q)))
    return {
        (rc.link_names[int(i)], rc.link_names[int(j)]): float(d[k])
        for k, (i, j) in enumerate(zip(rc.active_idx_i, rc.active_idx_j))
    }


class CapsuleDistanceTest(unittest.TestCase):
    def test_parallel_segments_pair_their_closest_points(self) -> None:
        # almond-pyroki < 0.1.1 paired mismatched points for (anti)parallel
        # segments, which read the right upper arm hanging beside the Jelly
        # lift column 165 mm further away than it is. pyproject pins >= 0.1.1.
        import jax.numpy as jnp
        from pyroki.collision._utils import closest_segment_to_segment_points

        # Two vertical segments 0.3 m apart, pointing opposite ways and
        # overlapping in height: the true gap is exactly 0.3 m.
        a1, b1 = jnp.array([0.0, 0.0, 0.0]), jnp.array([0.0, 0.0, 0.34])
        a2, b2 = jnp.array([0.3, 0.0, 0.3]), jnp.array([0.3, 0.0, -0.7])
        c1, c2 = closest_segment_to_segment_points(a1, b1, a2, b2)
        self.assertAlmostEqual(float(jnp.linalg.norm(c1 - c2)), 0.3, places=6)

    def test_both_arms_read_the_same_clearance(self) -> None:
        # The body is symmetric, so mirrored arms must be too; the parallel
        # bug read the right upper arm 165 mm further from the lift column.
        for model in AxolModel:
            with self.subTest(model=model.value):
                d = _pair_distances(model, [0.0] * 7, [0.0] * 7)
                for (a, b), value in d.items():
                    mirrored = (
                        a.replace("left_", "right_"),
                        b.replace("left_", "right_"),
                    )
                    # Each gripper's fingers are the other's turned, not
                    # mirrored: their capsules are not mirror images.
                    if "_finger_" in a + b:
                        continue
                    if "left_" in a + b:
                        # Within hull tolerance: each hull is snapped to a 2 mm grid
                        # (<= 1.7 mm per side); the bugs this guards read 22 and
                        # 165 mm.
                        self.assertAlmostEqual(
                            d[mirrored], value, delta=4e-3, msg=(a, b)
                        )

    def test_upper_arm_guard_allows_the_rest_pose(self) -> None:
        # The solver hard-stops the upper arm at upper_arm_guard_floor
        # (KinematicsSolver.__init__); the default rest pose must clear it.
        from almond_axol.kinematics.model import upper_arm_guard_floor
        from almond_axol.teleop.config import VRTeleopConfig

        cfg = VRTeleopConfig()
        for model in AxolModel:
            with self.subTest(model=model.value):
                home = _pair_distances(model, [0.0] * 7, [0.0] * 7)
                rest = _pair_distances(model, cfg.rest_pose_left, cfg.rest_pose_right)
                torso = torso_links(model)
                guarded = upper_arm_guard_links(model)
                for (a, b), value in rest.items():
                    arm = b if a in torso else a
                    if arm.endswith("_e1") and {a, b} & set(guarded):
                        floor = upper_arm_guard_floor(home[(a, b)])
                        self.assertGreaterEqual(value, floor, (a, b))
                        if model is AxolModel.CLASSIC:
                            self.assertAlmostEqual(floor, home[(a, b)] - 0.020)


class FloorFrameTest(unittest.TestCase):
    def test_mobile_wheels_stand_on_the_floor_frame(self) -> None:
        import trimesh
        import yourdfpy

        path = urdf_path(AxolModel.MOBILE)
        urdf = yourdfpy.URDF.load(str(path), mesh_dir=str(path.parent))
        floor_z = urdf.get_transform("floor")[2, 3]
        lowest = min(
            trimesh.load(path.parent / v.geometry.mesh.filename)
            .apply_transform(urdf.get_transform(name) @ v.origin)
            .bounds[0, 2]
            for name, link in urdf.link_map.items()
            for v in link.visuals
        )
        self.assertAlmostEqual(lowest, floor_z, delta=0.002)
        # The world frame is still the classic one: the floor is below it.
        self.assertLess(floor_z, -0.4)


if __name__ == "__main__":
    unittest.main()
