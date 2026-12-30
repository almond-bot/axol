"""The generated URDFs as full robot models (physics simulators: Isaac Sim,
MuJoCo).

Each generated version is one file that IK, the viewers and simulators all
load (see ``almond_axol.constants.urdf_path``). This pins what makes it usable
in a physics simulator: the right joints move, the arm chain is the one IK
solves, masses are AxolConfig's where they are known and physically valid
everywhere, mesh paths resolve without a ROS package, and the camera optical
frames sit where the cameras are.
"""

from __future__ import annotations

import unittest
from xml.etree import ElementTree

import mujoco
import numpy as np
import trimesh
import yourdfpy

from almond_axol.constants import (
    ARM_JOINTS,
    AxolModel,
    urdf_arm_joint_names,
    urdf_body_name,
    urdf_path,
)
from almond_axol.kinematics.model import ik_urdf
from almond_axol.robot.config import AxolConfig

ARM_JOINT_NAMES = urdf_arm_joint_names(is_left=True) + urdf_arm_joint_names(
    is_left=False
)
CAMERAS = (
    "left_wrist_camera_optical",
    "right_wrist_camera_optical",
    "head_camera_left_optical",
    "head_camera_right_optical",
)


def _load(path) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(
        str(path), load_meshes=False, build_collision_scene_graph=False
    )


_PARALLEL_JOINTS = {"left_finger_1_joint", "right_finger_1_joint"}
_PARALLEL_MIMICS = {
    "left_finger_2_joint": "left_finger_1_joint",
    "right_finger_2_joint": "right_finger_1_joint",
}


class JellyFullUrdfTest(unittest.TestCase):
    # Per version: the model, its body joints (and their mimics), its root,
    # its gripper joints (and mimics), the links wrist_3's tuned mass is
    # split across, and MuJoCo's dof count (mimics import as joints).
    model = AxolModel.MOBILE
    gripper = "parallel"
    jelly = "v1"
    body_joints = {
        "base_x",
        "base_y",
        "base_yaw",
        "lift",
        "wheel_1",
        "wheel_2",
        "wheel_3",
        "wheel_4",
    }
    body_mimics = {"lift_2": "lift"}
    root_link = "world"
    gripper_joints = _PARALLEL_JOINTS
    gripper_mimics = _PARALLEL_MIMICS
    wrist_parts = ("w2", "gripper", "finger_1", "finger_2", "wrist_camera")
    # 14 arms + 8 body + 2 fingers driven, + the lift's and fingers' mimics.
    dofs = 27
    # Each lift stage's travel (m), and the top of the Axol mount plate above
    # the floor (m) at lift values, as measured on the robot.
    lift_stage = 0.336
    plate_heights: tuple[tuple[float, float], ...] = ((0.0, 1.262), (0.336, 0.590))

    @classmethod
    def setUpClass(cls) -> None:
        cls.path = urdf_path(cls.model, gripper=cls.gripper, jelly=cls.jelly)
        cls.sim = _load(cls.path)
        cls.arm = ik_urdf(cls.path)
        cls.root = ElementTree.parse(cls.path).getroot()
        cls.zero = {n: 0.0 for n in cls.sim.actuated_joint_names}

    def test_moving_joints(self) -> None:
        self.assertEqual(
            set(self.sim.actuated_joint_names),
            set(ARM_JOINT_NAMES) | self.body_joints | self.gripper_joints,
        )
        mimics = {
            j.name: j.mimic.joint for j in self.sim.robot.joints if j.mimic is not None
        }
        self.assertEqual(mimics, {**self.body_mimics, **self.gripper_mimics})
        self.assertEqual(self.sim.base_link, self.root_link)

    def test_at_zero_the_torso_is_the_world_origin(self) -> None:
        # So IK's frame (and every recorded pose) is the classic one.
        self.sim.update_cfg(self.zero)
        np.testing.assert_allclose(
            self.sim.get_transform("root", self.root_link), np.eye(4), atol=1e-9
        )

    def test_arm_chain_is_the_ik_models(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(5):
            q = dict(zip(ARM_JOINT_NAMES, rng.uniform(-1.0, 1.0, 14)))
            self.arm.update_cfg(q)
            self.sim.update_cfg({**self.zero, **q})
            for side in (True, False):
                for body in (urdf_body_name(j, is_left=side) for j in ARM_JOINTS):
                    np.testing.assert_allclose(
                        self.sim.get_transform(body, "root"),
                        self.arm.get_transform(body, "root"),
                        atol=1e-6,
                        err_msg=body,
                    )

    def test_the_lift_lowers_the_torso(self) -> None:
        # Two equal stages: 672 mm of travel, so 336 mm each. The velocity
        # limit is the desk legs' 20 mm/s rating per stage (the firmware runs
        # them at ~16.7 mm/s).
        for name in ("lift", "lift_2"):
            limit = self.sim.joint_map[name].limit
            self.assertEqual((limit.lower, limit.upper), (0.0, self.lift_stage))
            self.assertAlmostEqual(limit.velocity, 0.02)
        # The torso lowers twice the lift value.
        self.sim.update_cfg(self.zero)
        raised = self.sim.get_transform("root", "jelly")[:3, 3].copy()
        self.sim.update_cfg({**self.zero, "lift": 0.2})
        lowered = self.sim.get_transform("root", "jelly")[:3, 3]
        np.testing.assert_allclose(lowered - raised, [0, 0, -0.4], atol=1e-9)
        # Floor to the top of the Axol mount plate (the top lift section,
        # link base), measured on a Jelly: 1262 mm fully raised, 590 mm fully
        # lowered.
        plate = np.vstack(
            [
                trimesh.transform_points(
                    trimesh.load(
                        self.path.parent / v.geometry.mesh.filename, force="mesh"
                    ).vertices,
                    np.eye(4) if v.origin is None else v.origin,
                )
                for v in self.sim.link_map["base"].visuals
            ]
        )
        for lift, height in self.plate_heights:
            self.sim.update_cfg({**self.zero, "lift": lift})
            to_floor = self.sim.get_transform("base", "floor")
            top = trimesh.transform_points(plate, to_floor)[:, 2].max()
            self.assertAlmostEqual(top, height, delta=0.002, msg=f"lift {lift}")

    def test_fingers_open_together(self) -> None:
        # Driving the first finger's joint moves both fingers their full
        # stroke, in opposite directions (the second finger mimics): 47.5 mm
        # each, the gripper's 95 mm opening.
        limit = self.sim.joint_map["left_finger_1_joint"].limit
        stroke = max((limit.lower, limit.upper), key=abs)
        self.assertAlmostEqual(abs(limit.upper - limit.lower), 0.0475, places=9)
        self.sim.update_cfg(self.zero)
        closed = [
            self.sim.get_transform(f"left_finger_{i}")[:3, 3].copy() for i in (1, 2)
        ]
        self.sim.update_cfg({**self.zero, "left_finger_1_joint": stroke})
        moved = [
            self.sim.get_transform(f"left_finger_{i}")[:3, 3] - c
            for i, c in zip((1, 2), closed)
        ]
        for step in moved:
            self.assertAlmostEqual(float(np.linalg.norm(step)), abs(stroke), places=6)
        self.assertAlmostEqual(float(moved[0] @ moved[1]), -(stroke**2), places=6)

    def test_arm_masses_are_axol_configs(self) -> None:
        cfg = AxolConfig()
        links = {link.name: link for link in self.sim.robot.links}
        for arm, side in ((cfg.left, True), (cfg.right, False)):
            prefix = "left" if side else "right"
            for joint in ARM_JOINTS[:-1]:
                inertial = links[urdf_body_name(joint, is_left=side)].inertial
                jc = getattr(arm, joint.value)
                self.assertAlmostEqual(inertial.mass, jc.mass, places=5)
                np.testing.assert_allclose(inertial.origin[:3, 3], jc.com, atol=1e-6)
            # wrist_3's tuned mass/CoM lumps the gripper assembly; the sim
            # model splits it across links but keeps the total.
            w3 = getattr(arm, ARM_JOINTS[-1].value)
            parts = [f"{prefix}_{part}" for part in self.wrist_parts]
            self.sim.update_cfg(self.zero)
            to_w2 = np.linalg.inv(self.sim.get_transform(f"{prefix}_w2"))
            total, moment = 0.0, np.zeros(3)
            for part in parts:
                inertial = links[part].inertial
                com = (to_w2 @ self.sim.get_transform(part) @ inertial.origin[:, 3])[:3]
                total += inertial.mass
                moment += inertial.mass * com
            self.assertAlmostEqual(total, w3.mass, places=5)
            np.testing.assert_allclose(moment / total, w3.com, atol=1e-5)

    def test_every_body_is_physically_valid(self) -> None:
        for link in self.sim.robot.links:
            if not (link.visuals or link.collisions) or link.name.endswith("_optical"):
                # Frame-only links (the torso root), and camera frames: at
                # most a marker drawn for the viewers, fixed to their part.
                continue
            with self.subTest(link=link.name):
                self.assertIsNotNone(link.inertial)
                self.assertGreater(link.inertial.mass, 0.0)
                tensor = link.inertial.inertia
                self.assertTrue(np.all(np.linalg.eigvalsh(tensor) > 0))
                # Triangle inequality of principal moments (PhysX rejects
                # tensors that violate it).
                a, b, c = np.linalg.eigvalsh(tensor)
                self.assertLessEqual(c, a + b + 1e-12)

    def test_mesh_paths_are_relative_and_exist(self) -> None:
        refs = {m.attrib["filename"] for m in self.root.iter("mesh")}
        self.assertTrue(refs)
        for ref in refs:
            self.assertNotIn("://", ref)
            self.assertTrue((self.path.parent / ref).is_file(), ref)

    def test_joint_friction_and_drive_gains_are_axol_configs(self) -> None:
        from almond_axol.constants import urdf_joint_name

        cfg = AxolConfig().resolved()
        joints = {j.name: j for j in self.sim.robot.joints}
        drives = {j.attrib["name"]: j.find("drive") for j in self.root.findall("joint")}
        self.assertEqual(
            {name for name, d in drives.items() if d is not None}, set(ARM_JOINT_NAMES)
        )
        for arm, side in ((cfg.left, True), (cfg.right, False)):
            for joint in ARM_JOINTS:
                name = urdf_joint_name(joint, is_left=side)
                jc = getattr(arm, joint.value)
                with self.subTest(joint=name):
                    dyn = joints[name].dynamics
                    self.assertAlmostEqual(
                        float(dyn.friction), jc.friction.fc, places=5
                    )
                    self.assertAlmostEqual(float(dyn.damping), jc.friction.fv, places=5)
                    drive = drives[name].attrib
                    self.assertAlmostEqual(float(drive["stiffness"]), jc.kp, places=5)
                    self.assertAlmostEqual(float(drive["damping"]), jc.kd, places=5)

    def test_a_physics_engine_loads_it(self) -> None:
        xml = self.path.read_text().replace(
            '<robot name="assembly">',
            '<robot name="assembly"><mujoco><compiler meshdir="%s" '
            'balanceinertia="false" discardvisual="true"/></mujoco>' % self.path.parent,
            1,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        self.assertEqual(model.nv, self.dofs)
        # ...and reads the joints' measured friction.
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_s1_0")
        self.assertGreater(model.dof_frictionloss[model.jnt_dofadr[jid]], 0.5)


class ParcelFullUrdfTest(JellyFullUrdfTest):
    """Jelly with the parcel gripper: a hinged plate per gripper."""

    gripper = "parcel"
    gripper_joints = {"left_plate_joint", "right_plate_joint"}
    gripper_mimics: dict[str, str] = {}
    wrist_parts = ("w2", "gripper", "plate")
    # 14 arms + 8 body + 2 plates driven, + the lift's mimic.
    dofs = 25

    def test_fingers_open_together(self) -> None:
        self.skipTest("the parcel gripper has a plate, not fingers")

    def test_plate_swings_half_a_turn_about_its_hinge(self) -> None:
        for side, (lo, hi) in (("left", (-np.pi, 0.0)), ("right", (0.0, np.pi))):
            joint = self.sim.joint_map[f"{side}_plate_joint"]
            self.assertEqual(joint.type, "revolute")
            self.assertAlmostEqual(float(joint.limit.lower), lo, places=4)
            self.assertAlmostEqual(float(joint.limit.upper), hi, places=4)
            # The plate turns about its own origin, on the gripper.
            self.sim.update_cfg(self.zero)
            rest = self.sim.get_transform(f"{side}_plate", f"{side}_gripper")
            self.sim.update_cfg({**self.zero, joint.name: (lo + hi) / 2})
            turned = self.sim.get_transform(f"{side}_plate", f"{side}_gripper")
            np.testing.assert_allclose(turned[:3, 3], rest[:3, 3], atol=1e-9)
            angle = np.arccos(
                np.clip((np.trace(rest[:3, :3].T @ turned[:3, :3]) - 1) / 2, -1, 1)
            )
            self.assertAlmostEqual(float(angle), np.pi / 2, places=6)


class ParcelJellyFullUrdfTest(ParcelFullUrdfTest):
    """Jelly v2: a smaller base on the same lift, with the head camera and the
    parcel gripper that carries a ZED X Nano."""

    jelly = "v2"
    wrist_parts = ("w2", "gripper", "plate", "wrist_camera")
    # 667 mm of travel, measured on a Jelly v2 at the head camera (see
    # PARCEL_JELLY_LIFT_SPEC in scripts/build_urdfs.py); the mount plate was
    # not measured there.
    lift_stage = 0.3335
    plate_heights = ()

    def test_the_lift_is_jellys(self) -> None:
        for joint in ("lift", "lift_2"):
            limit = self.sim.joint_map[joint].limit
            self.assertAlmostEqual(float(limit.lower), 0.0)
            self.assertAlmostEqual(float(limit.upper), 0.3335)

    def test_a_smaller_base_under_a_lower_torso(self) -> None:
        # The wheels sit 183.5 mm from the base centre along x and y (the
        # standard Jelly's 215.8 mm), and the torso about 10 mm lower.
        self.sim.update_cfg(self.zero)
        for k in range(1, 5):
            wheel = self.sim.get_transform(f"wheel_{k}_link", "jelly")[:3, 3]
            np.testing.assert_allclose(np.abs(wheel[:2]), 0.1835, atol=1e-3)
        floor = self.sim.get_transform("floor", "world")[2, 3]
        self.assertAlmostEqual(float(floor), -0.4466, places=3)

    def test_above_the_body_it_is_the_parcel_gripper_model(self) -> None:
        # The shoulder bar, head camera and arms are the parcel gripper's
        # model on the standard Jelly, as they are. The grippers are the ones
        # that carry the Nanos (tests/test_parcel_nano.py).
        donor = ElementTree.parse(
            urdf_path(AxolModel.MOBILE, gripper="parcel")
        ).getroot()
        theirs = {ln.attrib["name"]: ln for ln in donor.findall("link")}
        ours = {ln.attrib["name"]: ln for ln in self.root.findall("link")}
        for name in ("s1", "head", "left_e1", "right_w0", "left_w1"):
            with self.subTest(link=name):
                self.assertEqual(
                    [ElementTree.tostring(el).strip() for el in ours[name]],
                    [ElementTree.tostring(el).strip() for el in theirs[name]],
                )


class OxCartFullUrdfTest(JellyFullUrdfTest):
    """Axol on the Ox cart: the cart's one-stage lift."""

    model = AxolModel.OX_CART
    body_joints = {"lift"}
    body_mimics: dict[str, str] = {}
    # 14 arms + the lift + 2 fingers driven, + the fingers' mimics.
    dofs = 19

    def test_the_lift_lowers_the_torso(self) -> None:
        self.sim.update_cfg({**self.zero, "lift": 0.2})
        np.testing.assert_allclose(
            self.sim.get_transform("root", "world")[:3, 3], [0, 0, -0.2], atol=1e-9
        )


class OwlFullUrdfTest(JellyFullUrdfTest):
    """Axol on the Owl mount: only the arms and fingers move."""

    model = AxolModel.OWL
    body_joints: set[str] = set()
    body_mimics: dict[str, str] = {}
    root_link = "root"
    dofs = 18

    def test_the_lift_lowers_the_torso(self) -> None:
        self.skipTest("no lift")


class StandaloneFullUrdfTest(OwlFullUrdfTest):
    model = AxolModel.STANDALONE


class CameraFramesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = {
            (m.value, "parallel"): _load(urdf_path(m))
            for m in AxolModel
            if m is not AxolModel.CLASSIC
        }
        # The parcel gripper's models, on either Jelly: the same head, no
        # wrist cameras.
        cls.parcel = _load(urdf_path(AxolModel.MOBILE, gripper="parcel"))
        cls.jelly_v2 = _load(urdf_path(AxolModel.MOBILE, gripper="parcel", jelly="v2"))
        for urdf in (*cls.models.values(), cls.parcel, cls.jelly_v2):
            urdf.update_cfg({n: 0.0 for n in urdf.actuated_joint_names})

    def _frame(self, urdf: yourdfpy.URDF, cam: str):
        return next(j for j in urdf.robot.joints if j.child == cam)

    def test_every_version_has_the_same_camera_frames(self) -> None:
        # The exports' CAD poses differ by up to ~20 µm / µrad of rounding.
        ref = self.models[("mobile", "parallel")]
        for key, urdf in self.models.items():
            for cam in CAMERAS:
                with self.subTest(model=key, camera=cam):
                    joint, other = self._frame(urdf, cam), self._frame(ref, cam)
                    self.assertEqual(joint.parent, other.parent)
                    np.testing.assert_allclose(joint.origin, other.origin, atol=5e-5)

    def test_the_nano_lens_sits_on_its_mount(self) -> None:
        # On a 25 degree shelf the Nano's left lens would look the way the
        # One S does, 7.89 mm further along the view, upright (the image's
        # flip forced off), with the left lens 9 mm to its own image-left.
        # The 35 degree mount's shelf
        # (the same shelf, measured on its CAD) carries it from there: 10
        # degrees further toward the fingers.
        one_s = self.models[("mobile", "parallel")]
        offset = np.eye(4)
        offset[:3, 3] = (-0.009, 0.0, 0.00789)

        def shelf(tilt: float, top: float, front: float) -> np.ndarray:
            t = np.radians(tilt)
            normal = np.array([0.0, -np.sin(t), np.cos(t)])
            forward = np.array([0.0, -np.cos(t), -np.sin(t)])
            out = np.eye(4)
            out[:3, 1], out[:3, 2] = -forward, normal
            out[:3, 3] = top * normal + front * forward
            return out

        # The mount's frame (mm) in a gripper's (m).
        part = np.array(
            [[1e-3, 0, 0, 0], [0, 0, -1e-3, 0], [0, 1e-3, 0, -0.0453], [0, 0, 0, 1]]
        )
        move = (
            part
            @ shelf(35.0, 64.0044, -13.5970)
            @ np.linalg.inv(shelf(25.0, 68.0048, -4.7239))
            @ np.linalg.inv(part)
        )
        offset_before = offset
        for jelly in ("v1", "v2"):
            nano = _load(
                urdf_path(AxolModel.MOBILE, jelly=jelly, wrist_camera="zed_x_nano")
            )
            nano.update_cfg({n: 0.0 for n in nano.actuated_joint_names})
            for side in ("left", "right"):
                gripper = f"{side}_gripper"
                ref = one_s.get_transform(f"{side}_wrist_camera_optical", gripper)
                for frame in ("wrist_camera_optical", "wrist_nano_left_optical"):
                    with self.subTest(jelly=jelly, side=side, frame=frame):
                        got = nano.get_transform(f"{side}_{frame}", gripper)
                        before = ref @ offset_before
                        # The model writes six digits: 5 um / 5 urad.
                        np.testing.assert_allclose(got, move @ before, atol=1e-5)
                        turn = np.degrees(np.arccos(got[:3, 2] @ before[:3, 2]))
                        self.assertAlmostEqual(turn, 10.0, places=3)

    def test_the_nano_looks_along_the_shelf_of_its_mount_mesh(self) -> None:
        # The mount's mesh and the lens frame come from the same CAD: the
        # Nano bolts to the mount's shelf (a flat 44 x 30 mm face), its
        # image's up is the shelf's normal (the image's flip forced off), its
        # view runs along the shelf, and its left lens is 15.25 mm above the
        # shelf, 9 mm from the shelf's centre on the gripper's +x side.
        path = urdf_path(AxolModel.MOBILE, jelly="v2", wrist_camera="zed_x_nano")
        nano = _load(path)
        nano.update_cfg({n: 0.0 for n in nano.actuated_joint_names})
        mount = trimesh.load(path.parent / "meshes/nano/wrist_mount.stl", force="mesh")
        for side in ("left", "right"):
            with self.subTest(side=side):
                lens = nano.get_transform(
                    f"{side}_wrist_camera_optical", f"{side}_gripper"
                )
                normal = -lens[:3, 1]
                facing = mount.face_normals @ normal > 0.9995
                heights = mount.triangles_center[facing] @ normal
                areas = mount.area_faces[facing]
                # The shelf's top is the highest large flat face that way.
                top = max(
                    h
                    for h in np.unique(np.round(heights, 5))
                    if areas[np.abs(heights - h) < 5e-5].sum() > 1e-3
                )
                on_top = np.abs(heights - top) < 5e-5
                self.assertGreater(areas[on_top].sum(), 1.2e-3)  # m2
                self.assertAlmostEqual(lens[:3, 3] @ normal - top, 0.01525, places=4)
                centre = (mount.bounds[0][0] + mount.bounds[1][0]) / 2
                self.assertAlmostEqual(lens[0, 3] - centre, 0.009, places=4)
                # Pitched 35 degrees toward the fingers, which run along -z.
                pitch = np.degrees(np.arctan2(lens[1, 2], -lens[2, 2]))
                self.assertAlmostEqual(pitch, 35.0, places=2)

    def test_parcel_models_have_no_one_s_wrist_cameras(self) -> None:
        # The parcel gripper has no One S. Only Jelly v2 carries a
        # ZED X Nano on each wrist (the CAD's frames, NANO_WRIST_FRAMES).
        nanos = {"left_wrist_nano_left_optical", "right_wrist_nano_left_optical"}
        for urdf, extra in ((self.parcel, set()), (self.jelly_v2, nanos)):
            frames = {ln for ln in urdf.link_map if ln.endswith("_optical")}
            self.assertEqual(frames, set(CAMERAS[2:]) | extra)
        for side in ("left", "right"):
            joint = self._frame(self.jelly_v2, f"{side}_wrist_nano_left_optical")
            self.assertEqual(joint.parent, f"{side}_gripper")
        ref = self.models[("mobile", "parallel")]
        for cam in CAMERAS[2:]:
            joint, other = self._frame(self.jelly_v2, cam), self._frame(ref, cam)
            np.testing.assert_allclose(joint.origin, other.origin, atol=5e-5)

    def test_parcel_jelly_has_the_lidar_frame(self) -> None:
        # The Mid-360 at the front of the deck, centred, tilted front down,
        # and turned 90 degrees right: its +y faces forward, its +x right.
        urdf = self.jelly_v2
        self.assertEqual(self._frame(urdf, "lidar").parent, "jelly")
        pose = urdf.get_transform("lidar", "jelly")
        np.testing.assert_allclose(pose[:3, 3], (0.215231, 0.0, 0.163216), atol=1e-6)
        forward = pose[:3, 1]
        self.assertAlmostEqual(np.degrees(np.arcsin(-forward[2])), 8.0, places=3)
        self.assertAlmostEqual(forward[1], 0.0, places=5)
        self.assertGreater(forward[0], 0.0)
        np.testing.assert_allclose(pose[:3, 0], (0.0, -1.0, 0.0), atol=1e-5)
        # Its optical origin is inside the dome, which collides on its own.
        path = urdf_path(AxolModel.MOBILE, jelly="v2")
        dome = trimesh.load(
            path.parent / "meshes/parcel_jelly/jelly__lidar_dome_collision.stl"
        )
        lo, hi = dome.bounds
        self.assertTrue(np.all(pose[:3, 3] > lo) and np.all(pose[:3, 3] < hi))
        self.assertAlmostEqual(hi[2] - pose[2, 3], 0.014, delta=0.001)
        for key, other in self.models.items():
            if other is not urdf:
                with self.subTest(model=key):
                    self.assertNotIn("lidar", other.link_map)

    def test_frames_are_right_handed_and_placed(self) -> None:
        sim = self.models[("mobile", "parallel")]
        poses = {cam: sim.get_transform(cam) for cam in CAMERAS}
        for cam, pose in poses.items():
            rot = pose[:3, :3]
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-9)
            self.assertAlmostEqual(np.linalg.det(rot), 1.0, places=9)
        # Head: the right lens sits 50 mm along the left lens's +x.
        left, right = (
            poses["head_camera_left_optical"],
            poses["head_camera_right_optical"],
        )
        offset = np.linalg.inv(left) @ right
        np.testing.assert_allclose(offset[:3, 3], [0.05, 0.0, 0.0], atol=1e-4)
        # Both look forward and down; image-down has a downward component.
        self.assertGreater(left[0, 2], 0.0)
        self.assertLess(left[2, 2], 0.0)
        self.assertLess(left[2, 1], 0.0)
        # Wrists: each camera looks toward its own fingers.
        for side in ("left", "right"):
            cam = poses[f"{side}_wrist_camera_optical"]
            fingers = (
                sim.get_transform(f"{side}_finger_1")[:3, 3]
                + sim.get_transform(f"{side}_finger_2")[:3, 3]
            ) / 2
            self.assertGreater((fingers - cam[:3, 3]) @ cam[:3, 2], 0.0)
            # ...with the gripper at the bottom of the image, as in real
            # wrist frames (+y is image down).
            self.assertGreater((fingers - cam[:3, 3]) @ cam[:3, 1], 0.0)


if __name__ == "__main__":
    unittest.main()
