"""The simulator's physics, on its own MuJoCo: ``tests/test_simlab.py`` runs
this file in a process that has it (it isn't collected by itself)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from almond_axol.jog.backends import _rest_pose
from almond_axol.simlab.scenes import SCENES, make_scene
from almond_axol.simlab.world import STROKE_M, World, WorldConfig

DT = 0.008
AWAY = np.array([-1.2, 0.0, 0.0])
# The left arm held out ahead of the robot, fingers down.
OUT = [1.36, -0.12, -2.14, 1.27, -2.04, 0.54, 0.82]


def world(scene: str, seed: int = 1, *, away: bool = False, **options) -> World:
    w = World(make_scene(scene, seed, **options), WorldConfig(seed=seed))
    left, right = _rest_pose()
    if away:
        left = np.array([*OUT, 0.6], np.float32)
    w.place_robot(left, right, AWAY if away else np.zeros(3), w.scene.lift)
    w.held = (left, right)  # type: ignore[attr-defined]
    return w


def run(w: World, seconds: float, left=None) -> None:
    a, b = w.held  # type: ignore[attr-defined]
    for _ in range(round(seconds / DT)):
        w.step(a if left is None else left, b, w.base, w.raised, DT)


def test_the_desk_settles_and_a_seed_repeats() -> None:
    a, b = world("desk", 3), world("desk", 3)
    assert a.scene.task == b.scene.task and a.xml == b.xml
    run(a, 0.6)
    before = {p["name"]: a.at(p["name"]) for p in a.scene.parts}
    run(a, 0.4)
    for name, at in before.items():
        assert np.linalg.norm(a.at(name) - at) < 5e-4, name
    assert not a.bumps
    assert not any(w.number for w in a.data.warning)
    score = a.scene.score(a)
    assert not score["done"] and any(
        "upright" in k and v for k, v in score["checks"].items()
    )


def test_a_gripper_holds_a_block_by_friction_alone() -> None:
    w = world("stack", away=True)
    run(w, 0.2)
    half = w.scene.half
    grip = w.pose("robot/left_gripper")
    from almond_axol.simlab.robot_model import quat_of

    at = w.tip("left") + grip[:3, 2] * 0.010
    quat = quat_of(grip[:3, :3])
    a, b = w.held
    # Held there while the jaws close, then let go.
    closed = a.copy()
    for k in range(120):
        closed[7] = max(0.0, a[7] - k * 0.008)
        w.set_free("red block", at, quat)
        w.step(closed, b, w.base, w.raised, DT)
    run(w, 0.5, closed)
    gap = w.measured("left")[7] * 2 * STROKE_M
    assert abs(gap - 2 * half) < 0.004, (gap, half)
    start = w.at("red block") - w.tip("left")
    moved = closed.copy()
    for k in range(125):  # swing the arm and keep hold
        moved[0] = closed[0] + 0.3 * (1 - np.cos(np.pi * (k + 1) / 125)) / 2
        w.step(moved, b, w.base, w.raised, DT)
    run(w, 0.3, moved)
    assert np.linalg.norm(w.at("red block") - w.tip("left") - start) < 0.02
    assert w.at("red block")[2] > 0.5
    # Open: it falls.
    run(w, 0.8, np.r_[moved[:7], 1.0].astype(np.float32))
    assert w.at("red block")[2] < w.tip("left")[2] - 0.1


def test_the_joints_feel_what_a_robot_s_do() -> None:
    w = world("stack", away=True)
    run(w, 0.5)
    rows = np.array([w.residuals("left") for _ in range(200)])
    # In the recorded descents: about 0.25 Nm of noise at the shoulder, 0.05 at
    # the wrist, and never 3 Nm of anything in free air.
    assert 0.15 < rows[:, 0].std() < 0.35 and 0.02 < rows[:, 5].std() < 0.06
    assert np.abs(rows.mean(0)).max() < 3.0
    # A push at the fingertips comes out as -J^T f.
    body = w.body("robot/left_gripper")
    before = w.arms["left"].tau - w.arms["left"].held
    push = np.array([0.0, 0.0, 12.0])
    point = w.tip("left")
    a, b = w.held
    for _ in range(60):
        jac = np.zeros((3, w.model.nv))
        w.mj.mj_jac(w.model, w.data, jac, None, w.tip("left"), body)
        w.data.xfrc_applied[body][:3] = push
        w.data.xfrc_applied[body][3:] = np.cross(
            w.tip("left") - w.data.xipos[body], push
        )
        w.step(a, b, w.base, w.raised, DT)
    felt = (w.arms["left"].tau - w.arms["left"].held) - before
    want = -(jac[:, w.arms["left"].dof].T @ push)
    big = np.abs(want) > 2.0
    assert big.any()
    # Friction takes its share before the motor feels anything.
    assert np.abs(felt[big] - want[big]).max() < 1.6, (felt, want)
    assert np.linalg.norm(w.tip("left") - point) < 0.05


def test_the_arm_comes_back_to_a_point_within_its_play() -> None:
    w = world("stack", away=True)
    home, b = w.held
    tips = []
    for _ in range(4):
        there = home.copy()
        there[[0, 3]] += 0.25
        for goal in (there, home):
            a = w.arms["left"].command.copy()
            for k in range(75):
                c = home.copy()
                c[:7] = a + (goal[:7] - a) * (1 - np.cos(np.pi * (k + 1) / 75)) / 2
                w.step(c, b, w.base, w.raised, DT)
        run(w, 0.3)
        tips.append(w.tip("left"))
    off = np.linalg.norm(np.array(tips) - np.mean(tips, axis=0), axis=1)
    assert off.max() < 6e-4


def test_a_solder_joint_needs_the_tip_on_it_and_time() -> None:
    w = world("solder", connectors=1, joints=2)
    s = w.scene
    cup = s.joints[0][1]
    top = w.data.geom_xpos[w.geom(cup)] + (0, 0, 0.002)
    for _ in range(int(0.8 / DT)):
        w.set_free("iron", top + (0, 0, 0.105 - 0.0002))
        run(w, DT)
    assert not s.soldered
    for _ in range(int(0.8 / DT)):
        w.set_free("iron", top + (0, 0, 0.105 - 0.0002))
        run(w, DT)
    assert list(s.soldered) == [cup], s.truth(w)
    # Off the joint by 2 mm it makes nothing.
    other = s.joints[1][1]
    top = w.data.geom_xpos[w.geom(other)] + (0.002, 0, 0.002)
    for _ in range(int(1.5 / DT)):
        w.set_free("iron", top + (0, 0, 0.105 - 0.0002))
        run(w, DT)
    assert other not in s.soldered


def test_the_arms_hardly_feel_the_base_drive() -> None:
    w = world("stack", away=True)
    run(w, 0.3)
    a, b = w.held
    arm, speed, at, most = w.arms["left"], 0.0, w.base.copy(), 0.0
    for k in range(220):
        speed = min(0.5, speed + 0.45 * DT) if k < 140 else max(0.0, speed - 0.8 * DT)
        at = at - (0.0, speed * DT, 0.0)
        w.step(a, b, at, w.raised, DT)
        most = max(most, float(np.abs(arm.tau + arm.offset - arm.held).max()))
    # 0.5 m/s^2 on the arm's 10 kg: a few Nm, under the 6 that count as contact.
    assert most < 6.0
    assert np.abs(w.measured("left")[:7] - a[:7]).max() < np.radians(1.0)


def test_limp_arms_sag_and_settle() -> None:
    w = world("stack", away=True)
    run(w, 0.3)
    w.set_limp(True)
    at = w.tip("left")
    for _ in range(125):  # as the session does: the command follows the arm
        here = w.measured("left").astype(np.float32)
        w.step(here, w.measured("right").astype(np.float32), w.base, w.raised, DT)
        assert np.abs(w.data.qvel[w.arms["left"].dof]).max() < 1.0
    assert np.linalg.norm(w.tip("left") - at) < 0.15


def test_a_held_tool_stays_where_it_is_held() -> None:
    from almond_axol.simlab.repeat import OVER, Hand, take_iron

    w = world("solder", connectors=1, joints=2)
    w.place_robot(np.append(OVER, 0.5), w.held[1], np.zeros(3), 1.0)
    hand = Hand(w)
    take_iron(hand, np.array([*w.scene.where, w.scene.z + 0.19]))

    def held() -> np.ndarray:
        grip = w.pose("robot/left_gripper")
        return grip[:3, :3].T @ (w.at("iron") - w.tip("left"))

    start, upright = held(), w.pose("iron")[:3, 2].copy()
    hand.stay(1.0)
    assert np.linalg.norm(held() - start) < 3e-4
    # 2 N sideways at its tip, 12 cm below the fingers, and let go again.
    body = w.body("iron")
    push = np.array([0.0, 2.0, 0.0])
    for _ in range(60):
        at = w.scene._point(w, "iron") - w.data.xipos[body]
        w.data.xfrc_applied[body] = np.r_[push, np.cross(at, push)]
        hand.send(hand.q)
    w.data.xfrc_applied[body] = 0.0
    hand.stay(0.3)
    assert w.pose("iron")[:3, 2] @ upright > np.cos(np.radians(0.6))


def test_a_station_seats_every_part_a_little_differently() -> None:
    w = world("solder", connectors=2)
    offs = []
    for _ in range(12):
        offs.append(np.concatenate(list(w.scene.seated.values())))
        w.scene.next_part(w)
    offs = np.array(offs)
    assert 0.1 < offs.std() < 0.5 and np.abs(offs).max() <= 0.5 + 1e-9
    r = w.scene.score(w)["station"]
    assert r["repeats"] == 11 and r["repeats_good"] == 0 and not r["found_once"]


def test_the_wire_is_one_piece_and_bends() -> None:
    w = world("wire")
    run(w, 0.5)
    ends = [w.data.xpos[v].copy() for v in w.scene.verts]
    long = sum(np.linalg.norm(b - a) for a, b in zip(ends, ends[1:], strict=False))
    assert abs(long - 16 * w.scene.GAP) < 0.004
    assert w.scene.inside(w) == 0.0 and not w.scene.ready


# A twin is a scan's: it needs one (test_a_twin_of_a_scan_stands_still).
@pytest.mark.parametrize("scene", sorted(set(SCENES) - {"twin"}))
def test_every_scene_builds_and_is_not_done_yet(scene: str) -> None:
    w = world(scene, 2)
    run(w, 0.15)
    score = w.scene.score(w)
    assert not score["done"] and score["task"]
    assert not any(x.number for x in w.data.warning)
    json.dumps(w.scene.truth(w))


@pytest.mark.skipif(
    not os.environ.get("AXOL_SIMLAB_E2E"), reason="minutes long: set AXOL_SIMLAB_E2E=1"
)
def test_the_driver_runs_the_agent_s_tools(tmp_path: Path) -> None:
    env = {**os.environ, "AXOL_SIMLAB_DIR": str(tmp_path)}

    def cli(*args: str) -> dict:
        out = subprocess.run(
            [sys.executable, "-m", "almond_axol.simlab", *args],
            capture_output=True, text=True, env=env, timeout=900, check=False,
        )  # fmt: skip
        return json.loads(out.stdout)

    try:
        assert cli("start", "stack", "--seed", "1", "--vision", "miss=0")["ok"]
        look = cli("tool", "look", '{"camera": "overhead"}')
        assert look["ok"] and Path(look["images"][0]).stat().st_size > 10_000
        found = cli("tool", "find", '{"camera": "overhead", "text": "red block"}')
        assert found["ok"] and found["result"]["fits_gripper"]
        assert "camera" in cli("tool", "look", "{}")["error"]
        assert not cli("score")["done"]
    finally:
        subprocess.run([sys.executable, "-m", "almond_axol.simlab", "stop"], env=env,
                       check=False)  # fmt: skip


@pytest.mark.skipif(
    not os.environ.get("AXOL_SIMLAB_E2E"), reason="minutes long: set AXOL_SIMLAB_E2E=1"
)
@pytest.mark.parametrize("mass", ["0.3", "2.0"])
def test_a_box_comes_out_of_the_shelf_in_one_call(tmp_path: Path, mass: str) -> None:
    env = {**os.environ, "AXOL_SIMLAB_DIR": str(tmp_path)}

    def cli(*args: str) -> dict:
        out = subprocess.run(
            [sys.executable, "-m", "almond_axol.simlab", *args],
            capture_output=True, text=True, env=env, timeout=900, check=False,
        )  # fmt: skip
        return json.loads(out.stdout)

    try:
        started = cli("start", "shelf_box", "--seed", "1", "--set", f"mass_kg={mass}")
        assert started["ok"]
        box = cli("state")["things"]["box"]["torso_cm"]
        args = {
            "x_cm": box[0], "y_cm": box[1], "top_cm": box[2] + 6.0,
            "width_cm": 15, "depth_cm": 17, "height_cm": 6,
        }  # fmt: skip
        took = cli("tool", "take_from_shelf", json.dumps(args))
        assert took["ok"] and took["result"]["done"], took
        score = cli("score")
        assert score["done"], score
    finally:
        subprocess.run([sys.executable, "-m", "almond_axol.simlab", "stop"], env=env,
                       check=False)  # fmt: skip


def test_a_twin_of_a_scan_stands_still(tmp_path: Path) -> None:
    """A twin (almond_axol/realsim) loads with the robot, and nothing in it
    moves by itself: its boxes stand on their board."""
    from almond_axol.realsim.model import Obj, Plane, Twin

    twin = Twin(
        "t",
        planes=[Plane("board", 0.67, [0.75, 0.0], [0.40, 1.0])],
        objects=[
            Obj("box", "open_box", [0.62, 0.0, 0.70], [0.17, 0.15, 0.06], on="board",
                mass=0.3),
            Obj("bin", "box", [0.65, 0.2, 0.73], [0.2, 0.16, 0.12], on="board"),
            Obj("can", "cylinder", [0.7, -0.3, 0.72], [0.07, 0.07, 0.10], on="board"),
            Obj("cup", "cup", [0.7, -0.4, 0.71], [0.08, 0.08, 0.08], on="board"),
        ],
        lift=0.6,
    )  # fmt: skip
    path = twin.save(tmp_path / "t" / "twin.json")
    w = world("twin", 1, twin=str(path))
    start = {o.name: np.array(w.at(o.name)) for o in twin.objects}
    run(w, 1.0)
    for name, p in start.items():
        assert np.linalg.norm(np.array(w.at(name)) - p) < 0.003, name
    assert w.scene.score(w)["done"]


@pytest.mark.skipif(
    not os.environ.get("AXOL_SIMLAB_E2E"), reason="minutes long: set AXOL_SIMLAB_E2E=1"
)
def test_a_scan_of_the_shelf_becomes_a_twin_within_a_centimetre(tmp_path: Path) -> None:
    """Real to sim's proof: the agent's scan_scene in the simulator, the
    twin built from it, and where the scene really put things."""
    from almond_axol.realsim import pipeline, validate
    from almond_axol.realsim.model import Capture, Twin

    env = {**os.environ, "AXOL_SIMLAB_DIR": str(tmp_path),
           "AXOL_REALSIM_DIR": str(tmp_path / "realsim")}  # fmt: skip

    def cli(*args: str) -> dict:
        out = subprocess.run(
            [sys.executable, "-m", "almond_axol.simlab", *args],
            capture_output=True, text=True, env=env, timeout=900, check=False,
        )  # fmt: skip
        return json.loads(out.stdout)

    try:
        assert cli("start", "shelf_box", "--seed", "1")["ok"]
        box = cli("state")["things"]["box"]["torso_cm"]
        scan = cli("tool", "scan_scene", json.dumps({
            "centre_cm": [box[0], box[1], box[2] + 3], "half_cm": [25, 30, 15],
            "name": "shelf", "things": ["brown box"],
        }))  # fmt: skip
        assert scan["ok"], scan
    finally:
        subprocess.run([sys.executable, "-m", "almond_axol.simlab", "stop"], env=env,
                       check=False)  # fmt: skip
    os.environ["AXOL_REALSIM_DIR"] = env["AXOL_REALSIM_DIR"]
    try:
        out = pipeline.build("shelf")
    finally:
        del os.environ["AXOL_REALSIM_DIR"]
    assert out["passed"], out["check"]
    root = Path(env["AXOL_REALSIM_DIR"])
    twin = Twin.load(root / "twins" / "shelf" / "twin.json")
    capture = Capture.load(root / "captures" / "shelf")
    got = validate.against_truth(twin, validate.scene_truth("shelf_box", 1),
                                 capture.T_scene_base)  # fmt: skip
    for row in got["objects"]:
        assert row["found"], row
        assert row["place_err_cm"] < 1.0, row
        assert max(row["size_err_cm"]) < 1.2, row
    board = next(p for p in got["planes"] if p.get("found"))
    assert board["height_err_mm"] < 5.0
