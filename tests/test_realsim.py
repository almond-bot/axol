"""Real to sim (almond_axol/realsim): each step on synthetic views.

A known twin is cast from many camera poses (the check's own ray caster), the
views go through reconstruct, polish and the check, and what comes out is
compared with what went in. No simulator, display or robot is needed; the
simulator's proof is ``tests/simlab_physics.py`` (``AXOL_SIMLAB_E2E=1``).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.realsim import (
    capture,
    export,
    pipeline,
    polish,
    randomize,
    reconstruct,
)
from almond_axol.realsim import validate
from almond_axol.realsim.model import Capture, Obj, Plane, Twin, View

BOARD_Z = 0.67
K = (300.0, 300.0, 159.5, 119.5)
GRID = (240, 320)


def _truth() -> Twin:
    return Twin(
        name="truth",
        planes=[Plane("board", BOARD_Z, [0.75, 0.0], [0.40, 1.0], points=1)],
        objects=[
            Obj("brown box", "open_box", [0.62, -0.01, BOARD_Z + 0.03], [0.17, 0.15, 0.06],
                colour=[0.48, 0.31, 0.17], on="board"),
            Obj("left bin", "box", [0.65, 0.20, BOARD_Z + 0.06], [0.20, 0.16, 0.12],
                colour=[0.85, 0.75, 0.2], on="board"),
            Obj("right bin", "box", [0.65, -0.22, BOARD_Z + 0.06], [0.20, 0.16, 0.12],
                yaw=math.radians(4), colour=[0.85, 0.75, 0.2], on="board"),
            Obj("can", "cylinder", [0.70, 0.40, BOARD_Z + 0.05], [0.07, 0.07, 0.10],
                colour=[0.2, 0.3, 0.8], on="board"),
        ],
    )  # fmt: skip


def _views(t: Twin, centre: np.ndarray) -> list[View]:
    solids = validate.solids_of(t)
    names = [o.name for o in t.objects]
    views = []
    poses = [p.at for p in capture.plan_views(centre, standoff=0.45)]
    poses.append(np.array([0.1, 0.0, 1.15]))  # a head camera
    for at in poses:
        T = capture.camera_pose(at, centre, 0.0)
        blank = View(
            "x", np.zeros(GRID, np.float32), np.zeros((*GRID, 3), np.uint8), K, T
        )
        depth, owner = validate.render(blank, solids)
        rgb = np.full((*GRID, 3), 140, np.uint8)
        for i, o in enumerate(t.objects):
            rgb[owner == i] = (np.asarray(o.colour) * 255).astype(np.uint8)
        views.append(View("left_arm" if at[1] > 0 else "right_arm", depth, rgb, K, T))
    assert names
    return views


def _capture(t: Twin) -> Capture:
    centre = np.array([0.64, 0.05, 0.71])
    return Capture(
        name="synthetic", views=_views(t, centre),
        region={"centre": centre.tolist(), "half": [0.2, 0.45, 0.12]},
        T_scene_base=np.eye(4), lift=0.6,
        names={"brown box": [0.62, -0.01, BOARD_Z + 0.05]},
    )  # fmt: skip


@pytest.fixture(scope="module")
def built() -> tuple[Twin, Capture, Twin]:
    truth = _truth()
    cap = _capture(truth)
    draft, _cloud = reconstruct.reconstruct(cap)
    twin, _log = polish.polish(draft)
    return truth, cap, twin


def _match(twin: Twin, o: Obj) -> Obj:
    return min(
        twin.objects, key=lambda x: np.linalg.norm(np.subtract(x.centre, o.centre))
    )


def test_the_board_is_found_level_and_at_its_height(built: Any) -> None:
    _truth_twin, _cap, twin = built
    boards = [p for p in twin.planes if not p.floor]
    assert len(boards) == 1
    assert boards[0].z == pytest.approx(BOARD_Z, abs=0.004)


def test_every_object_comes_back_within_a_centimetre(built: Any) -> None:
    truth, _cap, twin = built
    for o in truth.objects:
        got = _match(twin, o)
        assert np.linalg.norm(np.subtract(got.centre, o.centre)) < 0.01, o.name
        want = sorted(o.size[:2], reverse=True) + [o.size[2]]
        have = sorted(got.size[:2], reverse=True) + [got.size[2]]
        assert np.allclose(have, want, atol=0.012), (o.name, have, want)
        assert got.free and got.on == "surface 1"


def test_shapes_and_names_come_back(built: Any) -> None:
    truth, _cap, twin = built
    kinds = {o.name: _match(twin, o).kind for o in truth.objects}
    assert kinds["brown box"] == "open_box"
    assert kinds["left bin"] == "box" and kinds["right bin"] == "box"
    assert kinds["can"] == "cylinder"
    # The capture's name lands on the object it falls in.
    assert _match(twin, truth.objects[0]).name == "brown box"
    # Turned 4 degrees on a square board: squared to it.
    board = next(p for p in twin.planes if not p.floor)
    turn = (_match(twin, truth.objects[2]).yaw - board.yaw + math.pi / 4) % (
        math.pi / 2
    )
    assert turn == pytest.approx(math.pi / 4, abs=1e-6)


def test_the_check_passes_and_a_wrong_object_fails_it(built: Any) -> None:
    _truth_twin, cap, twin = built
    good = validate.check(twin, cap)
    assert good["passed"], good
    assert good["depth_median_mm"] < 5 and good["covered"] > 0.9
    wrong = Twin.from_dict(twin.to_dict())
    bin_ = next(o for o in wrong.objects if o.kind == "box" and o.free)
    bin_.size = [s * 0.6 for s in bin_.size]
    bad = validate.check(wrong, cap)
    assert not bad["passed"]
    issues = next(o for o in bad["objects"] if o["name"] == bin_.name)["issues"]
    assert issues


def test_a_depth_edge_puts_no_points_in_the_air() -> None:
    d = np.full((20, 20), 1.0, np.float32)
    d[:, 10:] = 0.5
    v = View("x", d, np.zeros((20, 20, 3), np.uint8), (20, 20, 9.5, 9.5), np.eye(4))
    pts, _c, rc = v.points(near=0.1)
    assert not np.any(rc[:, 1] == 9) and not np.any(rc[:, 1] == 10)
    assert set(np.round(pts[:, 2], 3)) == {0.5, 1.0}


def test_contents_go_into_their_box_and_tiny_bits_go() -> None:
    t = Twin("t", planes=[Plane("board", 0.5, [0.5, 0.0], [0.5, 1.0])], objects=[
        Obj("box", "open_box", [0.5, 0.0, 0.53], [0.2, 0.15, 0.06], on="board"),
        Obj("inside", "box", [0.5, 0.0, 0.51], [0.08, 0.06, 0.02], on="board", mass=0.3),
        Obj("crumb", "box", [0.8, 0.3, 0.505], [0.01, 0.01, 0.01], on="board"),
    ])  # fmt: skip
    out, log = polish.polish(t)
    assert [o.name for o in out.objects] == ["box"]
    assert out.objects[0].held_mass > 0 and any("holds" in line for line in log)


def test_edits_change_the_twin_and_say_what_is_wrong() -> None:
    t = _truth()
    polish.edit(t, {"op": "rename", "object": "can", "to": "blue can"})
    assert t.obj("blue can").words[0] == "blue can"
    polish.edit(t, {"op": "material", "object": "blue can", "material": "metal"})
    assert t.obj("blue can").mass > 0.5
    polish.edit(t, {"op": "fixed", "object": "left bin", "fixed": True})
    assert not t.obj("left bin").free
    polish.edit(t, {"op": "merge", "objects": ["left bin", "right bin"]})
    assert len(t.objects) == 3 and max(t.obj("left bin").size[:2]) > 0.5
    polish.edit(t, {"op": "split", "object": "left bin"})
    assert len(t.objects) == 4
    polish.edit(t, {"op": "delete", "object": "left bin (2)"})
    assert len(t.objects) == 3
    with pytest.raises(KeyError, match="Objects:"):
        polish.edit(t, {"op": "delete", "object": "nothing"})
    with pytest.raises(ValueError, match="material is one of"):
        polish.edit(t, {"op": "material", "object": "brown box", "material": "cheese"})
    with pytest.raises(ValueError, match="There is no edit"):
        polish.edit(t, {"op": "paint", "object": "brown box"})


def test_the_mjcf_loads_and_stands_still() -> None:
    mujoco = pytest.importorskip("mujoco")
    t, _log = polish.polish(_truth())
    m = mujoco.MjModel.from_xml_string(export.mjcf(t))
    d = mujoco.MjData(m)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left bin")
    assert b >= 0
    mujoco.mj_forward(m, d)
    start = d.xpos[b].copy()
    for _ in range(300):
        mujoco.mj_step(m, d)
    assert np.linalg.norm(d.xpos[b] - start) < 0.003
    drawn = randomize.randomize_model(m, t, randomize.Spec(), 1)
    lo, hi = t.obj("left bin").mass_range
    assert lo <= drawn["left bin"]["mass"] <= hi


def test_variants_stay_within_their_ranges() -> None:
    t, _log = polish.polish(_truth())
    spec = randomize.Spec()
    for seed in range(5):
        v = randomize.sample_twin(t, spec, seed)
        for a, b in zip(t.objects, v.objects, strict=True):
            assert abs(a.centre[0] - b.centre[0]) <= spec.pose_m + 1e-9
            assert a.mass_range[0] <= b.mass <= a.mass_range[1]
            assert a.friction_range[0] <= b.friction_range[0] <= a.friction_range[1]
    d = np.full((60, 80), 1.0, np.float32)
    d[:, 40:] = 2.0
    noisy = randomize.noisy_depth(d, spec, 0)
    assert noisy.shape == d.shape and (noisy == 0).any()
    assert abs(float(np.median(noisy[noisy > 0][:100])) - 1.0) < 0.02
    g = randomize.gains(spec, 0)
    assert set(g) == set(randomize.JOINTS) and all(v[0] > 0 for v in g.values())
    T = randomize.jitter_pose(np.eye(4), spec, 0)
    assert np.linalg.norm(T[:3, 3]) <= math.sqrt(3) * spec.camera_m + 1e-9


def test_a_wrist_camera_is_aimed_through_its_gripper() -> None:
    """The scanner moves the gripper so the camera lands where planned, from
    the camera's pose relative to the fingertips."""
    from almond_axol.agent.grasp import axes_quat, quat_axes

    T_tip_cam = np.eye(4)
    T_tip_cam[:3, 3] = [0.03, 0.0, 0.08]
    T_tip_cam[:3, :3] = capture.camera_pose(
        np.zeros(3), np.array([1.0, 0.2, -0.3]), 0.0
    )[:3, :3]
    sent: list[np.ndarray] = []

    class Tools:
        _stop = SimpleNamespace(is_set=lambda: False)

        def _torso_now(self) -> np.ndarray:
            T = np.eye(4)
            T[:3, 3] = [-0.1, 0.0, -0.9]
            return T

        def move_to(
            self, arm: str, pos: list[float], quat: list[float], **_kw: Any
        ) -> dict:
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2] = quat_axes(quat)
            T[:3, 3] = pos
            sent.append(T)
            return {"done": True}

    scan = capture.Scanner(Tools())
    plan = capture.Plan(
        "left_arm", np.array([0.4, 0.2, 0.9]), np.array([0.65, 0.0, 0.7])
    )
    assert scan.aim("left", T_tip_cam, plan) is not None
    T_base_cam = scan.T_base_torso @ sent[-1] @ T_tip_cam
    assert np.allclose(T_base_cam[:3, 3], plan.at, atol=1e-6)
    ahead = T_base_cam[:3, 2]
    want = (plan.look - plan.at) / np.linalg.norm(plan.look - plan.at)
    assert float(ahead @ want) > 0.9999
    assert axes_quat  # the quaternion helpers are the agent's own


def test_the_pipeline_builds_saves_edits_and_loads_in_the_simulator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AXOL_REALSIM_DIR", str(tmp_path))
    monkeypatch.setattr(randomize, "tuned_gains", lambda values=None: {})
    cap = _capture(_truth())
    cap.save(tmp_path / "captures" / "synthetic")
    out = pipeline.build("synthetic", twin="shelf twin")
    assert out["passed"], out["check"]
    folder = tmp_path / "twins" / "shelf twin"
    for f in ("twin.json", "scene.xml", "randomize.json", "check.json"):
        assert (folder / f).exists()
    named = next(o["name"] for o in out["objects"] if o["kind"] == "cylinder")
    edited = pipeline.edit(
        "shelf twin", [{"op": "rename", "object": named, "to": "can"}]
    )
    assert edited["done"] == [f"{named} is now can"]
    assert any(o["name"] == "can" for o in pipeline.info("shelf twin")["objects"])

    from almond_axol.simlab.builder import Builder
    from almond_axol.simlab.scenes import make_scene

    scene = make_scene("twin", 0, twin="shelf twin")
    b = Builder.new(np.random.default_rng(0), timestep=0.002, sizes=(64, 64))
    scene.build(b)
    assert "can" in b.things and scene.lift == pytest.approx(0.6)
    varied = make_scene("twin", 0, twin="shelf twin", variant=3)
    assert varied.twin.objects[0].centre != scene.twin.objects[0].centre
    with pytest.raises(ValueError, match="There is no twin"):
        make_scene("twin", 0, twin="none")
