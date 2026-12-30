"""The physics simulator: what needs no physics here, and
``tests/simlab_physics.py`` in a process with the simulator's own MuJoCo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from almond_axol.servo.types import Prompt, ServoFrame
from almond_axol.simlab import cli, clock, runtime
from almond_axol.simlab.builder import Thing
from almond_axol.simlab.segmenter import Mistakes, SimSegmenter, watch_cutouts


def test_the_physics() -> None:
    try:
        env = {**os.environ, **runtime.environment()}
    except runtime.RuntimeMissing as exc:
        pytest.skip(str(exc))
    env.setdefault("MUJOCO_GL", "egl")
    probe = subprocess.run(
        [sys.executable, "-c", "import mujoco"],
        capture_output=True, text=True, env=env, check=False,
    )  # fmt: skip
    if probe.returncode != 0 and ("EGL" in probe.stderr or "OpenGL" in probe.stderr):
        pytest.skip("This machine has no OpenGL for the simulator's cameras.")
    here = Path(__file__).parent
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-cov", "-p", "no:cacheprovider",
         "-p", "no:xdist", str(here / "simlab_physics.py")],
        capture_output=True, text=True, env=env, cwd=here.parent, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-2000:]


def test_the_robot_s_process_never_loads_the_simulator() -> None:
    code = (
        "import sys, almond_axol.agent.chat, almond_axol.serve.scene_link, "
        "almond_axol.jog.session, almond_axol.servo.runner; "
        "print([m for m in sys.modules if 'simlab' in m])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_another_mujoco_is_refused_with_what_to_do(monkeypatch) -> None:
    import mujoco

    monkeypatch.setattr(mujoco, "__version__", "3.11.0")
    with pytest.raises(runtime.RuntimeMissing, match="4.1.0.*3.11.0.*simlab"):
        runtime.check()


# -- the clock ---------------------------------------------------------------------


def test_the_clock_goes_by_its_steps_and_stands_between() -> None:
    c = clock.install()
    try:
        began = time.monotonic()
        clock.wall_sleep(0.03)
        assert time.monotonic() == began  # nobody moves it
        c.step(began + 1.0)
        assert 1.0 <= time.perf_counter() - began <= 1.0 + clock.BETWEEN_S + 1e-6
        clock.wall_sleep(0.03)
        assert time.monotonic() - began <= 1.0 + clock.BETWEEN_S + 1e-6
        c.stand()
        still = time.monotonic()
        clock.wall_sleep(0.01)
        assert time.monotonic() == still
        other = clock.SimClock(c.name)
        assert other.now() == still
        other.close()
        c.step(still - 5.0)
        assert time.monotonic() >= still  # never back
    finally:
        clock.remove()
    a = time.monotonic()
    time.sleep(0.005)
    assert time.monotonic() > a


# -- the vision model -----------------------------------------------------------------


def _segmenter(mistakes: Mistakes) -> tuple[SimSegmenter, np.ndarray]:
    things = {
        "red block": Thing("red block", ("block", "cube"), "a", colour="red"),
        "blue block": Thing("blue block", ("block", "cube"), "b", colour="blue"),
        "door": Thing("door", ("door", "oven door"), "d", fixed=True, solid=False),
        "handle": Thing("handle", ("door handle", "handle"), "h", within="door",
                        fixed=True, solid=False),
    }  # fmt: skip
    ids = np.full((100, 160), -1, np.int16)
    ids[20:40, 20:40] = 0
    ids[20:40, 60:84] = 1
    ids[50:95, 90:150] = 2
    ids[60:64, 100:130] = 3
    world = SimpleNamespace(
        thing_names=list(things), things=things, geom_thing=np.arange(4),
        flex_thing=np.zeros(0, np.int32),
    )  # fmt: skip
    masks = SimpleNamespace(get=lambda slot, t: ids if slot == "overhead" else None)
    return SimSegmenter(world, masks, mistakes), ids


def _frame(slot: str = "overhead") -> ServoFrame:
    return ServoFrame(
        slot=slot, seq=1, t=1.0, rgb=np.zeros((100, 160, 3), np.uint8),
        depth=np.ones((100, 160), np.float32), K=(100.0, 100.0, 79.5, 49.5),
        T_torso_cam=np.eye(4),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("words", "found"),
    [
        ("the red block", ["red block"]),
        ("blocks", ["red block", "blue block"]),
        ("object", ["red block", "blue block"]),
        ("blue thing", ["blue block"]),
        ("door handle", ["handle"]),
        ("oven door", ["door"]),
        ("green block", []),
        ("teapot", []),
    ],
)
def test_words_find_what_they_describe(words: str, found: list[str]) -> None:
    s, _ = _segmenter(Mistakes.none())
    assert [s._names[k] for k in s.matches(words)] == found  # noqa: SLF001


def test_a_point_a_box_and_words_start_on_the_right_thing() -> None:
    s, ids = _segmenter(Mistakes.none())
    got = s.start(_frame(), Prompt(point=(30.0, 30.0)))
    assert np.array_equal(got.mask, ids == 0)
    got = s.start(_frame(), Prompt(box=(58.0, 18.0, 86.0, 42.0)))
    assert np.array_equal(got.mask, ids == 1)
    # A whole takes in its parts.
    got = s.start(_frame(), Prompt(text="oven door"))
    assert np.array_equal(got.mask, (ids == 2) | (ids == 3))
    assert s.start(_frame(), Prompt(text="teapot")).mask is None
    assert s.start(_frame("left_arm"), Prompt(point=(30.0, 30.0))).mask is None


def test_it_lists_a_cut_out_s_things() -> None:
    from almond_axol.servo import things

    before = things._work  # noqa: SLF001
    try:
        watch_cutouts()
        s, _ = _segmenter(Mistakes.none())
        work, _ = things._work(_frame(), (10, 10, 100, 60))  # noqa: SLF001
        h, w = work.rgb.shape[:2]
        masks = s.concept(work.rgb, "block", (w, h))
        assert len(masks) == 2
        ys, xs = np.nonzero(masks[0][0])
        assert abs(xs.mean() * 90 / w + 10 - 29.5) < 1.0
        assert abs(ys.mean() * 50 / h + 10 - 29.5) < 1.0
        assert s.concept(np.zeros((8, 8, 3), np.uint8), "block", (8, 8)) == []
    finally:
        things._work = before  # noqa: SLF001


def test_mistakes_come_and_repeat() -> None:
    s, _ = _segmenter(Mistakes(miss=1.0))
    assert s.start(_frame(), Prompt(point=(30.0, 30.0))).mask is None
    s, _ = _segmenter(Mistakes(miss=0.0, merge=0.0, wrong=1.0, hidden=0.0))
    a = s._answer("red block", "overhead", 1.0)  # noqa: SLF001
    assert a == s._answer("red block", "overhead", 1.0)  # noqa: SLF001


# -- the driver --------------------------------------------------------------------------


def test_the_driver_says_what_is_wrong(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("AXOL_SIMLAB_DIR", str(tmp_path))

    def told(*args: str) -> str:
        assert cli.main(list(args)) == 2
        return json.loads(capsys.readouterr().out)["error"]

    assert "No simulator" in told("tool", "look", "{}")
    assert "aren't JSON" in told("tool", "look", "{camera}")
    assert "There is no scene 'dsek'" in told("start", "dsek")
    assert "no option" in told("start", "desk", "--set", "colour=red")
    assert "Nothing to reset" in told("reset")
