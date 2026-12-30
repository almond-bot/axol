"""The kept items by sight (agent/sight.py, agent/match.py): an item told
from others like it in a wrist camera, the checks, and the watch that keeps
the workspace right. The desk world of test_agent_flow.py stands in for the
cameras and the colour segmenter for the vision model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from almond_axol.agent import flow, sight
from almond_axol.agent import workspace as ws
from almond_axol.agent.match import Kept, match
from almond_axol.agent.robot import AgentError
from almond_axol.servo.segmenter import ColourSegmenter
from almond_axol.servo.things import Thing
from tests.test_agent_flow import (
    COLOURS,
    TABLE_Z,
    _Desk,
    _surveyed,
    _world,
    finder,  # noqa: F401 - the fixture
)

RED_AT = {"left one": (0.45, 0.15), "near one": (0.50, 0.17), "far one": (0.545, 0.14)}


class _Holding(_Desk):
    """The desk world, with a held block drawn between the fingertips. There
    is no depth there: the robot's mask cuts out the gripper and what it
    holds."""

    def _render(self, camera: Any, off: Any, *, hidden: bool) -> Any:
        depth, rgb = super()._render(camera, off, hidden=hidden)
        if not hidden and camera[2, 3] - self.tip_scene()[2] < 0.1:
            depth = np.where(depth < 0.1, 0.0, depth).astype(np.float32)
        return depth, rgb

    def _layers(self) -> list[Any]:
        layers = super()._layers()
        tip = self.tip_scene()
        for colour, block in self.blocks.items():
            if block["where"] == "held":
                layers.append((tip[2], tip[:2], block["size"], COLOURS[colour], None))
        return sorted(layers, key=lambda layer: -layer[0])


@pytest.fixture
def reds(finder: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    """Three blocks alike, surveyed by a pixel on each under names that only
    say where they are, with the overhead camera 3.5 cm off."""
    tools, session, desk = _world(finder)
    desk.__class__ = _Holding
    first = desk.blocks.pop("red")
    desk.blocks.clear()
    for name, at in RED_AT.items():
        monkeypatch.setitem(COLOURS, name, COLOURS["red"])
        desk.blocks[name] = {**first, "at": np.array(at), "where": "desk"}
    desk.overhead_off = np.array([0.035, -0.01])
    space = ws.Workspace(tmp_path / "workspace.json")
    tools.keep_out = lambda: flow.keep_out(tools, space)
    tools.look("overhead")
    look = tools.last_look("overhead")
    things = []
    for name, at in RED_AT.items():
        x, y = tools.project(look, np.r_[np.array(at) + (0.035, -0.01), TABLE_Z + 0.02])
        things.append({"name": name, "x": x, "y": y, "what": "red block"})
    things.append({"name": "bin", "words": "blue bin", "container": True})
    flow.survey(tools, space, things)
    eyes = sight.of(tools, space)
    now = [0.0]
    eyes._clock = lambda: now[0]  # noqa: SLF001
    return SimpleNamespace(tools=tools, session=session, desk=desk, space=space,
                           eyes=eyes, now=now)  # fmt: skip


def _looks(world: Any, count: int, every: float = 1.2) -> None:
    """``count`` looks of the watch, as far apart as with a slow model."""
    for _ in range(count):
        world.now[0] += every
        world.eyes.tick()


def _away(world: Any) -> None:
    """The arm back where nothing is near or hidden."""
    world.session.tip = {"position": [0.0, 0.2, 0.45], "quaternion": [0, 0, 0, 1.0]}


# -- which is which ------------------------------------------------------------------------


def test_a_kind_is_a_name_without_its_place_or_number() -> None:
    for name, kind in {
        "right screw": "screw",
        "far resistor": "resistor",
        "black resistor on desk to right of screws": "black resistor",
        "screw 2": "screw",
        "left": "left",
    }.items():
        assert ws.kind_name(name) == kind
    assert ws.kind_of(ws.Item("near one", what="red block")) == "red block"


def _thing(x: float, y: float, **more: Any) -> Thing:
    size = {"width_m": 0.009, "length_m": 0.011, **more}
    return Thing(box=[0, 0, 1, 1], pixel=[0, 0], top=[x, y, 0.0], grasp_axis=[1, 0, 0],
                 look=[-0.5, 0.0, 0.0, 0.15], score=0.9, **size)  # fmt: skip


def _screws(*at: tuple[float, float]) -> list[Kept]:
    return [
        Kept(f"screw {i}", np.array([x, y, 0.0]), 0.009, 0.011, [-0.5, 0, 0, 0.1])
        for i, (x, y) in enumerate(at, 1)
    ]


def test_identical_items_are_told_apart_by_their_layout() -> None:
    kept = _screws((0.36, 0.03), (0.35, 0.06), (0.33, 0.00))
    shift = np.array([0.054, 0.021])
    things = [_thing(*(k.at[:2] + shift)) for k in kept]
    # A stranger closer to where screw 1 was kept than screw 1 itself.
    things.append(_thing(0.365, 0.035))
    for i, item in enumerate(kept):
        found = match(kept, things, item.name)
        assert found.sure and found.thing == i, found
        assert found.layout.shift == pytest.approx(shift, abs=1e-6)


def test_one_of_two_alike_is_not_sure_and_an_empty_place_is() -> None:
    kept = _screws((0.36, 0.03))
    found = match(kept, [_thing(0.39, 0.03), _thing(0.33, 0.03)], "screw 1")
    assert not found.sure and "more than one" in found.why
    # What is the wrong size or looks different isn't it.
    big = _thing(0.36, 0.03, width_m=0.04, length_m=0.06)
    assert match(kept, [big], "screw 1").thing is None
    # Two others where they should be, and nothing at the third's place.
    kept = _screws((0.36, 0.03), (0.35, 0.06), (0.33, 0.00))
    things = [_thing(0.38, 0.03), _thing(0.37, 0.06)]
    found = match(kept, things, "screw 3", in_view=lambda p: True)
    assert found.thing is None and found.sure and "empty" in found.why


# -- centring --------------------------------------------------------------------------------


def test_a_pick_finds_its_item_among_others_alike_with_the_aim_off(reds: Any) -> None:
    item = reds.space.get("near one")
    assert item.what == "red block" and item.look is not None
    _, out = flow.pick_item(reds.tools, reds.space, "near one")
    assert out["ok"] is True, out
    # One look from where it lined up shows one of the two others.
    assert out["centred"]["others_matched"] >= 1
    assert out["centred"]["aim_off_cm"][:2] == pytest.approx([-3.5, 1.0], abs=0.3)
    assert out["by_sight"]["seen"] == "yes", out["by_sight"]
    assert reds.desk.where()["near one"] == "held"
    assert reds.desk.where()["left one"] == "desk"
    # The arm's aim error is known now, and the others' places with it.
    assert reds.eyes.aim("left")[:2] == pytest.approx([-0.035, 0.01], abs=0.003)
    far = reds.space.get("far one")
    assert far.refined and far.torso[:2] == pytest.approx(RED_AT["far one"], abs=0.004)
    # In the survey's frame it is still where the survey put it.
    T = reds.tools._torso_now()  # noqa: SLF001
    surveyed = reds.eyes.as_surveyed(far, T)
    assert surveyed[:2] == pytest.approx([0.58, 0.13], abs=0.006)
    # So the next pick lines up right at once.
    assert flow.place_in(reds.tools, reds.space, "bin")[1]["stage"]
    _, out = flow.pick_item(reds.tools, reds.space, "far one")
    assert out["ok"] is True and out["centred"]["moves"] == 0, out


def test_a_correction_turns_one_cameras_place_into_anothers(reds: Any) -> None:
    eyes, space = reds.eyes, reds.space
    item = space.get("far one")
    learned = np.array([0.01, 0.0, 0.0])
    assert eyes.correction(item, "left", learned) == pytest.approx(learned)
    eyes._measured("left", np.array([0.03, 0.0, 0.0]))  # noqa: SLF001
    eyes._measured("right", np.array([0.06, 0.02, 0.0]))  # noqa: SLF001
    assert eyes.correction(item, "left", learned)[0] == pytest.approx(0.03)
    # Placed by the left wrist camera: none for that arm, the difference for
    # the other.
    space.update("far one", refined=True, camera="left_arm", aim=[0.03, 0.0, 0.0])
    item = space.get("far one")
    assert eyes.correction(item, "left", learned) is None
    assert eyes.correction(item, "right", None) == pytest.approx([0.03, 0.02, 0.0])
    # Never further than one align moves.
    eyes._measured("right", np.array([0.3, 0.0, 0.0]))  # noqa: SLF001
    assert np.linalg.norm(eyes.correction(item, "right", None)) <= 0.08 + 1e-9
    # A new scene forgets what was measured in the old one.
    reds.desk.epoch += 1
    assert eyes.aim("left") is None


def test_an_object_that_moves_as_the_gripper_comes_in_is_aimed_at_again(
    reds: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools, desk = reds.tools, reds.desk
    # Without a servo: planned moves centre it, and a guard watches it.
    monkeypatch.setattr(
        tools, "servo_on", lambda arm, chosen, prompt, **kw: (None, chosen)
    )
    closed: list[int] = []

    class _Follow:
        def latest(self) -> None:
            return None

        def close(self) -> None:
            closed.append(1)

    monkeypatch.setattr(
        reds.eyes, "follow",
        lambda arm, item, found: sight.WristTrack(_Follow()),
    )  # fmt: skip
    grasp, tries = tools.grasp, []

    def pushed(arm: str, **kw: Any) -> Any:
        tries.append(tools._lined[arm].chosen.track)  # noqa: SLF001
        if len(tries) > 1:
            return grasp(arm, **kw)
        # Someone nudges it 2 cm, and the guard stops the move.
        desk.blocks["near one"]["at"] = np.array([0.50, 0.19])
        tools._lined.pop(arm)  # noqa: SLF001
        tools._guard = SimpleNamespace(verdict=SimpleNamespace(kind="moved"))  # noqa: SLF001
        raise AgentError("Stopped: the object moved 2 cm as the gripper came in.")

    monkeypatch.setattr(tools, "grasp", pushed)
    _, out = flow.pick_item(tools, reds.space, "near one")
    assert out["ok"] is True, out
    assert len(tries) == 2 and all(isinstance(t, sight.WristTrack) for t in tries)
    assert len(closed) == 2
    assert any("it moved" in s for s in out["steps"])
    assert desk.where()["near one"] == "held"


def test_a_wrist_track_says_where_the_item_is_until_the_fingers_hide_it() -> None:
    def seen(x: float, confidence: float = 0.95) -> Any:
        return SimpleNamespace(found=True, confidence=confidence,
                               array=lambda _n: np.array([x, 0.1, 0.2]))  # fmt: skip

    queue = [None, seen(0.40), seen(0.40), seen(0.42), seen(0.5, confidence=0.4)]
    track = sight.WristTrack(SimpleNamespace(latest=lambda: queue.pop(0)))
    assert track.sample() is None
    assert track.sample()[1] == pytest.approx([0, 0, 0])
    assert track.sample()[1] == pytest.approx([0, 0, 0])
    kind, shift = track.sample()
    assert kind == "seen" and shift == pytest.approx([0.02, 0.0, 0.0])
    assert track.sample() is None


# -- checks ----------------------------------------------------------------------------------


def test_jaws_that_stop_on_nothing_are_put_right_by_sight(reds: Any) -> None:
    tools, space = reds.tools, reds.space
    assert flow.pick_item(tools, space, "near one")[1]["ok"]
    check = reds.eyes.between_fingers("left", "near one")
    assert check.yes and check.image[:2] == b"\xff\xd8"
    # The jaws say they hold it, and it lies on the desk.
    reds.desk.blocks["near one"].update(where="desk", at=np.array(RED_AT["near one"]))
    result: dict[str, Any] = {"holding": "yes"}
    assert flow.grip_seen(tools, space, "left", result) == "no"
    assert result["holding"] == "no" and "on the desk" in result["check"]
    assert result["by_sight"]["seen"] == "no"
    assert "still on the desk" in result["by_sight"]["why"]
    assert space.get("near one").status == ws.ON_DESK
    # One like it a little further on may be another: can't tell.
    space.update("near one", status=ws.HELD, arm="left")
    reds.desk.blocks["near one"]["at"] = np.array(RED_AT["near one"]) + (0.012, 0.0)
    check = reds.eyes.between_fingers("left", "near one")
    assert check.answer == "unsure" and "one like it lies" in check.why
    # Gone from its place and not between the fingers: can't tell.
    space.update("near one", status=ws.HELD, arm="left")
    reds.desk.blocks["near one"]["where"] = "gone"
    check = reds.eyes.between_fingers("left", "near one")
    assert check.answer == "unsure" and "is empty" in check.why
    result = {"holding": "unsure"}
    assert flow.grip_seen(tools, space, "left", result, "near one") == "unsure"
    # What the camera sees settles jaws that can't tell.
    reds.desk.blocks["near one"]["where"] = "held"
    assert flow.grip_seen(tools, space, "left", result, "near one") == "yes"
    assert space.get("near one").status == ws.HELD
    assert tools.gripped("left").looked


def test_still_on_desk_uses_a_camera_with_a_clear_view(reds: Any) -> None:
    eyes, desk = reds.eyes, reds.desk
    _away(reds)
    assert eyes.still_on_desk("far one").yes
    desk.blocks["far one"]["at"] = np.array([0.545, 0.10])
    moved = eyes.still_on_desk("far one")
    assert moved.no and "moved" in moved.why
    desk.blocks["far one"]["where"] = "gone"
    assert eyes.still_on_desk("far one").no
    assert eyes.still_on_desk("left one").yes
    # An arm hides the desk from the head camera, and the wrist camera is
    # elsewhere; then that camera is over it.
    desk.blocked = True
    reds.session.tip["position"] = [0.0, 0.6, 0.45]
    assert eyes.still_on_desk("left one").answer == "unsure"
    reds.session.tip["position"] = [0.50, 0.14, TABLE_Z + 0.12]
    eyes._measured("left", np.array([-0.035, 0.01, 0.0]))  # noqa: SLF001
    assert eyes.still_on_desk("left one").yes
    assert eyes.still_on_desk("far one").no


def test_a_drop_is_checked_inside_the_container(reds: Any) -> None:
    tools, space, desk = reds.tools, reds.space, reds.desk
    desk.overhead_off = np.zeros(2)
    flow.survey(tools, space, [{"name": "bin", "words": "blue bin", "container": True}])
    assert flow.pick_item(tools, space, "near one")[1]["ok"]
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is True, out
    assert desk.where()["near one"] == "bin"
    reds.eyes._measured("left", np.zeros(3))  # noqa: SLF001
    reds.session.tip["position"] = [0.58, 0.32, TABLE_Z + 0.2]
    assert reds.eyes.inside("bin", "near one", arm="left").yes
    # One of them is in there, and it is accounted for.
    assert not reds.eyes.inside("bin", "left one", arm="left").yes


def test_items_let_go_over_the_container_by_hand_are_found_in_it(reds: Any) -> None:
    """On the robot one item was let go over a box by hand and taken to be
    missing: the box's kept outline was off then. The next drop's check
    shows one more like it in the box than went in, and that one is it."""
    tools, space, desk = reds.tools, reds.space, reds.desk
    desk.overhead_off = np.zeros(2)
    flow.survey(tools, space, [{"name": "bin", "words": "blue bin", "container": True}])
    assert flow.pick_item(tools, space, "near one")[1]["ok"]
    # Let go over the bin by hand: kept where the gripper was, then missing.
    desk.blocks["far one"].update(where="bin", at=np.array([0.552, 0.32]))
    dropped = [0.552, 0.32, TABLE_Z]
    space.update("far one", status=ws.MISSING, scene=dropped, torso=dropped)
    _, out = flow.place_in(tools, space, "bin")
    assert out["ok"] is True, out
    assert desk.where()["near one"] == "bin"
    assert space.get("far one").status == ws.placed_in("bin")
    # One beside the bin stays where it is.
    assert space.get("left one").status == ws.ON_DESK


def test_without_a_vision_model_every_check_is_unsure(reds: Any) -> None:
    reds.tools._servo = None  # noqa: SLF001
    assert reds.eyes.between_fingers("left", "near one").answer == "unsure"
    assert reds.eyes.changes() is None
    reds.eyes.start()
    reds.eyes.stop()


# -- the watch ---------------------------------------------------------------------------------


def test_the_watch_keeps_the_workspace_right(reds: Any) -> None:
    eyes, space, desk = reds.eyes, reds.space, reds.desk
    _away(reds)
    seen = eyes.changes()
    assert sorted(seen.seen) == ["bin", "far one", "left one", "near one"]
    assert not seen.gone and not seen.moved and seen.new == 0
    # One taken away, one pushed 4 cm, and the bin moved 3 cm.
    desk.blocks["left one"]["where"] = "gone"
    desk.blocks["far one"]["at"] = np.array([0.585, 0.14])
    desk.bin["at"] = desk.bin["at"] + (0.0, 0.03)
    _looks(reds, sight.AGREE - 1)
    assert space.get("left one").status == ws.ON_DESK
    was = np.array(space.get("far one").scene)
    _looks(reds, 1)
    assert space.get("left one").status == ws.MISSING
    far = space.get("far one")
    assert (np.array(far.scene) - was)[:2] == pytest.approx([0.04, 0.0], abs=0.006)
    a, b = np.array(far.grasp)
    assert (a + b)[:2] / 2 == pytest.approx(far.scene[:2], abs=0.006)
    assert space.get("bin").torso[1] == pytest.approx(0.34, abs=0.008)
    line = eyes.line()
    assert "missing: left one (gone from its place)" in line
    assert "far one (moved 4" in line and "bin (moved 3" in line
    assert "looked 0 s ago" in line
    # What was "held" lies where it was.
    space.update("near one", status=ws.HELD, arm="right")
    _looks(reds, sight.AGREE)
    assert space.get("near one").status == ws.ON_DESK


def test_the_watch_says_nothing_near_an_arm_or_while_the_lift_moves(reds: Any) -> None:
    eyes, space, desk = reds.eyes, reds.space, reds.desk
    _away(reds)
    desk.blocks["left one"]["where"] = "gone"
    reds.session.tip["position"] = [0.45, 0.15, 0.5]
    _looks(reds, 5)
    assert space.get("left one").status == ws.ON_DESK
    _away(reds)
    for k in range(5):
        T = np.eye(4)
        T[2, 3] = 0.01 * (k + 1)
        desk.T = T
        assert eyes.tick() is None
    # What a tool did since isn't overwritten.
    assert space.update_if("left one", ws.HELD, status=ws.MISSING) is None
    assert space.get("left one").status == ws.ON_DESK


def test_the_chat_adds_the_line_and_watches_only_during_a_task(
    finder: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from tests.test_agent_flow import THINGS, _desk_chat, _json, _tools_of

    chat, _session, _desk = _desk_chat(finder, tmp_path)
    started: list[int] = []
    monkeypatch.setattr(chat.sight, "start", lambda: started.append(1))
    survey = _tools_of(chat)["survey"]
    reply = asyncio.run(survey.handler({"things": THINGS}))
    assert "on desk: red block, green block, yellow block" in _json(reply)["seen now"]
    assert started == []
    chat._busy = True  # noqa: SLF001
    asyncio.run(survey.handler({"things": THINGS}))
    assert started == [1]


def test_start_and_stop_hold_the_model(reds: Any, monkeypatch: Any) -> None:
    servo, calls = reds.tools._servo, []  # noqa: SLF001
    for name in ("hold", "release"):
        monkeypatch.setattr(servo, name, lambda n=name: calls.append(n))
    monkeypatch.setattr(servo, "warm", lambda sim: calls.append("warm"))
    ticks: list[int] = []
    monkeypatch.setattr(reds.eyes, "tick", lambda: ticks.append(1))
    monkeypatch.setattr(sight, "WATCH_HZ", 200.0)
    reds.eyes.start()
    thread = reds.eyes._thread  # noqa: SLF001
    reds.eyes.start()
    assert reds.eyes._thread is thread  # noqa: SLF001
    while not ticks:
        thread.join(0.01)
    reds.eyes.stop()
    thread.join(2.0)
    assert not thread.is_alive()
    assert calls == ["hold", "warm", "hold", "warm", "release"]


def test_the_survey_measures_what_the_agents_fingers_were_on(
    finder: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    tools, _session, _desk = _world(finder)
    space = _surveyed(tools, tmp_path)
    look = tools.last_look("overhead")
    # 1.2 cm along the red block from its middle.
    ends = [tools.project(look, np.array([x, 0.152, TABLE_Z + 0.02])) for x in (0.45, 0.47)]  # fmt: skip
    things = [{"name": "end of red", "fingers": [*ends[0], *ends[1]]}]
    flow.survey(tools, space, things, fresh=True)
    item = space.get("end of red")
    assert item.sized and item.length == pytest.approx(0.05, abs=0.008)
    assert item.middle[:2] == pytest.approx([0.46, 0.14], abs=0.005)
    assert item.scene[:2] == pytest.approx([0.46, 0.152], abs=0.005)
    # The pick still goes where the fingers were put.
    _, out = flow.pick_item(tools, space, "end of red")
    assert out["centred"]["centred"] is True and out["centred"]["moves"] == 0, out


def test_a_held_item_is_not_taken_for_the_one_beside_it(reds: Any) -> None:
    space, desk = reds.space, reds.desk
    _away(reds)
    # "near one" is held. Its neighbour lies 2 cm from where it was.
    desk.blocks["near one"]["where"] = "gone"
    space.update("near one", status=ws.HELD, arm="right")
    by = np.array(space.get("near one").scene) - np.array(space.get("left one").scene)
    by[0] -= 0.02
    item = space.get("left one")
    desk.blocks["left one"]["at"] = desk.blocks["left one"]["at"] + by[:2]
    space.update(
        "left one",
        scene=[float(v) for v in np.array(item.scene) + by],
        grasp=[[float(v) for v in np.array(p) + by] for p in item.grasp],
    )
    _looks(reds, sight.AGREE + 1)
    assert space.get("near one").status == ws.HELD
    assert space.get("left one").status == ws.ON_DESK


# -- at the rate of a slow model -------------------------------------------------------------


def test_looks_close_together_are_not_yet_a_change(reds: Any) -> None:
    _away(reds)
    reds.desk.blocks["left one"]["where"] = "gone"
    _looks(reds, 2, every=0.4)
    assert reds.space.get("left one").status == ws.ON_DESK
    _looks(reds, 2, every=0.4)
    assert reds.space.get("left one").status == ws.MISSING


def test_the_watch_rests_three_looks_after_each(reds: Any, monkeypatch: Any) -> None:
    clock, waits = [0.0], []

    class _Halt:
        def wait(self, s: float) -> bool:
            waits.append(s)
            return len(waits) > 2

    def look() -> None:
        clock[0] += 0.4

    monkeypatch.setattr(reds.eyes, "tick", look)
    monkeypatch.setattr(sight.time, "monotonic", lambda: clock[0])
    reds.eyes._watch(_Halt())  # noqa: SLF001
    assert waits == pytest.approx([0.5, 1.2, 1.2])


class _Model:
    """A follower on a fake clock: a look every ``period`` that shows the
    item at ``x``, or doesn't (None), or no answer at all (``dead``)."""

    def __init__(self, clock: Any, period: float) -> None:
        self.clock, self.period = clock, period
        self.answers, self.x, self.dead = 0, 0.4, False
        self._next = clock.t + period

    def latest(self) -> Any:
        if self.dead or self.clock.t < self._next:
            return None
        self._next = self.clock.t + self.period
        self.answers += 1
        x = self.x
        return SimpleNamespace(
            found=x is not None, confidence=0.95, array=lambda _n: np.array([x, 0, 0])
        )

    def close(self) -> None: ...


@pytest.mark.parametrize("period", [0.25, 0.4])
def test_the_way_in_keeps_to_the_cameras_rate(period: float) -> None:
    from tests.test_agent import _Clock

    clock = _Clock()
    model, high = _Model(clock, period), [0.08]
    track = sight.WristTrack(model, lambda: high[0], clock=clock)
    assert track.ready(clock.sleep, lambda: None) and clock.t <= period + 0.06
    assert track.pace() * period == pytest.approx(sight.PACE_M)
    # Looks that come at their rate keep the arm going.
    for _ in range(60):
        clock.sleep(0.05)
        track.sample()
        assert not track.late()
    # A look that takes too long: the arm waits, and goes on with the next.
    model._next = clock.t + 1.5  # noqa: SLF001
    began = clock.t
    while not track.late():
        track.sample()
        clock.sleep(0.05)
    assert clock.t - began <= max(sight.LATE_S, 2 * period) + period
    track.wait(clock.sleep, lambda: None)
    assert track.sample()[1] == pytest.approx([0, 0, 0])
    assert not track.late()
    # Low enough for the fingers to hide it, nothing waits.
    high[0] = 0.02
    clock.sleep(5.0)
    assert not track.late()


def test_the_way_in_ends_when_the_item_is_gone_and_goes_on_without_a_model() -> None:
    from tests.test_agent import _Clock

    clock = _Clock()
    model = _Model(clock, 0.4)
    track = sight.WristTrack(model, lambda: 0.08, clock=clock)
    assert track.ready(clock.sleep, lambda: None)
    model.x = None
    clock.sleep(2.0)
    assert track.late()
    with pytest.raises(AgentError, match="no longer shows"):
        track.wait(clock.sleep, lambda: None)
    assert track.lost
    # A model that stopped: no more waits, as on a robot without one.
    model = _Model(clock, 0.4)
    track = sight.WristTrack(model, lambda: 0.08, clock=clock)
    assert track.ready(clock.sleep, lambda: None)
    model.dead = True
    clock.sleep(2.0)
    assert track.late()
    track.wait(clock.sleep, lambda: None)
    assert not track.late() and not track.lost


def test_a_guarded_move_waits_for_a_late_look_and_goes_on(
    reds: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from almond_axol.agent import robot
    from almond_axol.agent.guard import MoveGuard, Verdict, Watch

    waited: list[int] = []
    track = SimpleNamespace(
        sample=lambda arms: None,
        late=lambda: not waited,
        wait=lambda sleep, check: waited.append(1),
        applied=np.zeros(3),
    )
    guard = MoveGuard(reds.session, reds.desk, Watch(arm="left", track=track))
    assert guard._follow(np.zeros(14), 1.0).kind == "wait"  # noqa: SLF001
    once = reds.tools._move_once  # noqa: SLF001
    tries: list[Any] = []

    def slow(*args: Any, **kw: Any) -> Any:
        tries.append(args[2])
        if len(tries) == 1:
            raise robot._Guarded(Verdict("wait", "Waiting."))  # noqa: SLF001
        return once(*args, **kw)

    monkeypatch.setattr(reds.tools, "_move_once", slow)
    at = [0.45, 0.2, 0.4]
    out = reds.tools.move_to("left", at, [0, 0, 0, 1.0], track=track)
    # The same goal again, once the look came.
    assert out["done"] and waited == [1] and tries == [at, at]


def test_the_chats_status_says_which_model_runs(reds: Any) -> None:
    status = reds.eyes.status()
    assert status["running"] == "colour" and "note" not in status
    reds.tools._servo = None  # noqa: SLF001
    assert reds.eyes.status() == {"model": None, "running": None}


class _Phrases:
    """The desk's blocks as SAM 3 finds parts: by what they look like, not
    by a trade name, and the gripper's fingers with them."""

    name = "sam3"
    knows_words = True

    def __init__(self) -> None:
        self.colours = ColourSegmenter()
        self.asked: list[str] = []
        self.points: list[int] = []

    def concept(self, rgb: Any, words: str, size: Any) -> Any:
        self.asked.append(words)
        if words != "red metal part":
            return []
        finger = np.zeros((size[1], size[0]), bool)
        finger[-40:, 200:230] = True
        found = self.colours.concept(rgb, "red", size)
        return [*((m, 0.88) for m, _ in found), (finger, 0.6)]

    def everything(self, rgb: Any, points: Any, size: Any) -> Any:
        self.points.append(len(points))
        return []

    def close(self) -> None: ...


def test_a_name_the_model_does_not_know_is_found_by_its_look_and_kept(
    reds: Any,
) -> None:
    from almond_axol.servo.runner import ServoRunner

    space, model = reds.space, _Phrases()
    for name in RED_AT:
        space.update(name, what="resistor", looks="red metal part")
    reds.tools._servo = ServoRunner(None, factory=lambda: model, mode="inline")  # noqa: SLF001
    reds.session.tip["position"] = [0.535, 0.16, TABLE_Z + 0.12]
    found, why = reds.eyes.find("left", space.get("near one"))
    assert found is not None, why
    assert found.point[:2] == pytest.approx(RED_AT["near one"], abs=0.005)
    # The name first, then the look, and no search all over the desk.
    assert model.asked[0] == "resistor" and "red metal part" in model.asked
    assert max(model.points, default=0) <= 3
    assert space.get("near one").phrase == "red metal part"
    # What worked is asked first from then on, for others of its kind too.
    space.update("far one", phrase="")
    item = space.get("far one")
    assert ws.phrases(item, space.items())[0] == "red metal part"
    model.asked.clear()
    assert reds.eyes.find("left", item)[0] is not None
    assert model.asked == ["red metal part"]


def test_what_to_ask_for_in_order() -> None:
    item = ws.Item("far resistor", looks="Black metal part")
    assert ws.phrases(item) == ("resistor", "black metal part", "small object")
    item.phrase = "black metal part"
    assert ws.phrases(item) == ("black metal part", "resistor", "small object")


def test_a_long_look_is_asked_for_in_a_few_words() -> None:
    """Recorded on a robot: the long one found nothing, the short one every
    resistor."""
    for looks, short in (
        ("black ribbed rectangular metal part with wire ends", "black metal part"),
        ("small silver metal screw", "small silver metal screw"),
        ("Open, rectangular white cardboard box", "open cardboard box"),
        ("", ""),
    ):
        assert ws._short(looks) == short  # noqa: SLF001


def test_the_model_loads_when_the_chat_opens_and_the_agent_is_told_of_it(
    finder: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from almond_axol.agent.chat import SYSTEM_PROMPT
    from tests.test_agent_flow import _desk_chat

    chat, _session, _desk = _desk_chat(finder, tmp_path)
    warmed: list[bool] = []
    monkeypatch.setattr(finder, "warm", lambda sim: warmed.append(sim))
    asyncio.run(chat.handle({"type": "open"}))
    assert warmed == [True]
    status = {"model": "sam3", "running": None, "loaded": False}
    monkeypatch.setattr(finder, "status", lambda sim: status)
    assert "SAM 3 is installed" in chat.state()["vision_model"]
    status.update(running="sam3", loaded=True, encoder="TensorRT")
    assert chat.state()["vision_model"] == "SAM 3 is running on TensorRT."
    assert "You have SAM 3" in SYSTEM_PROMPT
    # A robot without one isn't asked to load it.
    chat.tools._servo = None  # noqa: SLF001
    asyncio.run(chat.handle({"type": "open"}))
    assert len(warmed) == 1
