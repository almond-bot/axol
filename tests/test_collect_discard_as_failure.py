"""An operator's discard is kept as an ``outcome: failure`` MCAP episode.

Like test_collect_save_rejection, this extracts the nested session code with
``ast`` so the save decisions run without cameras, CAN or a recorder process.
The real file numbering and metadata are covered in test_mcap_recording
(``SessionTest.test_failures_number_like_saves``).
"""

from __future__ import annotations

import ast
import inspect
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from almond_axol.cli import collect_data
from almond_axol.vr.models import VRState


def _session_ast() -> ast.FunctionDef:
    return ast.parse(inspect.getsource(collect_data._run_session)).body[0]


def _assign(tree: ast.AST, name: str) -> ast.Assign:
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    )


def _if(tree: ast.AST, test: str) -> ast.If:
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == test
    )


# -- the session setup -------------------------------------------------------


def _setup_steps(session: ast.FunctionDef) -> list[ast.stmt]:
    """The setup lines that decide whether discards can be kept, and warn."""
    keep = _assign(session, "keep_discards")
    index = session.body.index(keep)
    warning = session.body[index + 1]
    assert isinstance(warning, ast.If) and "mcap_mode" in ast.unparse(warning.test)
    return [keep, warning]


def _setup(*, mcap: bool, keep: bool) -> tuple[bool, Mock]:
    logger = Mock()
    namespace = {
        "cfg": SimpleNamespace(save_discards_as_failure=keep),
        "mcap_mode": mcap,
        "_logger": logger,
    }
    module = ast.Module(body=_setup_steps(_session_ast()), type_ignores=[])
    exec(compile(module, "<discard-setup>", "exec"), namespace)
    return namespace["keep_discards"], logger


@pytest.mark.parametrize(
    ("mcap", "keep", "expected"),
    [(True, True, True), (True, False, False), (False, False, False)],
)
def test_discards_are_kept_only_for_mcap_with_the_switch_on(mcap, keep, expected):
    keep_discards, logger = _setup(mcap=mcap, keep=keep)
    assert keep_discards is expected
    logger.warning.assert_not_called()


def test_the_switch_with_a_lerobot_dataset_warns_and_deletes():
    keep_discards, logger = _setup(mcap=False, keep=True)
    assert keep_discards is False
    logger.warning.assert_called_once()
    message = logger.warning.call_args.args[0]
    assert "works only with MCAP episodes" in message
    assert "Discarded takes are deleted" in message


# -- the main loop's decision ----------------------------------------------


def _main_loop_steps() -> list[ast.stmt]:
    """The outer loop's statements from the discard record to the decision."""
    session = _session_ast()
    operator_discard = _assign(session, "operator_discard")
    loop = next(
        node
        for node in ast.walk(session)
        if isinstance(node, ast.While) and operator_discard in node.body
    )
    quality_gate = _if(loop, "recording and mantis_mode")
    empty_take = loop.body[loop.body.index(quality_gate) - 1]
    assert "captured_rows == 0" in ast.unparse(empty_take)
    decision = _assign(loop, "save_as_failure")
    fallback = loop.body[loop.body.index(decision) + 1]
    assert "not save_as_failure" in ast.unparse(fallback.test)
    steps = [operator_discard, empty_take, quality_gate, decision, fallback]
    # The discard is recorded before any automatic rejection can set rerecord.
    order = [loop.body.index(step) for step in steps]
    assert order == sorted(order), order
    return steps


def _decide(
    *,
    rerecord: bool,
    rows: int = 30,
    capture_failure: str | None = None,
    mcap: bool = True,
    keep: bool = True,
    mantis: bool = False,
    qa: collect_data.EpisodeQAStats | None = None,
) -> tuple[bool, bool]:
    """Run the setup and loop steps; returns (save_as_failure, rerecord)."""
    with tempfile.TemporaryDirectory() as root:
        namespace = {
            **vars(collect_data),
            "_logger": Mock(),
            "teleop": Mock(),
            "VRState": VRState,
            "_reject_take": Mock(),
            "cfg": SimpleNamespace(qa_gate=True, save_discards_as_failure=keep),
            "recording": True,
            "rerecord": rerecord,
            "captured_rows": rows,
            "capture_failure": capture_failure,
            "qa": qa or collect_data.EpisodeQAStats(total_frames=100),
            "mcap_mode": mcap,
            "mantis_mode": mantis,
            "episode_idx": 0,
            "dataset_root": Path(root),
        }
        steps = _setup_steps(_session_ast()) + _main_loop_steps()
        module = ast.Module(body=steps, type_ignores=[])
        exec(compile(module, "<discard-decision>", "exec"), namespace)
    _decide.headset = [
        c.args[0] for c in namespace["teleop"].send_feedback_state.call_args_list
    ]
    return namespace["save_as_failure"], namespace["rerecord"]


def test_an_operator_discard_with_frames_is_kept():
    assert _decide(rerecord=True) == (True, True)
    # The headset stays in SAVING (sent at the discard) until the write ends.
    assert _decide.headset == []


@pytest.mark.parametrize("options", [{"rows": 0}, {"capture_failure": "camera lost"}])
def test_a_discard_with_nothing_to_keep_lets_the_headset_go_back_to_ready(options):
    assert _decide(rerecord=True, **options) == (False, True)
    assert _decide.headset == [VRState.DATA_COLLECTION]


def test_a_deleted_discard_with_the_switch_off_sends_nothing_more():
    assert _decide(rerecord=True, keep=False) == (False, True)
    assert _decide.headset == []


def test_discards_are_deleted_unless_the_switch_is_on():
    assert collect_data.CollectDataConfig.save_discards_as_failure is False


def test_a_normal_save_is_not_a_failure():
    assert _decide(rerecord=False) == (False, False)


@pytest.mark.parametrize(
    "options",
    [
        {"rows": 0},  # empty take
        {"capture_failure": "Left camera disconnected"},
        {"mcap": False},  # LeRobot datasets have no outcome
        {"keep": False},  # turned off
    ],
)
def test_a_discard_is_deleted_when_there_is_nothing_to_keep(options):
    assert _decide(rerecord=True, **options) == (False, True)


def test_an_empty_take_rejected_automatically_is_never_kept():
    # rerecord becomes True here, but the operator didn't discard.
    assert _decide(rerecord=False, rows=0) == (False, True)


def test_a_quality_gate_rejection_is_never_kept():
    bad = collect_data.EpisodeQAStats(total_frames=100, stale_frames=50)
    assert _decide(rerecord=False, mantis=True, qa=bad) == (False, True)


# -- wrapping up the take ----------------------------------------------------


def _wrap_up(*, save_error: BaseException | None = None, **kwargs):
    control = collect_data._QueueCollectControl(threading.Event())
    control.enable_episode_metadata()
    control.push("meta object=mug")
    control.note_ready(2)
    control.note_recording()
    recorder = Mock()
    recorder.episode_count.return_value = 2
    recorder.save_episode.side_effect = save_error
    namespace = {
        **vars(collect_data),
        "control": control,
        "recorder": recorder,
        "_discard_episode": Mock(),
        "restore_dataset_ownership": Mock(),
        "dataset_root": None,
        "episodes_recorded": 0,
        "episode_idx": 1,
    }
    session = _session_ast()
    names = {"_reject_take", "_save_take", "_wrap_up_episode"}
    functions = [
        node
        for node in session.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {f.name for f in functions} == names
    # The fake session counter lives in this namespace, not a closure.
    for function in functions:
        for index, node in enumerate(function.body):
            if isinstance(node, ast.Nonlocal):
                function.body[index] = ast.copy_location(
                    ast.Global(names=node.names), node
                )
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, "<episode-wrap-up>", "exec"), namespace)
    namespace["_wrap_up_episode"](
        True, kwargs.pop("rerecord", True), 30, None, **kwargs
    )
    return control, recorder, namespace


def test_a_kept_discard_is_saved_as_failure():
    control, recorder, namespace = _wrap_up(save_as_failure=True)
    calls = [name for name, *_ in recorder.mock_calls if name != "episode_count"]
    # The outcome is set before the save, which sends it to the recorder.
    assert calls == ["set_outcome", "set_episode_metadata", "save_episode"]
    recorder.set_outcome.assert_called_once_with("failure")
    recorder.set_episode_metadata.assert_called_once_with({"object": "mug"})
    namespace["_discard_episode"].assert_not_called()
    namespace["restore_dataset_ownership"].assert_called_once()
    assert namespace["episodes_recorded"] == 1
    snapshot = control.snapshot()
    assert snapshot["episodesRecorded"] == 1
    assert "notice" not in snapshot
    # The retake keeps the operator's notes, as a deleted discard does.
    assert control.episode_metadata() == {"object": "mug"}


def test_a_refused_failure_save_is_reported_and_not_counted():
    control, recorder, namespace = _wrap_up(
        save_as_failure=True, save_error=RuntimeError("Video encoder dropped frames")
    )
    assert "Video encoder dropped frames" in control.snapshot()["notice"]["message"]
    assert control.snapshot()["episodesRecorded"] == 0
    assert namespace["episodes_recorded"] == 0
    namespace["restore_dataset_ownership"].assert_not_called()


def test_a_dataset_save_error_still_ends_the_session():
    with pytest.raises(collect_data.RecorderDatasetSaveError):
        _wrap_up(
            save_as_failure=True,
            save_error=collect_data.RecorderDatasetSaveError("commit failed"),
        )


def test_a_discard_not_kept_is_deleted():
    control, recorder, namespace = _wrap_up()
    namespace["_discard_episode"].assert_called_once()
    recorder.save_episode.assert_not_called()
    recorder.set_outcome.assert_not_called()
    assert control.snapshot()["episodesRecorded"] == 0


def test_a_normal_save_keeps_its_outcome_and_clears_the_notes():
    control, recorder, namespace = _wrap_up(rerecord=False)
    # The main loop sets a save's outcome; the wrap-up doesn't touch it.
    recorder.set_outcome.assert_not_called()
    recorder.save_episode.assert_called_once()
    assert namespace["episodes_recorded"] == 1
    assert control.episode_metadata() == {}


# -- what the operator sees ----------------------------------------------------


def _discard_label(control: collect_data._QueueCollectControl) -> str:
    (button,) = [c for c in control.snapshot()["controls"] if c["command"] == "r"]
    return button["label"]


def test_the_panel_labels_discard_as_save_as_failure_when_kept():
    control = collect_data._QueueCollectControl(threading.Event())
    control.enable_discard_saves()
    control.note_ready(3)
    control.note_recording()
    assert _discard_label(control) == "Save as failure"
    assert control.snapshot()["message"] == (
        "Recording. Save the episode, or save it as a failure."
    )
    control.note_saving()
    control.note_saved_failure()
    control.note_ready(4)
    snapshot = control.snapshot()
    assert snapshot["message"].startswith("Episode 3 saved as a failure. ")
    assert snapshot["episodesRecorded"] == 1
    # Said once: the next ready message is the plain one.
    control.note_ready(4)
    assert "failure" not in control.snapshot()["message"]


def test_the_panel_keeps_discard_when_discards_are_deleted():
    control = collect_data._QueueCollectControl(threading.Event())
    control.note_ready(1)
    control.note_recording()
    assert _discard_label(control) == "Discard episode"
    assert control.snapshot()["message"] == (
        "Recording. Save or discard the episode to end it."
    )


def test_a_control_without_the_failure_hook_still_counts_the_save():
    # A downstream package may hand in its own control with only note_saved.
    control = SimpleNamespace(note_saved=Mock(), note_rejected=Mock())
    recorder = Mock()
    namespace = {
        **vars(collect_data),
        "control": control,
        "recorder": recorder,
        "restore_dataset_ownership": Mock(),
        "dataset_root": None,
        "episodes_recorded": 0,
        "episode_idx": 0,
    }
    (save,) = [
        node
        for node in _session_ast().body
        if isinstance(node, ast.FunctionDef) and node.name == "_save_take"
    ]
    save.body = [
        ast.copy_location(ast.Global(names=n.names), n)
        if isinstance(n, ast.Nonlocal)
        else n
        for n in save.body
    ]
    exec(compile(ast.Module(body=[save], type_ignores=[]), "<save>", "exec"), namespace)
    assert namespace["_save_take"](failure=True) is True
    control.note_saved.assert_called_once_with()


def test_the_headset_is_told_when_discards_are_kept():
    from almond_axol.lerobot.teleop.teleop_vr import AxolVRTeleop

    teleop = AxolVRTeleop.__new__(AxolVRTeleop)
    teleop._vr_server = Mock()
    teleop._loop = None  # no event loop: announce only
    teleop.send_feedback_discard_saves(True)
    teleop._vr_server.set_announce.assert_called_once_with("discard_saves", True)
    teleop._vr_server.set_announce.reset_mock()
    teleop.send_feedback_discard_saves(False)
    teleop._vr_server.set_announce.assert_called_once_with("discard_saves", None)
