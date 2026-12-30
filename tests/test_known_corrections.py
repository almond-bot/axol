"""Corrections are found by motor: kept, asked for, or shipped."""

from __future__ import annotations

import argparse
import io
import json
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

import pytest

from almond_axol.cli import calibration as cli
from almond_axol.cli.tune import motor as tune_motor
from almond_axol.robot import calibration_cloud as cloud
from almond_axol.robot import known_corrections as known
from almond_axol.robot.motor_correction import MotorIdentity
from tests.test_motor_correction_bringup import MOTOR, correction

HERE = ("right", "shoulder_1", MOTOR)


def test_an_answer_is_kept_for_an_offline_start(monkeypatch) -> None:
    ask = mock.Mock(return_value=correction())
    monkeypatch.setattr(known, "fetch_motor_correction", ask)
    assert known.known_correction(*HERE).motor == MOTOR
    ask.side_effect = RuntimeError("offline")
    assert known.known_correction(*HERE).gains == correction().gains
    ask.assert_called_once()


@pytest.mark.parametrize("answer", [None, RuntimeError("offline")])
def test_a_motor_without_one_is_asked_for_again_later(monkeypatch, answer) -> None:
    ask = mock.Mock(side_effect=[answer, answer, correction()])
    monkeypatch.setattr(known, "fetch_motor_correction", ask)
    assert known.known_correction(*HERE) is None
    assert known.known_correction(*HERE) is None
    assert ask.call_count == 1
    monkeypatch.setattr(known, "_ASK_AGAIN_S", 0.0)
    assert known.known_correction(*HERE) is None
    assert known.known_correction(*HERE).motor == MOTOR


def test_the_shipped_one_serves_offline(monkeypatch) -> None:
    monkeypatch.setattr(known, "_shipped", lambda: {HERE: correction()})
    monkeypatch.setattr(
        known, "fetch_motor_correction", mock.Mock(side_effect=RuntimeError("offline"))
    )
    assert known.known_correction(*HERE).motor == MOTOR
    assert known.known_correction("right", "shoulder_1", MotorIdentity(1, 2)) is None


def test_a_damaged_cache_is_asked_past(monkeypatch) -> None:
    monkeypatch.setattr(known, "fetch_motor_correction", lambda *_, **__: correction())
    name = f"right-shoulder_1-{MOTOR.firmware}-{MOTOR.encoder_zero}"
    for text in ("not json", json.dumps({name: {"motor_correction": {"motor": 1}}})):
        known.CACHE_PATH.write_text(text)
        assert known.known_correction(*HERE).motor == MOTOR


def test_upload_and_download_use_the_same_object(monkeypatch) -> None:
    stored: dict[str, bytes] = {}

    def urlopen(req, timeout):
        if isinstance(req, str):
            path = req.split("/object/public/")[1]
            if path not in stored:
                raise urllib.error.HTTPError(req, 400, "missing", {}, io.BytesIO())
            return io.BytesIO(stored[path])
        stored[req.full_url.split("/object/")[1]] = req.data
        return io.BytesIO()

    monkeypatch.setattr(cloud.urllib.request, "urlopen", urlopen)
    assert cloud.fetch_motor_correction(*HERE) is None
    cloud.push_motor_correction(("https://x", "k"), *HERE[:2], correction())
    assert cloud.fetch_motor_correction(*HERE) == correction()
    # A document of another motor is refused, wherever it is stored.
    (path,) = stored
    other = path.replace(str(MOTOR.encoder_zero), "7")
    stored[other] = stored[path]
    with pytest.raises(RuntimeError, match="another motor"):
        cloud.fetch_motor_correction(*HERE[:2], MotorIdentity(MOTOR.firmware, 7))


def test_push_motors_only_leaves_the_hub_document_alone(monkeypatch) -> None:
    pushed = []
    local = {"left": {}, "right": {"shoulder_1": {"motor_correction": None}}}
    monkeypatch.setattr(cli, "load_calibration", lambda *_, **__: local)
    monkeypatch.setattr(cli, "supabase_credentials", lambda: ("u", "k"))
    monkeypatch.setattr(cli, "push_calibration", mock.Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        cli, "push_motor_correction", lambda c, s, j, m: pushed.append((s, j, m.motor))
    )
    args = argparse.Namespace(hub_serial="h", dry_run=False, motors_only=True)
    with pytest.raises(SystemExit):
        cli.run_push(args)
    local["right"]["shoulder_1"]["motor_correction"] = correction().to_json()
    with redirect_stdout(io.StringIO()):
        cli.run_push(argparse.Namespace(**{**vars(args), "dry_run": True}))
        assert pushed == []
        cli.run_push(args)
    assert pushed == [HERE]


def test_tune_motor_survives_a_failed_upload(monkeypatch, capsys) -> None:
    push = mock.Mock(side_effect=RuntimeError("no internet"))
    monkeypatch.setattr(tune_motor, "push_motor_correction", push)
    monkeypatch.setattr(tune_motor, "supabase_credentials", lambda: None)
    tune_motor.upload_correction("right", "shoulder_1", correction())
    push.assert_not_called()
    assert "this computer only" in capsys.readouterr().out
    monkeypatch.setattr(tune_motor, "supabase_credentials", lambda: ("u", "k"))
    tune_motor.upload_correction("right", "shoulder_1", correction())
    assert "not uploaded: no internet" in capsys.readouterr().out
