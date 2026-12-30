"""One ID and one calibration document per robot, whatever hub it is on."""

from __future__ import annotations

import asyncio
import io
import json
import os
import urllib.error
from types import SimpleNamespace
from unittest import mock

import pytest

from almond_axol.cli import calibration as cli
from almond_axol.constants import ARM_JOINTS
from almond_axol.motor import Joint, MotorError
from almond_axol.robot import calibration, robot_id
from almond_axol.robot import calibration_cloud as cloud
from almond_axol.robot.config import ArmConfig
from almond_axol.rt import robot as rt_robot
from tests.test_motor_correction_bringup import KEY, MOTOR, correction

FRICTION = {"fc": 0.4, "k": 100.0, "fv": 0.1, "fo": 0.0}
OLD_GAINS = correction().gains
REAL_DOWNLOAD = rt_robot._download_calibration


def motors(name: str, **replaced: str) -> dict[str, str]:
    return {slot: f"{name}-{slot}" for slot in robot_id._SLOTS} | {
        k.replace("__", "."): v for k, v in replaced.items()
    }


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """Switches between computers, each with its own ~/.almond."""

    def use(name: str) -> None:
        home = tmp_path / name
        home.mkdir(exist_ok=True)
        local, factory = home / "calibration.json", home / "factory.json"
        for module in (calibration, cli):
            monkeypatch.setattr(module, "CALIBRATION_PATH", local)
        monkeypatch.setattr(calibration, "FACTORY_CALIBRATION_PATH", factory)
        monkeypatch.setattr(calibration.load_calibration, "__defaults__", (local,))
        monkeypatch.setattr(
            calibration.save_factory_calibration, "__defaults__", (factory,)
        )
        monkeypatch.setitem(
            calibration._update_joint_calibration.__kwdefaults__, "path", local
        )
        monkeypatch.setattr(robot_id, "ROBOT_PATH", home / "robot.json")

    use("factory")
    return use


@pytest.fixture
def bucket(monkeypatch) -> dict[str, bytes]:
    stored: dict[str, bytes] = {}

    def urlopen(req, timeout):
        url = req.full_url
        if req.get_method() == "POST":
            stored[url.rsplit("/", 1)[1]] = req.data
            return io.BytesIO()
        name = url.rsplit("/", 1)[1]
        if name not in stored:
            raise urllib.error.HTTPError(url, 400, "missing", {}, io.BytesIO())
        return io.BytesIO(stored[name])

    monkeypatch.setattr(cloud.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cli, "supabase_credentials", lambda: ("https://x", "key"))
    monkeypatch.setattr(rt_robot, "_download_calibration", REAL_DOWNLOAD)
    return stored


def calibrate(hub: str) -> None:
    calibration.update_joint_calibration(
        *KEY, motor_correction=correction(), hub_serial=hub
    )
    calibration.update_joint_calibration(
        "left", "elbow", friction=FRICTION, com=(0.0, 0.1, 0.2), hub_serial=hub
    )


def start(ids: dict[str, str], hub: str, monkeypatch) -> SimpleNamespace:
    """The part of a bring-up that finds the robot and its corrections."""

    async def read(side: str, _motors) -> dict[str, str]:
        return {k: v for k, v in ids.items() if k.startswith(side)}

    async def identity(_driver):
        return MOTOR

    monkeypatch.setattr(rt_robot, "read_arm_motors", read)
    monkeypatch.setattr(rt_robot, "read_motor_identity", identity)
    monkeypatch.setattr(rt_robot, "hub_serial", lambda: hub)
    monkeypatch.setattr(
        rt_robot, "AxolConfig", lambda: SimpleNamespace(right=ArmConfig())
    )
    driver = mock.MagicMock(spec=rt_robot.MyActuatorMotor)
    arm = SimpleNamespace(
        motors={Joint.SHOULDER_1: SimpleNamespace(_driver=driver)},
        _joint_offsets=[0.0] * 8,
        _arm_config=ArmConfig(),
    )
    axol = SimpleNamespace(
        motor_corrections=None,
        _arms=lambda: [(0, SimpleNamespace(motors={})), (1, arm)],
        _link=SimpleNamespace(correct=mock.AsyncMock()),
        gains=arm._arm_config.shoulder_1,
    )
    for name in (
        "_drop_correction_gains",
        "_apply_correction_gains",
        "_saved_calibration",
    ):
        setattr(axol, name, getattr(rt_robot.Axol, name))

    async def run() -> None:
        await rt_robot.Axol._identify_robot(axol)  # type: ignore[arg-type]
        await rt_robot.Axol._send_motor_corrections(axol)  # type: ignore[arg-type]

    asyncio.run(run())
    return axol


def test_calibration_follows_the_robot_to_another_hub_and_computer(
    computer, bucket, monkeypatch, caplog
) -> None:
    ax = robot_id.note_robot(motors("a"), "test hub")
    calibrate("test hub")
    cli.push_local("test hub")
    assert list(bucket) == [f"{ax}.json"]  # one document, with everything
    document = json.loads(bucket[f"{ax}.json"])
    assert document["left"]["elbow"]["friction"] == FRICTION
    assert document["right"]["shoulder_1"]["motor_correction"]

    computer("customer")
    axol = start(motors("a"), "final hub", monkeypatch)
    assert axol.corrected_motors == {KEY}
    assert axol.gains.kd == OLD_GAINS["kd"]
    assert "Start it again" in caplog.text
    assert (
        calibration.joint_calibration("left", "elbow", "final hub")["friction"]
        == FRICTION
    )
    # The next start is offline and has it all.
    bucket.clear()
    caplog.clear()
    axol = start(motors("a"), "final hub", monkeypatch)
    assert axol.corrected_motors == {KEY}
    assert not caplog.text


def test_two_robots_on_one_hub_do_not_mix(computer, bucket, monkeypatch) -> None:
    robot_id.note_robot(motors("a"), "test hub")
    calibrate("test hub")
    cli.push_local("test hub")
    axol = start(motors("b"), "test hub", monkeypatch)
    assert axol.corrected_motors == set()
    assert axol.gains == ArmConfig().shoulder_1
    assert calibration.joint_calibration("left", "elbow", "test hub") == {}
    with pytest.raises(SystemExit):
        cli.push_local("test hub")
    # And back on: its own is found again.
    assert start(motors("a"), "test hub", monkeypatch).corrected_motors == {KEY}


def test_an_older_robot_is_found_by_its_hub(computer, bucket, monkeypatch) -> None:
    bucket["old%20hub.json"] = json.dumps(
        {
            "version": 1,
            "hub_serial": "old hub",
            "left": {"elbow": {"friction": FRICTION}},
        }
    ).encode()
    start(motors("a"), "old hub", monkeypatch)
    saved = calibration.joint_calibration("left", "elbow", "old hub")
    assert saved["friction"] == FRICTION
    # Its next upload keeps that and goes under its ID.
    calibration.update_joint_calibration(
        *KEY, motor_correction=correction(), hub_serial="old hub"
    )
    cli.push_local("old hub")
    document = json.loads(bucket[f"{robot_id.robot_id(motors('a'))}.json"])
    assert document["left"]["elbow"]["friction"] == FRICTION
    assert document["right"]["shoulder_1"]["motor_correction"]


def test_a_file_from_before_the_id_still_loads(computer) -> None:
    calibrate("hub")  # no motors read yet
    robot_id.note_robot(motors("a"), "hub")
    assert calibration.joint_calibration("left", "elbow", "hub")
    assert not calibration.joint_calibration("left", "elbow", "another hub")


def test_a_replaced_motor_keeps_the_calibration(computer) -> None:
    before = robot_id.note_robot(motors("a"), "hub")
    calibrate("hub")
    after = robot_id.note_robot(motors("a", right__elbow="new"), "hub")
    assert after != before
    assert calibration.joint_calibration("left", "elbow", "hub")
    assert robot_id.known_robot_id("hub") == after


def test_a_missing_motor_changes_nothing(computer) -> None:
    ax = robot_id.note_robot(motors("a"), "hub")
    some = motors("a")
    del some["left.wrist_3"]
    assert robot_id.note_robot(some, "hub") == ax
    assert robot_id.note_robot(some, "other hub") is None


def test_one_arm_of_another_robot_does_not_get_the_last_ones(computer) -> None:
    ax = robot_id.note_robot(motors("a"), "hub")
    calibrate("hub")
    one_arm = {k: v for k, v in motors("b").items() if k.startswith("left")}
    assert robot_id.note_robot(one_arm, "hub") is None
    assert calibration.joint_calibration("left", "elbow", "hub") == {}
    # What is saved now starts a file of its own.
    calibration.update_joint_calibration(
        "left", "shoulder_2", motor_correction=correction(), hub_serial="hub"
    )
    document = json.loads(calibration.CALIBRATION_PATH.read_text())
    assert list(document["left"]) == ["shoulder_2"]
    assert "robot_id" not in document and "right" not in document
    # With both arms on, that file is its robot's.
    bx = robot_id.note_robot(motors("b"), "hub")
    assert bx not in (None, ax)
    assert calibration.joint_calibration("left", "shoulder_2", "hub")


def test_one_arm_of_the_same_robot_keeps_it(computer) -> None:
    ax = robot_id.note_robot(motors("a"), "hub")
    calibrate("hub")
    one_arm = {k: v for k, v in motors("a").items() if k.startswith("left")}
    assert robot_id.note_robot(one_arm, "hub") == ax
    assert calibration.joint_calibration("left", "elbow", "hub")


def test_the_cloud_is_asked_until_it_answers(computer, bucket, monkeypatch) -> None:
    offline = mock.Mock(side_effect=OSError("offline"))
    with mock.patch.object(cloud.urllib.request, "urlopen", offline):
        start(motors("a"), "hub", monkeypatch)
        start(motors("a"), "hub", monkeypatch)
    assert offline.call_count == 2
    assert calibration.factory_calibration_missing("hub")
    start(motors("a"), "hub", monkeypatch)  # told that there is none
    assert not calibration.factory_calibration_missing("hub")
    os.utime(calibration.FACTORY_CALIBRATION_PATH, (0, 0))
    assert calibration.factory_calibration_missing("hub")


def test_motor_ids_are_read_twice_and_ignore_zero_and_firmware() -> None:
    def arm(values):
        x = mock.MagicMock(spec=rt_robot.MyActuatorMotor)
        x.get_factory_data = mock.AsyncMock(side_effect=values)
        return {ARM_JOINTS[0]: SimpleNamespace(_driver=x)}

    def read(values):
        return asyncio.run(robot_id.read_arm_motors("left", arm(values)))

    one, other = (260807, 53781, 1, 524288), (260807, 53782, 1, 524288)
    ids = read([one, one])
    assert ids["left.shoulder_1"].startswith("MA-")
    # Zeroing may set the direction.
    assert read([(260807, 53781, 0, 524288)] * 2) == ids
    assert read([other, other]) != ids
    assert read([one, other]) == {}
    with pytest.raises(MotorError):
        read(MotorError("silent"))
