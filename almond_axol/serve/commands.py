"""The curated catalog of ``axol`` CLI commands the web UIs expose.

Each command maps to a real ``axol <cli>`` invocation, grouped for the UI
(Operate / Diagnostics / Calibrate / Setup). Its configuration surface is
introspected on demand (see :mod:`.introspect`): draccus commands expose their
nested config dataclass; argparse commands expose their flags/options. Commands
whose imports fail (missing ``lerobot``, ZED SDK, mujoco, …) are simply marked
unavailable so the rest of the catalog still loads.

Only commands some UI surface actually launches belong here: the control
panel's five operations, Mantis tracker-runtime setup, and the diagnostics
dashboard's tests, tuning tools (``tune.pid`` / ``tune.friction``, whose
``--save`` writes this robot's calibration file), CAN bring-up buttons, and
motor calibration tools. Everything else — install-time commands (``gst.*``,
``jetson.setup``, ``can.driver``), ``tune.repeatability``, one-off checks
(``motor.info`` / ``motor.health``, whose read set the dashboard's motor tiles
show live), the remote ``inference-server``, and ``serve`` itself — stays
CLI-only.

``motor.restore-config`` is also CLI-only: it consumes a snapshot file, and a
browser form can only name a path on the serve host, so the dashboard offers
the read half (``motor.dump-config``) and single-parameter writes instead.

:data:`COMMANDS` is a registry rather than a fixed table: a package that builds
on ``almond-axol`` can :func:`register` its own commands before calling
:func:`~almond_axol.serve.create_app`, and they flow through the API and the
web panel like the built-in ones. Everything the serve layer needs to launch a
command — whether it runs in-process, what it does with cameras, which settings
it inherits — is declared on its :class:`CommandDef` rather than branched on
its id, so registration is the only integration point.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from .introspect import Schema, build_argparse_schema, build_schema, restrict_schema

# Display order for the catalog's category groups.
CATEGORY_ORDER = ["Operate", "Diagnostics", "Calibrate", "Setup"]


# A ``field_suggestions`` provider: no arguments, returns the suggestion rows
# (``value`` required, ``label`` optional secondary text).
SuggestionProvider = Callable[[], Sequence[Mapping[str, Any]]]


class CommandDef:
    """A launchable command and how to introspect its configuration.

    A command with an ``entrypoint`` is an *operation*: the serve layer runs it
    in-process (:class:`~almond_axol.serve.runner.OperationRunner`) so it shares
    the persistent robot connection, and the control panel gives it a panel of
    its own. Everything else is spawned as a ``python -m <module> <cli>``
    subprocess by :class:`~almond_axol.serve.manager.SessionManager`.

    An operation's entrypoint must match one of::

        def _run(cfg, *, stop_event=None, control=None) -> None:   # thread
        async def _run(cfg) -> None:                               # async

    ``control`` is passed only when ``episode_control`` is set; see that
    argument for the object's protocol.
    """

    def __init__(
        self,
        id: str,
        cli: str,
        label: str,
        description: str,
        category: str,
        kind: str,
        loader: Callable[[], Any],
        *,
        sim_capable: bool = False,
        requires_hardware: bool = False,
        uses_can_bus: bool = True,
        drives_motors: bool = False,
        entrypoint: Callable[[], Callable[..., Any]] | None = None,
        execution: str = "thread",
        requires_cameras: bool = False,
        uses_cameras: bool = False,
        camera_mode: str = "none",
        streams_video: bool = False,
        sim_flag: str | None = None,
        robot_free_flags: tuple[str, ...] = (),
        arms_flag: str | None = None,
        supports_mantis: bool = False,
        hardware_profiles: tuple[str, ...] = ("axol", "mantis"),
        uses_headset: bool = False,
        episode_control: Callable[[], Callable[..., Any]] | None = None,
        per_run_fields: tuple[str, ...] = (),
        field_ui: Mapping[str, Mapping[str, Any]] | None = None,
        field_suggestions: Mapping[str, SuggestionProvider] | None = None,
        strict_fields: tuple[str, ...] = (),
        settings_like: str | None = None,
        module: str = "almond_axol",
        section: str | None = None,
        alias_of: str | None = None,
        hidden: bool = False,
        form_fields: Mapping[str, Mapping[str, Any]] | None = None,
        beside_teleop: bool = False,
        needs_lidar: bool = False,
    ) -> None:
        # Runs while Teleop runs, and needs it: the command only reads what
        # Teleop's server sends (the 3D scene, the lidar map), so nothing is
        # stopped for it and it takes no hardware.
        self.beside_teleop = beside_teleop
        # Offered only where a lidar is set up (``axol lidar.setup``).
        self.needs_lidar = needs_lidar
        self.id = id
        self.cli = cli
        self.label = label
        self.description = description
        self.category = category
        self.kind = kind  # "draccus" | "argparse"
        self.sim_capable = sim_capable
        self.requires_hardware = requires_hardware
        # Whether launching this command needs sole ownership of the CAN bus.
        # A camera-only diagnostic (the ZED cable test) doesn't, so the serve
        # layer keeps the idle motor telemetry streaming while it runs.
        self.uses_can_bus = uses_can_bus
        # Motor-driving diagnostics must honor the same fault gate as core
        # operations. Connectivity repair commands intentionally leave this
        # false so they remain available when a motor cannot be reached.
        self.drives_motors = drives_motors
        # Lazy loader for the in-process entrypoint; None makes this a
        # subprocess command. Deferred like ``loader`` so a missing optional
        # extra only marks this one command unavailable.
        self._entrypoint = entrypoint
        # "thread" | "async". Async ops own an event loop for their whole run
        # (teleop's VR server, gravity-comp's telemetry) and are awaited;
        # thread ops are called synchronously on a worker thread.
        self.execution = execution
        # Needs at least one camera serial configured before it can start.
        self.requires_cameras = requires_cameras
        # Owns local camera hardware for its full lifetime. Operations are
        # already globally exclusive; subprocess commands need this explicit
        # declaration so preview, detection, and daemon restart stay blocked
        # until their process exits.
        self.uses_cameras = uses_cameras
        # How the operator's camera spec reaches the config: "argv" folds
        # serials into the argv-style args (the cameras are required draccus
        # inputs), "teleop" attaches them to a built config's camera dict
        # (unreachable via flat argv), "none" ignores it.
        self.camera_mode = camera_mode
        # Whether the op relays camera video to the headset. Only such ops
        # honor the stream branch of the camera spec (capture at the streaming
        # resolution, per-camera stream opt-outs); for the rest the merge
        # captures at the recording resolution, which is what the dataset (and
        # a policy trained on it) actually consumes.
        self.streams_video = streams_video
        # Arg name that means "no hardware" for this op, so a sim run skips the
        # robot link and the motor-fault gate. None means it always needs the
        # robot.
        self.sim_flag = sim_flag
        # Arg names that mean "doesn't touch the arms" without being sim
        # (teleop's mantis): the run skips the robot link and the motor-fault
        # gate but still drives real, non-arm hardware.
        self.robot_free_flags = robot_free_flags
        # Boolean arg (default true) that *off* makes the run arm-free — the
        # inverse of a robot-free flag. Teleop's ``arms``: the Robot tab's
        # "Axol arms" switch, folded in from the shared settings, so a robot
        # without arms (Jelly only) starts without an Axol connection.
        self.arms_flag = arms_flag
        # Mantis is a runtime hardware mode only for plain teleop and data
        # collection. Policy/DAgger may consume datasets produced by Mantis,
        # but they always drive Axol hardware.
        self.supports_mantis = supports_mantis
        # Diagnostics can be constrained to the connected hardware profile;
        # operations use their own config-driven Axol/Mantis selection.
        self.hardware_profiles = hardware_profiles
        # Driven from the VR headset, so the panel tells the operator to point
        # the headset at this machine once the op is running.
        self.uses_headset = uses_headset
        # Lazy loader for an episode-control class, constructed as
        # ``cls(stop_event)`` and handed to the entrypoint as ``control``. It
        # must expose ``push(command: str)`` for API-pushed decisions and
        # ``snapshot() -> dict`` for the phase the panel renders (the web
        # app's ``PolicyState``: phase, message, controls, episode, dataset,
        # and an optional ``brief`` instruction card).
        self._episode_control = episode_control
        # Config keys the panel surfaces per run; everything else comes from
        # the shared settings, folded in server-side.
        self.per_run_fields = per_run_fields
        # Widget hints for per-run fields, field key → the same shape as a
        # shared setting's ``ui`` (``{"widget": "slider", "min", "max",
        # "step"}``). Presentation only: the command validates its own
        # values, so an older panel's plain input cannot get past it.
        unknown_ui = [f for f in field_ui or {} if f not in per_run_fields]
        if unknown_ui:
            raise ValueError(
                f"{id}: field_ui for non-per-run field(s) {', '.join(unknown_ui)}"
            )
        self.field_ui: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (field_ui or {}).items()
        }
        # Per-run fields with a server-side pick list: field key → callable
        # returning ``[{"value": str, "label": str | None}, ...]``. The panel
        # fetches it (``/api/commands/{id}/suggestions/{field}``) whenever the
        # op's form is editable and offers the values inside the text input —
        # typing stays free-form, so the list is a convenience, never a
        # constraint (unless the field is also in ``strict_fields``).
        # Providers may block on I/O (a network listing of a remote model
        # registry); they run on a worker thread, and a failure is reported
        # alongside an empty list rather than breaking the form. The built-in
        # repo-id picker (``/api/datasets``) predates this and stays as it is.
        self.field_suggestions: dict[str, SuggestionProvider] = dict(
            field_suggestions or {}
        )
        # Suggested fields whose value must be one of the suggestions — a
        # catalog the value is looked up in, not a convenience: the panel
        # renders them as a select over the provider's rows (no free typing),
        # and ``check_strict_fields`` refuses a start whose value is not in
        # the list, so an older panel's text input cannot get past it either.
        # Emptiness is the schema's business (a required field with no value
        # is refused by the config parse), so a blank value passes here.
        missing_provider = [f for f in strict_fields if f not in self.field_suggestions]
        if missing_provider:
            raise ValueError(
                f"{id}: strict field(s) {', '.join(missing_provider)} need a "
                "field_suggestions provider"
            )
        self.strict_fields = tuple(strict_fields)
        # Borrow another op's settings targets. Settings are declared as dotted
        # config paths per op, so an op embedding the same config dataclasses
        # inherits the whole mapping instead of re-declaring it.
        self.settings_like = settings_like
        # ``python -m <module>`` target for the subprocess path, so a command
        # registered by a downstream package runs out of that package's CLI.
        self.module = module
        # Dashboard grouping within the Diagnostics category — each command
        # renders in exactly one: "test" (pass/fail checks like the ROM
        # soak), "helper" (utility moves like the lift or the ROM cleanup),
        # "calibration" (cards on the Calibration tab, like the cameras), or
        # "tuning" (the tuning workbench's suites, on the same tab).
        # Meaningless outside that category; leave it None there.
        self.section = section
        # Another command's id this one is an old name for: starting it starts
        # that command (the runner maps the id and the args, see
        # ``serve.runner``). ``hidden`` keeps it off the panel's tiles.
        self.alias_of = alias_of
        self.hidden = hidden
        # A command whose form shows only these keys, each as a top-level
        # field with the given overrides (label, help, required). Every other
        # field keeps its default, or comes from the shared settings the
        # command reads itself, and can't be set from the panel. For a config
        # too deep to show whole (calibration.cameras embeds the arms' and the
        # solver's configs), or an argparse command with expert-only options
        # (tune.factory).
        self.form_fields: dict[str, dict[str, Any]] | None = (
            None
            if form_fields is None
            else {k: dict(v) for k, v in form_fields.items()}
        )
        self._loader = loader

    @property
    def is_operation(self) -> bool:
        """Runs in-process (and gets a control-panel operation of its own)."""
        return self._entrypoint is not None

    @property
    def has_episode_control(self) -> bool:
        """Drives episodes the panel can save / rerecord / quit."""
        return self._episode_control is not None

    def load(self) -> Any:
        """Return the config class (draccus) or ``add_parser`` fn (argparse)."""
        return self._loader()

    def load_entrypoint(self) -> Callable[..., Any]:
        """Return the in-process ``_run`` callable (operations only)."""
        if self._entrypoint is None:
            raise ValueError(f"{self.id} is not an in-process operation")
        return self._entrypoint()

    def load_episode_control(self) -> Callable[..., Any] | None:
        """Return the episode-control class, or None when the op has none."""
        return None if self._episode_control is None else self._episode_control()


# -- draccus config-class loaders -------------------------------------------


def _teleop() -> type:
    from ..cli.config import TeleopCmdConfig

    return TeleopCmdConfig


def _gravity_comp() -> type:
    from ..cli.config import GravityCompCmdConfig

    return GravityCompCmdConfig


def _waypoints() -> type:
    from ..cli.waypoints import WaypointsCmdConfig

    return WaypointsCmdConfig


def _collect_data() -> type:
    from ..cli.collect_data import CollectDataConfig

    return CollectDataConfig


def _collect_dagger() -> type:
    from ..cli.collect_dagger import DaggerConfig

    return DaggerConfig


# The Calibrate cameras card's size fields, shown only for a board of
# another size (the web form's showWhen).
_OTHER_BOARD = {"key": "board.size", "equals": "Other size"}
_CUSTOM_LIMITS = {"key": "pass_limits", "equals": "Custom"}


def _calibration_cameras() -> type:
    from ..cli.calibration_cameras import CameraCalibrationCmdConfig

    return CameraCalibrationCmdConfig


def _calibration_resume_suggestions() -> list[dict[str, Any]]:
    """The run Calibrate cameras can continue, as one row (none: nothing to
    continue). The form shows **Continue the last run** only with a row."""
    from ..camera_calibration import resume
    from ..camera_calibration.file import REPORTS_DIR

    folder = resume.resumable(resume.recordings_root(REPORTS_DIR))
    if folder is None:
        return []
    return [{"value": "true", "label": resume.describe(folder)}]


def _replay_dataset() -> type:
    from ..cli.replay_dataset import ReplayDatasetConfig

    return ReplayDatasetConfig


def _run_policy() -> type:
    from ..cli.run_policy import RunPolicyConfig

    return RunPolicyConfig


# -- in-process entrypoint loaders ------------------------------------------


def _teleop_run() -> Callable[..., Any]:
    from ..cli.teleop import _run

    return _run


def _gravity_comp_run() -> Callable[..., Any]:
    from ..cli.gravity_comp import _run

    return _run


def _waypoints_run() -> Callable[..., Any]:
    from ..cli.waypoints import _run

    return _run


def _sensors() -> type:
    from ..cli.sensors import SensorsCmdConfig

    return SensorsCmdConfig


def _sensors_run() -> Callable[..., Any]:
    from ..cli.sensors import _run

    return _run


def _waypoints_control() -> Callable[..., Any]:
    from ..cli.waypoints import _QueueWaypointControl

    return _QueueWaypointControl


def _collect_data_run() -> Callable[..., Any]:
    from ..cli.collect_data import _run

    return _run


def _collect_data_control() -> Callable[..., Any]:
    from ..cli.collect_data import _QueueCollectControl

    return _QueueCollectControl


def _collect_dagger_run() -> Callable[..., Any]:
    from ..cli.collect_dagger import _run

    return _run


def _replay_dataset_run() -> Callable[..., Any]:
    from ..cli.replay_dataset import _run

    return _run


def _run_policy_run() -> Callable[..., Any]:
    from ..cli.run_policy import _run

    return _run


def _run_policy_control() -> Callable[..., Any]:
    from ..cli.run_policy import _QueuePolicyControl

    return _QueuePolicyControl


# -- argparse add_parser loaders --------------------------------------------


def _can_bus_suggestions() -> list[dict[str, Any]]:
    """The host's CAN interfaces, each alone and, with several, all together."""
    from .app import _list_can_interfaces

    interfaces = _list_can_interfaces()
    rows: list[dict[str, Any]] = [
        {"value": i["name"], "label": None if i["up"] else "down"} for i in interfaces
    ]
    if len(interfaces) > 1:
        rows.append(
            {
                "value": ",".join(i["name"] for i in interfaces),
                "label": f"all {len(interfaces)}",
            }
        )
    return rows


def _argparse_loader(module: str, attr: str = "add_parser") -> Callable[[], Any]:
    def load() -> Any:
        import importlib

        # ``module`` is relative to this package (``almond_axol.serve``); e.g.
        # ``..cli.zed.install`` resolves to ``almond_axol.cli.zed.install``.
        mod = importlib.import_module(module, __package__)
        return getattr(mod, attr)

    return load


COMMANDS: dict[str, CommandDef] = {
    # -- Operate ------------------------------------------------------------
    "teleop": CommandDef(
        "teleop",
        "teleop",
        "Teleop",
        "Drive Axol from the control panel, the agent page or a VR headset, along with Jelly's "
        "wheels and lift when Jelly is attached. Turn on sim to try it in the "
        "browser without hardware. With Mantis, the triggers open and close the "
        "grippers, and nothing is tracked.",
        "Operate",
        "draccus",
        _teleop,
        sim_capable=True,
        entrypoint=_teleop_run,
        execution="async",
        camera_mode="teleop",
        streams_video=True,
        sim_flag="sim",
        # mantis drives the handheld rig's own CAN buses (can_mantis_l/r), so
        # it never touches the arms or their motor faults. It is not a per-run
        # field: the panel derives it from the system-wide device selection
        # (settings ``system.hardware_profile``).
        robot_free_flags=("mantis",),
        # The Robot tab's "Axol arms" switch (settings ``robot.arms``): off
        # drives just Jelly with the arms untouched.
        arms_flag="arms",
        supports_mantis=True,
        uses_headset=True,
        per_run_fields=("sim",),
    ),
    "gravity-comp": CommandDef(
        "gravity-comp",
        "gravity-comp",
        "Gravity compensation",
        "Make the arms weightless so you can move them by hand. To save the motion "
        "for Build reference motion, enter a name in Record.",
        "Operate",
        "draccus",
        _gravity_comp,
        requires_hardware=True,
        entrypoint=_gravity_comp_run,
        execution="async",
        per_run_fields=("free_joints", "record"),
    ),
    "waypoints": CommandDef(
        "waypoints",
        "waypoints",
        "Waypoints",
        "Guide the arms by hand to record waypoints, then replay them as straight-line "
        "moves. Turn on sim to preview a saved path in the browser. Lower the "
        "speed scale to try a new path slowly on the robot.",
        "Operate",
        "draccus",
        _waypoints,
        sim_capable=True,
        entrypoint=_waypoints_run,
        episode_control=_waypoints_control,
        sim_flag="sim",
        # The gravity-comp side of a session takes the same config shape
        # (axol.*, channels, kd, rates), so the settings table is inherited.
        settings_like="gravity-comp",
        per_run_fields=("file", "loops", "speed_scale", "play_only", "sim"),
        field_ui={
            "speed_scale": {"widget": "slider", "min": 0.1, "max": 1.0, "step": 0.05}
        },
    ),
    # Jog's old id: Teleop drives from its page now. Starting ``jog`` starts
    # ``teleop`` with the same args, so saved commands and older panels work.
    "jog": CommandDef(
        "jog",
        "jog",
        "Teleop",
        "Drive Axol from the control panel, the agent page or a VR headset.",
        "Operate",
        "draccus",
        _teleop,
        sim_capable=True,
        entrypoint=_teleop_run,
        execution="async",
        camera_mode="teleop",
        streams_video=True,
        sim_flag="sim",
        settings_like="teleop",
        arms_flag="arms",
        uses_headset=True,
        per_run_fields=("sim",),
        alias_of="teleop",
        hidden=True,
    ),
    "sensors": CommandDef(
        "sensors",
        "sensors",
        "Sensors",
        "Stream the cameras to the Sensors page, next to the lidar and the "
        "live map. Nothing moves.",
        "Operate",
        "draccus",
        _sensors,
        entrypoint=_sensors_run,
        # Opens only the cameras: the motors' idle telemetry keeps streaming
        # and no motor-fault gate applies.
        uses_can_bus=False,
        camera_mode="teleop",
        streams_video=True,
    ),
    "collect-data": CommandDef(
        "collect-data",
        "collect-data",
        "Collect data",
        "Record teleoperation episodes with the ZED cameras. Mantis works with "
        "Quest or Lighthouse tracking.",
        "Operate",
        "draccus",
        _collect_data,
        requires_hardware=True,
        entrypoint=_collect_data_run,
        requires_cameras=True,
        camera_mode="argv",
        streams_video=True,
        # Recording is teleoperated, so the panel tells the operator to point
        # the headset at this machine — and shows the relay's camera feeds.
        uses_headset=True,
        # mantis records with the handheld rig (its own CAN buses) — the Axol
        # arms and their motor-fault gate are not involved. Like teleop, the
        # flag comes from the panel's system-wide device selection.
        robot_free_flags=("mantis",),
        supports_mantis=True,
        # Panel-driven episodes (headset-off collection): the dashboard can
        # start recording and save or discard an episode, and mirrors the
        # headset HUD (phase, episode number, saved count).
        episode_control=_collect_data_control,
        per_run_fields=(
            "repo_id",
            "task",
            "operator",
            "episode_metadata",
        ),
    ),
    "collect-dagger": CommandDef(
        "collect-dagger",
        "collect-dagger",
        "Collect DAgger data",
        "Run a trained policy while you watch in VR and take over with the grip "
        "buttons. The policy's moves and your corrections are recorded to a LeRobot "
        "dataset.",
        "Operate",
        "draccus",
        _collect_dagger,
        requires_hardware=True,
        entrypoint=_collect_dagger_run,
        requires_cameras=True,
        camera_mode="argv",
        streams_video=True,
        uses_headset=True,
        episode_control=_run_policy_control,
        per_run_fields=("policy_path", "policy_type", "task", "repo_id"),
        settings_like="collect-data",
    ),
    "replay-dataset": CommandDef(
        "replay-dataset",
        "replay-dataset",
        "Replay dataset",
        "Replay a recorded episode of a LeRobot dataset on the robot, then "
        "return to rest.",
        "Operate",
        "draccus",
        _replay_dataset,
        requires_hardware=True,
        entrypoint=_replay_dataset_run,
        per_run_fields=("repo_id", "episode", "loop", "interpolate"),
    ),
    "run-policy": CommandDef(
        "run-policy",
        "run-policy",
        "Run policy",
        "Run a trained policy on Axol, on this computer or on a remote inference "
        "server.",
        "Operate",
        "draccus",
        _run_policy,
        requires_hardware=True,
        entrypoint=_run_policy_run,
        requires_cameras=True,
        camera_mode="argv",
        episode_control=_run_policy_control,
        per_run_fields=(
            "policy_path",
            "policy_type",
            "task",
            "repo_id",
        ),
    ),
    # -- Diagnostics ----------------------------------------------------------
    "diag.arm-cycle": CommandDef(
        "diag.arm-cycle",
        "diag.arm-cycle",
        "Arm cycle",
        "Sweep every joint through its full range of motion in a loop, for 1 hour by "
        "default, and record telemetry for the dashboard. Streams every camera during "
        "the test and fails it if a camera stops.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.rom.enable"),
        requires_hardware=True,
        drives_motors=True,
        section="test",
        # The camera check streams every camera for the whole run, so camera
        # preview, detection and service restarts wait until it exits.
        uses_cameras=True,
    ),
    "diag.arm-cycle-release": CommandDef(
        "diag.arm-cycle-release",
        "diag.arm-cycle-release",
        "Release arm cycle grip",
        "Open the grippers left closed by the arm cycle, and turn the arms off.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.rom.disable"),
        requires_hardware=True,
        drives_motors=True,
        # Cleanup after the soak, not a check of its own.
        section="helper",
    ),
    "diag.lift-cycle": CommandDef(
        "diag.lift-cycle",
        "diag.lift-cycle",
        "Lift cycle",
        "Raise each arm's first shoulder joint for clearance, then run the lift down "
        "and up in a loop, for 1 hour by default.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.lift.cycle"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="test",
    ),
    "diag.base-cycle": CommandDef(
        "diag.base-cycle",
        "diag.base-cycle",
        "Base cycle",
        "Drive Jelly up to 0.5 m in each direction, turn it both ways and run the "
        "lift up and down in a loop, for 1 hour by default.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.base.cycle"),
        requires_hardware=True,
        hardware_profiles=("axol",),
        section="test",
    ),
    "diag.zed-cable": CommandDef(
        "diag.zed-cable",
        "diag.zed-cable",
        "ZED cable check",
        "Capture frames from a connected ZED camera and check them to verify its "
        "cable. Works with ZED X One and ZED X cameras, and doesn't move the arms.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.zed.cable"),
        requires_hardware=True,
        uses_can_bus=False,
        section="test",
        uses_cameras=True,
    ),
    "motor.burn-in": CommandDef(
        "motor.burn-in",
        "motor.burn-in",
        "Motor burn-in",
        "Set the IDs and zeros of loose motors on a test stand, then turn each one "
        "a full turn both ways for hours. Only run it on motors that can spin "
        "freely, never on an assembled arm.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.motor.burn_in"),
        requires_hardware=True,
        field_suggestions={"buses": _can_bus_suggestions},
        # Not gated on the arm-motor fault survey: the stand holds loose motors
        # in no arm layout (and none at all when the assign step starts), and
        # the burn-in reports each motor's faults itself.
        drives_motors=False,
        hardware_profiles=("axol",),
        section="test",
    ),
    "tune.pid": CommandDef(
        "tune.pid",
        "tune.pid",
        "PID tuning",
        "Try several Kp and Kd pairs on one joint with a sine or step motion, and rank "
        "them. You can save the best pair to this robot's calibration.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.pid"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        # Records the wrist cameras' IMUs (almond_axol.tuning.wrist_imu).
        uses_cameras=True,
        section="tuning",
    ),
    "tune.a4": CommandDef(
        "tune.a4",
        "tune.a4",
        "Firmware position loop",
        "Tune the position and speed loop inside a MyActuator motor (wire_mode a4) "
        "with a sine or triangle motion. Set the firmware gains, speed cap and "
        "acceleration, then score tracking and smoothness. Gains stay in RAM unless "
        "you persist them. If the joint starts to buzz, the previous gains are "
        "restored.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.a4"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        # Records the wrist cameras' IMUs (almond_axol.tuning.wrist_imu).
        uses_cameras=True,
        section="tuning",
    ),
    "tune.friction": CommandDef(
        "tune.friction",
        "tune.friction",
        "Friction identification",
        "Measure one joint's friction by sweeping it back and forth at several speeds. "
        "You can save the result to this robot's calibration. To calibrate every joint "
        "at once, use Factory calibration (all joints).",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.friction"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="tuning",
    ),
    "tune.gravity": CommandDef(
        "tune.gravity",
        "tune.gravity",
        "Gravity CoM identification",
        "Measure where one link's center of mass is, so the joint stops sagging under "
        "load. Work from the wrist toward the shoulder. Turn on save to write the "
        "result to this robot's calibration.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.gravity"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="tuning",
    ),
    "tune.factory": CommandDef(
        "tune.factory",
        "tune.factory",
        "Factory calibration",
        "Measure friction and gravity for all 14 joints, on both arms at the same "
        "time, starting at the wrists. Then each arm holds a few poses and the "
        "run reports how accurately it holds a pose. Last, it checks the shoulder "
        "motors and corrects any that push unevenly. Takes about 1 hour. Run "
        "it before Joint Tracker calibration. On Axol on Jelly, Jelly's wheels are "
        "held in place until the motor check. The result is saved to this robot's "
        "calibration, and uploaded to the cloud when an upload key is set.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.factory"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="calibration",
        form_fields={
            "arms": {"label": "Arms"},
            "joints": {
                "label": "Joints",
                "help": "Calibrate only these joints, for example to finish a run "
                "that stopped: shoulder_2 shoulder_1. Leave empty for all seven.",
            },
            "held_poses_only": {
                "label": "Held poses only",
                "help": "Skip the joint sweeps. Each arm holds a few poses and "
                "the run fits its gravity model. Takes about 5 minutes.",
            },
            "velocities": {
                "label": "Velocities (°/s)",
                "help": "Fewer velocities make the run faster and the friction "
                "fit coarser. Leave empty for 1 2 3 5 8 15 30.",
            },
            "hub_serial": {
                "label": "Hub serial",
                "help": "Robot ID for the cloud upload. Leave empty to use the "
                "attached hub's serial.",
            },
        },
    ),
    "tune.gravity-refit": CommandDef(
        "tune.gravity-refit",
        "tune.gravity-refit",
        "Refit gravity",
        "Improve how well the arms hold a pose, from the moves you made since the "
        "last calibration. Nothing moves. Needs at least 20 moves per arm.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.gravity_refit"),
        requires_hardware=False,
        uses_can_bus=False,
        hardware_profiles=("axol",),
        section="calibration",
        form_fields={
            "arms": {"label": "Arms"},
            "save": {
                "label": "Save the result",
                "help": "Saves the new fit if it is better than the current one. "
                "Off, the run only reports.",
            },
        },
    ),
    "calibration.lidar": CommandDef(
        "calibration.lidar",
        "calibration.lidar",
        "Calibrate lidar",
        "Measure which way the lidar faces and where the upper body sits on Jelly, "
        "so the lidar and the cameras show things in the same place. Start Teleop "
        "first, then drive Jelly when the run asks. The arms don't move. Takes "
        "about 5 minutes.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.lidar.align"),
        requires_hardware=False,
        uses_can_bus=False,
        hardware_profiles=("axol",),
        section="calibration",
        beside_teleop=True,
        needs_lidar=True,
        form_fields={
            "dry_run": {
                "label": "Report only",
                "help": "Measures and shows the result, but saves nothing.",
            },
            "reset": {
                "label": "Reset the upper body",
                "help": "Puts the upper body back where the robot model has it, "
                "without a drive.",
            },
        },
    ),
    "diag.sensor-align": CommandDef(
        "diag.sensor-align",
        "diag.sensor-align",
        "Sensor alignment check",
        "Measure how far apart the lidar, the head camera and the wrist cameras put "
        "the same surfaces. Start Teleop first, with each camera looking at shelves "
        "or boxes. Nothing moves.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.sensor_align"),
        requires_hardware=False,
        uses_can_bus=False,
        hardware_profiles=("axol",),
        section="test",
        beside_teleop=True,
        form_fields={},
    ),
    "tune.motor": CommandDef(
        "tune.motor",
        "tune.motor",
        "Motor correction",
        "Check a shoulder motor that pushes unevenly and makes the arm vibrate. If it "
        "needs a correction, measure it, test it and save it to this robot's "
        "calibration. Takes 2 minutes if the motor is fine, about 25 if it isn't.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.motor"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="tuning",
    ),
    "calibration.pull": CommandDef(
        "calibration.pull",
        "calibration.pull",
        "Fetch factory calibration",
        "Download this robot's factory calibration from the cloud, looked up by the "
        "hub's serial number. A local calibration file still overrides it.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.calibration"),
        requires_hardware=False,
        uses_can_bus=False,
        drives_motors=False,
    ),
    "calibration.push": CommandDef(
        "calibration.push",
        "calibration.push",
        "Upload local calibration",
        "Upload this robot's local calibration file to the cloud under the hub's "
        "serial number. Values in the file replace the stored ones, and every other "
        "stored value is kept. Needs the upload key.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.calibration"),
        requires_hardware=False,
        uses_can_bus=False,
        drives_motors=False,
    ),
    "tune.motion": CommandDef(
        "tune.motion",
        "tune.motion",
        "Reference-motion replay",
        "Replay a reference motion and score each joint's tracking and smoothness. In "
        "IK mode, the motion's gripper path is solved live and the arms follow the "
        "solver. Override gains per run to compare them on the same motion. Every run "
        "is saved for the Tuning charts.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.motion"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        # Records the wrist cameras' IMUs (almond_axol.tuning.wrist_imu).
        uses_cameras=True,
        section="tuning",
    ),
    "tune.filter": CommandDef(
        "tune.filter",
        "tune.filter",
        "Filter noise-rejection test",
        "Add network noise, IK noise or both to a clean motion, and replay it offline "
        "through the teleop filters. Each kind of noise enters where it would in a "
        "real session, and runs are repeatable. Scores how much noise the filters "
        "remove from each joint.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.tune.filter"),
        uses_can_bus=False,
        section="tuning",
    ),
    "motion.build": CommandDef(
        "motion.build",
        "motion.build",
        "Build reference motion",
        "Turn a recorded session into a reference motion. Record with teleop's record "
        "option, or with gravity comp's for a hand-guided motion. The build trims the "
        "still ends, resamples and smooths the motion, and keeps the path "
        "collision-free.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.motion"),
        uses_can_bus=False,
        section="tuning",
    ),
    "diag.offline": CommandDef(
        "diag.offline",
        "diag.offline",
        "Offline pipeline analysis",
        "Analyze a recorded teleop session without hardware. Check Wi-Fi jitter, what "
        "the filters let through and the lag they add, or motion the IK adds. Results "
        "are saved as tuning runs for the charts.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..diagnostics.offline_suites"),
        uses_can_bus=False,
        section="tuning",
    ),
    # The lift commands run on the chest CAN bus, not the arm hub, but they
    # still take the single bus-owner slot (uses_can_bus default) so physical
    # motion is never launched concurrently with teleop or another
    # diagnostic. drives_motors stays False: the arm-motor fault gate is
    # irrelevant to the lift, and homing must stay available regardless.
    "calibration.cameras": CommandDef(
        "calibration.cameras",
        "calibration.cameras",
        "Calibrate cameras",
        "Measure where the head and wrist cameras sit, so MCAP episodes place them "
        "from measurements. You need the calibration board, a clear table in front "
        "of the robot and about 30 minutes. You lift the arms above the table by "
        "hand at the start and lower them at the end. In between they move on "
        "their own, and they stop and float if they touch anything.",
        "Diagnostics",
        "draccus",
        _calibration_cameras,
        requires_hardware=True,
        drives_motors=True,
        requires_cameras=True,
        uses_cameras=True,
        hardware_profiles=("axol",),
        section="calibration",
        field_suggestions={"resume": _calibration_resume_suggestions},
        form_fields={
            # Shown only when there is a stopped run to continue.
            "resume": {
                "label": "Continue the last run",
                "help": "Keep the recordings the last run saved before it stopped, "
                "and record only the rest.",
                "hideWithoutSuggestions": True,
            },
            "board.id": {
                "label": "Board ID",
                "help": "The ID printed on the board, or one you write on it. Each "
                "calibration records it.",
                "required": True,
            },
            "board.size": {
                "label": "Board",
                "help": "12 x 9 is the bought board or the A3 print. 8 x 6 is the "
                "Letter or A4 print. For any other board, pick Other size.",
                "options": [
                    "12 x 9 squares, 30 mm",
                    "8 x 6 squares, 30 mm",
                    "Other size",
                ],
                "default": "12 x 9 squares, 30 mm",
            },
            # Shown only for Other size.
            "board.squares_x": {
                "label": "Squares across",
                "help": "Squares along the board's long side.",
                "showWhen": _OTHER_BOARD,
            },
            "board.squares_y": {
                "label": "Squares down",
                "help": "Squares along the board's short side.",
                "showWhen": _OTHER_BOARD,
            },
            "board.square_mm": {
                "label": "Square size (mm)",
                "help": "One square's side, measured on the board.",
                "showWhen": _OTHER_BOARD,
            },
            "board.marker_mm": {
                "label": "Marker size (mm)",
                "help": "One marker's side, measured on the board.",
                "showWhen": _OTHER_BOARD,
            },
            "wall": {
                "label": "Wall step",
                "help": "Adds a step with the board taped flat on a wall or shelf "
                "front, for arms that work reaching forward.",
            },
            "gripper": {
                "label": "Gripper step",
                "help": "Adds a step with the board in each parallel gripper, to line "
                "up both arms with the head camera.",
            },
            # Form-only: shows the limits below. The command never sees it.
            "pass_limits": {
                "formOnly": True,
                "type": "select",
                "label": "Pass limits",
                "help": "Standard uses Almond's limits. Custom changes them for "
                "this run, and the result lists every limit you changed.",
                "options": ["Standard", "Custom"],
                "default": "Standard",
            },
            "checks.max_cad_mm": {
                "label": "Distance from CAD (mm)",
                "help": "How far each camera may sit from its place in the robot "
                "model.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.max_cad_deg": {
                "label": "Angle from CAD (degrees)",
                "help": "How far each camera may turn from its angle in the robot "
                "model.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.arm_translation_rmse_mm": {
                "label": "Arm accuracy (mm)",
                "help": "How far each arm's tool point may be, on average, from "
                "where the head camera sees it.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.arm_rotation_rmse_deg": {
                "label": "Arm accuracy (degrees)",
                "help": "How far each arm's tool point may turn, on average, from "
                "what the head camera sees.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.max_joint_offset_deg": {
                "label": "Joint offset (degrees)",
                "help": "The largest zero offset allowed on any arm joint. More "
                "than this means the joint needs zeroing again.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.max_arm_mount_deg": {
                "label": "Arm mount turn (degrees)",
                "help": "How far each arm may sit turned on the shoulder bar. More "
                "than this means a loose or bent arm mount.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.head_level_deg": {
                "label": "Head camera level (degrees)",
                "help": "How far the head camera may tilt from level by its own "
                "motion sensor.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.median_px": {
                "label": "Reprojection median (px)",
                "help": "The typical error of each camera's view of the board.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "checks.p95_px": {
                "label": "Reprojection p95 (px)",
                "help": "The error that 95% of board corners stay under.",
                "showWhen": _CUSTOM_LIMITS,
            },
            "web_prompts": {},
        },
    ),
    # Reforge's Joint Tracker: license setup, then the calibration that builds
    # each arm's model. Both run Reforge's setup script (almond_axol/reforge).
    "reforge.setup": CommandDef(
        "reforge.setup",
        "reforge.setup",
        "Joint Tracker license",
        "Install Reforge's tools on the robot's computer and register both arms "
        "for a Joint Tracker license. The arms don't move. You need a Reforge API "
        "key on the robot's computer.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.reforge"),
        requires_hardware=True,
        # Reads the hub's USB serial and the recorded robot ID; the motors stay idle and observable.
        uses_can_bus=False,
        hardware_profiles=("axol",),
        section="calibration",
    ),
    "reforge.calibrate": CommandDef(
        "reforge.calibrate",
        "reforge.calibrate",
        "Joint Tracker calibration",
        "Move both arms to measure them, then save a Joint Tracker model and tuned "
        "PD gains for each arm and turn Joint Tracker on. Run Joint Tracker license "
        "first. Keep the space around both arms clear. On Axol on Jelly, Jelly's wheels are held "
        "in place during the run.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.reforge", "add_calibrate_parser"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
        section="calibration",
    ),
    "lift.home": CommandDef(
        "lift.home",
        "lift.home",
        "Home the lift",
        "Calibrate the lift by driving both legs to their end stops. Takes 1 to 2 "
        "minutes, and you only need to do it once. Turn on Independent only to level "
        "loose legs that are off the robot. Press Stop to cancel, which keeps the "
        "previous calibration.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.lift.home"),
        requires_hardware=True,
        hardware_profiles=("axol",),
        section="helper",
    ),
    "lift.goto": CommandDef(
        "lift.goto",
        "lift.goto",
        "Raise lift to install height",
        "Move the lift to a target height in percent of travel. The default "
        "75% is the robot install height. Requires a homed lift.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.lift.goto"),
        requires_hardware=True,
        hardware_profiles=("axol",),
        section="helper",
    ),
    "lift.update": CommandDef(
        "lift.update",
        "lift.update",
        "Update lift firmware",
        "Install a Jelly lift firmware file (.bin) on the lift board over CAN, in "
        "about a minute. If the new firmware doesn't start correctly, the board goes back to "
        "the old one, and the lift keeps its homing. Without a file, it shows the "
        "running firmware version. Needs lift firmware 0.9 or later, installed once "
        "over USB.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.lift.update"),
        requires_hardware=True,
        hardware_profiles=("axol",),
        section="helper",
    ),
    "safety.update": CommandDef(
        "safety.update",
        "safety.update",
        "Update safety board firmware",
        "Install a safety board firmware file (.bin) on Jelly's safety board over "
        "CAN, in a few seconds. It cuts power to Axol first, and power stays off "
        "until you restore it. If the new firmware doesn't start correctly, the "
        "board goes back to the old one. Without a file, it shows the running "
        "firmware version. Needs safety board firmware 0.3 or later, installed "
        "once over USB.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.safety_update"),
        requires_hardware=True,
        hardware_profiles=("axol",),
        section="helper",
    ),
    "mantis.update": CommandDef(
        "mantis.update",
        "mantis.update",
        "Update Mantis firmware",
        "Install a Mantis firmware file (.bin) on both rigs over CAN, in a few "
        "seconds each. Keep the triggers released. If the new firmware doesn't "
        "start correctly, the rig goes back to the old one. Without a file, it "
        "shows the running firmware version.",
        "Diagnostics",
        "argparse",
        _argparse_loader("..cli.mantis_update"),
        requires_hardware=True,
        hardware_profiles=("mantis",),
        section="helper",
    ),
    # -- Calibrate ----------------------------------------------------------
    "motor.set-zero-pos": CommandDef(
        "motor.set-zero-pos",
        "motor.set-zero-pos",
        "Set zero position",
        "Set a motor's zero, or walk every joint of an arm or the head with guided "
        "end-stop zeroing.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.motor.set_zero_pos"),
        requires_hardware=True,
        drives_motors=True,
        hardware_profiles=("axol",),
    ),
    "motor.set-can-id": CommandDef(
        "motor.set-can-id",
        "motor.set-can-id",
        "Set CAN ID",
        "Change a motor's CAN ID and persist it to flash.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.motor.set_can_id"),
        requires_hardware=True,
    ),
    "motor.dump-config": CommandDef(
        "motor.dump-config",
        "motor.dump-config",
        "Read all parameters",
        "Read every configuration parameter from one motor or all of them, MyActuator "
        "or Damiao. Nothing is written. Attach the run log when you contact support.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.motor.dump_config"),
        requires_hardware=True,
    ),
    "motor.set-config": CommandDef(
        "motor.set-config",
        "motor.set-config",
        "Edit parameter",
        "Read or write one configuration parameter on a MyActuator or Damiao motor, "
        "such as a protection threshold, a position limit or Damiao's CAN timeout.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.motor.set_config"),
        requires_hardware=True,
    ),
    "motor.flash": CommandDef(
        "motor.flash",
        "motor.flash",
        "Flash firmware",
        "Replace a MyActuator motor's firmware with a .bin file on the robot's "
        "computer. Nothing else can use the bus while it runs. If the flash is "
        "interrupted, the motor stays in its bootloader until you run it again.",
        "Calibrate",
        "argparse",
        _argparse_loader("..cli.motor.flash"),
        requires_hardware=True,
        hardware_profiles=("axol",),
    ),
    # -- Setup --------------------------------------------------------------
    "tracker.pair": CommandDef(
        "tracker.pair",
        "tracker.pair",
        "Pair Lighthouse tracker",
        "Pair a Vive Tracker with an HTC Watchman dongle without SteamVR.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_pair"),
        requires_hardware=True,
        uses_can_bus=False,
    ),
    "tracker.identify": CommandDef(
        "tracker.identify",
        "tracker.identify",
        "Identify Mantis trackers",
        "Bind the Lighthouse trackers to the left and right Mantis with a "
        "guided motion capture.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_identify"),
        requires_hardware=True,
        uses_can_bus=False,
    ),
    "tracker.install": CommandDef(
        "tracker.install",
        "tracker.install",
        "Install Lighthouse support",
        "Build and install the pinned libsurvive runtime and Vive USB permissions.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_install"),
        requires_hardware=False,
        uses_can_bus=False,
    ),
    "tracker.lighthouse.check": CommandDef(
        "tracker.lighthouse.check",
        "tracker.lighthouse.check",
        "Check Lighthouse base stations",
        "Check that each base station uses a different channel and that both trackers "
        "report.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_lighthouse"),
        requires_hardware=True,
        uses_can_bus=False,
    ),
    "tracker.lighthouse.validate": CommandDef(
        "tracker.lighthouse.validate",
        "tracker.lighthouse.validate",
        "Check Lighthouse session",
        "Check that tracking holds steady while the trackers sit still. Run it before "
        "you collect data.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_lighthouse_calibrate"),
        requires_hardware=True,
        uses_can_bus=False,
    ),
    "tracker.lighthouse.calibrate": CommandDef(
        "tracker.lighthouse.calibrate",
        "tracker.lighthouse.calibrate",
        "Calibrate Lighthouse stations",
        "Recalibrate the base station positions, then check that tracking holds steady "
        "while the trackers sit still.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.tracker_lighthouse_calibrate"),
        requires_hardware=True,
        uses_can_bus=False,
    ),
    "can.setup": CommandDef(
        "can.setup",
        "can.setup",
        "CAN setup",
        "Name the CAN interfaces and set them to come up automatically at boot.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.can.setup"),
        requires_hardware=True,
    ),
    "can.enable": CommandDef(
        "can.enable",
        "can.enable",
        "CAN enable",
        "Bring up the CAN interfaces using the saved startup script.",
        "Setup",
        "argparse",
        _argparse_loader("..cli.can.enable"),
        requires_hardware=True,
    ),
}


_schema_cache: dict[str, Schema] = {}


def register(command: CommandDef) -> None:
    """Add (or replace) a command in the catalog.

    The integration point for packages built on ``almond-axol``: register
    before :func:`~almond_axol.serve.create_app` and the command shows up in
    the API and the web panel alongside the built-in ones. Re-registering an
    id replaces it — a downstream package can substitute its own variant of a
    built-in operation — and drops the stale schema so the new config is
    introspected on next use.
    """
    COMMANDS[command.id] = command
    _schema_cache.pop(command.id, None)


def operation_ids() -> set[str]:
    """Ids of the commands the serve layer runs in-process."""
    return {cmd.id for cmd in COMMANDS.values() if cmd.is_operation}


def get_schema(command_id: str) -> Schema:
    """Return (and memoize) the form schema for a command.

    May raise ``ImportError`` (missing hardware extra) or other errors while
    building the config — callers listing commands should catch those.
    """
    if command_id not in _schema_cache:
        cmd = COMMANDS[command_id]
        loaded = cmd.load()
        if cmd.kind == "draccus":
            schema = build_schema(loaded)
        else:
            schema = build_argparse_schema(loaded)
        if cmd.form_fields is not None:
            schema = restrict_schema(schema, cmd.form_fields)
        _schema_cache[command_id] = schema
    return _schema_cache[command_id]


class NoSuggestionProvider(KeyError):
    """The command, or its field, declares no ``field_suggestions`` provider.

    Its own class (not a bare ``KeyError``) so the API can tell "undeclared"
    (a 404) from a provider that raised ``KeyError`` while doing its lookup
    (a failure to report beside an empty list).
    """


def field_suggestions(command_id: str, field: str) -> list[dict[str, Any]]:
    """Run a command's suggestion provider for one per-run field.

    Returns the normalized rows (blank values dropped, labels coerced to
    ``str | None``). Raises :class:`NoSuggestionProvider` when the command or
    the field has no provider; whatever the provider itself raises propagates,
    so the API can report it next to an empty list.
    """
    cmd = COMMANDS.get(command_id)
    if cmd is None:
        raise NoSuggestionProvider(command_id)
    provider = cmd.field_suggestions.get(field)
    if provider is None:
        raise NoSuggestionProvider(field)
    rows: list[dict[str, Any]] = []
    for item in provider():
        value = str(item.get("value", "") or "").strip()
        if not value:
            continue
        label = item.get("label")
        rows.append(
            {"value": value, "label": None if label in (None, "") else str(label)}
        )
    return rows


def check_strict_fields(command_id: str, args: Mapping[str, Any]) -> None:
    """Refuse a start whose strict per-run field holds a value off its pick list.

    Runs each strict field's suggestion provider (so it may block on I/O like
    the suggestions endpoint does — call it on a worker thread) and raises
    ``ValueError`` naming the field, the value and the allowed values when
    the submitted value is not one of them. A provider that fails leaves the
    value unverifiable, which is also a refusal: strict means the list is the
    source of truth, so a form can't get past it while the list is down.
    Blank values pass — whether the field may be empty is the schema's call.
    """
    cmd = COMMANDS.get(command_id)
    if cmd is None:
        return
    for field in cmd.strict_fields:
        raw = args.get(field)
        value = "" if raw is None else str(raw).strip()
        if not value:
            continue
        try:
            allowed = [row["value"] for row in field_suggestions(command_id, field)]
        except Exception as exc:  # noqa: BLE001 - provider failure: refuse
            raise ValueError(
                f"{field}: cannot verify {value!r} against its pick list "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        if value not in allowed:
            options = ", ".join(allowed) if allowed else "none available"
            raise ValueError(
                f"{field}: {value!r} is not one of the available options "
                f"({options}); pick one from the {cmd.label} form"
            )


def _lidar_set_up() -> bool:
    from .lidar_link import lidar_configured

    return lidar_configured()


def command_specs() -> list[dict[str, Any]]:
    """Serializable specs (including the full form schema) for every command."""
    specs: list[dict[str, Any]] = []
    for cmd in COMMANDS.values():
        if cmd.needs_lidar and not _lidar_set_up():
            continue
        spec: dict[str, Any] = {
            "id": cmd.id,
            "cli": cmd.cli,
            "label": cmd.label,
            "description": cmd.description,
            "category": cmd.category,
            "simCapable": cmd.sim_capable,
            "requiresHardware": cmd.requires_hardware,
            "usesCanBus": cmd.uses_can_bus,
            # Everything the panel needs to build an operation's tile and form
            # without knowing the command: older panels ignore these and fall
            # back to their built-in list.
            "isOperation": cmd.is_operation,
            "requiresCameras": cmd.requires_cameras,
            "usesCameras": cmd.uses_cameras,
            "perRunFields": list(cmd.per_run_fields),
            "fieldUi": cmd.field_ui,
            "suggestedFields": list(cmd.field_suggestions),
            "strictFields": list(cmd.strict_fields),
            "episodeControl": cmd.has_episode_control,
            "simFlag": cmd.sim_flag,
            "robotFreeFlags": list(cmd.robot_free_flags),
            "armsFlag": cmd.arms_flag,
            "supportsMantis": cmd.supports_mantis,
            "hardwareProfiles": list(cmd.hardware_profiles),
            "usesHeadset": cmd.uses_headset,
            "streamsVideo": cmd.streams_video,
            "section": cmd.section,
            "aliasOf": cmd.alias_of,
            "hidden": cmd.hidden,
            "besideTeleop": cmd.beside_teleop,
        }
        try:
            schema = get_schema(cmd.id)
            spec["available"] = True
            spec["error"] = None
            spec["schema"] = schema.nodes
            spec["required"] = schema.required
        except Exception as exc:  # noqa: BLE001 - report any build failure to UI
            spec["available"] = False
            spec["error"] = f"{type(exc).__name__}: {exc}"
            spec["schema"] = []
            spec["required"] = []
        specs.append(spec)
    return specs


_TRUE_STRINGS = frozenset({"true", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "no", "off"})


def parse_boolean(value: Any, *, key: str = "boolean") -> bool:
    """Parse exactly the boolean spellings accepted by draccus.

    JSON booleans are canonical. String spellings remain supported for older
    clients and direct form submissions, but are normalized before any safety
    decision or argv emission. Integers and arbitrary truthy objects are
    deliberately rejected: treating (for example) ``1`` differently in the
    API gate and config parser can change which hardware profile a run opens.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"{key} must be a boolean (true/false, yes/no, or on/off), not {value!r}"
    )


def flag_enabled(value: Any) -> bool:
    """Interpret an optional submitted boolean with strict shared semantics."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    return parse_boolean(value)


def flag_value(value: Any, default: bool) -> bool:
    """Like :func:`flag_enabled`, but an omitted value keeps ``default``.

    For switches whose config default is *on* (teleop's ``arms``): absent
    from the launch args means the default applies, not "off".
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return parse_boolean(value)


def safety_flags(cmd: "CommandDef") -> tuple[str, ...]:
    """The launch args that decide whether a run touches the arms.

    The sim flag, the robot-free flags and the arms flag, deduplicated. The
    serve layer classifies a launch from these before touching hardware and
    requires the parsed config to agree with the submitted args.
    """
    return tuple(
        dict.fromkeys(
            flag
            for flag in (cmd.sim_flag, *cmd.robot_free_flags, cmd.arms_flag)
            if flag is not None
        )
    )


def flag_default(cmd: "CommandDef", flag: str) -> bool:
    """The value a safety flag has when the launch omits it."""
    return flag == cmd.arms_flag


def is_robot_free(cmd: "CommandDef", flags: dict[str, bool]) -> bool:
    """Whether a run with these (resolved) safety flags leaves the arms alone.

    ``flags`` maps every :func:`safety_flags` name to its resolved boolean.
    A sim run, a robot-free flag that is on, or an arms flag that is off all
    mean the run skips the robot link and the motor-fault gate.
    """
    if cmd.sim_flag is not None and flags.get(cmd.sim_flag, False):
        return True
    if any(flags.get(flag, False) for flag in cmd.robot_free_flags):
        return True
    return cmd.arms_flag is not None and not flags.get(cmd.arms_flag, True)


def normalize_boolean_args(command_id: str, args: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize every schema-declared boolean in one launch argument map.

    Missing, JSON-null, and blank form values retain the config default by
    being omitted. Every supplied value is otherwise converted to a real
    ``bool`` or rejected before profile selection, fault scoping, or parsing.
    """
    boolean_keys: set[str] = set()

    def collect(nodes: list[dict[str, Any]]) -> None:
        for node in nodes:
            if node.get("kind") == "group":
                collect(node.get("children", []))
            elif node.get("type") == "boolean":
                boolean_keys.add(str(node["key"]))

    collect(get_schema(command_id).nodes)
    normalized = dict(args)
    for key in boolean_keys & normalized.keys():
        value = normalized[key]
        if value is None or (isinstance(value, str) and not value.strip()):
            normalized.pop(key)
            continue
        normalized[key] = parse_boolean(value, key=key)
    return normalized


def _format_value(value: Any) -> str | None:
    """Render a submitted form value as a CLI token (or omit it)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    if text == "":
        return None
    return text


def build_argv(command_id: str, args: dict[str, Any]) -> list[str]:
    """Translate submitted form values into an argv tail for the command.

    Each key is emitted per its schema recipe (see :class:`Schema`): dotted
    draccus options, argparse flags/options/lists, choice switches, and
    positionals. Leaves inside a dict-typed draccus field (``dictleaf``) are
    folded back into one inline ``--root {…}`` value, since draccus has no
    per-leaf options for dicts. Keys not present in the schema are ignored so
    the UI cannot inject arbitrary arguments.
    """
    if command_id not in COMMANDS:
        raise KeyError(command_id)
    args = normalize_boolean_args(command_id, args)
    emit = get_schema(command_id).emit

    options: list[str] = []
    # key -> token; ordered by the schema below, not by the submitted dict,
    # so commands with several positionals get them in declaration order.
    positional_by_key: dict[str, str] = {}
    # ``root`` -> nested value tree assembled from its submitted leaves.
    dict_values: dict[str, dict[str, Any]] = {}
    for key, raw in args.items():
        spec = emit.get(key)
        if spec is None:
            continue
        kind = spec["t"]
        if kind == "flag":
            if flag_enabled(raw):
                options.append(spec["flag"])
        elif kind == "flag_off":
            if not flag_enabled(raw):
                options.append(spec["flag"])
        elif kind == "choice":
            flag = spec["map"].get(str(raw).strip())
            if flag:
                options.append(flag)
        elif kind == "optlist":
            text = str(raw).strip()
            if text:
                options.extend([spec["flag"], *text.split()])
        elif kind == "optmany":
            for token in str(raw).split():
                options.extend([spec["flag"], token])
        elif kind == "pos":
            token = _format_value(raw)
            if token is not None:
                positional_by_key[key] = token
        elif kind == "dictleaf":
            if raw is None or (isinstance(raw, str) and raw.strip() == ""):
                continue
            node = dict_values.setdefault(spec["root"], {})
            parts = spec["sub"].split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = raw
        else:  # "opt"
            token = _format_value(raw)
            if token is not None:
                options.extend([spec["flag"], token])
    for root, tree in dict_values.items():
        # JSON is valid YAML, so draccus's value parser loads it as a dict and
        # deep-merges it over the dict field's defaults.
        options.extend([f"--{root}", json.dumps(tree)])
    positionals = [positional_by_key[key] for key in emit if key in positional_by_key]
    return [*options, *positionals]
