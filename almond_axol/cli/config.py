"""Shared draccus plumbing for the rich-config CLI commands.

The ``teleop``, ``gravity-comp``, ``collect-data``, ``run-policy``, and
``inference-server`` commands expose their full configuration via draccus,
so every (possibly nested) field is reachable two ways:

- Dotted CLI overrides, lerobot-style: ``--axol.left.elbow.kp 200``.
  Dict-typed fields take one inline YAML/JSON value instead:
  ``--robot_config.cameras "{overhead: {serial: 41234567}}"``.
- A whole-config file: ``--config_path run.json`` (JSON or YAML), with
  CLI overrides layered on top.
- The robot's shared settings file (``~/.almond/settings.json``, the one
  the control panel edits) — read by default and layered beneath the
  config file and the flags, so a value saved once in the panel applies
  to direct CLI runs too. ``--no_settings`` skips it; ``--settings_path``
  reads another file. See :mod:`almond_axol.settings`.

This module provides the pieces shared by all five commands:

- :func:`parse`, a thin wrapper around :class:`draccus.ArgumentParser`
  that injects the *full* default config as the lowest-priority layer of
  the merge. draccus on its own builds a partially-specified nested
  dataclass from only the leaf(s) you override, which fails for configs
  whose nested dataclasses have required fields with per-instance
  defaults (see :class:`AxolConfig`'s seven differently-defaulted
  ``JointConfig`` fields). Seeding the encoded default config as the base
  of draccus's ``mergedeep`` step restores correct partial-override
  semantics (defaults -> shared settings -> ``--config_path`` file -> CLI
  flags).
- :func:`register_literal` plus the :data:`LogLevel` / :data:`PolicyType` /
  :data:`RunPolicyType` /
  :data:`AggregateFn` aliases it registers with draccus so it validates
  choices the way ``argparse``'s ``choices=`` used to. ``lerobot`` config
  modules call :func:`register_literal` for their own ``Literal`` fields.
- :class:`TeleopCmdConfig` and :class:`GravityCompCmdConfig`, the two
  command configs that do not touch ``lerobot`` (kept here so importing
  them stays cheap on the sim/teleop-only path). The ``collect-data`` and
  ``run-policy`` configs live in their own command modules where the
  ``lerobot`` imports already belong; ``inference-server``'s flat config
  lives in its module too.

This module intentionally imports no ``lerobot`` code so ``axol teleop
--sim`` keeps working in environments without the ``lerobot`` extra
installed.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import re
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args

import draccus
import mergedeep
import numpy as np

from ..constants import CAN_LEFT, CAN_RIGHT
from ..kinematics.config import KinematicsConfig
from ..robot.config import AxolConfig
from ..robot.head import HeadConfig
from ..robot.jelly import JellyConfig
from ..teleop.config import ReengageMode, VRTeleopConfig
from ..teleop.page import PagePlanConfig
from ..vr.config import VRServerConfig

T = TypeVar("T")

_logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# numpy.ndarray codec.
#
# draccus has no built-in encoder/decoder for ``numpy.ndarray`` (used by
# the VR teleop rest-pose fields). Encode to a plain list and decode back
# to a float32 array — the only ndarray config fields are joint vectors.
# ----------------------------------------------------------------------


@draccus.encode.register
def _encode_ndarray(arr: np.ndarray) -> list[float]:
    return arr.tolist()


draccus.decode.register(
    np.ndarray, lambda raw, _path=(): np.asarray(raw, dtype=np.float32)
)


# draccus's attribute-docstring extraction (used only to populate
# --help text) raises IndexError on some source layouts (e.g. a config
# whose last field is the final line of its module; still present in
# 0.11.6). The help text is cosmetic, so wrap the extractor to degrade
# gracefully to "no docstring" instead of crashing the whole parse.
from draccus.wrappers import docstring as _draccus_docstring  # noqa: E402

_orig_get_attribute_docstring = _draccus_docstring.get_attribute_docstring


def _safe_get_attribute_docstring(some_dataclass: type, field_name: str) -> Any:
    try:
        return _orig_get_attribute_docstring(some_dataclass, field_name)
    except Exception:  # noqa: BLE001
        return _draccus_docstring.AttributeDocString()


_draccus_docstring.get_attribute_docstring = _safe_get_attribute_docstring


# ----------------------------------------------------------------------
# Literal choice decoders.
#
# draccus (still as of 0.11.6) has no built-in decoder for
# ``typing.Literal`` and its registry only accepts concrete type objects
# (not the bare ``typing.Literal`` origin), so we register one decoder per
# concrete alias. Each rejects out-of-set values, mirroring argparse
# ``choices=``.
#
# Every ``Literal`` field that draccus parses must be registered this way,
# including ones defined elsewhere: the ``lerobot`` config modules call
# :func:`register_literal` for their own aliases (e.g.
# ``ZedCameraConfig.eyes``, ``AxolRobotConfig.video_backend``). The import
# arrow only ever points *into* this module, so it stays ``lerobot``-free.
# ----------------------------------------------------------------------


def register_literal(lit: T) -> T:
    """Register a draccus decoder for a concrete ``Literal[...]`` alias."""
    allowed = get_args(lit)

    def _decode(raw: Any, _path: Any = ()) -> Any:
        if raw not in allowed:
            raise ValueError(f"{raw!r} is not one of {list(allowed)}")
        return raw

    draccus.decode.register(lit, _decode)
    return lit


LogLevel = register_literal(Literal["DEBUG", "INFO", "WARNING", "ERROR"])
# ``VRTeleopConfig.reengage`` — defined next to its dataclass, registered here
# because this module is the one that imports draccus.
register_literal(ReengageMode)
# Downscale target for the recorded dataset video (collect-data). Names mirror
# ``ZED_RESOLUTION_DIMS``; the relay clamps to the capture resolution so this
# only ever downscales (never upscales).
DatasetResolution = register_literal(Literal["SVGA", "HD1080", "HD1200"])
PolicyType = register_literal(
    Literal["act", "smolvla", "diffusion", "tdmpc", "vqbet", "pi0", "pi05", "groot"]
)
# run-policy and collect-dagger also accept ``custom`` for a remote endpoint
# speaking the continuation-aware custom policy interface instead of loading
# a LeRobot checkpoint. Both commands require the same wire-version-2 contract.
RunPolicyType = register_literal(Literal[PolicyType, "custom"])
AggregateFn = register_literal(
    Literal[
        "temporal_ensemble",
        "weighted_average",
        "latest_only",
        "average",
        "conservative",
    ]
)
MantisSource = register_literal(Literal["quest", "lighthouse"])
# Collect data's episode file format: a LeRobot dataset (the default) or one
# MCAP file per episode (``almond_axol.recording.mcap``).
RecordingFormat = register_literal(Literal["lerobot", "mcap"])
# The video codec of MCAP episodes, encoded once on the Jetson.
McapVideoCodec = register_literal(Literal["h264", "h265"])


# ----------------------------------------------------------------------
# Parser: draccus + full-default overlay.
# ----------------------------------------------------------------------


def _strip_required_inputs(instance: Any, node: Any) -> None:
    """Recursively drop ``required_input``-marked fields from the overlay.

    A nested field can be made a *required user input* — no usable default,
    even when its parent dataclass is reachable via a ``default_factory`` —
    by marking it ``field(metadata={"required_input": True})``. Its owning
    factory still supplies a placeholder so the default config is
    constructible for encoding; removing the placeholder here keeps it out
    of the overlay so draccus raises "missing required field" unless the
    user supplies it (on the CLI or via ``--config_path``).
    """
    if not dataclasses.is_dataclass(instance) or not isinstance(node, dict):
        return
    for f in dataclasses.fields(instance):
        if f.metadata.get("required_input"):
            node.pop(f.name, None)
            continue
        value = getattr(instance, f.name, None)
        if dataclasses.is_dataclass(value) and isinstance(node.get(f.name), dict):
            _strip_required_inputs(value, node[f.name])
        elif isinstance(value, dict) and isinstance(node.get(f.name), dict):
            # Dicts of dataclasses (e.g. AxolRobotConfig.cameras) — recurse
            # into each entry so per-camera required fields (serial) are
            # stripped from the overlay too.
            for key, item in value.items():
                if dataclasses.is_dataclass(item) and isinstance(
                    node[f.name].get(key), dict
                ):
                    _strip_required_inputs(item, node[f.name][key])


def _default_overlay(config_class: type) -> dict[str, Any]:
    """Encode ``config_class``'s full default config into a nested dict.

    Required fields (no default and no ``default_factory``) are filled
    with ``None`` only so the instance can be constructed for encoding,
    then dropped from the overlay — the user must still supply them on the
    CLI or in ``--config_path`` (and draccus raises "missing required
    field" if they don't). Nested fields marked
    ``field(metadata={"required_input": True})`` are likewise dropped (see
    :func:`_strip_required_inputs`).
    """
    sentinel_kwargs: dict[str, Any] = {}
    required: list[str] = []
    for f in dataclasses.fields(config_class):
        if f.default is MISSING and f.default_factory is MISSING:
            sentinel_kwargs[f.name] = None
            required.append(f.name)
    instance = config_class(**sentinel_kwargs)
    overlay = draccus.encode(instance)
    for name in required:
        overlay.pop(name, None)
    _strip_required_inputs(instance, overlay)
    return overlay


SETTINGS_PATH_ARG = "settings_path"
NO_SETTINGS_ARG = "no_settings"


class _OverlayArgumentParser(draccus.argparsing.ArgumentParser):  # type: ignore[misc]
    """``draccus.ArgumentParser`` that seeds the full default config.

    Overrides ``_postprocessing`` to deep-merge in ``self._overlay`` as
    the lowest-priority layer (below the ``--config_path`` file and below
    the explicit CLI flags), so a single deep override like
    ``--axol.left.elbow.kp 200`` keeps the elbow's other per-joint
    defaults instead of demanding the whole ``JointConfig``. Kept faithful
    to draccus 0.11.6's own ``_postprocessing`` (pinned in pyproject).

    With ``settings_op`` set, the robot's shared settings file is folded in
    directly above the defaults (see :mod:`almond_axol.settings`), and two
    extra options control it: ``--settings_path PATH`` reads a different
    settings file and ``--no_settings`` skips it. Both are consumed here and
    never reach the config dataclass.
    """

    def __init__(
        self,
        *args: Any,
        overlay: dict[str, Any],
        fallback: dict[str, Any] | None = None,
        settings_op: str | None = None,
        settings_args: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._overlay = overlay
        self._fallback = fallback or {}
        self._settings_op = settings_op
        self._settings_args = settings_args
        super().__init__(*args, **kwargs)
        if settings_op is not None:
            self.parser.add_argument(
                f"--{SETTINGS_PATH_ARG}",
                type=str,
                metavar="PATH",
                help=(
                    "Shared robot settings file to apply beneath --config_path "
                    "and the flags (default: ~/.almond/settings.json, the file "
                    "the control panel edits)."
                ),
            )
            self.parser.add_argument(
                f"--{NO_SETTINGS_ARG}",
                action="store_true",
                help="Ignore the shared robot settings file; use built-in defaults.",
            )

    def _shared_settings_overlay(
        self,
        settings_path: str | None,
        disabled: bool,
        repo_id: Any = None,
    ) -> dict[str, Any]:
        if self._settings_op is None or disabled:
            return {}
        from ..settings import load_store, shared_overlay, store_path

        if settings_path is not None and not Path(settings_path).is_file():
            self.parser.error(f"--{SETTINGS_PATH_ARG}: no such file: {settings_path}")
        # Fail closed: a settings file that exists but cannot be read must
        # not silently turn into the calibrated defaults — that is a
        # different robot. Name the escape hatch so the operator can still
        # run while they repair the file.
        try:
            store = load_store(settings_path)
        except Exception as exc:  # noqa: BLE001 - any read/parse failure
            shown = settings_path if settings_path is not None else str(store_path())
            self.parser.error(
                f"could not read the settings file {shown}: "
                f"{type(exc).__name__}: {exc} "
                f"(fix it, or pass --{NO_SETTINGS_ARG} to run without it)"
            )
        # The run's repo id steers the fold like the panel's does: the stored
        # dataset root is the folder datasets live in, and the command's
        # ``root`` is this dataset's own folder under it.
        args = dict(self._settings_args or {})
        if repo_id is not None:
            args["repo_id"] = repo_id
        return shared_overlay(self._settings_op, args, store=store)

    def _postprocessing(self, parsed_args: Any) -> Any:
        import warnings

        from draccus import cfgparsing, utils
        from draccus.parsers import decoding

        parsed_arg_values = vars(parsed_args)
        # The settings selectors are ours, not the config's: pull them out
        # before draccus deflattens the namespace into the dataclass.
        settings_path = parsed_arg_values.pop(SETTINGS_PATH_ARG, None)
        no_settings = bool(parsed_arg_values.pop(NO_SETTINGS_ARG, False))
        for key in parsed_arg_values:
            parsed_value = cfgparsing.parse_string(parsed_arg_values[key])
            if isinstance(parsed_value, str) and parsed_value.startswith("include"):
                with open(parsed_value[len("include ") :], encoding="utf-8") as f:
                    parsed_arg_values[key] = cfgparsing.load_config(f)
            else:
                parsed_arg_values[key] = parsed_value

        config_path = self.config_path
        if utils.CONFIG_ARG in parsed_arg_values:
            new_config_path = parsed_arg_values[utils.CONFIG_ARG]
            if config_path is not None:
                warnings.warn(
                    UserWarning(
                        f"Overriding default {config_path} with {new_config_path}"
                    ),
                    stacklevel=2,
                )
            config_path = new_config_path
            del parsed_arg_values[utils.CONFIG_ARG]

        if config_path is not None:
            with open(config_path, encoding="utf-8") as f:
                file_args = cfgparsing.load_config(f, file=config_path)
        else:
            file_args = {}

        deflat_d = utils.deflatten(parsed_arg_values, sep=".")
        # The repo id the run ends up with, from the layer that wins it.
        repo_id = next(
            (
                layer["repo_id"]
                for layer in (deflat_d, file_args, self._fallback)
                if isinstance(layer, dict) and layer.get("repo_id") is not None
            ),
            None,
        )
        shared = self._shared_settings_overlay(settings_path, no_settings, repo_id)
        # Precedence (later wins): defaults -> shared settings file -> caller
        # fallback -> config file -> CLI.
        deflat_d = mergedeep.merge(
            {}, self._overlay, shared, self._fallback, file_args, deflat_d
        )
        return decoding.decode(self.config_class, deflat_d)


# Per-joint arm fields (``kp`` / ``kd`` / ``friction.*`` / ``mass`` / ``com``
# / ``j_eff`` / ``kd_host`` for the seven arm joints). For a config that
# embeds ``AxolConfig`` these are ~140 of the ~165 generated options and
# flood ``--help`` into illegibility. Matched anywhere in a dotted option
# string so it works for both ``--axol.left.elbow.kp`` (teleop) and
# ``--robot_config.axol_config.left.elbow.kp`` (collect-data / run-policy).
_JOINT_FIELD_RE = re.compile(
    r"\.(shoulder_1|shoulder_2|shoulder_3|elbow|wrist_1|wrist_2|wrist_3)\."
)

# draccus auto-generates a ``--<name> str`` "Config file for <name>" include
# option for every nested dataclass *type* (e.g. ``--axol``, ``--left``,
# ``--shoulder_1``, ``--friction``, ``--gripper``). They duplicate the single
# top-level ``--config_path`` at every level of the tree and add nothing but
# noise to ``--help``. ``--config_path`` itself is help "Path for a config
# file ..." so it's not caught by this prefix.
_INCLUDE_HELP_PREFIX = "Config file for "

# Clean, accurate help for the handful of nested fields kept visible in
# ``--help`` (keyed by the option's leaf segment, so it covers both
# ``--axol.left_stiffness`` and ``--robot_config.axol_config.left_stiffness``).
# draccus's inline-docstring extraction mis-renders some of these as raw
# source (e.g. the ``left_stiffness`` line dumps the ``field(...)`` defaults),
# so we override them outright.
_FIELD_HELP: dict[str, str] = {
    "left_stiffness": (
        "Compliance blend in [0, 1]: 1 (default) runs the tuned gains, lower "
        "only adds compliance. A scalar (all arm joints) or a 7-element "
        "list, one per joint."
    ),
    "right_stiffness": (
        "Compliance blend in [0, 1]: 1 (default) runs the tuned gains, lower "
        "only adds compliance. A scalar (all arm joints) or a 7-element "
        "list, one per joint."
    ),
    "max_step_rad": "Max change (rad) in any arm joint between consecutive commands.",
    "has_gripper": (
        "Whether this robot has grippers. Set false for the gripperless SKU: "
        "gripper motors are never enabled and gripper commands are ignored."
    ),
    "torque_limit": "Peak gripper output torque (Nm), at most 5.",
    "max_speed": "Max gripper joint speed (rad/s).",
    "serial": "Serial number of the ZED camera to open (0 = slot unassigned).",
}

# Substrings that mark draccus inline help as mis-extracted source code.
_GARBLED_HELP_MARKERS = ("field(", "default_factory", "def ", "lambda")


def _is_help_noise(action: argparse.Action) -> bool:
    """True if ``action`` should be hidden from ``--help`` (still parseable).

    ``argparse.SUPPRESS`` on ``action.help`` only affects the help listing;
    the option is still parsed normally, so every field stays overridable.
    Hides the per-joint arm gains and draccus's per-nested-dataclass config-
    file include options, leaving the handful of common top-level / stiffness
    / gripper fields visible.
    """
    if any(_JOINT_FIELD_RE.search(opt) for opt in action.option_strings):
        return True
    return (action.help or "").startswith(_INCLUDE_HELP_PREFIX)


def _condense_help(ap: argparse.ArgumentParser) -> None:
    """Trim a draccus-built parser's ``--help`` down to the common fields.

    A config that embeds :class:`AxolConfig` expands to ~165 options across
    ~36 argument groups; the per-joint gains and draccus's per-dataclass
    "Config file for X" includes make ``--help`` unreadable. This:

    - Suppresses the noisy options (see :func:`_is_help_noise`). draccus
      registers the include options on the argument *groups* but not on
      ``parser._actions``, so both are scanned.
    - Drops the per-nested-dataclass section docstrings and any section
      left with no visible option, so only the command summary plus the
      common top-level / stiffness / gripper fields remain.

    Purely cosmetic: every suppressed field is still fully overridable on
    the CLI. A no-op for configs without nested dataclasses (e.g.
    ``gravity-comp``), whose help is already short.

    Private-API note: this is the one place we intentionally read argparse's
    internal ``_actions`` / ``_action_groups`` / ``_group_actions``. There is
    no public way to condense help here — the truly public seam is
    ``add_argument(help=SUPPRESS)`` at construction time, but *draccus* builds
    the parser, not us, so we can only adjust it after the fact; argparse
    exposes no public post-hoc help API and ``HelpFormatter`` subclassing is
    equally undocumented. These attributes have been stable since Python 2,
    but the whole introspection is wrapped defensively so a future CPython
    change degrades to the full (un-condensed) help instead of breaking
    ``--help`` and argument parsing for every command.
    """
    # The epilog narrates the condensing ("only common fields are shown"), so
    # it's only set once we know condensing happened — either it ran (below) or
    # it was skipped by a future argparse layout change (the except block). A
    # config with nothing to condense (no nested dataclasses, e.g.
    # ``gravity-comp``) shows its full, short help with no epilog.
    epilog = (
        "Only common fields are shown above. Every nested config field is "
        "still overridable from the CLI — e.g. per-joint gains like "
        "--axol.left.elbow.kp 60 (or --robot_config.axol_config.* for "
        "collect-data / run-policy) — or load a whole-config file with "
        "--config_path. The robot's shared settings file "
        "(~/.almond/settings.json, edited by the control panel) is applied "
        "beneath both by default; --no_settings skips it. Full reference: "
        "https://docs.almond.bot/cli/configuration"
    )

    try:
        # draccus registers the include options on the argument *groups* but
        # not on ``parser._actions``, so both are scanned.
        actions: dict[int, argparse.Action] = {id(a): a for a in ap._actions}
        for group in ap._action_groups:
            for a in group._group_actions:
                actions[id(a)] = a

        suppressed = 0
        for a in actions.values():
            if _is_help_noise(a):
                a.help = argparse.SUPPRESS
                suppressed += 1
        if not suppressed:
            return
        ap.epilog = epilog

        # Clean up the help shown for the fields that remain visible.
        for a in actions.values():
            if a.help == argparse.SUPPRESS:
                continue
            opt = next((o for o in a.option_strings if o.startswith("--")), "")
            leaf = opt.lstrip("-").split(".")[-1]
            if leaf in _FIELD_HELP:
                a.help = _FIELD_HELP[leaf]
            elif any(marker in (a.help or "") for marker in _GARBLED_HELP_MARKERS):
                a.help = None

        for group in ap._action_groups:
            # Nested-dataclass groups are titled like ``AxolConfig ['axol']`` /
            # ``JointConfig ['axol.left.elbow']``; their docstrings are the bulk
            # of the noise. The top command-config group (no ``[`` in the title)
            # keeps its docstring as the command summary.
            if "[" in (group.title or ""):
                group.description = None
            if not any(a.help != argparse.SUPPRESS for a in group._group_actions):
                group.title = None
                group.description = None
    except AttributeError:
        # argparse changed its internal layout; show the full help rather than
        # crash. Parsing is unaffected (these attrs only drive --help). Still
        # attach the epilog so the "everything is overridable" pointer survives.
        ap.epilog = epilog
        _logger.debug(
            "Skipping --help condensing: argparse internals not as expected.",
            exc_info=True,
        )


def parse(
    config_class: type[T],
    argv: list[str],
    *,
    fallback_overlay: dict[str, Any] | None = None,
    settings_op: str | None = None,
    settings_args: dict[str, Any] | None = None,
) -> T:
    """Parse ``argv`` into ``config_class`` with full-default overlay.

    draccus auto-adds ``--config_path PATH`` for a whole-config JSON/YAML
    file; every nested field is also overridable via ``--dotted.path
    VALUE``. Unspecified fields fall back to the dataclass defaults.

    ``settings_op`` names the operation (a :data:`~almond_axol.serve.commands.
    COMMANDS` id such as ``"teleop"``) whose shared-settings mapping applies:
    the robot's ``~/.almond/settings.json`` — the file the control panel
    edits — is then folded in directly above the dataclass defaults, so a
    direct CLI run uses the same values as a panel-launched one. It also adds
    ``--settings_path PATH`` (read another settings file) and
    ``--no_settings`` (built-in defaults only). ``settings_args`` are the
    request-style args that steer the fold (``mantis`` / ``mantis_source``;
    see :func:`almond_axol.settings.shared_overlay`). ``fallback_overlay``
    adds caller-supplied defaults above the shared settings but below both
    config files and explicit flags.

    Precedence (later wins): defaults → shared settings → ``fallback_overlay``
    → ``--config_path`` file → CLI flags.

    Deeply-nested per-joint gains and draccus's per-dataclass config-file
    includes are hidden from ``--help`` (but remain fully overridable) so
    the listing stays scannable; an epilog points at the full reference.
    """
    parser = _OverlayArgumentParser(
        config_class=config_class,
        overlay=_default_overlay(config_class),
        fallback=fallback_overlay,
        settings_op=settings_op,
        settings_args=settings_args,
    )
    _condense_help(parser.parser)
    try:
        return parser.parse_args(argv)
    except (draccus.ParsingError, draccus.utils.DecodingError) as exc:
        # Surface config errors (missing required field, bad choice, type
        # mismatch) as a clean usage error instead of a traceback.
        # draccus wraps the underlying argparse parser as ``parser.parser``.
        parser.parser.error(str(exc))


def normalize_bool_flags(argv: list[str], *names: str) -> list[str]:
    """Let the named bool fields be passed as bare flags.

    draccus parses bool fields as value-taking arguments (``--sim true``), so
    rewrite a standalone ``--sim`` (one followed by another flag or nothing)
    into ``--sim true``. An explicit ``--sim true`` / ``--sim false`` /
    ``--sim=...`` is left untouched.

    Args:
        argv: Raw argument list.
        names: Field names to accept bare, without the leading dashes.
    """
    flags = {f"--{name}" for name in names}
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in flags:
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if nxt is None or nxt.startswith("-"):
                out.extend((tok, "true"))
                i += 1
                continue
        out.append(tok)
        i += 1
    return out


# ----------------------------------------------------------------------
# Command configs that don't touch lerobot (kept import-cheap for sim).
# ----------------------------------------------------------------------


@dataclass
class TeleopCmdConfig:
    """Config for ``axol teleop``.

    Runs on the real Axol robot by default; pass ``--sim`` to drive the
    browser visualizer instead (the ``axol`` config and CAN channels are
    ignored in sim). Gripper torque limits and the compliance/stiffness
    blend live on the nested ``axol`` config — override them via
    ``--axol.left.gripper.torque_limit`` and ``--axol.left_stiffness``.
    Disable an arm with ``--left_channel null`` / ``--right_channel null``.
    Teleop session parameters (e.g. the position multiplier) live on the
    nested ``teleop`` config — e.g. ``--teleop.position_multiplier 2.0``.
    IK solver cost weights live on the nested ``kinematics`` config — e.g.
    ``--kinematics.pos_weight 100`` or ``--kinematics.max_joint_delta 0.02``.

    Map camera slots to local ZED serial numbers via ``--cameras`` to also
    stream them to the headset (overhead as the main feed, wrist cameras
    switched with the right thumbstick) — e.g. ``--cameras "{overhead:
    41234567, left_arm: 41234568}"``. Requires the ZED SDK and pyzed
    (``axol zed.install``) plus the GStreamer NVENC stack (``axol
    gst.install``) installed locally.

    A stereo ZED X overhead is detected automatically from its serial: its
    two eyes are relayed packed side-by-side in a single ``overhead_sbs``
    track (one decoder session on the headset) and rendered per-lens for
    true stereo. ``--resolution`` picks the capture resolution for all
    cameras (``SVGA`` / ``HD1080`` / ``HD1200``); ``null`` (the default)
    keeps each camera's SDK default. Headset streaming is fixed at 30 fps,
    independently of the capture rate used by recording or policy cameras.

    ``--depth_models`` picks the neural depth model the 3D scene uses, by
    camera role (``head`` / ``wrist``), e.g. ``--depth_models "{head:
    NEURAL_MAX}"``. A role left out runs the computer's default
    (:func:`almond_axol.video.depth_specs.depth_modes`). A model the
    computer can't run falls back to the default.

    ``--camera_eyes`` overrides which eye(s) of a stereo slot are streamed to
    the headset, keyed by slot (``both`` / ``left`` / ``right``) — e.g.
    ``--camera_eyes "{overhead: both, left_arm: left}"``. Unset slots fall
    back to the default policy (overhead streams both eyes packed
    side-by-side, wrists stream their left eye).

    The VR WebSocket server (port, TLS certs) lives on the nested
    ``vr_server`` config — e.g. ``--vr_server.port 9000``.

    The hardware a session drives is inferred from the CAN interfaces present
    on the host: the Axol arms when their channels exist, Jelly's wheels when
    ``can_alm_axol_b`` does, and its lift when the lift bus does (see
    :func:`almond_axol.robot.jelly.detect_jelly`). The thumbsticks then drive
    Jelly (left stick translates, right stick x rotates) and the stick clicks
    run the lift (left click down, right click up), independent of the arm
    engage toggle. ``--arms false``, ``--jelly.wheels false`` and
    ``--jelly.lift false`` switch attached hardware off. Jelly parameters live
    on the nested ``jelly`` config — e.g. ``--jelly.max_speed 5`` or
    ``--jelly.channel can0``.

    A motorized head is driven when its two motors answer on
    ``can_alm_axol_h``, and turns with the headset. ``--head.enabled false``
    leaves it off and ``--head.follow false`` keeps it looking straight ahead.

    With the arms off (or their CAN interfaces absent while Jelly's are
    present) the session drives *just* Jelly: the arms are never constructed
    and the Axol hub CAN channels are never touched — only the VR server
    (thumbstick stream) and the Jelly run.

    The control panel's Teleop page drives the same session (planned moves,
    gripper jogs, the drive pad and navigation): see
    :class:`~almond_axol.teleop.page.TeleopArbiter`. Its planning and jog
    speeds live on the nested ``page`` config, e.g. ``--page.arm_speed 0.4``.
    In sim a mobile Axol gets a simulated Jelly (lift and base).
    """

    sim: bool = False
    # Mantis teleop is grippers-only by design: the rig triggers drive the two
    # handheld grippers on can_mantis_l/r over CAN, and nothing else starts —
    # no tracking, VR server, cameras, or recording. Tracked Mantis runs are
    # data collection's job (`axol collect-data --mantis`). Mutually exclusive
    # with --sim.
    mantis: bool = False
    # Normalized trigger position observed at a full physical squeeze. A
    # value below 1.0 stretches that side's input range so a fully squeezed
    # trigger still commands a fully closed Mantis gripper.
    mantis_left_trigger_full_scale: float = 1.0
    mantis_right_trigger_full_scale: float = 1.0
    arms: bool = True
    """Drive the Axol arms. Off leaves the arms and their CAN channels
    untouched (no Axol hub needed) and drives only Jelly. Sim always models
    the arms, so it needs this on."""
    axol: AxolConfig = field(default_factory=AxolConfig)
    teleop: VRTeleopConfig = field(default_factory=VRTeleopConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    vr_server: VRServerConfig = field(default_factory=VRServerConfig)
    jelly: JellyConfig = field(default_factory=JellyConfig)
    page: PagePlanConfig = field(default_factory=PagePlanConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    left_channel: str | None = CAN_LEFT
    right_channel: str | None = CAN_RIGHT
    cameras: dict[str, int] = field(default_factory=dict)
    camera_eyes: dict[str, str] = field(default_factory=dict)
    resolution: str | None = None
    depth_models: dict[str, str] = field(default_factory=dict)
    log_level: LogLevel = "INFO"


@dataclass
class GravityCompCmdConfig:
    """Config for ``axol gravity-comp``.

    ``free_joints`` is a list of arm-joint names (e.g.
    ``[WRIST_3, ELBOW]``) to gravity-compensate; ``null`` (the default)
    frees all seven arm joints. Disable an arm with ``--left_channel
    null`` / ``--right_channel null``.

    The gravity feed-forward torque (per-joint mass / centre-of-mass) and
    the impedance gains used to hold non-free joints both come from the
    nested ``axol`` config — override them via e.g.
    ``--axol.left.elbow.kp 60`` or ``--axol.left_stiffness 0.8``.

    ``record`` captures the hand-guided session with the same flight
    recorder teleop uses (see :mod:`almond_axol.teleop.recorder`): the
    measured arm-joint positions and torques are written to
    ``<prefix>_gc.npz`` when the session ends. A bare name records into
    ``~/.almond/recordings/``, where ``axol motion.build`` finds it — so a
    reference motion can be built from a hand-guided demonstration instead
    of a teleoperated one. The capture keeps the last ~5 minutes; the
    still lead-in/lead-out is trimmed at build time.
    """

    axol: AxolConfig = field(default_factory=AxolConfig)
    left_channel: str | None = CAN_LEFT
    right_channel: str | None = CAN_RIGHT
    free_joints: list[str] | None = None
    record: str | None = None
    """Recording name for the hand-guided session — the measured joints are
    captured so axol motion.build can turn them into a reference motion. A
    bare name lands in ~/.almond/recordings/; empty disables recording."""
    # 0.5 (was 0.25): residual gravity-model error away from the calibration
    # pose shows as slow creep on low-friction joints (wrist_2) once kp=0 —
    # creep speed is roughly error/kd, so doubling kd halves it without
    # making hand-guiding feel heavy.
    kd: float = 0.5
    rate_hz: float = 250.0
    log_level: LogLevel = "INFO"
