"""Factory calibration in Supabase Storage, keyed by the hub adapter serial.

Every robot is friction- and gravity-calibrated at the factory (``axol
tune.factory``), and the fitted values are uploaded here so any machine the
robot is later plugged into can fetch them — the hub adapter travels with
the arms, so its USB serial is the robot's identity even after the compute
host is reflashed.

The documents live in a **public** Storage bucket, one object per robot::

    axol-calibrations/<hub_serial>.json

Public objects are served over plain HTTPS with no API key, so *fetching
needs no credentials at all* — ``axol calibration.pull`` (and the automatic
pull at the end of ``axol can.setup``) work on any machine that knows the
project URL, which is baked in below. **Uploading** (the factory) needs a
key with write access to the bucket::

    AXOL_SUPABASE_URL=https://<project>.supabase.co   # optional if baked in
    AXOL_SUPABASE_KEY=<service key with storage write>

set in the environment or a ``.env`` / ``.env.local`` (the CLI loads those
at startup; see :mod:`almond_axol.utils.dotenv`). Without the key the cloud
half reports itself unavailable and ``tune.factory`` still calibrates and
saves locally.

One-time Supabase setup: create a Storage bucket named
``axol-calibrations`` and mark it **public** (no table, no RLS policies
needed — write access comes from the service key).

Motor corrections (``axol tune.motor``) are also stored one object per motor,
``motors/<side>-<joint>-<firmware>-<encoder zero>.json``, which bring-up looks up
whatever hub is fitted (see :mod:`.known_corrections`).

The document has the same shape as ``~/.almond/calibration.json`` (see
:mod:`.calibration`): per-side, per-joint ``friction`` / ``mass`` / ``com``
entries — ``mass`` is how a custom gripper's weight follows the robot.

Uses only stdlib HTTP so the SDK gains no new dependency.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ..utils.dotenv import load_local_env
from .motor_correction import MotorCorrection, MotorIdentity

_BUCKET = "axol-calibrations"
_ENV_URL = "AXOL_SUPABASE_URL"
_ENV_KEY = "AXOL_SUPABASE_KEY"
_TIMEOUT_S = 15.0

# The project URL is public by design (it's in every fetch URL), so it is
# baked in — fetching then needs zero setup on user machines. The
# AXOL_SUPABASE_URL environment variable overrides it either way.
PUBLIC_SUPABASE_URL = "https://ywizlbkohziyzcesnzou.supabase.co"


def supabase_url() -> str | None:
    """The project URL: environment/.env override, else the baked-in one."""
    load_local_env()
    url = os.environ.get(_ENV_URL) or PUBLIC_SUPABASE_URL
    return url.rstrip("/") if url else None


def supabase_credentials() -> tuple[str, str] | None:
    """The (url, write key) pair for uploads when configured, else None.

    Re-runs the ``.env`` load defensively for non-CLI entry points (it is
    idempotent and never overrides real environment variables).
    """
    url = supabase_url()
    key = os.environ.get(_ENV_KEY)
    if not url or not key:
        return None
    return url, key


def _object_path(hub_serial: str) -> str:
    return f"{_BUCKET}/{urllib.parse.quote(hub_serial, safe='')}.json"


def push_calibration(
    creds: tuple[str, str], hub_serial: str, calibration: dict[str, Any]
) -> None:
    """Upsert one robot's calibration object (keyed by hub serial)."""
    url, key = creds
    stored_hub_serial = calibration.get("hub_serial")
    if stored_hub_serial not in (None, hub_serial):
        raise RuntimeError(
            "Calibration identity mismatch: document belongs to "
            f"{stored_hub_serial!r}, not {hub_serial!r}"
        )
    calibration = {**calibration, "hub_serial": hub_serial}
    _upload(url, key, _object_path(hub_serial), calibration)


def _upload(url: str, key: str, path: str, document: dict[str, Any]) -> None:
    """Upsert one JSON object. Raises ``RuntimeError`` when it fails."""
    req = urllib.request.Request(
        f"{url}/storage/v1/object/{path}",
        data=json.dumps(document, indent=2, sort_keys=True).encode(),
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "x-upsert": "true",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S):
            pass
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Supabase upload failed ({exc.code}): {detail}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Supabase unreachable: {exc.reason}")


def fetch_calibration(hub_serial: str) -> dict[str, Any] | None:
    """This robot's calibration document, or None when it has none stored.

    Keyless: reads the public bucket URL directly. Raises ``RuntimeError``
    when no project URL is configured or the fetch fails for a reason other
    than the object not existing.
    """
    url = supabase_url()
    if url is None:
        raise RuntimeError(
            "No Supabase project URL configured — set AXOL_SUPABASE_URL "
            "(environment or .env)."
        )
    req = urllib.request.Request(
        f"{url}/storage/v1/object/public/{_object_path(hub_serial)}"
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        # Storage answers a missing object with 400 or 404 depending on
        # version; both mean "nothing stored for this robot".
        if exc.code in (400, 404):
            return None
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Supabase fetch failed ({exc.code}): {detail}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Supabase unreachable: {exc.reason}")
    try:
        doc = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(
            f"Malformed factory calibration for hub {hub_serial}: {exc}"
        ) from exc
    if not isinstance(doc, dict):
        raise RuntimeError(
            f"Malformed factory calibration for hub {hub_serial}: "
            "top level is not an object"
        )
    stored_hub_serial = doc.get("hub_serial")
    if stored_hub_serial not in (None, hub_serial):
        raise RuntimeError(
            "Factory calibration identity mismatch: fetched document belongs "
            f"to {stored_hub_serial!r}, not {hub_serial!r}"
        )
    return doc


def merge_cloud_document(
    existing: dict[str, Any], document: dict[str, Any], hub_serial: str
) -> dict[str, Any]:
    """Merge calibration results over the stored cloud document.

    Per joint and per field, as the robot overlays its local file on the
    factory data: a one-arm run keeps the other arm, a joint whose gravity fit
    was rejected keeps its uploaded ``com`` / ``mass``, and a joint that only
    has a new ``motor_correction`` keeps its friction and gravity.
    """
    merged: dict[str, Any] = {"version": 1, "hub_serial": hub_serial}
    for s in ("left", "right"):
        old = existing.get(s)
        new = document.get(s)
        side_doc = dict(old) if isinstance(old, dict) else {}
        if isinstance(new, dict):
            for joint, entry in new.items():
                prev = side_doc.get(joint)
                if (
                    isinstance(prev, dict)
                    and "stribeck_dfs" in entry
                    and "stribeck_gain" not in entry
                ):
                    # A fit saved without a gain replaces the stored fit's
                    # gain too (see update_joint_calibration).
                    prev = {k: v for k, v in prev.items() if k != "stribeck_gain"}
                side_doc[joint] = (
                    {**prev, **entry} if isinstance(prev, dict) else dict(entry)
                )
        if side_doc:
            merged[s] = side_doc
    return merged


def _motor_path(side: str, joint: str, motor: MotorIdentity) -> str:
    return f"{_BUCKET}/motors/{side}-{joint}-{motor.firmware}-{motor.encoder_zero}.json"


def push_motor_correction(
    creds: tuple[str, str], side: str, joint: str, correction: MotorCorrection
) -> None:
    """Upsert one motor's correction, stored by motor instead of by hub, so it
    is found whatever hub and computer the robot ends up with."""
    url, key = creds
    _upload(url, key, _motor_path(side, joint, correction.motor), correction.to_json())


def fetch_motor_correction(
    side: str, joint: str, motor: MotorIdentity, *, timeout: float = _TIMEOUT_S
) -> MotorCorrection | None:
    """The correction stored for exactly this motor, or None when there is none.

    Raises ``RuntimeError`` when Supabase can't be read or the document is bad.
    """
    url = supabase_url()
    path = _motor_path(side, joint, motor)
    try:
        with urllib.request.urlopen(
            f"{url}/storage/v1/object/public/{path}", timeout=timeout
        ) as resp:
            correction = MotorCorrection.from_json(json.loads(resp.read()))
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):  # nothing stored, as in fetch_calibration
            return None
        raise RuntimeError(f"Supabase fetch failed ({exc.code})") from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Motor correction not read: {exc}") from exc
    if correction.motor != motor:
        raise RuntimeError(f"{path} holds the correction of another motor")
    return correction
