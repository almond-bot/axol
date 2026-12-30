"""Factory calibration in Supabase Storage, one document per robot.

Every robot is friction- and gravity-calibrated at the factory (``axol
tune.factory``), and the fitted values are uploaded here so any machine the
robot is later plugged into can fetch them. The robot is named by an ID made
from its motors (:mod:`.robot_id`), so its hub and computer can both change.

The documents live in a **public** Storage bucket, one object per robot::

    axol-calibrations/<robot ID>.json

Robots calibrated before the ID are stored as ``<hub serial>.json``, which is
where a robot without a document under its ID is looked up.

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
from .robot_id import known_robot_id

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


def _object_path(name: str) -> str:
    return f"{_BUCKET}/{urllib.parse.quote(name, safe='')}.json"


def cloud_name(hub_serial: str) -> str:
    """What the robot on this hub is stored under: its ID, or the hub's serial
    while its motors have not been read."""
    return known_robot_id(hub_serial) or hub_serial


def push_calibration(
    creds: tuple[str, str], hub_serial: str, calibration: dict[str, Any]
) -> None:
    """Upsert the calibration of the robot on this hub, as :func:`cloud_name`."""
    url, key = creds
    stored_hub_serial = calibration.get("hub_serial")
    if stored_hub_serial not in (None, hub_serial):
        raise RuntimeError(
            "Calibration identity mismatch: document belongs to "
            f"{stored_hub_serial!r}, not {hub_serial!r}"
        )
    calibration = {**calibration, "hub_serial": hub_serial}
    if robot := known_robot_id(hub_serial):
        calibration["robot_id"] = robot
    _upload(url, key, _object_path(cloud_name(hub_serial)), calibration)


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


def fetch_calibration(
    hub_serial: str, *, timeout: float = _TIMEOUT_S
) -> dict[str, Any] | None:
    """This robot's calibration document, or None when it has none stored.

    Looked up by the robot's ID, then by its hub: robots calibrated before
    the ID are stored under the hub.
    """
    robot = known_robot_id(hub_serial)
    if robot:
        doc = _fetch(robot, timeout)
        if doc is not None:
            if doc.get("robot_id") != robot:
                raise RuntimeError(f"The document stored as {robot} is of another one")
            return doc
    doc = _fetch(hub_serial, timeout)
    if doc is None or (robot and doc.get("robot_id") not in (None, robot)):
        return None
    stored_hub_serial = doc.get("hub_serial")
    if stored_hub_serial not in (None, hub_serial):
        raise RuntimeError(
            "Factory calibration identity mismatch: fetched document belongs "
            f"to {stored_hub_serial!r}, not {hub_serial!r}"
        )
    return doc


def _fetch(name: str, timeout: float) -> dict[str, Any] | None:
    """One stored document, or None when there is none.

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
    req = urllib.request.Request(f"{url}/storage/v1/object/public/{_object_path(name)}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        # Storage answers a missing object with 400 or 404 depending on
        # version; both mean "nothing stored for this robot".
        if exc.code in (400, 404):
            return None
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Supabase fetch failed ({exc.code}): {detail}")
    except OSError as exc:  # URLError, and a timeout while reading
        raise RuntimeError(f"Supabase unreachable: {exc}")
    try:
        doc = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Malformed factory calibration for {name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(
            f"Malformed factory calibration for {name}: top level is not an object"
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
