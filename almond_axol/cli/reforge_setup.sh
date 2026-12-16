#!/usr/bin/env bash
# Reforge Joint Tracker setup for Axol, shipped for `axol reforge.setup` and
# `axol reforge.calibrate` (almond_axol/cli/reforge.py). Those commands pass
# AXOL_SERIAL, AXOL_RUN_USER, REFORGE_INTERFACE_DIR, UV_BIN and
# AXOL_REQUIREMENT (the almond-axol build this robot runs), and save the
# model folders to Axol's settings after --calibrate, so this script never
# writes settings.json itself. It also runs standalone.
set -euo pipefail
umask 077

die() { printf 'Reforge setup: %s\n' "$*" >&2; exit 1; }

case "${1:-}" in
  ""|--calibrate) ;;
  *) die "Usage: bash reforge-setup.sh [--calibrate]" ;;
esac
[[ $# -le 1 ]] || die "Usage: bash reforge-setup.sh [--calibrate]"

# Run under the same account as Axol. The SDK stores its host ID under that
# account and host-bound licenses must see the same host ID at runtime.
if [[ $(id -u) == 0 ]]; then
  command -v runuser >/dev/null || die "runuser is required for control-panel launches"
  exec runuser -u "${AXOL_RUN_USER:-user}" -- bash "$(realpath "$0")" "$@"
fi

: "${REFORGE_API_KEY:?Set REFORGE_API_KEY in the launcher environment}"
export REFORGE_API_KEY
export AXOL_OEM="${AXOL_OEM:-Almond Robotics}"
export AXOL_LEFT_SKU="${AXOL_LEFT_SKU:-AxolLeftArm}"
export AXOL_RIGHT_SKU="${AXOL_RIGHT_SKU:-AxolRightArm}"
export REFORGE_ORG_ID="${REFORGE_ORG_ID:-82e00f20-ce57-41fb-a55e-181efa3fdc9f}"
export AXOL_RUNTIME_ARM="${AXOL_RUNTIME_ARM:-right}"
[[ $AXOL_RUNTIME_ARM == left || $AXOL_RUNTIME_ARM == right ]] ||
  die "AXOL_RUNTIME_ARM must be left or right"

REPO_DIR="${REFORGE_INTERFACE_DIR:-$HOME/reforge-interface}"
ENV_FILE="${REFORGE_ENV_FILE:-$HOME/robot.env}"
REPO_URL=https://github.com/reforge-robotics/reforge-interface.git
REF="${REFORGE_INTERFACE_REF:-b82f8d53257ed2b176a688029aeea9f838ba1e58}"
[[ $REPO_DIR == /* && $ENV_FILE == /* ]] ||
  die "Use absolute paths for the checkout and env file"
if [[ -L $ENV_FILE || ( -e $ENV_FILE && ! -O $ENV_FILE ) ]]; then
  die "Use a regular env file owned by $(id -un), or choose a new REFORGE_ENV_FILE"
fi

command -v git >/dev/null || die "git is required"
UV="${UV_BIN:-$(command -v uv || true)}"
if [[ -z $UV && -x $HOME/.local/bin/uv ]]; then UV="$HOME/.local/bin/uv"; fi
[[ -n $UV ]] || die "Install uv or set UV_BIN to its executable"

if [[ -e $REPO_DIR/.git ]]; then
  if git -C "$REPO_DIR" rev-parse --verify HEAD >/dev/null 2>&1; then
    [[ -f $REPO_DIR/src/robot/pyproject.toml ]] &&
      grep -Eq '^name[[:space:]]*=[[:space:]]*"reforge-interface"[[:space:]]*$' \
        "$REPO_DIR/src/robot/pyproject.toml" ||
      die "The existing checkout at $REPO_DIR does not contain Reforge Interface"
    # Never discard someone's edits to Reforge's files. Untracked files
    # (recordings, models) survive the checkout below.
    git -C "$REPO_DIR" diff --quiet HEAD -- ||
      die "$REPO_DIR has edited files. Rename that folder to keep them, then run this again."
  fi
else
  mkdir -p "$REPO_DIR"
  [[ -z $(ls -A -- "$REPO_DIR") ]] ||
    die "$REPO_DIR is not empty and is not a Git checkout"
  git -C "$REPO_DIR" init -q
  git -C "$REPO_DIR" remote add origin "$REPO_URL"
fi
# Always fetch the approved source. Reuse the local checkout and its origin.
git -C "$REPO_DIR" fetch --depth 1 "$REPO_URL" "$REF"
git -C "$REPO_DIR" checkout --quiet --detach FETCH_HEAD
cd "$REPO_DIR"

"$UV" venv --allow-existing --python 3.12 .venv
# Upgrade reforge-core on a rerun so a robot that installed it before gets
# Reforge's fixes.
"$UV" pip install --python .venv/bin/python --upgrade-package reforge-core \
  "reforge-core[all]" -e src/robot
# reforge-interface pins its own almond-axol. Replace it with the build this
# robot runs, so it speaks the same protocol as the installed axol-rt.
if [[ -n ${AXOL_REQUIREMENT:-} ]]; then
  "$UV" pip install --python .venv/bin/python "$AXOL_REQUIREMENT"
fi

PY=.venv/bin/python
LIC=.venv/bin/reforge-license
export REFORGE_ENV_FILE="$ENV_FILE" REFORGE_ROBOT_PROFILE=AXOL

# The panel can supply its canonical chassis ID. Otherwise use Almond's hub
# identity helper, requiring the selected hub to be physically attached.
AXOL_SERIAL="${AXOL_SERIAL:-$("$PY" - <<'PYTHON'
from almond_axol.robot.identity import attached_hub_serials, hub_serial

serial = hub_serial()
if not serial or serial not in attached_hub_serials():
    raise SystemExit("No Axol hub detected. Pass the verified chassis ID as AXOL_SERIAL.")
print(serial)
PYTHON
)}"
export AXOL_SERIAL

# Update existing files too. The SDK writer keeps existing assignments and
# replaces the file under its lock. The API key stays in the process environment.
"$PY" - <<'PYTHON'
import json
import os
import re
from pathlib import Path
from uuid import UUID

from reforge_core.license.config import parse_env_text, write_env_values

path = Path(os.environ["REFORGE_ENV_FILE"])
path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
with path.open("a", encoding="utf-8"):
    pass
path.chmod(0o600)
current = parse_env_text(path.read_text(encoding="utf-8"))
saved_key = current.get("REFORGE_API_KEY", "").strip()
if saved_key and saved_key != os.environ["REFORGE_API_KEY"].strip():
    raise SystemExit("The env file contains a different API key. Remove that legacy entry or choose another env file.")
serial = os.environ["AXOL_SERIAL"].strip()
org = str(UUID(os.environ["REFORGE_ORG_ID"]))
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", serial):
    raise SystemExit("AXOL_SERIAL must be the stable chassis identifier")
if current.get("REFORGE_PROFILE_AXOL_EXT_ROBOT_ID", serial).strip() != serial:
    raise SystemExit("AXOL serial differs from the saved profile. Check the hub and env-file path.")
saved_org = current.get("REFORGE_PROFILE_AXOL_ORG_ID") or current.get("REFORGE_ORG_ID")
if saved_org and saved_org.strip() != org:
    raise SystemExit("AXOL organization differs from the saved file. Check the env-file path.")
profiles = [name.strip() for name in current.get("REFORGE_ROBOT_PROFILES", "").split(",") if name.strip()]
if "AXOL" not in profiles:
    profiles.append("AXOL")
selectors = {
    side: {"oem_name": os.environ["AXOL_OEM"].strip(), "sku_name": os.environ[f"AXOL_{side.upper()}_SKU"].strip()}
    for side in ("left", "right")
}
if any(not value for selector in selectors.values() for value in selector.values()):
    raise SystemExit("Catalog OEM and SKU names must be nonempty")
quoted = json.dumps(selectors, separators=(",", ":")).replace("'", "\\u0027")
write_env_values(path, {
    "REFORGE_ORG_ID": org,
    "REFORGE_ROBOT_PROFILES": ",".join(profiles),
    "REFORGE_PROFILE_AXOL_EXT_ROBOT_ID": serial,
    "REFORGE_PROFILE_AXOL_PRODUCTS": "pd-tuner,joint-tracker",
    "REFORGE_PROFILE_AXOL_RUNTIME_SUBSYSTEM": os.environ["AXOL_RUNTIME_ARM"],
    "REFORGE_PROFILE_AXOL_SUBSYSTEMS": "'" + quoted + "'",
})
PYTHON

# Full pair setup is retry-safe on the same host. Status alone checks only
# the selected runtime token, so it cannot establish both arm credentials.
"$LIC" setup --env-file "$ENV_FILE" --profile AXOL
"$LIC" status --env-file "$ENV_FILE" --profile AXOL |
  sed '/^Robot OEM: not set$/d; /^Robot SKU: not set$/d'

IDS=$("$PY" - <<'PYTHON'
import json
import os
import sys
from pathlib import Path
from uuid import UUID

from reforge_core.license.config import parse_env_text

values = parse_env_text(Path(os.environ["REFORGE_ENV_FILE"]).read_text())
selectors = json.loads(values["REFORGE_PROFILE_AXOL_SUBSYSTEMS"])
for side in ("left", "right"):
    selector = selectors[side]
    print(
        f"Saved {side} arm: OEM: {selector['oem_name']}; SKU: {selector['sku_name']}",
        file=sys.stderr,
    )
print(f"Runtime arm: {values['REFORGE_PROFILE_AXOL_RUNTIME_SUBSYSTEM']}", file=sys.stderr)
ids = json.loads(values["REFORGE_PROFILE_AXOL_CALIBRATION_ROBOT_IDS"])
arms = json.loads(values["REFORGE_PROFILE_AXOL_SUBSYSTEM_ACTIVATIONS"])
left, right = (str(UUID(ids[side])) for side in ("left", "right"))
if left == right or any(arms[side]["robot_id"] != ids[side] for side in ("left", "right")):
    raise SystemExit("Setup returned inconsistent Axol arm credentials.")
print(left, right)
PYTHON
)
read -r LEFT_ID RIGHT_ID <<<"$IDS"

if [[ ${1:-} != --calibrate ]]; then
  printf 'Joint Tracker license is set up. Run the calibration when the arms are clear.\n'
  exit 0
fi

"$PY" -m robot.run calibrate "${AXOL_ROBOT_IP:-127.0.0.1}" \
  --type pd_tuner joint_tracker --identify --subsystem left right \
  --robot_id "$LEFT_ID" "$RIGHT_ID"

# Both arm bundles must be present before Axol may use them. The caller saves
# the folders to Axol's settings.
for side in left right; do
  [[ -f $REPO_DIR/src/robot/models/current/$side/joint_tracker/model_bundle.json ]] ||
    die "Joint Tracker model for the $side arm is missing from $REPO_DIR/src/robot/models/current"
done
printf 'Joint Tracker models saved in %s\n' "$REPO_DIR/src/robot/models/current"
