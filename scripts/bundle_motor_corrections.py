"""Add a robot's saved motor corrections to the ones that ship with the software.

    python scripts/bundle_motor_corrections.py ~/calibration.json
    python scripts/bundle_motor_corrections.py ~/calibration.json --only right.shoulder_2

Use it for a robot that is delivered with another hub or computer than the one
it was calibrated on. See ``almond_axol/robot/known_corrections.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from almond_axol.robot.known_corrections import KNOWN_CORRECTIONS_PATH
from almond_axol.robot.motor_correction import MotorCorrection


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path, help="A robot's calibration.json")
    p.add_argument("--only", nargs="*", metavar="SIDE.JOINT", help="Only these joints")
    args = p.parse_args()

    def key(entry: dict) -> tuple:
        motor = entry["motor_correction"]["motor"]
        return entry["side"], entry["joint"], motor["firmware"], motor["encoder_zero"]

    known = {}
    if KNOWN_CORRECTIONS_PATH.exists():
        known = {key(e): e for e in json.loads(KNOWN_CORRECTIONS_PATH.read_text())}
    saved = json.loads(args.calibration.read_text())
    for side in ("left", "right"):
        for joint, values in saved.get(side, {}).items():
            correction = values.get("motor_correction")
            if correction is None or (args.only and f"{side}.{joint}" not in args.only):
                continue
            MotorCorrection.from_json(correction)  # refuse a bad one here
            entry = {"side": side, "joint": joint, "motor_correction": correction}
            print(f"{'Updated' if key(entry) in known else 'Added'} {key(entry)}")
            known[key(entry)] = entry
    lines = [json.dumps(known[k], separators=(",", ":")) for k in sorted(known)]
    KNOWN_CORRECTIONS_PATH.write_text("[\n" + ",\n".join(lines) + "\n]\n")


if __name__ == "__main__":
    main()
