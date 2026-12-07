"""Pick up an item of one color and put it on an item of another color.

Finds both with the head camera, so it works on the real robot too. When
no single arm reaches both, one arm sets the item down in the middle and
the other arm takes it from there.

Args:
    item: color of the item to pick up, such as "red".
    target: color of the item to put it on, such as "yellow".
"""

# Fingers close across y. Lean forward when straight down is out of reach.
GRIPS = [top_down(math.pi / 2, math.radians(t)) for t in (0, 20, 30)]
LIFT = 0.08  # clearance above a grasp or a drop (m)


def _find(robot, color):
    frame = robot.capture("overhead")
    blobs = [b for b in find_color(frame, color) if "pointTorso" in b]
    if not blobs:
        raise RuntimeError(f"No {color} item in view of the head camera.")
    x, y, _ = blobs[0]["pointTorso"]
    return np.array([x, y, blobs[0]["topZTorso"]])


def _grip(robot, arm, p):
    """The first grip that reaches p and the point LIFT above it, or None."""
    for q in GRIPS:
        if all(
            robot.check_reach(arm, (p + [0, 0, dz]).tolist(), q)["reachable"]
            for dz in (0, LIFT)
        ):
            return q
    return None


def _move(robot, arm, p, q):
    r = robot.move_tip(arm, list(p), q)
    if not r.ok:
        raise RuntimeError(
            f"The {arm} arm could not reach {np.round(p, 3).tolist()}: {r.status}."
        )


def _pick(robot, arm, p, q):
    robot.set_gripper(arm, 1.0)
    _move(robot, arm, p + [0, 0, LIFT], q)
    _move(robot, arm, p, q)
    robot.set_gripper(arm, 0.0)
    _move(robot, arm, p + [0, 0, LIFT], q)


def _drop(robot, arm, p, q):
    _move(robot, arm, p + [0, 0, LIFT], q)
    _move(robot, arm, p, q)
    robot.set_gripper(arm, 1.0)
    _move(robot, arm, p + [0, 0, LIFT], q)


def run(robot, item="red", target="yellow"):
    src = _find(robot, item)
    dst = _find(robot, target)
    grasp = src + [0, 0, -0.02]  # 2 cm below the item's top
    drop = dst + [0, 0, 0.07]  # the item hangs below the tip and drops onto the target
    for arm in ("left", "right"):
        q_pick, q_drop = _grip(robot, arm, grasp), _grip(robot, arm, drop)
        if q_pick is not None and q_drop is not None:
            _pick(robot, arm, grasp, q_pick)
            _drop(robot, arm, drop, q_drop)
            robot.rest()
            return {
                "arms": [arm],
                "picked": src.round(3).tolist(),
                "placed_on": dst.round(3).tolist(),
            }
    # Pass it over: set it down between the arms, then take it with the other arm.
    first = "left" if src[1] >= 0 else "right"
    second = "right" if first == "left" else "left"
    middle = np.array([src[0], 0.0, grasp[2] + 0.01])
    steps = [(first, grasp), (first, middle), (second, middle), (second, drop)]
    grips = [_grip(robot, a, p) for a, p in steps]
    if any(g is None for g in grips):
        raise RuntimeError(
            "Neither arm alone, nor a pass through the middle, reaches both items."
        )
    _pick(robot, first, grasp, grips[0])
    _drop(robot, first, middle, grips[1])
    robot.rest()
    _pick(robot, second, middle + [0, 0, -0.01], grips[2])
    _drop(robot, second, drop, grips[3])
    robot.rest()
    return {
        "arms": [first, second],
        "picked": src.round(3).tolist(),
        "placed_on": dst.round(3).tolist(),
    }
