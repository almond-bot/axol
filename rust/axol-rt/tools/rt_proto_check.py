"""Live protocol checks against the built axol-rt binary — no CAN needed.

Verifies the Unix-socket handshake and the two failure semantics that must
never regress: a clean client disconnect exits 0, and a version-skewed
target (wrong tuple size) kills the core loudly instead of misparsing or
leaving an energized orphan.

    cargo build --release && uv run python tools/rt_proto_check.py
"""

import asyncio
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from almond_axol.robot.motor_correction import (  # noqa: E402
    MotorCorrection,
    MotorIdentity,
)
from almond_axol.rt.link import CONFIG_PROTO  # noqa: E402

_row = (0.5 + 0.25j, 1 - 2j)
MESSAGE = MotorCorrection(
    motor=MotorIdentity(1, 1),
    cycles_per_turn=196.1,
    delay_s=0.0055,
    speeds_deg=(25.0, 50.0),
    loads_nm=(0.0, 20.0),
    push=(((_row, _row),) * 2,) * 2,
    reading_start=-1.0,
    reading_step=0.1,
    reading_error=(0.0, 0.001, 0.0),
).message(0, 1, 0.3)

BIN = os.environ.get(
    "AXOL_RT_BIN",
    os.path.join(os.path.dirname(__file__), "..", "target", "release", "axol-rt"),
)


async def session(name, actions):
    sock = f"/tmp/axol-rt-test-{os.getpid()}-{name}.sock"
    proc = subprocess.Popen(
        [BIN, "serve", "--socket", sock],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    r = w = None
    for _ in range(100):
        try:
            r, w = await asyncio.open_unix_connection(sock)
            break
        except (ConnectionRefusedError, FileNotFoundError):
            await asyncio.sleep(0.02)
    assert w is not None, "could not connect"

    def send(payload):
        w.write(struct.pack("<I", len(payload)) + payload)

    async def recv():
        # Skip log/warning lines (e.g. the mlockall warning on a host without
        # CAP_IPC_LOCK) — the checks are about state messages.
        while True:
            (size,) = struct.unpack("<I", await r.readexactly(4))
            p = await r.readexactly(size)
            if p[:1] not in (b"L", b"W"):
                return p[:1], p[1:].decode()

    result = await actions(send, recv, w)
    w.close()
    try:
        await w.wait_closed()
    except (BrokenPipeError, ConnectionResetError):
        pass
    out, _ = await asyncio.to_thread(proc.communicate, None, 5)
    return proc.returncode, out.decode(), result


# One joint per wire token, in the current `joint` line layout (see the
# `parse_config` tests in serve.rs): the package's CONFIG_PROTO must be the
# binary's, or the clean check fails with the core's version-skew message.
joint_line = (
    b"joint 0 can_alm_axol_l shoulder_1 1 250 3.5 9.4 33.0 0.6 250 0.15 0.02"
    b" 0 0 0 0 60 a4 0 0.3 0.1 0.1 0 20\n"
    b"joint 0 can_alm_axol_l elbow 4 130 5.0 9.4 33.0 0.6 250 0.15 0.02"
    b" 0 0 0 0 60 mit 0 0.3 0.1 0.1 0 20 0 0 0 0 5\n"  # ... tau_cap 5 Nm
    b"joint 0 can_alm_axol_l wrist_2 6 130 3.5 9.4 33.0 0 0 0 0"
    b" 0 0 0 0 60 pv 0 0.3 0.1 0.1 0 20\n"
)
# A mixed bus (a4 + mit + pv): the core runs it at 480 Hz with the impedance
# joint on alternate ticks; 400 would be refused (impedance is 240 Hz only).
cfg = b"C" + f"proto {CONFIG_PROTO}\n".encode() + b"loop_hz 480\n" + joint_line


async def clean(send, recv, w):
    send(cfg)
    tag, body = await recv()
    assert (tag, body) == (b"S", "config-ok"), (tag, body)
    return "config-ok received"


async def corrections(send, recv, w):
    # Before arm the core takes a motor correction, and refuses a bad one.
    send(cfg)
    await recv()
    send(b"M" + MESSAGE.encode())
    good = await recv()
    assert good == (b"S", "corrections-ok"), good
    send(b"Mmotor 0 1\npush nonsense\n")
    tag, body = await recv()
    assert body.startswith("fault:"), (tag, body)
    return "motor correction accepted, a bad one refused"


async def stale_client(send, recv, w):
    # A config from a package that predates the `proto` line (list-order
    # slots): the core must refuse it and exit rather than arm a layout it
    # would misinterpret.
    send(b"C" + b"loop_hz 240\n" + joint_line)
    await asyncio.sleep(0.5)
    return "sent proto-less config"


async def skewed(send, recv, w):
    send(cfg)
    await recv()
    # A previous-generation 9-field target against the 10-field core.
    send(struct.pack("<cBI", b"T", 0, 1) + struct.pack("<9d", *([0.0] * 9)) * 8)
    await asyncio.sleep(0.5)
    return "sent skewed target"


def check_feedback_parse():
    """Cross-language layout check for `F` telemetry packets.

    Builds the exact byte stream `build_feedback` in serve.rs produces (see
    its `feedback_packet_layout` unit test) and asserts `RtLink._parse_feedback`
    recovers the values, including the age -> timestamp reconstruction.
    """
    import time

    from almond_axol.rt.link import RtLink

    slots_in = {0: (1.5, -0.25, 3.0, 1200), 7: (0.5, 0.0, 0.1, 0)}
    payload = b"F" + bytes([1, 0b1000_0001])
    for i in range(8):
        pos, vel, tau, age = slots_in.get(i, (0.0, 0.0, 0.0, 0))
        payload += struct.pack("<3dI", pos, vel, tau, age)
    # Applied trailer: valid, seq, age_us of the newest target sent.
    payload += struct.pack("<BII", 1, 0xDEADBEEF, 700)
    # The packet's CLOCK_MONOTONIC build time: built now, read at once.
    before = time.time() - 50e-6  # the two clocks are read apart
    payload += struct.pack("<d", time.monotonic())

    side, slots = RtLink._parse_feedback(payload)
    applied = RtLink._parse_applied(payload)
    after = time.time()
    assert applied is not None and applied[0] == 0xDEADBEEF, applied
    assert before - 700e-6 <= applied[1] <= after - 700e-6, applied
    assert side == 1, side
    assert set(slots) == {0, 7}, slots
    assert slots[0][:3] == (1.5, -0.25, 3.0), slots[0]
    assert slots[7][:3] == (0.5, 0.0, 0.1), slots[7]
    assert before - 1200e-6 <= slots[0][3] <= after - 1200e-6, slots[0]
    assert before <= slots[7][3] <= after, slots[7]
    print("feedback parse:   layout + timestamp reconstruction OK")


check_feedback_parse()

rc, out, msg = asyncio.run(session("clean", clean))
print(f"clean disconnect: rc={rc} ({msg})")
assert rc == 0, out

rc, out, msg = asyncio.run(session("corrections", corrections))
print(f"corrections:      rc={rc} ({msg})")

rc, out, msg = asyncio.run(session("skewed", skewed))
print(f"skewed target:    rc={rc} ({msg})")
print("core output:", out.strip().splitlines()[-1] if out.strip() else "(none)")
assert rc != 0, "core must exit nonzero on protocol error"

rc, out, msg = asyncio.run(session("stale", stale_client))
print(f"stale client:     rc={rc} ({msg})")
print("core output:", out.strip().splitlines()[-1] if out.strip() else "(none)")
assert rc != 0, "core must exit nonzero on a proto-less config"
assert "proto" in out, out
print("protocol-level checks OK")
