"""
The Axol Brain: the board that shows the robot's state on an LED strip.

The board sits at the end of the head's CAN bus (``can_alm_axol_h``). The host
sends it a *state* and the board runs the animation. The firmware README
(``hardware:circuits/designs/axol_brain/firmware/README.md``) is the spec:

- Commands go to **0x480** (byte 0 = opcode), status comes back on **0x481**,
  settings on **0x482**. Firmware updates use 0x480 / 0x483 / 0x484 (see
  :mod:`almond_axol.robot.brain_firmware`). All are clear of the head motors.
- The board only ever replies, so it is silent until something talks to it.
- A state has to be repeated: after 2 s without one the board shows "no host".

The E-Stop cuts the board's power, so a dark strip says nothing about whether
the robot is safe to approach, and a board that doesn't answer is normal.
"""

from __future__ import annotations

import asyncio
import struct
import time
from dataclasses import dataclass
from enum import IntEnum

from ..constants import CAN_HEAD
from ..motor.bus import CanBus

_ID_CMD = 0x480
_ID_STATUS = 0x481
_ID_CONFIG = 0x482

_OP_SET_STATE = 0x01
_OP_SET_COLOR = 0x02
_OP_GET_STATUS = 0x04
_OP_SET_CONFIG = 0x06
_OP_GET_CONFIG = 0x07

MAX_LEDS = 300
STRIP_TYPES = ("rgb", "rgbw")
# How often to repeat a state; the board gives up on the host after 2 s.
REPEAT_S = 0.5

_FAULT_LED_RAIL = 0x01
_FAULT_NO_24V = 0x02
_CONFIG_ERRORS = {
    1: "it refused the values",
    2: "it is updating its firmware",
    3: "it could not save them",
}


class BrainError(Exception):
    """The board didn't do what was asked. The text is for the operator."""


class Light(IntEnum):
    """What the strip shows. The host may set the first five."""

    IDLE = 1
    RUNNING = 2
    RECORDING = 3
    SAVING = 4
    ERROR = 5
    BOOTING = 0x10
    NO_HOST = 0x11
    UPDATING = 0x12
    SOLID = 0x20


HOST_LIGHTS = (
    Light.IDLE,
    Light.RUNNING,
    Light.RECORDING,
    Light.SAVING,
    Light.ERROR,
)


@dataclass(frozen=True)
class BrainStatus:
    """One decoded status frame (``0x481``)."""

    light: int  # a Light, or a code newer than this host
    led_rail_ok: bool  # the strip's 5 V is good
    supply_ok: bool  # the board has 24 V, not only USB
    firmware_version: str
    brightness: int
    supply_volts: float
    strip_amps: float  # estimated by the board, not measured


@dataclass(frozen=True)
class BrainConfig:
    """The strip settings saved on the board (``0x482``)."""

    leds: int
    strip: str  # one of STRIP_TYPES
    brightness: int
    saved: bool  # False: factory defaults


def decode_status(data: bytes) -> BrainStatus:
    """Decode one status frame (8 bytes)."""
    light, faults, fw, brightness, mv, ma = struct.unpack("<BBBBHH", data[:8])
    return BrainStatus(
        light=light,
        led_rail_ok=not faults & _FAULT_LED_RAIL,
        supply_ok=not faults & _FAULT_NO_24V,
        firmware_version=f"{fw >> 4}.{fw & 15}",
        brightness=brightness,
        supply_volts=mv / 1000,
        strip_amps=ma / 1000,
    )


def light_name(code: int) -> str:
    """``code`` in words, whether or not this host knows it."""
    try:
        return Light(code).name.lower().replace("_", " ")
    except ValueError:
        return f"state {code:#04x}"


class Brain:
    """Driver for the Axol Brain::

        async with Brain() as brain:
            await brain.set_light(Light.RUNNING)   # repeat every REPEAT_S
            print(await brain.request_status())

    It never commands a motor, and shares the bus with whatever drives the
    head. While ``axol serve`` runs, the server sets the light too; it leaves
    the strip alone for a moment after any other process does.
    """

    def __init__(self, channel: str = CAN_HEAD) -> None:
        self._channel = channel
        self._bus: CanBus | None = None
        self._status: BrainStatus | None = None
        self._status_at: float | None = None
        self._status_seq = 0
        self._config: bytes | None = None
        self._other_host_at: float | None = None
        self._frame = asyncio.Event()

    @property
    def channel(self) -> str:
        """The SocketCAN interface this driver talks to."""
        return self._channel

    @property
    def running(self) -> bool:
        """True while the bus is open and usable."""
        return self._bus is not None and self._bus.is_open

    @property
    def status(self) -> BrainStatus | None:
        """The latest status frame, or None before the board first answers."""
        return self._status

    @property
    def status_age(self) -> float | None:
        """Seconds since the latest status frame, or None before any."""
        return None if self._status_at is None else time.monotonic() - self._status_at

    @property
    def other_host_age(self) -> float | None:
        """Seconds since another process set the light, or None if none has."""
        if self._other_host_at is None:
            return None
        return time.monotonic() - self._other_host_at

    async def start(
        self, *, bring_up: bool = True, listen_lightly: bool = False
    ) -> None:
        """Open the bus. ``bring_up`` brings the interface up if it is down.

        ``listen_lightly`` is for a driver that stays open beside a moving
        head: the proxy then passes on each of the motors' IDs at 30 Hz at
        most, not every frame.
        """
        if bring_up:
            from ..cli.can.setup import bring_up_interfaces, iface_up

            if not iface_up(self._channel):
                bring_up_interfaces([self._channel])
        # Never commands a motor, so a stall is the head's to report. Quiet:
        # with the E-Stop pressed there is nobody on this bus.
        bus = CanBus(self._channel, publishes_stall=False, quiet=True)
        bus._add_listener(self._on_message)
        try:
            await bus.start()
            if listen_lightly:
                bus.enable_observer_mode()
        except BaseException:
            await bus.close()
            raise
        self._bus = bus

    async def close(self) -> None:
        """Close the bus. The board shows "no host" 2 s later."""
        bus, self._bus = self._bus, None
        if bus is not None:
            await bus.close()

    async def __aenter__(self) -> Brain:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def set_light(self, light: Light) -> None:
        """Show one of :data:`HOST_LIGHTS`. Doesn't wait for the board."""
        if light not in HOST_LIGHTS:
            raise ValueError(f"the board sets {light_name(light)} by itself")
        await self._send(_OP_SET_STATE, bytes([light]))

    async def set_color(self, r: int, g: int, b: int, w: int = 0) -> None:
        """Show one color (0-255 each). Doesn't wait for the board."""
        await self._send(_OP_SET_COLOR, bytes([r, g, b, w]))

    async def request_status(self, timeout: float = 1.0) -> BrainStatus:
        """A status frame received after this call."""
        seq = self._status_seq
        await self._ask(_OP_GET_STATUS, b"", lambda: self._status_seq > seq, timeout)
        assert self._status is not None
        return self._status

    async def read_config(self, timeout: float = 1.0) -> BrainConfig:
        """The strip settings on the board."""
        return await self._configure(_OP_GET_CONFIG, b"", timeout)

    async def write_config(
        self,
        *,
        leds: int | None = None,
        strip: str | None = None,
        brightness: int | None = None,
        timeout: float = 3.0,
    ) -> BrainConfig:
        """Change the settings that are given and save them on the board."""
        if leds is not None and not 1 <= leds <= MAX_LEDS:
            raise ValueError(f"leds must be 1 to {MAX_LEDS}")
        if brightness is not None and not 1 <= brightness <= 255:
            raise ValueError("brightness must be 1 to 255")
        kind = 0xFF if strip is None else STRIP_TYPES.index(strip)
        payload = struct.pack("<HBB", leds or 0, kind, brightness or 0)
        return await self._configure(_OP_SET_CONFIG, payload, timeout)

    async def _configure(self, op: int, payload: bytes, timeout: float) -> BrainConfig:
        self._config = None
        # Sent once: a save takes the board up to a second.
        await self._ask(op, payload, lambda: self._config is not None, timeout, False)
        assert self._config is not None
        result, leds, kind, brightness, saved = struct.unpack(
            "<BHBBB", self._config[:6]
        )
        if result:
            why = _CONFIG_ERRORS.get(result, f"error {result}")
            raise BrainError(f"The Axol Brain didn't take the settings: {why}.")
        strip = STRIP_TYPES[kind] if kind < len(STRIP_TYPES) else f"type {kind}"
        return BrainConfig(leds, strip, brightness, bool(saved))

    async def _ask(  # noqa: ANN001
        self, op: int, payload: bytes, done, timeout: float, resend: bool = True
    ) -> None:
        deadline = time.monotonic() + timeout
        await self._send(op, payload)
        while not done():
            left = deadline - time.monotonic()
            if left <= 0:
                raise BrainError(
                    f"The Axol Brain is not answering on {self._channel}. Check "
                    "that the robot has power and the E-Stop is released."
                )
            self._frame.clear()
            try:
                await asyncio.wait_for(self._frame.wait(), min(left, 0.2))
            except TimeoutError:
                if resend:
                    await self._send(op, payload)

    async def _send(self, op: int, payload: bytes = b"") -> None:
        if self._bus is None:
            raise BrainError("The Axol Brain driver is not started.")
        await self._bus._send(_ID_CMD, bytes([op]) + payload)

    def _on_message(self, msg) -> None:  # noqa: ANN001 - can.Message, typed lazily
        if msg.arbitration_id == _ID_STATUS and len(msg.data) >= 8:
            self._status = decode_status(bytes(msg.data))
            self._status_at = time.monotonic()
            self._status_seq += 1
            self._frame.set()
        elif msg.arbitration_id == _ID_CONFIG and len(msg.data) >= 6:
            self._config = bytes(msg.data)
            self._frame.set()
        elif (
            msg.arbitration_id == _ID_CMD
            and len(msg.data) >= 1
            and msg.data[0] in (_OP_SET_STATE, _OP_SET_COLOR)
        ):
            # Another process's frame: our own don't come back to us.
            self._other_host_at = time.monotonic()
