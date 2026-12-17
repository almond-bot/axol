import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from almond_axol.rt import link
from almond_axol.utils import affinity


class _FakeProc:
    returncode = None

    def poll(self):
        return None


async def _start_and_capture_env(cpu_count: int) -> dict[str, str]:
    """Run ``RtLink.start`` against a fake core and return the env it spawned with."""
    reader = MagicMock()
    # The reader task exits cleanly on a closed stream.
    reader.readexactly = AsyncMock(side_effect=asyncio.IncompleteReadError(b"", 4))
    writer = MagicMock()
    popen = MagicMock(return_value=_FakeProc())
    with (
        patch.object(affinity.os, "cpu_count", return_value=cpu_count),
        patch.object(link, "find_binary", return_value="/fake/axol-rt"),
        patch.object(link.subprocess, "Popen", popen),
        patch.object(
            link.asyncio,
            "open_unix_connection",
            AsyncMock(return_value=(reader, writer)),
        ),
    ):
        rt = link.RtLink()
        await rt.start()
        assert rt._reader_task is not None
        await rt._reader_task
    return popen.call_args.kwargs["env"]


class RtLinkSchedulingEnvTest(unittest.TestCase):
    """The core is pinned and given SCHED_FIFO on every partitioned host."""

    def _env(self, cpu_count: int) -> dict[str, str]:
        return asyncio.run(_start_and_capture_env(cpu_count))

    def test_pi5_gets_pinned_can_cores_and_fifo(self) -> None:
        # Before the Pi layout, a 4-core host shared CAN with Python control
        # and none of these were set: the bus loops ran as CFS threads and
        # the ROM soak went limp on a 43.8 ms overrun.
        env = self._env(4)
        self.assertEqual(env["AXOL_RT_CPU_LEFT"], "2")
        self.assertEqual(env["AXOL_RT_CPU_RIGHT"], "3")
        self.assertEqual(env["AXOL_RT_FIFO_PRIORITY"], "20")
        self.assertEqual(env["AXOL_RT_BACKGROUND_CPUS"], "0")

    def test_jetson_layout_unchanged(self) -> None:
        env = self._env(8)
        self.assertEqual(env["AXOL_RT_CPU_LEFT"], "6")
        self.assertEqual(env["AXOL_RT_CPU_RIGHT"], "7")
        self.assertEqual(env["AXOL_RT_FIFO_PRIORITY"], "20")
        self.assertEqual(env["AXOL_RT_BACKGROUND_CPUS"], "0,1")

    def test_agx_orin_64gb_layout(self) -> None:
        env = self._env(12)
        self.assertEqual(env["AXOL_RT_CPU_LEFT"], "10")
        self.assertEqual(env["AXOL_RT_CPU_RIGHT"], "11")
        self.assertEqual(env["AXOL_RT_FIFO_PRIORITY"], "20")
        self.assertEqual(env["AXOL_RT_BACKGROUND_CPUS"], "8,9")

    def test_thor_t5000_layout(self) -> None:
        env = self._env(14)
        self.assertEqual(env["AXOL_RT_CPU_LEFT"], "12")
        self.assertEqual(env["AXOL_RT_CPU_RIGHT"], "13")
        self.assertEqual(env["AXOL_RT_FIFO_PRIORITY"], "20")
        self.assertEqual(env["AXOL_RT_BACKGROUND_CPUS"], "10,11")

    def test_unpartitioned_host_requests_nothing(self) -> None:
        env = self._env(2)
        for key in (
            "AXOL_RT_CPU_LEFT",
            "AXOL_RT_CPU_RIGHT",
            "AXOL_RT_FIFO_PRIORITY",
            "AXOL_RT_BACKGROUND_CPUS",
        ):
            self.assertNotIn(key, env)


class _ExitedProc:
    """A core that has already exited (the proto-refusal path)."""

    returncode = 1

    def poll(self):
        return 1


class RtLinkConfigureTest(unittest.IsolatedAsyncioTestCase):
    """Package/binary protocol skew fails at configure time, and says so.

    Before the ``proto`` line existed, a package that slotted joints by motor
    id armed against a core that slotted them by list order, and the core
    then rejected every target on its max-step gate: the arms enabled and
    held, and nothing moved. Now the core refuses the config and exits; the
    link has to turn that exit into a message naming the binary and the fix.
    """

    def _link(self, proc) -> link.RtLink:
        rt = link.RtLink(binary="/opt/axol-rt")
        rt._proc = proc
        rt._writer = MagicMock()
        rt._writer.is_closing.return_value = False
        return rt

    def test_config_header_declares_the_protocol(self) -> None:
        self.assertEqual(link.config_header(), [f"proto {link.CONFIG_PROTO}"])
        # 2: slot-by-motor-id; 3/4: stiction fields; 5: dither fields; 6: wire
        # mode token; 7: Stribeck fields; 8: load-proportional friction fl;
        # 9: the Stribeck velocity pole on every joint line; 10: the pv wire
        # token; 11: impedance joints at 240 Hz only (480 = alternate ticks);
        # 12: the optional trailing 0xA4 cap_track field on joint lines;
        # 13: cap_track > 0 (the planner) puts a joint on the half-rate lane;
        # 14: the optional trailing 0xA4 target lead (ms); 15: impedance_hz
        # and the optional 0x73 feedforward scale; 16: the optional per-joint
        # impedance_hz; 17: the optional trailing spring-torque cap and the
        # 10-field target slot (per-command cap); 18: no layout change — the
        # core must stop on the hub's no-ACK report (hub firmware 2.01).
        # 22: the applied trailer on F telemetry (target seq + send age).
        # Bump both sides together (rust/axol-rt/src/serve.rs CONFIG_PROTO).
        self.assertEqual(link.CONFIG_PROTO, 22)

    async def test_configure_names_a_stale_binary_when_the_core_exits(self) -> None:
        rt = self._link(_ExitedProc())
        started = asyncio.get_running_loop().time()
        with self.assertRaises(link.RtLinkError) as ctx:
            await rt.configure(f"proto {link.CONFIG_PROTO}\nloop_hz 240\n")
        message = str(ctx.exception)
        self.assertIn("/opt/axol-rt", message)
        self.assertIn(f"proto {link.CONFIG_PROTO}", message)
        self.assertIn("axol rt.install", message)
        # The exit is noticed in well under the 5 s ack timeout.
        self.assertLess(asyncio.get_running_loop().time() - started, 2.0)
        sent = rt._writer.write.call_args.args[0]
        self.assertTrue(
            sent.endswith(f"Cproto {link.CONFIG_PROTO}\nloop_hz 240\n".encode())
        )

    async def test_configure_keeps_a_generic_error_while_the_core_runs(self) -> None:
        # A core that is alive but silent is a different failure (not skew):
        # the plain timeout message stands. Short timeout via a patched wait.
        rt = self._link(_FakeProc())
        with patch.object(
            rt, "_await_state", side_effect=link.RtLinkError("timed out")
        ):
            with self.assertRaises(link.RtLinkError) as ctx:
                await rt.configure(f"proto {link.CONFIG_PROTO}\n")
        self.assertEqual(str(ctx.exception), "timed out")

    async def test_await_state_still_takes_an_ack_sent_just_before_exit(self) -> None:
        # A disarm ack can land after the core has already exited; the exit
        # check must not pre-empt a state that is (or is about to be) queued.
        rt = self._link(_ExitedProc())

        async def late_ack() -> None:
            await asyncio.sleep(0.05)
            rt._states.put_nowait("disarmed")

        asyncio.ensure_future(late_ack())
        await rt._await_state("disarmed", 5.0, tolerate_fault=True)


if __name__ == "__main__":
    unittest.main()


class RtLinkThreadSafeSendTest(unittest.IsolatedAsyncioTestCase):
    """Targets may come from Joint Tracker's thread as well as the event loop.

    Every message goes straight to the socket under one lock, so messages from
    several threads arrive whole and in one piece each.
    """

    async def asyncSetUp(self) -> None:
        import socket

        self.peer, ours = socket.socketpair()
        self.addCleanup(self.peer.close)
        _reader, writer = await asyncio.open_connection(sock=ours)
        self.addCleanup(writer.close)
        self.rt = link.RtLink(binary="/opt/axol-rt")
        self.rt._writer = writer
        self.rt._write_fd = writer.get_extra_info("socket").fileno()

    def _frames(self, data: bytes) -> list[bytes]:
        import struct

        frames, at = [], 0
        while at < len(data):
            (size,) = struct.unpack_from("<I", data, at)
            frames.append(data[at + 4 : at + 4 + size])
            at += 4 + size
        self.assertEqual(at, len(data))  # no partial message
        return frames

    async def test_messages_from_threads_and_the_loop_arrive_whole(self) -> None:
        import struct
        import threading

        cmds = [(float(i),) * link.RT_TARGET_FIELDS for i in range(8)]
        per_sender = 300

        def send_many(side: int) -> None:
            for seq in range(per_sender):
                self.rt.send_target(side, seq, cmds)

        threads = [threading.Thread(target=send_many, args=(s,)) for s in (0, 1)]
        received = bytearray()

        def drain() -> None:
            self.peer.settimeout(2.0)
            expected = 3 * per_sender
            while len(self._frames_quiet(received)) < expected:
                received.extend(self.peer.recv(65536))

        reader = threading.Thread(target=drain)
        reader.start()
        for thread in threads:
            thread.start()
        for seq in range(per_sender):  # the loop sends too, meanwhile
            self.rt.send_target(1, 10_000 + seq, cmds)
            if seq % 50 == 0:
                await asyncio.sleep(0)
        for thread in threads:
            await asyncio.to_thread(thread.join, 5.0)
        await asyncio.to_thread(reader.join, 5.0)
        frames = self._frames(bytes(received))
        self.assertEqual(len(frames), 3 * per_sender)
        size = len(frames[0])
        for frame in frames:
            self.assertEqual(len(frame), size)
            kind, _side, _seq = struct.unpack_from("<cBI", frame)
            self.assertEqual(kind, b"T")

    def _frames_quiet(self, data: bytes) -> list[int]:
        """Complete frames in `data` so far (their sizes)."""
        import struct

        sizes, at = [], 0
        while at + 4 <= len(data):
            (size,) = struct.unpack_from("<I", data, at)
            if at + 4 + size > len(data):
                break
            sizes.append(size)
            at += 4 + size
        return sizes

    async def test_a_core_that_stops_reading_breaks_the_link(self) -> None:
        cmds = [(0.0,) * link.RT_TARGET_FIELDS for _ in range(8)]
        with patch.object(link, "_WRITE_TIMEOUT_S", 0.05):
            with self.assertRaises(link.RtLinkError):
                for seq in range(1_000_000):  # nobody reads the peer end
                    self.rt.send_target(0, seq, cmds)
            with self.assertRaisesRegex(link.RtLinkError, "broken"):
                self.rt.send_target(0, 0, cmds)
