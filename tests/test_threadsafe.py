"""run_coroutine_threadsafe never starts a coroutine whose future was cancelled."""

from __future__ import annotations

import asyncio
import threading
import unittest

from almond_axol.utils.threadsafe import run_coroutine_threadsafe


class RunCoroutineThreadsafeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)
        self.loop.close()

    def test_returns_the_result(self) -> None:
        async def answer() -> int:
            await asyncio.sleep(0)
            return 42

        self.assertEqual(run_coroutine_threadsafe(answer(), self.loop).result(2), 42)

    def test_cancelled_before_the_loop_starts_it_never_runs(self) -> None:
        started = threading.Event()
        release = threading.Event()
        ran: list[bool] = []

        def block_loop() -> None:
            started.set()
            release.wait(timeout=2)

        async def command() -> None:
            ran.append(True)

        self.loop.call_soon_threadsafe(block_loop)
        self.assertTrue(started.wait(timeout=1))
        future = run_coroutine_threadsafe(command(), self.loop)
        self.assertTrue(future.cancel())
        release.set()
        run_coroutine_threadsafe(asyncio.sleep(0.01), self.loop).result(2)
        self.assertEqual(ran, [])
        self.assertTrue(future.cancelled())

    def test_cancelled_while_running_is_cancelled(self) -> None:
        entered = threading.Event()

        async def wait_forever() -> None:
            entered.set()
            await asyncio.Event().wait()

        future = run_coroutine_threadsafe(wait_forever(), self.loop)
        self.assertTrue(entered.wait(timeout=1))
        future.cancel()
        run_coroutine_threadsafe(asyncio.sleep(0.01), self.loop).result(2)
        self.assertTrue(future.cancelled())


if __name__ == "__main__":
    unittest.main()
