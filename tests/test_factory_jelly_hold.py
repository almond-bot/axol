"""Factory calibration holds Jelly's wheels in place while the arms sweep."""

from __future__ import annotations

import argparse
import asyncio
import unittest
from unittest import mock

from almond_axol.cli.tune import factory


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        hub_serial="HUB",
        velocities=[1.0],
        profile="slow",
        arms="both",
        left_channel="can_l",
        right_channel="can_r",
        mass=[],
        com=[],
        keep_gravity=False,
    )


class FactoryJellyHoldTest(unittest.TestCase):
    def _run(self, *, cfg: object | None, jelly: mock.MagicMock | None) -> list[str]:
        order: list[str] = []

        async def calibrate_arm(channel, *args, **kwargs) -> None:
            order.append(channel)

        if jelly is not None:
            jelly.enable.side_effect = lambda: order.append("enable")
            jelly.disable.side_effect = lambda: order.append("disable")
        with (
            mock.patch.object(factory, "wheels_config", return_value=cfg),
            mock.patch("almond_axol.robot.jelly.Jelly", return_value=jelly),
            mock.patch.object(factory, "_calibrate_arm", side_effect=calibrate_arm),
            mock.patch.object(factory, "settings_link_overrides", return_value={}),
            mock.patch.object(factory, "_warn_stock_gravity"),
            mock.patch.object(factory, "supabase_credentials", return_value=None),
        ):
            asyncio.run(factory._run(_args()))
        return order

    @staticmethod
    def _jelly(*, fails: bool = False) -> mock.MagicMock:
        jelly = mock.MagicMock()
        jelly.enable = mock.AsyncMock()
        jelly.disable = mock.AsyncMock()
        if fails:
            jelly.enable.side_effect = RuntimeError("no bus")
        return jelly

    def test_no_jelly_runs_both_arms(self) -> None:
        self.assertEqual(self._run(cfg=None, jelly=None), ["can_l", "can_r"])

    def test_wheels_held_around_both_arms(self) -> None:
        order = self._run(cfg=object(), jelly=self._jelly())
        self.assertEqual(order, ["enable", "can_l", "can_r", "disable"])

    def test_wheels_that_dont_start_stop_before_the_arms_move(self) -> None:
        jelly = self._jelly(fails=True)
        with (
            mock.patch.object(factory, "wheels_config", return_value=object()),
            mock.patch("almond_axol.robot.jelly.Jelly", return_value=jelly),
            mock.patch.object(factory, "_calibrate_arm") as calibrate_arm,
            mock.patch.object(factory, "settings_link_overrides", return_value={}),
            mock.patch.object(factory, "_warn_stock_gravity"),
            mock.patch.object(factory, "supabase_credentials", return_value=None),
        ):
            with self.assertRaises(SystemExit) as ctx:
                asyncio.run(factory._run(_args()))
        calibrate_arm.assert_not_called()
        self.assertIn("Nothing moved", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
