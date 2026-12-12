"""scripts/build_urdfs.py: reading a Jelly export's lift."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yourdfpy

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_urdfs.py"


def _build_urdfs():
    name = "build_urdfs"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up
        spec.loader.exec_module(module)
    return sys.modules[name]


# A two-stage lift as one Onshape export has it: zero is fully lowered, the
# first stage raises to -0.336 m, the second is unlimited, and a massless
# loop-closure link rides its own slider.
_EXPORT = """<robot name="almond_urdf">
    <link name="jelly_base" />
    <link name="jelly_stage_2_1" />
    <link name="jelly_stage_3" />
    <link name="jelly_stage_2__1__loop_closure" />
    <joint name="stage_1" type="prismatic">
        <origin xyz="0 0.047 0.24285" rpy="0 0 3.14159" />
        <parent link="jelly_base" />
        <child link="jelly_stage_2_1" />
        <axis xyz="0 0 -1" />
        <limit effort="1" velocity="1" lower="{lower}" upper="0" />
    </joint>
    <joint name="stage_2" type="prismatic">
        <origin xyz="0 0 0.009" rpy="0 0 0" />
        <parent link="jelly_stage_2_1" />
        <child link="jelly_stage_3" />
        <axis xyz="0 0 -1" />
        <limit effort="1" velocity="1" lower="-10000" upper="10000" />
    </joint>
    <joint name="slider_2_loop_closure" type="prismatic">
        <origin xyz="0 0.094 0.336" rpy="0 0 0" />
        <parent link="jelly_stage_3" />
        <child link="jelly_stage_2__1__loop_closure" />
        <axis xyz="0 0 1" />
        <limit effort="1" velocity="1" lower="-10000" upper="10000" />
    </joint>
</robot>
"""

_STAGES = ("stage_1", "stage_2")


class RaisedZeroTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def _export(self, lower: str = "-0.336") -> Path:
        path = Path(self.dir.name) / "almond_urdf.urdf"
        path.write_text(_EXPORT.format(lower=lower))
        return path

    def test_zero_moves_to_the_raised_end(self) -> None:
        path = self._export()
        source = yourdfpy.URDF.load(str(path), load_meshes=False)
        source.update_cfg({"stage_1": -0.336, "stage_2": -0.336})
        top = source.get_transform("jelly_stage_3", "jelly_base")

        export = _build_urdfs()._raised_zero(path, _STAGES)
        for name in _STAGES:
            limit = export.joint_map[name].limit
            self.assertEqual(limit.lower, 0.0)
            self.assertAlmostEqual(limit.upper, 0.336)
        export.update_cfg({n: 0.0 for n in export.actuated_joint_names})
        np.testing.assert_allclose(
            export.get_transform("jelly_stage_3", "jelly_base"), top, atol=1e-9
        )
        # Lowering is positive, along -z.
        export.update_cfg({"stage_1": 0.336, "stage_2": 0.336})
        lowered = export.get_transform("jelly_stage_3", "jelly_base")
        self.assertAlmostEqual(top[2, 3] - lowered[2, 3], 0.672)

    def test_the_loop_closure_helper_is_dropped(self) -> None:
        export = _build_urdfs()._raised_zero(self._export(), _STAGES)
        self.assertNotIn("jelly_stage_2__1__loop_closure", export.link_map)
        self.assertNotIn("slider_2_loop_closure", export.joint_map)

    def test_a_loop_closure_with_a_link_below_it_stays(self) -> None:
        # The parcel Jelly's export hangs its second lift post on one.
        path = self._export()
        path.write_text(
            path.read_text().replace(
                "</robot>",
                '<link name="jelly_stage_2" />'
                '<joint name="post" type="fixed">'
                '<parent link="jelly_stage_2__1__loop_closure" />'
                '<child link="jelly_stage_2" /></joint></robot>',
            )
        )
        export = _build_urdfs()._raised_zero(path, _STAGES)
        self.assertIn("jelly_stage_2__1__loop_closure", export.link_map)
        self.assertIn("jelly_stage_2", export.link_map)

    def test_an_export_zeroed_raised_is_unchanged(self) -> None:
        path = self._export(lower="0")
        # Upper 0 and lower 0 is no travel; give the stroke on the other side.
        path.write_text(
            path.read_text().replace('lower="0" upper="0"', 'lower="0" upper="0.336"')
        )
        source = yourdfpy.URDF.load(str(path), load_meshes=False)
        export = _build_urdfs()._raised_zero(path, _STAGES)
        for name in _STAGES:
            np.testing.assert_allclose(
                export.joint_map[name].origin, source.joint_map[name].origin
            )

    def test_the_lift_travel_is_the_official_stroke(self) -> None:
        travel, speed = _build_urdfs().JELLY_LIFT_SPEC
        self.assertAlmostEqual(travel, 0.672)
        self.assertAlmostEqual(speed, 0.04)


if __name__ == "__main__":
    unittest.main()
