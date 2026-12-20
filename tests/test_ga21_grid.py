# -*- coding: utf-8 -*-
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.optimization.ga import (  # noqa: E402
    ADAPTIVE_STEPS_MA, _pure_current_grid, ga21_grid, stage1_grid_currents,
)


class TestGa21Grid(unittest.TestCase):
    def test_ga21_4mA(self):
        g = ga21_grid(4.0)
        self.assertEqual(len(g), 21)
        self.assertAlmostEqual(float(g[0]), 1.0, places=9)
        self.assertAlmostEqual(float(g[-1]), 3.0, places=9)
        self.assertAlmostEqual(float(g[1] - g[0]), 0.1, places=9)
        self.assertAlmostEqual(float(g[10]), 2.0, places=9)
        self.assertEqual(len(stage1_grid_currents(4.0, "ga21")), 21)

    def test_ga21_8mA(self):
        g = ga21_grid(8.0)
        self.assertEqual(len(g), 21)
        self.assertAlmostEqual(float(g[0]), 2.0, places=9)
        self.assertAlmostEqual(float(g[-1]), 6.0, places=9)
        self.assertAlmostEqual(float(g[1] - g[0]), 0.2, places=9)
        self.assertAlmostEqual(float(g[10]), 4.0, places=9)

    def test_ga21_differs_from_legacy_half_grid(self):
        try:
            import torch  # noqa: F401
            import h5py  # noqa: F401
        except Exception:
            self.skipTest("torch/h5py unavailable")
        legacy = stage1_grid_currents(4.0, "legacy", legacy_step=0.05)
        ga = stage1_grid_currents(4.0, "ga21")
        self.assertEqual(len(legacy), 31)
        self.assertEqual(len(ga), 21)
        self.assertNotEqual(float(legacy[0]), float(ga[0]))

    def test_stage2_adaptive_step_point_counts(self):
        steps = list(ADAPTIVE_STEPS_MA)
        self.assertEqual(len(steps), 10)
        pts4 = [len(_pure_current_grid(4.0, h)) for h in steps]
        pts8 = [len(_pure_current_grid(8.0, h)) for h in steps]
        self.assertEqual(pts4, [16, 31, 61, 121, 151, 301, 601, 1201, 1501, 3001])
        self.assertEqual(pts8, [36, 71, 141, 281, 351, 701, 1401, 2801, 3501, 7001])
        with self.assertRaises(ValueError):
            _pure_current_grid(4.0, 0.4)

    def test_stage1_currents_meta_columns(self):
        from ti_planner.optimization.ga import STEP_CURVE_COLUMNS
        self.assertEqual(len(STEP_CURVE_COLUMNS), 17)
        for c in ("step_mA", "M_raw_e_roi", "M_running_max_e_roi", "relative_gain",
                  "argmax_montage_eid", "best_score", "stopped", "saturated"):
            self.assertIn(c, STEP_CURVE_COLUMNS)


if __name__ == "__main__":
    unittest.main()
