# -*- coding: utf-8 -*-
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.core.config import penalty_for_total  # noqa: E402
from ti_planner.optimization.saturation import detect_saturation, fit_exp_saturation  # noqa: E402


class TestSaturation(unittest.TestCase):
    def test_detect_exponential_plateau(self):
        # y = 2.0 * (1 - exp(-S/3))
        curve = []
        for S in [2, 4, 6, 8, 10, 12, 16]:
            y = 2.0 * (1 - math.exp(-S / 3.0))
            curve.append({"total_mA": S, "score": y})
        res = detect_saturation(curve, metric="score", ratio=0.95, early_stop_ratio=0.95)
        self.assertAlmostEqual(res["saturation_value"], 2.0, delta=0.15)
        self.assertAlmostEqual(res["early_stop_target"], 0.95 * res["saturation_value"], places=6)
        self.assertLessEqual(res["saturation_current_mA"], 16)
        self.assertGreaterEqual(res["saturation_current_mA"], 4)
        self.assertEqual(res["fit"]["model"], "exp_saturation")

    def test_fallback_short_curve(self):
        fit = fit_exp_saturation([(2, 0.5), (4, 0.8)])
        self.assertEqual(fit["model"], "fallback_max")
        self.assertAlmostEqual(fit["saturation_value"], 0.8)

    def test_penalty_schedule(self):
        eps4, lam4 = penalty_for_total(4.0)
        self.assertAlmostEqual(eps4, 0.1)
        self.assertAlmostEqual(lam4, 100.0)
        eps8, lam8 = penalty_for_total(8.0)
        self.assertAlmostEqual(eps8, 0.3)
        self.assertAlmostEqual(lam8, 30.0)
        eps6, lam6 = penalty_for_total(6.0)
        self.assertAlmostEqual(eps6, 0.2)
        self.assertAlmostEqual(lam6, 65.0)
        eps12, lam12 = penalty_for_total(12.0)
        self.assertAlmostEqual(eps12, 0.3)
        self.assertAlmostEqual(lam12, 30.0)


if __name__ == "__main__":
    unittest.main()
