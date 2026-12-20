# -*- coding: utf-8 -*-
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.optimization.convergence import (  # noqa: E402
    DEFAULT_STEPS, analyze_generation_curve, analyze_step_curve,
    compatible_steps, detect_progress_saturation,
)
from ti_planner.core.io_utils import read_csv, write_csv  # noqa: E402
from ti_planner.core.trace import RunTrace  # noqa: E402


class TestConvergence(unittest.TestCase):
    def test_progress_saturation_exponential(self):
        pts = [(g, 1.0 * (1 - math.exp(-g / 4.0))) for g in range(1, 21)]
        res = detect_progress_saturation(pts, ratio=0.95, tol=0.002)
        self.assertAlmostEqual(res["saturation_value"], 1.0, delta=0.06)
        self.assertEqual(res["fit"]["model"], "exp_saturation")
        self.assertTrue(res["plateau_detected"])
        self.assertGreaterEqual(res["saturation_at"], 8)
        self.assertLessEqual(res["saturation_at"], 16)

    def test_generation_curve(self):
        rows = []
        for seed in range(4):
            for g in range(1, 21):
                base = 1.2 * (1 - math.exp(-g / 5.0))
                val = base + 0.01 * (seed - 1.5) * math.exp(-g / 3.0)
                rows.append({"seed_index": seed, "generation": g, "best_score": val})
        an = analyze_generation_curve(rows, ratio=0.95, tol=0.002)
        self.assertEqual(an["n_seeds"], 4)
        self.assertAlmostEqual(an["saturation_value"], 1.2, delta=0.08)
        self.assertGreaterEqual(an["saturation_generation"], 5)
        self.assertLessEqual(an["saturation_generation"], 19)
        self.assertEqual(len(an["curve_csv_rows"]), 20)

    def test_step_curve(self):
        steps = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
        rows = []
        for s in steps:
            # converges quickly once step <= 0.01
            val = 2.0 - 0.5 * min(1.0, s / 0.2) ** 0.3
            rows.append({"step_mA": s, "best_score": val})
        an = analyze_step_curve(rows, ratio=0.95, tol=0.0002)
        self.assertIn(an["saturation_step_mA"], steps)
        self.assertLessEqual(an["saturation_step_mA"], 0.1)
        self.assertGreaterEqual(an["saturation_value"], 1.48)
        self.assertEqual(an["steps_mA_coarse_to_fine"], steps)

    def test_compatible_steps(self):
        steps = compatible_steps(4.0, DEFAULT_STEPS)
        self.assertEqual(steps, DEFAULT_STEPS)
        self.assertEqual(compatible_steps(8.0, DEFAULT_STEPS), DEFAULT_STEPS)
        self.assertEqual(compatible_steps(4.0, [0.4, 0.1]), [0.1])


class TestTrace(unittest.TestCase):
    def test_trace_csv(self):
        tr = RunTrace(t0=100.0)
        tr.add("ga_initial", round=1, generation=1, score=0.5, score_seed_mean=0.4, elec4="1-2-3-4")
        tr.add("stage2_done", round=1, score=0.6, stage_elapsed_sec=1.25)
        tr.add("case_done", note="done")
        path = os.path.join(tempfile.mkdtemp(), "optimization_trace.csv")
        tr.write(path)
        rows = read_csv(path)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["event"], "ga_initial")
        self.assertEqual(rows[0]["score"], "0.5")
        self.assertIn("total_elapsed_sec", rows[-1])
        self.assertIn("saturation_value", rows[-1])


if __name__ == "__main__":
    unittest.main()
