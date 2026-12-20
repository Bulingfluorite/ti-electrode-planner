# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import numpy as np  # noqa: E402

from ti_planner.optimization.convergence import analyze_step_curve_v2  # noqa: E402
from ti_planner.optimization.ga import (  # noqa: E402
    ADAPTIVE_STEPS_MA, PER_MONTAGE_COLUMNS, STEP_CURVE_COLUMNS,
    run_stage2_adaptive,
)
from ti_planner.core.io_utils import read_csv  # noqa: E402


class FakeEv:
    sid = "S1"
    target = "M1_L"
    total = 4.0
    pool_eids = list(range(8))
    n_el = 8
    eps = 0.1
    lam = 100.0
    pattern = "prior_v2"
    meta = {}

    def __init__(self, values_by_k, raw_e, raw_cov):
        self.keys = [(0, 1, 2, 3), (0, 2, 1, 3)]
        self.key_index = {k: i for i, k in enumerate(self.keys)}
        self.values_by_k = values_by_k
        self.raw_e = list(raw_e)
        self.raw_cov = list(raw_cov)
        self.raw_v = [0.0] * len(raw_e)

    def _idx(self, montages):
        return [self.key_index[tuple(int(x) for x in m)] for m in montages]

    def eval_scan_max_e_roi(self, montages, currents):
        K = len(currents)
        vals = self.values_by_k[K]
        idxs = self._idx(montages)
        return {
            "max_e_roi": [vals[i] for i in idxs],
            "argmax_i1": [float(currents[-1])] * len(idxs),
            "argmax_i2": [float(self.total) - float(currents[-1])] * len(idxs),
            "argmax_current_index": [K - 1] * len(idxs),
        }

    def eval_scan_fast(self, montages, currents):
        idxs = self._idx(montages)
        K = len(currents)
        i1 = float(currents[-1])
        return {
            "i1": [i1] * len(idxs), "i2": [float(self.total) - i1] * len(idxs),
            "score": [self.raw_e[i] for i in idxs],
            "e_roi": [self.raw_e[i] for i in idxs],
            "coverage": [self.raw_cov[i] for i in idxs],
            "v_off_vox": [self.raw_v[i] for i in idxs],
            "best_current_index": [K - 1] * len(idxs),
        }

    def raw_metrics_batch(self, montages, i1, i2):
        idxs = self._idx(montages)
        return {
            "e_roi": np.asarray([self.raw_e[i] for i in idxs], dtype=float),
            "coverage": np.asarray([self.raw_cov[i] for i in idxs], dtype=float),
            "v_off_vox": np.asarray([self.raw_v[i] for i in idxs], dtype=float),
            "v_off_surf": np.zeros(len(idxs), dtype=float),
        }


def _final_rows():
    return [
        {"seed_index": 0, "pop_index": 0, "e0": 0, "e1": 1, "e2": 2, "e3": 3},
        {"seed_index": 1, "pop_index": 0, "e0": 1, "e1": 0, "e2": 3, "e3": 2},
        {"seed_index": 0, "pop_index": 1, "e0": 0, "e1": 2, "e2": 1, "e3": 3},
    ]


class TestStage2Adaptive(unittest.TestCase):
    def test_nonnested_running_max_and_stop(self):
        ks = [16, 31, 61, 121, 151, 301, 601, 1201, 1501, 3001]
        vals = [[1.0, 0.8], [1.02, 0.85], [1.04, 0.9], [1.06, 0.95],
                [1.05, 0.92], [1.08, 0.95], [1.09, 0.97], [1.1, 0.98],
                [1.1, 0.98], [1.1, 0.98]]
        ev = FakeEv(dict(zip(ks, vals)), raw_e=[0.5, 0.7], raw_cov=[0.4, 0.6])
        case_dir = tempfile.mkdtemp()
        meta = run_stage2_adaptive(ev, case_dir, _final_rows(), {"pattern": "prior_v2"},
                                   steps=ADAPTIVE_STEPS_MA, gain_tol=0.015, metric="e_roi")
        self.assertEqual(meta["schema"], "ti_planner.stage2.adaptive.v1")
        for key in ("sid", "target", "dose_mA", "metric", "gain_tol", "steps_mA",
                    "n_candidate_montages", "step_curve", "converged_step_mA",
                    "step_saturation_value", "step_saturation_value_raw", "saturated",
                    "reached_min_step", "final_best", "elapsed_sec", "n_eval_calls",
                    "n_montage_current_evals"):
            self.assertIn(key, meta)
        self.assertEqual(meta["metric"], "E_ROI")
        self.assertEqual(meta["n_candidate_montages"], 2)
        self.assertEqual(meta["converged_step_mA"], 0.02)
        self.assertTrue(meta["saturated"])
        self.assertFalse(meta["reached_min_step"])
        self.assertAlmostEqual(meta["step_saturation_value"], 1.06, places=9)
        self.assertAlmostEqual(meta["step_saturation_value_raw"], 1.05, places=9)
        curve = meta["step_curve"]
        self.assertEqual([r["step_mA"] for r in curve],
                         [0.2, 0.1, 0.05, 0.025, 0.02])
        self.assertEqual([r["n_currents"] for r in curve], [16, 31, 61, 121, 151])
        self.assertIsNone(curve[0]["relative_gain"])
        self.assertAlmostEqual(curve[1]["relative_gain"], 0.02, places=9)
        self.assertAlmostEqual(curve[3]["M_running_max_e_roi"], 1.06, places=9)
        self.assertAlmostEqual(curve[4]["M_raw_e_roi"], 1.05, places=9)
        self.assertAlmostEqual(curve[4]["M_running_max_e_roi"], 1.06, places=9)
        self.assertAlmostEqual(curve[4]["relative_gain"], 0.0, places=9)
        self.assertTrue(curve[4]["stopped"])
        self.assertTrue(curve[4]["saturated"])
        self.assertFalse(curve[3]["stopped"])
        self.assertEqual(meta["n_eval_calls"], 10)  # fake has no eval_scan_both -> 2/step
        self.assertEqual(meta["n_montage_current_evals"], 2 * (16 + 31 + 61 + 121 + 151))
        fb = meta["final_best"]
        self.assertEqual(fb["montage"], [0, 2, 1, 3])
        self.assertAlmostEqual(fb["score"], 0.7, places=8)
        self.assertAlmostEqual(fb["e_roi"], 0.7, places=8)
        self.assertAlmostEqual(fb["coverage"], 0.6, places=8)
        self.assertAlmostEqual(fb["step_mA"], 0.02, places=9)
        self.assertEqual(fb["source_seeds"], [0])
        # files and columns
        s2 = os.path.join(case_dir, "stage2")
        for f in ("stage2_step_curve.csv", "stage2_per_montage.csv",
                  "stage2_case_best.csv", "stage2_meta.json"):
            self.assertTrue(os.path.exists(os.path.join(s2, f)), f)
        with open(os.path.join(s2, "stage2_step_curve.csv"), encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        self.assertEqual(header, STEP_CURVE_COLUMNS)
        pm = read_csv(os.path.join(s2, "stage2_per_montage.csv"))
        self.assertEqual(len(pm), 2)
        self.assertEqual(list(pm[0].keys()), PER_MONTAGE_COLUMNS)
        best = read_csv(os.path.join(s2, "stage2_case_best.csv"))
        self.assertEqual(len(best), 1)
        self.assertAlmostEqual(float(best[0]["score"]), 0.7, places=8)
        self.assertEqual(int(best[0]["e0"]), 0)
        self.assertEqual(int(best[0]["e1"]), 2)
        self.assertEqual(int(best[0]["e2"]), 1)
        self.assertEqual(int(best[0]["e3"]), 3)

    def test_never_satisfied_reaches_min_step(self):
        ks = [16, 31, 61, 121, 151, 301, 601, 1201, 1501, 3001]
        vals = [[1.0 * (1.02 ** k), 0.9 * (1.02 ** k)] for k in range(10)]
        ev = FakeEv(dict(zip(ks, vals)), raw_e=[0.5, 0.7], raw_cov=[0.4, 0.6])
        case_dir = tempfile.mkdtemp()
        meta = run_stage2_adaptive(ev, case_dir, _final_rows(), {}, steps=ADAPTIVE_STEPS_MA,
                                   gain_tol=0.015, metric="e_roi")
        self.assertFalse(meta["saturated"])
        self.assertTrue(meta["reached_min_step"])
        self.assertEqual(meta["converged_step_mA"], 0.001)
        self.assertEqual(len(meta["step_curve"]), 10)
        self.assertEqual(meta["step_curve"][-1]["n_currents"], 3001)
        self.assertFalse(meta["step_curve"][-1]["stopped"])
        self.assertEqual(meta["final_best"]["step_mA"], 0.001)

    def test_analyze_step_curve_v2_sequential_stop(self):
        rows = [
            {"step_mA": 0.2, "M_raw_e_roi": 1.0},
            {"step_mA": 0.1, "M_raw_e_roi": 1.02},
            {"step_mA": 0.05, "M_raw_e_roi": 1.01},  # lower than running max 1.02 -> gain 0
            {"step_mA": 0.025, "M_raw_e_roi": 2.0},
        ]
        an = analyze_step_curve_v2(rows, metric="e_roi", gain_tol=0.015,
                                   monotone="running_max", sequential_stop=True)
        self.assertTrue(an["saturated"])
        self.assertFalse(an["reached_min_step"])
        self.assertEqual(an["converged_step_mA"], 0.05)
        self.assertEqual(len(an["step_curve"]), 3)  # stops before 0.025
        self.assertAlmostEqual(an["step_saturation_value"], 1.02, places=9)
        self.assertAlmostEqual(an["step_saturation_value_raw"], 1.01, places=9)
        # never satisfies
        rows2 = [{"step_mA": h, "M_raw_e_roi": (1.05 ** i)}
                 for i, h in enumerate(ADAPTIVE_STEPS_MA)]
        an2 = analyze_step_curve_v2(rows2, metric="e_roi", gain_tol=0.015)
        self.assertFalse(an2["saturated"])
        self.assertTrue(an2["reached_min_step"])
        self.assertEqual(an2["converged_step_mA"], 0.001)
        self.assertEqual(len(an2["step_curve"]), 10)


if __name__ == "__main__":
    unittest.main()
