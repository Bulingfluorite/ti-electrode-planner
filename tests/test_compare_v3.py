# -*- coding: utf-8 -*-
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.cli import main  # noqa: E402
from ti_planner.workflows.experiment import (  # noqa: E402
    COMPARISON_SCHEMA, compare_experiment_v4_to_v3,
)

TARGETS = ["M1_L", "DLPFC_L", "SMA_L", "rHC_deep", "lHC_deep", "rAmyg_deep"]


def _write_stage1(path, sid, target, dose, base, seeds=8):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["sid", "target", "dose_mA", "seed_index", "seed", "pop_index", "rank",
            "score", "e_roi", "coverage", "v_off_vox"]
    rows = []
    for s in range(seeds):
        for k in range(2):
            score = base + 0.001 * s - 0.01 * k
            rows.append({
                "sid": sid, "target": target, "dose_mA": dose, "seed_index": s,
                "seed": 20261218 + s, "pop_index": k, "rank": k + 1,
                "score": score, "e_roi": score, "coverage": 0.9, "v_off_vox": 0.05,
            })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _write_stage2(path, sid, target, dose, base, seeds=8):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["sid", "target", "dose_mA", "step_mA", "montage_key", "e0", "e1", "e2", "e3",
            "i1_mA", "i2_mA", "score", "e_roi", "coverage", "v_off_vox",
            "source_seeds", "source_individuals"]
    rows = []
    for s in range(seeds):
        score = base + 0.001 * s
        rows.append({
            "sid": sid, "target": target, "dose_mA": dose, "step_mA": 0.1,
            "montage_key": f"0-{s}|1-{s}", "e0": s, "e1": s, "e2": s, "e3": s,
            "i1_mA": 2.0, "i2_mA": 2.0, "score": score, "e_roi": score,
            "coverage": 0.95, "v_off_vox": 0.04, "source_seeds": str(s),
            "source_individuals": f"s{s}:i0",
        })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _make_case(case_dir, sid, target, dose, s1_base, s2_base):
    _write_stage1(os.path.join(case_dir, "stage1_population.csv"),
                  sid, target, dose, s1_base)
    _write_stage2(os.path.join(case_dir, "stage2", "stage2_per_montage.csv"),
                  sid, target, dose, s2_base)


def _make_workspaces():
    root = tempfile.mkdtemp()
    ws = os.path.join(root, "ws_v4")
    v3 = os.path.join(root, "ws_v3")
    os.makedirs(ws)
    os.makedirs(v3)
    sid, target, dose = "559053", "M1_L", 4.0
    _make_case(os.path.join(ws, "experimental", "ga", sid, target, "4mA", "prior_v4"),
               sid, target, dose, s1_base=0.52, s2_base=0.55)
    _make_case(os.path.join(v3, "experimental", "ga", sid, target, "4mA", "prior_v2"),
               sid, target, dose, s1_base=0.50, s2_base=0.51)
    _write_stage1(os.path.join(ws, "prior", "ga", sid, target, "4mA", "any",
                               "stage1_population.csv"),
                  sid, target, dose, base=0.45)
    # second case: 8mA
    _make_case(os.path.join(ws, "experimental", "ga", sid, target, "8mA", "prior_v4"),
               sid, target, 8.0, s1_base=0.56, s2_base=0.60)
    _make_case(os.path.join(v3, "experimental", "ga", sid, target, "8mA", "prior_v2"),
               sid, target, 8.0, s1_base=0.54, s2_base=0.54)
    _write_stage1(os.path.join(ws, "control", "ga", sid, target, "8mA", "any",
                               "stage1_population.csv"),
                  sid, target, 8.0, base=0.46)
    # v3 own paired_cases.csv for recompute cross-check
    pc = os.path.join(v3, "analysis", "paired_cases.csv")
    os.makedirs(os.path.dirname(pc), exist_ok=True)
    with open(pc, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sid", "target", "dose_mA",
                                          "control_score", "experimental_score"])
        w.writeheader()
        w.writerow({"sid": sid, "target": target, "dose_mA": 4.0,
                    "control_score": 0.45 + 0.0035, "experimental_score": 0.51 + 0.0035})
        w.writerow({"sid": sid, "target": target, "dose_mA": 8.0,
                    "control_score": 0.46 + 0.0035, "experimental_score": 0.54 + 0.0035})
    return ws, v3


def _run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class TestCompareV3(unittest.TestCase):
    def test_compare_v4_vs_v3_paired_and_three_arm(self):
        ws, v3 = _make_workspaces()
        rc = compare_experiment_v4_to_v3(ws, v3, sids=["559053"], targets=["M1_L"],
                                         doses=[4.0, 8.0], seeds=8)
        self.assertEqual(rc, 0)
        out_dir = os.path.join(ws, "analysis_vs_v3")
        for fn in ("paired_cases_vs_v3.csv", "comparison.json", "comparison.md"):
            self.assertTrue(os.path.exists(os.path.join(out_dir, fn)), fn)
        with open(os.path.join(out_dir, "comparison.json"), encoding="utf-8") as f:
            sj = json.load(f)
        self.assertEqual(sj["schema"], COMPARISON_SCHEMA)
        self.assertEqual(sj["n_paired_rows"], 2)
        self.assertEqual(sj["missing_count"], 0)
        self.assertEqual(sj["primary"]["n_cases"], 2)
        # expected per-case deltas: 4mA .04, 8mA .06 -> mean .05
        self.assertAlmostEqual(sj["primary"]["delta_mean"], 0.05, places=9)
        self.assertEqual(sj["primary"]["win_tie_loss"], {"win": 2, "tie": 0, "loss": 0})
        self.assertEqual(sj["primary"]["ci95_subject_cluster_bootstrap"], [None, None])
        self.assertIn("fewer than 2 subjects", sj["primary"]["ci_note"])
        self.assertEqual(sj["per_target"][0]["target"], "M1_L")
        self.assertEqual(sj["per_target"][0]["n"], 2)
        self.assertEqual(len(sj["per_dose"]), 2)
        self.assertEqual(sj["per_dose"][0]["n"], 1)
        ta = sj["three_arm_reference"]["overall"]
        self.assertEqual(ta["n"], 2)
        self.assertAlmostEqual(ta["baseline"]["score"], 0.4585, places=9)
        self.assertAlmostEqual(ta["v3"]["score"], 0.5285, places=9)
        self.assertAlmostEqual(ta["v4"]["score"], 0.5785, places=9)
        self.assertAlmostEqual(ta["delta_v4_minus_v3"], 0.05, places=9)
        chk = sj["v3_recompute_check"]
        self.assertTrue(chk["passed_experimental"])
        self.assertTrue(chk["passed_control"])
        self.assertLessEqual(chk["max_abs_diff_experimental"], 1e-9)
        with open(os.path.join(out_dir, "paired_cases_vs_v3.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        md = open(os.path.join(out_dir, "comparison.md"), encoding="utf-8").read()
        self.assertIn("v4 vs v3", md)
        self.assertIn("Three-arm reference", md)

    def test_compare_v4_vs_v3_records_missing(self):
        ws, v3 = _make_workspaces()
        rc = compare_experiment_v4_to_v3(ws, v3, sids=["559053"],
                                         targets=["M1_L", "SMA_L"],
                                         doses=[4.0, 8.0], seeds=8)
        self.assertEqual(rc, 1)
        with open(os.path.join(ws, "analysis_vs_v3", "comparison.json"),
                  encoding="utf-8") as f:
            sj = json.load(f)
        self.assertEqual(sj["primary"]["n_cases"], 2)
        self.assertEqual(sj["n_paired_rows"], 4)
        self.assertGreater(sj["missing_count"], 0)
        arms = {m["arm"] for m in sj["missing"]}
        self.assertEqual(arms, {"v4_experimental", "v3_experimental", "baseline_75"})

    def test_cli_compare_v3_dry_run_requires_v3_workspace(self):
        root = tempfile.mkdtemp()
        ws = os.path.join(root, "ws")
        os.makedirs(ws)
        with open(os.path.join(ws, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"subjects": ["559053"], "target_order": ["M1_L"]}, f)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "compare-v3",
                            "--sids", "559053", "--targets", "M1_L", "--doses", "4",
                            "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("--v3-workspace", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "compare-v3",
                            "--sids", "559053", "--targets", "M1_L", "--doses", "4",
                            "--v3-workspace", os.path.join(root, "v3"), "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("analysis_vs_v3", out)


if __name__ == "__main__":
    unittest.main()
