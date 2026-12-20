# -*- coding: utf-8 -*-
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.cli import main  # noqa: E402

SUBJECTS = ["559053", "102311", "257946", "195041", "459453", "299154",
            "159340", "519950", "102816", "151829", "100610", "104416",
            "128935", "135629", "135932", "139435", "150928", "151930",
            "153429", "155938", "159239", "159441", "165941", "169545",
            "175439", "178950", "188549", "189450", "189652", "192035"]
TARGETS = ["M1_L", "DLPFC_L", "SMA_L", "rHC_deep", "lHC_deep", "rAmyg_deep"]


def _make_ws():
    ws = os.path.join(tempfile.mkdtemp(), "ws")
    os.makedirs(ws, exist_ok=True)
    steps = [0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001]
    cfg = {
        "paths": {
            "task_root": "/path/to/task_root",
            "voxel_root": "/path/to/task_root/pre_deal_voxel",
            "label_root": "/path/to/task_root/labels",
            "dataset_root": "/path/to/Berger_Dataset/subjects_extracted",
            "snapshot_root": "/path/to/task_root/nn_ti/data_snapshot",
            "features_root": "/path/to/task_root/pre_deal/per_subject",
            "simnibs_python": "/path/to/simnibs_env/bin/python3",
            "python": "/path/to/python",
        },
        "subjects": SUBJECTS,
        "target_order": TARGETS,
        "dense": {"d_min_mm": 15.0, "r_band_mm": 30.0, "margin_mm": 5.0},
        "ga": {
            "pop": 100, "gens": 26, "rounds": 1,
            "auto_gens": False, "auto_rounds": False,
            "mutation": 0.4, "elite": 0.05, "crossover": 0.5, "parents": 0.2,
            "stage1_grid": "ga21", "stage1_step_mA": 0.05,
            "seed_base": 20261218, "threshold_v_per_m": 0.2,
            "doses_mA": [4.0, 8.0],
            "penalty_rules": [
                {"max_mA": 4.0, "eps": 0.1, "lambda": 100.0},
                {"max_mA": 8.0, "eps": 0.3, "lambda": 30.0},
            ],
            "stage2": {
                "mode": "adaptive_saturation", "metric": "e_roi",
                "gain_tol": 0.015, "steps_mA": steps,
                "min_step_mA": 0.001, "monotone_series": "running_max",
            },
        },
    }
    with open(os.path.join(ws, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return ws


def _run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class TestExperimentV4Smoke(unittest.TestCase):
    def test_dry_run_run_matrix_counts(self):
        ws = _make_ws()
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "prior", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("planned_runs=1440", out)
        self.assertEqual(sum(1 for ln in out.splitlines() if ln.startswith("[dry-run] ")), 180)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "control", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("planned_runs=1440", out)
        self.assertEqual(sum(1 for ln in out.splitlines() if ln.startswith("[dry-run] ")), 180)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "experimental", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("planned_runs=2880", out)
        self.assertIn("experimental_4mA=1440", out)
        self.assertIn("experimental_8mA=1440", out)
        self.assertEqual(sum(1 for ln in out.splitlines() if ln.startswith("[dry-run] ")), 360)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "all", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("prior_and_control_4mA", out)
        self.assertIn("experimental_4mA", out)
        self.assertIn("experimental_8mA", out)
        self.assertIn("unique_total_runs", out)
        self.assertIn("1440", out)
        self.assertIn("5760", out)
        # all phase includes v4 inference/dense/leadfield commands
        self.assertIn("counts=", out)
        for ph in ("infer-zones", "infer-patterns", "dense", "leadfield"):
            self.assertIn(f"'{ph}':", out)

    def test_dry_run_experimental_and_v4_commands(self):
        ws = _make_ws()
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "experimental",
                            "--sids", "559053", "--targets", "M1_L", "--dry-run"])
        self.assertEqual(rc, 0, out)
        cmds = [ln for ln in out.splitlines() if ln.startswith("[dry-run] ")]
        self.assertEqual(len(cmds), 2)
        for c in cmds:
            self.assertIn("--pool target_dense", c)
            self.assertIn("--pattern prior_v4", c)
            self.assertIn("--patterns-v4", c)
            self.assertIn("--stage1-grid ga21", c)
            self.assertIn("--stage2-adaptive", c)
            self.assertIn("--eval-bed aal3v1", c)
            self.assertIn("--dense-config", c)
            self.assertNotIn("--allowed-masks", c)
            self.assertNotIn("--pattern prior_v2", c)
            self.assertNotIn("--region H_target", c)
        self.assertIn("experimental_4mA=8", out)
        self.assertIn("experimental_8mA=8", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "infer-zones",
                            "--sids", "559053", "--targets", "M1_L", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("infer-prior", out)
        self.assertIn("--phase zones", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "infer-patterns",
                            "--sids", "559053", "--targets", "M1_L", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("--phase patterns", out)
        self.assertIn("--zones", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "dense",
                            "--sids", "559053", "--targets", "M1_L", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("generate-dense", out)
        self.assertIn("--zones", out)
        self.assertIn("--patterns", out)
        self.assertIn("--dense-total-per-target 12", out)
        self.assertIn("zones_v4_subject", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "leadfield",
                            "--sids", "559053", "--targets", "M1_L", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("prep-leadfield", out)
        self.assertIn("--mode all", out)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "leadfield",
                            "--sids", "559053", "--targets", "M1_L",
                            "--leadfield-mode", "volume", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn("--mode volume", out)

    def test_reuse_baselines_copies_only_raw_csv(self):
        ws = _make_ws()
        src = os.path.join(tempfile.mkdtemp(), "v3src")
        case_dir = os.path.join(src, "559053", "M1_L", "4mA", "any")
        os.makedirs(case_dir, exist_ok=True)
        for fn in ("stage1_population.csv", "stage1_meta.json", "stage1_history.csv",
                   "stage1_best.csv", "stage2_per_montage.csv"):
            with open(os.path.join(case_dir, fn), "w", encoding="utf-8") as f:
                f.write("dummy\n")
        rc, out = _run_cli([
            "experiment-v4", "--workspace", ws, "--phase", "reuse-baselines",
            "--sids", "559053", "--targets", "M1_L", "--reuse-prior-dir", src,
        ])
        self.assertEqual(rc, 0, out)
        dst = os.path.join(ws, "prior", "ga", "559053", "M1_L", "4mA", "any")
        for fn in ("stage1_population.csv", "stage1_meta.json", "stage1_history.csv",
                   "stage1_best.csv"):
            self.assertTrue(os.path.exists(os.path.join(dst, fn)), fn)
        self.assertFalse(os.path.exists(os.path.join(dst, "stage2_per_montage.csv")))
        man = json.load(open(os.path.join(ws, "reuse_manifest.json"), encoding="utf-8"))
        self.assertEqual(len(man["copied_prior_files"]), 4)

    def test_analyze_writes_v4_schema_and_records_missing(self):
        ws = _make_ws()
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "analyze",
                            "--sids", "559053", "--targets", "M1_L", "--doses", "4,8"])
        self.assertEqual(rc, 0, out)
        adir = os.path.join(ws, "analysis")
        for f in ("all_runs.csv", "paired_cases.csv", "summary.json", "summary.md",
                  "pattern_feasibility_audit.json"):
            self.assertTrue(os.path.exists(os.path.join(adir, f)), f)
        with open(os.path.join(adir, "summary.json"), encoding="utf-8") as f:
            sj = json.load(f)
        self.assertEqual(sj["schema"], "ti_planner.analysis.v4")
        self.assertEqual(sj["protocol_id"], "ti_planner.experiment.v4")
        self.assertEqual(sj["n_paired_rows"], 2)
        self.assertGreaterEqual(sj["missing_count"], 4)
        for key in ("primary_endpoint", "primary", "secondary_endpoints", "per_target",
                    "per_dose", "cost", "missing", "prior_v4", "v4_audits"):
            self.assertIn(key, sj)
        fa = json.load(open(os.path.join(adir, "pattern_feasibility_audit.json"), encoding="utf-8"))
        self.assertEqual(fa["schema"], "ti_planner.pattern_feasibility_audit.v4")
        self.assertEqual(fa["n_cases_checked"], 0)
        pp = os.path.join(ws, "protocol_v4.json")
        self.assertTrue(os.path.exists(pp))
        with open(pp, encoding="utf-8") as f:
            pj = json.load(f)
        self.assertEqual(pj["schema"], "ti_planner.protocol_snapshot.v4")
        self.assertEqual(pj["protocol_id"], "ti_planner.experiment.v4")
        for key in ("git_hash", "config", "subjects", "target_order", "doses_mA",
                    "seeds", "seed_base", "run_matrix", "code_modification_summary",
                    "zones_v4_snapshot", "patterns_v4_snapshot", "dense_v4_summary",
                    "decisions"):
            self.assertIn(key, pj)
        self.assertEqual(pj["run_matrix"]["prior_and_control_4mA"], 1440)
        self.assertEqual(pj["decisions"]["D1"].split()[0], "B")

    def test_old_v3_derived_artifacts_rejected(self):
        ws = _make_ws()
        os.makedirs(os.path.join(ws, "prior"), exist_ok=True)
        with open(os.path.join(ws, "prior", "hotspots_v2.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": "ti_planner.hotspots.v2"}, f)
        rc, out = _run_cli(["experiment-v4", "--workspace", ws, "--phase", "infer-zones",
                            "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("v3", out)
        self.assertIn("v4", out)
        # old dense config in workspace also rejected
        ws2 = _make_ws()
        dd = os.path.join(ws2, "dense", "559053")
        os.makedirs(dd, exist_ok=True)
        with open(os.path.join(dd, "ALL_559053_dense_config.json"), "w", encoding="utf-8") as f:
            json.dump({"sid": "559053", "targets": {}}, f)
        rc2, out2 = _run_cli(["experiment-v4", "--workspace", ws2, "--phase", "analyze",
                              "--dry-run"])
        self.assertEqual(rc2, 2)
        self.assertIn("v3", out2)


if __name__ == "__main__":
    unittest.main()
