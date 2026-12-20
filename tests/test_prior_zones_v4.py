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
from ti_planner.planning.prior import (  # noqa: E402
    compute_zone_occupancy_stats, find_prior_cases, infer_patterns,
    select_allowed_zone_patterns, validate_prior_rows,
)

try:
    import numpy as np
    import sklearn  # noqa: F401
    HAS_ZONE_DEPS = True
except Exception:
    HAS_ZONE_DEPS = False


def _stats(entries):
    return {code: {"seed_count": int(sc), "ind_freq": int(fi), "score_weight": 0.5}
            for code, sc, fi in entries}


def _run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class TestZonePatternSelection(unittest.TestCase):
    def test_occupancy_stats_hand_computed(self):
        top_by_seed = {}
        for s in range(8):
            rows = []
            for sc in (1.0, 0.9, 0.8):
                rows.append({"score": sc, "elec": [0, 1, 2, 40], "seed_index": s})  # 3 in z0, 1 in z1 -> 31
            for sc in (0.7, 0.6):
                rows.append({"score": sc, "elec": [3, 4, 5, 6], "seed_index": s})  # 4 in z0 -> 40
            top_by_seed[s] = rows
        ez = {i: (0 if i < 40 else 1) for i in range(75)}
        stats = compute_zone_occupancy_stats({"top_by_seed": top_by_seed}, ez, 2)
        self.assertEqual(sorted(stats), ["31", "40"])
        self.assertEqual(stats["31"]["seed_count"], 8)
        self.assertEqual(stats["31"]["ind_freq"], 24)
        self.assertEqual(stats["40"]["seed_count"], 8)
        self.assertEqual(stats["40"]["ind_freq"], 16)
        self.assertAlmostEqual(stats["31"]["score_weight"], 0.54, places=8)
        self.assertAlmostEqual(stats["40"]["score_weight"], 0.26, places=8)
        for st in stats.values():
            self.assertEqual(set(st.keys()), {"seed_count", "ind_freq", "score_weight"})

    def test_deep_d4a_and_d3a_coverage_stop(self):
        stats = _stats([("1111", 8, 12), ("2101", 8, 12), ("2110", 7, 8),
                        ("2200", 8, 4), ("4000", 8, 4)])
        res = select_allowed_zone_patterns(stats, 4, is_deep=True,
                                           zone_capacity=[20, 20, 20, 20])
        # 2200/4000 filtered by D4-A occupied_zones>=3; code asc tie-break 1111 < 2101
        self.assertEqual(res["candidate_zone_patterns"], ["1111", "2101", "2110"])
        self.assertEqual(res["allowed_zone_patterns"], ["1111", "2101", "2110"])
        self.assertFalse(res["fallback"])
        self.assertAlmostEqual(res["top5_coverage"], 0.80, places=8)
        self.assertEqual(res["occupied_zone_min"], 3)

    def test_deep_max_six_patterns(self):
        codes = ["1111", "2110", "1210", "1120", "1102", "1012", "2101"]
        stats = _stats([(c, 5, 3) for c in codes])
        res = select_allowed_zone_patterns(stats, 4, is_deep=True)
        self.assertEqual(len(res["allowed_zone_patterns"]), 6)
        self.assertEqual(res["allowed_zone_patterns"], sorted(codes)[:6])
        self.assertLess(res["top5_coverage"], 0.8)

    def test_first_pattern_reaches_80_percent_keeps_one(self):
        stats = _stats([("1111", 8, 32), ("2101", 8, 8)])
        res = select_allowed_zone_patterns(stats, 4, is_deep=True)
        self.assertEqual(res["allowed_zone_patterns"], ["1111"])
        self.assertAlmostEqual(res["top5_coverage"], 0.8, places=8)

    def test_shallow_d5a_keeps_40(self):
        stats = _stats([("31", 8, 20), ("40", 8, 10), ("22", 5, 6),
                        ("13", 2, 2), ("04", 4, 2)])
        res = select_allowed_zone_patterns(stats, 2, is_deep=False)
        self.assertEqual(res["candidate_zone_patterns"], ["31", "40", "22", "04"])
        self.assertEqual(res["allowed_zone_patterns"], ["31", "40", "22"])
        self.assertIn("40", res["allowed_zone_patterns"])
        self.assertAlmostEqual(res["top5_coverage"], 0.90, places=8)
        self.assertEqual(res["occupied_zone_min"], 1)
        # shallow allows 1-zone codes (40/04) without D4-A filter
        stats2 = _stats([("40", 8, 32), ("22", 8, 8)])
        res2 = select_allowed_zone_patterns(stats2, 2, is_deep=False)
        self.assertEqual(res2["allowed_zone_patterns"], ["40"])

    def test_fallback_and_tie(self):
        stats = _stats([("2200", 8, 20), ("4000", 8, 10), ("1111", 2, 8)])
        res = select_allowed_zone_patterns(stats, 4, is_deep=True)
        self.assertTrue(res["fallback"])
        self.assertEqual(res["candidate_zone_patterns"], [])
        self.assertEqual(res["allowed_zone_patterns"], ["1111"])
        self.assertAlmostEqual(res["top5_coverage"], 0.2, places=8)
        self.assertTrue(res["fallback_reason"])
        # tie on max ind_freq among structural feasible observed -> lexicographically smallest 2
        stats_t = _stats([("1111", 2, 4), ("2110", 2, 4), ("1210", 2, 3), ("2200", 8, 20)])
        res_t = select_allowed_zone_patterns(stats_t, 4, is_deep=True)
        self.assertTrue(res_t["fallback"])
        self.assertEqual(res_t["allowed_zone_patterns"], ["1111", "2110"])

    def test_capacity_filters_and_all_infeasible_raises(self):
        stats = _stats([("1111", 8, 20), ("2101", 8, 12), ("2200", 8, 8)])
        res = select_allowed_zone_patterns(stats, 4, is_deep=True,
                                           zone_capacity=[2, 1, 1, 1])
        self.assertEqual(res["allowed_zone_patterns"], ["1111", "2101"])
        stats2 = _stats([("2110", 8, 20), ("1210", 8, 10)])
        with self.assertRaises(ValueError):
            select_allowed_zone_patterns(stats2, 4, is_deep=True, zone_capacity=[1, 1, 1, 1])

    def test_missing_seed_error_lists_path(self):
        rows = _build_rows_for_target("M1_L")
        rows = [r for r in rows if not (r["seed_index"] == 7)]
        tmp = tempfile.mkdtemp()
        p = os.path.join(tmp, "stage1_population.csv")
        fields = ["sid", "target", "dose_mA", "seed_index", "seed", "score", "e0", "e1", "e2", "e3", "pop_index"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        with self.assertRaises(ValueError) as cm:
            validate_prior_rows(rows, p)
        self.assertIn(p, str(cm.exception))
        self.assertIn("8 seeds", str(cm.exception))

    def test_patterns_phase_rejects_old_hotspots(self):
        tmp = tempfile.mkdtemp()
        out = os.path.join(tmp, "prior")
        os.makedirs(out)
        with open(os.path.join(out, "hotspots_v2.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": "ti_planner.hotspots.v2"}, f)
        with self.assertRaises(ValueError) as cm:
            infer_patterns([], {}, os.path.join(out, "zones_v4.json"), out)
        self.assertIn("v3", str(cm.exception))
        self.assertIn("zones_v4", str(cm.exception))


# --------------------------------------------------------------------------
# Synthetic cohort integration test (needs numpy + sklearn)
# --------------------------------------------------------------------------

TARGET_PLAN = {
    "M1_L": ("shallow", [0, 1], [0.85, 0.15], [(3, 1), (3, 1), (3, 1), (4, 0), (4, 0)]),
    "DLPFC_L": ("shallow", [2, 3], [0.65, 0.35], [(3, 1), (3, 1), (3, 1), (2, 2), (2, 2)]),
    "SMA_L": ("shallow", [1, 2], [0.60, 0.40], [(2, 2), (2, 2), (2, 2), (3, 1), (3, 1)]),
    "rHC_deep": ("deep", [0, 1, 2, 3], [0.40, 0.30, 0.20, 0.10],
                 [(1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (2, 1, 0, 1), (2, 2, 0, 0)]),
    "lHC_deep": ("deep", [2, 4, 1, 3], [0.35, 0.30, 0.20, 0.15],
                 [(1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (2, 1, 0, 1), (2, 2, 0, 0)]),
    "rAmyg_deep": ("deep", [3, 0, 4, 1], [0.40, 0.25, 0.20, 0.15],
                   [(1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (2, 1, 0, 1), (2, 2, 0, 0)]),
}
TARGETS6 = ["M1_L", "DLPFC_L", "SMA_L", "rHC_deep", "lHC_deep", "rAmyg_deep"]


def _cluster_coords():
    import numpy as np
    dirs = np.array([
        [0.0, 0.0, 1.0],
        [0.9, 0.1, 0.42],
        [-0.85, 0.2, 0.49],
        [0.1, 0.9, -0.42],
        [-0.2, -0.88, -0.43],
    ], dtype=np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    centers = dirs * 90.0
    rng = np.random.default_rng(7)
    pos = np.zeros((75, 3), dtype=np.float64)
    for c in range(5):
        for j in range(15):
            pos[c * 15 + j] = centers[c] + rng.normal(scale=0.8, size=3)
    return pos


def _build_rows_for_target(target, sid="S1"):
    grp, clusters, weights, pats = TARGET_PLAN[target]
    rows = []
    for s in range(8):
        for k, pat in enumerate(pats):
            elecs = []
            for ci, cnt in enumerate(pat):
                cl = clusters[ci]
                pool = list(range(cl * 15, cl * 15 + 15))
                # deterministic picks varying with seed/row to exercise top5 aggregation
                start = (s * 3 + k * 2 + ci) % len(pool)
                picked = [pool[(start + t) % len(pool)] for t in range(cnt)]
                elecs.extend(picked)
            # make 4 distinct (cluster pools are disjoint across active clusters)
            assert len(elecs) == 4 and len(set(elecs)) == 4
            rows.append({"sid": sid, "target": target, "dose_mA": 4.0,
                         "seed_index": s, "seed": 20261218 + 17 * s,
                         "score": 1.0 - 0.1 * k, "e0": elecs[0], "e1": elecs[1],
                         "e2": elecs[2], "e3": elecs[3], "pop_index": k})
        for j in range(95):
            rows.append({"sid": sid, "target": target, "dose_mA": 4.0,
                         "seed_index": s, "seed": 20261218 + 17 * s,
                         "score": 0.0, "e0": 0, "e1": 1, "e2": 2, "e3": 3,
                         "pop_index": 5 + j})
    return rows


def _write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["sid", "target", "dose_mA", "seed_index", "seed", "score",
              "e0", "e1", "e2", "e3", "pop_index"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _make_synthetic_ws(sids=("S1", "S2"), targets=None):
    import numpy as np
    targets = list(targets or TARGETS6)
    tmp = tempfile.mkdtemp()
    ws = os.path.join(tmp, "ws")
    feat_root = os.path.join(tmp, "features")
    pos = _cluster_coords()
    theta = np.deg2rad(20.0)
    R = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                  [np.sin(theta), np.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    names = [f"E{i}" for i in range(75)]
    for k, sid in enumerate(sids):
        d = os.path.join(feat_root, sid)
        os.makedirs(d, exist_ok=True)
        if k == 0:
            p = pos
        else:
            p = (pos @ R.T) * 1.02 + np.array([5.0, -3.0, 2.0])
        np.savez(os.path.join(d, "features.npz"),
                 electrode_pos=p.astype(np.float32),
                 electrode_names=np.asarray(names))
    prior_root = os.path.join(ws, "prior", "ga")
    for sid in sids:
        for t in targets:
            rows = _build_rows_for_target(t, sid)
            _write_csv(os.path.join(prior_root, sid, t, "4mA", "any", "stage1_population.csv"), rows)
    cfg = {"paths": {"features_root": feat_root}, "subjects": list(sids), "target_order": targets}
    os.makedirs(ws, exist_ok=True)
    with open(os.path.join(ws, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return ws


@unittest.skipUnless(HAS_ZONE_DEPS, "numpy/sklearn unavailable")
class TestPriorZonesV4Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = _make_synthetic_ws(("S1", "S2"), TARGETS6)
        cls.rc_zones, cls.out_zones = _run_cli([
            "infer-prior", "--workspace", cls.ws, "--phase", "zones"])
        cls.rc_pat, cls.out_pat = _run_cli([
            "infer-prior", "--workspace", cls.ws, "--phase", "patterns",
            "--zones", os.path.join(cls.ws, "prior", "zones_v4.json")])
        zp = os.path.join(cls.ws, "prior", "zones_v4.json")
        pp = os.path.join(cls.ws, "prior", "patterns_v4.json")
        cls.zones = json.load(open(zp, encoding="utf-8")) if os.path.exists(zp) else None
        cls.patterns = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else None

    def test_zones_six_independent_scopes(self):
        self.assertEqual(self.rc_zones, 0, self.out_zones)
        z = self.zones
        self.assertIsNotNone(z)
        self.assertEqual(z["schema"], "ti_planner.zones.v4")
        self.assertEqual(z["reference_sid"], "S1")
        self.assertIsNone(z["fallback_mode"])
        self.assertIn("rms_mm_mean", z["alignment"])
        self.assertLess(z["alignment"]["rms_mm_mean"], 0.05)
        self.assertEqual(z["alignment"]["n_subjects"], 2)
        expected = {"deep_rHC_deep": 4, "deep_lHC_deep": 4, "deep_rAmyg_deep": 4,
                    "shallow_M1_L": 2, "shallow_DLPFC_L": 2, "shallow_SMA_L": 2}
        self.assertEqual(set(z["scopes"]), set(expected))
        self.assertNotIn("deep_shared", z["scopes"])
        for name, k in expected.items():
            sc = z["scopes"][name]
            self.assertEqual(sc["k"], k)
            self.assertEqual(sc["targets"], [name.split("_", 1)[1]])
            self.assertEqual(len(sc["zone_order"]), k)
            if k == 4:
                self.assertEqual(sc["zone_order"], ["zone0", "zone1", "zone2", "zone3"])
            else:
                self.assertEqual(sc["zone_order"], ["main", "secondary"])
            masses = sc["zone_masses_target"]
            self.assertEqual(len(masses), k)
            self.assertEqual(masses, sorted(masses, reverse=True))
            ez = sc["electrode_zone"]
            self.assertEqual(len(ez), 75)
            self.assertEqual(sorted(set(int(v) for v in ez.values())), list(range(k)))
            self.assertEqual(len(sc["centers"]), k)
            self.assertEqual(len(sc["zone_labels"]), k)
            self.assertEqual(sc["k_source"], "fixed_by_target_group")
            diag = sc["diagnostics"]
            for key in ("weighted_silhouette", "gap_curve", "bootstrap_ari",
                        "split_half_ari", "k_selection"):
                self.assertIn(key, diag)
            self.assertEqual(diag["k_selection"], f"fixed_K{k}_per_target")
            self.assertEqual(len(sc["source_runs"]), 2)
        # deep targets independently fit -> centers/electrode_zone differ
        deep_ez = [json.dumps(z["scopes"][f"deep_{t}"]["electrode_zone"], sort_keys=True)
                   for t in ("rHC_deep", "lHC_deep", "rAmyg_deep")]
        deep_centers = [json.dumps(z["scopes"][f"deep_{t}"]["centers"]) for t in
                        ("rHC_deep", "lHC_deep", "rAmyg_deep")]
        self.assertEqual(len(set(deep_ez)), 3)
        self.assertEqual(len(set(deep_centers)), 3)
        # masses follow synthetic weights (shallow M1 main ~ 0.85)
        self.assertAlmostEqual(z["scopes"]["shallow_M1_L"]["zone_masses_target"][0], 0.85, delta=0.05)
        # subject projection files
        for sid in ("S1", "S2"):
            sp = os.path.join(self.ws, "prior", "zones_v4_subject", f"{sid}.json")
            sj = json.load(open(sp, encoding="utf-8"))
            self.assertEqual(sj["schema"], "ti_planner.zones_subject.v4")
            self.assertEqual(sj["target_order"], TARGETS6)
            for t in TARGETS6:
                tj = sj["targets"][t]
                covered = []
                for zinfo in tj["zones"]:
                    covered.extend(zinfo["original_eids"])
                    self.assertTrue(zinfo["anchor_eids"])
                    self.assertEqual(len(zinfo["anchor_eids"]), 3)
                    self.assertTrue(set(zinfo["anchor_eids"]).issubset(set(zinfo["original_eids"])))
                    self.assertEqual(zinfo["anchor_id"], zinfo["anchor_eids"][0])
                self.assertEqual(sorted(covered), list(range(75)))
                self.assertEqual(len(tj["zone_masses_subject"]), len(tj["zones"]))

    def test_patterns_v4_schema_and_rules(self):
        self.assertEqual(self.rc_pat, 0, self.out_pat)
        p = self.patterns
        self.assertIsNotNone(p)
        self.assertEqual(p["schema"], "ti_planner.patterns.v4")
        self.assertEqual(p["zones_schema"], "ti_planner.zones.v4")
        self.assertEqual(len(p["targets"]), 12)
        exp = {"M1_L": ["31", "40"], "DLPFC_L": ["31", "22"], "SMA_L": ["22", "31"]}
        for sid in ("S1", "S2"):
            for t, codes in exp.items():
                e = p["targets"][f"{sid}|{t}"]
                self.assertEqual(e["zone_scope"], f"shallow_{t}")
                self.assertEqual(e["zone_order"], ["main", "secondary"])
                self.assertEqual(e["n_zones"], 2)
                self.assertEqual(e["allowed_zone_patterns"], codes)
                self.assertEqual(e["fallback"], False)
                self.assertAlmostEqual(e["top5_coverage"], 1.0, places=8)
                for code in e["allowed_zone_patterns"]:
                    self.assertEqual(sum(int(c) for c in code), 4)
                    st = e["zone_pattern_stats"][code]
                    self.assertEqual(set(st.keys()), {"seed_count", "ind_freq", "score_weight"})
                cov = sum(e["zone_pattern_stats"][c]["ind_freq"]
                          for c in e["allowed_zone_patterns"]) / e["n_individuals_total"]
                self.assertAlmostEqual(cov, e["top5_coverage"], places=8)
            for t in ("rHC_deep", "lHC_deep", "rAmyg_deep"):
                e = p["targets"][f"{sid}|{t}"]
                self.assertEqual(e["zone_scope"], f"deep_{t}")
                self.assertEqual(e["zone_order"], ["zone0", "zone1", "zone2", "zone3"])
                self.assertEqual(e["n_zones"], 4)
                # synthetic top-5% rows map to 1111 (24) + 3-zone row (8, code 2110
                # under descending zone mass order) reaching 80%; 2-zone 2200 filtered
                self.assertEqual(e["allowed_zone_patterns"], ["1111", "2110"])
                self.assertNotIn("2200", e["allowed_zone_patterns"])
                self.assertFalse(e["fallback"])
                self.assertAlmostEqual(e["top5_coverage"], 0.8, places=8)
                self.assertEqual(e["occupied_zone_min"], 3)
                for code in e["allowed_zone_patterns"]:
                    self.assertEqual(len(code), 4)
                    self.assertEqual(sum(int(c) for c in code), 4)
                    self.assertGreaterEqual(sum(1 for c in code if c != "0"), 3)

    def test_single_subject_fallback_unstable(self):
        ws1 = _make_synthetic_ws(("S1",), ["M1_L", "rHC_deep"])
        rc, out = _run_cli(["infer-prior", "--workspace", ws1, "--phase", "zones"])
        self.assertEqual(rc, 0, out)
        z = json.load(open(os.path.join(ws1, "prior", "zones_v4.json"), encoding="utf-8"))
        self.assertEqual(z["fallback_mode"], "single_subject_unstable")
        self.assertEqual(z["mode"], "single_subject_unstable")
        self.assertEqual(set(z["scopes"]), {"shallow_M1_L", "deep_rHC_deep"})
        for sc in z["scopes"].values():
            self.assertEqual(sc["diagnostics"]["fallback_mode"], "single_subject_unstable")
            self.assertIsNone(sc["diagnostics"]["bootstrap_ari"])
        self.assertEqual(self.zones["scopes"]["deep_rHC_deep"]["k"], 4)

if __name__ == "__main__":
    unittest.main()
