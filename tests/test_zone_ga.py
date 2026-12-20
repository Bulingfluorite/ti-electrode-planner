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
from ti_planner.optimization.ga import (  # noqa: E402
    build_shallow_zone_sampling, repair_population_zone, reproduce, run_stage1,
    sample_population_any, sample_population_zone,
)
from ti_planner.core.io_utils import read_csv  # noqa: E402
from ti_planner.planning.patterns import parse_pattern, parse_zone_patterns  # noqa: E402

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False


class FakeEv:
    def __init__(self, sid="S1", target="M1_L", total=4.0, n_el=11):
        self.sid, self.target, self.total = sid, target, float(total)
        self.n_el = int(n_el)
        self.pool_eids = list(range(self.n_el))
        self.eps = 0.1
        self.lam = 100.0
        self.pattern = "prior_v4"
        self.meta = {}

    def _score(self, montages):
        rows = []
        for mt in montages:
            s = 0.5 + 0.01 * float(sum(int(x) * (k + 1) for k, x in enumerate(mt))) / self.n_el
            rows.append(s)
        return np.asarray(rows, dtype=np.float64)

    def eval_scan_fast(self, montages, currents):
        sc = self._score(montages)
        M = len(sc)
        c = float(currents[len(currents) // 2])
        return {"i1": np.full(M, c), "i2": np.full(M, self.total - c),
                "score": sc, "e_roi": sc, "v_off_vox": np.zeros(M),
                "best_current_index": np.full(M, len(currents) // 2, dtype=int)}

    def raw_metrics_batch(self, montages, i1, i2):
        sc = self._score(montages)
        return {"e_roi": sc, "coverage": np.full(len(sc), 0.5),
                "v_off_vox": np.zeros(len(sc)), "v_off_surf": np.zeros(len(sc))}


def _occ(row, zone_of):
    counts = [0] * len(set(zone_of.values()))
    for k in ("e0", "e1", "e2", "e3"):
        counts[zone_of[int(row[k])]] += 1
    return counts


@unittest.skipUnless(HAS_NUMPY, "numpy unavailable")
class TestZoneGAOperators(unittest.TestCase):
    def test_sample_population_zone(self):
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        zone_of = {x: 0 for x in pools[0]}
        zone_of.update({x: 1 for x in pools[1]})
        spec = parse_zone_patterns("31,22,40", 2, zone_names=("main", "secondary"))
        rng = np.random.default_rng(42)
        pop = sample_population_zone(rng, 80, spec, pools)
        self.assertEqual(pop.shape, (80, 4))
        allowed = {tuple(p) for p in spec.allowed_patterns}
        seen = set()
        for row in pop:
            e = [int(x) for x in row]
            self.assertEqual(len(set(e)), 4)
            counts = [0, 0]
            for x in e:
                self.assertIn(x, zone_of)
                counts[zone_of[x]] += 1
            self.assertIn(tuple(counts), allowed)
            seen.add(tuple(counts))
        self.assertEqual(seen, allowed)  # shuffled slots / all patterns exercised

    def test_repair_population_zone(self):
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        spec = parse_zone_patterns("31,40", 2, zone_names=("main", "secondary"))
        pop = np.asarray([
            [0, 1, 2, 6],       # valid 31 -> must be preserved
            [0, 1, 2, 3],       # valid 40 -> must be preserved
            [0, 0, 1, 6],       # duplicate -> repaired
            [6, 7, 8, 9],       # 04 not allowed -> repaired
            [0, 1, 6, 7],       # 22 not allowed -> repaired
            [-1, 20, 2, 6],     # out of range -> repaired
        ], dtype=np.int64)
        rng = np.random.default_rng(7)
        out = repair_population_zone(pop, rng, spec, pools, spec.allowed_patterns)
        np.testing.assert_array_equal(out[0], pop[0])
        np.testing.assert_array_equal(out[1], pop[1])
        allowed = {tuple(p) for p in spec.allowed_patterns}
        for row in out:
            e = [int(x) for x in row]
            self.assertEqual(len(set(e)), 4)
            counts = [sum(1 for x in e if x in pools[0]), sum(1 for x in e if x in pools[1])]
            self.assertEqual(sum(counts), 4)
            self.assertIn(tuple(counts), allowed)

    def test_reproduce_keeps_feasible(self):
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        spec = parse_zone_patterns("31,40", 2, zone_names=("main", "secondary"))
        rng = np.random.default_rng(11)
        pop = sample_population_zone(rng, 100, spec, pools)
        fit = rng.random(100)
        for _ in range(5):
            new = reproduce(pop, fit, rng, 11, spec, pools, spec.allowed_patterns)
            self.assertEqual(new.shape, (100, 4))
            allowed = {tuple(p) for p in spec.allowed_patterns}
            for row in new:
                e = [int(x) for x in row]
                self.assertEqual(len(set(e)), 4)
                counts = (sum(1 for x in e if x < 6), sum(1 for x in e if x >= 6))
                self.assertIn(counts, allowed)
            fit = rng.random(100)
            pop = new
        # unconstrained any path
        pop_a = sample_population_any(rng, 30, 75)
        self.assertEqual(pop_a.shape, (30, 4))
        self.assertTrue(all(len(set(int(x) for x in r)) == 4 for r in pop_a))

    def test_shallow_background_sampling_30pct_and_repair(self):
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        spec = parse_zone_patterns("31", 2, zone_names=("main", "secondary"))
        sampler = {
            "policy": "shallow_hotspot_bg_0.3", "active_zone": 1,
            "p_background": 0.3,
            "hotspot_local_indices": [6, 7, 8],
            "background_local_indices": [9, 10],
        }
        rng = np.random.default_rng(123)
        pop = sample_population_zone(rng, 4000, spec, pools, zone_sampling=sampler)
        bg_count = 0
        for row in pop:
            e = [int(x) for x in row]
            self.assertEqual(len(set(e)), 4)
            self.assertEqual(sum(1 for x in e if x < 6), 3)
            self.assertEqual(sum(1 for x in e if x >= 6), 1)
            z1 = [x for x in e if x >= 6][0]
            self.assertIn(z1, [6, 7, 8, 9, 10])
            if z1 in (9, 10):
                bg_count += 1
        frac = bg_count / float(len(pop))
        self.assertGreater(frac, 0.25)
        self.assertLess(frac, 0.35)
        # repair fills invalid rows using the same sampler and keeps 31 valid
        bad = np.asarray([[0, 1, 9, 9], [6, 7, 8, 9], [0, 1, 2, 3],
                          [0, 1, 2, 9], [0, 1, 2, 6]], dtype=np.int64)
        rng2 = np.random.default_rng(5)
        out = repair_population_zone(bad, rng2, spec, pools, spec.allowed_patterns,
                                     zone_sampling=sampler)
        np.testing.assert_array_equal(out[3], bad[3])  # valid 31 with background kept
        np.testing.assert_array_equal(out[4], bad[4])  # valid 31 with hotspot kept
        for row in out:
            e = [int(x) for x in row]
            self.assertEqual(len(set(e)), 4)
            self.assertEqual(sum(1 for x in e if x < 6), 3)
            self.assertEqual(sum(1 for x in e if x >= 6), 1)
        # reproduce with sampler keeps feasible zone counts
        fit = rng2.random(len(out))
        new = reproduce(out, fit, rng2, 11, spec, pools, spec.allowed_patterns,
                        zone_sampling=sampler)
        for row in new:
            e = [int(x) for x in row]
            self.assertEqual(len(set(e)), 4)
            self.assertEqual(sum(1 for x in e if x < 6), 3)
            self.assertEqual(sum(1 for x in e if x >= 6), 1)

    def test_build_shallow_zone_sampling_from_dense_block(self):
        tc = {"sampling_policy": "shallow_hotspot_bg_0.3", "p_background_secondary": 0.3}
        zones = [
            {"zone_idx": 0, "zone_pool_eids": [0, 1, 2, 3, 4, 5], "background_eids": []},
            {"zone_idx": 1, "zone_pool_eids": [6, 7, 8, 9, 10], "background_eids": [9, 10]},
        ]
        pool_eids = list(range(11))
        pool_index = {e: i for i, e in enumerate(pool_eids)}
        zpi = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        zs = build_shallow_zone_sampling(tc, zones, pool_eids, pool_index, zpi)
        self.assertEqual(zs["policy"], "shallow_hotspot_bg_0.3")
        self.assertEqual(zs["active_zone"], 1)
        self.assertAlmostEqual(zs["p_background"], 0.3)
        self.assertEqual(zs["background_local_indices"], [9, 10])
        self.assertEqual(zs["hotspot_local_indices"], [6, 7, 8])
        self.assertIsNone(build_shallow_zone_sampling({"sampling_policy": "uniform_zone"},
                                                      zones, pool_eids, pool_index, zpi))


@unittest.skipUnless(HAS_NUMPY, "numpy unavailable")
class TestZoneStage1AndMeta(unittest.TestCase):
    def _run(self, spec, pools, pool_eids, zone_names, zone_scope, target="M1_L", gens=2,
             zone_sampling=None):
        tmp = tempfile.mkdtemp()
        ev = FakeEv(target=target, n_el=len(pool_eids))
        opts = {
            "pattern": spec, "pool_eids": pool_eids,
            "zone_pool_indices": pools,
            "feasible_zone_patterns": (list(spec.allowed_patterns) if spec.constrained else []),
            "zone_names": zone_names, "zone_scope": zone_scope,
            "zone_pool_eids": [[int(pool_eids[i]) for i in sorted(p)] for p in pools],
            "zone_sampling": zone_sampling,
            "early_stop": {}, "gens_limit": gens, "stage1_grid": "ga21",
            "seed_indices": [0], "base_seed": 20261218,
        }
        rows, meta = run_stage1(ev, tmp, 0, 1, opts)
        return tmp, rows, meta

    def test_shallow_zone_stage1_csv_and_meta(self):
        spec = parse_zone_patterns("31,40", 2, zone_names=("main", "secondary"))
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        tmp, rows, meta = self._run(spec, pools, list(range(11)), ("main", "secondary"),
                                    "shallow_M1_L", target="M1_L")
        self.assertEqual(len(rows), 100)
        pop = read_csv(os.path.join(tmp, "stage1_population.csv"))
        self.assertEqual(len(pop), 100)
        header = set(pop[0].keys())
        for col in ("zone_pattern", "zone_occupancy", "zone_ids", "n_zones_used",
                    "n_dense_used", "elec4_gid", "canonical_montage_gid"):
            self.assertIn(col, header)
        for old_col in ("pattern_mask", "n_in_region"):
            self.assertNotIn(old_col, header)
        zone_of = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1}
        allowed = {"31", "40"}
        for r in pop:
            e = [int(r[k]) for k in ("e0", "e1", "e2", "e3")]
            self.assertEqual(len(set(e)), 4)
            counts = _occ(r, zone_of)
            code = "".join(str(c) for c in counts)
            self.assertIn(code, allowed)
            self.assertEqual(r["zone_pattern"], code)
            self.assertEqual(r["zone_occupancy"], "-".join(str(c) for c in counts))
            self.assertEqual(r["zone_ids"], ",".join(str(zone_of[x]) for x in e))
            self.assertEqual(int(r["n_zones_used"]), sum(1 for c in counts if c > 0))
        self.assertEqual(meta["pattern_mode"], "zone_occupancy")
        self.assertEqual(meta["pattern"], "prior_v4")
        self.assertEqual(meta["zone_names"], ["main", "secondary"])
        self.assertEqual(meta["n_zones"], 2)
        self.assertEqual(meta["zone_scope"], "shallow_M1_L")
        self.assertEqual(meta["pattern_allowed_zone_patterns"], ["31", "40"])
        self.assertEqual(set(meta["feasible_zone_patterns"]), allowed)
        self.assertEqual(meta["zone_pool_sizes"], [6, 5])
        self.assertEqual(meta["zone_pool_eids"], [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        for old_key in ("pattern_allowed_masks", "feasible_masks", "region_eids",
                        "region_pool_indices"):
            self.assertNotIn(old_key, meta)
        self.assertEqual(meta["ga_last_gen_best"]["zone_pattern"] in allowed, True)
        # seed formula / fixed operators unchanged
        self.assertEqual(meta["seeds"][0]["seed"], 20261218 + 1000 * 0 + 17 * 0)
        self.assertEqual(meta["operators"]["mutation_probability"], 0.4)
        self.assertEqual(meta["operators"]["elit_ratio"], 0.05)

    def test_shallow_sampling_stage1_background_columns_and_meta(self):
        spec = parse_zone_patterns("31", 2, zone_names=("main", "secondary"))
        pools = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        sampler = {
            "policy": "shallow_hotspot_bg_0.3", "active_zone": 1,
            "p_background": 0.3,
            "hotspot_local_indices": [6, 7, 8],
            "background_local_indices": [9, 10],
            "hotspot_eids": [6, 7, 8], "background_eids": [9, 10],
        }
        tmp, rows, meta = self._run(spec, pools, list(range(11)), ("main", "secondary"),
                                    "shallow_M1_L", target="M1_L", gens=2,
                                    zone_sampling=sampler)
        pop = read_csv(os.path.join(tmp, "stage1_population.csv"))
        self.assertEqual(len(pop), 100)
        self.assertIn("n_background_used", pop[0])
        bg_used = 0
        for r in pop:
            gids = [int(r[k + "_gid"]) for k in ("e0", "e1", "e2", "e3")]
            exp_bg = sum(1 for g in gids if g in (9, 10))
            self.assertEqual(int(r["n_background_used"]), exp_bg)
            self.assertEqual(r["zone_pattern"], "31")
            bg_used += exp_bg
        self.assertGreater(bg_used, 0)
        self.assertEqual(meta["zone_sampling_policy"], "shallow_hotspot_bg_0.3")
        self.assertAlmostEqual(meta["p_background_secondary"], 0.3)
        self.assertEqual(meta["zone_sampling"]["active_zone"], 1)
        self.assertEqual(meta["zone_sampling"]["background_eids"], [9, 10])
        self.assertEqual(meta["zone_sampling"]["hotspot_eids"], [6, 7, 8])
        hist = read_csv(os.path.join(tmp, "stage1_history.csv"))
        self.assertIn("best_n_background_used", hist[0])

    def test_deep_zone_stage1_csv_and_meta(self):
        spec = parse_zone_patterns("1111,2101", 4,
                                   zone_names=("zone0", "zone1", "zone2", "zone3"))
        pools = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
        tmp, rows, meta = self._run(spec, pools, list(range(16)),
                                    ("zone0", "zone1", "zone2", "zone3"),
                                    "deep_rHC_deep", target="rHC_deep", gens=2)
        pop = read_csv(os.path.join(tmp, "stage1_population.csv"))
        zone_of = {i: i // 4 for i in range(16)}
        for r in pop:
            counts = _occ(r, zone_of)
            code = "".join(str(c) for c in counts)
            self.assertIn(code, {"1111", "2101"})
            self.assertEqual(r["zone_pattern"], code)
            self.assertGreaterEqual(int(r["n_zones_used"]), 3)
            self.assertEqual(int(r["n_dense_used"]), 0)  # pool indices < 75 gids
        self.assertEqual(meta["n_zones"], 4)
        self.assertEqual(meta["zone_scope"], "deep_rHC_deep")
        self.assertEqual(meta["pattern_allowed_zone_patterns"], ["1111", "2101"])
        self.assertEqual(meta["zone_pool_sizes"], [4, 4, 4, 4])
        self.assertEqual(len(meta["zone_pool_eids"]), 4)

    def test_any_unconstrained_stage1_regression(self):
        spec = parse_pattern("any")
        pools = []
        tmp, rows, meta = self._run(spec, pools, list(range(75)), [], None,
                                    target="M1_L", gens=1)
        pop = read_csv(os.path.join(tmp, "stage1_population.csv"))
        self.assertEqual(len(pop), 100)
        header = set(pop[0].keys())
        for col in ("zone_pattern", "zone_occupancy", "zone_ids", "n_zones_used"):
            self.assertIn(col, header)
        self.assertNotIn("pattern_mask", header)
        self.assertNotIn("n_in_region", header)
        for r in pop:
            e = [int(r[k]) for k in ("e0", "e1", "e2", "e3")]
            self.assertEqual(len(set(e)), 4)
            self.assertEqual(r["zone_pattern"], "")
            self.assertEqual(int(r["n_zones_used"]), 0)
        self.assertEqual(meta["pattern_mode"], "unconstrained")
        self.assertEqual(meta["zone_names"], [])
        self.assertEqual(meta["n_zones"], 0)
        self.assertIsNone(meta["zone_scope"])
        self.assertEqual(meta["pattern_allowed_zone_patterns"], [])
        self.assertEqual(meta["feasible_zone_patterns"], [])
        self.assertEqual(meta["zone_pool_sizes"], [])
        self.assertEqual(meta["zone_pool_eids"], [])
        for old_key in ("pattern_allowed_masks", "feasible_masks"):
            self.assertNotIn(old_key, meta)


class TestRunGaCLIMigration(unittest.TestCase):
    def _run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = main(argv)
        return rc, buf.getvalue()

    def test_old_allowed_masks_and_prior_v2_rejected(self):
        ws = tempfile.mkdtemp()
        rc, out = self._run_cli([
            "run-ga", "--workspace", ws, "--sid", "S1", "--target", "M1_L",
            "--allowed-masks", "1110,1101", "--pattern", "prior_v2",
        ])
        self.assertEqual(rc, 2)
        self.assertIn("prior_v4", out)
        rc2, out2 = self._run_cli([
            "run-ga", "--workspace", ws, "--sid", "S1", "--target", "M1_L",
            "--pattern", "prior_v2",
        ])
        self.assertEqual(rc2, 2)
        self.assertIn("prior_v4", out2)
        rc3, out3 = self._run_cli([
            "run-ga", "--workspace", ws, "--sid", "S1", "--target", "M1_L",
            "--pattern", "three_in_one_out",
        ])
        self.assertEqual(rc3, 2)
        self.assertIn("prior_v4", out3)


if __name__ == "__main__":
    unittest.main()
