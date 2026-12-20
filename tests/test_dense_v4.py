# -*- coding: utf-8 -*-
import json
import math
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.planning.dense import (  # noqa: E402
    allocate_zone_quotas, generate_dense_v4_for_subject,
    validate_dense_v4_config, validate_zones_subject_v4,
)

try:
    import numpy as np
    import scipy  # noqa: F401
    HAS_GEO_DEPS = True
except Exception:
    HAS_GEO_DEPS = False


def _icosphere(subdiv=4, radius=100.0):
    import numpy as np
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
             (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    faces = [tuple(f) for f in faces]
    for _ in range(subdiv):
        cache = {}
        new_faces = []

        def mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    V = np.asarray(verts, dtype=np.float64) * float(radius)
    return V, np.asarray(faces, dtype=np.int64)


def _write_binary_stl(path, verts, faces):
    with open(path, "wb") as f:
        f.write(b"ti_planner test sphere".ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        for tri in faces:
            p = verts[tri]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            nn = float(np.linalg.norm(n))
            if nn > 0:
                n = n / nn
            f.write(struct.pack("<12fH", n[0], n[1], n[2],
                                p[0, 0], p[0, 1], p[0, 2],
                                p[1, 0], p[1, 1], p[1, 2],
                                p[2, 0], p[2, 1], p[2, 2], 0))


def _spread_anchors(pos, eids, n=3):
    import numpy as np
    best = None
    best_score = -1.0
    combo = []
    for i in range(len(eids)):
        for j in range(i + 1, len(eids)):
            for k in range(j + 1, len(eids)):
                a, b, c = eids[i], eids[j], eids[k]
                d = (np.linalg.norm(pos[a] - pos[b]) + np.linalg.norm(pos[a] - pos[c])
                     + np.linalg.norm(pos[b] - pos[c]))
                if d > best_score:
                    best_score = d
                    best = [int(a), int(b), int(c)]
    return best


def _cluster_positions():
    import numpy as np
    dirs = np.array([
        [0.0, 0.0, 1.0],
        [0.95, 0.1, 0.3],
        [-0.95, 0.1, 0.3],
        [0.0, 0.95, -0.3],
        [0.0, -0.95, -0.3],
    ], dtype=np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rng = np.random.default_rng(11)
    pos = np.zeros((75, 3), dtype=np.float64)
    for c in range(5):
        cdir = dirs[c]
        u = np.cross(cdir, [0.0, 0.0, 1.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(cdir, [1.0, 0.0, 0.0])
        u = u / np.linalg.norm(u)
        v = np.cross(cdir, u)
        # points spread on a cap (angular radius ~26 deg) around cluster center
        for j in range(15):
            rad = 0.45 * math.sqrt((j + 0.5) / 15.0)
            ang = 2.0 * math.pi * ((j * 0.61803398875) % 1.0)
            d = (math.cos(rad) * cdir
                 + math.sin(rad) * (math.cos(ang) * u + math.sin(ang) * v))
            d = d + rng.normal(scale=0.01, size=3)
            d = d / np.linalg.norm(d)
            pos[c * 15 + j] = d * 100.0
    return pos


class TestDenseV4ValidationAndQuota(unittest.TestCase):
    def test_quota_allocation(self):
        q, info = allocate_zone_quotas([0.841, 0.159], total=12, min_q=4)
        self.assertEqual(q, [8, 4])
        self.assertEqual(sum(q), 12)
        self.assertEqual(info["min_q_effective"], 4)
        self.assertFalse(info["min_q_constraint_binding"])
        q2, _ = allocate_zone_quotas([0.605, 0.395], total=12, min_q=4)
        self.assertEqual(q2, [7, 5])
        self.assertEqual(sum(q2), 12)
        # deep K=4 with Q=12 cannot honor min_q=4 -> documented effective floor 3
        q3, info3 = allocate_zone_quotas([0.4, 0.3, 0.2, 0.1], total=12, min_q=4)
        self.assertEqual(q3, [3, 3, 3, 3])
        self.assertEqual(sum(q3), 12)
        self.assertEqual(info3["min_q_effective"], 3)
        self.assertTrue(info3["min_q_constraint_binding"])
        self.assertIn("impossible", info3["min_q_note"])
        # deterministic tie and normalization
        q4, _ = allocate_zone_quotas([2.0, 2.0], total=12, min_q=4)
        self.assertEqual(q4, [6, 6])
        q5, _ = allocate_zone_quotas([0.0, 0.0], total=6, min_q=4)
        self.assertEqual(q5, [3, 3])
        with self.assertRaises(ValueError):
            allocate_zone_quotas([0.5, 0.5], total=1)

    def test_old_schema_rejected(self):
        with self.assertRaises(ValueError) as cm:
            validate_dense_v4_config({"sid": "S1", "targets": {}}, "old.json")
        self.assertIn("v4", str(cm.exception))
        self.assertIn("重新生成", str(cm.exception))
        with self.assertRaises(ValueError):
            validate_zones_subject_v4({"targets": {"M1_L": {"hotspot_ids": [1, 2, 3]}}})
        validate_dense_v4_config({"schema": "ti_planner.dense.v4"})
        validate_zones_subject_v4({"schema": "ti_planner.zones_subject.v4"})


@unittest.skipUnless(HAS_GEO_DEPS, "numpy/scipy unavailable")
class TestDenseV4Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.V, cls.F = _icosphere(4, 100.0)
        cls.pos = _cluster_positions()

    def _make_fixtures(self, tmp, d_min=12.0, r_band=45.0):
        feat = os.path.join(tmp, "features.npz")
        names = [f"E{i}" for i in range(75)]
        np.savez(feat, electrode_pos=self.pos.astype(np.float32),
                 electrode_names=np.asarray(names))
        skin = os.path.join(tmp, "skin.stl")
        _write_binary_stl(skin, self.V, self.F)
        aM0 = _spread_anchors(self.pos, list(range(0, 15)))
        aM1 = _spread_anchors(self.pos, list(range(30, 45)))
        zones_subject = {
            "schema": "ti_planner.zones_subject.v4", "sid": "T1",
            "target_order": ["M1_L", "rHC_deep"],
            "targets": {
                "M1_L": {
                    "zone_scope": "shallow_M1_L", "n_zones": 2,
                    "zone_order": ["main", "secondary"],
                    "zone_masses_subject": [0.70, 0.30],
                    "zone_masses_template": [0.70, 0.30],
                    "mass_source": "subject_top5_slot_freq",
                    "top5_slot_freq": {str(i): (1 if i <= 34 else 0) for i in range(75)},
                    "zones": [
                        {"zone_idx": 0, "zone_name": "main",
                         "original_eids": list(range(0, 30)), "anchor_eids": aM0,
                         "anchor_names": [names[e] for e in aM0]},
                        {"zone_idx": 1, "zone_name": "secondary",
                         "original_eids": list(range(30, 75)), "anchor_eids": aM1,
                         "anchor_names": [names[e] for e in aM1]},
                    ],
                },
                "rHC_deep": {
                    "zone_scope": "deep_rHC_deep", "n_zones": 4,
                    "zone_order": ["zone0", "zone1", "zone2", "zone3"],
                    "zone_masses_subject": [0.4, 0.3, 0.2, 0.1],
                    "zone_masses_template": [0.4, 0.3, 0.2, 0.1],
                    "mass_source": "subject_top5_slot_freq",
                    "zones": [
                        {"zone_idx": 0, "zone_name": "zone0",
                         "original_eids": list(range(0, 15)),
                         "anchor_eids": _spread_anchors(self.pos, list(range(0, 15)))},
                        {"zone_idx": 1, "zone_name": "zone1",
                         "original_eids": list(range(15, 30)),
                         "anchor_eids": _spread_anchors(self.pos, list(range(15, 30)))},
                        {"zone_idx": 2, "zone_name": "zone2",
                         "original_eids": list(range(30, 45)),
                         "anchor_eids": _spread_anchors(self.pos, list(range(30, 45)))},
                        {"zone_idx": 3, "zone_name": "zone3",
                         "original_eids": list(range(45, 75)),
                         "anchor_eids": _spread_anchors(self.pos, list(range(45, 60)))},
                    ],
                },
            },
        }
        patterns = {
            "schema": "ti_planner.patterns.v4",
            "_test_params": {"d_min": d_min, "r_band": r_band},
            "targets": {
                "T1|M1_L": {"zone_scope": "shallow_M1_L", "n_zones": 2,
                            "zone_order": ["main", "secondary"],
                            "allowed_zone_patterns": ["31", "40"]},
                "T1|rHC_deep": {"zone_scope": "deep_rHC_deep", "n_zones": 4,
                                "zone_order": ["zone0", "zone1", "zone2", "zone3"],
                                "allowed_zone_patterns": ["1111", "2101"]},
            },
        }
        return feat, skin, zones_subject, patterns

    def test_generate_dense_v4_synthetic_geometry(self):
        tmp = tempfile.mkdtemp()
        feat, skin, zones_subject, patterns = self._make_fixtures(tmp)
        out_dir = os.path.join(tmp, "dense")
        cfg = generate_dense_v4_for_subject(
            "T1", zones_subject, patterns, feat, skin, out_dir,
            target_order=["M1_L", "rHC_deep"], dense_total_per_target=12, min_q=4,
            n_anchor=3, d_min=12.0, r_band=45.0, margin=5.0)
        self.assertEqual(cfg["schema"], "ti_planner.dense.v4")
        self.assertEqual(cfg["dense_total_per_target"], 12)
        self.assertEqual(cfg["n_orig"], 75)
        self.assertTrue(cfg["assertions"]["global_min_center_dist_ok"])
        self.assertGreaterEqual(cfg["global_min_center_dist_mm"], 12.0 - 1e-4)
        self.assertTrue(cfg["assertions"]["capacity_satisfies_all_allowed_patterns"])
        self.assertTrue(cfg["assertions"]["zone_pool_covers_and_disjoint_per_target"])
        self.assertTrue(cfg["assertions"]["shallow_hotspot_partition_disjoint"])
        # shallow revision: compact hotspots + v3-adaptive main dense + 1..2 secondary dense
        tm = cfg["targets"]["M1_L"]
        self.assertEqual(tm["zone_scope"], "shallow_M1_L")
        self.assertEqual(tm["sampling_policy"], "shallow_hotspot_bg_0.3")
        self.assertAlmostEqual(tm["p_background_secondary"], 0.3)
        self.assertEqual(tm["dense_budget_mode"], "v3_adaptive_hotspot")
        self.assertIsNone(tm["dense_total_per_target"])
        z0, z1 = tm["zones"]
        self.assertIsNone(z0["quota"])
        self.assertEqual(z1["quota"], 2)
        self.assertEqual(z0["quota_mode"], "v3_adaptive")
        self.assertEqual(z1["quota_mode"], "cap2_min1")
        self.assertGreaterEqual(z0["n_dense_target_placed"], 1)
        self.assertGreaterEqual(z1["n_dense_target_placed"], 1)
        self.assertLessEqual(z1["n_dense_target_placed"], 2)
        self.assertEqual(tm["n_dense_target"], z0["n_dense_target_placed"] + z1["n_dense_target_placed"])
        self.assertEqual(tm["n_dense_control"], tm["n_dense_target"])
        self.assertEqual(tm["req_max_count_by_zone"], [4, 1])
        # compact hotspots = existing zone partition ∩ prior support (freq>0)
        self.assertEqual(z0["hotspot_original_eids"], list(range(0, 30)))
        self.assertEqual(z1["hotspot_original_eids"], list(range(30, 35)))
        self.assertEqual(z0["original_eids"], list(range(0, 30)))
        self.assertEqual(z1["original_eids"], list(range(30, 75)))
        self.assertEqual(z0["background_eids"], [])
        self.assertEqual(z1["background_eids"], list(range(35, 75)))
        tm_d = cfg["targets"]["rHC_deep"]
        self.assertEqual(tm_d["sampling_policy"], "uniform_zone")
        self.assertEqual(tm_d["quota_info"]["quotas"], [3, 3, 3, 3])
        self.assertEqual(tm_d["req_max_count_by_zone"], [2, 1, 1, 1])
        self.assertEqual(tm_d["n_dense_target"], 12)
        self.assertEqual(tm_d["n_dense_control"], 12)
        self.assertEqual(cfg["n_dense_target_total"], tm["n_dense_target"] + 12)
        self.assertEqual(cfg["n_dense_control_total"], tm["n_dense_control"] + 12)
        self.assertEqual(cfg["n_elec_total"],
                         75 + cfg["n_dense_target_total"] + cfg["n_dense_control_total"])
        # pool coverage / disjoint / capacity assertions + electrode zone assignments
        by_eid = {int(e["eid"]): e for e in cfg["electrodes"]}
        for target in ("M1_L", "rHC_deep"):
            tc = cfg["targets"][target]
            union = []
            for z in tc["zones"]:
                pe = z["zone_pool_eids"]
                self.assertEqual(pe, sorted(list(z["original_eids"]) + list(z["dense_target_ids"])))
                self.assertGreaterEqual(z["capacity"], z["req_max_count"])
                self.assertTrue(z["capacity_ok"])
                self.assertEqual(len(z["anchor_eids"]), 3)
                self.assertTrue(set(z["anchor_eids"]).issubset(set(z["original_eids"])))
                self.assertEqual(len(z["anchor_names"]), 3)
                # dense target points belong to their generating zone and zone pool
                for eid in z["dense_target_ids"]:
                    e = by_eid[eid]
                    self.assertEqual(e["target"], target)
                    self.assertEqual(e["zone_idx"], z["zone_idx"])
                    self.assertEqual(e["zone_scope"], tc["zone_scope"])
                    self.assertEqual(e["region"], "target_dense")
                    self.assertEqual(e["hotspot"], 1)
                    self.assertEqual(e["control"], 0)
                    self.assertIn(eid, z["zone_pool_eids"])
                for eid in z["dense_control_ids"]:
                    e = by_eid[eid]
                    self.assertEqual(e["region"], "control_dense")
                    self.assertEqual(e["control"], 1)
                    self.assertNotIn(eid, z["zone_pool_eids"])
                union.extend(pe)
            self.assertEqual(len(union), len(set(union)))
            self.assertEqual(sorted(union), sorted(list(range(75)) + list(tc["dense_target_ids"])))
        for eid in range(75):
            e = by_eid[eid]
            self.assertEqual(e["region"], "original")
            self.assertEqual(set(e["zone_assignments"].keys()), {"M1_L", "rHC_deep"})
            self.assertEqual(e["zone_assignments"]["M1_L"], 0 if eid < 30 else 1)
            self.assertEqual(e["zone_assignments"]["rHC_deep"],
                             0 if eid < 15 else 1 if eid < 30 else 2 if eid < 45 else 3)
        for fn in (f"ALL_T1_dense_config.json", "ALL_T1_dense_audit.json",
                   "ALL_T1_dense_electrodes.csv", "patterns_v4_capacity_check.json"):
            self.assertTrue(os.path.exists(os.path.join(out_dir, fn)), fn)
        with open(os.path.join(out_dir, "ALL_T1_dense_audit.json"), encoding="utf-8") as f:
            audit = json.load(f)
        self.assertEqual(audit["schema"], "ti_planner.dense_audit.v4")
        self.assertTrue(audit["assertions"]["zone_pool_covers_and_disjoint_per_target"])
        self.assertTrue(audit["assertions"]["all_target_quotas_met"])
        with open(os.path.join(out_dir, "patterns_v4_capacity_check.json"), encoding="utf-8") as f:
            cc = json.load(f)
        self.assertEqual(cc["schema"], "ti_planner.patterns_capacity_check.v4")
        self.assertTrue(cc["all_ok"])
        self.assertEqual(cc["stage"], "post_dense_final_zone_pool")
        # old schema rejected on load paths
        with self.assertRaises(ValueError):
            validate_dense_v4_config({"schema": "ti_planner.dense.v3"})
        bad_patterns = dict(patterns, schema="ti_planner.patterns.v2")
        with self.assertRaises(ValueError):
            generate_dense_v4_for_subject("T1", zones_subject, bad_patterns, feat, skin,
                                          out_dir, target_order=["M1_L"])


if __name__ == "__main__":
    unittest.main()
