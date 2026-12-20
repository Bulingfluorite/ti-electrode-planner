# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import numpy as np  # noqa: E402

from ti_planner.optimization.ga import (  # noqa: E402
    AALVoxelEvaluator, build_aal_row_map, ga21_grid,
)

try:
    import torch  # noqa: F401
    import h5py  # noqa: F401
    HAS_DEPS = True
except Exception:
    HAS_DEPS = False


def _ti_ref(F1, F2):
    """Numpy mirror of ga.ti_envelope (Grossman max-TI)."""
    n1 = np.sqrt((F1 * F1).sum(-1))
    n2 = np.sqrt((F2 * F2).sum(-1))
    sw = n2 > n1
    a = np.where(sw[..., None], F2, F1)
    b = np.where(sw[..., None], F1, F2)
    n1 = np.sqrt((a * a).sum(-1))
    n2 = np.sqrt((b * b).sum(-1))
    dot = (a * b).sum(-1)
    b = np.where((dot < 0)[..., None], -b, b)
    dot = (a * b).sum(-1)
    cosv = dot / np.maximum(n1 * n2, 1e-12)
    diff = a - b
    d = np.sqrt((diff * diff).sum(-1))
    cross = np.cross(b, diff)
    cr = np.sqrt((cross * cross).sum(-1))
    ti = 2.0 * cr / np.maximum(d, 1e-12)
    short = n2 <= n1 * cosv
    ti = np.where(short, 2.0 * n2, ti)
    ti = np.nan_to_num(ti, nan=0.0, posinf=0.0, neginf=0.0)
    return ti


class TestAALRowMap(unittest.TestCase):
    def test_row_map(self):
        self.assertEqual(build_aal_row_map([0, 74, 75, 76], [76, 75], 77),
                         [0, 74, 76, 75])
        self.assertEqual(build_aal_row_map([0, 1, 2, 3], [], 75), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            build_aal_row_map([75], [], 75)
        with self.assertRaises(ValueError):
            build_aal_row_map([77], [76, 75], 77)
        with self.assertRaises(ValueError):
            build_aal_row_map([0], [75, 75], 77)


@unittest.skipUnless(HAS_DEPS, "torch/h5py unavailable")
class TestAALVoxelEvaluator(unittest.TestCase):
    def setUp(self):
        import h5py
        self.tmp = tempfile.mkdtemp()
        self.vox = os.path.join(self.tmp, "ext_voxel.h5")
        self.labels = os.path.join(self.tmp, "S1_aal3v1.npz")
        rng = np.random.default_rng(123)
        self.n_vox = 12
        self.E = rng.normal(scale=150.0, size=(76, self.n_vox, 3)).astype(np.float32)
        with h5py.File(self.vox, "w") as f:
            f.create_dataset("E", data=self.E)
            f.attrs["dense_eids"] = np.asarray([75], dtype=np.int64)
        lab = np.asarray([1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0], dtype=np.int64)
        np.savez(self.labels, labels=lab)
        self.pool = [0, 1, 2, 3, 75]
        self.rows = [0, 1, 2, 3, 75]
        self.eps = 0.0
        self.lam = 100.0
        self.total = 4.0
        self.ev = AALVoxelEvaluator(
            "S1", "M1_L", self.total, self.pool, self.vox, self.labels,
            self.eps, self.lam, device="cpu", pattern="prior_v4")
        self.montages = [[0, 1, 2, 3], [1, 2, 3, 4], [0, 2, 1, 4]]
        self.currents = ga21_grid(4.0)

    def _manual(self, montage, i1, i2):
        E = self.E.astype(np.float64)
        r = self.rows
        p1 = E[r[montage[0]]] - E[r[montage[1]]]
        p2 = E[r[montage[2]]] - E[r[montage[3]]]
        ti = _ti_ref(p1 * (i1 * 1e-3), p2 * (i2 * 1e-3))
        roi = ti[:4]
        off = ti[4:]
        e_roi = roi.mean()
        cov = (roi >= 0.2).mean()
        v_off = (off >= 0.2).sum() / float(self.n_vox)
        score = e_roi - self.lam * max(0.0, v_off - self.eps)
        return score, e_roi, cov, v_off

    def test_metrics_and_scan(self):
        ev = self.ev
        self.assertEqual(ev.n_el, 5)
        self.assertEqual(ev.n_vox_total, self.n_vox)
        self.assertEqual(ev.n_roi, 4)
        self.assertEqual(ev.n_vox_off, 8)
        # raw metrics at a fixed current
        i1 = np.full(len(self.montages), 2.0)
        i2 = self.total - i1
        raw = ev.raw_metrics_batch(self.montages, i1, i2)
        for m, mt in enumerate(self.montages):
            sc, e, cov, vo = self._manual(mt, 2.0, 2.0)
            self.assertAlmostEqual(raw["e_roi"][m], e, places=5)
            self.assertAlmostEqual(raw["coverage"][m], cov, places=5)
            self.assertAlmostEqual(raw["v_off_vox"][m], vo, places=5)
            self.assertAlmostEqual(raw["v_off_surf"][m], 0.0, places=12)
        # score identity via scan at a single current
        one = ev.eval_scan_fast(self.montages, [2.0])
        for m, mt in enumerate(self.montages):
            sc, e, cov, vo = self._manual(mt, 2.0, 2.0)
            self.assertAlmostEqual(one["score"][m], sc, places=4)
            self.assertLess(abs(one["score"][m] - (
                one["e_roi"][m] - self.lam * max(0.0, one["v_off_vox"][m] - self.eps))), 1e-5)
            self.assertAlmostEqual(one["e_roi"][m], e, places=4)
            self.assertAlmostEqual(one["coverage"][m], cov, places=4)
            self.assertAlmostEqual(one["v_off_vox"][m], vo, places=4)
            self.assertAlmostEqual(one["i1"][m], 2.0, places=9)
            self.assertAlmostEqual(one["i2"][m], 2.0, places=9)
        # full grid scan
        scan = ev.eval_scan_fast(self.montages, self.currents)
        maxe = ev.eval_scan_max_e_roi(self.montages, self.currents)
        both = ev.eval_scan_both(self.montages, self.currents)
        K = len(self.currents)
        for m, mt in enumerate(self.montages):
            all_sc, all_e, all_cov, all_vo = [], [], [], []
            for c in self.currents:
                sc, e, cov, vo = self._manual(mt, float(c), self.total - float(c))
                all_sc.append(sc); all_e.append(e); all_cov.append(cov); all_vo.append(vo)
            bi = int(np.argmax(all_sc))
            self.assertEqual(int(scan["best_current_index"][m]), bi)
            self.assertAlmostEqual(scan["score"][m], all_sc[bi], places=4)
            self.assertAlmostEqual(scan["e_roi"][m], all_e[bi], places=4)
            self.assertAlmostEqual(scan["coverage"][m], all_cov[bi], places=4)
            self.assertAlmostEqual(scan["v_off_vox"][m], all_vo[bi], places=4)
            self.assertAlmostEqual(scan["i1"][m], float(self.currents[bi]), places=9)
            self.assertAlmostEqual(scan["i2"][m], self.total - float(self.currents[bi]), places=9)
            # score identity on every grid row selected
            self.assertLess(abs(scan["score"][m] - (
                scan["e_roi"][m] - self.lam * max(0.0, scan["v_off_vox"][m] - self.eps))), 1e-5)
            emi = int(np.argmax(all_e))
            self.assertAlmostEqual(maxe["max_e_roi"][m], all_e[emi], places=4)
            self.assertAlmostEqual(maxe["argmax_i1"][m], float(self.currents[emi]), places=9)
            self.assertAlmostEqual(maxe["argmax_i2"][m], self.total - float(self.currents[emi]),
                                   places=9)
            self.assertAlmostEqual(both["score"][m], scan["score"][m], places=8)
            self.assertAlmostEqual(both["max_e_roi"][m], maxe["max_e_roi"][m], places=8)
            self.assertEqual(int(both["argmax_current_index"][m]), emi)

    def test_missing_label_and_length_mismatch(self):
        import h5py
        with self.assertRaises(ValueError) as cm:
            AALVoxelEvaluator("S1", "DLPFC_L", self.total, self.pool, self.vox,
                              self.labels, self.eps, self.lam, device="cpu")
        self.assertIn("0 voxels", str(cm.exception))
        bad = os.path.join(self.tmp, "bad_labels.npz")
        np.savez(bad, labels=np.asarray([1, 1, 1], dtype=np.int64))
        with self.assertRaises(ValueError) as cm2:
            AALVoxelEvaluator("S1", "M1_L", self.total, self.pool, self.vox,
                              bad, self.eps, self.lam, device="cpu")
        self.assertIn("labels length", str(cm2.exception))
        with self.assertRaises(ValueError):
            AALVoxelEvaluator("S1", "M1_L", self.total, self.pool, self.vox,
                              self.labels, self.eps, self.lam, device="cpu",
                              roi_label=999)


if __name__ == "__main__":
    unittest.main()
