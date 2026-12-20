# -*- coding: utf-8 -*-
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

try:
    import h5py
    import numpy as np
    from scipy.spatial import cKDTree
    HAS_DEPS = True
except Exception:
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "h5py/numpy/scipy unavailable")
class TestBuildVoxelAAL(unittest.TestCase):
    def test_build_voxel_dense_eids_names_and_order(self):
        import ti_planner.leadfield.features as bef
        tmp = tempfile.mkdtemp()
        sid = "T1"
        vox_root = os.path.join(tmp, "vox")
        sid_dir = os.path.join(vox_root, sid)
        os.makedirs(sid_dir)
        n_vox = 5
        rng = np.random.default_rng(7)
        orig_E = rng.normal(size=(75, n_vox, 3)).astype(np.float32)
        coords = np.asarray([[0.5, 0.5, 0.5], [9.0, 9.0, 9.0], [1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0], [7.0, 2.0, 3.0]], dtype=np.float64)
        is_roi = np.asarray([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=np.int8)
        roi_names = np.asarray([b"M1_L", b"rHC_deep"])
        orig_names = [f"Orig{i}" for i in range(75)]
        vox_path = os.path.join(sid_dir, "voxel_gm.h5")
        with h5py.File(vox_path, "w") as f:
            f.create_dataset("E", data=orig_E, dtype="float32")
            f.create_dataset("coords", data=coords)
            f.create_dataset("is_roi", data=is_roi)
            f.create_dataset("roi_names", data=roi_names)
            f.attrs["electrode_names"] = np.asarray(orig_names, dtype="S16")
            f.attrs["sid"] = sid
            f.attrs["roi_radius_mm"] = 5.0

        # synthetic volume leadfield hdf5
        n_nodes = 8
        nodes = np.asarray([[x, y, z] for x in (0.0, 10.0) for y in (0.0, 10.0)
                            for z in (0.0, 10.0)], dtype=np.float64)
        tets = np.asarray([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5],
                           [3, 4, 5, 6], [4, 5, 6, 7], [0, 2, 4, 6]], dtype=np.int64)
        n_tet = tets.shape[0]
        lf_vals = rng.normal(scale=50.0, size=(2, n_tet, 3)).astype(np.float32)
        lf_path = os.path.join(tmp, "dense_volume_leadfield.hdf5")
        with h5py.File(lf_path, "w") as g:
            LF = g.create_dataset("mesh_leadfield/leadfields/tdcs_leadfield", data=lf_vals)
            LF.attrs["electrode_names"] = np.asarray([b"Cz", b"D75", b"D76"])
            LF.attrs["reference_electrode"] = "Cz"
            g.create_dataset("mesh_leadfield/nodes/node_coord", data=nodes)
            g.create_dataset("mesh_leadfield/elm/node_number_list", data=tets + 1)
            g.create_dataset("mesh_leadfield/elm/tag1", data=np.full(n_tet, 2, dtype=np.int32))

        # dense_ids order intentionally [76, 75] to test row ordering by dense_ids
        cfg = {
            "sid": sid, "schema": "ti_planner.dense.v4", "dense_ids": [76, 75],
            "electrodes": [
                {"eid": 75, "name": "D75", "is_dense": 1, "zone_idx": 0, "target": "M1_L"},
                {"eid": 76, "name": "D76", "is_dense": 1, "zone_idx": 1, "target": "M1_L"},
            ],
        }
        # old v3 dense config (no schema) must be rejected
        with self.assertRaises(ValueError) as cm:
            bef.ordered_dense_electrodes({"sid": sid, "dense_ids": [75],
                                          "electrodes": cfg["electrodes"]})
        self.assertIn("v3", str(cm.exception))
        out_path = os.path.join(tmp, "ext_voxel.h5")
        old_vox = bef.VOX
        try:
            bef.VOX = vox_root
            res = bef.build_voxel(sid, cfg, lf_path, out_path, extra_rois=())
        finally:
            bef.VOX = old_vox
        self.assertEqual(res["n_vox"], n_vox)
        self.assertEqual(res["n_elec"], 77)
        with h5py.File(out_path, "r") as h:
            E = h["E"][:]
            self.assertEqual(E.shape, (77, n_vox, 3))
            np.testing.assert_array_equal(E[:75], orig_E)
            dense_eids = np.asarray(h.attrs["dense_eids"])
            self.assertEqual(dense_eids.dtype, np.int64)
            np.testing.assert_array_equal(dense_eids, np.asarray([76, 75], dtype=np.int64))
            dense_zone_ids = np.asarray(h.attrs["dense_zone_ids"])
            np.testing.assert_array_equal(dense_zone_ids, np.asarray([1, 0], dtype=np.int64))
            names = [x.decode() if isinstance(x, bytes) else str(x)
                     for x in np.asarray(h.attrs["electrode_names"]).ravel().tolist()]
            self.assertEqual(names, orig_names + ["D76", "D75"])
            np.testing.assert_array_equal(h["coords"][:], coords)
            np.testing.assert_array_equal(h["is_roi"][:], is_roi)
            self.assertEqual([x.decode() for x in h["roi_names"][:]], ["M1_L", "rHC_deep"])
            # new rows follow names_lf order (D75=row0, D76=row1) and nearest-centroid mapping
            centroids = nodes[tets].mean(axis=1)
            _, nn = cKDTree(centroids).query(coords)
            np.testing.assert_allclose(E[75], lf_vals[1][nn], rtol=0, atol=1e-6)  # D76
            np.testing.assert_allclose(E[76], lf_vals[0][nn], rtol=0, atol=1e-6)  # D75


if __name__ == "__main__":
    unittest.main()
