# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from ti_planner.core.target_spec import (  # noqa: E402
    TargetSpecError, expand_pattern, get_target, load_target_spec,
    resolve_subject_paths,
)


class TestTargetSpec(unittest.TestCase):
    def test_official6_example(self):
        spec = load_target_spec(os.path.join(ROOT, "examples", "official_ga", "targets.json"))
        names = [t["name"] for t in spec["targets"]]
        self.assertEqual(names, ["M1_L", "DLPFC_L", "SMA_L", "rHC_deep", "lHC_deep", "rAmyg_deep"])
        t = get_target(spec, "lHC_deep")
        self.assertEqual(t["kind"], "aal")
        self.assertEqual(t["roi_labels"], [41])
        self.assertEqual(t["exclude"]["mode"], "labels")
        self.assertEqual(t["exclude"]["labels"], [41])

    def test_custom_all_kinds(self):
        spec = load_target_spec({
            "schema": "ti_planner.targets.v1",
            "defaults": {
                "labels_pattern": "{label_root}/{sid}_aal3v1.npz",
                "voxel_pattern": "{voxel_root}/{sid}/voxel_gm.h5",
                "labels_key": "labels",
            },
            "targets": [
                {"name": "bilateral_hippocampus", "kind": "aal", "labels": [41, 42],
                 "exclude_labels": [41, 42]},
                {"name": "custom_mask_example", "kind": "voxel_mask",
                 "mask_file": "{label_root}/masks/{sid}.npz", "mask_key": "mask",
                 "exclude_labels": "overlap"},
                {"name": "mni_sphere_example", "kind": "mni_sphere",
                 "center_mni": [27.0, -22.0, -16.0], "radius_mm": 5.0,
                 "exclude_labels": [42]},
                {"name": "local_sphere_example", "kind": "coord_sphere",
                 "center": [-56.447, 26.812, 44.659], "radius_mm": 5.0,
                 "exclude_labels": "overlap"},
            ],
        })
        by = {t["name"]: t for t in spec["targets"]}
        self.assertEqual(by["bilateral_hippocampus"]["roi_labels"], [41, 42])
        self.assertEqual(by["bilateral_hippocampus"]["exclude"]["labels"], [41, 42])
        self.assertEqual(by["custom_mask_example"]["kind"], "voxel_mask")
        self.assertEqual(by["custom_mask_example"]["exclude"]["mode"], "overlap")
        self.assertEqual(by["mni_sphere_example"]["center_mni"], [27.0, -22.0, -16.0])
        self.assertEqual(by["mni_sphere_example"]["radius_mm"], 5.0)
        self.assertEqual(by["mni_sphere_example"]["exclude"]["labels"], [42])
        self.assertEqual(by["local_sphere_example"]["kind"], "coord_sphere")
        lp, vp = resolve_subject_paths(by["custom_mask_example"], spec["defaults"], "S1",
                                       label_root="/data/labels", voxel_root="/data/vox")
        self.assertEqual(lp, "/data/labels/S1_aal3v1.npz")
        self.assertEqual(vp, "/data/vox/S1/voxel_gm.h5")

    def test_mask_pattern_expansion(self):
        spec = load_target_spec({
            "targets": [{"name": "mask1", "kind": "voxel_mask",
                         "mask_file": "{label_root}/masks/{sid}.npz",
                         "exclude_labels": [41]}],
            "defaults": {"voxel_pattern": "{voxel_root}/{sid}.h5"},
        })
        t = get_target(spec, "mask1")
        lp, vp = resolve_subject_paths(t, spec["defaults"], "abc",
                                       label_root="/L", voxel_root="/V")
        self.assertEqual(lp, "/L/abc_aal3v1.npz")
        self.assertEqual(vp, "/V/abc.h5")
        self.assertEqual(expand_pattern("{sid}_{sid}", sid="x"), "x_x")
        self.assertEqual(t["exclude"], {"mode": "labels", "labels": [41]})

    def test_default_exclude_modes(self):
        spec = load_target_spec({
            "targets": [
                {"name": "a", "kind": "aal", "label": 42},
                {"name": "b", "kind": "voxel_mask", "mask_file": "m/{sid}.npy"},
                {"name": "c", "kind": "mni_sphere", "center_mni": [0, 0, 0], "radius_mm": 2,
                 "exclude_labels": "overlap"},
            ]
        })
        by = {t["name"]: t for t in spec["targets"]}
        self.assertEqual(by["a"]["roi_labels"], [42])
        self.assertEqual(by["a"]["exclude"], {"mode": "labels", "labels": [42]})
        self.assertEqual(by["b"]["exclude"], {"mode": "overlap", "labels": []})
        self.assertEqual(by["c"]["exclude"], {"mode": "overlap", "labels": []})

    def test_invalid_specs(self):
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": []})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "aal"}]})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "nope"}]})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "aal", "labels": [1]},
                                           {"name": "x", "kind": "aal", "labels": [2]}]})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "mni_sphere",
                                            "center_mni": [0, 0], "radius_mm": 1}]})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "voxel_mask"}]})
        with self.assertRaises(TargetSpecError):
            load_target_spec({"targets": [{"name": "x", "kind": "voxel_mask",
                                            "mask_file": "m", "exclude_labels": "bad"}]})
        with self.assertRaises(FileNotFoundError):
            load_target_spec("/nonexistent/targets.json")


if __name__ == "__main__":
    unittest.main()
