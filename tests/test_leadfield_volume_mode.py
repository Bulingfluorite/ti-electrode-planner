# -*- coding: utf-8 -*-
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from ti_planner.leadfield.prepare import run_prep_leadfield  # noqa: E402


class TestLeadfieldVolumeOnlyMode(unittest.TestCase):
    def test_mode_volume_runs_volume_then_ext_voxel_skip_surface(self):
        root = tempfile.mkdtemp()
        ws = os.path.join(root, "ws")
        sid = "100610"
        dense_dir = os.path.join(ws, "dense", sid)
        os.makedirs(dense_dir, exist_ok=True)
        dense_cfg = {
            "schema": "ti_planner.dense.v4",
            "sid": sid,
            "dense_ids": [75, 76],
            "electrodes": [
                {"eid": 75, "name": "D75", "is_dense": 1, "zone_idx": 0},
                {"eid": 76, "name": "D76", "is_dense": 1, "zone_idx": 1},
            ],
        }
        cfg_path = os.path.join(dense_dir, f"ALL_{sid}_dense_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(dense_cfg, f)
        ns = argparse.Namespace(
            workspace=ws, config="", sid=sid, dense_config=cfg_path,
            out_dir=os.path.join(ws, "leadfield", sid),
            simnibs_python="/fake/simnibs/python", mode="volume", cpus=4,
            extra_voxel_rois="DLPFC_L,SMA_L", skip_volume=False,
            overwrite=False, dry_run=True,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_prep_leadfield(ns)
        out = buf.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("stage=volume cmd=", out)
        self.assertIn("stage=ext_voxel cmd=", out)
        self.assertNotIn("stage=surface cmd=", out)
        ext_line = [ln for ln in out.splitlines() if "stage=ext_voxel" in ln][0]
        self.assertIn("features.py", ext_line)
        self.assertIn("--skip-surface", ext_line)
        self.assertIn("--lf-volume", ext_line)

    def test_mode_all_still_has_surface_volume_ext(self):
        root = tempfile.mkdtemp()
        ws = os.path.join(root, "ws")
        sid = "100610"
        dense_dir = os.path.join(ws, "dense", sid)
        os.makedirs(dense_dir, exist_ok=True)
        cfg_path = os.path.join(dense_dir, f"ALL_{sid}_dense_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"schema": "ti_planner.dense.v4", "sid": sid,
                       "dense_ids": [75],
                       "electrodes": [{"eid": 75, "name": "D75", "is_dense": 1}]}, f)
        ns = argparse.Namespace(
            workspace=ws, config="", sid=sid, dense_config=cfg_path,
            out_dir=os.path.join(ws, "leadfield", sid),
            simnibs_python="/fake/simnibs/python", mode="all", cpus=4,
            extra_voxel_rois="DLPFC_L,SMA_L", skip_volume=False,
            overwrite=False, dry_run=True,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_prep_leadfield(ns)
        out = buf.getvalue()
        self.assertEqual(rc, 0, out)
        for st in ("surface", "volume", "ext"):
            self.assertIn(f"stage={st} cmd=", out)
        self.assertNotIn("--skip-surface", out)


if __name__ == "__main__":
    unittest.main()
