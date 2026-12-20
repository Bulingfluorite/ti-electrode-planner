# -*- coding: utf-8 -*-
"""Leadfield preparation orchestration: SimNIBS surface + volume + extended h5."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from ..core.config import load_config
from ..core.io_utils import ensure_dir, write_json


def _dense_ids_from_config(cfg: json, path: str = "") -> list[int]:
    if not isinstance(cfg, dict) or cfg.get("schema") != "ti_planner.dense.v4":
        schema = cfg.get("schema") if isinstance(cfg, dict) else type(cfg).__name__
        raise ValueError(
            f"legacy/unsupported dense config schema {schema!r}"
            + (f" at {path}" if path else "")
            + ": v3 dense config 已直接替换，请用 v4 generate-dense 重新生成 "
              "(infer-prior --phase zones/patterns -> generate-dense --zones ... --patterns ...)")
    if cfg.get("dense_ids"):
        return [int(x) for x in cfg["dense_ids"]]
    return [int(e["eid"]) for e in cfg["electrodes"] if int(e.get("is_dense", 0))]


def build_env(cfg: dict, workspace: str | None) -> dict:
    paths = cfg["paths"]
    env = os.environ.copy()
    env["TI_DATASET_ROOT"] = paths["dataset_root"]
    env["TI_TASK_ROOT"] = paths["task_root"]
    env["TI_SNAPSHOT_ROOT"] = paths["snapshot_root"]
    env["TI_VOXEL_ROOT"] = paths["voxel_root"]
    if workspace:
        env["TI_WORKSPACE"] = workspace
    return env


def run_prep_leadfield(args) -> int:
    cfg = load_config(getattr(args, "workspace", None), getattr(args, "config", None))
    paths = cfg["paths"]
    ws = getattr(args, "workspace", None) or "ti_workspace"
    sid = args.sid
    dense_cfg_path = args.dense_config or os.path.join(ws, "dense", sid, f"ALL_{sid}_dense_config.json")
    if not os.path.exists(dense_cfg_path):
        raise FileNotFoundError(f"dense config not found: {dense_cfg_path}")
    with open(dense_cfg_path, encoding="utf-8") as f:
        dcfg = json.load(f)
    eids = _dense_ids_from_config(dcfg, dense_cfg_path)
    if not eids:
        raise ValueError(f"{dense_cfg_path}: no dense_ids / is_dense electrodes")
    out_dir = args.out_dir or os.path.join(ws, "leadfield", sid)
    out_dir = os.path.abspath(out_dir)
    surf_dir = os.path.join(out_dir, "surface")
    vol_dir = os.path.join(out_dir, "volume")
    ensure_dir(out_dir)
    sim_py = args.simnibs_python or paths["simnibs_python"]
    py_here = sys.executable
    env = build_env(cfg, ws)
    here = os.path.dirname(os.path.abspath(__file__))
    script_sim = os.path.join(here, "simnibs.py")
    script_ext = os.path.join(here, "features.py")
    eids_arg = ",".join(str(x) for x in eids)
    if args.mode == "all":
        modes = ["surface", "volume", "ext"]
    elif args.mode == "volume":
        # volume-only: solve SimNIBS volume leadfield then assemble ext_voxel.h5
        # (skip surface; AAL3v1 GA evaluation only reads ext_voxel.h5)
        modes = ["volume", "ext_voxel"]
    else:
        modes = [args.mode]
    t0 = time.time()
    lf_surf = os.path.join(surf_dir, f"ALL_{sid}_surface_leadfield.hdf5")
    lf_vol = os.path.join(vol_dir, f"ALL_{sid}_volume_leadfield.hdf5")
    for mode in modes:
        if mode in ("surface", "volume"):
            odir = surf_dir if mode == "surface" else vol_dir
            tag = f"ALL_{sid}_{mode}"
            cmd = [
                sim_py, script_sim,
                "--sid", sid, "--mode", mode, "--eids", eids_arg,
                "--cfg", dense_cfg_path, "--outdir", odir,
                "--cpus", str(args.cpus), "--tag", tag,
            ]
            if getattr(args, "overwrite", False):
                cmd.append("--overwrite")
        else:
            cmd = [
                py_here, script_ext,
                "--sid", sid, "--target", "ALL", "--config", dense_cfg_path,
                "--lf-surface", lf_surf, "--lf-volume", lf_vol,
                "--out-dir", out_dir,
                "--extra-voxel-rois", getattr(args, "extra_voxel_rois", "DLPFC_L,SMA_L"),
            ]
            if mode == "ext_voxel":
                cmd.append("--skip-surface")
            if getattr(args, "skip_volume", False):
                cmd.append("--skip-volume")
        print(f"[ti-planner] stage={mode} cmd={' '.join(cmd)}", flush=True)
        if getattr(args, "dry_run", False):
            continue
        if mode in ("surface", "volume") and not os.path.exists(sim_py):
            print(f"[ti-planner] SimNIBS python not found: {sim_py}", file=sys.stderr)
            return 5
        log_path = os.path.join(out_dir, f"prep_{mode}.log")
        with open(log_path, "w", encoding="utf-8") as logf:
            rc = subprocess.call(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        print(f"[ti-planner] stage={mode} rc={rc} log={log_path}", flush=True)
        if rc != 0:
            return 5
    if not getattr(args, "dry_run", False):
        qc = {"sid": sid, "dense_config": dense_cfg_path, "out_dir": out_dir,
              "dense_eids": eids, "mode": args.mode, "elapsed_sec": round(time.time() - t0, 1),
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        qc_path = os.path.join(out_dir, "prep_summary.json")
        write_json(qc_path, qc)
        print(f"[ti-planner] done in {qc['elapsed_sec']}s -> {out_dir}")
    return 0
