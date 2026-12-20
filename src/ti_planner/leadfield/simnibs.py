#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run SimNIBS TDCSLEADFIELD for selected electrodes (reference Cz + selected).

Modes
  volume : GM tetra element_data leadfield
           field='E', tissues=[2], interpolation=None (75->N electrode rows)
  surface: GM surface node_data leadfield
           field='E', tissues=[1006], interpolation='middle gm'

Outputs <outdir>/<tag>_leadfield.hdf5 and <outdir>/<tag>_meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import h5py
import numpy as np

ROOT = os.environ.get("TI_DATASET_ROOT", "/path/to/Berger_Dataset/subjects_extracted")
TASK = os.environ.get("TI_TASK_ROOT", "/path/to/ti_data")
SRC_LF = os.path.join(ROOT, "{sid}", "leadfield")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def src_meta(sid):
    d = os.path.join(ROOT, sid, "leadfield")
    f = [x for x in os.listdir(d) if x.endswith(".hdf5") and "leadfield" in x][0]
    with h5py.File(os.path.join(d, f), "r") as h:
        LF = h["mesh_leadfield/leadfields/tdcs_leadfield"]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in LF.attrs["electrode_names"]]
        pos = np.asarray(LF.attrs["electrode_pos"], dtype=float)
        ref = LF.attrs.get("reference_electrode", "Cz")
        ref = ref.decode() if isinstance(ref, bytes) else str(ref)
    return names, pos, ref, f


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_elec_list(sid, cfg, eids):
    """Return [(name, xyz), ...] with Cz reference first, then requested eids."""
    names, pos, ref, _ = src_meta(sid)
    i = names.index(ref)
    cz_name = names[i]
    cz_pos = pos[i]
    rows = {int(e["eid"]): e for e in cfg["electrodes"]}
    out = [(cz_name, cz_pos)]
    for e in eids:
        r = rows[int(e)]
        out.append((r["name"], np.array([r["x"], r["y"], r["z"]], dtype=float)))
    return out


def run(sid, mode, eids, cfg_path, outdir, cpus=8, tag=None, overwrite=False):
    from simnibs import sim_struct

    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)
    tag = tag or f"{sid}_{mode}"
    done = os.path.join(outdir, f"{tag}_DONE.json")
    if os.path.exists(done) and not overwrite:
        same = False
        try:
            with open(done, encoding="utf-8") as f:
                info = json.load(f)
            old_eids = [int(x) for x in info.get("eids", [])]
            old_h5 = os.path.join(outdir, info.get("hdf5", ""))
            same = old_eids == [int(x) for x in eids] and os.path.exists(old_h5)
        except Exception:
            same = False
        if same:
            log(f"skip (done) {done}")
            return
        log(f"existing DONE eids/hdf5 mismatch -> recompute {tag}")
    cfg = load_config(cfg_path) if cfg_path else None
    if cfg is None:
        raise ValueError("cfg_path required for electrode positions")
    elec = build_elec_list(sid, cfg, eids)
    names, pos, ref, src_f = src_meta(sid)

    lf = sim_struct.TDCSLEADFIELD()
    lf.fnamehead = os.path.join(ROOT, sid, f"{sid}.msh")
    lf.pathfem = outdir
    lf.subpath = os.path.join(ROOT, sid, f"m2m_{sid}")
    lf.field = "E"
    if mode == "volume":
        lf.tissues = [2]
        lf.interpolation = None
    elif mode == "surface":
        # SimNIBS 4.6 expects m2m/surfaces/lh.central.gii; this Berger-derived
        # dataset stores the same CAT central surfaces under segment/cat/surf/.
        surf_dir = os.path.join(ROOT, sid, f"m2m_{sid}", "segment", "cat", "surf")
        lf.tissues = [1006]
        lf.interpolation = [os.path.join(surf_dir, f"{h}.central.T1fs_conform.gii") for h in ("lh", "rh")]
        lf.interpolation_tissue = [2]
        lf.interpolation_subsampling = None
    else:
        raise ValueError(mode)
    lf.eeg_cap = None
    lf.electrode = []
    for k, (n, p) in enumerate(elec):
        e = sim_struct.ELECTRODE()
        e.name = n
        e.definition = "plane"
        e.shape = "ellipse"
        e.centre = [float(x) for x in p]
        e.dimensions = [10, 10]
        e.thickness = [4]
        e.channelnr = k + 1
        lf.electrode.append(e)

    t0 = time.time()
    log(f"start {tag}: mode={mode} n_solve={len(elec)} (Cz + {len(eids)}), mesh={os.path.getsize(lf.fnamehead)/1e6:.0f}MB cpus={cpus}")
    lf.run(cpus=cpus, allow_multiple_runs=True)
    dt = time.time() - t0
    log(f"simnibs finished in {dt:.0f}s")

    outs = [x for x in os.listdir(outdir) if x.endswith(".hdf5") and "leadfield" in x and x != os.path.basename(tag + ".hdf5")]
    if not outs:
        outs = [x for x in os.listdir(outdir) if x.endswith(".hdf5")]
    if not outs:
        raise RuntimeError("no leadfield hdf5 produced")
    raw = os.path.join(outdir, max(outs, key=lambda x: os.path.getsize(os.path.join(outdir, x))))
    final = os.path.join(outdir, f"{tag}_leadfield.hdf5")
    if os.path.abspath(raw) != os.path.abspath(final):
        shutil.move(raw, final)
    with open(done, "w") as f:
        json.dump(dict(sid=sid, mode=mode, tag=tag, eids=[int(x) for x in eids],
                       n_solve=len(elec), electrodes=[dict(name=n, pos=[float(v) for v in p]) for n, p in elec],
                       hdf5=os.path.basename(final), elapsed_sec=round(dt, 1),
                       cpus=cpus, finished=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    log(f"wrote {final}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", default="559053")
    ap.add_argument("--mode", choices=["surface", "volume"], required=True)
    ap.add_argument("--eids", default="", help="comma-separated electrode ids (0..74 original, 75+ dense)")
    ap.add_argument("--cfg", default="", help="dense_config.json (required)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    eids = [int(x) for x in a.eids.split(",") if x.strip() != ""]
    run(a.sid, a.mode, eids, a.cfg, a.outdir, a.cpus, a.tag or None, a.overwrite)
