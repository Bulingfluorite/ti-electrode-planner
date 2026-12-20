#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build extended surface snapshot and 2 mm GM voxel leadfields for one subject.

Original 75 electrode columns are copied bit-exactly from the existing
snapshot / voxel_gm files. New dense electrode columns are appended from the
dedicated SimNIBS runs (dense_surface / dense_volume).

Outputs (leadfield/<sid>_M1_L/):
  ext_surface.h5  E [N_ELEC, 21024, 3] + original snapshot datasets/attrs
  ext_voxel.h5    E [N_ELEC, 85475, 3] + original voxel datasets/attrs
  ext_qc.json     numerical validation (position consistency, original metric check)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree

TASK = os.environ.get("TI_TASK_ROOT", "/path/to/ti_data")
SNAP = os.environ.get("TI_SNAPSHOT_ROOT", os.path.join(TASK, "data_snapshot"))
SNAP = os.path.join(SNAP, "per_subject")
VOX = os.environ.get("TI_VOXEL_ROOT", os.path.join(TASK, "pre_deal_voxel"))
OUT = os.environ.get("TI_WORKSPACE", "/path/to/ti_workspace")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def dec(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def copy_attrs(src, dst, skip=()):
    for k in src.attrs:
        if k in skip:
            continue
        dst.attrs[k] = src.attrs[k]


DENSE_SCHEMA_V4 = "ti_planner.dense.v4"
DENSE_MIGRATION_HINT = (
    "v3 派生格式已直接替换，请用 v4 prior/dense 管线重新生成 "
    "(infer-prior --phase zones/patterns -> generate-dense --zones ... --patterns ...)；"
    "旧 dense config 不再被读取"
)


def validate_dense_v4_cfg(cfg, path=""):
    """Reject legacy v3 dense config; v4 orchestration requires schema ti_planner.dense.v4."""
    if not isinstance(cfg, dict) or cfg.get("schema") != DENSE_SCHEMA_V4:
        schema = cfg.get("schema") if isinstance(cfg, dict) else type(cfg).__name__
        raise ValueError(
            f"legacy/unsupported dense config schema {schema!r}"
            + (f" at {path}" if path else "")
            + f": {DENSE_MIGRATION_HINT}")
    return cfg


def dense_zone_ids(cfg):
    """Zone ids aligned with dense_ids order (-1 when absent/control metadata)."""
    by_eid = {int(e["eid"]): e for e in cfg.get("electrodes", [])}
    dense_ids = cfg.get("dense_ids")
    if not dense_ids:
        dense_ids = [int(e["eid"]) for e in cfg.get("electrodes", []) if int(e.get("is_dense", 0))]
    out = []
    for eid in dense_ids:
        e = by_eid.get(int(eid), {})
        z = e.get("zone_idx", -1)
        try:
            out.append(int(z))
        except Exception:
            out.append(-1)
    return out


def ordered_dense_electrodes(cfg):
    """Dense electrode records in dense_ids order (E rows = original 75 + dense order)."""
    validate_dense_v4_cfg(cfg)
    by_eid = {int(e["eid"]): e for e in cfg.get("electrodes", [])}
    dense_ids = cfg.get("dense_ids")
    if not dense_ids:
        dense_ids = [int(e["eid"]) for e in cfg.get("electrodes", []) if int(e.get("is_dense", 0))]
    dense = []
    for eid in dense_ids:
        eid = int(eid)
        if eid not in by_eid:
            raise ValueError(f"dense_ids entry {eid} not found in cfg['electrodes']")
        if eid < 75:
            raise ValueError(f"dense electrode eid must be >= 75, got {eid}")
        dense.append(by_eid[eid])
    if len({int(e["eid"]) for e in dense}) != len(dense):
        raise ValueError("dense_ids contains duplicates")
    return dense


def original_electrode_names(attrs, n=75):
    names = attrs.get("electrode_names", None)
    if names is None:
        return [f"e{i}" for i in range(n)]
    out = [dec(x) for x in np.asarray(names).ravel().tolist()]
    if len(out) != n:
        return [f"e{i}" for i in range(n)]
    return out


def build_surface(sid, cfg, lf_path, out_path):
    snap_path = os.path.join(SNAP, sid, "subset.h5")
    with h5py.File(snap_path, "r") as f:
        E0 = f["E"][:].astype(np.float32)
        n_src = int(np.sum(f["subset_src"][:] != 3))
        node_coord = f["node_coord"][:].astype(np.float64)
        # copy datasets by value
        dsets = {k: f[k][:] for k in f.keys() if k != "E"}
        attrs = {k: f.attrs[k] for k in f.attrs}
    n_el0, n_tot, _ = E0.shape
    assert n_el0 == 75
    log(f"original snapshot E={E0.shape}, cortical rows={n_src}")

    with h5py.File(lf_path, "r") as g:
        LF = g["mesh_leadfield/leadfields/tdcs_leadfield"]
        names_lf_all = [dec(x) for x in LF.attrs["electrode_names"]]
        ref_name = dec(LF.attrs.get("reference_electrode", "Cz"))
        names_lf = [n for n in names_lf_all if n != ref_name]
        lf_nodes = g["mesh_leadfield/nodes/node_coord"][:].astype(np.float64)
        LF_arr = LF[:].astype(np.float32)  # rows = non-reference electrodes (names_lf order)
        log(f"new surface leadfield shape={LF.shape} names_noref={names_lf}")

    # match cortical nodes of the snapshot (first n_src rows) to the new surface mesh
    tree = cKDTree(lf_nodes)
    d, idx = tree.query(node_coord[:n_src])
    if d.max() > 1e-3:
        raise RuntimeError(f"surface node match failed: max dist {d.max()} mm")
    log(f"surface node match {n_src}: max dist={d.max():.2e} mm, unique={len(np.unique(idx))}")

    dense = ordered_dense_electrodes(cfg)
    dense_eids = [int(e["eid"]) for e in dense]
    new_E = np.zeros((len(dense), n_tot, 3), dtype=np.float32)
    for k, e in enumerate(dense):
        r = names_lf.index(e["name"])
        new_E[k, :n_src] = LF_arr[r][idx]
        # appended 1024 rows (rHC_deep volume nodes + zero padding) are not used
        # by M1_L metrics (is_roi False, leak_weight=0) -> zeros
    E_ext = np.concatenate([E0, new_E], axis=0)
    names_all = original_electrode_names(attrs, 75) + [e["name"] for e in dense]
    tmp = out_path + ".tmp"
    with h5py.File(tmp, "w") as h:
        h.create_dataset("E", data=E_ext, dtype="float32", compression="gzip", compression_opts=4,
                         chunks=(1, min(4096, max(1, int(n_tot))), 3))
        for k, v in dsets.items():
            h.create_dataset(k, data=v)
        for k, v in attrs.items():
            h.attrs[k] = v
        h.attrs["n_elec"] = int(E_ext.shape[0])
        h.attrs["electrode_names"] = np.array(names_all, dtype="S16")
        h.attrs["dense_eids"] = np.array(dense_eids, dtype=np.int64)
        h.attrs["dense_zone_ids"] = np.array(dense_zone_ids(cfg), dtype=np.int64)
        h.attrs["dense_note"] = ("rows 75+ are dense electrodes; cortical rows 0:20000 from "
                                 "SimNIBS 4.6 surface leadfield; appended rHC volume rows 20000+ set to 0")
    os.replace(tmp, out_path)
    log(f"wrote {out_path} E={E_ext.shape} {os.path.getsize(out_path)/1e6:.1f} MB")
    return dict(n_src=n_src, n_tot=n_tot, n_elec=int(E_ext.shape[0]),
                surface_node_match_max_mm=float(d.max()),
                dense_names=[e["name"] for e in dense])


def build_voxel(sid, cfg, lf_path, out_path, extra_rois=("DLPFC_L", "SMA_L")):
    vox_path = os.path.join(VOX, sid, "voxel_gm.h5")
    with h5py.File(vox_path, "r") as f:
        E0 = f["E"][:].astype(np.float32)
        coords = f["coords"][:].astype(np.float64)
        dsets = {k: f[k][:] for k in f.keys() if k != "E"}
        attrs = {k: f.attrs[k] for k in f.attrs}
    n_el0, nvox, _ = E0.shape
    assert n_el0 == 75
    log(f"original voxel E={E0.shape}")
    # The original voxel_gm.h5 only carries ROI rows for M1_L and rHC_deep.
    # Append 5 mm GM-voxel-ball ROI rows for the two new targets DLPFC_L / SMA_L
    # (same convention as M1_L: Euclidean ball around targets.json centroid).
    rnames = [dec(x) for x in dsets["roi_names"]]
    is_roi = dsets["is_roi"]
    radius = float(attrs.get("roi_radius_mm", 5.0))
    new_rows = []
    pending_rois = [t for t in (extra_rois or ()) if t not in rnames]
    tj = None
    if pending_rois:
        tj_path = os.path.join(TASK, "pre_deal", "per_subject", sid, "targets.json")
        if os.path.exists(tj_path):
            tj = json.load(open(tj_path, encoding="utf-8"))
        else:
            log(f"  skip extra voxel ROIs {pending_rois}: targets.json not found: {tj_path}")
    for t in pending_rois:
        if t in rnames:
            continue
        if tj is None or t not in tj:
            log(f"  skip voxel ROI {t}: not present in targets.json")
            continue
        c = np.asarray(tj[t]["centroid"], dtype=np.float64)
        d = np.linalg.norm(coords - c[None, :], axis=1)
        row = (d <= radius).astype(np.int8)
        new_rows.append(row)
        rnames.append(t)
        log(f"  appended voxel ROI {t}: n={int(row.sum())} center={np.round(c,2).tolist()} r={radius}mm")
    if new_rows:
        dsets["is_roi"] = np.vstack([is_roi] + new_rows).astype(np.int8)
        dsets["roi_names"] = np.array(rnames, dtype="S16")
        attrs["roi_names_all"] = np.array(rnames, dtype="S16")
        attrs["roi_qc"] = "original M1_L/rHC_deep rows preserved; DLPFC_L/SMA_L appended as 5mm voxel balls around targets.json centroid"

    with h5py.File(lf_path, "r") as g:
        LF = g["mesh_leadfield/leadfields/tdcs_leadfield"]
        names_lf_all = [dec(x) for x in LF.attrs["electrode_names"]]
        ref_name = dec(LF.attrs.get("reference_electrode", "Cz"))
        names_lf = [n for n in names_lf_all if n != ref_name]
        nc = g["mesh_leadfield/nodes/node_coord"][:].astype(np.float64)
        nll = g["mesh_leadfield/elm/node_number_list"][:]
        tag1 = g["mesh_leadfield/elm/tag1"][:]
        log(f"new volume leadfield shape={LF.shape} names={names_lf}")
        gm_mask = tag1 == 2
        gm_idx = np.flatnonzero(gm_mask)
        n_gm = int(gm_mask.sum())
        if LF.shape[1] == tag1.shape[0]:
            contiguous = (n_gm == tag1.shape[0] and np.array_equal(gm_idx, np.arange(n_gm)))
            assert contiguous, "GM elements not contiguous"
            gm_rows = None  # identity
        elif LF.shape[1] == n_gm:
            gm_rows = gm_idx
        else:
            raise RuntimeError(f"unexpected LF n_elem {LF.shape[1]} vs tag {tag1.shape[0]}")
        tet = nll[gm_idx].astype(np.int64) - 1
        p0, p1, p2, p3 = nc[tet[:, 0]], nc[tet[:, 1]], nc[tet[:, 2]], nc[tet[:, 3]]
        centroid = 0.25 * (p0 + p1 + p2 + p3)
        assert centroid.shape[0] == LF.shape[1]
        tree = cKDTree(centroid)
        dist, nn = tree.query(coords)
        log(f"voxel nearest GM tet centroid: median={np.median(dist):.2f}mm max={dist.max():.2f}mm")
        dense = ordered_dense_electrodes(cfg)
        dense_eids = [int(e["eid"]) for e in dense]
        new_E = np.empty((len(dense), nvox, 3), dtype=np.float32)
        for k, e in enumerate(dense):
            r = names_lf.index(e["name"])
            row = LF[r] if gm_rows is None else LF[r, gm_rows, :]
            new_E[k] = row[nn].astype(np.float32)
    E_ext = np.concatenate([E0, new_E], axis=0)
    # §6.6: keep original 75 names, append dense names; rows 0..74 unchanged
    names_all = original_electrode_names(attrs, 75) + [e["name"] for e in dense]
    tmp = out_path + ".tmp"
    with h5py.File(tmp, "w") as h:
        h.create_dataset("E", data=E_ext, dtype="float32", compression="gzip", compression_opts=4,
                         chunks=(1, min(4096, max(1, int(nvox))), 3))
        for k, v in dsets.items():
            h.create_dataset(k, data=v)
        for k, v in attrs.items():
            h.attrs[k] = v
        h.attrs["n_elec"] = int(E_ext.shape[0])
        h.attrs["electrode_names"] = np.array(names_all, dtype="S16")
        h.attrs["dense_eids"] = np.array(dense_eids, dtype=np.int64)
        h.attrs["dense_zone_ids"] = np.array(dense_zone_ids(cfg), dtype=np.int64)
        h.attrs["dense_note"] = ("rows 75+ appended from SimNIBS 4.6 volume element_data GM "
                                 "tetrahedra via the same nearest-centroid voxel assignment")
    os.replace(tmp, out_path)
    log(f"wrote {out_path} E={E_ext.shape} {os.path.getsize(out_path)/1e6:.1f} MB")
    return dict(n_vox=nvox, n_elec=int(E_ext.shape[0]),
                nn_dist_median_mm=float(np.median(dist)), nn_dist_max_mm=float(dist.max()),
                dense_names=[e["name"] for e in dense])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", default="559053")
    ap.add_argument("--target", default="M1_L")
    ap.add_argument("--out-root", default=OUT)
    ap.add_argument("--config", default="", help="explicit dense config json")
    ap.add_argument("--lf-surface", default="", help="explicit surface leadfield hdf5")
    ap.add_argument("--lf-volume", default="", help="explicit volume leadfield hdf5")
    ap.add_argument("--out-dir", default="", help="explicit output dir")
    ap.add_argument("--skip-surface", action="store_true",
                    help="skip ext_surface.h5; assemble voxel only (volume-only leadfield mode)")
    ap.add_argument("--skip-volume", action="store_true")
    ap.add_argument("--extra-voxel-rois", default="DLPFC_L,SMA_L",
                    help="comma-separated target names for which a 5 mm voxel ROI row is appended if missing")
    a = ap.parse_args()
    t0 = time.time()
    cfg_path = a.config if a.config else os.path.join(a.out_root, "config", f"{a.target}_{a.sid}_dense_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    validate_dense_v4_cfg(cfg, cfg_path)
    lf_surf = a.lf_surface if a.lf_surface else os.path.join(a.out_root, "leadfield", "dense_surface", "dense_surface_leadfield.hdf5")
    lf_vol = a.lf_volume if a.lf_volume else os.path.join(a.out_root, "leadfield", "dense_volume", "dense_volume_leadfield.hdf5")
    odir = a.out_dir if a.out_dir else os.path.join(a.out_root, "leadfield", f"{a.sid}_{a.target}")
    os.makedirs(odir, exist_ok=True)
    qc = dict(sid=a.sid, target=a.target, cfg=os.path.relpath(cfg_path, a.out_root))
    if a.skip_surface:
        qc["surface"] = {"skipped": True, "reason": "volume-only mode (--skip-surface; ext_surface.h5 not built)"}
    else:
        qc["surface"] = build_surface(a.sid, cfg, lf_surf, os.path.join(odir, "ext_surface.h5"))
    if not a.skip_volume:
        extra = tuple(x.strip() for x in a.extra_voxel_rois.split(",") if x.strip())
        qc["voxel"] = build_voxel(a.sid, cfg, lf_vol, os.path.join(odir, "ext_voxel.h5"), extra_rois=extra)
    qc["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(odir, "ext_qc.json"), "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2, ensure_ascii=False)
    log(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
