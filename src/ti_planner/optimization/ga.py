# -*- coding: utf-8 -*-
"""Distribution-pattern constrained GA + Stage2 fine-current scan.

Heavy dependencies (numpy, h5py, torch) are imported lazily inside ensure_deps().
The numerical core implements the validated fast scan, raw metrics, and Stage2
full-grid scan, generalized to:
  * arbitrary electrode pool and region sets
  * arbitrary allowed-mask distribution patterns
  * optional score-target / patience early stopping per seed
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time

from ..core.config import load_config, penalty_for_total
from ..planning.dense import validate_dense_v4_config
from ..core.io_utils import ensure_dir, parse_eids, read_csv, write_csv, write_json
from ..planning.patterns import (
    MIGRATION_HINT as PATTERN_MIGRATION_HINT,
    ZonePatternSpec,
    check_zone_pattern_feasible,
    parse_pattern,
    parse_zone_pattern_from_json,
    parse_zone_patterns,
    zone_pattern_code,
)

np = None
h5py = None
torch = None
_DEPS = False


def _ensure_np():
    global np
    if np is None:
        try:
            import numpy as _np
        except ImportError as e:
            raise RuntimeError("numpy is required for GA operators") from e
        np = _np
    return np

# GA defaults (overridden by CLI/config)
POP = 100
GENS = 25
MUT = 0.4
ELITE = 0.05
CROSS = 0.5
PARENTS = 0.2
STAGE1_STEP = 0.05
STAGE2_STEP = 0.01
I_LO = 0.5
THRESH = 0.2
BASE_SEED = 20261215

# Protocol v3.1 AAL3v1 target -> label mapping (§2 / §9.2)
TARGET_ROI_LABELS = {
    "M1_L": 1, "DLPFC_L": 5, "SMA_L": 15,
    "rHC_deep": 42, "lHC_deep": 41, "rAmyg_deep": 46,
}
# Protocol v3.1 §7 adaptive Stage2 current step ladder (coarse -> fine)
ADAPTIVE_STEPS_MA = [0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001]


def ensure_deps():
    global np, h5py, torch, _DEPS
    if _DEPS:
        return
    try:
        import numpy as _np
        import h5py as _h5py
        import torch as _torch
    except ImportError as e:
        raise RuntimeError(
            "run-ga/saturation require numpy, h5py and torch; install them in the "
            "GPU/remote environment (e.g. /opt/conda/bin/python). Missing: " + str(e)
        ) from e
    np, h5py, torch = _np, _h5py, _torch
    _DEPS = True


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ti_envelope(e1, e2):
    n1 = torch.sqrt((e1 * e1).sum(-1))
    n2 = torch.sqrt((e2 * e2).sum(-1))
    sw = n2 > n1
    a = torch.where(sw.unsqueeze(-1), e2, e1)
    b = torch.where(sw.unsqueeze(-1), e1, e2)
    n1 = torch.sqrt((a * a).sum(-1))
    n2 = torch.sqrt((b * b).sum(-1))
    dot = (a * b).sum(-1)
    b = torch.where((dot < 0).unsqueeze(-1), -b, b)
    dot = (a * b).sum(-1)
    cos = dot / torch.clamp_min(n1 * n2, 1e-12)
    diff = a - b
    d = torch.sqrt((diff * diff).sum(-1))
    cross = torch.linalg.cross(b, diff, dim=-1)
    cr = torch.sqrt((cross * cross).sum(-1))
    ti = 2.0 * cr / torch.clamp_min(d, 1e-12)
    short = n2 <= n1 * cos
    ti = torch.where(short, 2.0 * n2, ti)
    return torch.nan_to_num(ti, nan=0.0, posinf=0.0, neginf=0.0)


def current_grid(total: float, step: float, full: bool = False):
    ensure_deps()
    if full:
        n = int(round((total - 2.0 * I_LO) / step))
        arr = I_LO + np.arange(n + 1, dtype=np.float64) * step
        assert abs(arr[-1] - (total - I_LO)) < 1e-8, (total, step, arr[-1])
    else:
        n = int(round((total / 2.0 - I_LO) / step))
        arr = I_LO + np.arange(n + 1, dtype=np.float64) * step
        assert abs(arr[-1] - total / 2.0) < 1e-8, (total, step, arr[-1])
    return np.round(arr, 6)


def ga21_grid(total: float):
    """Stage1 G-a 21-point current grid (protocol v3.1 §2 / §9.2).

    4 mA: I1 = 1.0 .. 3.0 step 0.1 (21 points)
    8 mA: I1 = 2.0 .. 6.0 step 0.2 (21 points)
    Generic S: I1 = S/4 .. 3S/4 step S/40 (21 points); I2 = S - I1.
    """
    import numpy as _np
    total = float(total)
    if abs(total - 4.0) < 1e-9:
        arr = 1.0 + _np.arange(21, dtype=_np.float64) * 0.1
    elif abs(total - 8.0) < 1e-9:
        arr = 2.0 + _np.arange(21, dtype=_np.float64) * 0.2
    else:
        arr = total / 4.0 + _np.arange(21, dtype=_np.float64) * (total / 40.0)
    arr = _np.round(arr, 6)
    if len(arr) != 21:
        raise RuntimeError("internal ga21 grid size error")
    return arr


def stage1_grid_currents(total: float, grid: str = "legacy", legacy_step: float = STAGE1_STEP):
    grid_name = (grid or "legacy").strip().lower()
    if grid_name == "ga21":
        return ga21_grid(total)
    if grid_name == "legacy":
        ensure_deps()
        return current_grid(total, float(legacy_step), full=False)
    raise ValueError(f"unknown stage1_grid {grid!r}; choose ga21 or legacy")


def case_id_str(sid, target, total):
    return f"{sid}_{target}_{int(round(float(total)))}mA"


def canon_pairs(elec, n_el=75):
    e = [int(x) for x in elec]
    if len(set(e)) != 4 or min(e) < 0 or max(e) >= n_el:
        raise ValueError(f"invalid electrodes: {e} (n_el={n_el})")
    p1 = tuple(sorted((e[0], e[1])))
    p2 = tuple(sorted((e[2], e[3])))
    return (p1, p2) if p1 <= p2 else (p2, p1)


def montage_key(elec, n_el=75):
    p1, p2 = canon_pairs(elec, n_el)
    return f"{p1[0]}-{p1[1]}|{p2[0]}-{p2[1]}"


def gid_montage_key(pool_elec, pool_eids):
    g = [int(pool_eids[int(x)]) for x in pool_elec]
    p1 = tuple(sorted((g[0], g[1])))
    p2 = tuple(sorted((g[2], g[3])))
    if p2 < p1:
        p1, p2 = p2, p1
    return f"{p1[0]}-{p1[1]}|{p2[0]}-{p2[1]}"


def elec_str(e):
    return "-".join(str(int(x)) for x in e)


def r8(x):
    return round(float(x), 8)


class CaseEvaluator:
    def __init__(self, sid, target, total, pool_eids, surface_path, voxel_path,
                 eps, lam, pattern="any", device="cuda", batch_candidates=96):
        ensure_deps()
        self.sid, self.target, self.total = sid, target, float(total)
        self.eps, self.lam = float(eps), float(lam)
        self.pattern = pattern
        self.batch_candidates = int(batch_candidates)
        self.pool_eids = [int(x) for x in pool_eids]
        self.n_el = len(self.pool_eids)
        if device != "cpu" and not torch.cuda.is_available():
            log("CUDA not available; falling back to CPU")
            device = "cpu"
        self.device = torch.device(device)

        with h5py.File(surface_path, "r") as f:
            E_s = f["E"][:][self.pool_eids].astype(np.float32)
            is_roi_all = f["is_roi"][:].astype(bool)
            leak = f["leak_weight"][:].astype(np.float32)
            if "targets" in f.attrs:
                tnames = [x.decode() if isinstance(x, bytes) else str(x) for x in f.attrs["targets"]]
            else:
                tnames = ["M1_L", "DLPFC_L", "SMA_L", "rHC_surf", "rHC_deep"]
        ti = tnames.index(target)
        roi_sub = is_roi_all[ti]
        offw_sub = np.where(roi_sub, 0.0, leak).astype(np.float32)

        with h5py.File(voxel_path, "r") as f:
            E_v = f["E"][:][self.pool_eids].astype(np.float32)
            is_roi_v = f["is_roi"][:].astype(bool)
            rnames = [x.decode() if isinstance(x, bytes) else str(x) for x in f["roi_names"][:]]
        if target not in rnames:
            raise ValueError(f"target {target!r} not in voxel roi_names {rnames} ({voxel_path})")
        vi = rnames.index(target)
        off_vox_idx = np.flatnonzero(~is_roi_v[vi])
        self.n_vox_total = int(E_v.shape[1])
        self.roi_sub_idx = np.flatnonzero(roi_sub)
        self.n_roi_sub = int(self.roi_sub_idx.size)
        self.n_vox_off = int(off_vox_idx.size)

        self.E_sub = torch.from_numpy(E_s).to(self.device)
        self.E_roi = torch.from_numpy(E_s[:, self.roi_sub_idx, :]).to(self.device)
        self.E_off = torch.from_numpy(E_v[:, off_vox_idx, :]).to(self.device)
        self.offw_sub = torch.from_numpy(offw_sub).to(self.device)
        self.roi_sub_t = torch.from_numpy(roi_sub).to(self.device)
        self.meta = dict(sid=sid, target=target, itotal=float(total), eps=float(eps), lam=float(lam),
                         pattern=pattern, n_el=self.n_el, pool_eids=self.pool_eids,
                         n_vox_total=self.n_vox_total, n_vox_off=self.n_vox_off,
                         n_sub=int(roi_sub.shape[0]), n_roi_sub=self.n_roi_sub)

    def set_total_penalty(self, total, eps, lam):
        self.total = float(total)
        self.eps = float(eps)
        self.lam = float(lam)
        self.meta["itotal"] = self.total
        self.meta["eps"] = self.eps
        self.meta["lam"] = self.lam

    def eval_scan_fast(self, montages, currents):
        """Exact fast scan over fixed-total current grid (validated against original)."""
        M = len(montages)
        K = len(currents)
        dev = self.device
        mt_all = torch.as_tensor(np.asarray(montages, dtype=np.int64), dtype=torch.long, device=dev)
        c1_all = torch.as_tensor(np.asarray(currents, dtype=np.float32), dtype=torch.float32, device=dev)
        c2_all = float(self.total) - c1_all
        best_score = torch.full((M,), -1e30, dtype=torch.float32, device=dev)
        best_idx = torch.zeros((M,), dtype=torch.long, device=dev)
        best_e = torch.zeros((M,), dtype=torch.float32, device=dev)
        best_v = torch.zeros((M,), dtype=torch.float32, device=dev)
        Bm, Kc = 16, 64
        for ms in range(0, M, Bm):
            me = min(M, ms + Bm)
            mt = mt_all[ms:me]
            p1o = self.E_off[mt[:, 0]] - self.E_off[mt[:, 1]]
            p2o = self.E_off[mt[:, 2]] - self.E_off[mt[:, 3]]
            p1r = self.E_roi[mt[:, 0]] - self.E_roi[mt[:, 1]]
            p2r = self.E_roi[mt[:, 2]] - self.E_roi[mt[:, 3]]
            Ao = torch.sqrt((p1o * p1o).sum(-1))
            Bo = torch.sqrt((p2o * p2o).sum(-1))
            Do = torch.abs((p1o * p2o).sum(-1))
            cr = torch.linalg.cross(p1o, p2o, dim=-1)
            Cro = torch.sqrt((cr * cr).sum(-1))
            coso = Do / torch.clamp_min(Ao * Bo, 1e-12)
            Ar = torch.sqrt((p1r * p1r).sum(-1))
            Br = torch.sqrt((p2r * p2r).sum(-1))
            Dr = torch.abs((p1r * p2r).sum(-1))
            cr = torch.linalg.cross(p1r, p2r, dim=-1)
            Crr = torch.sqrt((cr * cr).sum(-1))
            cosr = Dr / torch.clamp_min(Ar * Br, 1e-12)
            for cs in range(0, K, Kc):
                ce = min(K, cs + Kc)
                s1 = (c1_all[cs:ce] * 1e-3)[None, :, None]
                s2 = (c2_all[cs:ce] * 1e-3)[None, :, None]
                m1 = s1 * Ao[:, None, :]
                m2 = s2 * Bo[:, None, :]
                hi = torch.maximum(m1, m2)
                lo = torch.minimum(m1, m2)
                d = torch.sqrt(torch.clamp_min(m1 * m1 + m2 * m2 - 2.0 * s1 * s2 * Do[:, None, :], 0.0))
                ti_long = 2.0 * (s1 * s2) * Cro[:, None, :] / torch.clamp_min(d, 1e-12)
                tio = torch.where(lo <= hi * coso[:, None, :], 2.0 * lo, ti_long)
                tio = torch.nan_to_num(tio, nan=0.0, posinf=0.0, neginf=0.0)
                v = (tio >= THRESH).sum(-1).to(torch.float32) / float(self.n_vox_total)
                del m1, m2, hi, lo, d, ti_long, tio
                m1 = s1 * Ar[:, None, :]
                m2 = s2 * Br[:, None, :]
                hi = torch.maximum(m1, m2)
                lo = torch.minimum(m1, m2)
                d = torch.sqrt(torch.clamp_min(m1 * m1 + m2 * m2 - 2.0 * s1 * s2 * Dr[:, None, :], 0.0))
                ti_long = 2.0 * (s1 * s2) * Crr[:, None, :] / torch.clamp_min(d, 1e-12)
                tir = torch.where(lo <= hi * cosr[:, None, :], 2.0 * lo, ti_long)
                tir = torch.nan_to_num(tir, nan=0.0, posinf=0.0, neginf=0.0)
                er = tir.mean(-1)
                del m1, m2, hi, lo, d, ti_long, tir
                score = er - self.lam * torch.relu(v - self.eps)
                sc_max, idx_local = score.max(dim=1)
                rows = torch.arange(ms, me, device=dev)
                better = sc_max > best_score[ms:me]
                if better.any():
                    sel_rows = rows[better]
                    pl = idx_local[better]
                    best_score[sel_rows] = sc_max[better]
                    best_idx[sel_rows] = cs + pl
                    best_e[sel_rows] = er[better, pl]
                    best_v[sel_rows] = v[better, pl]
            del p1o, p2o, p1r, p2r
        bi = best_idx.cpu().numpy()
        i1 = np.asarray(currents, dtype=np.float64)[bi]
        return {"i1": i1, "i2": self.total - i1,
                "score": best_score.cpu().numpy().astype(np.float64),
                "e_roi": best_e.cpu().numpy().astype(np.float64),
                "v_off_vox": best_v.cpu().numpy().astype(np.float64),
                "best_current_index": bi}

    def raw_metrics_batch(self, montages, i1, i2):
        M = len(montages)
        mt_all = torch.as_tensor(np.asarray(montages, dtype=np.int64), dtype=torch.long, device=self.device)
        i1_all = torch.as_tensor(np.asarray(i1, dtype=np.float32), device=self.device)
        i2_all = torch.as_tensor(np.asarray(i2, dtype=np.float32), device=self.device)
        out_e = np.empty(M, np.float32)
        out_cov = np.empty(M, np.float32)
        out_vv = np.empty(M, np.float32)
        out_vs = np.empty(M, np.float32)
        bs = 16
        for st in range(0, M, bs):
            en = min(M, st + bs)
            mt = mt_all[st:en]
            s1 = (i1_all[st:en] * 1e-3)[:, None, None]
            s2 = (i2_all[st:en] * 1e-3)[:, None, None]
            p1 = self.E_sub[mt[:, 0]] - self.E_sub[mt[:, 1]]
            p2 = self.E_sub[mt[:, 2]] - self.E_sub[mt[:, 3]]
            ti_s = ti_envelope(p1 * s1, p2 * s2)
            roit = ti_s[:, self.roi_sub_t]
            out_e[st:en] = roit.mean(-1).cpu().numpy()
            out_cov[st:en] = ((roit >= THRESH).sum(-1).double() / float(self.n_roi_sub)).cpu().numpy()
            out_vs[st:en] = ((ti_s >= THRESH).double() * self.offw_sub.double()[None, :]).sum(-1).cpu().numpy()
            del ti_s, p1, p2, roit
            p1o = self.E_off[mt[:, 0]] - self.E_off[mt[:, 1]]
            p2o = self.E_off[mt[:, 2]] - self.E_off[mt[:, 3]]
            tio = ti_envelope(p1o * s1, p2o * s2)
            out_vv[st:en] = ((tio >= THRESH).sum(-1).float() / float(self.n_vox_total)).cpu().numpy()
            del tio, p1o, p2o
        return {"e_roi": out_e.astype(np.float64), "coverage": out_cov.astype(np.float64),
                "v_off_vox": out_vv.astype(np.float64), "v_off_surf": out_vs.astype(np.float64)}


def build_aal_row_map(pool_eids, dense_eids, n_rows: int) -> list[int]:
    """Map global electrode ids to E rows in an AAL3v1 voxel file.

    eid < 75 -> row eid.  eid >= 75 -> row 75 + index_of(eid in attrs['dense_eids']).
    The extended voxel file contains 75 original + all dense (target+control) rows,
    so dense ids are never equal to their matrix row index in general.
    """
    dense_list = [int(x) for x in (dense_eids or [])]
    if len(set(dense_list)) != len(dense_list):
        raise ValueError("dense_eids contains duplicates")
    dense_pos = {int(e): i for i, e in enumerate(dense_list)}
    rows = []
    for eid in pool_eids:
        eid = int(eid)
        if 0 <= eid < 75:
            row = eid
        else:
            if not dense_list:
                raise ValueError(
                    f"electrode eid {eid} >= 75 but voxel file has no attrs['dense_eids']")
            if eid not in dense_pos:
                raise ValueError(f"dense electrode eid {eid} not found in attrs['dense_eids'] "
                                 f"(n_dense={len(dense_list)})")
            row = 75 + dense_pos[eid]
        if row < 0 or row >= int(n_rows):
            raise ValueError(f"electrode eid {eid} maps to row {row} outside E rows [0,{n_rows})")
        rows.append(int(row))
    return rows


class AALVoxelEvaluator:
    """AAL3v1 2 mm GM-voxel evaluator for protocol v3.1 (§2 metrics / §9.1).

    Uses ``labels == roi_label`` as ROI; metrics are evaluated on the full
    2 mm GM voxel grid of that subject (``n_vox_total = E.shape[1] = len(labels)``).
    Pool montages are always pool-local indices into ``pool_eids``; the evaluator
    maps each global eid to its E matrix row via attrs['dense_eids'] when needed.
    """

    def __init__(self, sid, target, total, pool_eids, voxel_path, labels_path,
                 eps, lam, roi_label=None, pattern="any", device="cuda",
                 batch_candidates=96):
        ensure_deps()
        self.sid, self.target, self.total = sid, target, float(total)
        self.eps, self.lam = float(eps), float(lam)
        self.pattern = pattern
        self.batch_candidates = int(batch_candidates)
        self.pool_eids = [int(x) for x in pool_eids]
        self.n_el = len(self.pool_eids)
        if device != "cpu" and not torch.cuda.is_available():
            log("CUDA not available; falling back to CPU")
            device = "cpu"
        self.device = torch.device(device)
        if not os.path.exists(voxel_path):
            raise FileNotFoundError(f"voxel h5 not found: {voxel_path}")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"labels npz not found: {labels_path}")
        with h5py.File(voxel_path, "r") as f:
            if "E" not in f:
                raise ValueError(f"voxel h5 has no 'E' dataset: {voxel_path}")
            shp = tuple(f["E"].shape)
            if len(shp) != 3 or shp[2] != 3:
                raise ValueError(f"voxel h5 E must be [n_elec, n_vox, 3], got {shp} ({voxel_path})")
            raw_dense_eids = f.attrs.get("dense_eids", None)
            if raw_dense_eids is None:
                dense_eids = []
            else:
                dense_eids = [int(x) for x in np.asarray(raw_dense_eids).ravel().tolist()]
            row_map = build_aal_row_map(self.pool_eids, dense_eids, int(shp[0]))
            E_all = f["E"][:].astype(np.float32)
        if int(E_all.shape[1]) <= 0:
            raise ValueError(f"voxel h5 has zero voxels: {voxel_path}")
        E_sel = E_all[row_map].astype(np.float32, copy=False)
        n_vox = int(E_sel.shape[1])
        z = np.load(labels_path, allow_pickle=True)
        if "labels" not in z:
            raise ValueError(f"labels npz missing key 'labels': {labels_path}")
        labels = np.asarray(z["labels"]).ravel()
        if labels.shape[0] != n_vox:
            raise ValueError(
                f"labels length {labels.shape[0]} != voxel E.shape[1] {n_vox} "
                f"(sid={sid}, target={target}, labels={labels_path}, voxel={voxel_path})")
        if roi_label is None:
            if target not in TARGET_ROI_LABELS:
                raise ValueError(
                    f"unknown target {target!r}; supported AAL3v1 targets: "
                    f"{sorted(TARGET_ROI_LABELS)}; pass roi_label explicitly if intended")
            roi_label = TARGET_ROI_LABELS[target]
        self.roi_label = int(roi_label)
        roi = labels == self.roi_label
        n_roi = int(roi.sum())
        if n_roi <= 0:
            raise ValueError(
                f"AAL3v1 ROI label {self.roi_label} for target {target!r} has 0 voxels "
                f"(sid={sid}, labels={labels_path}, n_vox={n_vox})")
        self.labels = labels
        self.roi_mask = roi
        self.roi_idx = np.flatnonzero(roi).astype(np.int64)
        self.off_idx = np.flatnonzero(~roi).astype(np.int64)
        self.n_vox_total = int(n_vox)
        self.n_roi = int(self.roi_idx.size)
        self.n_vox_off = int(self.off_idx.size)
        self.voxel_path = voxel_path
        self.labels_path = labels_path
        self.row_map = row_map
        self.dense_eids = dense_eids
        E_t = torch.from_numpy(np.ascontiguousarray(E_sel)).to(self.device)
        self.E_sub = E_t
        self.E_roi = E_t.index_select(1, torch.from_numpy(self.roi_idx).to(self.device))
        self.E_off = E_t.index_select(1, torch.from_numpy(self.off_idx).to(self.device))
        self.roi_mask_t = torch.from_numpy(roi).to(self.device)
        self.meta = dict(
            eval_bed="aal3v1", sid=sid, target=target, itotal=float(total),
            eps=float(eps), lam=float(lam), pattern=pattern, n_el=self.n_el,
            pool_eids=self.pool_eids, row_map=row_map,
            n_vox_total=self.n_vox_total, n_roi=self.n_roi,
            n_vox_off=self.n_vox_off, roi_label=self.roi_label,
            voxel_path=voxel_path, labels_path=labels_path,
            n_dense_file_columns=len(dense_eids),
        )

    def set_total_penalty(self, total, eps, lam):
        self.total = float(total)
        self.eps = float(eps)
        self.lam = float(lam)
        self.meta["itotal"] = self.total
        self.meta["eps"] = self.eps
        self.meta["lam"] = self.lam

    def _scan(self, montages, currents, want_score=True, want_max_e=False):
        M = len(montages)
        K = len(currents)
        if M == 0 or K == 0:
            raise ValueError("scan requires non-empty montages and currents")
        dev = self.device
        mt_np = np.asarray(montages, dtype=np.int64)
        if mt_np.ndim != 2 or mt_np.shape[1] != 4:
            raise ValueError(f"montages must have shape [M,4], got {mt_np.shape}")
        if int(mt_np.min()) < 0 or int(mt_np.max()) >= self.n_el:
            raise ValueError(f"montage pool indices outside [0,{self.n_el})")
        mt_all = torch.as_tensor(mt_np, dtype=torch.long, device=dev)
        c1_all = torch.as_tensor(np.asarray(currents, dtype=np.float32),
                                 dtype=torch.float32, device=dev)
        c2_all = float(self.total) - c1_all
        out = {}
        if want_score:
            best_score = torch.full((M,), -1e30, dtype=torch.float32, device=dev)
            best_idx = torch.zeros((M,), dtype=torch.long, device=dev)
            best_e = torch.zeros((M,), dtype=torch.float32, device=dev)
            best_v = torch.zeros((M,), dtype=torch.float32, device=dev)
            best_cov = torch.zeros((M,), dtype=torch.float32, device=dev)
        if want_max_e:
            max_e = torch.full((M,), -1e30, dtype=torch.float32, device=dev)
            max_e_idx = torch.zeros((M,), dtype=torch.long, device=dev)
        Bm, Kc = 16, 64
        for ms in range(0, M, Bm):
            block_end = min(M, ms + Bm)
            mt = mt_all[ms:block_end]
            p1o = self.E_off[mt[:, 0]] - self.E_off[mt[:, 1]]
            p2o = self.E_off[mt[:, 2]] - self.E_off[mt[:, 3]]
            p1r = self.E_roi[mt[:, 0]] - self.E_roi[mt[:, 1]]
            p2r = self.E_roi[mt[:, 2]] - self.E_roi[mt[:, 3]]
            Ao = torch.sqrt((p1o * p1o).sum(-1))
            Bo = torch.sqrt((p2o * p2o).sum(-1))
            Do = torch.abs((p1o * p2o).sum(-1))
            cr = torch.linalg.cross(p1o, p2o, dim=-1)
            Cro = torch.sqrt((cr * cr).sum(-1))
            coso = Do / torch.clamp_min(Ao * Bo, 1e-12)
            Ar = torch.sqrt((p1r * p1r).sum(-1))
            Br = torch.sqrt((p2r * p2r).sum(-1))
            Dr = torch.abs((p1r * p2r).sum(-1))
            cr = torch.linalg.cross(p1r, p2r, dim=-1)
            Crr = torch.sqrt((cr * cr).sum(-1))
            cosr = Dr / torch.clamp_min(Ar * Br, 1e-12)
            for cs in range(0, K, Kc):
                ce = min(K, cs + Kc)
                s1 = (c1_all[cs:ce] * 1e-3)[None, :, None]
                s2 = (c2_all[cs:ce] * 1e-3)[None, :, None]
                m1 = s1 * Ao[:, None, :]
                m2 = s2 * Bo[:, None, :]
                hi = torch.maximum(m1, m2)
                lo = torch.minimum(m1, m2)
                d = torch.sqrt(torch.clamp_min(
                    m1 * m1 + m2 * m2 - 2.0 * s1 * s2 * Do[:, None, :], 0.0))
                ti_long = 2.0 * (s1 * s2) * Cro[:, None, :] / torch.clamp_min(d, 1e-12)
                tio = torch.where(lo <= hi * coso[:, None, :], 2.0 * lo, ti_long)
                tio = torch.nan_to_num(tio, nan=0.0, posinf=0.0, neginf=0.0)
                if want_score:
                    v = (tio >= THRESH).sum(-1).to(torch.float32) / float(self.n_vox_total)
                del m1, m2, hi, lo, d, ti_long, tio
                m1 = s1 * Ar[:, None, :]
                m2 = s2 * Br[:, None, :]
                hi = torch.maximum(m1, m2)
                lo = torch.minimum(m1, m2)
                d = torch.sqrt(torch.clamp_min(
                    m1 * m1 + m2 * m2 - 2.0 * s1 * s2 * Dr[:, None, :], 0.0))
                ti_long = 2.0 * (s1 * s2) * Crr[:, None, :] / torch.clamp_min(d, 1e-12)
                tir = torch.where(lo <= hi * cosr[:, None, :], 2.0 * lo, ti_long)
                tir = torch.nan_to_num(tir, nan=0.0, posinf=0.0, neginf=0.0)
                er = tir.mean(-1)
                if want_max_e:
                    me, idxm = er.max(dim=1)
                    rows = torch.arange(ms, block_end, device=dev)
                    better_e = me > max_e[ms:block_end]
                    if better_e.any():
                        sel_rows = rows[better_e]
                        max_e[sel_rows] = me[better_e]
                        max_e_idx[sel_rows] = cs + idxm[better_e]
                if want_score:
                    cov = ((tir >= THRESH).sum(-1).to(torch.float32)
                           / float(self.n_roi))
                    del m1, m2, hi, lo, d, ti_long, tir
                    score = er - self.lam * torch.relu(v - self.eps)
                    sc_max, idx_local = score.max(dim=1)
                    rows = torch.arange(ms, block_end, device=dev)
                    better = sc_max > best_score[ms:block_end]
                    if better.any():
                        sel_rows = rows[better]
                        pl = idx_local[better]
                        best_score[sel_rows] = sc_max[better]
                        best_idx[sel_rows] = cs + pl
                        best_e[sel_rows] = er[better, pl]
                        best_v[sel_rows] = v[better, pl]
                        best_cov[sel_rows] = cov[better, pl]
                    del cov, score, sc_max, idx_local
                else:
                    del m1, m2, hi, lo, d, ti_long, tir
            del p1o, p2o, p1r, p2r
        if want_score:
            bi = best_idx.cpu().numpy().astype(np.int64)
            c_np = np.asarray(currents, dtype=np.float64)
            i1 = c_np[bi]
            i2 = self.total - i1
            out.update({
                "i1": i1, "i2": i2, "i1_mA": i1, "i2_mA": i2,
                "score": best_score.cpu().numpy().astype(np.float64),
                "e_roi": best_e.cpu().numpy().astype(np.float64),
                "coverage": best_cov.cpu().numpy().astype(np.float64),
                "v_off_vox": best_v.cpu().numpy().astype(np.float64),
                "best_current_index": bi,
            })
        if want_max_e:
            idx_np = max_e_idx.cpu().numpy().astype(np.int64)
            c_np = np.asarray(currents, dtype=np.float64)
            ai1 = c_np[idx_np]
            out.update({
                "max_e_roi": max_e.cpu().numpy().astype(np.float64),
                "argmax_i1": ai1,
                "argmax_i2": self.total - ai1,
                "argmax_i1_mA": ai1,
                "argmax_i2_mA": self.total - ai1,
                "argmax_current_index": idx_np,
            })
        return out

    def eval_scan_fast(self, montages, currents):
        """Per montage choose current maximizing score over the grid (score scan)."""
        return self._scan(montages, currents, want_score=True, want_max_e=False)

    def eval_scan_max_e_roi(self, montages, currents):
        """Per montage max E_ROI over the grid + argmax current (§7 M_k building block)."""
        return self._scan(montages, currents, want_score=False, want_max_e=True)

    def eval_scan_both(self, montages, currents):
        """Single pass returning both the score-optimal scan and per-montage max E_ROI."""
        return self._scan(montages, currents, want_score=True, want_max_e=True)

    def raw_metrics_batch(self, montages, i1, i2):
        M = len(montages)
        if M == 0:
            empty = np.zeros((0,), dtype=np.float64)
            return {"e_roi": empty, "coverage": empty.copy(),
                    "v_off_vox": empty.copy(), "v_off_surf": empty.copy()}
        mt_all = torch.as_tensor(np.asarray(montages, dtype=np.int64),
                                 dtype=torch.long, device=self.device)
        i1_all = torch.as_tensor(np.asarray(i1, dtype=np.float32), device=self.device)
        i2_all = torch.as_tensor(np.asarray(i2, dtype=np.float32), device=self.device)
        out_e = np.empty(M, np.float32)
        out_cov = np.empty(M, np.float32)
        out_vv = np.empty(M, np.float32)
        out_vs = np.zeros(M, np.float32)
        bs = 16
        for st in range(0, M, bs):
            en = min(M, st + bs)
            mt = mt_all[st:en]
            s1 = (i1_all[st:en] * 1e-3)[:, None, None]
            s2 = (i2_all[st:en] * 1e-3)[:, None, None]
            p1 = self.E_sub[mt[:, 0]] - self.E_sub[mt[:, 1]]
            p2 = self.E_sub[mt[:, 2]] - self.E_sub[mt[:, 3]]
            ti = ti_envelope(p1 * s1, p2 * s2)
            tir = ti[:, self.roi_mask_t]
            out_e[st:en] = tir.mean(-1).cpu().numpy()
            out_cov[st:en] = ((tir >= THRESH).sum(-1).double()
                              / float(self.n_roi)).cpu().numpy()
            tio = ti[:, ~self.roi_mask_t]
            out_vv[st:en] = ((tio >= THRESH).sum(-1).double()
                             / float(self.n_vox_total)).cpu().numpy()
            del ti, p1, p2, tir, tio
        return {"e_roi": out_e.astype(np.float64),
                "coverage": out_cov.astype(np.float64),
                "v_off_vox": out_vv.astype(np.float64),
                "v_off_surf": out_vs.astype(np.float64)}


# --------------------------------------------------------------------------
# Zone-occupancy constrained population operators (protocol v4, D2-A / D7-B)
# --------------------------------------------------------------------------

def _zone_arrays_and_map(zone_pool_indices, spec=None):
    _ensure_np()
    if zone_pool_indices is None:
        raise ValueError("zone_pool_indices is required for constrained zone patterns")
    zone_arrays = []
    zone_of = {}
    for z, idxs in enumerate(zone_pool_indices):
        arr = sorted(int(x) for x in idxs)
        if len(set(arr)) != len(arr):
            raise ValueError(f"zone {z}: duplicate pool indices")
        for x in arr:
            if x in zone_of:
                raise ValueError(f"pool index {x} appears in multiple zones")
            zone_of[x] = z
        zone_arrays.append(np.asarray(arr, dtype=np.int64))
    if spec is not None and getattr(spec, "constrained", False):
        if len(zone_arrays) != spec.n_zones:
            raise ValueError(
                f"zone_pool_indices has {len(zone_arrays)} zones, spec has {spec.n_zones}")
    return zone_arrays, zone_of


def _feasible_pattern_list(spec, feasible_patterns):
    if not spec.constrained:
        return []
    pats = feasible_patterns if feasible_patterns is not None else list(spec.allowed_patterns or [])
    pats = [tuple(int(x) for x in p) for p in pats]
    if not pats:
        raise ValueError(f"pattern {spec.name!r}: no feasible zone patterns")
    for p in pats:
        if len(p) != spec.n_zones or sum(p) != 4 or any(c < 0 for c in p):
            raise ValueError(f"pattern {spec.name!r}: invalid zone pattern {p}")
    return pats


def _normalize_zone_sampling(zone_sampling, zone_arrays):
    """Validate/normalize shallow hotspot sampling config against zone pools.

    zone_sampling keys (local pool indices):
      active_zone, p_background, hotspot_local_indices, background_local_indices
    All active-zone candidates must be partitioned into hotspot/background.
    """
    if not zone_sampling:
        return None
    active = int(zone_sampling.get("active_zone", 1))
    if active < 0 or active >= len(zone_arrays):
        raise ValueError(f"zone_sampling active_zone {active} out of range")
    if "hot" in zone_sampling and "bg" in zone_sampling and "hotspot_local_indices" not in zone_sampling:
        hot = np.asarray(sorted(int(x) for x in zone_sampling.get("hot").tolist()), dtype=np.int64)
        bg = np.asarray(sorted(int(x) for x in zone_sampling.get("bg").tolist()), dtype=np.int64)
    else:
        hot = np.asarray(sorted(int(x) for x in zone_sampling.get("hotspot_local_indices", [])), dtype=np.int64)
        bg = np.asarray(sorted(int(x) for x in zone_sampling.get("background_local_indices", [])), dtype=np.int64)
    hset, bset = set(int(x) for x in hot.tolist()), set(int(x) for x in bg.tolist())
    aset = set(int(x) for x in zone_arrays[active].tolist())
    if hset & bset:
        raise ValueError("zone_sampling hotspot/background overlap")
    if (hset | bset) != aset:
        raise ValueError(
            f"zone_sampling hotspot/background do not partition zone {active} pool "
            f"({len(hset)} hot, {len(bset)} bg, {len(aset)} zone)")
    p = float(zone_sampling.get("p_background", 0.3))
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"zone_sampling p_background out of [0,1]: {p}")
    return {"active_zone": active, "p_background": p, "hot": hot, "bg": bg}


def build_shallow_zone_sampling(tc, zones, pool_eids, pool_index, zone_pool_indices):
    """Build GA zone_sampling config from a shallow-revision dense target block."""
    if str((tc or {}).get("sampling_policy") or "") != "shallow_hotspot_bg_0.3":
        return None
    if len(zones) != 2:
        raise ValueError("shallow_hotspot_bg_0.3 requires 2 zones")
    bg_global = set()
    for z in zones:
        bg_global.update(int(e) for e in z.get("background_eids", []))
    zone1_ids = [int(e) for e in zones[1].get("zone_pool_eids", [])]
    zone0_ids = [int(e) for e in zones[0].get("zone_pool_eids", [])]
    if bg_global & set(int(e) for e in zone0_ids):
        raise ValueError("background eids must belong to secondary zone pool (zone 1)")
    if not bg_global:
        raise ValueError("shallow_hotspot_bg_0.3 requires non-empty background_eids")
    if any(int(e) not in pool_index for e in bg_global):
        raise ValueError("background eids not present in pool_eids")
    bg_local = sorted(pool_index[e] for e in zone1_ids if e in bg_global)
    hot_local = sorted(pool_index[e] for e in zone1_ids if e not in bg_global)
    if not bg_local or not hot_local:
        raise ValueError("shallow_hotspot_bg_0.3 requires non-empty hotspot and background pools")
    if (set(bg_local) | set(hot_local)) != set(int(x) for x in zone_pool_indices[1]):
        raise ValueError("shallow zone1 hotspot/background do not partition zone1 pool")
    return {
        "policy": "shallow_hotspot_bg_0.3",
        "active_zone": 1,
        "p_background": float(tc.get("p_background_secondary", 0.3)),
        "hotspot_local_indices": hot_local,
        "background_local_indices": bg_local,
        "hotspot_eids": sorted(int(pool_eids[i]) for i in hot_local),
        "background_eids": sorted(int(pool_eids[i]) for i in bg_local),
    }


def _draw_candidates_zone(rng, z, c, zone_arrays, used, zone_sampler=None):
    """Draw c distinct electrodes from zone z (updating used set).

    For the sampler active zone (shallow secondary slot): each draw takes the
    background branch with probability p_background (0.3) and the secondary
    hotspot branch otherwise; empty branches fall back to the other branch.
    Other zones / no sampler use uniform without replacement.
    """
    c = int(c)
    if c <= 0:
        return []
    if zone_sampler is None or z != zone_sampler["active_zone"]:
        arr = [int(x) for x in zone_arrays[z] if int(x) not in used]
        if len(arr) < c:
            raise RuntimeError(f"zone {z}: available pool {len(arr)} < required count {c}")
        idx = rng.choice(len(arr), size=c, replace=False)
        vals = [int(arr[int(i)]) for i in idx]
        used.update(vals)
        return vals
    p_bg = float(zone_sampler["p_background"])
    hot = [int(x) for x in zone_sampler["hot"].tolist()]
    bg = [int(x) for x in zone_sampler["bg"].tolist()]
    out = []
    for _ in range(c):
        want_bg = bool(rng.random() < p_bg)
        primary = bg if want_bg else hot
        secondary = hot if want_bg else bg
        cand = [x for x in primary if x not in used]
        if not cand:
            cand = [x for x in secondary if x not in used]
        if not cand:
            raise RuntimeError(
                f"zone {z}: no available hotspot/background candidates for shallow sampling")
        val = int(cand[int(rng.integers(0, len(cand)))])
        out.append(val)
        used.add(val)
    return out


def _sample_row_zone(rng, zone_arrays, counts, zone_sampler=None):
    chosen = []
    used = set()
    for z, c in enumerate(counts):
        c = int(c)
        if c <= 0:
            continue
        arr = zone_arrays[z]
        if len(arr) < c:
            raise RuntimeError(f"zone {z}: pool size {len(arr)} < required count {c}")
        chosen.extend(_draw_candidates_zone(rng, z, c, zone_arrays, used, zone_sampler))
    if len(chosen) != 4 or len(set(chosen)) != 4:
        raise RuntimeError("internal zone pattern sampling failure")
    out = np.asarray(chosen, dtype=np.int64)
    rng.shuffle(out)
    return out


def sample_population_any(rng, pop_size, n_el):
    _ensure_np()
    return np.stack([rng.choice(n_el, 4, replace=False) for _ in range(pop_size)]).astype(np.int64)


def sample_population_zone(rng, pop_size, spec, zone_pool_indices, feasible_patterns=None,
                           zone_sampling=None):
    """Sample a population over feasible zone patterns (count-only, shuffled slots).

    When zone_sampling is provided (shallow revision), the active secondary slot
    draws 70% secondary-hotspot / 30% background instead of uniform zone1.
    """
    _ensure_np()
    zone_arrays, _ = _zone_arrays_and_map(zone_pool_indices, spec)
    zone_sampler = _normalize_zone_sampling(zone_sampling, zone_arrays)
    pats = _feasible_pattern_list(spec, feasible_patterns)
    rows = []
    for _ in range(pop_size):
        p = pats[int(rng.integers(0, len(pats)))]
        rows.append(_sample_row_zone(rng, zone_arrays, p, zone_sampler))
    return np.stack(rows).astype(np.int64)


def repair_population_any(pop, rng, n_el):
    _ensure_np()
    out = pop.copy()
    for idx in range(len(out)):
        e = [int(x) for x in out[idx]]
        used = set()
        for k in range(4):
            if e[k] in used or e[k] < 0 or e[k] >= n_el:
                cand = [x for x in range(n_el) if x not in used]
                if not cand:
                    raise RuntimeError("cannot repair genotype: pool too small")
                e[k] = int(cand[int(rng.integers(0, len(cand)))])
            used.add(e[k])
        out[idx] = np.asarray(e, dtype=np.int64)
    return out


def repair_population_zone(pop, rng, spec, zone_pool_indices, feasible_patterns=None,
                           zone_sampling=None):
    """Repair genotypes to distinct electrodes with occupancy in feasible patterns.

    1) valid distinct + occupancy in feasible patterns -> keep;
    2) otherwise pick a feasible pattern maximizing the number of retainable
       alleles (closest occupancy; ties broken uniformly at random), keep those
       genes and sample missing alleles without replacement from gap zones;
    3) if a gap zone has no candidates left, resample the whole row per pattern.

    With zone_sampling (shallow revision), gap fills in the active secondary zone
    use the 70% hotspot / 30% background draw.
    """
    _ensure_np()
    zone_arrays, zone_of = _zone_arrays_and_map(zone_pool_indices, spec)
    zone_sampler = _normalize_zone_sampling(zone_sampling, zone_arrays)
    pats = _feasible_pattern_list(spec, feasible_patterns)
    pat_set = set(pats)
    k_n = spec.n_zones
    out = pop.copy()
    for idx in range(len(out)):
        e = [int(x) for x in out[idx]]
        valid_distinct = (len(set(e)) == 4 and all(x in zone_of for x in e))
        if valid_distinct:
            counts = [0] * k_n
            for x in e:
                counts[zone_of[x]] += 1
            if tuple(counts) in pat_set:
                continue
        scored = []
        best_keep = -1
        for p in pats:
            used_cnt = [0] * k_n
            kept_used = set()
            keep_mask = [False] * 4
            kept = 0
            for i, x in enumerate(e):
                if x in kept_used or x not in zone_of:
                    continue
                z = zone_of[x]
                if used_cnt[z] < p[z]:
                    keep_mask[i] = True
                    used_cnt[z] += 1
                    kept_used.add(x)
                    kept += 1
            if kept > best_keep:
                best_keep = kept
                scored = [(p, keep_mask, used_cnt)]
            elif kept == best_keep:
                scored.append((p, keep_mask, used_cnt))
        p, keep_mask, used_cnt = scored[int(rng.integers(0, len(scored)))]
        new_e = [None] * 4
        used = set()
        for i in range(4):
            if keep_mask[i]:
                new_e[i] = e[i]
                used.add(e[i])
        need = [int(p[z]) - int(used_cnt[z]) for z in range(k_n)]
        slot_zones = []
        for z in range(k_n):
            slot_zones.extend([z] * max(0, need[z]))
        if len(slot_zones) != sum(1 for v in new_e if v is None):
            out[idx] = _sample_row_zone(rng, zone_arrays, p, zone_sampler)
            continue
        resample_whole = False
        si = 0
        for i in range(4):
            if new_e[i] is not None:
                continue
            z = slot_zones[si]
            si += 1
            if zone_sampler is None or z != zone_sampler["active_zone"]:
                arr = [int(x) for x in zone_arrays[z] if int(x) not in used]
                if not arr:
                    resample_whole = True
                    break
                val = int(arr[int(rng.integers(0, len(arr)))])
            else:
                try:
                    val = int(_draw_candidates_zone(rng, z, 1, zone_arrays, used, zone_sampler)[0])
                except RuntimeError:
                    resample_whole = True
                    break
            new_e[i] = val
            used.add(val)
        if resample_whole:
            out[idx] = _sample_row_zone(rng, zone_arrays, p, zone_sampler)
        else:
            out[idx] = np.asarray(new_e, dtype=np.int64)
    return out


def reproduce(pop, fitness, rng, n_el, spec, zone_pool_indices=None, feasible_patterns=None,
              zone_sampling=None):
    _ensure_np()
    pop_size = len(pop)
    order = np.argsort(-fitness, kind="stable")
    n_elite = max(1, int(round(ELITE * pop_size)))
    n_parents = max(2, int(round(PARENTS * pop_size)))
    parent_pool = order[:n_parents]
    new = [pop[i].copy() for i in order[:n_elite]]
    constrained = spec is not None and spec.constrained
    zone_arrays = zone_of = zone_sampler = None
    if constrained and zone_sampling is not None:
        zone_arrays, zone_of = _zone_arrays_and_map(zone_pool_indices, spec)
        zone_sampler = _normalize_zone_sampling(zone_sampling, zone_arrays)
    while len(new) < pop_size:
        a = int(rng.choice(parent_pool))
        b = int(rng.choice(parent_pool))
        if rng.random() < CROSS:
            mask = rng.random(4) < 0.5
            child = np.where(mask, pop[a], pop[b])
        else:
            child = pop[a].copy()
        if rng.random() < MUT:
            for k in range(4):
                if rng.random() < 0.12:
                    if zone_sampler is not None:
                        old = int(child[k])
                        z = zone_of.get(old, None)
                        if z is None:
                            child[k] = int(rng.integers(0, n_el))
                        elif z == zone_sampler["active_zone"]:
                            child[k] = int(_draw_candidates_zone(
                                rng, z, 1, zone_arrays, set(), zone_sampler)[0])
                        else:
                            arr = zone_arrays[z]
                            child[k] = int(arr[int(rng.integers(0, len(arr)))])
                    else:
                        child[k] = int(rng.integers(0, n_el))
        new.append(child)
    new = np.stack(new)
    if constrained:
        return repair_population_zone(new, rng, spec, zone_pool_indices, feasible_patterns,
                                      zone_sampling=zone_sampler)
    return repair_population_any(new, rng, n_el)


# --------------------------------------------------------------------------
# Stage 1 / Stage 2
# --------------------------------------------------------------------------

def run_stage1(ev, case_dir, case_idx, n_seeds, opts):
    _ensure_np()
    t0 = time.time()
    s1_dir = os.path.join(case_dir, "stage1")
    ensure_dir(s1_dir)
    sid, target, total = ev.sid, ev.target, ev.total
    spec = opts["pattern"]
    pool_eids = [int(x) for x in opts["pool_eids"]]
    constrained = bool(getattr(spec, "constrained", False))
    if constrained:
        zone_pool_indices = opts.get("zone_pool_indices")
        zone_arrays, zone_of = _zone_arrays_and_map(zone_pool_indices, spec)
        feasible_zone_patterns = _feasible_pattern_list(
            spec, opts.get("feasible_zone_patterns"))
        zone_names = list(spec.zone_names)
        zone_scope = opts.get("zone_scope") or ""
        zone_pool_eids_global = opts.get("zone_pool_eids")
        if not zone_pool_eids_global or len(zone_pool_eids_global) != spec.n_zones:
            zone_pool_eids_global = [[int(pool_eids[int(i)]) for i in sorted(z)]
                                     for z in (arc.tolist() for arc in zone_arrays)]
        if len(zone_arrays) != spec.n_zones:
            raise ValueError(
                f"zone pools ({len(zone_arrays)}) != spec.zones ({spec.n_zones})")
        zone_sampling_cfg = opts.get("zone_sampling")
        zone_sampler = _normalize_zone_sampling(zone_sampling_cfg, zone_arrays)
        background_global = set(
            int(x) for x in (zone_sampling_cfg or {}).get("background_eids", [])
        ) if zone_sampler is not None else set()
    else:
        zone_pool_indices = None
        zone_arrays, zone_of = None, None
        feasible_zone_patterns = []
        zone_names = []
        zone_scope = ""
        zone_pool_eids_global = []
        zone_sampling_cfg = None
        zone_sampler = None
        background_global = set()
    seed_indices = list(opts["seed_indices"])
    base_seed = int(opts.get("base_seed", BASE_SEED))
    early = opts.get("early_stop") or {}
    es_target = early.get("target_score")
    es_min_gens = int(early.get("min_gens", 3))
    es_patience = early.get("patience")
    adaptive = opts.get("adaptive_gens") or {}
    adaptive_on = bool(adaptive.get("enabled"))
    adaptive_min_gens = int(adaptive.get("min_gens", es_min_gens))
    adaptive_patience = int(adaptive.get("patience", 3))
    adaptive_tol = float(adaptive.get("tol", 0.002))
    gens_limit = int(opts.get("gens_limit") or GENS)
    grid_name = str(opts.get("stage1_grid") or "legacy").strip().lower()
    currents = stage1_grid_currents(total, grid_name, legacy_step=STAGE1_STEP)

    if constrained:
        log(f"Stage1 {sid}/{target}/{total:.0f}mA pattern={spec.name} N_pool={ev.n_el} "
            f"zones={zone_names} zone_sizes={[int(len(z)) for z in zone_arrays]} "
            f"feasible_patterns={[zone_pattern_code(p) for p in feasible_zone_patterns]} "
            f"pop={POP} gens={gens_limit} seeds={n_seeds} "
            f"grid={grid_name} currents={len(currents)} ({currents[0]:.2f}..{currents[-1]:.2f})"
            + (f" adaptive_gens(patience={adaptive_patience}, tol={adaptive_tol})" if adaptive_on else ""))
    else:
        log(f"Stage1 {sid}/{target}/{total:.0f}mA pattern={spec.name} N_pool={ev.n_el} "
            f"pop={POP} gens={gens_limit} seeds={n_seeds} "
            f"grid={grid_name} currents={len(currents)} ({currents[0]:.2f}..{currents[-1]:.2f})"
            + (f" adaptive_gens(patience={adaptive_patience}, tol={adaptive_tol})" if adaptive_on else ""))

    def annotate(e):
        g = [int(pool_eids[int(x)]) for x in e]
        if constrained:
            counts = [0] * spec.n_zones
            zids = []
            for x in e:
                z = int(zone_of[int(x)])
                counts[z] += 1
                zids.append(z)
            zpat = zone_pattern_code(counts)
            zocc = "-".join(str(c) for c in counts)
            zids_str = ",".join(str(z) for z in zids)
            nz_used = int(sum(1 for c in counts if c > 0))
        else:
            zpat, zocc, zids_str, nz_used = "", "", "", 0
        return {
            "elec4_gid": "-".join(str(x) for x in g),
            "e0_gid": g[0], "e1_gid": g[1], "e2_gid": g[2], "e3_gid": g[3],
            "zone_pattern": zpat,
            "zone_occupancy": zocc,
            "zone_ids": zids_str,
            "n_zones_used": nz_used,
            "n_dense_used": int(sum(x >= 75 for x in g)),
            "n_background_used": int(sum(1 for x in g if x in background_global)) if background_global else 0,
            "canonical_montage_gid": gid_montage_key(e, pool_eids),
        }

    all_final_rows, all_gen_rows, all_history_best, seeds_info = [], [], [], []
    for si_pos, si in enumerate(seed_indices):
        seed = int(base_seed + 1000 * case_idx + 17 * si)
        rng = np.random.default_rng(seed)
        if constrained:
            pop = sample_population_zone(rng, POP, spec, zone_pool_indices,
                                         feasible_zone_patterns,
                                         zone_sampling=zone_sampling_cfg)
        else:
            pop = sample_population_any(rng, POP, ev.n_el)
        gen_records = []
        hist_best = None
        best_so_far = -1e30
        best_hist = []
        stale = 0
        prev_scan = None
        stop_gen = gens_limit
        stop_reason = "max_gens"
        stop_score = None
        for gen in range(1, gens_limit + 1):
            if gen > 1:
                pop = reproduce(pop, prev_scan["score"], rng, ev.n_el, spec,
                                zone_pool_indices, feasible_zone_patterns,
                                zone_sampling=zone_sampling_cfg)
            scan = ev.eval_scan_fast(pop, currents)
            j = int(np.argmax(scan["score"]))
            rec = {"generation": gen, "pop_index": j, "elec": pop[j].copy(),
                   "i1": float(scan["i1"][j]), "i2": float(scan["i2"][j]),
                   "score": float(scan["score"][j]),
                   "e_roi": float(scan["e_roi"][j]),
                   "v_off_vox": float(scan["v_off_vox"][j])}
            gen_records.append(rec)
            if rec["score"] > best_so_far + 1e-12:
                best_so_far = rec["score"]
                stale = 0
            else:
                stale += 1
            best_hist.append(best_so_far)
            if hist_best is None or rec["score"] > hist_best["score"]:
                hist_best = dict(rec)
                hist_best["seed_index"] = si
                hist_best["seed"] = seed
            prev_scan = scan
            if gen == 1 or gen % 5 == 0 or gen == gens_limit:
                log(f"  seed{si}({seed}) gen {gen:02d}/{gens_limit}: best_score={rec['score']:.4f} "
                    f"e_roi={rec['e_roi']:.4f} v_vox={rec['v_off_vox']:.4f} "
                    f"i={rec['i1']:.2f}/{rec['i2']:.2f} elec={elec_str(rec['elec'])}")
            # early stopping checks (per seed)
            do_stop = False
            if es_target is not None and gen >= es_min_gens and best_so_far >= float(es_target):
                do_stop, reason = True, "target_reached"
            elif es_patience is not None and int(es_patience) > 0 and gen >= es_min_gens and stale >= int(es_patience):
                do_stop, reason = True, "patience_exhausted"
            elif (adaptive_on and gen >= max(es_min_gens, adaptive_min_gens)
                  and len(best_hist) > adaptive_patience):
                prev_best = best_hist[-1 - adaptive_patience]
                rel_gain = (best_so_far - prev_best) / max(abs(prev_best), 1e-12)
                if rel_gain < adaptive_tol:
                    do_stop, reason = True, "metric_plateau"
            if do_stop:
                stop_gen, stop_reason, stop_score = gen, reason, float(best_so_far)
                log(f"  seed{si} early stop at gen {gen}: reason={stop_reason} best={best_so_far:.4f}")
                break
        # final population raw metrics
        raw = ev.raw_metrics_batch(pop, scan["i1"], scan["i2"])
        score_raw = raw["e_roi"] - ev.lam * np.maximum(raw["v_off_vox"] - ev.eps, 0.0)
        order = np.argsort(-score_raw, kind="stable")
        rank = np.empty(POP, dtype=int)
        rank[order] = np.arange(1, POP + 1)
        for i in range(POP):
            row = {
                "case_id": case_id_str(sid, target, total),
                "sid": sid, "target": target, "dose_mA": total, "itotal_mA": total,
                "pattern": spec.name, "pool_size": ev.n_el,
                "eps": ev.eps, "lambda": ev.lam,
                "seed_index": si, "seed": seed, "generation": stop_gen,
                "stop_reason": stop_reason, "pop_index": i, "rank": int(rank[i]),
                "elec4": elec_str(pop[i]),
                "e0": int(pop[i, 0]), "e1": int(pop[i, 1]),
                "e2": int(pop[i, 2]), "e3": int(pop[i, 3]),
                "i1_mA": r8(scan["i1"][i]), "i2_mA": r8(scan["i2"][i]),
                "score": r8(score_raw[i]),
                "coverage": r8(raw["coverage"][i]), "e_roi": r8(raw["e_roi"][i]),
                "v_off_vox": r8(raw["v_off_vox"][i]), "v_off_surf": r8(raw["v_off_surf"][i]),
                "canonical_montage": montage_key(pop[i], ev.n_el),
            }
            row.update(annotate(pop[i]))
            all_final_rows.append(row)

        # generation-best raw metrics
        g_mt = np.stack([r["elec"] for r in gen_records])
        g_i1 = np.array([r["i1"] for r in gen_records])
        g_i2 = np.array([r["i2"] for r in gen_records])
        g_raw = ev.raw_metrics_batch(g_mt, g_i1, g_i2)
        for k, r in enumerate(gen_records):
            ann = annotate(r["elec"])
            all_gen_rows.append({
                "case_id": case_id_str(sid, target, total),
                "sid": sid, "target": target, "itotal_mA": total,
                "pattern": spec.name, "pool_size": ev.n_el,
                "eps": ev.eps, "lambda": ev.lam,
                "seed_index": si, "seed": seed, "generation": r["generation"],
                "best_pop_index": r["pop_index"], "best_elec4": elec_str(r["elec"]),
                "best_elec4_gid": ann["elec4_gid"],
                "best_i1_mA": r8(r["i1"]), "best_i2_mA": r8(r["i2"]),
                "best_score": r8(r["score"]),
                "best_coverage": r8(g_raw["coverage"][k]),
                "best_e_roi": r8(g_raw["e_roi"][k]),
                "best_v_off_vox": r8(g_raw["v_off_vox"][k]),
                "best_v_off_surf": r8(g_raw["v_off_surf"][k]),
                "best_n_dense_used": ann["n_dense_used"],
                "best_n_background_used": ann["n_background_used"],
            })
        hist_best["coverage"] = float(g_raw["coverage"][hist_best["generation"] - 1])
        hist_best["v_off_surf"] = float(g_raw["v_off_surf"][hist_best["generation"] - 1])
        hist_best["e_roi"] = float(g_raw["e_roi"][hist_best["generation"] - 1])
        hist_best["v_off_vox"] = float(g_raw["v_off_vox"][hist_best["generation"] - 1])
        hist_best["score"] = float(hist_best["e_roi"] - ev.lam * max(0.0, hist_best["v_off_vox"] - ev.eps))
        all_history_best.append(hist_best)

        rows_si = [r for r in all_final_rows if r["seed_index"] == si]
        rows_si.sort(key=lambda r: r["score"], reverse=True)
        fb = rows_si[0]
        seeds_info.append({
            "seed_index": si, "seed": seed,
            "stop_generation": stop_gen, "stop_reason": stop_reason,
            "stop_score": stop_score,
            "history_best_score": hist_best["score"],
            "history_best_generation": hist_best["generation"],
            "final_best_score": fb["score"],
            "final_best_elec4": fb["elec4"],
            "final_best_i1": fb["i1_mA"],
        })

    write_csv(os.path.join(case_dir, "stage1_population.csv"), all_final_rows)
    write_csv(os.path.join(case_dir, "stage1_history.csv"), all_gen_rows)
    pop_fields = list(all_final_rows[0].keys())
    best_rows = []

    def hist_row(hb, selection):
        ann = annotate(hb["elec"])
        r = {
            "case_id": case_id_str(sid, target, total), "sid": sid, "target": target,
            "dose_mA": total, "itotal_mA": total, "pattern": spec.name, "pool_size": ev.n_el,
            "eps": ev.eps, "lambda": ev.lam,
            "seed_index": hb["seed_index"], "seed": hb["seed"],
            "generation": hb["generation"], "pop_index": hb["pop_index"],
            "rank": "", "elec4": elec_str(hb["elec"]),
            "e0": int(hb["elec"][0]), "e1": int(hb["elec"][1]),
            "e2": int(hb["elec"][2]), "e3": int(hb["elec"][3]),
            "i1_mA": r8(hb["i1"]), "i2_mA": r8(hb["i2"]),
            "score": r8(hb["score"]), "coverage": r8(hb["coverage"]),
            "e_roi": r8(hb["e_roi"]), "v_off_vox": r8(hb["v_off_vox"]),
            "v_off_surf": r8(hb["v_off_surf"]),
            "canonical_montage": montage_key(hb["elec"], ev.n_el),
            "selection": selection,
        }
        r.update(ann)
        return r

    for si_pos, si in enumerate(seed_indices):
        rows_si = [r for r in all_final_rows if r["seed_index"] == si]
        fb = sorted(rows_si, key=lambda r: r["score"], reverse=True)[0]
        rr = {k: fb[k] for k in pop_fields}
        rr["selection"] = "seed_last_gen_best"
        best_rows.append(rr)
        best_rows.append(hist_row(all_history_best[si_pos], "seed_history_best"))
    overall_final = sorted(all_final_rows, key=lambda r: r["score"], reverse=True)[0]
    rr = {k: overall_final[k] for k in pop_fields}
    rr["selection"] = "ga_last_gen_best"
    best_rows.append(rr)
    hbrows = [hist_row(hb, "ga_history_best") for hb in all_history_best]
    best_rows.append(max(hbrows, key=lambda r: r["score"]))
    write_csv(os.path.join(case_dir, "stage1_best.csv"), best_rows)

    elapsed = time.time() - t0
    stop_gens = [s["stop_generation"] for s in seeds_info]
    meta = {
        "case_id": case_id_str(sid, target, total), "sid": sid, "target": target,
        "dose_mA": total, "itotal_mA": total, "pattern": spec.name,
        "pattern_mode": "zone_occupancy" if constrained else "unconstrained",
        "zone_names": list(spec.zone_names) if constrained else [],
        "n_zones": int(spec.n_zones) if constrained else 0,
        "zone_scope": (zone_scope or None) if constrained else None,
        "pattern_allowed_zone_patterns": ([zone_pattern_code(p) for p in spec.allowed_patterns]
                                          if constrained else []),
        "feasible_zone_patterns": [zone_pattern_code(p) for p in feasible_zone_patterns],
        "zone_pool_sizes": [int(len(z)) for z in zone_arrays] if constrained else [],
        "zone_pool_eids": zone_pool_eids_global if constrained else [],
        "zone_sampling_policy": (str(zone_sampling_cfg.get("policy"))
                                 if (zone_sampler is not None and zone_sampling_cfg) else "uniform_zone"),
        "p_background_secondary": (float(zone_sampler["p_background"])
                                   if zone_sampler is not None else 0.0),
        "zone_sampling": ({
            "policy": str(zone_sampling_cfg.get("policy")),
            "active_zone": int(zone_sampler["active_zone"]),
            "p_background": float(zone_sampler["p_background"]),
            "hotspot_eids": sorted(int(x) for x in zone_sampling_cfg.get("hotspot_eids", [])),
            "background_eids": sorted(int(x) for x in zone_sampling_cfg.get("background_eids", [])),
        } if (zone_sampler is not None and zone_sampling_cfg) else None),
        "pool_size": ev.n_el, "pool_eids": pool_eids,
        "H_target_eids": opts.get("H_target_eids", []),
        "H_control_eids": opts.get("H_control_eids", []),
        "seed_indices": seed_indices,
        "seed_formula": f"{base_seed} + 1000*case_idx + 17*seed_idx",
        "eps": ev.eps, "lambda": ev.lam,
        "pop": POP, "gens": gens_limit, "gens_limit": gens_limit, "n_seeds": n_seeds,
        "operators": {"mutation_probability": MUT, "elit_ratio": ELITE,
                      "crossover_probability": CROSS, "crossover_type": "uniform",
                      "parents_portion": PARENTS,
                      "mutation_detail": "if mut triggered, each of 4 genes replaced uniformly w.p. 0.12; pattern repair after crossover/mutation"},
        "stage1_step_mA": STAGE1_STEP,
        "stage1_grid": grid_name,
        "stage1_currents": [float(x) for x in currents],
        "stage1_currents_symmetric": [float(x) for x in currents],
        "n_stage1_currents": int(len(currents)),
        "n_stage1_currents_symmetric": int(len(currents)),
        "full_grid_points": int(2 * len(currents) - 1),
        "seeds": seeds_info,
        "early_stop": dict(early),
        "adaptive_gens": dict(adaptive),
        "early_stop_summary": {
            "n_seeds_stopped_early": int(sum(1 for g in stop_gens if g < gens_limit)),
            "mean_stop_generation": float(sum(stop_gens) / max(1, len(stop_gens))),
            "saved_generations_total": int(sum(gens_limit - g for g in stop_gens)),
        },
        "elapsed_sec": elapsed,
        "n_final_population_rows": len(all_final_rows),
        "n_unique_final_montages": len({r["canonical_montage"] for r in all_final_rows}),
        "ga_last_gen_best": overall_final,
        "ga_history_best": max(hbrows, key=lambda r: r["score"]),
        "ev": ev.meta,
    }
    write_json(os.path.join(case_dir, "stage1_meta.json"), meta)
    log(f"Stage1 done in {elapsed:.1f}s; rows={len(all_final_rows)}; "
        f"unique={meta['n_unique_final_montages']}; "
        f"best_last={overall_final['score']:.4f} (cov={overall_final['coverage']:.4f} "
        f"E={overall_final['e_roi']:.4f} Vvox={overall_final['v_off_vox']:.4f} "
        f"Vsurf={overall_final['v_off_surf']:.4f})")
    return all_final_rows, meta


STEP_CURVE_COLUMNS = [
    "step_mA", "n_currents", "M_raw_e_roi", "M_running_max_e_roi", "relative_gain",
    "argmax_montage_eid", "argmax_i1_mA", "argmax_i2_mA", "best_score", "best_e_roi",
    "best_coverage", "best_v_off_vox", "best_i1_mA", "best_i2_mA", "best_montage_eid",
    "stopped", "saturated",
]
PER_MONTAGE_COLUMNS = [
    "sid", "target", "dose_mA", "step_mA", "montage_key", "e0", "e1", "e2", "e3",
    "i1_mA", "i2_mA", "score", "e_roi", "coverage", "v_off_vox",
    "source_seeds", "source_individuals",
]


def _pure_current_grid(total: float, step: float, i_lo: float = 0.5):
    """Current grid [i_lo .. total-i_lo] step (no torch dependency)."""
    import numpy as _np
    total = float(total)
    step = float(step)
    span = total - 2.0 * float(i_lo)
    if step <= 0:
        raise ValueError(f"stage2 step must be positive, got {step}")
    n = int(round(span / step))
    if n < 1 or abs(n * step - span) > 1e-6:
        raise ValueError(f"stage2 step {step} does not divide current span {span} for total={total}")
    arr = float(i_lo) + _np.arange(n + 1, dtype=_np.float64) * step
    return _np.round(arr, 6)


def _canonical_global_montage(key_local, pool_eids):
    g = [int(pool_eids[int(x)]) for x in key_local]
    p1 = tuple(sorted((g[0], g[1])))
    p2 = tuple(sorted((g[2], g[3])))
    if p2 < p1:
        p1, p2 = p2, p1
    glist = [p1[0], p1[1], p2[0], p2[1]]
    return f"{p1[0]}-{p1[1]}|{p2[0]}-{p2[1]}", glist


def run_stage2_adaptive(ev, case_dir, final_rows, stage1_meta,
                        steps=None, gain_tol=0.015, metric="e_roi", min_step=0.001):
    """Protocol v3.1 §7 S2-adaptive saturation refinement (experimental arm only)."""
    import numpy as _np
    t0 = time.time()
    stage2_dir = os.path.join(case_dir, "stage2")
    ensure_dir(stage2_dir)
    unique = {}
    for r in final_rows:
        e = [int(r["e0"]), int(r["e1"]), int(r["e2"]), int(r["e3"])]
        p1, p2 = canon_pairs(e, ev.n_el)
        c = p1 + p2
        info = unique.setdefault(c, {"sources": [], "elec": c})
        info["sources"].append((int(r["seed_index"]), int(r["pop_index"])))
    keys = sorted(unique.keys())
    M = len(keys)
    if M == 0:
        raise ValueError("stage2-adaptive requires at least one candidate montage")
    if steps is None or (isinstance(steps, str) and steps.strip() == ""):
        step_list = list(ADAPTIVE_STEPS_MA)
    elif isinstance(steps, str):
        step_list = [float(x) for x in steps.replace(";", ",").split(",") if x.strip()]
    else:
        step_list = [float(x) for x in steps]
    if not step_list:
        raise ValueError("stage2-adaptive steps list is empty")
    metric_name = str(metric or "e_roi")
    if metric_name.lower() not in ("e_roi", "eroi"):
        raise ValueError(f"stage2-adaptive supports metric='e_roi' only, got {metric_name!r}")
    pool_eids = [int(x) for x in ev.pool_eids]
    montages = _np.asarray(keys, dtype=_np.int64)
    # source maps per canonical local key
    src_map = {c: sorted(set(unique[c]["sources"])) for c in keys}
    log(f"Stage2-adaptive {ev.sid}/{ev.target}/{ev.total:.0f}mA: {M} unique montages x "
        f"steps={step_list} gain_tol={gain_tol}")
    step_rows = []
    running = None
    saturated = False
    converged_step = None
    n_eval_calls = 0
    n_mc_evals = 0
    last_score_scan = None
    last_currents = None
    last_h = None
    for k, h in enumerate(step_list):
        currents = _pure_current_grid(ev.total, h)
        both = getattr(ev, "eval_scan_both", None)
        if callable(both):
            scan = both(montages, currents)
            maxe_scan = scan
            score_scan = scan
            n_eval_calls += 1
        else:
            maxe_scan = ev.eval_scan_max_e_roi(montages, currents)
            score_scan = ev.eval_scan_fast(montages, currents)
            n_eval_calls += 2
        n_mc_evals += int(M * len(currents))
        max_arr = _np.asarray(maxe_scan["max_e_roi"], dtype=_np.float64)
        am_idx = int(_np.argmax(max_arr))
        m_raw = float(max_arr[am_idx])
        am_key = keys[am_idx]
        am_gkey, _ = _canonical_global_montage(am_key, pool_eids)
        am_i1 = float(maxe_scan["argmax_i1"][am_idx])
        am_i2 = float(ev.total) - am_i1
        score_arr = _np.asarray(score_scan["score"], dtype=_np.float64)
        bs_idx = int(_np.argmax(score_arr))
        best_score = float(score_arr[bs_idx])
        best_key = keys[bs_idx]
        best_gkey, _ = _canonical_global_montage(best_key, pool_eids)
        best_i1 = float(score_scan["i1"][bs_idx])
        best_i2 = float(ev.total) - best_i1
        best_e = float(score_scan["e_roi"][bs_idx])
        best_v = float(score_scan["v_off_vox"][bs_idx])
        if "coverage" in score_scan:
            best_cov = float(score_scan["coverage"][bs_idx])
        else:
            raw_one = ev.raw_metrics_batch([best_key], [best_i1], [best_i2])
            best_cov = float(raw_one["coverage"][0])
        prev_running = running
        if running is None:
            running = m_raw
            gain = None
            stopped = False
        else:
            new_running = max(running, m_raw)
            denom = abs(prev_running)
            if denom == 0 or prev_running == 0:
                denom = 1e-12
            gain = (new_running - prev_running) / denom
            running = new_running
            stopped = bool(k >= 1 and gain < float(gain_tol))
        row = {
            "step_mA": float(h),
            "n_currents": int(len(currents)),
            "M_raw_e_roi": float(m_raw),
            "M_running_max_e_roi": float(running),
            "relative_gain": None if gain is None else float(gain),
            "argmax_montage_eid": am_gkey,
            "argmax_i1_mA": float(am_i1),
            "argmax_i2_mA": float(am_i2),
            "best_score": float(best_score),
            "best_e_roi": float(best_e),
            "best_coverage": float(best_cov),
            "best_v_off_vox": float(best_v),
            "best_i1_mA": float(best_i1),
            "best_i2_mA": float(best_i2),
            "best_montage_eid": best_gkey,
            "stopped": bool(stopped),
            "saturated": bool(stopped),
        }
        step_rows.append(row)
        last_score_scan = score_scan
        last_currents = currents
        last_h = float(h)
        log(f"  step={h:g}mA currents={len(currents)} M_raw={m_raw:.6f} "
            f"Mtilde={running:.6f} gain={'NA' if gain is None else f'{gain:.6f}'} "
            f"best_score={best_score:.6f} stopped={stopped}")
        if stopped:
            saturated = True
            converged_step = float(h)
            break
    reached_min_step = False
    if not saturated:
        reached_min_step = True
        converged_step = float(last_h)
    # Final result on the converged-step grid: per-montage max-score current
    score_scan = last_score_scan
    i1_sel = [float(score_scan["i1"][m]) for m in range(M)]
    i2_sel = [float(ev.total) - float(x) for x in i1_sel]
    raw = ev.raw_metrics_batch(montages, _np.asarray(i1_sel), _np.asarray(i2_sel))
    per_rows = []
    case_id = case_id_str(ev.sid, ev.target, ev.total)
    pattern = getattr(ev, "pattern", stage1_meta.get("pattern", "any"))
    for m in range(M):
        key = keys[m]
        gkey, glist = _canonical_global_montage(key, pool_eids)
        src = src_map[key]
        seeds = sorted({int(s) for s, _ in src})
        e_roi = float(raw["e_roi"][m])
        coverage = float(raw["coverage"][m])
        v_off = float(raw["v_off_vox"][m])
        score_raw = float(e_roi - ev.lam * max(0.0, v_off - ev.eps))
        per_rows.append({
            "case_id": case_id, "sid": ev.sid, "target": ev.target,
            "dose_mA": float(ev.total), "itotal_mA": float(ev.total),
            "pattern": pattern, "pool_size": ev.n_el, "eps": ev.eps, "lambda": ev.lam,
            "step_mA": float(converged_step), "montage_key": gkey,
            "e0": int(glist[0]), "e1": int(glist[1]),
            "e2": int(glist[2]), "e3": int(glist[3]),
            "i1_mA": r8(i1_sel[m]), "i2_mA": r8(i2_sel[m]),
            "score": r8(score_raw), "e_roi": r8(e_roi),
            "coverage": r8(coverage), "v_off_vox": r8(v_off),
            "source_seeds": ";".join(str(s) for s in seeds),
            "source_individuals": ";".join(f"s{s}:i{i}" for s, i in src),
            "_score_raw": score_raw, "_e_roi": e_roi, "_coverage": coverage,
            "_v_off_vox": v_off, "_seeds": seeds,
        })
    out_rows = [{k: r[k] for k in PER_MONTAGE_COLUMNS} for r in per_rows]
    write_csv(os.path.join(stage2_dir, "stage2_per_montage.csv"), out_rows,
              fieldnames=PER_MONTAGE_COLUMNS)
    best = None
    if per_rows:
        best = sorted(per_rows, key=lambda r: r["_score_raw"], reverse=True)[0]
        best_row = {k: best[k] for k in PER_MONTAGE_COLUMNS}
        write_csv(os.path.join(stage2_dir, "stage2_case_best.csv"), [best_row],
                  fieldnames=PER_MONTAGE_COLUMNS)
    # stage2_step_curve.csv
    write_csv(os.path.join(stage2_dir, "stage2_step_curve.csv"), step_rows,
              fieldnames=STEP_CURVE_COLUMNS)
    final_best = None
    if best is not None:
        final_best = {
            "montage": [int(best["e0"]), int(best["e1"]), int(best["e2"]), int(best["e3"])],
            "montage_key": best["montage_key"],
            "i1_mA": float(best["i1_mA"]), "i2_mA": float(best["i2_mA"]),
            "score": float(best["score"]), "e_roi": float(best["e_roi"]),
            "coverage": float(best["coverage"]), "v_off_vox": float(best["v_off_vox"]),
            "step_mA": float(converged_step),
            "source_seeds": [int(s) for s in best["_seeds"]],
        }
    last_row = step_rows[-1]
    meta = {
        "schema": "ti_planner.stage2.adaptive.v1",
        "sid": str(ev.sid), "target": str(ev.target), "dose_mA": float(ev.total),
        "itotal_mA": float(ev.total), "pattern": pattern, "pool_size": int(ev.n_el),
        "eps": float(ev.eps), "lambda": float(ev.lam),
        "metric": "E_ROI",
        "gain_tol": float(gain_tol),
        "steps_mA": [float(x) for x in step_list],
        "n_candidate_montages": int(M),
        "step_curve": step_rows,
        "converged_step_mA": float(converged_step),
        "step_saturation_value": float(last_row["M_running_max_e_roi"]),
        "step_saturation_value_raw": float(last_row["M_raw_e_roi"]),
        "saturated": bool(saturated),
        "reached_min_step": bool(reached_min_step),
        "final_best": final_best,
        "elapsed_sec": float(time.time() - t0),
        "n_eval_calls": int(n_eval_calls),
        "n_montage_current_evals": int(n_mc_evals),
        "stage1_elapsed_sec": stage1_meta.get("elapsed_sec"),
    }
    write_json(os.path.join(stage2_dir, "stage2_meta.json"), meta)
    log(f"Stage2-adaptive done in {meta['elapsed_sec']:.1f}s; converged_step={converged_step:g}mA "
        f"saturated={saturated} reached_min={reached_min_step}; "
        f"best_score={None if final_best is None else final_best['score']} "
        f"evals={n_eval_calls} mc={n_mc_evals}")
    return meta


def run_stage2(ev, case_dir, final_rows, stage1_meta, step=0.01, budget_sec=5400.0,
               chunk_montages=16, resume=True, adaptive=False, gain_tol=0.015,
               metric="e_roi", steps=None, min_step=0.001):
    ensure_deps()
    if adaptive:
        return run_stage2_adaptive(ev, case_dir, final_rows, stage1_meta,
                                   steps=steps, gain_tol=gain_tol, metric=metric,
                                   min_step=min_step)
    t0 = time.time()
    stage2_dir = os.path.join(case_dir, "stage2")
    ensure_dir(stage2_dir)
    currents = current_grid(ev.total, step, full=True)
    unique = {}
    for r in final_rows:
        e = [r["e0"], r["e1"], r["e2"], r["e3"]]
        p1, p2 = canon_pairs(e, ev.n_el)
        c = p1 + p2
        info = unique.setdefault(c, {"sources": [], "elec": c})
        info["sources"].append((int(r["seed_index"]), int(r["pop_index"])))
    keys = sorted(unique.keys())
    M = len(keys)
    pool_eids = list(ev.pool_eids)
    pattern = getattr(ev, "pattern", stage1_meta.get("pattern", "any"))
    log(f"Stage2 {ev.sid}/{ev.target}/{ev.total:.0f}mA pattern={pattern}: {M} unique montages x "
        f"{len(currents)} full-grid currents I1 in [{currents[0]:.2f},{currents[-1]:.2f}] (step={step} mA), budget={budget_sec:.0f}s")

    cfg = {"sid": ev.sid, "target": ev.target, "itotal_mA": ev.total, "pattern": pattern,
           "pool_eids": pool_eids, "eps": ev.eps, "lambda": ev.lam, "step_mA": step,
           "currents_full": [float(x) for x in currents],
           "montage_keys": [gid_montage_key(k, pool_eids) for k in keys]}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    cfg_path = os.path.join(stage2_dir, "stage2_config.json")
    chunk_dir = os.path.join(stage2_dir, "chunks")
    timer_path = os.path.join(stage2_dir, "stage2_timer.json")
    if os.path.exists(cfg_path):
        try:
            old = json.load(open(cfg_path, encoding="utf-8"))
            same = old.get("hash") == cfg_hash
        except Exception:
            same = False
    else:
        same = False
    if not resume or not same:
        if os.path.isdir(chunk_dir):
            shutil.rmtree(chunk_dir)
        os.makedirs(chunk_dir, exist_ok=True)
        cumulative = 0.0
        timer_hist = []
    else:
        os.makedirs(chunk_dir, exist_ok=True)
        tinfo = json.load(open(timer_path, encoding="utf-8")) if os.path.exists(timer_path) else {"cumulative_sec": 0.0, "history": []}
        cumulative = float(tinfo.get("cumulative_sec", 0.0))
        timer_hist = list(tinfo.get("history", []))
    write_json(cfg_path, {"hash": cfg_hash, **cfg})

    completed = 0
    stopped_for_budget = False
    for ci, start in enumerate(range(0, M, chunk_montages)):
        end = min(M, start + chunk_montages)
        cfile = os.path.join(chunk_dir, f"chunk_{start:04d}.npz")
        if os.path.exists(cfile):
            completed += 1
            continue
        avg = (cumulative / completed) if completed > 0 else 0.0
        if completed > 0 and cumulative + avg > budget_sec:
            stopped_for_budget = True
            log(f"  Stage2 budget guard: cumulative={cumulative:.1f}s avg={avg:.1f}s > budget={budget_sec:.0f}s")
            break
        if cumulative >= budget_sec:
            stopped_for_budget = True
            break
        mt = np.asarray([keys[k] for k in range(start, end)], dtype=np.int64)
        tc = time.time()
        scan = ev.eval_scan_fast(mt, currents)
        dt = time.time() - tc
        cumulative += dt
        timer_hist.append({"chunk": [start, end], "elapsed_sec": dt, "cumulative_sec": cumulative})
        np.savez(cfile, montages=mt, i1=scan["i1"], i2=scan["i2"], score=scan["score"],
                 e_roi=scan["e_roi"], v_off_vox=scan["v_off_vox"],
                 best_current_index=scan["best_current_index"])
        completed += 1
        write_json(timer_path, {"cumulative_sec": cumulative, "history": timer_hist})
        log(f"  Stage2 chunk [{start}:{end}) {dt:.2f}s (cum {cumulative:.1f}s)")

    recs = []
    for start in range(0, M, chunk_montages):
        cfile = os.path.join(chunk_dir, f"chunk_{start:04d}.npz")
        if not os.path.exists(cfile):
            continue
        z = np.load(cfile)
        for k in range(len(z["montages"])):
            c = tuple(int(x) for x in z["montages"][k])
            recs.append({"key": c, "montage_key": montage_key(c, ev.n_el),
                         "i1": float(z["i1"][k]), "i2": float(z["i2"][k]),
                         "score": float(z["score"][k]),
                         "scan_e_roi": float(z["e_roi"][k]),
                         "scan_v_off_vox": float(z["v_off_vox"][k])})
    all_complete = len(recs) == M
    if recs:
        mt = np.asarray([r["key"] for r in recs], dtype=np.int64)
        i1 = np.asarray([r["i1"] for r in recs], dtype=np.float64)
        i2 = np.asarray([r["i2"] for r in recs], dtype=np.float64)
        raw = ev.raw_metrics_batch(mt, i1, i2)
        for k, r in enumerate(recs):
            r["coverage"] = float(raw["coverage"][k])
            r["e_roi"] = float(raw["e_roi"][k])
            r["v_off_vox"] = float(raw["v_off_vox"][k])
            r["v_off_surf"] = float(raw["v_off_surf"][k])
            r["score_raw"] = float(r["e_roi"] - ev.lam * max(0.0, r["v_off_vox"] - ev.eps))

    per_rows = []
    case_id = case_id_str(ev.sid, ev.target, ev.total)
    for r in recs:
        c = r["key"]
        src = unique[c]["sources"]
        cg = [int(pool_eids[int(x)]) for x in c]
        per_rows.append({
            "case_id": case_id, "sid": ev.sid, "target": ev.target,
            "itotal_mA": ev.total, "pattern": pattern, "pool_size": ev.n_el,
            "eps": ev.eps, "lambda": ev.lam,
            "step_mA": step, "n_currents_full": len(currents),
            "n_currents_symmetric_half": (len(currents) + 1) // 2,
            "montage_key": gid_montage_key(c, pool_eids),
            "elec0": cg[0], "elec1": cg[1], "elec2": cg[2], "elec3": cg[3],
            "elec4": "-".join(str(x) for x in cg),
            "elec4_pool": elec_str(c),
            "i1_mA": r8(r["i1"]), "i2_mA": r8(r["i2"]),
            "score": r8(r["score_raw"]), "coverage": r8(r["coverage"]),
            "e_roi": r8(r["e_roi"]), "v_off_vox": r8(r["v_off_vox"]),
            "v_off_surf": r8(r["v_off_surf"]),
            "source_seeds": ";".join(sorted({str(s) for s, _ in src})),
            "source_individuals": ";".join(f"s{s}:i{i}" for s, i in sorted(src)),
        })
    write_csv(os.path.join(stage2_dir, "stage2_per_montage.csv"), per_rows)
    best = None
    if per_rows:
        best = sorted(per_rows, key=lambda r: r["score"], reverse=True)[0]
        write_csv(os.path.join(stage2_dir, "stage2_case_best.csv"), [best])

    meta = {
        "case_id": case_id, "sid": ev.sid, "target": ev.target,
        "itotal_mA": ev.total, "pattern": pattern, "pool_size": ev.n_el,
        "eps": ev.eps, "lambda": ev.lam, "stage2_step_mA": step,
        "n_currents_full": int(len(currents)),
        "n_currents_symmetric_half": int((len(currents) + 1) // 2),
        "n_unique_montages": M, "n_completed_montages": len(recs),
        "completed": all_complete, "stopped_for_budget": stopped_for_budget,
        "budget_sec": budget_sec, "elapsed_sec": cumulative,
        "elapsed_wall_this_invocation_sec": time.time() - t0,
        "config_hash": cfg_hash, "best": best, "timer_history": timer_hist,
        "stage1_elapsed_sec": stage1_meta.get("elapsed_sec"),
    }
    write_json(os.path.join(stage2_dir, "stage2_meta.json"), meta)
    log(f"Stage2 done in {cumulative:.1f}s (wall {time.time()-t0:.1f}s); completed={all_complete} {len(recs)}/{M}")
    if best:
        log(f"Stage2 best: score={best['score']:.4f} cov={best['coverage']:.4f} "
            f"E={best['e_roi']:.4f} Vvox={best['v_off_vox']:.4f} Vsurf={best['v_off_surf']:.4f} "
            f"i={best['i1_mA']:.2f}/{best['i2_mA']:.2f} elec={best['elec4']}")
    return meta


# --------------------------------------------------------------------------
# CLI orchestration
# --------------------------------------------------------------------------

def resolve_pool(dcfg, target, pool_name, pool_eids_cli=None):
    if pool_eids_cli:
        return [int(x) for x in parse_eids(pool_eids_cli)]
    if target not in dcfg.get("targets", {}):
        raise ValueError(f"target {target!r} not found in dense config targets")
    tc = dcfg["targets"][target]
    dt = [int(x) for x in tc.get("dense_target_ids", [])]
    dc = [int(x) for x in tc.get("dense_control_ids", [])]
    if pool_name == "original":
        return list(range(75))
    if pool_name == "target_dense":
        return list(range(75)) + dt
    if pool_name == "target_and_control":
        return list(range(75)) + dt + dc
    if pool_name == "full":
        dense_ids = dcfg.get("dense_ids") or [int(e["eid"]) for e in dcfg["electrodes"] if int(e.get("is_dense", 0))]
        return list(range(75)) + [int(x) for x in dense_ids]
    raise ValueError(f"unknown pool {pool_name!r}")


def resolve_region(dcfg, target, region_name, region_eids_cli=None):
    if region_eids_cli:
        return [int(x) for x in parse_eids(region_eids_cli)]
    if region_name == "none" or region_name is None:
        return []
    tc = dcfg["targets"][target]
    if region_name == "H_target":
        return [int(x) for x in tc.get("H_target", tc.get("hotspot_ids", []) + tc.get("dense_target_ids", []))]
    if region_name == "H_control":
        return [int(x) for x in tc.get("H_control", tc.get("control_ids", []) + tc.get("dense_control_ids", []))]
    if region_name == "hotspot_original":
        return [int(x) for x in tc.get("hotspot_ids", [])]
    raise ValueError(f"unknown region {region_name!r}")


def compute_case_index(sid, target, total, cfg):
    subjects = cfg.get("subjects", [])
    targets = cfg.get("target_order", [])
    doses = [float(x) for x in cfg.get("ga", {}).get("doses_mA", [4.0, 8.0])]
    try:
        return int((subjects.index(str(sid)) * len(targets) + targets.index(target)) * len(doses)
                   + doses.index(float(total)))
    except ValueError:
        return 0


def resolve_early_stop(args, cfg):
    es = {"target_score": None, "min_gens": int(getattr(args, "min_gens", 3)),
          "patience": getattr(args, "patience", None), "source": None}
    path = getattr(args, "early_stop_from", "")
    if path:
        with open(path, encoding="utf-8") as f:
            sj = json.load(f)
        if sj.get("fixed_total_saturation_value") is not None:
            sat_val = float(sj["fixed_total_saturation_value"])
        elif sj.get("saturation_value") is not None:
            sat_val = float(sj["saturation_value"])
        else:
            sat_val = float(sj.get("early_stop_target", 0.0))
        ratio = getattr(args, "early_stop_ratio", None)
        if ratio is None:
            ratio = float(sj.get("early_stop_ratio", 0.95))
        es["target_score"] = float(sat_val) * float(ratio)
        es["source"] = path
        es["saturation_value"] = sat_val
        es["ratio"] = float(ratio)
        es["kind"] = "convergence" if sj.get("schema") == "ti_planner.convergence.v1" else "saturation"
    if getattr(args, "early_stop_target", None) is not None:
        es["target_score"] = float(args.early_stop_target)
        es["source"] = "cli_target"
    if getattr(args, "early_stop_ratio", None) is not None and es["target_score"] is not None and not path:
        # only ratio without saturation file: nothing to scale
        pass
    if getattr(args, "patience", None) is not None:
        es["patience"] = int(args.patience)
    return es


def _aggregate_trace_generations(history_rows):
    by_gen = {}
    for r in history_rows:
        try:
            g = int(float(r.get("generation", 0)))
            val = float(r.get("best_score", "nan"))
        except Exception:
            continue
        if not np.isfinite(val):
            continue
        by_gen.setdefault(g, []).append((val, r))
    out = []
    for g in sorted(by_gen):
        vals = [v for v, _ in by_gen[g]]
        best_val, best_row = max(by_gen[g], key=lambda x: x[0])
        out.append({"generation": g, "score": best_val,
                    "score_seed_mean": sum(vals) / len(vals), "best_row": best_row})
    return out


def _run_case_convergence(ev, case_dir, final_rows, stage2_rows, args, cfg):
    """Fixed-total convergence analysis: GA generation saturation + current-step saturation."""
    from . import convergence as conv
    ccfg = cfg.get("convergence", {})
    ratio = float(ccfg.get("ratio", 0.95))
    es_ratio = float(ccfg.get("early_stop_ratio", 0.95))
    tol = float(getattr(args, "plateau_tol", None) or ccfg.get("plateau_tol", 0.002))
    step_tol = float(ccfg.get("step_tol", 0.0002))
    t0 = time.time()
    hist_path = os.path.join(case_dir, "stage1_history.csv")
    gen_rows = read_csv(hist_path) if os.path.exists(hist_path) else []
    gen_an = conv.analyze_generation_curve(gen_rows, metric="best_score", ratio=ratio, tol=tol) if gen_rows else None
    if gen_an:
        write_csv(os.path.join(case_dir, "convergence_generation_curve.csv"), gen_an["curve_csv_rows"])
    step_an = None
    if not getattr(args, "no_step_curve", False):
        top_k = int(getattr(args, "convergence_top_k", None) or ccfg.get("top_k", 5))
        montages = []
        pool_pos = {int(e): i for i, e in enumerate(getattr(ev, "pool_eids", []))}
        if stage2_rows:
            ordered = sorted(stage2_rows, key=lambda r: float(r.get("score", -1e30)), reverse=True)
            seen_m = set()
            for r in ordered:
                if len(montages) >= top_k:
                    break
                try:
                    if r.get("elec4_pool"):
                        m = [int(x) for x in str(r["elec4_pool"]).split("-") if x != ""]
                    elif all(k in r for k in ("elec0", "elec1", "elec2", "elec3")):
                        m = [int(float(r[k])) for k in ("elec0", "elec1", "elec2", "elec3")]
                    elif all(k in r for k in ("e0", "e1", "e2", "e3")):
                        # protocol v3.1 stage2_per_montage stores global eids in e0..e3
                        gids = [int(float(r[k])) for k in ("e0", "e1", "e2", "e3")]
                        m = [pool_pos[g] for g in gids]
                    else:
                        continue
                    if len(m) != 4:
                        continue
                    key = tuple(m)
                    if key in seen_m:
                        continue
                    seen_m.add(key)
                    montages.append(m)
                except Exception:
                    continue
        elif final_rows:
            ordered = sorted(final_rows, key=lambda r: float(r.get("score", -1e30)), reverse=True)
            seen = set()
            for r in ordered:
                key = r.get("canonical_montage")
                if key in seen:
                    continue
                seen.add(key)
                montages.append([int(float(r[k])) for k in ("e0", "e1", "e2", "e3")])
                if len(montages) >= top_k:
                    break
        if montages:
            steps_arg = getattr(args, "convergence_steps", "") or ""
            if steps_arg:
                steps = [float(x) for x in str(steps_arg).replace(";", ",").split(",") if x.strip()]
            else:
                steps = [float(x) for x in ccfg.get("steps_mA", conv.DEFAULT_STEPS)]
            steps = conv.compatible_steps(ev.total, steps)
            if steps:
                try:
                    log(f"Convergence step scan: itotal={ev.total:g}mA steps={steps} top_k={len(montages)}")
                    step_an = conv.evaluate_step_curve(ev, montages, ev.total, steps, metric="score",
                                                       ratio=ratio, tol=step_tol, log=log)
                    step_an["montages_used"] = len(montages)
                    step_an["pool_size"] = ev.n_el
                    write_csv(os.path.join(case_dir, "convergence_step_curve.csv"), step_an["step_rows"])
                except Exception as e:  # do not fail GA due to optional refinement scan
                    log(f"warning: convergence step scan failed: {e}")
                    step_an = None
    out = conv._combine_convergence(ev.sid, ev.target, ev.total, "score", gen_an, step_an, es_ratio, ratio)
    out.update({
        "pattern": ev.pattern,
        "elapsed_sec": round(time.time() - t0, 3),
        "stage2_step_mA": STAGE2_STEP,
        "stage1_step_mA": STAGE1_STEP,
    })
    write_json(os.path.join(case_dir, "convergence.json"), out)
    return out


def run_ga_case(args) -> int:
    # D7-B migration errors are raised before importing heavy dependencies
    if getattr(args, "allowed_masks", "") not in (None, ""):
        raise ValueError(
            f"--allowed-masks 已废弃（v3 4-bit binary mask 约束已移除）：{PATTERN_MIGRATION_HINT}")
    k_in_arg0 = getattr(args, "k_in", "")
    if k_in_arg0 not in (None, "") and str(k_in_arg0).strip() != "":
        raise ValueError(f"--k-in 已废弃（v3 binary pattern preset 已移除）：{PATTERN_MIGRATION_HINT}")
    pat0 = str(getattr(args, "pattern", "any") or "any").strip().lower()
    if pat0 not in ("any", "prior_v4"):
        parse_pattern(pat0)
    ensure_deps()
    global POP, GENS, MUT, ELITE, CROSS, PARENTS, STAGE1_STEP, STAGE2_STEP, THRESH
    from ..core.trace import RunTrace
    t_case_start = time.time()
    trace = RunTrace(t_case_start)
    cfg = load_config(getattr(args, "workspace", None), getattr(args, "config", None))
    ws = getattr(args, "workspace", None) or "ti_workspace"
    gcfg = cfg.get("ga", {})
    POP = int(getattr(args, "pop", None) or gcfg.get("pop", 100))
    gens_arg = getattr(args, "gens", None)
    auto_gens_flag = bool(getattr(args, "auto_gens", False))
    if gens_arg is None:
        auto_gens_flag = auto_gens_flag or bool(gcfg.get("auto_gens", False))
        gens_cfg_val = gcfg.get("gens", 25)
        if gens_cfg_val == 0:
            auto_gens_flag = True
        GENS = int(gens_cfg_val) if gens_cfg_val else int(gcfg.get("max_gens", 50))
        if auto_gens_flag and gens_arg is None:
            GENS = int(gcfg.get("max_gens", 50))
    else:
        gens_arg = int(gens_arg)
        if gens_arg == 0:
            auto_gens_flag = True
            GENS = int(getattr(args, "max_gens", None) or gcfg.get("max_gens", 50))
        else:
            GENS = gens_arg
    max_gens_cfg = int(getattr(args, "max_gens", None) or gcfg.get("max_gens", 50))
    if auto_gens_flag and GENS <= 0:
        GENS = max_gens_cfg
    plateau_tol = float(getattr(args, "plateau_tol", None)
                        if getattr(args, "plateau_tol", None) is not None else gcfg.get("plateau_tol", 0.002))
    plateau_patience = int(getattr(args, "plateau_patience", None)
                           if getattr(args, "plateau_patience", None) is not None else gcfg.get("plateau_patience", 3))
    MUT = float(gcfg.get("mutation", 0.4))
    ELITE = float(gcfg.get("elite", 0.05))
    CROSS = float(gcfg.get("crossover", 0.5))
    PARENTS = float(gcfg.get("parents", 0.2))
    STAGE1_STEP = float(getattr(args, "stage1_step", None) or gcfg.get("stage1_step_mA", 0.05))
    STAGE2_STEP = float(getattr(args, "stage2_step", None) or gcfg.get("stage2_step_mA", 0.01))
    THRESH = float(gcfg.get("threshold_v_per_m", 0.2))
    base_seed = int(gcfg.get("seed_base", 20261215))
    stage1_grid_arg = getattr(args, "stage1_grid", None)
    stage1_grid_name = str(stage1_grid_arg if stage1_grid_arg is not None
                           else gcfg.get("stage1_grid", "legacy") or "legacy").strip().lower()
    if stage1_grid_name not in ("ga21", "legacy"):
        raise ValueError(f"unknown --stage1-grid {stage1_grid_name!r}; choose ga21 or legacy")
    s2cfg = gcfg.get("stage2", {}) or {}
    stage2_adaptive = bool(getattr(args, "stage2_adaptive", False)) or \
        (str(s2cfg.get("mode", "fixed")).strip().lower() == "adaptive_saturation")
    if getattr(args, "stage2_fixed", False):
        stage2_adaptive = False
    s2_gain_tol = getattr(args, "stage2_gain_tol", None)
    if s2_gain_tol is None:
        s2_gain_tol = float(s2cfg.get("gain_tol", 0.015))
    s2_metric = getattr(args, "stage2_metric", None) or s2cfg.get("metric", "e_roi") or "e_roi"
    s2_steps_arg = getattr(args, "stage2_steps", "") or ""
    if s2_steps_arg:
        s2_steps = [float(x) for x in str(s2_steps_arg).replace(";", ",").split(",") if x.strip()]
    else:
        s2_steps = list(s2cfg.get("steps_mA") or ADAPTIVE_STEPS_MA)
    s2_min_step = float(s2cfg.get("min_step_mA", 0.001))

    # outer optimization rounds (autonomous or fixed)
    rounds_arg = getattr(args, "rounds", None)
    if rounds_arg is None:
        rounds_arg = int(gcfg.get("rounds", 1) or 0)
    auto_rounds = bool(getattr(args, "auto_rounds", False)) or int(rounds_arg) == 0 \
        or (getattr(args, "rounds", None) is None and bool(gcfg.get("auto_rounds", False)))
    max_rounds = int(getattr(args, "max_rounds", None) or gcfg.get("max_rounds", 5))
    if auto_rounds:
        rounds_planned = max(1, max_rounds)
    else:
        rounds_planned = max(1, int(rounds_arg))
    min_rounds = int(getattr(args, "min_rounds", None) or gcfg.get("min_rounds", 2 if auto_rounds else 1))
    min_rounds = max(1, min(min_rounds, rounds_planned))
    round_patience = int(getattr(args, "round_patience", None)
                         if getattr(args, "round_patience", None) is not None else gcfg.get("round_patience", 2))
    round_tol = float(getattr(args, "round_tol", None)
                      if getattr(args, "round_tol", None) is not None else gcfg.get("round_tol", 0.002))

    sid, target, total = args.sid, args.target, float(args.itotal)
    # D7-B migration errors for removed v3 binary-mask arguments / presets
    if getattr(args, "allowed_masks", "") not in (None, ""):
        raise ValueError(
            f"--allowed-masks 已废弃（v3 4-bit binary mask 约束已移除）：{PATTERN_MIGRATION_HINT}")
    k_in_arg = getattr(args, "k_in", "")
    if k_in_arg not in (None, "") and str(k_in_arg).strip() != "":
        raise ValueError(f"--k-in 已废弃（v3 binary pattern preset 已移除）：{PATTERN_MIGRATION_HINT}")
    pattern_name = str(getattr(args, "pattern", "any") or "any").strip().lower()
    if pattern_name not in ("any", "prior_v4"):
        # raises the clear v3->v4 migration error
        parse_pattern(pattern_name)
    allowed_zp = getattr(args, "allowed_zone_patterns", "") or ""
    patterns_v4_path = getattr(args, "patterns_v4", "") or ""
    dense_cfg_path = args.dense_config or os.path.join(ws, "dense", sid, f"ALL_{sid}_dense_config.json")
    dcfg_box = {"cfg": None}

    def get_dcfg():
        if dcfg_box["cfg"] is None:
            if not os.path.exists(dense_cfg_path):
                raise FileNotFoundError(f"dense config not found: {dense_cfg_path}")
            with open(dense_cfg_path, encoding="utf-8") as f:
                raw = json.load(f)
            validate_dense_v4_config(raw, dense_cfg_path)
            dcfg_box["cfg"] = raw
        return dcfg_box["cfg"]

    lf_dir = getattr(args, "leadfield_dir", "") or os.path.join(ws, "leadfield", sid)
    surface_path = getattr(args, "surface", "") or os.path.join(lf_dir, "ext_surface.h5")
    voxel_path = getattr(args, "voxel", "") or os.path.join(lf_dir, "ext_voxel.h5")
    pool_name = getattr(args, "pool", "target_dense")
    pool_eids_cli = getattr(args, "pool_eids", None)
    zone_pool_indices = None
    zone_pool_eids_global = []
    zone_names: list[str] = []
    zone_scope = ""
    feasible = []
    feasible_codes: list[str] = []
    if pattern_name == "prior_v4":
        if pool_eids_cli and str(pool_eids_cli).strip() != "":
            raise ValueError("--pattern prior_v4 requires --pool target_dense (explicit --pool-eids is not supported)")
        if pool_name != "target_dense":
            raise ValueError("--pattern prior_v4 requires --pool target_dense (v4 dense config zone pool)")
        if pool_eids_cli and str(pool_eids_cli).strip() != "":
            pool_eids = [int(x) for x in parse_eids(pool_eids_cli)]
        else:
            pool_eids = resolve_pool(get_dcfg(), target, "target_dense", None)
        if len(set(pool_eids)) != len(pool_eids):
            raise ValueError("pool_eids contains duplicates")
        dcfg_early = get_dcfg()
        if target not in dcfg_early.get("targets", {}):
            raise ValueError(f"target {target!r} not found in dense config targets")
        tc_early = dcfg_early["targets"][target]
        zones = sorted(tc_early.get("zones", []), key=lambda z: int(z.get("zone_idx", 0)))
        if not zones:
            raise ValueError(f"dense config {dense_cfg_path} target {target}: missing v4 zones")
        zone_names = [str(z.get("zone_name")) for z in zones]
        zone_scope = str(tc_early.get("zone_scope") or "")
        zone_pool_eids_global = [[int(e) for e in z.get("zone_pool_eids", [])] for z in zones]
        flat = [e for zl in zone_pool_eids_global for e in zl]
        if len(flat) != len(set(flat)):
            raise ValueError(f"target {target}: v4 zone pools overlap (regenerate dense config)")
        if sorted(flat) != sorted(pool_eids):
            raise ValueError(
                f"target {target}: v4 zone pools do not cover pool_eids={pool_eids[:5]}... "
                "(zone_pool_eids must partition 75 originals + dense_target_ids)")
        pool_index = {int(e): i for i, e in enumerate(pool_eids)}
        zone_pool_indices = [[pool_index[int(e)] for e in zl] for zl in zone_pool_eids_global]
        if allowed_zp and patterns_v4_path:
            raise ValueError("--patterns-v4 and --allowed-zone-patterns are mutually exclusive")
        if patterns_v4_path:
            spec = parse_zone_pattern_from_json(patterns_v4_path, sid, target)
            if tuple(spec.zone_names) != tuple(zone_names):
                raise ValueError(
                    f"patterns_v4 zone_order {spec.zone_names} != dense zones {tuple(zone_names)} "
                    f"for {sid}|{target}")
        elif allowed_zp:
            spec = parse_zone_patterns(allowed_zp, len(zones), zone_names=zone_names, name="prior_v4")
        else:
            raise ValueError(
                "--pattern prior_v4 requires --patterns-v4 <patterns_v4.json> or "
                "--allowed-zone-patterns \"1111,2101,...\"")
        if spec.n_zones != len(zone_names):
            raise ValueError(f"pattern n_zones {spec.n_zones} != dense zones {len(zone_names)}")
        zone_sampling = build_shallow_zone_sampling(
            tc_early, zones, pool_eids, pool_index, zone_pool_indices)
        feasible = check_zone_pattern_feasible(spec, [len(x) for x in zone_pool_indices])
        feasible_codes = [zone_pattern_code(p) for p in feasible]
    else:
        zone_sampling = None
        if allowed_zp and str(allowed_zp).strip() not in ("", "[]"):
            raise ValueError("--allowed-zone-patterns requires --pattern prior_v4 (not --pattern any)")
        if patterns_v4_path:
            raise ValueError("--patterns-v4 requires --pattern prior_v4")
        if pool_eids_cli and str(pool_eids_cli).strip() != "":
            pool_eids = [int(x) for x in parse_eids(pool_eids_cli)]
        elif pool_name == "original":
            # §1.4 / §9.2: original pool (prior/control) must not open dense_config or require ext files
            pool_eids = list(range(75))
        else:
            pool_eids = resolve_pool(get_dcfg(), target, pool_name, None)
        if len(set(pool_eids)) != len(pool_eids):
            raise ValueError("pool_eids contains duplicates")
        spec = parse_pattern("any")
    # --region is legacy/debug only in v4 and does not affect zone constraints
    region_pool = []
    region_eids = []
    # penalty
    eps_cli = getattr(args, "eps", None)
    lam_cli = getattr(args, "lam", None)
    eps_cfg, lam_cfg = penalty_for_total(total, cfg)
    eps = float(eps_cli) if eps_cli is not None else eps_cfg
    lam = float(lam_cli) if lam_cli is not None else lam_cfg
    # early stop
    early = resolve_early_stop(args, cfg)
    if getattr(args, "no_early_stop", False):
        early = {"target_score": None, "min_gens": int(getattr(args, "min_gens", 3)),
                 "patience": None, "source": "no_early_stop"}
    if early.get("target_score") is not None:
        log(f"early_stop target={early['target_score']:.6f} min_gens={early['min_gens']} patience={early['patience']} source={early['source']}")
    # out dir
    out_dir = args.out_dir or os.path.join(ws, "ga", sid, target, f"{int(round(total))}mA", spec.name)
    case_dir = out_dir
    ensure_dir(case_dir)
    case_idx = getattr(args, "case_index", None)
    if case_idx is None:
        case_idx = compute_case_index(sid, target, total, cfg)
    seed_indices = parse_eids(args.seed_indices) if getattr(args, "seed_indices", "") else list(range(int(args.seeds)))
    n_seeds = len(seed_indices)
    device = getattr(args, "device", "cuda") or "cuda"
    auto_gens = auto_gens_flag
    eval_bed = str(getattr(args, "eval_bed", "legacy") or "legacy").strip().lower()
    if eval_bed not in ("legacy", "aal3v1"):
        raise ValueError(f"unknown --eval-bed {eval_bed!r}; choose legacy or aal3v1")
    zone_log = ""
    if spec.constrained:
        zone_log = (f" zones={zone_names} zone_sizes={[len(x) for x in zone_pool_indices]} "
                    f"feasible_patterns={feasible_codes}")
    log(f"=== Case {case_id_str(sid, target, total)} pattern={spec.name} case_idx={case_idx} "
        f"pool={len(pool_eids)} ({pool_name if hasattr(args,'pool') else ''}){zone_log} "
        f"seeds={seed_indices} gens={GENS} auto_gens={auto_gens} eval_bed={eval_bed} stage1_grid={stage1_grid_name} "
        f"rounds={'auto' if auto_rounds else rounds_planned} (max={rounds_planned}) ===")
    if eval_bed == "aal3v1":
        # §1.4 input routing
        if getattr(args, "voxel", ""):
            voxel_path = args.voxel
        elif pool_name == "original":
            voxel_root = cfg.get("paths", {}).get("voxel_root", "")
            if not voxel_root:
                raise ValueError("config paths.voxel_root is required for --eval-bed aal3v1 --pool original")
            voxel_path = os.path.join(voxel_root, sid, "voxel_gm.h5")
        else:
            voxel_path = os.path.join(lf_dir, "ext_voxel.h5")
        labels_npz = getattr(args, "labels_npz", "") or ""
        if not labels_npz:
            label_root = cfg.get("paths", {}).get("label_root", "")
            if label_root:
                labels_npz = os.path.join(label_root, f"{sid}_aal3v1.npz")
        if not labels_npz:
            raise ValueError("--labels-npz or config paths.label_root is required for --eval-bed aal3v1")
        ev = AALVoxelEvaluator(
            sid, target, total, pool_eids, voxel_path, labels_npz, eps, lam,
            roi_label=getattr(args, "roi_label", None), pattern=spec.name, device=device,
            batch_candidates=int(getattr(args, "batch_candidates", 96)))
    else:
        for p, label in ((surface_path, "ext_surface.h5"), (voxel_path, "ext_voxel.h5")):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{label} not found: {p}")
        ev = CaseEvaluator(sid, target, total, pool_eids, surface_path, voxel_path, eps, lam,
                           pattern=spec.name, device=device,
                           batch_candidates=int(getattr(args, "batch_candidates", 96)))
    dcfg = dcfg_box["cfg"]
    tc = (dcfg or {}).get("targets", {}).get(target, {}) if dcfg else {}
    adaptive_gens = {
        "enabled": auto_gens, "min_gens": int(getattr(args, "min_gens", 3)),
        "patience": plateau_patience, "tol": plateau_tol,
    }
    log(f"data loaded: N_pool={ev.n_el} "
        + (f"zones={zone_names} zone_sizes={[len(x) for x in zone_pool_indices]} " if spec.constrained else "")
        + f"n_roi={getattr(ev, 'n_roi', getattr(ev, 'n_roi_sub', ''))} "
        f"n_vox_off={ev.n_vox_off} n_vox_total={ev.n_vox_total} eps={eps} lam={lam}")

    multi_round_layout = auto_rounds or rounds_planned > 1
    round_records = []
    round_scores = []
    running_best = -1e30
    running_best_round = None
    low_gain_streak = 0
    round_stop_reason = "fixed_rounds"
    rounds_run = 0
    for r_idx in range(rounds_planned):
        round_no = r_idx + 1
        round_dir = os.path.join(case_dir, f"round_{round_no:02d}") if multi_round_layout else case_dir
        ensure_dir(round_dir)
        round_start = time.time()
        opts = dict(
            seed_indices=seed_indices, base_seed=base_seed + 100000 * r_idx, pattern=spec,
            pool_eids=pool_eids,
            zone_pool_indices=zone_pool_indices,
            feasible_zone_patterns=feasible,
            zone_sampling=zone_sampling,
            zone_names=zone_names, zone_scope=zone_scope,
            zone_pool_eids=zone_pool_eids_global,
            early_stop=early,
            gens_limit=GENS, adaptive_gens=adaptive_gens,
            stage1_grid=stage1_grid_name,
            H_target_eids=[int(x) for x in tc.get("H_target", [])],
            H_control_eids=[int(x) for x in tc.get("H_control", [])],
        )
        final_rows, s1meta = run_stage1(ev, round_dir, case_idx, n_seeds, opts)
        s1_elapsed = float(s1meta.get("elapsed_sec", 0.0))
        # trace: GA initial (gen 1) and each generation best
        hist_path = os.path.join(round_dir, "stage1_history.csv")
        if os.path.exists(hist_path):
            for ag in _aggregate_trace_generations(read_csv(hist_path)):
                r = ag["best_row"]
                trace.add(
                    "ga_initial" if ag["generation"] == 1 else "ga_generation",
                    round=round_no, generation=ag["generation"],
                    score=round(float(ag["score"]), 8),
                    score_seed_mean=round(float(ag["score_seed_mean"]), 8),
                    coverage=r.get("best_coverage", ""), e_roi=r.get("best_e_roi", ""),
                    v_off_vox=r.get("best_v_off_vox", ""), v_off_surf=r.get("best_v_off_surf", ""),
                    i1_mA=r.get("best_i1_mA", ""), i2_mA=r.get("best_i2_mA", ""),
                    elec4=r.get("best_elec4", ""),
                    note="initial population (gen 1)" if ag["generation"] == 1 else "",
                )
        gb = s1meta.get("ga_last_gen_best", {})
        trace.add("stage1_done", round=round_no, generation=str(s1meta.get("early_stop_summary", {}).get("mean_stop_generation", "")),
                  score=gb.get("score", ""), score_seed_mean="", coverage=gb.get("coverage", ""),
                  e_roi=gb.get("e_roi", ""), v_off_vox=gb.get("v_off_vox", ""),
                  v_off_surf=gb.get("v_off_surf", ""), i1_mA=gb.get("i1_mA", ""),
                  i2_mA=gb.get("i2_mA", ""), elec4=gb.get("elec4", ""),
                  stage_elapsed_sec=s1_elapsed,
                  note=f"gens_limit={GENS} seeds={n_seeds} stop_gen_mean={s1meta.get('early_stop_summary', {}).get('mean_stop_generation')}")
        stage2_meta = None
        stage2_rows = []
        if not getattr(args, "stage1_only", False):
            if stage2_adaptive:
                stage2_meta = run_stage2(
                    ev, round_dir, final_rows, s1meta,
                    adaptive=True, gain_tol=float(s2_gain_tol), metric=s2_metric,
                    steps=s2_steps, min_step=s2_min_step,
                )
            else:
                stage2_meta = run_stage2(
                    ev, round_dir, final_rows, s1meta,
                    step=STAGE2_STEP,
                    budget_sec=float(getattr(args, "stage2_budget_sec", 5400.0)),
                    chunk_montages=int(getattr(args, "stage2_chunk_montages", 16)),
                    resume=not getattr(args, "no_stage2_resume", False),
                )
            s2_csv = os.path.join(round_dir, "stage2", "stage2_per_montage.csv")
            if os.path.exists(s2_csv):
                stage2_rows = read_csv(s2_csv)
            best2 = stage2_meta.get("final_best") or stage2_meta.get("best") or {}
            if isinstance(best2, dict) and "elec4" not in best2 and "montage" in best2:
                best2 = dict(best2)
                best2["elec4"] = "-".join(str(x) for x in best2["montage"])
            trace.add("stage2_done", round=round_no,
                      score=best2.get("score", ""), coverage=best2.get("coverage", ""),
                      e_roi=best2.get("e_roi", ""), v_off_vox=best2.get("v_off_vox", ""),
                      v_off_surf=best2.get("v_off_surf", ""), i1_mA=best2.get("i1_mA", ""),
                      i2_mA=best2.get("i2_mA", ""), elec4=best2.get("elec4", ""),
                      stage_elapsed_sec=stage2_meta.get("elapsed_sec", 0.0),
                      note=(f"adaptive_step={stage2_meta.get('converged_step_mA')}mA "
                            f"saturated={stage2_meta.get('saturated')} "
                            f"unique={stage2_meta.get('n_candidate_montages', stage2_meta.get('n_unique_montages'))}"
                            if stage2_meta.get("schema") == "ti_planner.stage2.adaptive.v1"
                            else f"step={STAGE2_STEP}mA unique={stage2_meta.get('n_unique_montages')}"))
            # convergence / fixed-total saturation analysis
        conv_out = None
        if not getattr(args, "no_convergence", False):
            try:
                conv_out = _run_case_convergence(ev, round_dir, final_rows, stage2_rows, args, cfg)
                trace.add("convergence_done", round=round_no,
                          saturation_value=round(float(conv_out.get("fixed_total_saturation_value") or 0.0), 8),
                          early_stop_target=round(float(conv_out.get("early_stop_target") or 0.0), 8),
                          stage_elapsed_sec=conv_out.get("elapsed_sec", 0.0),
                          note=(f"saturation_generation={conv_out.get('generation_saturation_generation')} "
                                f"saturation_step_mA={conv_out.get('saturation_step_mA')} "
                                f"gen_value={conv_out.get('generation_saturation_value')} "
                                f"step_value={conv_out.get('step_saturation_value')}"))
            except Exception as e:
                log(f"warning: convergence analysis failed: {e}")
        round_best_score = None
        best2_meta = (stage2_meta or {}).get("final_best") or (stage2_meta or {}).get("best")
        if stage2_meta and best2_meta:
            round_best_score = float(best2_meta["score"])
        elif gb:
            round_best_score = float(gb.get("score", 0.0))
        round_wall = time.time() - round_start
        if round_best_score is not None:
            round_scores.append(round_best_score)
            prev_best = running_best
            if round_best_score > running_best:
                running_best = round_best_score
                running_best_round = round_no
            if r_idx == 0:
                rel_gain = 1.0
            else:
                rel_gain = (running_best - prev_best) / max(abs(prev_best), 1e-12)
            if r_idx > 0 and rel_gain < round_tol:
                low_gain_streak += 1
            elif r_idx > 0:
                low_gain_streak = 0
        trace.add("round_done", round=round_no, score=round_best_score if round_best_score is not None else "",
                  stage_elapsed_sec=round_wall,
                  note=f"round_best={round_best_score} running_best={running_best if running_best > -1e29 else ''}")
        round_records.append({
            "round": round_no, "dir": round_dir, "best_score": round_best_score,
            "stage1_elapsed_sec": s1_elapsed,
            "stage2_elapsed_sec": stage2_meta.get("elapsed_sec", 0.0) if stage2_meta else None,
            "stage2_schema": stage2_meta.get("schema") if stage2_meta else None,
            "stage2_converged_step_mA": stage2_meta.get("converged_step_mA") if stage2_meta else None,
            "stage2_saturated": stage2_meta.get("saturated") if stage2_meta else None,
            "stage2_reached_min_step": stage2_meta.get("reached_min_step") if stage2_meta else None,
            "stage2_n_eval_calls": stage2_meta.get("n_eval_calls") if stage2_meta else None,
            "stage2_n_montage_current_evals": stage2_meta.get("n_montage_current_evals") if stage2_meta else None,
            "wall_elapsed_sec": round(round_wall, 3),
            "convergence_json": os.path.join(round_dir, "convergence.json") if conv_out else None,
            "saturation_value": conv_out.get("fixed_total_saturation_value") if conv_out else None,
            "saturation_generation": conv_out.get("generation_saturation_generation") if conv_out else None,
            "saturation_step_mA": conv_out.get("saturation_step_mA") if conv_out else None,
        })
        if multi_round_layout and trace.rows:
            per_trace = [row for row in trace.rows if str(row.get("round")) == str(round_no)]
            write_csv(os.path.join(round_dir, "optimization_trace.csv"), per_trace)
        rounds_run = round_no
        # adaptive outer rounds stop rule
        if auto_rounds and round_no < rounds_planned:
            if round_no >= min_rounds and low_gain_streak >= round_patience:
                round_stop_reason = "metric_plateau"
                log(f"auto rounds stop at round {round_no}: metric plateau "
                    f"(streak={low_gain_streak}, rel_gain={rel_gain:.6f} < tol={round_tol})")
                break
        if round_no == rounds_planned and auto_rounds:
            round_stop_reason = "max_rounds"

    best_round_rec = max([r for r in round_records if r["best_score"] is not None],
                         key=lambda r: r["best_score"], default=None)
    total_elapsed = trace.elapsed()
    trace.add("case_done", round=running_best_round or rounds_run,
              score=round(running_best, 8) if running_best > -1e29 else "",
              note=(f"rounds_run={rounds_run} stop={round_stop_reason} "
                    f"best_round={running_best_round} total_elapsed_sec={total_elapsed:.3f}"))
    trace_path = getattr(args, "trace_out", "") or os.path.join(case_dir, "optimization_trace.csv")
    trace.write(trace_path)
    # round-level saturation (for multi-round / auto rounds diagnostics)
    round_sat = None
    if len(round_scores) >= 2:
        try:
            from .convergence import detect_progress_saturation
            round_sat = detect_progress_saturation([(i + 1, s) for i, s in enumerate(round_scores)],
                                                   ratio=0.95, tol=round_tol)
        except Exception:
            round_sat = None
    summary_conv = None
    if best_round_rec and best_round_rec.get("convergence_json") and os.path.exists(best_round_rec["convergence_json"]):
        try:
            with open(best_round_rec["convergence_json"], encoding="utf-8") as f:
                cj = json.load(f)
            summary_conv = {
                "json": best_round_rec["convergence_json"],
                "generation_saturation_value": cj.get("generation_saturation_value"),
                "generation_saturation_generation": cj.get("generation_saturation_generation"),
                "generation_converged_generation": cj.get("generation_converged_generation"),
                "step_saturation_value": cj.get("step_saturation_value"),
                "saturation_step_mA": cj.get("saturation_step_mA"),
                "converged_step_mA": cj.get("converged_step_mA"),
                "fixed_total_saturation_value": cj.get("fixed_total_saturation_value"),
                "early_stop_target": cj.get("early_stop_target"),
                "recommended_gens": cj.get("recommended_gens"),
                "recommended_step_mA": cj.get("recommended_step_mA"),
            }
        except Exception:
            summary_conv = None
    summary = {
        "schema": "ti_planner.case_summary.v1",
        "sid": sid, "target": target, "itotal_mA": total, "dose_mA": total,
        "pattern": spec.name,
        "pattern_mode": "zone_occupancy" if spec.constrained else "unconstrained",
        "zone_scope": zone_scope if spec.constrained else None,
        "zone_names": zone_names if spec.constrained else [],
        "pattern_allowed_zone_patterns": ([zone_pattern_code(p) for p in spec.allowed_patterns]
                                          if spec.constrained else []),
        "feasible_zone_patterns": feasible_codes,
        "eval_bed": eval_bed, "stage1_grid": stage1_grid_name,
        "stage2_adaptive": bool(stage2_adaptive),
        "n_seeds": n_seeds, "gens_limit": GENS, "auto_gens": auto_gens,
        "adaptive_gens": adaptive_gens,
        "rounds_requested": rounds_planned, "auto_rounds": auto_rounds,
        "min_rounds": min_rounds, "max_rounds": max_rounds,
        "rounds_run": rounds_run, "round_stop_reason": round_stop_reason,
        "round_tol": round_tol, "round_patience": round_patience,
        "round_scores": round_scores,
        "rounds": round_records,
        "round_saturation": round_sat,
        "best_round": running_best_round,
        "best_score": running_best if running_best > -1e29 else None,
        "best_round_dir": best_round_rec["dir"] if best_round_rec else None,
        "total_elapsed_sec": round(total_elapsed, 3),
        "total_elapsed_min": round(total_elapsed / 60.0, 3),
        "trace_csv": trace_path,
        "convergence": summary_conv,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(os.path.join(case_dir, "case_summary.json"), summary)
    log(f"=== case done in {total_elapsed:.2f}s ({total_elapsed/60.0:.2f} min); "
        f"rounds={rounds_run} ({round_stop_reason}); best={running_best:.4f} round={running_best_round}; "
        f"trace={trace_path} ===")
    return 0
