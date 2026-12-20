# -*- coding: utf-8 -*-
"""Official Stoupis GA-aligned objective evaluator on arbitrary target ROIs.

The numerical heavy dependencies (numpy, h5py, torch) are imported lazily so the
rest of the CLI (help/init/patterns/target-check metadata) stays stdlib-only.

Objective (fixed total current S, default 2 mA; 21 pair currents by default):
 for montage (e0,e1,e2,e3) and current (I1,I2):
   p1 = E[e0] - E[e1]; p2 = E[e2] - E[e3]        (V/m per 1 A)
   E1 = (I1*1e-3) * p1; E2 = (I2*1e-3) * p2
   TI = Grossman_max_TI(E1, E2)
 For each target ROI mask R:
   roi_mean = mean(TI[R])
   nonroi_sum = sum over AAL labels l not in excluded label set of mean(TI[label==l])
   fitness = roi_mean / max(nonroi_sum, 1e-12) * 10000
 If max(TI[R]) >= threshold (default 0.2 V/m) for any current:
   raw = max fitness among passing currents
 else:
   penalty = 100 * (threshold - mean_over_currents(max(TI[R])))^2 + 1000
   raw = min fitness over currents - penalty
 official objective (minimized by GA) = -round(raw, 2)
 Duplicate electrode tuple (n_unique != 4):
   objective = 100 * (n_unique - 4)^2 + 10000
"""
from __future__ import annotations

import os
import time

from ..core.target_spec import expand_pattern, get_target, load_target_spec, resolve_subject_paths

# lazy deps
np = None
h5py = None
torch = None
_DEPS = False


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
            "official-ga/official-evaluate requires numpy, h5py and torch; "
            "install them in the GPU environment. Missing: " + str(e)
        ) from e
    np, h5py, torch = _np, _h5py, _torch
    _DEPS = True


def ratio_to_fitness(roi_mean: float, nonroi_sum: float) -> float:
    return (float(roi_mean) / max(float(nonroi_sum), 1e-12)) * 10000.0


def select_official_current(fit_values, max_values, threshold: float = 0.2) -> dict:
    """Pure-Python implementation of the official current-selection rule."""
    fits = [float(x) for x in fit_values]
    maxs = [float(x) for x in max_values]
    if not fits or len(fits) != len(maxs):
        raise ValueError("fit_values and max_values must be non-empty and same length")
    passing = [i for i, m in enumerate(maxs) if m >= float(threshold)]
    if passing:
        j = max(passing, key=lambda i: fits[i])
        raw = fits[j]
        n_passed = len(passing)
    else:
        j = min(range(len(fits)), key=lambda i: fits[i])
        mean_max = sum(maxs) / float(len(maxs))
        penalty = 100.0 * (float(threshold) - mean_max) ** 2 + 1000.0
        raw = min(fits) - penalty
        n_passed = 0
    return {
        "current_index": int(j),
        "raw_fitness": float(raw),
        "official_objective": -float(round(raw, 2)),
        "fitness_rounded": float(round(raw, 2)),
        "n_passed": int(n_passed),
        "passed": bool(n_passed > 0),
    }


def ti_envelope(e1, e2):
    """Grossman max TI envelope (torch tensors, identical to SimNIBS get_maxTI)."""
    ensure_deps()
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


def official_currents(total_mA: float = 2.0, i_lo_mA: float = 0.5, i_step_mA: float = 0.05):
    ensure_deps()
    total = float(total_mA)
    lo = float(i_lo_mA)
    step = float(i_step_mA)
    hi = total - lo
    if step <= 0 or hi < lo - 1e-12:
        raise ValueError(f"invalid current grid: total={total}, i_lo={lo}, i_step={step}")
    n = int(round((hi - lo) / step))
    vals = np.round(lo + np.arange(n + 1, dtype=np.float64) * step, 6)
    pairs = []
    for i in vals:
        j = round(total - float(i), 6)
        if any(abs(j - float(v)) < 1e-9 for v in vals):
            pairs.append((float(i), float(j)))
    # preserve official ordering: iterate i ascending, j determined
    pairs = sorted(set(pairs), key=lambda p: (p[0], p[1]))
    if not pairs:
        raise ValueError("empty current grid")
    return pairs


def _decode(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def choose_target_name(spec: dict, name: str):
    return get_target(spec, name)


class OfficialEvaluator:
    """Per-subject, per-target official-aligned GPU/CPU evaluator."""

    def __init__(self, target_name: str, sid: str, target_spec, label_root: str = "",
                 voxel_root: str = "", device: str = "cuda", threshold: float = 0.2,
                 batch_m: int = 32, current_chunk: int = 21, total_mA: float = 2.0,
                 i_lo_mA: float = 0.5, i_step_mA: float = 0.05):
        ensure_deps()
        self.sid = str(sid)
        self.spec = target_spec if isinstance(target_spec, dict) and "targets" in target_spec \
            else load_target_spec(target_spec)
        self.target_name = str(target_name)
        self.target = get_target(self.spec, self.target_name)
        self.defaults = self.spec["defaults"]
        self.threshold = float(threshold)
        self.total_mA = float(total_mA)
        self.batch_m = int(batch_m)
        self.current_chunk = int(current_chunk)
        if device != "cpu" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)

        labels_path, voxel_path = resolve_subject_paths(
            self.target, self.defaults, self.sid, label_root=label_root, voxel_root=voxel_root)
        self.labels_path = os.path.abspath(labels_path)
        self.voxel_path = os.path.abspath(voxel_path)
        if not os.path.exists(self.labels_path):
            raise FileNotFoundError(f"label file not found: {self.labels_path}")
        if not os.path.exists(self.voxel_path):
            raise FileNotFoundError(f"voxel leadfield not found: {self.voxel_path}")

        with h5py.File(self.voxel_path, "r") as h:
            if "E" not in h:
                raise ValueError(f"{self.voxel_path}: missing dataset 'E'")
            E = h["E"][:].astype(np.float32)
            self.electrode_names = [_decode(x) for x in h.attrs.get("electrode_names", [])]
            coords_h5 = h["coords"][:] if "coords" in h else None
        if E.ndim != 3 or E.shape[2] != 3:
            raise ValueError(f"{self.voxel_path}: E must have shape [n_elec, n_vox, 3], got {E.shape}")
        n_vox = int(E.shape[1])
        self.n_vox = n_vox
        self.n_elec = int(E.shape[0])

        z = np.load(self.labels_path, allow_pickle=True)
        labels_key = self.target.get("labels_key") or self.defaults.get("labels_key") or "labels"
        if labels_key not in z:
            raise ValueError(f"{self.labels_path}: missing '{labels_key}' (keys: {list(z.keys())})")
        labels = np.asarray(z[labels_key]).astype(np.int64).ravel()
        if len(labels) != n_vox:
            raise ValueError(f"label/voxel mismatch: {len(labels)} vs {n_vox} ({self.labels_path})")

        # ---- resolve ROI mask according to target kind --------------------
        kind = self.target["kind"]
        if kind == "aal":
            roi_mask = np.isin(labels, np.asarray(self.target["roi_labels"], dtype=np.int64))
        elif kind == "voxel_mask":
            mask_path = expand_pattern(self.target["mask_file"], sid=self.sid,
                                       label_root=label_root, voxel_root=voxel_root)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"mask file not found: {mask_path}")
            if mask_path.endswith(".npz"):
                mz = np.load(mask_path, allow_pickle=True)
                key = self.target.get("mask_key", "mask")
                if key in mz:
                    m = mz[key]
                else:
                    for alt in ("mask", "roi_mask", "is_roi"):
                        if alt in mz:
                            m = mz[alt]
                            break
                    else:
                        raise ValueError(f"{mask_path}: missing mask key {key!r} (keys: {list(mz.keys())})")
            elif mask_path.endswith(".npy"):
                m = np.load(mask_path, allow_pickle=True)
            else:
                raise ValueError(f"unsupported mask file extension: {mask_path}")
            m = np.asarray(m).ravel()
            if len(m) != n_vox:
                raise ValueError(f"mask/voxel mismatch: {len(m)} vs {n_vox} ({mask_path})")
            roi_mask = m.astype(bool)
        elif kind in ("mni_sphere", "coord_sphere"):
            if kind == "mni_sphere":
                coords = None
                for key in ("mni_coords", "coords_mni"):
                    if key in z:
                        coords = np.asarray(z[key], dtype=np.float64)
                        break
                if coords is None:
                    raise ValueError(f"{self.labels_path}: mni_sphere requires 'mni_coords' in label npz")
                center = np.asarray(self.target["center_mni"], dtype=np.float64)
            else:
                coords = None
                if "coords" in z:
                    coords = np.asarray(z["coords"], dtype=np.float64)
                elif coords_h5 is not None:
                    coords = np.asarray(coords_h5, dtype=np.float64)
                if coords is None:
                    raise ValueError(f"coord_sphere requires coords in label npz or voxel h5")
                center = np.asarray(self.target["center"], dtype=np.float64)
            if coords.ndim != 2 or coords.shape != (n_vox, 3):
                raise ValueError(f"coords shape mismatch: {coords.shape} vs ({n_vox},3)")
            roi_mask = np.linalg.norm(coords - center[None, :], axis=1) <= float(self.target["radius_mm"])
        else:
            raise ValueError(f"unknown target kind: {kind}")
        roi_mask = np.asarray(roi_mask, dtype=bool).ravel()
        if not roi_mask.any():
            raise ValueError(f"{self.sid}/{self.target_name}: ROI mask is empty")

        # ---- excluded AAL labels and denominator weights ------------------
        exc_cfg = self.target["exclude"]
        if exc_cfg["mode"] == "labels":
            excluded = sorted(set(int(x) for x in exc_cfg["labels"]))
        else:
            excluded = sorted(set(int(x) for x in np.unique(labels[roi_mask]) if int(x) > 0))
        self.excluded_labels = excluded
        labeled = labels > 0
        self.n_labeled = int(labeled.sum())
        if self.n_labeled > 0:
            ulab, ucnt = np.unique(labels[labeled], return_counts=True)
            self.region_ids = [int(x) for x in ulab]
            self.label_counts = {int(v): int(c) for v, c in zip(ulab, ucnt)}
            max_lab = int(max(int(ulab.max()), max(excluded) if excluded else 0)) + 1
            inv = np.zeros(max_lab, dtype=np.float32)
            inv[ulab.astype(np.int64)] = (1.0 / ucnt.astype(np.float32))
            w_all = inv[labels.clip(min=0)].astype(np.float32)
            w_all[~labeled] = 0.0
            exc_mask = np.isin(labels, np.asarray(excluded, dtype=np.int64)) if excluded else np.zeros(n_vox, dtype=bool)
            w_exc = np.where(exc_mask, w_all, np.float32(0.0))
            den_w = (w_all - w_exc).astype(np.float32)
        else:
            if exc_cfg["mode"] == "labels" or kind == "aal":
                raise ValueError(f"{self.sid}/{self.target_name}: no labeled AAL voxels for denominator")
            self.region_ids = []
            self.label_counts = {}
            den_w = np.zeros(n_vox, dtype=np.float32)
            raise ValueError(f"{self.sid}/{self.target_name}: label npz has no nonzero AAL labels for denominator")
        if kind == "aal":
            missing = [int(x) for x in self.target["roi_labels"] if int(x) not in self.label_counts]
            if missing:
                raise ValueError(f"{self.sid}/{self.target_name}: ROI AAL label(s) missing: {missing}")

        self.labels = labels
        self.roi_mask = roi_mask
        self.roi_idx_np = np.flatnonzero(roi_mask)
        self.n_roi = int(len(self.roi_idx_np))
        self.den_w_np = den_w
        self.E = torch.from_numpy(E).to(self.device)
        self.roi_idx = torch.from_numpy(self.roi_idx_np).long().to(self.device)
        self.den_w = torch.from_numpy(den_w).to(self.device)
        self.currents_mA = official_currents(self.total_mA, i_lo_mA, i_step_mA)
        self.i1 = torch.tensor([c[0] for c in self.currents_mA], dtype=torch.float32, device=self.device)
        self.i2 = torch.tensor([c[1] for c in self.currents_mA], dtype=torch.float32, device=self.device)
        self.n_currents = len(self.currents_mA)
        self.cache = {}
        self.reset_counters()

    def reset_counters(self):
        self.n_eval_calls = 0
        self.n_eval_montages = 0
        self.n_requested = 0
        self.n_cache_hits = 0
        self.n_duplicates = 0

    def clear_cache(self):
        self.cache = {}

    @property
    def meta(self):
        return {
            "sid": self.sid, "target": self.target_name,
            "target_kind": self.target["kind"],
            "roi_labels": self.target.get("roi_labels"),
            "excluded_labels": self.excluded_labels,
            "exclude_mode": self.target["exclude"]["mode"],
            "roi_voxels": self.n_roi, "n_vox": self.n_vox,
            "n_labeled": self.n_labeled, "n_regions": len(self.region_ids),
            "n_elec": self.n_elec,
            "threshold_V_per_m": self.threshold,
            "total_mA": self.total_mA,
            "n_currents": self.n_currents,
            "currents_mA": self.currents_mA,
            "units": "V/m per 1 A injection",
            "device": str(self.device),
        }

    def _evaluate_valid(self, montages):
        M = len(montages)
        out_score = np.zeros(M, dtype=np.float64)
        out_official = np.zeros(M, dtype=np.float64)
        out_max_roi = np.zeros(M, dtype=np.float64)
        out_mean_max_roi = np.zeros(M, dtype=np.float64)
        out_roi_mean = np.zeros(M, dtype=np.float64)
        out_nonroi_sum = np.zeros(M, dtype=np.float64)
        out_ratio = np.zeros(M, dtype=np.float64)
        out_i1 = np.zeros(M, dtype=np.float64)
        out_i2 = np.zeros(M, dtype=np.float64)
        out_passed = np.zeros(M, dtype=np.int64)
        out_npass = np.zeros(M, dtype=np.int64)
        out_cov = np.zeros(M, dtype=np.float64)
        out_voff = np.zeros(M, dtype=np.float64)
        for ms in range(0, M, self.batch_m):
            me = min(M, ms + self.batch_m)
            mt = torch.as_tensor(np.asarray(montages[ms:me], dtype=np.int64),
                                 dtype=torch.long, device=self.device)
            p1 = self.E[mt[:, 0]] - self.E[mt[:, 1]]
            p2 = self.E[mt[:, 2]] - self.E[mt[:, 3]]
            B = me - ms
            max_vals = torch.empty((B, self.n_currents), dtype=torch.float32, device=self.device)
            fit_vals = torch.empty((B, self.n_currents), dtype=torch.float32, device=self.device)
            roi_means = torch.empty((B, self.n_currents), dtype=torch.float32, device=self.device)
            nonroi_sums = torch.empty((B, self.n_currents), dtype=torch.float32, device=self.device)
            for cs in range(0, self.n_currents, self.current_chunk):
                ce = min(self.n_currents, cs + self.current_chunk)
                K = ce - cs
                s1 = (self.i1[cs:ce] * 1e-3)[None, :, None, None]
                s2 = (self.i2[cs:ce] * 1e-3)[None, :, None, None]
                e1 = p1[:, None, :, :] * s1
                e2 = p2[:, None, :, :] * s2
                ti = ti_envelope(e1, e2)
                del e1, e2
                ti_roi = ti[:, :, self.roi_idx]
                max_vals[:, cs:ce] = ti_roi.amax(dim=-1)
                rm = ti_roi.mean(dim=-1)
                roi_means[:, cs:ce] = rm
                nr = (ti * self.den_w[None, None, :]).sum(dim=-1)
                nonroi_sums[:, cs:ce] = nr
                fit_vals[:, cs:ce] = (rm / torch.clamp_min(nr, 1e-12)) * 10000.0
                del ti, ti_roi, nr
            max_np = max_vals.cpu().numpy()
            fit_np = fit_vals.cpu().numpy()
            j_list = []
            for bi in range(B):
                mi = ms + bi
                sel = select_official_current(fit_np[bi], max_np[bi], self.threshold)
                j = sel["current_index"]
                j_list.append(j)
                out_score[mi] = sel["raw_fitness"]
                out_official[mi] = -float(np.round(sel["raw_fitness"], 2))
                out_max_roi[mi] = float(max_np[bi, j])
                out_mean_max_roi[mi] = float(np.mean(max_np[bi]))
                out_roi_mean[mi] = float(roi_means[bi, j].item())
                out_nonroi_sum[mi] = float(nonroi_sums[bi, j].item())
                out_ratio[mi] = float(out_roi_mean[mi] / max(out_nonroi_sum[mi], 1e-12))
                out_i1[mi] = float(self.currents_mA[j][0])
                out_i2[mi] = float(self.currents_mA[j][1])
                out_passed[mi] = j if sel["n_passed"] > 0 else -1
                out_npass[mi] = sel["n_passed"]
            # tool-style metrics (E_ROI = roi_mean, coverage, V_off_vox) at each
            # candidate's officially selected current pair
            j_idx = torch.as_tensor(j_list, dtype=torch.long, device=self.device)
            s1_sel = (self.i1[j_idx] * 1e-3)[:, None, None]
            s2_sel = (self.i2[j_idx] * 1e-3)[:, None, None]
            ti_sel = ti_envelope(p1 * s1_sel, p2 * s2_sel)
            roi_sel = ti_sel[:, self.roi_idx]
            on_roi = (roi_sel >= self.threshold)
            on_all = (ti_sel >= self.threshold)
            out_cov[ms:me] = on_roi.float().mean(dim=1).cpu().numpy()
            out_voff[ms:me] = ((on_all.sum(dim=1) - on_roi.sum(dim=1)).float()
                               / float(self.n_vox)).cpu().numpy()
            del ti_sel, roi_sel, on_roi, on_all
        return {
            "score": out_score, "official_objective": out_official,
            "max_ti_roi": out_max_roi, "mean_max_ti_roi": out_mean_max_roi,
            "roi_mean": out_roi_mean, "nonroi_region_mean_sum": out_nonroi_sum,
            "region_ratio": out_ratio, "i1_mA": out_i1, "i2_mA": out_i2,
            "best_current_index": out_passed, "n_currents_passing": out_npass,
            "coverage": out_cov, "v_off_vox": out_voff,
        }

    def evaluate_solution(self, montage, i1_mA: float, i2_mA: float) -> dict:
        """Tool-style metrics for one fixed montage + current pair.

        Returns E_ROI (same as official roi_mean), coverage, V_off_vox, max_ti_roi.
        Coverage = fraction of ROI voxels with TI >= threshold.
        V_off_vox = #(non-ROI GM voxels with TI >= threshold) / n_vox_total,
        identical to the original ti-planner CaseEvaluator definition.
        """
        ensure_deps()
        row = [int(x) for x in montage]
        if len(row) != 4 or len(set(row)) != 4 or min(row) < 0 or max(row) >= self.n_elec:
            raise ValueError(f"invalid montage: {row}")
        with torch.no_grad():
            p1 = self.E[row[0]] - self.E[row[1]]
            p2 = self.E[row[2]] - self.E[row[3]]
            s1 = float(i1_mA) * 1e-3
            s2 = float(i2_mA) * 1e-3
            ti = ti_envelope(p1 * s1, p2 * s2)
            roi_ti = ti[self.roi_idx]
            on_roi = (roi_ti >= self.threshold)
            on_all = (ti >= self.threshold)
            e_roi = float(roi_ti.mean().item())
            coverage = float(on_roi.float().mean().item())
            v_off_vox = float((on_all.sum().item() - on_roi.sum().item()) / float(self.n_vox))
            max_ti_roi = float(roi_ti.max().item())
        return {
            "e_roi": e_roi, "coverage": coverage, "v_off_vox": v_off_vox,
            "max_ti_roi": max_ti_roi, "n_roi": int(self.n_roi), "n_vox": int(self.n_vox),
            "threshold_V_per_m": float(self.threshold),
            "i1_mA": float(i1_mA), "i2_mA": float(i2_mA),
        }

    def evaluate(self, montages, use_cache: bool = True):
        """Evaluate an array/list of 4-electrode montages.

        Returns a dict of numpy arrays: `score` = raw positive fitness (higher is
        better), `official_objective` = -round(raw, 2) (minimized by official GA),
        plus detailed metrics. Invalid/duplicate tuples receive the official
        duplicate penalty.
        """
        ensure_deps()
        montages = np.asarray(montages, dtype=np.int64)
        if montages.ndim == 1:
            montages = montages.reshape(1, -1)
        if montages.ndim != 2 or montages.shape[1] != 4:
            raise ValueError(f"montages must have shape [M,4], got {montages.shape}")
        M = len(montages)
        self.n_requested += M
        res = {
            "score": np.zeros(M, dtype=np.float64),
            "official_objective": np.zeros(M, dtype=np.float64),
            "max_ti_roi": np.zeros(M, dtype=np.float64),
            "mean_max_ti_roi": np.zeros(M, dtype=np.float64),
            "roi_mean": np.zeros(M, dtype=np.float64),
            "nonroi_region_mean_sum": np.zeros(M, dtype=np.float64),
            "region_ratio": np.zeros(M, dtype=np.float64),
            "i1_mA": np.zeros(M, dtype=np.float64),
            "i2_mA": np.zeros(M, dtype=np.float64),
            "best_current_index": np.full(M, -1, dtype=np.int64),
            "n_currents_passing": np.zeros(M, dtype=np.int64),
            "coverage": np.zeros(M, dtype=np.float64),
            "v_off_vox": np.zeros(M, dtype=np.float64),
            "is_duplicate": np.zeros(M, dtype=bool),
        }
        valid_idx, valid_rows = [], []
        for i in range(M):
            row = tuple(int(x) for x in montages[i])
            nuniq = len(set(row))
            if nuniq != 4 or min(row) < 0 or max(row) >= self.n_elec:
                pen = 100.0 * (abs(nuniq - 4) ** 2) + 10000.0
                res["score"][i] = -pen
                res["official_objective"][i] = pen
                res["is_duplicate"][i] = True
                self.n_duplicates += 1
                continue
            if use_cache and row in self.cache:
                for k, v in self.cache[row].items():
                    res[k][i] = v
                self.n_cache_hits += 1
                continue
            valid_idx.append(i)
            valid_rows.append(row)
        if valid_rows:
            sub = self._evaluate_valid(np.asarray(valid_rows, dtype=np.int64))
            keys = ("score", "official_objective", "max_ti_roi", "mean_max_ti_roi",
                    "roi_mean", "nonroi_region_mean_sum", "region_ratio",
                    "i1_mA", "i2_mA", "best_current_index", "n_currents_passing",
                    "coverage", "v_off_vox")
            for k in keys:
                res[k][valid_idx] = sub[k]
            if use_cache:
                for j, row in enumerate(valid_rows):
                    self.cache[row] = {k: sub[k][j] for k in keys}
            self.n_eval_calls += 1
            self.n_eval_montages += len(valid_rows)
        return res
