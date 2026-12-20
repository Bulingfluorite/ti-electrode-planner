# -*- coding: utf-8 -*-
"""Protocol v4 prior inference (zones_v4 + patterns_v4), direct replacement of v2.

Implements the frozen v4.1 rules (规划书 §4 / §5, decisions D1-B..D8-A):

Zones phase (``--phase zones``):
  * inputs: 4 mA prior ``stage1_population.csv`` (8 seeds x 100 rows) for all
    targets/subjects, per-subject 75-electrode coordinates from
    ``{features_root}/{sid}/features.npz``;
  * Procrustes alignment (translation + rotation + isotropic scale, no
    reflection) of all subjects to ``config.subjects[0]``;
  * per-target **independent** weighted KMeans on the 75 aligned mean
    coordinates, sample_weight = that target's pooled top-5% electrode slot
    frequencies (8 seeds x 5 rows x 4 slots x n_subjects):
      - deep targets   (rHC_deep / lHC_deep / rAmyg_deep): K=4, zone0..zone3
      - shallow targets (M1_L / DLPFC_L / SMA_L):           K=2, main/secondary
    no shared deep scope; fixed random_state=20261219, n_init=500;
  * zones are renumbered by descending cluster mass (deterministic tie-break
    by center (x,y,z) then min eid);
  * diagnostics: weighted silhouette, weighted permutation gap curve
    (k=1..maxK), bootstrap / split-half ARI, centers/masses/RMS/top electrodes;
  * single-subject fallback (D8-A): if only one subject is available the
    clustering falls back to that subject's own top-5% weights and is marked
    ``fallback_mode="single_subject_unstable"``;
  * outputs ``zones_v4.json`` (schema ti_planner.zones.v4) and per-subject
    projection ``zones_v4_subject/{sid}.json`` with subject-specific per-zone
    anchors ranked by that (sid, target) prior top-5% slot frequency.

Patterns phase (``--phase patterns``):
  * maps the 40 top-5% individuals of each (sid, target) to the target's own
    zone occupancy vectors -> decimal codes (deep 4 digits, shallow 2 digits);
  * seed_count / ind_freq / score_weight stats;
  * D3-A: candidates seed_count>=4; sort (seed_count desc, ind_freq desc,
    code asc); keep until cumulative top-5% coverage >= 80% (max 6, min 1);
  * D4-A: deep requires occupied_zones >= 3 (all 3-4 zone codes; no 0000/1/2);
  * D5-A: shallow keeps all observed K=2 patterns including ``40``;
  * fallback: if no candidate, take max ind_freq among structural+feasible
    observed codes; ties keep lexicographically smallest up to 2;
  * outputs ``patterns_v4.json`` (schema ti_planner.patterns.v4).

Pure standard library except zone KMeans/diagnostics which import numpy/sklearn
lazily inside the zones phase.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import time

from ..core.config import load_config
from ..core.io_utils import ensure_dir, write_json

TOP_QUANTILE = 0.05
TOP_PER_SEED = 5
N_SEEDS = 8
MIN_SEED_COUNT = 4  # ceil(8 / 2)
N_ORIGINAL = 75

DEEP_TARGETS = ("rHC_deep", "lHC_deep", "rAmyg_deep")
SHALLOW_TARGETS = ("M1_L", "DLPFC_L", "SMA_L")
DEEP_K = 4
SHALLOW_K = 2
DEEP_ZONE_ORDER = ["zone0", "zone1", "zone2", "zone3"]
SHALLOW_ZONE_ORDER = ["main", "secondary"]

KMEANS_RANDOM_STATE = 20261219
KMEANS_N_INIT = 500
DIAG_N_INIT = 10
GAP_MAX_K = 6
GAP_PERM_B = 5
BOOTSTRAP_B = 20
MIN_DEEP_OCCUPIED = 3
COVERAGE_TARGET = 0.80
MAX_ALLOWED_PATTERNS = 6
MIN_ALLOWED_PATTERNS = 1
N_ANCHOR_DEFAULT = 3

MIGRATION_HINT_V3 = (
    "v3 派生格式已直接替换，请用 v4 prior/dense 管线重新生成 "
    "(infer-prior --phase zones/patterns -> generate-dense)"
)


def _read_json(path: str):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _as_int(x, field: str, path: str) -> int:
    try:
        fx = float(x)
        if abs(fx - round(fx)) > 1e-9:
            raise ValueError
        return int(round(fx))
    except Exception as e:
        raise ValueError(f"{path}: invalid integer for column {field!r}: {x!r}") from e


def _as_float(x, field: str, path: str) -> float:
    try:
        return float(x)
    except Exception as e:
        raise ValueError(f"{path}: invalid float for column {field!r}: {x!r}") from e


def _parse_case_from_path(path: str):
    """Infer (sid, target, dose) from .../{sid}/{target}/{dose}/... path."""
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    sid = target = dose = None
    for i, p in enumerate(parts):
        if p.endswith("mA"):
            try:
                dose = float(p[:-2])
            except ValueError:
                pass
            if i >= 2:
                target = parts[i - 2]
            if i >= 3:
                sid = parts[i - 3]
            break
    return sid, target, dose


def _case_meta_for_path(path: str, rows: list[dict], meta_path: str | None = None):
    row = rows[0] if rows else {}
    sid_p, target_p, dose_p = _parse_case_from_path(path)
    meta = {}
    if meta_path and os.path.exists(meta_path):
        try:
            meta = _read_json(meta_path)
        except Exception:
            meta = {}
    sid = str(row.get("sid", "") or meta.get("sid", "") or sid_p or "").strip()
    target = str(row.get("target", "") or meta.get("target", "") or target_p or "").strip()
    dose_raw = row.get("dose_mA", "")
    if str(dose_raw).strip() == "":
        dose_raw = row.get("itotal_mA", "")
    if str(dose_raw).strip() == "":
        dose_raw = meta.get("dose_mA", meta.get("itotal_mA", dose_p))
    try:
        dose = float(dose_raw) if dose_raw is not None and str(dose_raw).strip() != "" else None
    except ValueError:
        dose = None
    return sid, target, dose


def find_prior_cases(prior_dir: str, targets_filter: list[str] | None = None,
                     sids_filter: list[str] | None = None) -> list[dict]:
    """Locate 4 mA prior stage1_population.csv files under prior_dir.

    Preferred layout: {prior_dir}/{sid}/{target}/4mA/any/stage1_population.csv.
    Also supports {prior_dir} pointing directly at a case directory.
    """
    prior_dir = os.path.abspath(prior_dir)
    if not os.path.isdir(prior_dir):
        raise FileNotFoundError(f"prior directory not found: {prior_dir}")
    found = []
    direct = os.path.join(prior_dir, "stage1_population.csv")
    if os.path.isfile(direct):
        found.append(direct)
    else:
        for sid_dir in sorted(os.listdir(prior_dir)):
            sp = os.path.join(prior_dir, sid_dir)
            if not os.path.isdir(sp):
                continue
            for target_dir in sorted(os.listdir(sp)):
                tp = os.path.join(sp, target_dir)
                if not os.path.isdir(tp):
                    continue
                candidates = []
                exact = os.path.join(tp, "4mA", "any", "stage1_population.csv")
                if os.path.isfile(exact):
                    candidates.append(exact)
                else:
                    candidates.extend(sorted(glob.glob(os.path.join(tp, "*", "*", "stage1_population.csv"))))
                for cpath in candidates:
                    _, _, dose = _parse_case_from_path(cpath)
                    if dose is not None and abs(dose - 4.0) > 1e-6:
                        continue
                    found.append(cpath)
    cases = []
    for path in sorted(set(os.path.abspath(p) for p in found)):
        rows = _read_csv(path)
        meta_path = os.path.join(os.path.dirname(path), "stage1_meta.json")
        sid, target, dose = _case_meta_for_path(path, rows, meta_path)
        if not sid or not target:
            raise ValueError(f"cannot infer sid/target for prior population file: {path}")
        if dose is not None and abs(dose - 4.0) > 1e-6:
            continue
        if sids_filter and sid not in sids_filter:
            continue
        if targets_filter and target not in targets_filter:
            continue
        cases.append({"sid": sid, "target": target, "path": path, "rows": rows})
    if not cases:
        raise FileNotFoundError(f"no 4 mA prior stage1_population.csv cases found under {prior_dir}")
    return cases


def validate_prior_rows(rows: list[dict], path: str) -> dict:
    """Validate required columns and 8-seed completeness; return per-seed top-5% rows."""
    if not rows:
        raise ValueError(f"{path}: empty stage1_population.csv")
    header = set(rows[0].keys())
    required = ["score", "e0", "e1", "e2", "e3", "seed_index"]
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    by_seed: dict[int, list[dict]] = {}
    for i, r in enumerate(rows):
        si = _as_int(r.get("seed_index"), "seed_index", path)
        score = _as_float(r.get("score"), "score", path)
        elecs = [_as_int(r.get(c), c, path) for c in ("e0", "e1", "e2", "e3")]
        if len(set(elecs)) != 4 or min(elecs) < 0 or max(elecs) >= N_ORIGINAL:
            raise ValueError(f"{path}: row {i + 2}: invalid original electrode ids {elecs}")
        by_seed.setdefault(si, []).append({"score": score, "elec": elecs, "seed_index": si,
                                           "pop_index": r.get("pop_index", "")})
    if len(by_seed) != N_SEEDS:
        raise ValueError(f"{path}: expected {N_SEEDS} seeds, found {len(by_seed)} "
                         f"(seed_index values={sorted(by_seed)})")
    top_by_seed: dict[int, list[dict]] = {}
    for si in sorted(by_seed):
        srows = by_seed[si]
        if len(srows) < TOP_PER_SEED:
            raise ValueError(f"{path}: seed_index={si} has only {len(srows)} rows "
                             f"(need at least {TOP_PER_SEED} for top-5%)")
        ordered = sorted(srows, key=lambda r: r["score"], reverse=True)  # stable
        top_by_seed[si] = ordered[:TOP_PER_SEED]
    return {"by_seed": by_seed, "top_by_seed": top_by_seed,
            "n_seeds": len(by_seed), "n_rows": len(rows)}


# --------------------------------------------------------------------------
# Target / scope conventions
# --------------------------------------------------------------------------

def target_group(target: str) -> str:
    t = str(target)
    if t in DEEP_TARGETS or t.endswith("_deep"):
        return "deep"
    return "shallow"


def scope_meta(target: str) -> dict:
    grp = target_group(target)
    if grp == "deep":
        return {"zone_scope": f"deep_{target}", "k": DEEP_K, "is_deep": True,
                "zone_order": list(DEEP_ZONE_ORDER),
                "occupied_zone_min": MIN_DEEP_OCCUPIED}
    return {"zone_scope": f"shallow_{target}", "k": SHALLOW_K, "is_deep": False,
            "zone_order": list(SHALLOW_ZONE_ORDER),
            "occupied_zone_min": 1}


def _order_cases(cases: list[dict], cfg: dict):
    subjects = [str(x) for x in cfg.get("subjects", [])]
    targets = [str(x) for x in cfg.get("target_order", [])]
    sid_idx = {s: i for i, s in enumerate(subjects)}
    t_idx = {t: i for i, t in enumerate(targets)}
    return sorted(cases, key=lambda c: (sid_idx.get(str(c["sid"]), 10 ** 6), str(c["sid"]),
                                        t_idx.get(str(c["target"]), 10 ** 6), str(c["target"])))


# --------------------------------------------------------------------------
# Procrustes alignment (similarity, no reflection)
# --------------------------------------------------------------------------

def procrustes_align(ref_pos, mov_pos) -> dict:
    """Align mov_pos (n,3) to ref_pos (n,3) by translation+rotation+isotropic scale.

    aligned = scale * (mov - mu_mov) @ rotation + mu_ref, det(rotation) == +1.
    """
    import numpy as np
    ref = np.asarray(ref_pos, dtype=np.float64)
    mov = np.asarray(mov_pos, dtype=np.float64)
    if ref.shape != mov.shape or ref.ndim != 2 or ref.shape[1] != 3:
        raise ValueError(f"procrustes_align shape mismatch: ref={ref.shape} mov={mov.shape}")
    mu_ref = ref.mean(axis=0)
    mu_mov = mov.mean(axis=0)
    Xc = ref - mu_ref
    Yc = mov - mu_mov
    H = Yc.T @ Xc
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U = U.copy()
        U[:, -1] *= -1.0
        R = U @ Vt
        S = S.copy()
        S[-1] *= -1.0
    denom = float((Yc * Yc).sum())
    if denom <= 0:
        raise ValueError("degenerate coordinates in procrustes_align (zero variance)")
    scale = float(S.sum() / denom)
    if scale <= 0:
        raise ValueError(f"non-positive procrustes scale {scale}")
    aligned = scale * (Yc @ R) + mu_ref
    residual = aligned - ref
    rms = float(np.sqrt((residual * residual).sum(axis=1).mean()))
    translation = mu_ref - scale * (mu_mov @ R)
    return {
        "aligned": aligned,
        "rotation": R.tolist(),
        "scale": scale,
        "translation": translation.tolist(),
        "rms_mm": rms,
        "det_rotation": float(np.linalg.det(R)),
    }


def align_subjects(cases: list[dict], features_root: str, reference_sid: str | None = None) -> dict:
    """Load features.npz electrode_pos and align all subjects to reference."""
    import numpy as np
    sids = [str(s) for s in dict.fromkeys(c["sid"] for c in cases)]
    if not features_root:
        raise ValueError("features_root is required for zones inference (config paths.features_root or --features-root)")
    coords = {}
    names = {}
    for sid in sids:
        p = os.path.join(features_root, sid, "features.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(f"features.npz not found for subject {sid}: {p}")
        z = np.load(p, allow_pickle=True)
        if "electrode_pos" not in z:
            raise ValueError(f"features.npz missing electrode_pos: {p}")
        pos = np.asarray(z["electrode_pos"], dtype=np.float64)
        if pos.ndim != 2 or pos.shape[0] < N_ORIGINAL or pos.shape[1] != 3:
            raise ValueError(f"features.npz electrode_pos must be [>=75,3], got {pos.shape}: {p}")
        coords[sid] = pos[:N_ORIGINAL]
        if "electrode_names" in z:
            nm = [str(x) for x in z["electrode_names"][:N_ORIGINAL]]
        else:
            nm = [f"e{i}" for i in range(N_ORIGINAL)]
        names[sid] = nm
    if reference_sid is None or reference_sid not in coords:
        reference_sid = sids[0]
    ref_names = names[reference_sid]
    for sid in sids:
        if names[sid] != ref_names:
            raise ValueError(
                f"electrode_names order differs between {reference_sid} and {sid}; "
                "v4 zone partition requires identical 75-electrode order")
    ref = coords[reference_sid]
    aligned = {}
    per_subject = {}
    rms_vals = []
    for sid in sids:
        if sid == reference_sid:
            aligned[sid] = ref.copy()
            per_subject[sid] = {"rms_mm": 0.0, "scale": 1.0,
                                "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0],
                                "det_rotation": 1.0}
            rms_vals.append(0.0)
            continue
        res = procrustes_align(ref, coords[sid])
        aligned[sid] = res["aligned"]
        per_subject[sid] = {"rms_mm": round(res["rms_mm"], 6),
                            "scale": round(res["scale"], 8),
                            "rotation": [[round(float(v), 8) for v in row] for row in res["rotation"]],
                            "translation": [round(float(v), 6) for v in res["translation"]],
                            "det_rotation": round(res["det_rotation"], 8)}
        rms_vals.append(res["rms_mm"])
    aligned_mean = np.mean(np.stack([aligned[s] for s in sids], axis=0), axis=0)
    return {
        "reference_sid": reference_sid,
        "sids": sids,
        "electrode_names": ref_names,
        "aligned": aligned,
        "aligned_mean": aligned_mean,
        "mean": {
            "method": "procrustes_similarity_no_reflection",
            "reference_sid": reference_sid,
            "n_subjects": len(sids),
            "rms_mm_mean": round(float(np.mean(rms_vals)), 6),
            "rms_mm_max": round(float(np.max(rms_vals)), 6),
            "per_subject": per_subject,
        },
    }


# --------------------------------------------------------------------------
# Top-5% slot frequencies and zone clustering
# --------------------------------------------------------------------------

def electrode_slot_frequencies(parsed: dict) -> list[int]:
    """Raw slot frequency (each of 40 top-5% rows contributes its 4 e0..e3 slots)."""
    freq = [0] * N_ORIGINAL
    for si in sorted(parsed["top_by_seed"]):
        for r in parsed["top_by_seed"][si]:
            for e in r["elec"]:
                freq[int(e)] += 1
    return freq


def _weighted_within_dispersion(X, weights, k, n_init):
    import numpy as np
    from sklearn.cluster import KMeans
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if k == 1 or len(X) == 0:
        wsum = w.sum()
        if wsum <= 0:
            return 0.0
        mu = (X * w[:, None]).sum(axis=0) / wsum
        d2 = ((X - mu) ** 2).sum(axis=1)
        return float((w * d2).sum())
    km = KMeans(n_clusters=int(k), random_state=KMEANS_RANDOM_STATE,
                n_init=int(n_init)).fit(X, sample_weight=w)
    labels = km.labels_
    centers = km.cluster_centers_[labels]
    d2 = ((X - centers) ** 2).sum(axis=1)
    return float((w * d2).sum())


def fit_weighted_zones(X, weights, k: int, zone_order: list[str]) -> dict:
    import numpy as np
    from sklearn.cluster import KMeans
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if X.shape != (N_ORIGINAL, 3):
        raise ValueError(f"aligned mean coordinates must be [75,3], got {X.shape}")
    if len(w) != N_ORIGINAL:
        raise ValueError(f"weights length {len(w)} != 75")
    if w.sum() <= 0:
        raise ValueError("all top-5% slot frequencies are zero; cannot fit zones")
    km = KMeans(n_clusters=int(k), random_state=KMEANS_RANDOM_STATE,
                n_init=KMEANS_N_INIT).fit(X, sample_weight=w)
    raw_labels = np.asarray(km.labels_, dtype=int)
    raw_centers = np.asarray(km.cluster_centers_, dtype=np.float64)
    masses_raw = np.zeros(k, dtype=np.float64)
    for c in range(k):
        members = np.flatnonzero(raw_labels == c)
        if members.size == 0:
            raise RuntimeError(f"empty KMeans cluster {c} for k={k}")
        masses_raw[c] = float(w[members].sum())
    # deterministic renumbering: mass desc, center (x,y,z) asc, min eid asc
    order = sorted(range(k), key=lambda c: (
        -masses_raw[c],
        tuple(float(v) for v in raw_centers[c]),
        int(np.flatnonzero(raw_labels == c).min()),
    ))
    mapping = {old: new for new, old in enumerate(order)}
    labels = np.asarray([mapping[int(c)] for c in raw_labels], dtype=int)
    centers = np.asarray([raw_centers[old] for old in order], dtype=np.float64)
    masses = [float(masses_raw[old]) for old in order]
    total_mass = float(sum(masses))
    shares = [m / total_mass if total_mass > 0 else 0.0 for m in masses]
    # weighted RMS radius per zone
    rms_radius = []
    for z in range(k):
        members = np.flatnonzero(labels == z)
        wz = w[members]
        d2 = ((X[members] - centers[z]) ** 2).sum(axis=1)
        if wz.sum() > 0:
            val = float(np.sqrt((wz * d2).sum() / wz.sum()))
        else:
            val = float(np.sqrt(d2.mean())) if len(members) else 0.0
        rms_radius.append(val)
    return {
        "labels": labels,
        "centers": centers,
        "masses_raw": masses,
        "masses_share": shares,
        "rms_radius_mm": rms_radius,
        "inertia": float(km.inertia_),
        "zone_order": list(zone_order),
    }


def _weighted_silhouette(X, labels, weights):
    """Weighted mean silhouette (sklearn silhouette_samples does not take sample_weight)."""
    import numpy as np
    try:
        from sklearn.metrics import silhouette_samples
        X = np.asarray(X, dtype=np.float64)
        labels = np.asarray(labels)
        w = np.asarray(weights, dtype=np.float64)
        uniq = np.unique(labels)
        if len(uniq) < 2 or len(uniq) >= len(X):
            return None
        s = silhouette_samples(X, labels)
        wsum = float(w.sum())
        if wsum > 0:
            val = float((s * w).sum() / wsum)
        else:
            val = float(s.mean())
        return round(val, 6) if np.isfinite(val) else None
    except Exception:
        return None


def _gap_curve(X, weights, k_main: int):
    """Weighted permutation gap statistic curve for k=1..maxK."""
    import numpy as np
    max_k = max(4, min(GAP_MAX_K, int(k_main) + 2))
    max_k = min(max_k, N_ORIGINAL - 1)
    rng = np.random.default_rng(KMEANS_RANDOM_STATE + 17)
    rows = []
    for k in range(1, max_k + 1):
        wk = _weighted_within_dispersion(X, weights, k, DIAG_N_INIT)
        log_wk = math.log(wk + 1e-12)
        perm_logs = []
        for _ in range(GAP_PERM_B):
            wp = rng.permutation(weights)
            if wp.sum() <= 0:
                continue
            wkp = _weighted_within_dispersion(X, wp, k, DIAG_N_INIT)
            perm_logs.append(math.log(wkp + 1e-12))
        if perm_logs:
            mean_log = float(np.mean(perm_logs))
            sd = float(np.std(perm_logs, ddof=1)) if len(perm_logs) > 1 else 0.0
            gap = mean_log - log_wk
            sk = sd * math.sqrt(1.0 + 1.0 / len(perm_logs))
        else:
            gap, sk = None, None
        rows.append({"k": int(k), "W_k": float(wk), "gap": None if gap is None else round(float(gap), 6),
                     "gap_sk": None if sk is None else round(float(sk), 6),
                     "n_perm": len(perm_logs)})
    # standard gap rule: smallest k with gap(k) >= gap(k+1) - sk(k+1)
    best_k = int(rows[-1]["k"])
    for i in range(len(rows) - 1):
        g, gnext, sknext = rows[i]["gap"], rows[i + 1]["gap"], rows[i + 1]["gap_sk"]
        if g is None or gnext is None:
            continue
        if g >= gnext - (sknext or 0.0):
            best_k = int(rows[i]["k"])
            break
    return {"curve": rows, "gap_best_k": best_k, "max_k": int(max_k),
            "n_perm": int(GAP_PERM_B), "diag_n_init": int(DIAG_N_INIT)}


def _stability_diagnostics(parsed_list: list[dict], subject_sids: list[str],
                           X, main_labels, k: int) -> dict:
    """Split-half + subject-bootstrap ARI of weighted KMeans re-fits."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    n = len(parsed_list)
    if n < 2:
        return {"split_half_ari": None, "bootstrap_ari": None, "bootstrap_ari_std": None,
                "stability_note": "single_subject_unstable: no cohort split possible"}
    freqs = np.asarray([electrode_slot_frequencies(p) for p in parsed_list], dtype=np.float64)
    # deterministic split-half by given subject order
    half = n // 2
    idx_a = list(range(0, half))
    idx_b = list(range(half, n))
    if not idx_a or not idx_b:
        idx_a, idx_b = [0], list(range(1, n))
    split_ari = None
    try:
        wa, wb = freqs[idx_a].sum(axis=0), freqs[idx_b].sum(axis=0)
        if wa.sum() > 0 and wb.sum() > 0:
            la = KMeans(n_clusters=int(k), random_state=KMEANS_RANDOM_STATE, n_init=DIAG_N_INIT)\
                .fit(X, sample_weight=wa).labels_
            lb = KMeans(n_clusters=int(k), random_state=KMEANS_RANDOM_STATE, n_init=DIAG_N_INIT)\
                .fit(X, sample_weight=wb).labels_
            split_ari = round(float(adjusted_rand_score(la, lb)), 6)
    except Exception:
        split_ari = None
    rng = np.random.default_rng(KMEANS_RANDOM_STATE + 29)
    aris = []
    for _ in range(BOOTSTRAP_B):
        pick = rng.integers(0, n, size=n)
        wb = freqs[pick].sum(axis=0)
        if wb.sum() <= 0:
            continue
        try:
            lb = KMeans(n_clusters=int(k), random_state=KMEANS_RANDOM_STATE, n_init=DIAG_N_INIT)\
                .fit(X, sample_weight=wb).labels_
            aris.append(float(adjusted_rand_score(main_labels, lb)))
        except Exception:
            continue
    boot = round(float(np.mean(aris)), 6) if aris else None
    boot_sd = round(float(np.std(aris, ddof=1)), 6) if len(aris) > 1 else (0.0 if aris else None)
    return {"split_half_ari": split_ari, "bootstrap_ari": boot, "bootstrap_ari_std": boot_sd,
            "bootstrap_B": int(BOOTSTRAP_B), "diag_n_init": int(DIAG_N_INIT)}


def _zone_top_electrodes(labels, weights, names, freq, z: int, n_top: int = 5):
    import numpy as np
    idx = [int(i) for i in np.flatnonzero(labels == z)]
    idx_sorted = sorted(idx, key=lambda e: (-float(weights[e]), int(e)))
    out = []
    total = float(sum(float(weights[i]) for i in idx)) or 1.0
    for e in idx_sorted[:n_top]:
        out.append({"eid": int(e), "name": names[e] if e < len(names) else f"e{e}",
                    "slot_freq": int(freq[e]) if freq is not None else int(weights[e]),
                    "weight": round(float(weights[e]), 6),
                    "share_in_zone": round(float(weights[e]) / total, 6)})
    return out


def infer_zones(cases: list[dict], cfg: dict, features_root: str, out_dir: str,
                force_single: bool = False, force_cohort: bool = False,
                n_anchor: int = N_ANCHOR_DEFAULT) -> dict:
    """Run v4 zones phase and write zones_v4.json + zones_v4_subject/{sid}.json."""
    import numpy as np
    ordered = _order_cases(cases, cfg)
    # group by target preserving deterministic order
    target_list = []
    for c in ordered:
        if c["target"] not in target_list:
            target_list.append(c["target"])
    # subject order per config
    subjects_cfg = [str(x) for x in cfg.get("subjects", [])]
    sids_present = [str(s) for s in dict.fromkeys(c["sid"] for c in ordered)]
    sids_ordered = [s for s in subjects_cfg if s in sids_present] + sorted(s for s in sids_present if s not in subjects_cfg)
    ref_cfg = str(subjects_cfg[0]) if subjects_cfg else (sids_ordered[0] if sids_ordered else None)
    reference_sid = ref_cfg if ref_cfg in sids_ordered else sids_ordered[0]
    t0 = time.time()
    alignment = align_subjects(ordered, features_root, reference_sid=reference_sid)
    X = alignment["aligned_mean"]
    names = alignment["electrode_names"]
    n_subjects = len(sids_ordered)
    single = bool(force_single or n_subjects < 2)
    if force_cohort and n_subjects < 2:
        single = True
    fallback_mode = "single_subject_unstable" if single else None

    scopes = {}
    target_to_scope = {}
    per_subject_targets: dict[str, dict] = {sid: {} for sid in sids_ordered}

    for target in target_list:
        sm = scope_meta(target)
        k = int(sm["k"])
        zone_order = list(sm["zone_order"])
        tcases = [c for c in ordered if c["target"] == target]
        tcases = sorted(tcases, key=lambda c: sids_ordered.index(str(c["sid"])))
        parsed_list = []
        sids_t = []
        source_runs = []
        for c in tcases:
            parsed = validate_prior_rows(c["rows"], c["path"])
            parsed_list.append(parsed)
            sids_t.append(str(c["sid"]))
            source_runs.append(c["path"])
        freqs = np.asarray([electrode_slot_frequencies(p) for p in parsed_list], dtype=np.float64)
        weights = freqs.sum(axis=0)
        if weights.sum() <= 0:
            raise ValueError(f"target {target}: zero top-5% slot frequencies across subjects")
        fit = fit_weighted_zones(X, weights, k, zone_order)
        labels = fit["labels"]
        centers = fit["centers"]
        masses_share = fit["masses_share"]
        masses_raw = fit["masses_raw"]
        sil = _weighted_silhouette(X, labels, weights)
        gap = _gap_curve(X, weights, k)
        stab = _stability_diagnostics(parsed_list, sids_t, X, labels, k)
        zone_top = [_zone_top_electrodes(labels, weights, names, weights, z, n_top=5) for z in range(k)]
        zone_labels = []
        for z in range(k):
            top_names = [x["name"] for x in zone_top[z][:3]]
            zone_labels.append(f"{zone_order[z]}[{'-'.join(top_names) if top_names else 'empty'}]")
        electrode_zone = {str(int(e)): int(labels[e]) for e in range(N_ORIGINAL)}
        # sanity: unique zone assignment covers 0..74
        if sorted(set(electrode_zone.values())) != list(range(k)):
            raise RuntimeError(f"target {target}: zone assignment does not cover all k zones")
        k_source = "fixed_by_target_group"
        k_sel = f"fixed_K{k}_per_target"
        scope_entry = {
            "targets": [str(target)],
            "k": k,
            "k_source": k_source,
            "zone_order": zone_order,
            "zone_labels": zone_labels,
            "centers": [[round(float(v), 4) for v in centers[z]] for z in range(k)],
            "zone_masses_target": [round(float(v), 8) for v in masses_share],
            "zone_masses_raw": [int(round(float(v))) for v in masses_raw],
            "electrode_zone": electrode_zone,
            "zone_top_electrodes": zone_top,
            "zone_stats": [
                {"zone_idx": z, "zone_name": zone_order[z],
                 "center": [round(float(v), 4) for v in centers[z]],
                 "mass_raw": int(round(float(masses_raw[z]))),
                 "mass_share": round(float(masses_share[z]), 8),
                 "rms_radius_mm": round(float(fit["rms_radius_mm"][z]), 4),
                 "n_electrodes": int(np.sum(labels == z)),
                 "top_electrodes": zone_top[z]}
                for z in range(k)
            ],
            "diagnostics": {
                "weighted_silhouette": sil,
                "gap_curve": gap["curve"],
                "gap_best_k": int(gap["gap_best_k"]),
                "gap_max_k": int(gap["max_k"]),
                "gap_n_perm": int(gap["n_perm"]),
                "bootstrap_ari": stab["bootstrap_ari"],
                "bootstrap_ari_std": stab["bootstrap_ari_std"],
                "bootstrap_B": stab.get("bootstrap_B", int(BOOTSTRAP_B)),
                "split_half_ari": stab["split_half_ari"],
                "k_selection": k_sel,
                "k_source": k_source,
                "fallback_mode": fallback_mode,
                "n_subjects": int(len(sids_t)),
                "n_slots": int(round(float(weights.sum()))),
                "reference_sid": reference_sid,
                "kmeans_random_state": KMEANS_RANDOM_STATE,
                "kmeans_n_init": KMEANS_N_INIT,
                **({"stability_note": stab["stability_note"]} if "stability_note" in stab else {}),
            },
            "source_runs": source_runs,
        }
        if target == "lHC_deep":
            scope_entry["note"] = ("独立 K=4 聚类（D1-B）；不与 rHC_deep/rAmyg_deep 共享 zone 划分，"
                                   "其簇结构由 lHC_deep 自身 prior 权重决定")
        scopes[sm["zone_scope"]] = scope_entry
        target_to_scope[str(target)] = sm["zone_scope"]
        print(f"[ti-planner] zones {sm['zone_scope']}: k={k} masses={[round(x, 4) for x in masses_share]} "
              f"silhouette={sil} bootstrap_ari={stab['bootstrap_ari']} "
              f"split_half_ari={stab['split_half_ari']} gap_best_k={gap['gap_best_k']} "
              f"centers={scope_entry['centers']}", flush=True)
        # per-subject info for this target
        t_index = {sid: i for i, sid in enumerate(sids_t)}
        for sid in sids_ordered:
            if sid not in t_index:
                continue
            parsed = parsed_list[t_index[sid]]
            freq = electrode_slot_frequencies(parsed)
            zones_out = []
            subj_zone_mass = []
            for z in range(k):
                orig = sorted(int(e) for e in np.flatnonzero(labels == z))
                score = [(int(e), int(freq[e])) for e in orig]
                # anchors ranked by (subject slot freq desc, eid asc)
                ranked = sorted(score, key=lambda x: (-x[1], x[0]))
                n_anc = max(1, min(int(n_anchor), len(orig)))
                anchor_eids = [int(e) for e, _ in ranked[:n_anc]]
                anchor_freqs = [int(f) for _, f in ranked[:n_anc]]
                zone_mass = int(sum(f for _, f in score))
                subj_zone_mass.append(zone_mass)
                zones_out.append({
                    "zone_idx": int(z),
                    "zone_name": zone_order[z],
                    "original_eids": orig,
                    "anchor_eids": anchor_eids,
                    "anchor_names": [names[e] for e in anchor_eids],
                    "anchor_id": int(anchor_eids[0]),
                    "anchor_freqs": anchor_freqs,
                    "anchor_source": "subject top-5% slot frequency within zone (desc freq, asc eid)",
                })
            tot = float(sum(subj_zone_mass))
            if tot > 0:
                subj_masses = [m / tot for m in subj_zone_mass]
                mass_src = "subject_top5_slot_freq"
            else:
                subj_masses = [float(x) for x in masses_share]
                mass_src = "target_template_fallback"
            per_subject_targets[sid][str(target)] = {
                "zone_scope": sm["zone_scope"],
                "n_zones": k,
                "zone_order": zone_order,
                "zones": zones_out,
                "zone_masses_subject": [round(float(x), 8) for x in subj_masses],
                "zone_masses_template": [round(float(x), 8) for x in masses_share],
                "mass_source": mass_src,
                "top5_slot_freq": {str(e): int(freq[e]) for e in range(N_ORIGINAL)},
                "n_individuals": len(parsed["top_by_seed"]) * TOP_PER_SEED,
                "source_runs": [tcases[t_index[sid]]["path"]],
            }

    created = time.strftime("%Y-%m-%d %H:%M:%S")
    align_mean = alignment["mean"]
    doc = {
        "schema": "ti_planner.zones.v4",
        "created": created,
        "reference_sid": reference_sid,
        "fallback_mode": fallback_mode,
        "mode": "single_subject_unstable" if single else "cohort",
        "k_source": "fixed_by_target_group",
        "target_to_scope": target_to_scope,
        "alignment": align_mean,
        "aligned_mean_pos": [[round(float(v), 4) for v in row] for row in X.tolist()],
        "scopes": scopes,
    }
    ensure_dir(out_dir)
    zones_path = os.path.join(out_dir, "zones_v4.json")
    write_json(zones_path, doc)
    subj_dir = os.path.join(out_dir, "zones_v4_subject")
    ensure_dir(subj_dir)
    for sid in sids_ordered:
        tmap = per_subject_targets[sid]
        order = [t for t in target_list if t in tmap]
        write_json(os.path.join(subj_dir, f"{sid}.json"), {
            "schema": "ti_planner.zones_subject.v4",
            "created": created,
            "sid": str(sid),
            "target_order": order,
            "fallback_mode": fallback_mode,
            "targets": tmap,
        })
    print(f"[ti-planner] infer-prior zones: scopes={len(scopes)} subjects={len(sids_ordered)} "
          f"fallback_mode={fallback_mode} rms_mm_mean={align_mean['rms_mm_mean']} -> {zones_path}", flush=True)
    return doc


# --------------------------------------------------------------------------
# Patterns v4 inference (pure standard library)
# --------------------------------------------------------------------------

def compute_zone_occupancy_stats(parsed: dict, electrode_zone, n_zones: int) -> dict:
    """Map the 40 top-5% individuals to zone occupancy codes and collect stats.

    ``electrode_zone`` may be a dict (str/int keys -> zone idx) or a length-75
    sequence of zone ids.
    """
    if isinstance(electrode_zone, dict):
        ezone = {}
        for k, v in electrode_zone.items():
            ezone[int(k)] = int(v)
    else:
        ezone = {i: int(v) for i, v in enumerate(electrode_zone)}
    nz = int(n_zones)
    stats: dict[str, dict] = {}
    seeds_with_code: dict[str, set] = {}
    top_by_seed = parsed["top_by_seed"]
    n_seeds = len(top_by_seed)
    for si in sorted(top_by_seed):
        rows = top_by_seed[si]
        max_score = max((float(r["score"]) for r in rows), default=0.0)
        per_code_ratio: dict[str, float] = {}
        for r in rows:
            counts = [0] * nz
            for e in r["elec"]:
                e = int(e)
                if e not in ezone:
                    raise ValueError(f"electrode eid {e} missing from electrode_zone")
                z = ezone[e]
                if not 0 <= z < nz:
                    raise ValueError(f"electrode eid {e} has invalid zone {z} (n_zones={nz})")
                counts[z] += 1
            if sum(counts) != 4:
                raise ValueError(f"invalid occupancy counts {counts}")
            code = "".join(str(c) for c in counts)
            st = stats.setdefault(code, {"seed_count": 0, "ind_freq": 0, "_sw": 0.0})
            st["ind_freq"] += 1
            seeds_with_code.setdefault(code, set()).add(si)
            if max_score > 0:
                ratio = float(r["score"]) / max_score
                per_code_ratio[code] = per_code_ratio.get(code, 0.0) + ratio
        for code, ratio_sum in per_code_ratio.items():
            stats[code]["_sw"] += ratio_sum / float(TOP_PER_SEED)
    for code, st in stats.items():
        st["seed_count"] = len(seeds_with_code.get(code, set()))
        sw = st.pop("_sw") / float(max(1, n_seeds))
        st["score_weight"] = round(float(sw), 8)
    ordered = {code: {"seed_count": int(stats[code]["seed_count"]),
                      "ind_freq": int(stats[code]["ind_freq"]),
                      "score_weight": float(stats[code]["score_weight"])}
               for code in sorted(stats)}
    return ordered


def select_allowed_zone_patterns(stats: dict, n_zones: int, is_deep: bool,
                                 zone_capacity=None,
                                 n_individuals_total: int = 40,
                                 min_seed_count: int = MIN_SEED_COUNT) -> dict:
    """Apply D3-A / D4-A / D5-A selection rules to observed occupancy stats."""
    nz = int(n_zones)

    def code_counts(code: str) -> list[int]:
        if len(code) != nz or any(c < "0" or c > "9" for c in code):
            raise ValueError(f"invalid zone pattern code {code!r} for n_zones={nz}")
        vals = [int(c) for c in code]
        if sum(vals) != 4:
            raise ValueError(f"zone pattern code {code!r} does not sum to 4")
        return vals

    caps = None
    if zone_capacity is not None:
        caps = [int(x) for x in zone_capacity]
        if len(caps) != nz:
            raise ValueError(f"zone_capacity length {len(caps)} != n_zones {nz}")

    def structural(code: str) -> bool:
        counts = code_counts(code)
        occupied = sum(1 for c in counts if c > 0)
        if is_deep:
            return occupied >= MIN_DEEP_OCCUPIED
        return True

    def feasible(code: str) -> bool:
        if caps is None:
            return True
        counts = code_counts(code)
        return all(c <= cap for c, cap in zip(counts, caps))

    def rank_key(code: str):
        return (-int(stats[code]["seed_count"]), -int(stats[code]["ind_freq"]), code)

    candidates = sorted(
        [c for c in stats if int(stats[c]["seed_count"]) >= int(min_seed_count)
         and structural(c) and feasible(c)],
        key=rank_key)
    fallback = False
    fallback_reason = None
    if candidates:
        allowed = []
        cov_count = 0
        for code in candidates:
            allowed.append(code)
            cov_count += int(stats[code]["ind_freq"])
            coverage = cov_count / float(max(1, n_individuals_total))
            if len(allowed) >= MAX_ALLOWED_PATTERNS or coverage >= COVERAGE_TARGET - 1e-12:
                break
    else:
        fallback = True
        pool = [c for c in stats if structural(c) and feasible(c)]
        if not pool:
            raise ValueError(
                f"no structural+feasible observed zone pattern (n_zones={nz}, deep={is_deep}, "
                f"caps={caps}, observed={sorted(stats)})")
        max_freq = max(int(stats[c]["ind_freq"]) for c in pool)
        tied = sorted(c for c in pool if int(stats[c]["ind_freq"]) == max_freq)
        allowed = tied[:2] if len(tied) > 1 else tied
        fallback_reason = (f"no candidate with seed_count>={min_seed_count} satisfying "
                           f"structural/feasible constraints; fallback to max ind_freq "
                           f"({max_freq}) among {len(pool)} observed structural+feasible codes")
    cov = sum(int(stats[c]["ind_freq"]) for c in allowed) / float(max(1, n_individuals_total))
    return {
        "allowed_zone_patterns": list(allowed),
        "candidate_zone_patterns": list(candidates),
        "zone_pattern_stats": {c: dict(stats[c]) for c in sorted(stats)},
        "occupied_zone_min": int(MIN_DEEP_OCCUPIED if is_deep else 1),
        "top5_coverage": round(float(cov), 8),
        "fallback": bool(fallback),
        "fallback_reason": fallback_reason,
        "n_individuals_total": int(n_individuals_total),
        "min_seed_count": int(min_seed_count),
        "max_allowed_patterns": int(MAX_ALLOWED_PATTERNS),
        "coverage_target": float(COVERAGE_TARGET),
    }


def infer_patterns(cases: list[dict], cfg: dict, zones_path: str, out_dir: str) -> dict:
    """Run v4 patterns phase and write patterns_v4.json."""
    if not os.path.exists(zones_path):
        legacy = os.path.join(out_dir, "hotspots_v2.json")
        if os.path.exists(legacy):
            raise ValueError(f"legacy hotspots_v2.json detected; {MIGRATION_HINT_V3} (zones_v4.json missing: {zones_path})")
        raise FileNotFoundError(f"zones_v4.json not found: {zones_path} (run --phase zones first)")
    zones_doc = _read_json(zones_path)
    if zones_doc.get("schema") != "ti_planner.zones.v4":
        raise ValueError(
            f"legacy/unsupported zones schema {zones_doc.get('schema')!r} at {zones_path}; "
            f"{MIGRATION_HINT_V3}")
    scopes = zones_doc.get("scopes", {})
    ordered = _order_cases(cases, cfg)
    targets_out = {}
    for c in ordered:
        sid, target, path, rows = str(c["sid"]), str(c["target"]), c["path"], c["rows"]
        sm = scope_meta(target)
        scope_name = sm["zone_scope"]
        if scope_name in scopes:
            scope = scopes[scope_name]
        else:
            found = [s for s, v in scopes.items() if target in (v.get("targets") or [])]
            if not found:
                raise KeyError(f"target {target!r} missing from zones_v4 scopes ({zones_path})")
            scope_name = found[0]
            scope = scopes[scope_name]
        n_zones = int(scope.get("k", sm["k"]))
        if n_zones != int(sm["k"]):
            raise ValueError(f"scope {scope_name}: k={n_zones} != expected {sm['k']} for target {target}")
        zone_order = list(scope.get("zone_order") or sm["zone_order"])
        if len(zone_order) != n_zones:
            raise ValueError(f"scope {scope_name}: zone_order length != k")
        ez = scope.get("electrode_zone", {})
        if len(ez) != N_ORIGINAL:
            raise ValueError(f"scope {scope_name}: electrode_zone must cover 75 eids, got {len(ez)}")
        parsed = validate_prior_rows(rows, path)
        stats = compute_zone_occupancy_stats(parsed, ez, n_zones)
        n_total = sum(1 for si in parsed["top_by_seed"] for _ in parsed["top_by_seed"][si])
        # capacity from original 75 zone membership (dense phase re-checks final pool capacity)
        orig_caps = [0] * n_zones
        for e in range(N_ORIGINAL):
            z = int(ez[str(e)])
            orig_caps[z] += 1
        is_deep = bool(sm["is_deep"])
        sel = select_allowed_zone_patterns(stats, n_zones, is_deep,
                                           zone_capacity=orig_caps,
                                           n_individuals_total=n_total)
        key = f"{sid}|{target}"
        targets_out[key] = {
            "sid": sid, "target": target,
            "zone_scope": scope_name,
            "zone_order": zone_order,
            "n_zones": n_zones,
            "allowed_zone_patterns": sel["allowed_zone_patterns"],
            "candidate_zone_patterns": sel["candidate_zone_patterns"],
            "zone_pattern_stats": sel["zone_pattern_stats"],
            "occupied_zone_min": sel["occupied_zone_min"],
            "top5_coverage": sel["top5_coverage"],
            "fallback": sel["fallback"],
            "fallback_reason": sel["fallback_reason"],
            "source_runs": [path],
            "n_seeds": parsed["n_seeds"],
            "top_quantile": TOP_QUANTILE,
            "top_per_seed": TOP_PER_SEED,
            "n_individuals_total": n_total,
            "zone_pool_capacity_orig": orig_caps,
            "capacity_check_stage": "pre_dense_original_counts",
            "min_seed_count": sel["min_seed_count"],
            "max_allowed_patterns": sel["max_allowed_patterns"],
            "coverage_target": sel["coverage_target"],
        }
    created = time.strftime("%Y-%m-%d %H:%M:%S")
    doc = {
        "schema": "ti_planner.patterns.v4",
        "zones_schema": "ti_planner.zones.v4",
        "created": created,
        "zones_path": os.path.abspath(zones_path),
        "reference_sid": zones_doc.get("reference_sid"),
        "fallback_mode": zones_doc.get("fallback_mode"),
        "targets": targets_out,
    }
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, "patterns_v4.json")
    write_json(out_path, doc)
    # concise diagnostics log
    n_fb = sum(1 for v in targets_out.values() if v["fallback"])
    by_scope: dict[str, dict[str, int]] = {}
    for v in targets_out.values():
        for code in v["allowed_zone_patterns"]:
            by_scope.setdefault(v["zone_scope"], {})[code] = by_scope.setdefault(v["zone_scope"], {}).get(code, 0) + 1
    print(f"[ti-planner] infer-prior patterns: cases={len(targets_out)} fallback_cases={n_fb} -> {out_path}",
          flush=True)
    for sc in sorted(by_scope):
        top = sorted(by_scope[sc].items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        print(f"[ti-planner]   {sc}: allowed pattern frequencies (case counts) {top}", flush=True)
    return doc


# --------------------------------------------------------------------------
# CLI entry
# --------------------------------------------------------------------------

def run_infer_prior(args) -> int:
    ws = getattr(args, "workspace", "") or "ti_workspace"
    cfg = load_config(ws if os.path.exists(os.path.join(ws, "config.json")) else None,
                      getattr(args, "config", "") or None)
    phase = (getattr(args, "phase", "all") or "all").strip().lower()
    if phase not in ("zones", "patterns", "all"):
        raise ValueError(f"invalid --phase {phase!r}; choose zones|patterns|all")
    prior_dir = getattr(args, "prior_dir", "") or os.path.join(ws, "prior", "ga")
    out_dir = getattr(args, "out_dir", "") or os.path.join(ws, "prior")
    sids_filter = [x.strip() for x in (getattr(args, "sids", "") or "").split(",") if x.strip()] or None
    targets_filter = [x.strip() for x in (getattr(args, "targets", "") or "").split(",") if x.strip()] or None
    t0 = time.time()
    cases = find_prior_cases(prior_dir, targets_filter=targets_filter, sids_filter=sids_filter)
    ensure_dir(out_dir)
    zones_path = getattr(args, "zones", "") or os.path.join(out_dir, "zones_v4.json")
    if phase in ("zones", "all"):
        features_root = getattr(args, "features_root", "") or cfg.get("paths", {}).get("features_root", "")
        force_single = bool(getattr(args, "single_subject", False))
        force_cohort = bool(getattr(args, "cohort", False))
        infer_zones(cases, cfg, features_root, out_dir,
                    force_single=force_single, force_cohort=force_cohort)
        if phase == "all":
            zones_path = os.path.join(out_dir, "zones_v4.json")
    if phase in ("patterns", "all"):
        infer_patterns(cases, cfg, zones_path, out_dir)
    print(f"[ti-planner] infer-prior phase={phase} done in {time.time() - t0:.2f}s", flush=True)
    return 0
