# -*- coding: utf-8 -*-
"""Zone-aware dense scalp electrode generator (protocol v4, schema ti_planner.dense.v4).

Direct replacement of the v3 hotspot-based dense config:

* input zones_v4_subject/{sid}.json + patterns_v4.json + features.npz + skin.stl;
* per target (D1-B independent zone scopes):
    - all 75 original electrodes mapped to exactly one zone;
    - per-zone anchors = that (sid,target) prior top-5% slot frequency top-3
      original electrodes inside the zone (from zones_v4_subject);
    - per-target dense budget Q_total=12 (D6-A) allocated by subject-specific
      zone mass shares with a quota floor (requested min_q=4; capped to
      floor(Q_total / K) when K zones make min_q=4 impossible under Q_total,
      i.e. deep K=4 -> effective floor 3 -> 3/3/3/3; recorded explicitly);
    - geometry reuses place_dense: convex hull (+margin) of zone anchors on the
      scalp, geodesic <= r_band, center distance >= d_min from ALL placed
      original+dense points; margin +2mm up to +15mm, then r_band expansion up
      to +15mm if quota cannot be met; order target_order -> zone_idx;
    - control dense: per-zone mirror / regenerated fallback via place_control,
      control count equals target count per target; control electrodes never
      enter the experimental zone pool;
* outputs ALL_{sid}_dense_config.json (schema ti_planner.dense.v4) and
  ALL_{sid}_dense_electrodes.csv; rejects old v3 dense / hotspots formats.
"""
from __future__ import annotations

import json
import math
import os
import time

from ..core.config import load_config
from ..core.io_utils import ensure_dir, write_json
from .patterns import load_patterns_v4, zone_pattern_code

DENSE_SCHEMA = "ti_planner.dense.v4"
ZONES_SUBJECT_SCHEMA = "ti_planner.zones_subject.v4"
DENSE_TOTAL_PER_TARGET_DEFAULT = 12
MIN_QUOTA_DEFAULT = 4
N_ANCHOR_DEFAULT = 3

MIGRATION_HINT = (
    "v3 派生格式已直接替换，请用 v4 prior/dense 管线重新生成 "
    "(infer-prior --phase zones/patterns -> generate-dense --zones ... --patterns ...)"
)


def load_stl(path):
    import numpy as np
    with open(path, "rb") as f:
        head = f.read(300)
    if head.lstrip().lower().startswith(b"solid") and b"facet" in head.lower():
        V = []
        with open(path, "r", errors="ignore") as f:
            for line in f:
                s = line.lstrip()
                if s.startswith("vertex "):
                    p = s.split()
                    V.append((float(p[1]), float(p[2]), float(p[3])))
        V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
    else:
        with open(path, "rb") as f:
            f.read(80)
            n = int(np.frombuffer(f.read(4), dtype=np.uint32)[0])
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            tri = np.frombuffer(f.read(n * 50), dtype=dt)
        V = tri["v"].reshape(-1, 3).astype(np.float64)
    key = np.round(V / 1e-3).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.reshape(-1, 3).astype(np.int64)


def vertex_adjacency(verts, faces):
    import numpy as np
    from scipy.sparse import coo_matrix
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    d = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)
    return coo_matrix((d, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()


def geodesic(adj, src, maxdist=80.0):
    from scipy.sparse.csgraph import dijkstra
    return dijkstra(adj, directed=False, indices=src, limit=maxdist)


def band_hull_mask(verts, region_pts, margin):
    import numpy as np
    from scipy.spatial import ConvexHull
    c = region_pts.mean(0)
    _, _, vt = np.linalg.svd(region_pts - c)
    e1, e2 = vt[0], vt[1]

    def proj(p):
        q = p - c
        return np.stack([q @ e1, q @ e2], -1)

    hp2 = proj(region_pts)
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circ = margin * np.stack([np.cos(ang), np.sin(ang)], -1)
    ext = (hp2[:, None, :] + circ[None, :, :]).reshape(-1, 2)
    hull = ConvexHull(ext)
    v2 = proj(verts)
    inside = np.all(v2 @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)
    return inside, (c, e1, e2)


def place_dense(verts, adj, orig_pos, region_pts, r_band, d_min, margin=5.0, n_want=None):
    import numpy as np
    from scipy.spatial import cKDTree
    inside, _ = band_hull_mask(verts, region_pts, margin)
    region_ids = cKDTree(verts).query(region_pts)[1]
    dreg = geodesic(adj, region_ids, maxdist=r_band + 2.0).min(axis=0)
    cand = np.flatnonzero(inside & (dreg <= r_band))
    tree_orig = cKDTree(orig_pos)
    d_orig, _ = tree_orig.query(verts[cand])
    cand = cand[d_orig >= d_min]
    cand_pts = verts[cand]
    if len(cand) == 0:
        return cand, np.zeros((0, 3), dtype=np.float64), np.zeros((0,))
    selected, sel_pts = [], []
    cur = tree_orig.query(cand_pts)[0]
    while True:
        j = int(np.argmax(cur))
        if cur[j] < d_min - 1e-9:
            break
        if n_want is not None and len(selected) >= n_want:
            break
        selected.append(int(cand[j]))
        sel_pts.append(cand_pts[j])
        dn = np.linalg.norm(cand_pts - cand_pts[j][None, :], axis=1)
        cur = np.minimum(cur, dn)
    return cand, np.asarray(sel_pts, dtype=np.float64), cur


def _pmin(pts):
    import numpy as np
    if len(pts) < 2:
        return float("inf")
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return float(D[np.triu_indices(len(pts), 1)].min())


def auto_control_ids(pos, hotspot_ids, n=None, exclude=()):
    """Mirror original hotspot electrodes to the contralateral side via nearest original."""
    import numpy as np
    n = n or len(hotspot_ids)
    used = set(int(x) for x in hotspot_ids) | set(int(x) for x in exclude)
    out = []
    for e in hotspot_ids:
        mirror = np.array([-pos[e, 0], pos[e, 1], pos[e, 2]], dtype=float)
        cand = [j for j in range(len(pos)) if j not in used]
        if not cand:
            break
        d = [float(np.linalg.norm(pos[j] - mirror)) for j in cand]
        j = cand[int(np.argmin(d))]
        out.append(int(j))
        used.add(int(j))
    hotspot_centroid = np.mean(pos[list(hotspot_ids)], axis=0)
    while len(out) < n:
        cand = [j for j in range(len(pos)) if j not in used]
        if not cand:
            break
        d = [float(np.linalg.norm(pos[j] - hotspot_centroid)) for j in cand]
        j = cand[int(np.argmax(d))]
        out.append(int(j))
        used.add(int(j))
    return sorted(out[:n])


def place_control(verts, adj, forbidden, target_pts, control_pts, r_band, d_min, margin0=5.0):
    import numpy as np
    from scipy.spatial import cKDTree
    tree = cKDTree(verts)
    if len(target_pts) == 0:
        return np.zeros((0, 3)), margin0, "empty", float(r_band)
    mp = np.asarray([verts[tree.query(np.array([-p[0], p[1], p[2]]))[1]] for p in target_pts]).reshape(-1, 3)
    ok = (len(mp) == len(target_pts)
          and float(np.atleast_1d(cKDTree(forbidden).query(mp)[0]).min()) >= d_min - 1e-6
          and _pmin(mp) >= d_min - 1e-6)
    if ok:
        return mp, margin0, "mirror", float(r_band)
    cm = float(margin0)
    cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, r_band, d_min,
                               margin=cm, n_want=len(target_pts))
    while len(pts) < len(target_pts) and cm < margin0 + 25:
        cm += 1.0
        cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, r_band, d_min,
                                   margin=cm, n_want=len(target_pts))
    c_rband = float(r_band)
    mode = "regenerated"
    if len(pts) < len(target_pts):
        # Edge-case fallback (near-midline targets where target/control bands overlap):
        # expand ONLY the control metadata search band by 1 mm steps until counts match
        # (control dense never enters the experimental pool).
        mode = "regenerated_expanded_band"
        while len(pts) < len(target_pts) and c_rband < r_band + 30.0:
            c_rband += 1.0
            cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, c_rband, d_min,
                                       margin=cm, n_want=len(target_pts))
    if len(pts) < len(target_pts):
        # Metadata-only robustness fallback for crowded v4 control pools (Q=12/target):
        # continue expanding control margin/r_band beyond the standard limits until
        # equal control count is reached. Control electrodes never enter any zone pool.
        cm2 = float(cm)
        rb2 = float(c_rband)
        while len(pts) < len(target_pts) and cm2 < margin0 + 60.0:
            rb2 = max(rb2, float(r_band) + 30.0)
            cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, rb2, d_min,
                                       margin=cm2, n_want=len(target_pts))
            while len(pts) < len(target_pts) and rb2 < r_band + 120.0:
                rb2 += 5.0
                cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, rb2, d_min,
                                           margin=cm2, n_want=len(target_pts))
            if len(pts) >= len(target_pts):
                break
            cm2 += 5.0
            cand, pts, _ = place_dense(verts, adj, forbidden, control_pts, rb2, d_min,
                                       margin=cm2, n_want=len(target_pts))
        cm = min(cm2, margin0 + 60.0)
        c_rband = float(rb2)
    return pts, cm, mode, c_rband


# --------------------------------------------------------------------------
# v4 validation / quota allocation
# --------------------------------------------------------------------------

def validate_dense_v4_config(cfg: dict, path: str = "<dense config>") -> None:
    if not isinstance(cfg, dict) or cfg.get("schema") != DENSE_SCHEMA:
        schema = cfg.get("schema") if isinstance(cfg, dict) else type(cfg).__name__
        raise ValueError(
            f"legacy/unsupported dense config schema {schema!r} at {path}: {MIGRATION_HINT}")


def validate_zones_subject_v4(doc: dict, path: str = "<zones subject>") -> None:
    if not isinstance(doc, dict) or doc.get("schema") != ZONES_SUBJECT_SCHEMA:
        schema = doc.get("schema") if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(
            f"legacy/unsupported zones subject schema {schema!r} at {path}: {MIGRATION_HINT}")


def allocate_zone_quotas(masses, total: int = DENSE_TOTAL_PER_TARGET_DEFAULT,
                         min_q: int = MIN_QUOTA_DEFAULT) -> tuple[list[int], dict]:
    """Allocate per-zone dense quota deterministically.

    Constrained largest-remainder: start from an effective quota floor
    ``min(min_q, total // K)`` (min_q=4 is impossible for deep K=4 with
    total=12, so the effective floor becomes 3 and is recorded), then assign
    remaining slots one by one to the zone with largest deficit
    (total * mass_k - current quota_k), ties by larger mass then smaller index.
    """
    k = len(masses)
    if k <= 0:
        raise ValueError("masses must be non-empty")
    ms = [float(x) for x in masses]
    if any((not math.isfinite(m)) or m < 0 for m in ms):
        raise ValueError(f"invalid zone masses: {masses!r}")
    s = float(sum(ms))
    if s <= 0:
        ms = [1.0 / k] * k
    else:
        ms = [m / s for m in ms]
    total = int(total)
    if total < k:
        raise ValueError(f"dense_total_per_target={total} is smaller than n_zones={k}")
    min_req = max(0, int(min_q))
    min_eff = min(min_req, total // k)
    quotas = [min_eff] * k
    remaining = total - min_eff * k
    ideals = [total * m for m in ms]
    while remaining > 0:
        best = max(range(k), key=lambda i: (ideals[i] - quotas[i], ms[i], -i))
        quotas[best] += 1
        remaining -= 1
    if sum(quotas) != total:
        raise RuntimeError("quota allocation sum mismatch")
    info = {
        "quota_policy": "constrained_largest_remainder",
        "budget_total": total,
        "min_q_requested": min_req,
        "min_q_effective": min_eff,
        "min_q_constraint_binding": bool(min_req > total // k),
        "min_q_note": (f"min_q={min_req} per zone is impossible with Q_total={total} and K={k}; "
                       f"effective floor capped at floor({total}/{k})={total // k}"
                       if min_req > total // k else "requested min_q honored"),
        "zone_masses_normalized": [round(float(m), 8) for m in ms],
        "ideal_quotas": [round(float(x), 6) for x in ideals],
        "quotas": [int(x) for x in quotas],
    }
    return quotas, info


def _parse_allowed_codes(entry: dict, n_zones: int) -> list[tuple[int, ...]]:
    codes = entry.get("allowed_zone_patterns", []) or []
    out = []
    for code in codes:
        s = str(code).strip()
        if len(s) != n_zones or any(c < "0" or c > "9" for c in s):
            raise ValueError(f"invalid allowed_zone_pattern {code!r} for n_zones={n_zones}")
        vals = tuple(int(c) for c in s)
        if sum(vals) != 4:
            raise ValueError(f"allowed_zone_pattern {code!r} does not sum to 4")
        out.append(vals)
    if not out:
        raise ValueError("empty allowed_zone_patterns")
    return out


def _place_zone_target(verts, adj, forbidden, region_pts, quota, r_band, d_min, margin):
    """Place up to quota target dense points for one zone with staged expansion."""
    pts = None
    m = float(margin)
    cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, r_band, d_min,
                               margin=m, n_want=quota)
    while len(pts) < quota and m < margin + 15.0:
        m = min(m + 2.0, margin + 15.0)
        cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, r_band, d_min,
                                   margin=m, n_want=quota)
    rb = float(r_band)
    band_exp = 0.0
    if len(pts) < quota:
        while len(pts) < quota and rb < r_band + 15.0:
            rb += 1.0
            band_exp = rb - float(r_band)
            cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, rb, d_min,
                                       margin=m, n_want=quota)
    return pts, m, rb, band_exp


# --------------------------------------------------------------------------
# Shallow revision (v4.1-shallow): compact hotspots + background 0.3 branch
# --------------------------------------------------------------------------
SHALLOW_REVISION_SCHEMA = "ti_planner.shallow_hotspot.v1"
SHALLOW_SAMPLING_POLICY = "shallow_hotspot_bg_0.3"
SHALLOW_BACKGROUND_WEIGHT = 0.3
SHALLOW_SECONDARY_DENSE_MAX = 2
SHALLOW_SECONDARY_DENSE_MIN = 1
SHALLOW_MAIN_DENSE_MIN = 3


def derive_shallow_hotspots(target: str, zones_def: list[dict],
                            top5_slot_freq: dict) -> dict:
    """Compact shallow hotspots = existing v4 zone partition ∩ prior support (freq>0).

    main_hotspot = zone0 original eids with prior top-5% frequency > 0
    secondary_hotspot = zone1 original eids with frequency > 0
    background = all remaining original electrodes (zero prior support; excluded
    from main/secondary hotspots but still selectable via the 0.3 secondary-slot branch).
    """
    if not isinstance(top5_slot_freq, dict) or len(top5_slot_freq) == 0:
        raise ValueError(
            f"target {target}: shallow revision requires zones_v4_subject top5_slot_freq")
    freq = {}
    for k, v in top5_slot_freq.items():
        try:
            e = int(k)
        except Exception:
            raise ValueError(f"target {target}: invalid top5_slot_freq key {k!r}")
        freq[e] = int(v)
    missing = sorted(set(range(75)) - set(freq))
    if missing:
        raise ValueError(
            f"target {target}: top5_slot_freq missing original eids {missing[:8]}"
            f"{' ...' if len(missing) > 8 else ''}")
    z0 = [int(e) for e in zones_def[0].get("original_eids", [])]
    z1 = [int(e) for e in zones_def[1].get("original_eids", [])]
    all_orig = set(range(75))
    if set(z0) | set(z1) != all_orig or (set(z0) & set(z1)):
        raise ValueError(
            f"target {target}: shallow zones must partition original eids 0..74 exactly")
    support = {e for e in all_orig if freq.get(e, 0) > 0}
    main_hot = sorted(e for e in z0 if e in support)
    sec_hot = sorted(e for e in z1 if e in support)
    if not main_hot:
        raise ValueError(f"target {target}: empty main_hotspot (no prior-support electrodes in main zone)")
    if not sec_hot:
        raise ValueError(f"target {target}: empty secondary_hotspot (no prior-support electrodes in secondary zone)")
    background = sorted(all_orig - set(main_hot) - set(sec_hot))
    # every prior-support electrode must belong to exactly one compact hotspot
    if set(main_hot) | set(sec_hot) != support:
        raise RuntimeError(f"target {target}: hotspot support partition failed")
    return {
        "freq": freq,
        "support_eids": sorted(support),
        "main_hotspot_eids": main_hot,
        "secondary_hotspot_eids": sec_hot,
        "background_eids": background,
    }


def _select_shallow_anchors(zone: dict, hotspot_eids: list[int], freq: dict,
                            n_anchor: int) -> list[int]:
    hs = set(int(e) for e in hotspot_eids)
    want = max(1, min(int(n_anchor), len(hs)))
    anchors = [int(e) for e in zone.get("anchor_eids", []) if int(e) in hs]
    if len(anchors) < want:
        for e in sorted(hs, key=lambda x: (-freq.get(int(x), 0), int(x))):
            if len(anchors) >= want:
                break
            if e not in anchors:
                anchors.append(e)
    return anchors[:want]


def _place_v3_adaptive(verts, adj, forbidden, region_pts, r_band, d_min, margin,
                       min_points=SHALLOW_MAIN_DENSE_MIN):
    """V3-style adaptive count: place all non-overlapping points that fit the
    anchor-hull band (no fixed quota). If fewer than min_points fit, expand
    margin (+2mm up to +15mm) and then r_band (+1mm up to +15mm) progressively
    (same staged expansion rules as v3/v4 fallback) until min_points fit or the
    limits are exhausted; returned count may exceed min_points."""
    m = float(margin)
    rb = float(r_band)
    bexp = 0.0
    cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, rb, d_min,
                               margin=m, n_want=None)
    if len(pts) == 0:
        while len(pts) == 0 and m < margin + 15.0:
            m = min(m + 2.0, margin + 15.0)
            cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, rb, d_min,
                                       margin=m, n_want=None)
    while len(pts) < int(min_points) and m < margin + 15.0:
        m = min(m + 2.0, margin + 15.0)
        cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, rb, d_min,
                                   margin=m, n_want=None)
    while len(pts) < int(min_points) and rb < r_band + 15.0:
        rb += 1.0
        bexp = rb - float(r_band)
        cand, pts, _ = place_dense(verts, adj, forbidden, region_pts, rb, d_min,
                                   margin=m, n_want=None)
    if len(pts) == 0:
        raise RuntimeError("no dense target point fits even after margin/r_band expansion")
    return pts, m, rb, bexp


# --------------------------------------------------------------------------
# Main v4 dense generation
# --------------------------------------------------------------------------

def generate_dense_v4_for_subject(
    sid: str,
    zones_subject: dict,
    patterns_v4: dict,
    features_path: str,
    skin_path: str,
    out_dir: str,
    target_order: list[str] | None = None,
    dense_total_per_target: int = DENSE_TOTAL_PER_TARGET_DEFAULT,
    min_q: int = MIN_QUOTA_DEFAULT,
    n_anchor: int = N_ANCHOR_DEFAULT,
    d_min: float = 15.0,
    r_band: float = 30.0,
    margin: float = 5.0,
) -> dict:
    import numpy as np
    validate_zones_subject_v4(zones_subject)
    if not isinstance(patterns_v4, dict) or patterns_v4.get("schema") != "ti_planner.patterns.v4":
        raise ValueError(
            f"unsupported patterns schema {patterns_v4.get('schema') if isinstance(patterns_v4, dict) else None!r}: "
            f"{MIGRATION_HINT}")
    os.makedirs(out_dir, exist_ok=True)
    feat = np.load(features_path, allow_pickle=True)
    names = [str(x) for x in feat["electrode_names"]]
    pos = feat["electrode_pos"].astype(np.float64)
    if len(pos) < 75:
        raise ValueError(f"features.npz has {len(pos)} electrodes (<75)")
    verts, faces = load_stl(skin_path)
    adj = vertex_adjacency(verts, faces)

    ztargets = zones_subject.get("targets", {})
    if not ztargets:
        raise ValueError("zones_v4_subject JSON has no targets")
    if not target_order:
        target_order = list(zones_subject.get("target_order", []))
        for t in ztargets:
            if t not in target_order:
                target_order.append(t)
    missing = [t for t in target_order if t not in ztargets]
    if missing:
        raise ValueError(f"targets missing from zones_v4_subject: {missing}")
    pat_targets = patterns_v4.get("targets", {})

    # Build original electrode zone assignments for every target in target_order
    zone_assignments: dict[str, dict[int, int]] = {}
    target_zone_defs: dict[str, list[dict]] = {}
    for target in target_order:
        tz = ztargets[target]
        zone_order = list(tz.get("zone_order", []))
        zones = sorted(tz.get("zones", []), key=lambda z: int(z.get("zone_idx", 0)))
        if len(zones) != len(zone_order) or not zones:
            raise ValueError(f"target {target}: invalid zones/zone_order in zones_v4_subject")
        assign: dict[int, int] = {}
        for z in zones:
            zi = int(z["zone_idx"])
            if z.get("zone_name") != zone_order[zi]:
                raise ValueError(f"target {target}: zone_name mismatch at zone_idx {zi}")
            for e in z.get("original_eids", []):
                e = int(e)
                if e in assign:
                    raise ValueError(f"target {target}: original eid {e} assigned to two zones")
                assign[e] = zi
        if sorted(assign) != list(range(75)):
            raise ValueError(f"target {target}: original zone mapping must cover eids 0..74 exactly")
        zone_assignments[target] = assign
        target_zone_defs[target] = zones

    electrodes = []
    for i in range(75):
        electrodes.append(dict(
            eid=i, name=names[i], region="original", target="",
            zone_assignments={t: int(zone_assignments[t][i]) for t in target_order},
            is_dense=0, hotspot=0, control=0,
            x=round(float(pos[i, 0]), 4), y=round(float(pos[i, 1]), 4),
            z=round(float(pos[i, 2]), 4)))
    placed_all: list[list[float]] = []
    nid = 75

    # ------------------------------------------------------------------
    # Phase A: prepare targets/zones and place ALL target dense points in
    # target_order -> zone_idx order (later points avoid all placed points)
    # ------------------------------------------------------------------
    prepared_by_target: dict[str, dict] = {}
    for target in target_order:
        tz = ztargets[target]
        zone_scope = str(tz.get("zone_scope", ""))
        zone_order = list(tz.get("zone_order", []))
        zones_def = target_zone_defs[target]
        n_zones = len(zones_def)
        key = f"{sid}|{target}"
        if key not in pat_targets:
            raise KeyError(f"case {key!r} not found in patterns_v4.json")
        pat_entry = pat_targets[key]
        if int(pat_entry.get("n_zones", 0)) != n_zones:
            raise ValueError(f"target {target}: patterns n_zones {pat_entry.get('n_zones')} != zones {n_zones}")
        if list(pat_entry.get("zone_order", [])) != zone_order:
            raise ValueError(f"target {target}: patterns zone_order {pat_entry.get('zone_order')} "
                             f"!= zones zone_order {zone_order}")
        allowed_counts = _parse_allowed_codes(pat_entry, n_zones)
        req_max = [max(c[k] for c in allowed_counts) for k in range(n_zones)]
        is_shallow = zone_scope.startswith("shallow_")
        shallow_info = None

        if is_shallow:
            if n_zones != 2:
                raise ValueError(f"target {target}: shallow revision requires 2 zones, got {n_zones}")
            bad_codes = [zone_pattern_code(c) for c in allowed_counts
                         if zone_pattern_code(c) not in ("31", "22", "40")]
            if bad_codes:
                raise ValueError(
                    f"target {target}: shallow revision allows only patterns 31/22/40, got {bad_codes}")
            shallow_info = derive_shallow_hotspots(
                target, zones_def, tz.get("top5_slot_freq"))
            freq = shallow_info["freq"]
            main_hot = shallow_info["main_hotspot_eids"]
            sec_hot = shallow_info["secondary_hotspot_eids"]
            background = shallow_info["background_eids"]
            orig_pool_by_zone = {0: main_hot,
                                 1: sorted(list(sec_hot) + list(background))}
            hot_orig_by_zone = {0: main_hot, 1: sec_hot}
            bg_by_zone = {0: [], 1: background}
            masses = tz.get("zone_masses_subject")
            mass_src = tz.get("mass_source", "subject_top5_slot_freq")
            if not masses or len(masses) != n_zones:
                masses = tz.get("zone_masses_template") or [1.0 / n_zones] * n_zones
                mass_src = "target_template_fallback"
            msum = float(sum(float(x) for x in masses)) or 1.0
            masses_norm = [float(x) / msum for x in masses]
            quota_info = {
                "quota_policy": "shallow_v3_adaptive_hotspot",
                "budget_total": None,
                "main_quota_mode": "v3_adaptive_no_cap",
                "secondary_quota_mode": "v3_geometry_min1_max2",
                "secondary_quota_min": int(SHALLOW_SECONDARY_DENSE_MIN),
                "secondary_quota_max": int(SHALLOW_SECONDARY_DENSE_MAX),
                "min_q_requested": None,
                "quota_notes": ("shallow revision: main hotspot uses v3-style adaptive point count; "
                                "secondary hotspot uses v3 geometry capped at 2 points, minimum 1"),
                "zone_masses_normalized": [round(float(m), 8) for m in masses_norm],
                "support_n": len(shallow_info["support_eids"]),
                "main_hotspot_n": len(main_hot),
                "secondary_hotspot_n": len(sec_hot),
                "background_n": len(background),
                "sampling_policy": SHALLOW_SAMPLING_POLICY,
                "p_background_secondary": float(SHALLOW_BACKGROUND_WEIGHT),
            }
        else:
            masses = tz.get("zone_masses_subject")
            mass_src = tz.get("mass_source", "subject_top5_slot_freq")
            if not masses or len(masses) != n_zones or sum(float(x) for x in masses) <= 0:
                masses = tz.get("zone_masses_template") or [1.0 / n_zones] * n_zones
                mass_src = "target_template_fallback"
            quotas, quota_info = allocate_zone_quotas(masses, dense_total_per_target, min_q)
            orig_pool_by_zone = None
            hot_orig_by_zone = None
            bg_by_zone = None

        prepared = []
        for z in zones_def:
            zi = int(z["zone_idx"])
            if is_shallow:
                orig = sorted(int(e) for e in orig_pool_by_zone[zi])
                hot_orig = sorted(int(e) for e in hot_orig_by_zone[zi])
                bg = sorted(int(e) for e in bg_by_zone[zi])
                anchors = _select_shallow_anchors(z, hot_orig, freq, n_anchor)
                ctrl_anchor_ids = auto_control_ids(pos, anchors, n=len(anchors))
                prepared.append({
                    "zone": z, "zi": zi,
                    "zone_name": str(z.get("zone_name", zone_order[zi])),
                    "orig": orig, "hot_orig": hot_orig, "background": bg,
                    "anchors": anchors, "ctrl_anchor_ids": ctrl_anchor_ids,
                    "quota": (None if zi == 0 else int(SHALLOW_SECONDARY_DENSE_MAX)),
                    "quota_min": (None if zi == 0 else int(SHALLOW_SECONDARY_DENSE_MIN)),
                    "quota_max": (None if zi == 0 else int(SHALLOW_SECONDARY_DENSE_MAX)),
                    "quota_mode": ("v3_adaptive" if zi == 0 else "cap2_min1"),
                    "req_max": int(req_max[zi]), "shallow": True,
                })
            else:
                orig = sorted(int(e) for e in z.get("original_eids", []))
                anchors = [int(e) for e in z.get("anchor_eids", []) if int(e) in set(orig)]
                if not anchors:
                    anchors = orig[:max(1, min(int(n_anchor), len(orig)))]
                anchors = anchors[:max(1, min(int(n_anchor), len(orig)))]
                if not anchors:
                    raise ValueError(f"target {target} zone {zi}: no anchor electrodes")
                ctrl_anchor_ids = auto_control_ids(pos, anchors, n=len(anchors))
                prepared.append({
                    "zone": z, "zi": zi,
                    "zone_name": str(z.get("zone_name", zone_order[zi])),
                    "orig": orig, "anchors": anchors, "ctrl_anchor_ids": ctrl_anchor_ids,
                    "quota": int(quotas[zi]), "req_max": int(req_max[zi]), "shallow": False,
                })

        for item in prepared:
            zi = item["zi"]
            forbidden = np.vstack([pos, np.array(placed_all)]) if placed_all else pos
            region_pts = pos[item["anchors"]]
            if item.get("shallow"):
                if zi == 0:
                    # main hotspot: v3-style adaptive count (no fixed quota)
                    pts, m_used, rb_used, bexp = _place_v3_adaptive(
                        verts, adj, forbidden, region_pts, r_band, d_min, margin)
                    shortfall = 0
                    shortfall_reason = None
                    quota_met = True
                    below_max = 0
                else:
                    # secondary hotspot: v3 geometry, min 1 / max 2 target dense points
                    pts, m_used, rb_used, bexp = _place_zone_target(
                        verts, adj, forbidden, region_pts,
                        int(SHALLOW_SECONDARY_DENSE_MAX), r_band, d_min, margin)
                    shortfall = max(0, int(SHALLOW_SECONDARY_DENSE_MIN) - len(pts))
                    quota_met = bool(shortfall == 0)
                    shortfall_reason = (
                        None if quota_met else
                        f"only {len(pts)} dense target points fit after margin expansion "
                        f"(max +15mm -> {m_used:.1f}mm) and r_band expansion "
                        f"(max +15mm -> {rb_used:.1f}mm); required min=1, max=2")
                    below_max = max(0, int(SHALLOW_SECONDARY_DENSE_MAX) - len(pts))
                    if not quota_met:
                        print(f"[dense] WARNING {sid} {target} zone {zi}: secondary hotspot "
                              f"shortfall {len(pts)}/{SHALLOW_SECONDARY_DENSE_MIN} ({shortfall_reason})",
                              flush=True)
                item.update({
                    "n_placed": int(len(pts)), "quota_shortfall": int(shortfall),
                    "quota_met": bool(quota_met), "shortfall_reason": shortfall_reason,
                    "quota_shortfall_vs_max": int(below_max),
                    "target_pts": pts, "margin_mm": float(m_used),
                    "r_band_mm": float(rb_used), "band_expansion_mm": float(bexp),
                    "dt_ids": [],
                })
            else:
                pts, m_used, rb_used, bexp = _place_zone_target(
                    verts, adj, forbidden, region_pts, item["quota"], r_band, d_min, margin)
                if len(pts) < item["quota"]:
                    # Spec allows recording a quota shortfall with reason when the
                    # geometry cannot fit quota points even after max allowed
                    # expansion (+15mm margin, +15mm r_band); keep placement valid.
                    shortfall = int(item["quota"] - len(pts))
                    shortfall_reason = (
                        f"only {len(pts)}/{item['quota']} dense target points fit after "
                        f"margin expansion (max +15mm -> {m_used:.1f}mm) and r_band expansion "
                        f"(max +15mm -> {rb_used:.1f}mm) while keeping d_min={d_min}mm from all "
                        f"original+already placed dense electrodes")
                    print(f"[dense] WARNING {sid} {target} zone {zi}: quota shortfall "
                          f"{len(pts)}/{item['quota']} ({shortfall_reason})", flush=True)
                else:
                    shortfall = 0
                    shortfall_reason = None
                item.update({
                    "n_placed": int(len(pts)), "quota_shortfall": int(shortfall),
                    "quota_met": bool(shortfall == 0), "shortfall_reason": shortfall_reason,
                    "target_pts": pts, "margin_mm": float(m_used),
                    "r_band_mm": float(rb_used), "band_expansion_mm": float(bexp),
                    "dt_ids": [],
                })
            for p in pts:
                eid = nid
                nid += 1
                electrodes.append(dict(
                    eid=eid, name=f"D{eid}", region="target_dense", target=target,
                    zone_scope=zone_scope, zone_idx=zi, zone_name=item["zone_name"],
                    anchor_eids=list(item["anchors"]),
                    is_dense=1, hotspot=1, control=0, in_zone_pool=1,
                    x=round(float(p[0]), 4), y=round(float(p[1]), 4), z=round(float(p[2]), 4)))
                item["dt_ids"].append(eid)
                placed_all.append([float(p[0]), float(p[1]), float(p[2])])
        prepared_by_target[target] = {
            "zone_scope": zone_scope, "zone_order": zone_order, "n_zones": n_zones,
            "pat_entry": pat_entry, "masses": masses, "mass_src": mass_src,
            "quota_info": quota_info, "prepared": prepared,
            "is_shallow": is_shallow, "shallow_info": shallow_info,
        }

    # ------------------------------------------------------------------
    # Phase B: per-zone control dense (mirror / regenerated fallback)
    # ------------------------------------------------------------------
    for target in target_order:
        pinfo = prepared_by_target[target]
        for item in pinfo["prepared"]:
            zi = item["zi"]
            p_t = item["target_pts"]
            forbidden2 = np.vstack([pos, np.array(placed_all)]) if placed_all else pos
            c_pts = pos[item["ctrl_anchor_ids"]]
            p_c, c_margin, c_mode, c_rband = place_control(
                verts, adj, forbidden2, p_t, c_pts, r_band, d_min, margin0=float(margin))
            if len(p_c) != len(p_t):
                raise RuntimeError(
                    f"{sid} {target} zone {zi}: control count {len(p_c)} != target count {len(p_t)}")
            item["dc_ids"] = []
            for p in p_c:
                eid = nid
                nid += 1
                electrodes.append(dict(
                    eid=eid, name=f"D{eid}", region="control_dense", target=target,
                    zone_scope=pinfo["zone_scope"], zone_idx=zi,
                    zone_name=item["zone_name"], anchor_eids=list(item["anchors"]),
                    is_dense=1, hotspot=0, control=1, in_zone_pool=0,
                    x=round(float(p[0]), 4), y=round(float(p[1]), 4), z=round(float(p[2]), 4)))
                item["dc_ids"].append(eid)
                placed_all.append([float(p[0]), float(p[1]), float(p[2])])
            item["ctrl_info"] = {
                "control_mode": c_mode,
                "control_hull_margin_mm": float(c_margin),
                "control_r_band_mm": float(c_rband),
                "control_band_expansion_mm": float(c_rband - r_band),
                "control_anchor_ids": [int(x) for x in item["ctrl_anchor_ids"]],
                "control_anchor_names": [names[int(x)] for x in item["ctrl_anchor_ids"]],
            }

    # ------------------------------------------------------------------
    # Phase C: assemble configs and run assertions
    # ------------------------------------------------------------------
    targets_cfg = {}
    for target in target_order:
        pinfo = prepared_by_target[target]
        pat_entry = pinfo["pat_entry"]
        masses = pinfo["masses"]
        mass_src = pinfo["mass_src"]
        zone_scope = pinfo["zone_scope"]
        zone_order = pinfo["zone_order"]
        n_zones = pinfo["n_zones"]
        quota_info = dict(pinfo["quota_info"])
        is_shallow_target = bool(pinfo.get("is_shallow"))
        zones_cfg = []
        dt_all, dc_all = [], []
        for item in pinfo["prepared"]:
            zi = item["zi"]
            orig = item["orig"]
            dt_ids = item["dt_ids"]
            dc_ids = item["dc_ids"]
            pool_eids = [int(e) for e in orig] + [int(e) for e in dt_ids]
            capacity = len(pool_eids)
            cap_ok = bool(capacity >= item["req_max"])
            if not cap_ok:
                raise RuntimeError(
                    f"{sid} {target} zone {zi}: capacity {capacity} < req_max_count {item['req_max']}")
            if sorted(pool_eids) != sorted(set(pool_eids)):
                raise RuntimeError(f"{sid} {target} zone {zi}: duplicate eids in zone pool")
            dt_all.extend(dt_ids)
            dc_all.extend(dc_ids)
            zone_cfg = {
                "zone_idx": int(zi),
                "zone_name": item["zone_name"],
                "original_eids": [int(e) for e in orig],
                "anchor_eids": [int(e) for e in item["anchors"]],
                "anchor_names": [names[int(e)] for e in item["anchors"]],
                "dense_target_ids": [int(e) for e in dt_ids],
                "dense_control_ids": [int(e) for e in dc_ids],
                "zone_pool_eids": sorted(pool_eids),
                "quota": (None if item["quota"] is None else int(item["quota"])),
                "n_dense_target_placed": int(item["n_placed"]),
                "quota_met": bool(item["quota_met"]),
                "quota_shortfall": int(item["quota_shortfall"]),
                "shortfall_reason": item["shortfall_reason"],
                "req_max_count": int(item["req_max"]),
                "mass_share": round(float(masses[zi]), 8),
                "mass_source": mass_src,
                "margin_mm": round(float(item["margin_mm"]), 4),
                "r_band_mm": round(float(item["r_band_mm"]), 4),
                "band_expansion_mm": round(float(item["band_expansion_mm"]), 4),
                "capacity": int(capacity),
                "capacity_ok": cap_ok,
                **item["ctrl_info"],
            }
            if is_shallow_target:
                zone_cfg.update({
                    "hotspot_original_eids": [int(e) for e in item["hot_orig"]],
                    "background_eids": [int(e) for e in item["background"]],
                    "quota_mode": item.get("quota_mode"),
                    "quota_min": item.get("quota_min"),
                    "quota_max": item.get("quota_max"),
                    "quota_shortfall_vs_max": int(item.get("quota_shortfall_vs_max", 0)),
                    "hotspot_role": ("main_hotspot" if zi == 0 else "secondary_hotspot"),
                })
            zones_cfg.append(zone_cfg)

        union = []
        for zc in zones_cfg:
            union.extend(zc["zone_pool_eids"])
        expected_pool = list(range(75)) + [int(e) for e in dt_all]
        if len(union) != len(set(union)):
            raise RuntimeError(f"{sid} {target}: zone pools overlap")
        if sorted(union) != sorted(expected_pool):
            raise RuntimeError(f"{sid} {target}: zone pools do not cover pool_eids exactly")
        if len(dc_all) != len(dt_all):
            raise RuntimeError(f"{sid} {target}: control count {len(dc_all)} != target count {len(dt_all)}")
        ctrl_modes = [z["control_mode"] for z in zones_cfg]
        if all(m == "mirror" for m in ctrl_modes):
            ctrl_mode_all = "per_zone_mirror"
        elif any(m == "regenerated_expanded_band" for m in ctrl_modes):
            ctrl_mode_all = "per_zone_regenerated_expanded_band"
        else:
            ctrl_mode_all = "per_zone_regenerated"
        shortfall_zones = [z["zone_idx"] for z in zones_cfg if not z["quota_met"]]
        if is_shallow_target:
            quota_info["quotas"] = [z["quota"] for z in zones_cfg]
            quota_info["placed_by_zone"] = [z["n_dense_target_placed"] for z in zones_cfg]
            quota_info["quota_total_requested"] = None
            quota_info["quota_total_placed"] = int(len(dt_all))
            quota_info["n_quota_shortfall_zones"] = int(len(shortfall_zones))
            quota_info["quota_shortfall_zones"] = shortfall_zones
            quota_info["target_quota_met"] = bool(len(shortfall_zones) == 0)
            quota_info["secondary_below_max_zones"] = [
                z["zone_idx"] for z in zones_cfg if z.get("quota_shortfall_vs_max", 0) > 0
            ]
        else:
            quota_info["quota_total_requested"] = int(dense_total_per_target)
            quota_info["quota_total_placed"] = int(len(dt_all))
            quota_info["n_quota_shortfall_zones"] = int(len(shortfall_zones))
            quota_info["quota_shortfall_zones"] = shortfall_zones
            quota_info["target_quota_met"] = bool(len(shortfall_zones) == 0)
        if is_shallow_target:
            sh_info = pinfo.get("shallow_info") or {}
            target_cfg = {
                "zone_scope": zone_scope,
                "zone_order": zone_order,
                "n_zones": n_zones,
                "zones": zones_cfg,
                "dense_target_ids": dt_all,
                "dense_control_ids": dc_all,
                "n_dense_target": len(dt_all),
                "n_dense_control": len(dc_all),
                "dense_budget_mode": "v3_adaptive_hotspot",
                "dense_total_per_target": None,
                "sampling_policy": SHALLOW_SAMPLING_POLICY,
                "p_background_secondary": float(SHALLOW_BACKGROUND_WEIGHT),
                "shallow_hotspot": {
                    "schema": SHALLOW_REVISION_SCHEMA,
                    "support_eids": [int(e) for e in sh_info.get("support_eids", [])],
                    "main_hotspot_eids": [int(e) for e in sh_info.get("main_hotspot_eids", [])],
                    "secondary_hotspot_eids": [int(e) for e in sh_info.get("secondary_hotspot_eids", [])],
                    "background_eids": [int(e) for e in sh_info.get("background_eids", [])],
                    "sampling_policy": SHALLOW_SAMPLING_POLICY,
                    "p_background_secondary": float(SHALLOW_BACKGROUND_WEIGHT),
                },
                "quota_info": quota_info,
                "req_max_count_by_zone": [int(z["req_max_count"]) for z in zones_cfg],
                "capacity_check": {
                    "zone_capacities": [int(z["capacity"]) for z in zones_cfg],
                    "req_max_count": [int(z["req_max_count"]) for z in zones_cfg],
                    "all_ok": all(z["capacity_ok"] for z in zones_cfg),
                    "allowed_zone_patterns": list(pat_entry.get("allowed_zone_patterns", [])),
                },
                "target_hull_margin_mm": float(max(z["margin_mm"] for z in zones_cfg)),
                "control_hull_margin_mm": float(max(z["control_hull_margin_mm"] for z in zones_cfg)),
                "control_mode": ctrl_mode_all,
                "control_modes_by_zone": [z["control_mode"] for z in zones_cfg],
                "control_r_band_mm": float(max(z["control_r_band_mm"] for z in zones_cfg)),
                "control_band_expansion_mm": float(max(z["control_band_expansion_mm"] for z in zones_cfg)),
                "band_expansion_mm_max": float(max(z["band_expansion_mm"] for z in zones_cfg)),
            }
        else:
            target_cfg = {
                "zone_scope": zone_scope,
                "zone_order": zone_order,
                "n_zones": n_zones,
                "zones": zones_cfg,
                "dense_target_ids": dt_all,
                "dense_control_ids": dc_all,
                "n_dense_target": len(dt_all),
                "n_dense_control": len(dc_all),
                "dense_budget_mode": "q12_zone_mass",
                "dense_total_per_target": int(dense_total_per_target),
                "sampling_policy": "uniform_zone",
                "quota_info": quota_info,
                "req_max_count_by_zone": [int(z["req_max_count"]) for z in zones_cfg],
                "capacity_check": {
                    "zone_capacities": [int(z["capacity"]) for z in zones_cfg],
                    "req_max_count": [int(z["req_max_count"]) for z in zones_cfg],
                    "all_ok": all(z["capacity_ok"] for z in zones_cfg),
                    "allowed_zone_patterns": list(pat_entry.get("allowed_zone_patterns", [])),
                },
                "target_hull_margin_mm": float(max(z["margin_mm"] for z in zones_cfg)),
                "control_hull_margin_mm": float(max(z["control_hull_margin_mm"] for z in zones_cfg)),
                "control_mode": ctrl_mode_all,
                "control_modes_by_zone": [z["control_mode"] for z in zones_cfg],
                "control_r_band_mm": float(max(z["control_r_band_mm"] for z in zones_cfg)),
                "control_band_expansion_mm": float(max(z["control_band_expansion_mm"] for z in zones_cfg)),
                "band_expansion_mm_max": float(max(z["band_expansion_mm"] for z in zones_cfg)),
            }
        targets_cfg[target] = target_cfg

    P = np.array([[e["x"], e["y"], e["z"]] for e in electrodes])
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    np.fill_diagonal(D, np.inf)
    dmin = float(D.min())
    if dmin < d_min - 1e-4:
        raise RuntimeError(f"spacing check failed: min={dmin:.3f} < {d_min}")

    shallow_disjoint = True
    shallow_targets = []
    for t, tc in targets_cfg.items():
        if tc.get("sampling_policy") != SHALLOW_SAMPLING_POLICY:
            continue
        shallow_targets.append(t)
        z0, z1 = tc["zones"][0], tc["zones"][1]
        mh = set(int(e) for e in z0.get("hotspot_original_eids", []))
        sh = set(int(e) for e in z1.get("hotspot_original_eids", []))
        bg = set(int(e) for e in z0.get("background_eids", [])) | set(int(e) for e in z1.get("background_eids", []))
        ok = (bool(mh) and bool(sh) and not (mh & sh) and not (mh & bg) and not (sh & bg)
              and (mh | sh | bg) == set(range(75))
              and mh == set(int(e) for e in z0.get("original_eids", []))
              and (sh | bg) == set(int(e) for e in z1.get("original_eids", [])))
        shallow_disjoint = shallow_disjoint and ok
    if not shallow_disjoint:
        raise RuntimeError(f"{sid}: shallow hotspot/background partition assertion failed")
    shortfall_all = [
        f"{t}/zone{z['zone_idx']}:{z['n_dense_target_placed']}/{z['quota']}"
        for t, tc in targets_cfg.items() for z in tc["zones"] if not z["quota_met"]
    ]
    global_assertions = {
        "zone_pool_covers_and_disjoint_per_target": True,
        "all_dense_target_in_zone_pool": True,
        "global_min_center_dist_mm": round(dmin, 6),
        "global_min_center_dist_ok": bool(dmin >= d_min - 1e-4),
        "control_count_equals_target_per_target": True,
        "capacity_satisfies_all_allowed_patterns": True,
        "all_target_quotas_met": bool(len(shortfall_all) == 0),
        "quota_shortfall_zones": shortfall_all,
        "n_quota_shortfall_zones": int(len(shortfall_all)),
        "quota_shortfalls_recorded": True,
        "shallow_hotspot_partition_disjoint": bool(shallow_disjoint),
        "shallow_targets_revised": list(shallow_targets),
        "shallow_sampling_policy": (SHALLOW_SAMPLING_POLICY if shallow_targets else None),
        "p_background_secondary": float(SHALLOW_BACKGROUND_WEIGHT) if shallow_targets else None,
    }
    cfg = dict(
        sid=sid, schema=DENSE_SCHEMA,
        scope="all_targets" if len(target_order) > 1 else f"single_target:{target_order[0]}",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        target_order=target_order,
        zones_subject_schema=zones_subject.get("schema"),
        patterns_schema=patterns_v4.get("schema"),
        r_band_mm=float(r_band), d_min_mm=float(d_min),
        base_margin_mm=float(margin),
        dense_total_per_target=int(dense_total_per_target),
        dense_budget_mode="shallow_v3_adaptive_hotspot_plus_deep_q12",
        shallow_revision_schema=SHALLOW_REVISION_SCHEMA,
        p_background_secondary=float(SHALLOW_BACKGROUND_WEIGHT),
        min_q_requested=int(min_q),
        n_anchor=int(n_anchor),
        patch_geometry="plane ellipse 10x10 mm thickness 4 mm (same as original 75)",
        n_orig=75, n_dense_total=nid - 75, n_elec_total=nid,
        n_dense_target_total=int(sum(v["n_dense_target"] for v in targets_cfg.values())),
        n_dense_control_total=int(sum(v["n_dense_control"] for v in targets_cfg.values())),
        global_min_center_dist_mm=dmin,
        dense_ids=list(range(75, nid)),
        targets=targets_cfg,
        electrodes=electrodes,
        assertions=global_assertions,
    )
    cfg_path = os.path.join(out_dir, f"ALL_{sid}_dense_config.json")
    write_json(cfg_path, cfg)
    # post-dense second capacity verification (spec §5.1 step 6) recorded per target
    cap_check = {}
    for t, tc in targets_cfg.items():
        pats = tc["capacity_check"]["allowed_zone_patterns"]
        caps = [int(z["capacity"]) for z in tc["zones"]]
        req = [int(z["req_max_count"]) for z in tc["zones"]]
        ok = True
        details = []
        for code in pats:
            counts = [int(ch) for ch in str(code)]
            fits = len(counts) == len(caps) and sum(counts) == 4 and all(
                c <= cap for c, cap in zip(counts, caps))
            ok = ok and fits
            details.append({"code": str(code), "counts": counts, "fits_capacity": bool(fits)})
        cap_check[t] = {
            "zone_scope": tc["zone_scope"], "zone_order": tc["zone_order"],
            "zone_capacities_final": caps, "req_max_count": req,
            "allowed_zone_patterns": pats, "pattern_checks": details, "all_ok": bool(ok),
        }
        if not ok:
            raise RuntimeError(f"{sid} {target}: post-dense capacity check failed: {details}")
    write_json(os.path.join(out_dir, "patterns_v4_capacity_check.json"), {
        "schema": "ti_planner.patterns_capacity_check.v4",
        "sid": sid, "created": cfg["created"],
        "stage": "post_dense_final_zone_pool",
        "patterns_path": getattr(patterns_v4, "_path", None),
        "targets": cap_check,
        "all_ok": all(v["all_ok"] for v in cap_check.values()),
    })
    audit_path = os.path.join(out_dir, f"ALL_{sid}_dense_audit.json")
    write_json(audit_path, {
        "schema": "ti_planner.dense_audit.v4", "sid": sid, "created": cfg["created"],
        "dense_config": cfg_path,
        "targets": {t: {
            "zone_scope": tc["zone_scope"],
            "zone_order": tc["zone_order"],
            "dense_budget_mode": tc.get("dense_budget_mode"),
            "sampling_policy": tc.get("sampling_policy"),
            "p_background_secondary": tc.get("p_background_secondary"),
            "hotspot_original_counts": [len(z.get("hotspot_original_eids", [])) for z in tc["zones"]]
            if tc.get("sampling_policy") == SHALLOW_SAMPLING_POLICY else None,
            "background_eids_counts": [len(z.get("background_eids", [])) for z in tc["zones"]]
            if tc.get("sampling_policy") == SHALLOW_SAMPLING_POLICY else None,
            "quotas": [z["quota"] for z in tc["zones"]],
            "placed_by_zone": [z["n_dense_target_placed"] for z in tc["zones"]],
            "quota_shortfall_vs_max_by_zone": [z.get("quota_shortfall_vs_max", 0) for z in tc["zones"]],
            "n_dense_target_placed_by_zone": [z["n_dense_target_placed"] for z in tc["zones"]],
            "quota_met_by_zone": [z["quota_met"] for z in tc["zones"]],
            "quota_shortfall_by_zone": [z["quota_shortfall"] for z in tc["zones"]],
            "shortfall_reasons": [z["shortfall_reason"] for z in tc["zones"]],
            "req_max_count": tc["req_max_count_by_zone"],
            "mass_shares": [z["mass_share"] for z in tc["zones"]],
            "mass_source": [z["mass_source"] for z in tc["zones"]],
            "quota_info": tc["quota_info"],
            "capacity_check": tc["capacity_check"],
            "control_mode": tc["control_mode"],
            "control_modes_by_zone": tc["control_modes_by_zone"],
            "band_expansion_mm_max": tc["band_expansion_mm_max"],
        } for t, tc in targets_cfg.items()},
        "assertions": global_assertions,
    })
    csv_path = os.path.join(out_dir, f"ALL_{sid}_dense_electrodes.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("eid,name,target,region,is_dense,hotspot,control,zone_scope,zone_idx,zone_name,anchor_eids,x,y,z\n")
        for e in electrodes:
            f.write(f"{e['eid']},{e['name']},{e['target']},{e['region']},{e['is_dense']},"
                    f"{e['hotspot']},{e['control']},{e.get('zone_scope','')},{e.get('zone_idx','')},"
                    f"{e.get('zone_name','')},{';'.join(str(x) for x in e.get('anchor_eids',[]))},"
                    f"{e['x']:.4f},{e['y']:.4f},{e['z']:.4f}\n")
    return cfg


def run_generate_dense(args) -> int:
    cfg = load_config(args.workspace, getattr(args, "config", None))
    ws = getattr(args, "workspace", "") or "ti_workspace"
    sid = args.sid
    if getattr(args, "hotspots", ""):
        raise ValueError(
            f"--hotspots (v3 hotspot JSON) is no longer supported: {MIGRATION_HINT}")
    zones_path = getattr(args, "zones", "") or os.path.join(ws, "prior", "zones_v4_subject", f"{sid}.json")
    patterns_path = getattr(args, "patterns", "") or os.path.join(ws, "prior", "patterns_v4.json")
    if not os.path.exists(zones_path):
        raise FileNotFoundError(f"zones_v4_subject not found: {zones_path} ({MIGRATION_HINT})")
    with open(zones_path, encoding="utf-8-sig") as f:
        zones_subject = json.load(f)
    patterns_v4 = load_patterns_v4(patterns_path)
    paths = cfg["paths"]
    features = args.features or os.path.join(paths["features_root"], sid, "features.npz")
    skin = args.skin or os.path.join(paths["dataset_root"], sid, f"m2m_{sid}", "skin.stl")
    for p, label in ((features, "features.npz"), (skin, "skin.stl")):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} not found: {p}")
    out_dir = args.out_dir or os.path.join(ws, "dense", sid)
    target_order = None
    if getattr(args, "target_order", ""):
        target_order = [t.strip() for t in args.target_order.split(",") if t.strip()]
    dense_cfg = cfg["dense"]
    total = getattr(args, "dense_total_per_target", None)
    if total is None:
        total = DENSE_TOTAL_PER_TARGET_DEFAULT
    min_q = getattr(args, "min_q", None)
    if min_q is None:
        min_q = MIN_QUOTA_DEFAULT
    n_anchor = getattr(args, "n_anchor", None)
    if n_anchor is None:
        n_anchor = N_ANCHOR_DEFAULT
    res = generate_dense_v4_for_subject(
        sid=sid, zones_subject=zones_subject, patterns_v4=patterns_v4,
        features_path=features, skin_path=skin, out_dir=out_dir,
        target_order=target_order, dense_total_per_target=int(total), min_q=int(min_q),
        n_anchor=int(n_anchor),
        d_min=float(args.d_min if args.d_min is not None else dense_cfg["d_min_mm"]),
        r_band=float(args.r_band if args.r_band is not None else dense_cfg["r_band_mm"]),
        margin=float(args.margin if args.margin is not None else dense_cfg["margin_mm"]),
    )
    print(f"{sid}: dense_target_total={res['n_dense_target_total']} "
          f"dense_control_total={res['n_dense_control_total']} total={res['n_elec_total']} "
          f"min_dist={res['global_min_center_dist_mm']:.2f}mm -> {out_dir}")
    for t in res["target_order"]:
        tc = res["targets"][t]
        qi = tc["quota_info"]
        if tc.get("sampling_policy") == SHALLOW_SAMPLING_POLICY:
            print(f"  {t} [{tc['zone_scope']}]: target_dense={tc['n_dense_target']} "
                  f"control_dense={tc['n_dense_control']} mode=shallow_v3_adaptive "
                  f"placed={qi.get('placed_by_zone')} quotas={qi.get('quotas')} "
                  f"req_max={tc['req_max_count_by_zone']} "
                  f"hotspot_n={qi.get('main_hotspot_n')}/{qi.get('secondary_hotspot_n')} "
                  f"bg_n={qi.get('background_n')} bands={tc['band_expansion_mm_max']} "
                  f"quota_met={qi['target_quota_met']} shortfall_zones={qi['quota_shortfall_zones']} "
                  f"ctrl={tc['control_mode']} ({tc['control_r_band_mm']:.0f}mm)")
        else:
            print(f"  {t} [{tc['zone_scope']}]: target_dense={tc['n_dense_target']} "
                  f"control_dense={tc['n_dense_control']} quotas={qi['quotas']} "
                  f"req_max={tc['req_max_count_by_zone']} "
                  f"min_q_eff={qi['min_q_effective']} bands={tc['band_expansion_mm_max']} "
                  f"quota_met={qi['target_quota_met']} shortfall_zones={qi['quota_shortfall_zones']} "
                  f"ctrl={tc['control_mode']} ({tc['control_r_band_mm']:.0f}mm)")
        for z in tc["zones"]:
            sf = "" if z["quota_met"] else f" SHORTFALL={z['quota_shortfall']}"
            print(f"    zone{z['zone_idx']} {z['zone_name']}: quota={z['quota']} "
                  f"dense={z['n_dense_target_placed']}/{len(z['dense_target_ids'])}{sf} "
                  f"anchors={z['anchor_names']} "
                  f"mass={z['mass_share']:.4f} cap={z['capacity']} "
                  f"margin={z['margin_mm']} r_band={z['r_band_mm']} "
                  f"ctrl={z['control_mode']}")
    return 0
