# -*- coding: utf-8 -*-
"""Multi-electrode / multi-total-current saturation test and early-stop target."""
from __future__ import annotations

import json
import math
import os
import time

from ..core.config import load_config, penalty_for_total
from ..core.io_utils import ensure_dir, parse_eids, read_csv, write_csv, write_json


def _linreg(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    if sxx <= 1e-15:
        return my, 0.0
    A = sxy / sxx
    y0 = my - A * mx
    return y0, A


def fit_exp_saturation(curve: list[tuple[float, float]], tau_grid=None):
    """Fit y(S) = y0 + A * (1 - exp(-(S-S0)/tau)) by grid search on tau."""
    pts = sorted((float(s), float(y)) for s, y in curve)
    if len(pts) < 3:
        ymax = max((y for _, y in pts), default=0.0)
        return {"model": "fallback_max", "saturation_value": ymax, "tau": None,
                "y0": None, "A": None, "sse": None}
    S0 = pts[0][0]
    xs_raw = [s - S0 for s, _ in pts]
    ys = [y for _, y in pts]
    if tau_grid is None:
        tau_grid = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
    best = None
    for tau in tau_grid:
        x = [1.0 - math.exp(-d / tau) for d in xs_raw]
        try:
            y0, A = _linreg(x, ys)
        except Exception:
            continue
        if not (math.isfinite(y0) and math.isfinite(A)):
            continue
        pred = [y0 + A * xi for xi in x]
        sse = sum((p - y) ** 2 for p, y in zip(pred, ys))
        cand = {"model": "exp_saturation", "tau": float(tau), "y0": float(y0),
                "A": float(A), "sse": float(sse),
                "saturation_value": float(y0 + A)}
        if best is None or sse < best["sse"]:
            best = cand
    if best is None or best["A"] <= 0 or not math.isfinite(best["saturation_value"]):
        ymax = max(ys)
        return {"model": "fallback_max", "saturation_value": ymax, "tau": None,
                "y0": None, "A": None, "sse": None}
    return best


def detect_saturation(curve: list[dict], metric: str = "score", ratio: float = 0.95,
                      early_stop_ratio: float = 0.95, max_extrapolation: float = 1.0):
    """Analyze saturation curve rows with keys total_mA and `metric`.

    Returns a JSON-serializable dict including plateau fit and early-stop target.
    If the exponential fit extrapolates above the observed maximum (e.g. an
    effectively linear curve with no plateau in the tested current range), the
    saturation value is capped at the observed maximum so that the early-stop
    target stays attainable.
    """
    if not curve:
        raise ValueError("empty saturation curve")
    pts = sorted((float(r["total_mA"]), float(r[metric])) for r in curve)
    ys = [y for _, y in pts]
    ymax = max(ys)
    fit = fit_exp_saturation(pts)
    v_sat_raw = float(fit["saturation_value"])
    plateau_detected = bool(fit.get("model") == "exp_saturation" and v_sat_raw <= ymax * 1.02)
    # guard against over-extrapolation and absurd fits
    v_sat = min(v_sat_raw, max_extrapolation * ymax) if ymax > 0 else v_sat_raw
    if v_sat <= 0:
        v_sat = ymax
    sat_current = pts[-1][0]
    for s, y in pts:
        if y >= ratio * v_sat:
            sat_current = s
            break
    # marginal gains for diagnostics
    gains = []
    for i in range(1, len(pts)):
        ds = pts[i][0] - pts[i - 1][0]
        gains.append({"from_mA": pts[i - 1][0], "to_mA": pts[i][0],
                      "delta_metric": pts[i][1] - pts[i - 1][1],
                      "slope_per_mA": (pts[i][1] - pts[i - 1][1]) / ds if ds else None})
    return {
        "schema": "ti_planner.saturation.v1",
        "metric": metric,
        "currents_mA": [s for s, _ in pts],
        "values": ys,
        "observed_max": ymax,
        "fit": fit,
        "plateau_detected": plateau_detected,
        "saturation_value": v_sat,
        "saturation_value_raw_fit": v_sat_raw,
        "saturation_current_mA": sat_current,
        "fit_ratio": ratio,
        "early_stop_ratio": early_stop_ratio,
        "early_stop_target": early_stop_ratio * v_sat,
        "marginal_gains": gains,
        "note": ("early_stop_target = early_stop_ratio * saturation_value; "
                 "pass saturation.json to run-ga --early-stop-from"),
    }


def run_saturation(args) -> int:
    from . import ga
    ga.ensure_deps()
    cfg = load_config(getattr(args, "workspace", None), getattr(args, "config", None))
    ws = getattr(args, "workspace", None) or "ti_workspace"
    sid, target = args.sid, args.target
    total_ref = float(getattr(args, "itotal", 4.0))
    dense_cfg_path = args.dense_config or os.path.join(ws, "dense", sid, f"ALL_{sid}_dense_config.json")
    with open(dense_cfg_path, encoding="utf-8") as f:
        dcfg = json.load(f)
    lf_dir = getattr(args, "leadfield_dir", "") or os.path.join(ws, "leadfield", sid)
    surface_path = getattr(args, "surface", "") or os.path.join(lf_dir, "ext_surface.h5")
    voxel_path = getattr(args, "voxel", "") or os.path.join(lf_dir, "ext_voxel.h5")
    for p, label in ((surface_path, "ext_surface.h5"), (voxel_path, "ext_voxel.h5")):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} not found: {p}")
    pool_eids = ga.resolve_pool(dcfg, target, getattr(args, "pool", "target_dense"), getattr(args, "pool_eids", None))
    pool_index = {int(e): i for i, e in enumerate(pool_eids)}

    montage_csv = getattr(args, "montages_csv", "")
    if not montage_csv:
        ga_dir = getattr(args, "ga_dir", "")
        if not ga_dir:
            raise ValueError("provide --montages-csv or --ga-dir (containing stage2/stage2_per_montage.csv)")
        montage_csv = os.path.join(ga_dir, "stage2", "stage2_per_montage.csv")
    rows = read_csv(montage_csv)
    if not rows:
        raise ValueError(f"no montages in {montage_csv}")
    # dedupe montage key, sort by score desc
    seen = {}
    for r in rows:
        key = r.get("montage_key") or "-".join(r.get(k, "") for k in ("elec0", "elec1", "elec2", "elec3"))
        if key not in seen:
            seen[key] = r
    cand = sorted(seen.values(), key=lambda r: float(r.get("score", -1e30)), reverse=True)
    top_k = int(getattr(args, "top_k", None) or cfg.get("saturation", {}).get("top_k", 20))
    cand = cand[:top_k]
    montages = []
    meta_list = []
    skipped = 0
    for r in cand:
        try:
            gids = [int(float(r[k])) for k in ("elec0", "elec1", "elec2", "elec3")]
        except Exception:
            skipped += 1
            continue
        if any(g not in pool_index for g in gids):
            skipped += 1
            continue
        montages.append([pool_index[g] for g in gids])
        meta_list.append({"elec4": "-".join(map(str, gids)), "montage_key": r.get("montage_key", "")})
    if not montages:
        raise ValueError(f"no candidate montages compatible with pool ({len(pool_eids)} electrodes); skipped={skipped}")
    if skipped:
        print(f"[ti-planner] warning: skipped {skipped} montages not in pool", flush=True)

    currents_arg = getattr(args, "currents", "")
    if currents_arg:
        currents_list = [float(x) for x in str(currents_arg).replace(";", ",").split(",") if x.strip()]
    else:
        currents_list = [float(x) for x in cfg.get("saturation", {}).get("currents_mA", [2, 4, 6, 8, 10, 12, 16])]
    step = float(getattr(args, "step", None) or cfg.get("saturation", {}).get("step_mA", 0.05))
    metric = getattr(args, "metric", None) or cfg.get("saturation", {}).get("metric", "score")
    ratio = float(getattr(args, "ratio", None) or cfg.get("saturation", {}).get("fit_ratio", 0.95))
    es_ratio = float(getattr(args, "early_stop_ratio", None) or cfg.get("saturation", {}).get("early_stop_ratio", 0.95))
    eps_cli = getattr(args, "eps", None)
    lam_cli = getattr(args, "lam", None)
    eps0, lam0 = penalty_for_total(total_ref, cfg)
    ev = ga.CaseEvaluator(sid, target, total_ref, pool_eids, surface_path, voxel_path,
                          float(eps_cli) if eps_cli is not None else eps0,
                          float(lam_cli) if lam_cli is not None else lam0,
                          pattern="saturation", device=getattr(args, "device", "cuda") or "cuda",
                          batch_candidates=int(getattr(args, "batch_candidates", 96)))
    out_dir = args.out_dir or os.path.join(ws, "saturation", f"{sid}_{target}")
    ensure_dir(out_dir)
    print(f"[ti-planner] saturation sid={sid} target={target} n_montages={len(montages)} "
          f"currents={currents_list} step={step} metric={metric} pool={len(pool_eids)}", flush=True)

    curve_rows = []
    montage_rows = []
    t_start = time.time()
    for S in currents_list:
        if eps_cli is not None or lam_cli is not None:
            eps = float(eps_cli) if eps_cli is not None else penalty_for_total(S, cfg)[0]
            lam = float(lam_cli) if lam_cli is not None else penalty_for_total(S, cfg)[1]
        else:
            eps, lam = penalty_for_total(S, cfg)
        ev.set_total_penalty(S, eps, lam)
        currents = ga.current_grid(S, step, full=True)
        scan = ev.eval_scan_fast(montages, currents)
        i1 = scan["i1"]
        i2 = scan["i2"]
        raw = ev.raw_metrics_batch(montages, i1, i2)
        scores = [float(raw["e_roi"][i]) - lam * max(0.0, float(raw["v_off_vox"][i]) - eps)
                  for i in range(len(montages))]
        best_i = max(range(len(montages)), key=lambda i: float(scores[i]))
        for i in range(len(montages)):
            montage_rows.append({
                "total_mA": S, "elec4": meta_list[i]["elec4"], "montage_key": meta_list[i]["montage_key"],
                "eps": eps, "lambda": lam, "i1_mA": round(float(i1[i]), 6), "i2_mA": round(float(i2[i]), 6),
                "score": round(float(scores[i]), 8), "coverage": round(float(raw["coverage"][i]), 8),
                "e_roi": round(float(raw["e_roi"][i]), 8),
                "v_off_vox": round(float(raw["v_off_vox"][i]), 8),
                "v_off_surf": round(float(raw["v_off_surf"][i]), 8),
            })
        curve_rows.append({
            "total_mA": S, "eps": eps, "lambda": lam, "n_montages": len(montages),
            "best_score": round(float(scores[best_i]), 8),
            "best_e_roi": round(float(raw["e_roi"][best_i]), 8),
            "best_coverage": round(float(raw["coverage"][best_i]), 8),
            "best_v_off_vox": round(float(raw["v_off_vox"][best_i]), 8),
            "best_v_off_surf": round(float(raw["v_off_surf"][best_i]), 8),
            "mean_score": round(sum(float(x) for x in scores) / len(scores), 8),
            "mean_e_roi": round(sum(float(x) for x in raw["e_roi"]) / len(raw["e_roi"]), 8),
            "max_e_roi": round(max(float(x) for x in raw["e_roi"]), 8),
            "best_elec4": meta_list[best_i]["elec4"],
            "best_i1_mA": round(float(i1[best_i]), 6), "best_i2_mA": round(float(i2[best_i]), 6),
        })
        print(f"  S={S:5.1f} mA eps={eps:.3f} lam={lam:.1f} best_score={curve_rows[-1]['best_score']:.4f} "
              f"E={curve_rows[-1]['best_e_roi']:.4f} cov={curve_rows[-1]['best_coverage']:.4f} "
              f"Vvox={curve_rows[-1]['best_v_off_vox']:.4f}", flush=True)
    write_csv(os.path.join(out_dir, "saturation_curve.csv"), curve_rows)
    write_csv(os.path.join(out_dir, "saturation_montage_curve.csv"), montage_rows)
    metric_curve = [{"total_mA": r["total_mA"], "score": r["best_score"], "e_roi": r["best_e_roi"]}
                    for r in curve_rows]
    sat = detect_saturation(metric_curve, metric=metric, ratio=ratio, early_stop_ratio=es_ratio)
    sat.update({
        "sid": sid, "target": target, "itotal_ref_mA": total_ref,
        "dense_config": dense_cfg_path, "montages_csv": montage_csv,
        "n_montages_used": len(montages), "n_montages_skipped": skipped,
        "step_mA": step, "pool_eids": pool_eids,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "curve": curve_rows,
        "early_stop_metric": metric,
    })
    write_json(os.path.join(out_dir, "saturation.json"), sat)
    print(f"[ti-planner] saturation_value={sat['saturation_value']:.4f} "
          f"saturation_current_mA={sat['saturation_current_mA']} "
          f"early_stop_target={sat['early_stop_target']:.4f} -> {out_dir}", flush=True)
    return 0
