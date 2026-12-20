# -*- coding: utf-8 -*-
"""Fixed-total-current convergence / saturation analysis.

Two complementary questions are answered under a fixed total current (default 4 mA):
  1. GA generation (round) saturation: at which GA generation does the metric
     approach its plateau?  Input is stage1_history.csv (per-seed generation best).
  2. Current-discretization saturation: how fine must the Stage2 current grid be
     before the metric approaches its plateau?  Input is the same top montages
     re-evaluated on a sequence of decreasing current steps.

Both use the same exponential saturation fit as the multi-total-current saturation
test, capped at the observed maximum, plus a tolerance-based "marginal gain"
criterion so a practically converged generation / step can be reported.
"""
from __future__ import annotations

import json
import math
import os
import time

from ..core.io_utils import ensure_dir, read_csv, write_csv, write_json
from .saturation import fit_exp_saturation

DEFAULT_STEPS = [0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001]


def detect_progress_saturation(points, ratio: float = 0.95, max_extrapolation: float = 1.0,
                               tol: float | None = None):
    """Detect saturation along an ordered progress sequence.

    points: list of (progress_value, metric_value), ordered from least to most
            optimized.  ``progress_value`` may be generation number, round number,
            or refinement index; it must be non-decreasing.
    Returns a JSON-serializable dict.
    """
    pts = [(float(x), float(y)) for x, y in points]
    if not pts:
        raise ValueError("empty progress curve")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ymax = max(ys)
    # fit against progress index 0..n-1 so arbitrary x spacing (e.g. step mA) works
    fit_pts = [(float(i), y) for i, y in enumerate(ys)]
    fit = fit_exp_saturation(fit_pts)
    v_sat_raw = float(fit["saturation_value"])
    plateau_detected = bool(fit.get("model") == "exp_saturation" and v_sat_raw <= ymax * 1.02)
    v_sat = min(v_sat_raw, max_extrapolation * ymax) if ymax > 0 else v_sat_raw
    if not math.isfinite(v_sat) or v_sat <= 0:
        v_sat = ymax
    # first progress point reaching ratio * saturation value
    sat_idx = len(pts) - 1
    for i, y in enumerate(ys):
        if y >= ratio * v_sat:
            sat_idx = i
            break
    # marginal gains between consecutive progress points
    gains = []
    for i in range(1, len(pts)):
        dy = ys[i] - ys[i - 1]
        rel = dy / max(abs(ys[i - 1]), 1e-12) if ys[i - 1] != 0 else None
        gains.append({
            "from": xs[i - 1], "to": xs[i],
            "delta_metric": dy,
            "relative_gain": rel,
            "slope": dy / (xs[i] - xs[i - 1]) if xs[i] != xs[i - 1] else None,
        })
    # tolerance-based convergence: earliest index i such that all later
    # relative gains are below tol (using absolute metric delta relative to max)
    converged_idx = None
    if tol is not None and len(pts) >= 2:
        tol = float(tol)
        for i in range(1, len(pts)):
            ok = True
            for j in range(i + 1, len(pts)):
                d = abs(ys[j] - ys[j - 1]) / max(abs(ymax), 1e-12)
                if d >= tol:
                    ok = False
                    break
            if ok:
                converged_idx = i
                break
    if converged_idx is None and tol is not None:
        converged_idx = len(pts) - 1
    return {
        "n_points": len(pts),
        "progress_values": xs,
        "metric_values": ys,
        "observed_max": ymax,
        "fit": fit,
        "plateau_detected": plateau_detected,
        "saturation_value": v_sat,
        "saturation_value_raw_fit": v_sat_raw,
        "ratio": ratio,
        "saturation_index": sat_idx,
        "saturation_at": xs[sat_idx],
        "saturation_metric": ys[sat_idx],
        "tol": tol,
        "converged_index": converged_idx,
        "converged_at": xs[converged_idx] if converged_idx is not None else None,
        "marginal_gains": gains,
    }


def _aggregate_generation_rows(history_rows, metric="best_score"):
    by_seed = {}
    for r in history_rows:
        try:
            seed = int(float(r.get("seed_index", 0)))
            gen = int(float(r.get("generation", 0)))
            val = float(r.get(metric, "nan"))
        except Exception:
            continue
        if not math.isfinite(val):
            continue
        by_seed.setdefault(seed, {})[gen] = val
    if not by_seed:
        raise ValueError(f"no numeric {metric!r} rows in stage1 history")
    gens = sorted({g for d in by_seed.values() for g in d})
    mean_curve, max_curve, min_curve = [], [], []
    for g in gens:
        vals = [d[g] for d in by_seed.values() if g in d]
        mean_curve.append((g, sum(vals) / len(vals)))
        max_curve.append((g, max(vals)))
        min_curve.append((g, min(vals)))
    return by_seed, gens, mean_curve, max_curve, min_curve


def analyze_generation_curve(history_rows, metric: str = "best_score",
                             ratio: float = 0.95, tol: float = 0.002):
    """Analyze GA generation curve (stage1_history rows) for round saturation.

    Primary endpoint is the seed-mean best metric per generation (matching the
    full-experiment analysis convention); seed-max is also reported.
    """
    by_seed, gens, mean_curve, max_curve, min_curve = _aggregate_generation_rows(history_rows, metric)
    mean_det = detect_progress_saturation(mean_curve, ratio=ratio, tol=tol)
    max_det = detect_progress_saturation(max_curve, ratio=ratio, tol=tol)
    sat_gen = int(round(mean_det["saturation_at"]))
    conv_gen = mean_det.get("converged_at")
    return {
        "metric": metric,
        "n_seeds": len(by_seed),
        "generations": gens,
        "seed_mean_values": [round(v, 8) for _, v in mean_curve],
        "seed_max_values": [round(v, 8) for _, v in max_curve],
        "seed_min_values": [round(v, 8) for _, v in min_curve],
        "seed_mean": mean_det,
        "seed_max": max_det,
        "saturation_generation": sat_gen,
        "converged_generation": int(round(conv_gen)) if conv_gen is not None else None,
        "saturation_value": mean_det["saturation_value"],
        "saturation_value_seed_max": max_det["saturation_value"],
        "plateau_detected": mean_det["plateau_detected"],
        "curve_csv_rows": [
            {"generation": g, "seed_mean_best": round(m, 8), "seed_max_best": round(mx, 8),
             "seed_min_best": round(mn, 8)}
            for (g, m), (_, mx), (_, mn) in zip(mean_curve, max_curve, min_curve)
        ],
    }


def analyze_step_curve(step_rows, metric: str = "best_score",
                       ratio: float = 0.95, tol: float = 0.0002):
    """Analyze metric vs current grid step (rows ordered coarse -> fine).

    Progress index 0..n-1 increases as step_mA decreases.  ``saturation_step_mA``
    is the current step at which the fitted saturation fraction is first reached.
    """
    rows = sorted(step_rows, key=lambda r: float(r["step_mA"]), reverse=True)
    points = [(i, float(r[metric])) for i, r in enumerate(rows)]
    det = detect_progress_saturation(points, ratio=ratio, tol=tol)
    idx = int(det["saturation_index"])
    cidx = det.get("converged_index")
    step_at = float(rows[idx]["step_mA"])
    step_conv = float(rows[int(cidx)]["step_mA"]) if cidx is not None else None
    return {
        "metric": metric,
        "steps_mA_coarse_to_fine": [float(r["step_mA"]) for r in rows],
        "values": [round(float(r[metric]), 8) for r in rows],
        "fit": det["fit"],
        "plateau_detected": det["plateau_detected"],
        "saturation_value": det["saturation_value"],
        "saturation_value_raw_fit": det["saturation_value_raw_fit"],
        "saturation_index": idx,
        "saturation_step_mA": step_at,
        "converged_step_mA": step_conv,
        "tol": det.get("tol"),
        "marginal_gains": det["marginal_gains"],
        "ratio": ratio,
    }


def analyze_step_curve_v2(step_rows, metric: str = "e_roi", gain_tol: float = 0.015,
                          monotone: str = "running_max", sequential_stop: bool = True):
    """Protocol v3.1 §7 adaptive-saturation analysis on ordered coarse->fine rows.

    Each input row needs ``step_mA`` and a raw saturation metric value.  For
    ``metric='e_roi'`` the value is looked up in keys M_raw_e_roi / M_k /
    best_e_roi / e_roi (first present).  Rows are processed in the given order
    (coarse -> fine).  Mtilde_k is the running max of M_raw for k>=1; gain_k =
    (Mtilde_k - Mtilde_{k-1}) / |Mtilde_{k-1}| (denominator 1e-12 when 0).
    The first k>=1 with gain_k < gain_tol stops the sequence.
    """
    rows = [dict(r) for r in step_rows]
    if not rows:
        raise ValueError("empty step rows")
    if monotone != "running_max":
        raise ValueError(f"unsupported monotone={monotone!r}; expected 'running_max'")
    mkey = metric
    value_keys = ([mkey] if mkey in rows[0] else [])
    if metric.lower() in ("e_roi", "eroi"):
        value_keys = ["M_raw_e_roi", "M_k", "best_e_roi", "e_roi"]
    out_rows = []
    running = None
    saturated = False
    converged_index = None
    for k, r in enumerate(rows):
        vk = next((k2 for k2 in value_keys if k2 in r), None)
        if vk is None:
            raise ValueError(f"row {k}: no metric value for metric={metric!r} "
                             f"(looked for {value_keys})")
        raw = float(r[vk])
        if running is None:
            running = raw
        else:
            running = max(running, raw)
        if k == 0:
            gain = None
            stopped = False
        else:
            prev_running = out_rows[-1]["M_running_max_e_roi"]
            denom = abs(prev_running)
            if denom == 0 or prev_running == 0:
                denom = 1e-12
            gain = (running - prev_running) / denom
            stopped = bool(gain < float(gain_tol))
        rr = dict(r)
        rr["M_raw_e_roi"] = raw
        rr["M_running_max_e_roi"] = float(running)
        rr["relative_gain"] = gain
        rr["stopped"] = stopped
        rr["saturated"] = stopped
        out_rows.append(rr)
        if k >= 1 and stopped:
            saturated = True
            converged_index = k
            if sequential_stop:
                break
        if k >= 1 and stopped and not sequential_stop:
            # mark first stop only; continue marking later rows untouched
            pass
    if converged_index is None:
        converged_index = len(out_rows) - 1
        reached_min_step = True
    else:
        reached_min_step = False
    last = out_rows[-1]
    return {
        "metric": "E_ROI" if metric.lower() in ("e_roi", "eroi") else metric,
        "gain_tol": float(gain_tol),
        "monotone": monotone,
        "step_curve": out_rows,
        "converged_index": int(converged_index),
        "converged_step_mA": float(last["step_mA"]),
        "step_saturation_value": float(last["M_running_max_e_roi"]),
        "step_saturation_value_raw": float(last["M_raw_e_roi"]),
        "saturated": bool(saturated),
        "reached_min_step": bool(reached_min_step),
    }


def compatible_steps(total: float, steps, i_lo: float = 0.5):
    """Keep steps that exactly divide the Stage2 full-grid span [i_lo, total-i_lo]."""
    span = float(total) - 2.0 * float(i_lo)
    out = []
    for s in steps:
        try:
            s = float(s)
        except Exception:
            continue
        if s <= 0:
            continue
        n = span / s
        if abs(n - round(n)) < 1e-6 and round(n) >= 1:
            out.append(s)
    # dedupe preserving order
    seen, res = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            res.append(s)
    return res


def evaluate_step_curve(ev, montages, total: float, steps, metric: str = "score",
                        ratio: float = 0.95, tol: float = 0.0002, log=print):
    """Evaluate top montages on decreasing current step sizes (requires ga deps)."""
    from . import ga
    ga.ensure_deps()
    rows = []
    for step in steps:
        try:
            currents = ga.current_grid(total, step, full=True)
        except Exception:
            continue
        scan = ev.eval_scan_fast(montages, currents)
        raw = ev.raw_metrics_batch(montages, scan["i1"], scan["i2"])
        scores = [float(raw["e_roi"][i]) - ev.lam * max(0.0, float(raw["v_off_vox"][i]) - ev.eps)
                  for i in range(len(montages))]
        bi = max(range(len(montages)), key=lambda i: scores[i])
        row = {
            "step_mA": step,
            "n_currents_full": len(currents),
            "n_currents_symmetric_half": (len(currents) + 1) // 2,
            "best_score": round(float(scores[bi]), 8),
            "best_e_roi": round(float(raw["e_roi"][bi]), 8),
            "best_coverage": round(float(raw["coverage"][bi]), 8),
            "best_v_off_vox": round(float(raw["v_off_vox"][bi]), 8),
            "best_v_off_surf": round(float(raw["v_off_surf"][bi]), 8),
            "best_i1_mA": round(float(scan["i1"][bi]), 6),
            "best_i2_mA": round(float(scan["i2"][bi]), 6),
            "best_montage_index": bi,
            "mean_score": round(sum(scores) / max(1, len(scores)), 8),
        }
        rows.append(row)
        log(f"  step={step:g} mA currents={len(currents)} best_{metric}={row['best_' + metric if metric != 'score' else 'best_score']:.6f}")
    if not rows:
        raise ValueError("no compatible current steps for this total current")
    an = analyze_step_curve(rows, metric="best_score", ratio=ratio, tol=tol)
    an["curve"] = rows
    an["step_rows"] = rows
    return an


def _load_step_montages(montages_csv: str, pool_eids: list[int], top_k: int):
    rows = read_csv(montages_csv)
    if not rows:
        raise ValueError(f"no montage rows in {montages_csv}")
    pool_index = {int(e): i for i, e in enumerate(pool_eids)}
    seen = set()
    cand = sorted(rows, key=lambda r: float(r.get("score", -1e30)), reverse=True)
    montages = []
    for r in cand:
        key = r.get("montage_key") or "-".join(r.get(k, "") for k in ("elec0", "elec1", "elec2", "elec3"))
        if key in seen:
            continue
        seen.add(key)
        try:
            if r.get("elec4_pool"):
                gids = [int(x) for x in str(r["elec4_pool"]).split("-") if x != ""]
            else:
                gids = [int(float(r[k])) for k in ("elec0", "elec1", "elec2", "elec3")]
        except Exception:
            continue
        if len(gids) != 4:
            continue
        if all(g in pool_index for g in gids):
            montages.append([pool_index[g] for g in gids])
        elif all(0 <= g < len(pool_eids) for g in gids):
            # already pool indices (e.g. stage1_population rows)
            montages.append(gids)
        if len(montages) >= top_k:
            break
    if not montages:
        raise ValueError("no candidate montages compatible with pool")
    return montages


def _combine_convergence(sid, target, total, metric, gen_an, step_an,
                         early_stop_ratio: float, ratio: float):
    gen_val = gen_an.get("saturation_value") if gen_an else None
    step_val = step_an.get("saturation_value") if step_an else None
    vals = [float(v) for v in (gen_val, step_val) if v is not None]
    fixed_val = max(vals) if vals else None
    out = {
        "schema": "ti_planner.convergence.v1",
        "sid": sid,
        "target": target,
        "itotal_mA": float(total),
        "metric": metric,
        "ratio": ratio,
        "early_stop_ratio": early_stop_ratio,
        "generation_analysis": gen_an,
        "step_analysis": step_an,
        "generation_saturation_value": gen_val,
        "generation_saturation_generation": (gen_an or {}).get("saturation_generation"),
        "generation_converged_generation": (gen_an or {}).get("converged_generation"),
        "step_saturation_value": step_val,
        "saturation_step_mA": (step_an or {}).get("saturation_step_mA"),
        "converged_step_mA": (step_an or {}).get("converged_step_mA"),
        "fixed_total_saturation_value": fixed_val,
        # alias so run-ga --early-stop-from can consume either saturation.json or convergence.json
        "saturation_value": fixed_val,
        "early_stop_target": (float(early_stop_ratio) * fixed_val) if fixed_val is not None else None,
        "recommended_gens": (
            int(max((gen_an or {}).get("saturation_generation") or 1,
                    (gen_an or {}).get("converged_generation") or 1))
            if gen_an else None
        ),
        "recommended_step_mA": (step_an or {}).get("saturation_step_mA"),
        "notes": {
            "generation": "under fixed itotal_mA; seed-mean best score per GA generation, exponential plateau fit",
            "step": "under fixed itotal_mA; top montages re-scored over decreasing Stage2 current grid steps",
            "fixed_total_saturation_value": "max(generation_saturation_value, step_saturation_value)",
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return out


def run_convergence(args) -> int:
    from ..core.config import load_config, penalty_for_total
    from ..core.io_utils import parse_eids

    cfg = load_config(getattr(args, "workspace", None), getattr(args, "config", None))
    ws = getattr(args, "workspace", None) or "ti_workspace"
    sid, target = args.sid, args.target
    total = float(getattr(args, "itotal", 4.0))
    ccfg = cfg.get("convergence", {})
    ratio = float(getattr(args, "ratio", None) or ccfg.get("ratio", 0.95))
    es_ratio = float(getattr(args, "early_stop_ratio", None) or ccfg.get("early_stop_ratio", 0.95))
    tol = float(getattr(args, "tol", None) or ccfg.get("plateau_tol", ccfg.get("tol", 0.002)))
    out_dir = getattr(args, "out_dir", "") or os.path.join(ws, "convergence", f"{sid}_{target}_{int(round(total))}mA")
    ensure_dir(out_dir)
    ga_dir = getattr(args, "ga_dir", "") or os.path.join(ws, "ga", sid, target, f"{int(round(total))}mA", "three_in_one_out")
    history_csv = getattr(args, "history_csv", "") or os.path.join(ga_dir, "stage1_history.csv")
    montages_csv = getattr(args, "montages_csv", "") or os.path.join(ga_dir, "stage2", "stage2_per_montage.csv")
    t0 = time.time()

    gen_an = None
    if history_csv and os.path.exists(history_csv):
        hist_rows = read_csv(history_csv)
        if hist_rows:
            gen_an = analyze_generation_curve(hist_rows, metric="best_score", ratio=ratio, tol=tol)
            write_csv(os.path.join(out_dir, "convergence_generation_curve.csv"), gen_an["curve_csv_rows"])
            print(f"[ti-planner] generation saturation: saturation_generation={gen_an['saturation_generation']} "
                  f"value={gen_an['saturation_value']:.4f} plateau={gen_an['plateau_detected']}", flush=True)
    elif getattr(args, "require_history", False):
        raise FileNotFoundError(f"stage1_history.csv not found: {history_csv}")

    step_an = None
    do_step = not bool(getattr(args, "no_step_curve", False))
    if do_step and montages_csv and os.path.exists(montages_csv):
        from . import ga
        ga.ensure_deps()
        dense_cfg_path = getattr(args, "dense_config", "") or os.path.join(ws, "dense", sid, f"ALL_{sid}_dense_config.json")
        with open(dense_cfg_path, encoding="utf-8") as f:
            dcfg = json.load(f)
        lf_dir = getattr(args, "leadfield_dir", "") or os.path.join(ws, "leadfield", sid)
        surface_path = getattr(args, "surface", "") or os.path.join(lf_dir, "ext_surface.h5")
        voxel_path = getattr(args, "voxel", "") or os.path.join(lf_dir, "ext_voxel.h5")
        for p, label in ((surface_path, "ext_surface.h5"), (voxel_path, "ext_voxel.h5")):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{label} not found: {p}")
        pool_eids = ga.resolve_pool(dcfg, target, getattr(args, "pool", "target_dense"), getattr(args, "pool_eids", None))
        top_k = int(getattr(args, "top_k", None) or ccfg.get("top_k", 5))
        montages = _load_step_montages(montages_csv, pool_eids, top_k)
        eps_cli, lam_cli = getattr(args, "eps", None), getattr(args, "lam", None)
        eps0, lam0 = penalty_for_total(total, cfg)
        eps = float(eps_cli) if eps_cli is not None else eps0
        lam = float(lam_cli) if lam_cli is not None else lam0
        ev = ga.CaseEvaluator(sid, target, total, pool_eids, surface_path, voxel_path,
                              eps, lam, pattern="convergence",
                              device=getattr(args, "device", "cuda") or "cuda",
                              batch_candidates=int(getattr(args, "batch_candidates", 96)))
        steps_arg = getattr(args, "steps", "") or ""
        if steps_arg:
            steps = [float(x) for x in str(steps_arg).replace(";", ",").split(",") if x.strip()]
        else:
            steps = [float(x) for x in ccfg.get("steps_mA", DEFAULT_STEPS)]
        steps = compatible_steps(total, steps)
        if not steps:
            raise ValueError(f"no current step divides {total - 1.0:g} mA span: {steps_arg}")
        step_tol = float(getattr(args, "step_tol", None) or ccfg.get("step_tol", 0.0002))
        print(f"[ti-planner] convergence step scan: sid={sid} target={target} itotal={total}mA "
              f"montages={len(montages)} steps={steps}", flush=True)
        step_an = evaluate_step_curve(ev, montages, total, steps, metric="score",
                                      ratio=ratio, tol=step_tol, log=lambda m: print(m, flush=True))
        step_an["montages_used"] = len(montages)
        step_an["pool_size"] = len(pool_eids)
        write_csv(os.path.join(out_dir, "convergence_step_curve.csv"), step_an["step_rows"])
        print(f"[ti-planner] step saturation: saturation_step_mA={step_an['saturation_step_mA']} "
              f"value={step_an['saturation_value']:.4f} plateau={step_an['plateau_detected']}", flush=True)

    if gen_an is None and step_an is None:
        raise ValueError("nothing analyzed: provide --history-csv or existing --ga-dir/stage1_history.csv "
                         "and montages for step analysis")
    out = _combine_convergence(sid, target, total, "score", gen_an, step_an, es_ratio, ratio)
    out.update({
        "ga_dir": ga_dir, "history_csv": history_csv if os.path.exists(history_csv) else None,
        "montages_csv": montages_csv if os.path.exists(montages_csv) else None,
        "elapsed_sec": round(time.time() - t0, 3),
    })
    write_json(os.path.join(out_dir, "convergence.json"), out)
    print(f"[ti-planner] fixed_total_saturation_value={out['fixed_total_saturation_value']} "
          f"saturation_generation={out.get('generation_saturation_generation')} "
          f"saturation_step_mA={out.get('saturation_step_mA')} "
          f"early_stop_target={out['early_stop_target']} -> {out_dir}", flush=True)
    return 0
