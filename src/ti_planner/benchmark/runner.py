# -*- coding: utf-8 -*-
"""Generic official-aligned GA trial runner and target validation helpers."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback

from ..core.io_utils import ensure_dir, write_json
from .ga import HIST_FIELDS as CORE_HIST_FIELDS, run_official_ga, run_tool_ga
from .objective import OfficialEvaluator, ensure_deps
from ..core.target_spec import get_target, load_target_spec

HIST_FIELDS = ["target", "sid", "arm", "seed_index", "seed", "generation"] + \
              [k for k in CORE_HIST_FIELDS if k != "generation"]

RUN_FIELDS = ["target", "target_kind", "target_description",
              "sid", "arm", "seed_index", "seed", "gens", "population_generations", "pop",
              "best_alltime_fitness", "best_alltime_official_objective",
              "best_alltime_score_raw", "best_alltime_elec4",
              "best_alltime_i1_mA", "best_alltime_i2_mA",
              "best_alltime_region_ratio", "best_alltime_roi_mean",
              "best_alltime_e_roi", "best_alltime_coverage", "best_alltime_v_off_vox",
              "best_alltime_nonroi_region_mean_sum", "best_alltime_max_ti_roi",
              "best_alltime_n_currents_passing",
              "best_initial_fitness", "best_lastgen_fitness",
              "best_gen", "n_requested", "n_computed_montages",
              "n_cache_hits", "n_duplicates", "n_eval_calls",
              "elapsed_sec", "elapsed_per_computed_ms",
              "status", "error"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_csv(path, rows, fields):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def parse_sids(sids) -> list[str]:
    if isinstance(sids, (list, tuple)):
        return [str(x) for x in sids]
    return [x.strip() for x in str(sids).replace(";", ",").split(",") if x.strip()]


def run_official_trial(target_spec_path_or_obj, target_name: str, sids, out_dir: str,
                       label_root: str = "", voxel_root: str = "",
                       arms=("official", "tool"), seeds: int = 8, gens: int = 25,
                       pop: int = 100, seed_base: int = 20261218,
                       device: str = "cuda", batch_m: int = 32,
                       current_chunk: int = 21, threshold: float = 0.2,
                       total_mA: float = 2.0, i_lo_mA: float = 0.5,
                       i_step_mA: float = 0.05, resume: bool = False) -> dict:
    """Run one target across subjects and arms; writes all_runs.csv + history."""
    spec = target_spec_path_or_obj if isinstance(target_spec_path_or_obj, dict) \
        and "targets" in target_spec_path_or_obj else load_target_spec(target_spec_path_or_obj)
    tinfo = get_target(spec, target_name)
    sids_list = parse_sids(sids)
    if isinstance(arms, str):
        arms_list = [x.strip() for x in arms.split(",") if x.strip()]
    else:
        arms_list = list(arms)
    ensure_dir(out_dir)
    hist_dir = os.path.join(out_dir, "history")
    ensure_dir(hist_dir)
    run_csv = os.path.join(out_dir, "all_runs.csv")
    rows, done = [], set()
    if resume and os.path.exists(run_csv):
        with open(run_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        done = {(r["sid"], r["arm"], int(r["seed_index"]))
                for r in rows if r.get("status") == "ok"}

    t_all = time.time()
    for sid_idx, sid in enumerate(sids_list):
        ev = OfficialEvaluator(target_name, sid, spec, label_root=label_root,
                               voxel_root=voxel_root, device=device, threshold=threshold,
                               batch_m=batch_m, current_chunk=current_chunk,
                               total_mA=total_mA, i_lo_mA=i_lo_mA, i_step_mA=i_step_mA)
        with open(os.path.join(out_dir, f"eval_meta_{sid}.json"), "w", encoding="utf-8") as f:
            json.dump(ev.meta, f, indent=2, ensure_ascii=False)
        for arm in arms_list:
            for si in range(int(seeds)):
                key = (sid, arm, si)
                if key in done:
                    log(f"[skip] {target_name} {key}")
                    continue
                seed = int(seed_base + 1000 * sid_idx + 17 * si)
                ev.clear_cache()
                ev.reset_counters()
                t0 = time.time()
                status, err = "ok", ""
                try:
                    if arm == "official":
                        out = run_official_ga(ev, seed, pop_size=pop, gens=gens)
                    elif arm == "tool":
                        out = run_tool_ga(ev, seed, pop_size=pop, gens=gens + 1)
                    else:
                        raise ValueError(f"unknown arm: {arm}")
                    hist_rows = []
                    for r in out["history"]:
                        hr = {"target": target_name, "sid": sid, "arm": arm,
                              "seed_index": si, "seed": seed}
                        hr.update(r)
                        hist_rows.append(hr)
                    write_csv(os.path.join(hist_dir, f"{sid}_{arm}_seed{si}.csv"),
                              hist_rows, HIST_FIELDS)
                    best = max(hist_rows, key=lambda r: float(r["best_fitness"]))
                    elapsed = time.time() - t0
                    row = {
                        "target": target_name, "target_kind": tinfo["kind"],
                        "target_description": tinfo.get("description", ""),
                        "sid": sid, "arm": arm, "seed_index": si, "seed": seed,
                        "gens": gens, "population_generations": len(hist_rows), "pop": pop,
                        "best_alltime_fitness": float(best["best_fitness"]),
                        "best_alltime_official_objective": float(best["best_official_objective"]),
                        "best_alltime_score_raw": float(best["best_score_raw"]),
                        "best_alltime_elec4": best["best_elec4"],
                        "best_alltime_i1_mA": float(best["best_i1_mA"]),
                        "best_alltime_i2_mA": float(best["best_i2_mA"]),
                        "best_alltime_region_ratio": float(best["best_region_ratio"]),
                        "best_alltime_roi_mean": float(best["best_roi_mean"]),
                        "best_alltime_e_roi": float(best.get("best_e_roi", best["best_roi_mean"])),
                        "best_alltime_coverage": float(best.get("best_coverage", 0.0)),
                        "best_alltime_v_off_vox": float(best.get("best_v_off_vox", 0.0)),
                        "best_alltime_nonroi_region_mean_sum": float(best["best_nonroi_region_mean_sum"]),
                        "best_alltime_max_ti_roi": float(best["best_max_ti_roi"]),
                        "best_alltime_n_currents_passing": int(best["best_n_currents_passing"]),
                        "best_initial_fitness": float(hist_rows[0]["best_fitness"]),
                        "best_lastgen_fitness": float(hist_rows[-1]["best_fitness"]),
                        "best_gen": int(best["generation"]),
                        "n_requested": int(ev.n_requested),
                        "n_computed_montages": int(ev.n_eval_montages),
                        "n_cache_hits": int(ev.n_cache_hits),
                        "n_duplicates": int(ev.n_duplicates),
                        "n_eval_calls": int(ev.n_eval_calls),
                        "elapsed_sec": round(elapsed, 3),
                        "elapsed_per_computed_ms": round(1000.0 * elapsed / max(1, ev.n_eval_montages), 3),
                        "status": status, "error": err,
                    }
                    log(f"{target_name} {sid} {arm} seed{si} "
                        f"best={row['best_alltime_fitness']:.2f} raw={row['best_alltime_score_raw']:.4f} "
                        f"elec={row['best_alltime_elec4']} i={row['best_alltime_i1_mA']}/{row['best_alltime_i2_mA']} "
                        f"evals={row['n_computed_montages']} t={elapsed:.1f}s")
                except Exception as e:
                    elapsed = time.time() - t0
                    row = {k: "" for k in RUN_FIELDS}
                    row.update({"target": target_name, "target_kind": tinfo["kind"],
                                "target_description": tinfo.get("description", ""),
                                "sid": sid, "arm": arm, "seed_index": si, "seed": seed,
                                "gens": gens, "population_generations": gens + 1,
                                "pop": pop, "elapsed_sec": round(elapsed, 3),
                                "status": "error", "error": f"{type(e).__name__}: {e}"})
                    log(f"[ERROR] {target_name} {sid} {arm} seed{si}: {e}")
                    traceback.print_exc()
                rows = [r for r in rows if not (r["sid"] == sid and r["arm"] == arm
                                                and int(r["seed_index"]) == si)]
                rows.append(row)
                write_csv(run_csv, rows, RUN_FIELDS)
        log(f"target {target_name} finished subject {sid} "
            f"elapsed_total={(time.time()-t_all)/60:.1f} min")
    log(f"TARGET {target_name} ALL DONE in {(time.time()-t_all)/60:.2f} min -> {run_csv}")
    return {"out_csv": run_csv, "n_rows": len(rows), "n_ok": sum(1 for r in rows if r.get("status") == "ok")}


def run_target_check(target_spec_path_or_obj, sids, label_root: str = "",
                     voxel_root: str = "", out_json: str = "",
                     device: str = "cpu") -> dict:
    """Resolve each target ROI on each subject and write voxel/denominator stats."""
    spec = load_target_spec(target_spec_path_or_obj)
    sids_list = parse_sids(sids)
    report = {"schema": "ti_planner.target_check.v1", "targets": {}, "subjects": sids_list}
    for t in spec["targets"]:
        tname = t["name"]
        report["targets"][tname] = {"kind": t["kind"], "description": t.get("description", ""),
                                    "subjects": {}}
        for sid in sids_list:
            ev = OfficialEvaluator(tname, sid, spec, label_root=label_root,
                                   voxel_root=voxel_root, device=device)
            report["targets"][tname]["subjects"][sid] = {
                "roi_voxels": ev.n_roi, "excluded_labels": ev.excluded_labels,
                "n_labeled": ev.n_labeled, "n_vox": ev.n_vox,
                "exclude_mode": t["exclude"]["mode"],
            }
            log(f"target-check {tname} {sid}: roi_voxels={ev.n_roi} "
                f"excluded_labels={ev.excluded_labels[:8]}{'...' if len(ev.excluded_labels)>8 else ''}")
    if out_json:
        write_json(out_json, report)
    return report
