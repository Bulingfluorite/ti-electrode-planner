# -*- coding: utf-8 -*-
"""Paired analysis for official-vs-tool GA trials (generic over arbitrary targets)."""
from __future__ import annotations

import csv
import json
import os

from ..core.io_utils import ensure_dir, write_json
from ..core.target_spec import load_target_spec

NUM_COLS = ["best_alltime_fitness", "best_alltime_score_raw", "best_alltime_region_ratio",
            "best_alltime_roi_mean", "best_alltime_e_roi", "best_alltime_coverage",
            "best_alltime_v_off_vox", "best_alltime_max_ti_roi",
            "best_alltime_n_currents_passing", "best_initial_fitness",
            "best_lastgen_fitness", "best_gen", "elapsed_sec", "n_requested",
            "n_computed_montages", "n_cache_hits", "n_duplicates", "seed"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    if not rows:
        return
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _norm_rows(rows):
    out = []
    for r in rows:
        r = dict(r)
        for k in NUM_COLS:
            if k in r and r[k] not in ("", None):
                try:
                    r[k] = float(r[k])
                except Exception:
                    pass
        if "seed_index" in r:
            r["seed_index"] = int(float(r["seed_index"]))
        out.append(r)
    return out


def _bootstrap_ci(np, d, seed, n_boot):
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, len(d), len(d))
        vals.append(float(d[idx].mean()))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _paired_stats(np, stats, o, t, boot_seed, n_boot):
    d = t - o
    res = {
        "n": int(len(d)),
        "official_mean": float(o.mean()),
        "official_std": float(o.std(ddof=1)) if len(o) > 1 else 0.0,
        "official_median": float(np.median(o)),
        "tool_mean": float(t.mean()),
        "tool_std": float(t.std(ddof=1)) if len(t) > 1 else 0.0,
        "tool_median": float(np.median(t)),
        "diff_mean": float(d.mean()),
        "diff_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "diff_median": float(np.median(d)),
        "diff_bootstrap_95ci": _bootstrap_ci(np, d, boot_seed, n_boot),
        "tool_wins": int((d > 1e-12).sum()),
        "official_wins": int((d < -1e-12).sum()),
        "ties": int((np.abs(d) <= 1e-12).sum()),
        "tool_win_rate": float((d > 1e-12).mean()),
    }
    cond = d[np.abs(d) > 1e-12]
    try:
        if len(cond) > 0:
            w = stats.wilcoxon(cond)
            res["wilcoxon_stat"] = float(w.statistic)
            res["wilcoxon_p"] = float(w.pvalue)
        else:
            res["wilcoxon_stat"] = None
            res["wilcoxon_p"] = None
    except Exception:
        res["wilcoxon_stat"] = None
        res["wilcoxon_p"] = None
    try:
        tt = stats.ttest_rel(t, o)
        res["paired_t_stat"] = float(tt.statistic)
        res["paired_t_p"] = float(tt.pvalue)
    except Exception:
        res["paired_t_stat"] = None
        res["paired_t_p"] = None
    res["cohen_d_paired"] = float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else None
    return res


def analyze_official_results(results_dir: str, target_spec_path_or_obj=None,
                             sids=None, out_dir: str = "", seeds: int = 8,
                             n_boot: int = 5000, boot_seed: int = 20261218) -> dict:
    import numpy as np
    from scipy import stats

    spec = load_target_spec(target_spec_path_or_obj) if target_spec_path_or_obj else None
    if isinstance(sids, str):
        sids = [x.strip() for x in sids.replace(";", ",").split(",") if x.strip()]
    elif sids:
        sids = [str(x) for x in sids]
    out_dir = out_dir or results_dir
    ensure_dir(out_dir)

    all_rows = []
    corpus = {}
    target_names = [t["name"] for t in spec["targets"]] if spec else []
    if not target_names and os.path.isdir(results_dir):
        target_names = sorted(d for d in os.listdir(results_dir)
                              if os.path.isdir(os.path.join(results_dir, d))
                              and os.path.exists(os.path.join(results_dir, d, "all_runs.csv")))
    for name in target_names:
        p = os.path.join(results_dir, name, "all_runs.csv")
        if os.path.exists(p):
            rr = _norm_rows(read_csv(p))
            corpus[name] = rr
            all_rows.extend(rr)
    flat = os.path.join(results_dir, "all_runs.csv")
    if not corpus and os.path.exists(flat):
        rr = _norm_rows(read_csv(flat))
        all_rows = rr
        seen = []
        for r in rr:
            if r.get("target") and r["target"] not in seen:
                seen.append(r["target"])
        target_names = target_names or seen
        for name in target_names:
            corpus[name] = [r for r in rr if r.get("target") == name]
    ok = [r for r in all_rows if r.get("status") == "ok"]
    if not sids:
        if spec and spec.get("subjects"):
            sids = list(spec["subjects"])
        else:
            sids = sorted({r["sid"] for r in ok}, key=lambda x: (x.isdigit() is False, x))
    by = {}
    for r in ok:
        by[(r.get("target"), r["sid"], r["arm"], int(r["seed_index"]))] = r

    paired, group_rows, target_summaries, timing = [], [], {}, {}
    tmeta = {t["name"]: t for t in spec["targets"]} if spec else {}
    for tname in target_names:
        if tname not in corpus or not corpus[tname]:
            continue
        meta = tmeta.get(tname, {"name": tname, "kind": "", "description": ""})
        pairs = []
        for sid in sids:
            for si in range(int(seeds)):
                o = by.get((tname, sid, "official", si))
                t = by.get((tname, sid, "tool", si))
                if o and t:
                    pairs.append({
                        "target": tname, "sid": sid, "seed_index": si, "seed": o["seed"],
                        "official_fitness": o["best_alltime_fitness"],
                        "tool_fitness": t["best_alltime_fitness"],
                        "diff_tool_minus_official": t["best_alltime_fitness"] - o["best_alltime_fitness"],
                        "official_score_raw": o["best_alltime_score_raw"],
                        "tool_score_raw": t["best_alltime_score_raw"],
                        "official_elec4": o["best_alltime_elec4"],
                        "tool_elec4": t["best_alltime_elec4"],
                        "official_i1_mA": o["best_alltime_i1_mA"],
                        "official_i2_mA": o["best_alltime_i2_mA"],
                        "tool_i1_mA": t["best_alltime_i1_mA"],
                        "tool_i2_mA": t["best_alltime_i2_mA"],
                        "official_max_ti_roi": o["best_alltime_max_ti_roi"],
                        "tool_max_ti_roi": t["best_alltime_max_ti_roi"],
                        "official_e_roi": o.get("best_alltime_e_roi", o["best_alltime_roi_mean"]),
                        "tool_e_roi": t.get("best_alltime_e_roi", t["best_alltime_roi_mean"]),
                        "official_coverage": o.get("best_alltime_coverage"),
                        "tool_coverage": t.get("best_alltime_coverage"),
                        "official_v_off_vox": o.get("best_alltime_v_off_vox"),
                        "tool_v_off_vox": t.get("best_alltime_v_off_vox"),
                        "official_elapsed_sec": o["elapsed_sec"],
                        "tool_elapsed_sec": t["elapsed_sec"],
                    })
        paired.extend(pairs)
        if not pairs:
            continue
        o = np.array([p["official_fitness"] for p in pairs])
        t = np.array([p["tool_fitness"] for p in pairs])
        st = _paired_stats(np, stats, o, t, boot_seed + len(tname), n_boot)
        sub_o, sub_t, g = [], [], []
        for sid in sids:
            sub = [p for p in pairs if p["sid"] == sid]
            if not sub:
                continue
            oo = np.array([p["official_fitness"] for p in sub])
            tt = np.array([p["tool_fitness"] for p in sub])
            dd = tt - oo
            sub_o.append(oo.mean()); sub_t.append(tt.mean())
            g.append({
                "target": tname, "sid": sid, "n_seeds": len(sub),
                "official_mean": oo.mean(),
                "official_std": oo.std(ddof=1) if len(oo) > 1 else 0.0,
                "tool_mean": tt.mean(),
                "tool_std": tt.std(ddof=1) if len(tt) > 1 else 0.0,
                "diff_tool_minus_official_mean": dd.mean(),
                "diff_std": dd.std(ddof=1) if len(dd) > 1 else 0.0,
                "tool_wins": int((dd > 1e-12).sum()),
                "official_wins": int((dd < -1e-12).sum()),
                "ties": int((np.abs(dd) <= 1e-12).sum()),
                "official_elapsed_mean": float(np.mean([p["official_elapsed_sec"] for p in sub])),
                "tool_elapsed_mean": float(np.mean([p["tool_elapsed_sec"] for p in sub])),
            })
        group_rows.extend(g)
        so, stt = np.array(sub_o), np.array(sub_t)
        sd = stt - so
        st["subject_level_diff_mean"] = float(sd.mean())
        st["subject_level_tool_wins"] = int((sd > 1e-12).sum())
        st["subject_level_official_wins"] = int((sd < -1e-12).sum())
        try:
            sw = stats.wilcoxon(sd[np.abs(sd) > 1e-12]) if np.any(np.abs(sd) > 1e-12) else None
            st["subject_level_wilcoxon_p"] = float(sw.pvalue) if sw is not None else None
        except Exception:
            st["subject_level_wilcoxon_p"] = None
        ttim = {}
        for arm in ("official", "tool"):
            ar = [r for r in corpus[tname] if r.get("arm") == arm and r.get("status") == "ok"]
            if not ar:
                continue
            ttim[arm] = {
                "n_runs": len(ar),
                "elapsed_sec_mean": float(np.mean([r["elapsed_sec"] for r in ar])),
                "elapsed_sec_median": float(np.median([r["elapsed_sec"] for r in ar])),
                "elapsed_sec_sum": float(np.sum([r["elapsed_sec"] for r in ar])),
                "n_requested_mean": float(np.mean([r["n_requested"] for r in ar])),
                "n_computed_mean": float(np.mean([r["n_computed_montages"] for r in ar])),
                "n_cache_hits_mean": float(np.mean([r["n_cache_hits"] for r in ar])),
                "n_duplicates_mean": float(np.mean([r["n_duplicates"] for r in ar])),
                "best_gen_mean": float(np.mean([r["best_gen"] for r in ar])),
                "best_initial_mean": float(np.mean([r["best_initial_fitness"] for r in ar])),
                "best_alltime_mean": float(np.mean([r["best_alltime_fitness"] for r in ar])),
                "best_lastgen_mean": float(np.mean([r["best_lastgen_fitness"] for r in ar])),
                "max_ti_roi_mean": float(np.mean([r["best_alltime_max_ti_roi"] for r in ar])),
                "n_currents_passing_mean": float(np.mean([r["best_alltime_n_currents_passing"] for r in ar])),
            }
        timing[tname] = ttim
        metric_stats = {}
        for mname, ok_, tk_ in (("e_roi", "official_e_roi", "tool_e_roi"),
                                ("coverage", "official_coverage", "tool_coverage"),
                                ("v_off_vox", "official_v_off_vox", "tool_v_off_vox")):
            if not pairs or any(p.get(ok_) is None or p.get(tk_) is None for p in pairs):
                continue
            mo = np.array([p[ok_] for p in pairs], dtype=np.float64)
            mt = np.array([p[tk_] for p in pairs], dtype=np.float64)
            ms = _paired_stats(np, stats, mo, mt, boot_seed + len(tname) + sum(map(ord, mname)), n_boot)
            sub_mo, sub_mt = [], []
            for sid in sids:
                sub = [p for p in pairs if p["sid"] == sid]
                if not sub:
                    continue
                sub_mo.append(np.mean([p[ok_] for p in sub]))
                sub_mt.append(np.mean([p[tk_] for p in sub]))
            sd = np.array(sub_mt) - np.array(sub_mo)
            ms["subject_level_diff_mean"] = float(sd.mean()) if len(sd) else None
            ms["subject_level_tool_wins"] = int((sd > 1e-12).sum())
            ms["subject_level_official_wins"] = int((sd < -1e-12).sum())
            try:
                sw = stats.wilcoxon(sd[np.abs(sd) > 1e-12]) if np.any(np.abs(sd) > 1e-12) else None
                ms["subject_level_wilcoxon_p"] = float(sw.pvalue) if sw is not None else None
            except Exception:
                ms["subject_level_wilcoxon_p"] = None
            metric_stats[mname] = ms
        target_summaries[tname] = {
            "target": tname, "kind": meta.get("kind", ""),
            "description": meta.get("description", ""),
            "roi_labels": meta.get("roi_labels"),
            "stats": st, "metric_stats": metric_stats, "timing": ttim,
        }

    write_csv(os.path.join(out_dir, "paired_runs.csv"), paired)
    write_csv(os.path.join(out_dir, "group_summary_per_subject.csv"), group_rows)

    macro = {}
    if group_rows:
        sub_o_macro, sub_t_macro = {}, {}
        for r in group_rows:
            sub_o_macro.setdefault(r["sid"], []).append(r["official_mean"])
            sub_t_macro.setdefault(r["sid"], []).append(r["tool_mean"])
        common = [s for s in sids if s in sub_o_macro and s in sub_t_macro]
        mo = np.array([np.mean(sub_o_macro[s]) for s in common])
        mt = np.array([np.mean(sub_t_macro[s]) for s in common])
        macro = _paired_stats(np, stats, mo, mt, boot_seed + 999, n_boot)
        macro["n_subjects"] = len(common)
        po = np.array([p["official_fitness"] for p in paired])
        pt = np.array([p["tool_fitness"] for p in paired])
        macro["pooled_runs_official_mean"] = float(po.mean())
        macro["pooled_runs_tool_mean"] = float(pt.mean())
        macro["pooled_runs_diff_mean"] = float((pt - po).mean())
        macro["pooled_runs_tool_wins"] = int(((pt - po) > 1e-12).sum())
        macro["pooled_runs_official_wins"] = int(((pt - po) < -1e-12).sum())
        macro["pooled_runs_ties"] = int((np.abs(pt - po) <= 1e-12).sum())
        macro["metric_stats"] = {}
        for mname, ok_, tk_ in (("e_roi", "official_e_roi", "tool_e_roi"),
                                ("coverage", "official_coverage", "tool_coverage"),
                                ("v_off_vox", "official_v_off_vox", "tool_v_off_vox")):
            if not paired or any(p.get(ok_) is None or p.get(tk_) is None for p in paired):
                continue
            so_m, st_m = {}, {}
            for p in paired:
                so_m.setdefault(p["sid"], []).append(p[ok_])
                st_m.setdefault(p["sid"], []).append(p[tk_])
            common_m = [s for s in common if s in so_m and s in st_m]
            if not common_m:
                continue
            mo_m = np.array([np.mean(so_m[s]) for s in common_m], dtype=np.float64)
            mt_m = np.array([np.mean(st_m[s]) for s in common_m], dtype=np.float64)
            ms = _paired_stats(np, stats, mo_m, mt_m,
                               boot_seed + 1999 + sum(map(ord, mname)), n_boot)
            ms["n_subjects"] = len(common_m)
            po_m = np.array([p[ok_] for p in paired], dtype=np.float64)
            pt_m = np.array([p[tk_] for p in paired], dtype=np.float64)
            ms["pooled_runs_official_mean"] = float(po_m.mean())
            ms["pooled_runs_tool_mean"] = float(pt_m.mean())
            ms["pooled_runs_diff_mean"] = float((pt_m - po_m).mean())
            macro["metric_stats"][mname] = ms

    # convergence curves
    curve_rows = []
    for tname in target_names:
        hdir = os.path.join(results_dir, tname, "history")
        if not os.path.isdir(hdir):
            continue
        byarm = {"official": {}, "tool": {}}
        for fn in os.listdir(hdir):
            if not fn.endswith(".csv"):
                continue
            arm = "official" if "_official_" in fn else ("tool" if "_tool_" in fn else None)
            if not arm:
                continue
            for r in read_csv(os.path.join(hdir, fn)):
                g = int(float(r["generation"]))
                byarm[arm].setdefault(g, []).append(float(r["best_fitness"]))
        for g in sorted(set(byarm["official"]) | set(byarm["tool"])):
            row = {"target": tname, "generation": g}
            for arm in ("official", "tool"):
                vals = byarm[arm].get(g, [])
                row[f"{arm}_n"] = len(vals)
                row[f"{arm}_mean"] = float(np.mean(vals)) if vals else None
                row[f"{arm}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            curve_rows.append(row)
    if curve_rows:
        write_csv(os.path.join(out_dir, "convergence_curve_mean.csv"), curve_rows)

    summary = {
        "schema": "ti_planner.official_summary.v1",
        "results_dir": os.path.abspath(results_dir),
        "n_rows_total": len(all_rows), "n_ok_rows": len(ok),
        "n_paired_runs": len(paired), "n_subjects": len(sids),
        "targets_present": list(target_summaries.keys()),
        "target_summaries": target_summaries,
        "macro_subject_level": macro,
    }
    write_json(os.path.join(out_dir, "official_summary.json"), summary)

    md = ["# Official GA vs ti-planner GA — paired comparison\n",
          f"- paired seed runs: {len(paired)}; subjects: {len(sids)}",
          "- metric: official fitness = (roi_mean / sum_{other AAL labels} region_mean) * 10000, higher is better; 2 mA, 21 current pairs, max ROI TI >= 0.2 V/m rule\n",
          "## Per-target paired results\n",
          "| target | kind | n pairs | official mean ± sd | tool mean ± sd | diff (tool-official) | 95% bootstrap CI | tool wins | official wins | ties | Wilcoxon p | paired t p | subject-level tool wins |",
          "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for tname, ts in target_summaries.items():
        s = ts["stats"]
        ci = s["diff_bootstrap_95ci"]
        md.append(f"| {tname} | {ts.get('kind','')} | {s['n']} | "
                  f"{s['official_mean']:.2f} ± {s['official_std']:.2f} | "
                  f"{s['tool_mean']:.2f} ± {s['tool_std']:.2f} | "
                  f"{s['diff_mean']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                  f"{s['tool_wins']} | {s['official_wins']} | {s['ties']} | "
                  f"{s['wilcoxon_p'] if s['wilcoxon_p'] is not None else float('nan'):.3g} | "
                  f"{s['paired_t_p'] if s['paired_t_p'] is not None else float('nan'):.3g} | "
                  f"{s['subject_level_tool_wins']}/{len([g for g in group_rows if g['target']==tname])} |")
    if macro:
        ci = macro["diff_bootstrap_95ci"]
        md.append("\n## Subject-level macro across targets\n")
        md.append(f"- official mean {macro['official_mean']:.2f} ± {macro['official_std']:.2f}; "
                  f"tool mean {macro['tool_mean']:.2f} ± {macro['tool_std']:.2f}; "
                  f"diff {macro['diff_mean']:+.2f} (95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}])")
        md.append(f"- subject wins tool/official/ties: {macro['tool_wins']}/{macro['official_wins']}/{macro['ties']}; "
                  f"Wilcoxon p={macro['wilcoxon_p']}; paired t p={macro['paired_t_p']}; Cohen d={macro['cohen_d_paired']}")
        md.append(f"- pooled descriptive over paired runs: official {macro['pooled_runs_official_mean']:.2f}, "
                  f"tool {macro['pooled_runs_tool_mean']:.2f}, diff {macro['pooled_runs_diff_mean']:+.2f}, "
                  f"wins tool/official/ties {macro['pooled_runs_tool_wins']}/{macro['pooled_runs_official_wins']}/{macro['pooled_runs_ties']}")
    if any(ts.get("metric_stats") for ts in target_summaries.values()):
        md.append("\n## Tool-style metrics at the selected best solution\n")
        md.append("- E_ROI = mean TI over ROI voxels (= roi_mean); coverage = fraction of ROI voxels with TI >= threshold; "
                  "V_off_vox = #(non-ROI GM voxels with TI >= threshold) / n_vox_total (same definition as original ti-planner)\n")
        md.append("| metric | target | n | official mean ± sd | tool mean ± sd | diff (tool-official) | 95% bootstrap CI | tool wins | official wins | ties | Wilcoxon p | subject wins tool/off |")
        md.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for mname in ("e_roi", "coverage", "v_off_vox"):
            for tname, ts in target_summaries.items():
                s = ts.get("metric_stats", {}).get(mname)
                if not s:
                    continue
                ci = s["diff_bootstrap_95ci"]
                md.append(f"| {mname} | {tname} | {s['n']} | "
                          f"{s['official_mean']:.4f} ± {s['official_std']:.4f} | "
                          f"{s['tool_mean']:.4f} ± {s['tool_std']:.4f} | "
                          f"{s['diff_mean']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                          f"{s['tool_wins']} | {s['official_wins']} | {s['ties']} | "
                          f"{s['wilcoxon_p'] if s['wilcoxon_p'] is not None else float('nan'):.3g} | "
                          f"{s['subject_level_tool_wins']}/{s['subject_level_tool_wins'] + s['subject_level_official_wins']} |")
        mm = macro.get("metric_stats", {}) if macro else {}
        if mm:
            md.append("\n### Subject-level macro for tool-style metrics\n")
            for mname in ("e_roi", "coverage", "v_off_vox"):
                s = mm.get(mname)
                if not s:
                    continue
                ci = s["diff_bootstrap_95ci"]
                md.append(f"- {mname}: official {s['official_mean']:.4f} ± {s['official_std']:.4f}, "
                          f"tool {s['tool_mean']:.4f} ± {s['tool_std']:.4f}, "
                          f"diff {s['diff_mean']:+.4f} (95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]), "
                          f"subject wins tool/official {s['tool_wins']}/{s['official_wins']}, "
                          f"Wilcoxon p={s['wilcoxon_p']}, paired t p={s['paired_t_p']}")
    md.append("\n## Per-target timing / effort\n")
    md.append("| target | arm | runs | elapsed mean (s) | elapsed median (s) | requested | computed | cache hits | duplicates | best gen mean |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tname, ts in target_summaries.items():
        for arm in ("official", "tool"):
            x = ts["timing"].get(arm)
            if x:
                md.append(f"| {tname} | {arm} | {x['n_runs']} | {x['elapsed_sec_mean']:.2f} | "
                          f"{x['elapsed_sec_median']:.2f} | {x['n_requested_mean']:.1f} | "
                          f"{x['n_computed_mean']:.1f} | {x['n_cache_hits_mean']:.1f} | "
                          f"{x['n_duplicates_mean']:.1f} | {x['best_gen_mean']:.1f} |")
    md.append("\n## Per-target per-subject paired means\n")
    for tname in target_names:
        gs = [g for g in group_rows if g["target"] == tname]
        if not gs:
            continue
        md.append(f"\n### {tname}\n")
        md.append("| sid | n | official mean ± sd | tool mean ± sd | diff | tool wins | official wins | official t(s) | tool t(s) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in gs:
            md.append(f"| {g['sid']} | {g['n_seeds']} | {g['official_mean']:.2f} ± {g['official_std']:.2f} | "
                      f"{g['tool_mean']:.2f} ± {g['tool_std']:.2f} | {g['diff_tool_minus_official_mean']:+.2f} | "
                      f"{g['tool_wins']} | {g['official_wins']} | {g['official_elapsed_mean']:.2f} | {g['tool_elapsed_mean']:.2f} |")
    with open(os.path.join(out_dir, "official_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return summary
