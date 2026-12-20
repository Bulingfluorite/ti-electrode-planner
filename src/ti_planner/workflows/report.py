# -*- coding: utf-8 -*-
"""Generate a compact Markdown report from GA / saturation outputs."""
from __future__ import annotations

import json
import os
import time

from ..core.io_utils import ensure_dir, read_csv


def collect_ga_rows(root: str) -> list[dict]:
    out = []
    if not root or not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        if "stage2_case_best.csv" in filenames or "stage2_meta.json" in filenames:
            s2meta = os.path.join(dirpath, "stage2_meta.json")
            s2best = os.path.join(dirpath, "stage2_case_best.csv")
            s1meta = os.path.join(os.path.dirname(dirpath), "stage1_meta.json")
            if not os.path.exists(s2meta):
                continue
            meta = json.load(open(s2meta, encoding="utf-8"))
            best = read_csv(s2best)[0] if os.path.exists(s2best) else (meta.get("best") or {})
            s1 = json.load(open(s1meta, encoding="utf-8")) if os.path.exists(s1meta) else {}
            case_root = os.path.dirname(dirpath)
            if os.path.basename(case_root).startswith("round_"):
                case_root = os.path.dirname(case_root)
            summary = {}
            sc_path = os.path.join(case_root, "case_summary.json")
            if os.path.exists(sc_path):
                try:
                    summary = json.load(open(sc_path, encoding="utf-8"))
                except Exception:
                    summary = {}
            conv = summary.get("convergence") or {}
            out.append({
                "sid": meta.get("sid"), "target": meta.get("target"),
                "dose": meta.get("itotal_mA"), "pattern": meta.get("pattern"),
                "best_score": best.get("score"), "coverage": best.get("coverage"),
                "e_roi": best.get("e_roi"), "v_off_vox": best.get("v_off_vox"),
                "v_off_surf": best.get("v_off_surf"), "elec4": best.get("elec4"),
                "stop_gen_mean": (s1.get("early_stop_summary") or {}).get("mean_stop_generation"),
                "n_stopped_early": (s1.get("early_stop_summary") or {}).get("n_seeds_stopped_early"),
                "stage1_elapsed_sec": s1.get("elapsed_sec"),
                "stage2_elapsed_sec": meta.get("elapsed_sec"),
                "total_elapsed_sec": summary.get("total_elapsed_sec"),
                "rounds_run": summary.get("rounds_run"),
                "saturation_value": conv.get("fixed_total_saturation_value"),
                "saturation_generation": conv.get("generation_saturation_generation"),
                "saturation_step_mA": conv.get("saturation_step_mA"),
                "dir": case_root,
            })
    return sorted(out, key=lambda r: (str(r["sid"]), str(r["target"]), float(r["dose"] or 0), str(r["pattern"])))


def build_report(workspace: str, ga_root: str | None = None, saturation_root: str | None = None,
                 out_path: str | None = None) -> str:
    ga_root = ga_root or os.path.join(workspace, "ga")
    saturation_root = saturation_root or os.path.join(workspace, "saturation")
    rows = collect_ga_rows(ga_root)
    sat_rows = []
    if os.path.isdir(saturation_root):
        for dirpath, _, filenames in os.walk(saturation_root):
            if "saturation.json" in filenames:
                try:
                    sat_rows.append(json.load(open(os.path.join(dirpath, "saturation.json"), encoding="utf-8")))
                except Exception:
                    pass
    lines = ["# ti-planner 实验报告", "",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"- workspace：`{workspace}`", ""]
    lines += ["## 1. GA + Stage2 结果（最优个体）", ""]
    if rows:
        lines += ["| sid | target | dose(mA) | pattern | score | coverage | E_ROI | V_off_vox | V_off_surf | 早停均代 | 早停seed数 | 轮数 | 饱和代 | 饱和步长(mA) | 总耗时(s) |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            def fmt(x, n=4):
                try:
                    return f"{float(x):.{n}f}"
                except Exception:
                    return "—" if x is None else str(x)
            lines.append(
                f"| {r['sid']} | {r['target']} | {fmt(r['dose'],0)} | {r['pattern']} | "
                f"{fmt(r['best_score'])} | {fmt(r['coverage'])} | {fmt(r['e_roi'])} | "
                f"{fmt(r['v_off_vox'])} | {fmt(r['v_off_surf'])} | "
                f"{fmt(r['stop_gen_mean'],2)} | {r['n_stopped_early'] if r['n_stopped_early'] is not None else '—'} | "
                f"{r.get('rounds_run') if r.get('rounds_run') is not None else '—'} | "
                f"{r.get('saturation_generation') if r.get('saturation_generation') is not None else '—'} | "
                f"{fmt(r.get('saturation_step_mA'),4) if r.get('saturation_step_mA') is not None else '—'} | "
                f"{fmt(r.get('total_elapsed_sec'),1) if r.get('total_elapsed_sec') is not None else '—'} |")
    else:
        lines.append("暂无 GA/Stage2 结果。")
    lines += ["", "## 2. 饱和测试与早停目标", ""]
    if sat_rows:
        lines += ["| sid | target | metric | 饱和值 | 饱和电流(mA) | 早停目标 | 早停比例 | 拟合模型 |",
                  "|---|---|---|---:|---:|---:|---:|---|"]
        for s in sat_rows:
            fit = s.get("fit") or {}
            lines.append(
                f"| {s.get('sid')} | {s.get('target')} | {s.get('metric')} | "
                f"{float(s.get('saturation_value', 0)):.4f} | {s.get('saturation_current_mA')} | "
                f"{float(s.get('early_stop_target', 0)):.4f} | {s.get('early_stop_ratio')} | "
                f"{fit.get('model', '')} |")
    else:
        lines.append("暂无饱和测试结果。")
    text = "\n".join(lines) + "\n"
    if out_path:
        ensure_dir(os.path.dirname(os.path.abspath(out_path)))
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def run_report(args) -> int:
    out = args.out or os.path.join(args.workspace or "ti_workspace", "reports", "summary.md")
    text = build_report(args.workspace or "ti_workspace", getattr(args, "ga_root", None),
                        getattr(args, "saturation_root", None), out)
    print(f"wrote {out}")
    if getattr(args, "print_stdout", False):
        print(text)
    return 0
