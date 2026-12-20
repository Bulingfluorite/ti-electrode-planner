# -*- coding: utf-8 -*-
"""Staged workflow orchestrator and paired analysis for the full planner.

Phases:
  reuse-baselines copy raw 75-electrode prior 4mA / control 8mA GA CSV outputs
                  from a read-only v3 workspace (format unchanged) into the v4
                  workspace (no derived files copied)
  prior           P1  4 mA prior/control baseline (Stage1-only, 75 original, pattern=any, ga21)
  infer-zones     P2a infer-prior --phase zones    -> zones_v4.json + zones_v4_subject/*.json
  infer-patterns  P2b infer-prior --phase patterns -> patterns_v4.json
  dense           P3  generate-dense (v4 zone-aware, Q=12/target)
  leadfield       P4  prep-leadfield per subject (v4 dense config)
  control         P5  8 mA control (4 mA control is the prior baseline, never re-run)
  experimental    P6  Stage1 + Stage2-adaptive for 4/8 mA with target_dense pool,
                      pattern=prior_v4 + patterns_v4 allowed zone occupancy
  analyze         P7  paired analysis + v4 zone occupancy / feasibility / dense usage audits
  all             prior -> infer-zones -> infer-patterns -> dense -> leadfield -> control -> experimental -> analyze
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict

from ..core.config import load_config
from ..core.io_utils import ensure_dir, read_csv, write_csv, write_json

SEED_BASE = 20261218
SEED_FORMULA = ("seed = 20261218 + 1000*case_idx + 17*seed_index; "
                "case_idx = ((sid_idx*6 + target_idx)*2 + dose_idx); dose_idx: 4mA->0, 8mA->1")
GA_SPEC = {"pop": 100, "gens": 26, "rounds": 1, "mutation": 0.4, "elite": 0.05,
           "crossover": 0.5, "parents": 0.2, "early_stop": False,
           "auto_gens": False, "auto_rounds": False}
PROTOCOL_ID = "ti_planner.experiment.v4"
SNAPSHOT_SCHEMA = "ti_planner.protocol_snapshot.v4"
ANALYSIS_SCHEMA = "ti_planner.analysis.v4"
COMPARISON_SCHEMA = "ti_planner.comparison.v4_vs_v3.v1"

CODE_MODIFICATION_SUMMARY = [
    "planning/patterns.py: ZonePatternSpec / parse_zone_patterns / normalize_zone_patterns / feasible_zone_patterns / zone_pattern_code / patterns JSON loader",
    "planning/prior.py: per-target zones (Procrustes + independent weighted KMeans, deep K=4, shallow K=2) and occupancy-pattern inference with fallbacks",
    "planning/dense.py: zone-aware dense configuration with per-zone anchors/quotas/capacity assertions and per-zone controls",
    "optimization/ga.py: zone occupancy operators, zone CSV/meta annotations, --pattern prior_v4 --patterns-v4/--allowed-zone-patterns",
    "leadfield/features.py and leadfield/prepare.py: dense configuration validation and dense_zone_ids attribute",
    "workflows/experiment.py: full workflow orchestrator, protocol snapshot, paired analysis and zone/feasibility/dense-usage audits",
]

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.dirname(_PACKAGE_DIR)
_REPO_DIR = os.path.dirname(_SRC_DIR)

V3_DERIVED_HINT = (
    "v3 派生格式已直接替换，请用 v4 prior/dense 管线重新生成 "
    "(infer-prior --phase zones/patterns -> generate-dense -> experiment-v4)；"
    "建议新建 v4 workspace，不要复用 v3 的 hotspots_v2/patterns_v2/旧 dense/leadfield/experimental"
)


def _parse_list(text, cast=str):
    return [cast(x.strip()) for x in str(text or "").split(",") if x.strip()]


def _status_path(case_dir: str) -> str:
    return os.path.join(case_dir, "run_status.json")


def _case_is_done(case_dir: str, experimental: bool = False, seeds: int | None = None) -> bool:
    if not os.path.isdir(case_dir):
        return False
    sp = _status_path(case_dir)
    if os.path.exists(sp):
        try:
            with open(sp, encoding="utf-8") as f:
                st = json.load(f)
            if st.get("status") != "ok":
                return False
        except Exception:
            return False
        return True
    req = ["stage1_population.csv", "stage1_history.csv", "stage1_best.csv", "stage1_meta.json"]
    if experimental:
        req += [os.path.join("stage2", "stage2_meta.json"),
                os.path.join("stage2", "stage2_per_montage.csv")]
    if not all(os.path.exists(os.path.join(case_dir, r)) for r in req):
        return False
    try:
        with open(os.path.join(case_dir, "stage1_meta.json"), encoding="utf-8") as f:
            s1 = json.load(f)
        if seeds is not None:
            n_seeds = int(s1.get("n_seeds", len(s1.get("seed_indices", [])) or 0))
            if n_seeds != int(seeds):
                return False
            if "n_final_population_rows" in s1 and int(s1["n_final_population_rows"]) != int(seeds) * 100:
                return False
        if experimental:
            if s1.get("pattern_mode") != "zone_occupancy" or s1.get("pattern") != "prior_v4":
                return False
            with open(os.path.join(case_dir, "stage2", "stage2_meta.json"), encoding="utf-8") as f:
                s2 = json.load(f)
            if s2.get("schema") != "ti_planner.stage2.adaptive.v1":
                return False
            if not s2.get("final_best"):
                return False
    except Exception:
        return False
    return True


def _dense_cfg_covers_targets(dense_cfg_path: str, targets: list[str]) -> bool:
    if not os.path.exists(dense_cfg_path):
        return False
    try:
        with open(dense_cfg_path, encoding="utf-8") as f:
            dc = json.load(f)
        if dc.get("schema") != "ti_planner.dense.v4":
            return False
        tmap = dc.get("targets", {})
        return all(t in tmap and tmap[t].get("dense_target_ids") and tmap[t].get("zones")
                   for t in targets)
    except Exception:
        return False


def _leadfield_ready(lf_dir: str, dense_cfg_path: str) -> bool:
    ext = os.path.join(lf_dir, "ext_voxel.h5")
    if not (os.path.exists(ext) and os.path.exists(os.path.join(lf_dir, "prep_summary.json"))):
        return False
    if not _dense_cfg_covers_targets(dense_cfg_path, []):
        return False
    try:
        import h5py
        with open(dense_cfg_path, encoding="utf-8") as f:
            dc = json.load(f)
        if dc.get("schema") != "ti_planner.dense.v4":
            return False
        exp_ids = dc.get("dense_ids") or [int(e["eid"]) for e in dc.get("electrodes", [])
                                          if int(e.get("is_dense", 0))]
        with h5py.File(ext, "r") as h:
            got = [int(x) for x in h.attrs.get("dense_eids", [])]
        return got == [int(x) for x in exp_ids]
    except Exception:
        return False


def _write_status(case_dir: str, status: str, rc: int, cmd: list[str], elapsed: float):
    ensure_dir(case_dir)
    write_json(_status_path(case_dir), {
        "status": status, "rc": int(rc), "cmd": " ".join(shlex.quote(str(x)) for x in cmd),
        "elapsed_sec": round(elapsed, 3), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


def _git_hash(tool_root: str) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tool_root,
                                      stderr=subprocess.DEVNULL, text=True).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _sha256_file(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def _load_json_if(path: str):
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                return json.load(f)
    except Exception:
        return None
    return None


def _check_v3_derived(ws: str):
    bad = []
    for name in ("hotspots_v2.json", "patterns_v2.json"):
        p = os.path.join(ws, "prior", name)
        if os.path.exists(p):
            bad.append(p)
    for name in ("hotspots_v2_subject",):
        p = os.path.join(ws, "prior", name)
        if os.path.isdir(p):
            bad.append(p)
    dense_root = os.path.join(ws, "dense")
    if os.path.isdir(dense_root):
        for sid in sorted(os.listdir(dense_root)):
            dp = os.path.join(dense_root, sid, f"ALL_{sid}_dense_config.json")
            if os.path.exists(dp):
                d = _load_json_if(dp)
                if not isinstance(d, dict) or d.get("schema") != "ti_planner.dense.v4":
                    bad.append(dp)
    if bad:
        raise ValueError(
            f"workspace {ws} contains v3 derived artifacts ({', '.join(bad[:5])}"
            f"{' ...' if len(bad) > 5 else ''}); {V3_DERIVED_HINT}")


def _write_protocol_snapshot(ws: str, cfg_path: str, raw_cfg: dict, cfg: dict,
                             sids: list[str], targets: list[str], doses: list[float],
                             seeds: int):
    zones = _load_json_if(os.path.join(ws, "prior", "zones_v4.json"))
    patterns = _load_json_if(os.path.join(ws, "prior", "patterns_v4.json"))
    dense_root = os.path.join(ws, "dense")
    dense_summary = []
    if os.path.isdir(dense_root):
        for sid in sorted(os.listdir(dense_root)):
            dp = os.path.join(dense_root, sid, f"ALL_{sid}_dense_config.json")
            if os.path.exists(dp):
                d = _load_json_if(dp) or {}
                dense_summary.append({
                    "sid": sid, "path": dp, "sha256": _sha256_file(dp),
                    "schema": d.get("schema"),
                    "dense_total_per_target": d.get("dense_total_per_target"),
                    "n_dense_total": d.get("n_dense_total"),
                    "targets": {t: {
                        "zone_scope": tc.get("zone_scope"),
                        "quotas": [z.get("quota") for z in tc.get("zones", [])],
                        "control_modes_by_zone": tc.get("control_modes_by_zone"),
                    } for t, tc in (d.get("targets") or {}).items()},
                })
    snap = {
        "schema": SNAPSHOT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_hash": _git_hash(_REPO_DIR),
        "config_path": os.path.abspath(cfg_path),
        "config": raw_cfg,
        "resolved_config_paths": cfg.get("paths", {}),
        "subjects": sids,
        "target_order": targets,
        "doses_mA": doses,
        "seeds": int(seeds),
        "seed_base": SEED_BASE,
        "seed_formula": SEED_FORMULA,
        "ga_stage": GA_SPEC,
        "decisions": {
            "D1": "B (six independent per-target scopes; deep each K=4, shallow each K=2)",
            "D2": "A (fixed zone order count-only occupancy; sum==4)",
            "D3": "A (seed_count>=4, coverage>=80%, max 6 min 1)",
            "D4": "A (deep occupied_zones>=3)",
            "D5": "A (shallow keeps 40)",
            "D6": "A (dense_total_per_target=12, zone-mass allocation, anchors per zone)",
            "D7": "B (direct v3->v4 format replacement)",
            "D8": "A (cohort default; single-subject unstable fallback)",
        },
        "run_matrix": {
            "prior_and_control_4mA": len(sids) * len(targets) * int(seeds),
            "control_8mA": len(sids) * len(targets) * int(seeds),
            "experimental_4mA": len(sids) * len(targets) * int(seeds),
            "experimental_8mA": len(sids) * len(targets) * int(seeds),
        },
        "code_modification_summary": CODE_MODIFICATION_SUMMARY,
        "zones_v4_snapshot": zones,
        "patterns_v4_snapshot": patterns,
        "dense_v4_summary": dense_summary,
        "n_vox_note": "per-subject n_vox_total = E.shape[1] = len(labels); 559053=85475",
    }
    write_json(os.path.join(ws, "protocol_v4.json"), snap)


def _base_cmd():
    env = os.environ.copy()
    env["PYTHONPATH"] = _SRC_DIR + os.pathsep + env.get("PYTHONPATH", "")
    return [sys.executable, "-m", "ti_planner"], env


def _label_npz(cfg: dict, sid: str) -> str:
    lr = cfg.get("paths", {}).get("label_root", "")
    return os.path.join(lr, f"{sid}_aal3v1.npz") if lr else ""


def _run_ga_cmd(base, ws, cfg_path, cfg, sid, target, dose, out_dir, pool, region,
                pattern, extra_args, device, seeds=8):
    label = _label_npz(cfg, sid)
    cmd = list(base) + [
        "run-ga", "--workspace", ws, "--config", cfg_path,
        "--sid", str(sid), "--target", str(target), "--itotal", str(float(dose)),
        "--pool", pool, "--region", region, "--pattern", pattern,
        "--seeds", str(int(seeds)), "--gens", "26", "--rounds", "1",
        "--eval-bed", "aal3v1", "--device", device, "--out-dir", out_dir,
    ]
    if label:
        cmd += ["--labels-npz", label]
    cmd += list(extra_args)
    return cmd


def _patterns_ready(path: str, sids: list[str], targets: list[str]) -> bool:
    d = _load_json_if(path)
    if not isinstance(d, dict) or d.get("schema") != "ti_planner.patterns.v4":
        return False
    tm = d.get("targets", {})
    return all(f"{s}|{t}" in tm for s in sids for t in targets)


def _zones_ready(ws: str, sids: list[str]) -> bool:
    zp = os.path.join(ws, "prior", "zones_v4.json")
    d = _load_json_if(zp)
    if not isinstance(d, dict) or d.get("schema") != "ti_planner.zones.v4":
        return False
    return all(os.path.exists(os.path.join(ws, "prior", "zones_v4_subject", f"{s}.json"))
               for s in sids)


def build_phase_commands(phase: str, ws: str, cfg_path: str, raw_cfg: dict, cfg: dict,
                         sids: list[str], targets: list[str], doses: list[float],
                         seeds: int, device: str, cpus: int, resume: bool,
                         prior_dir: str, control_dir: str, patterns_v4: str,
                         dry_run: bool, extra_voxel_rois: str = "",
                         dense_total_per_target: int = 12,
                         leadfield_mode: str = "all"):
    """Return list of command job dicts for one orchestration phase (non-all)."""
    base, env = _base_cmd()
    jobs = []
    out_prior = os.path.join(ws, "prior")
    dense_dir = os.path.join(ws, "dense")
    lf_root = os.path.join(ws, "leadfield")
    control_root = control_dir or os.path.join(ws, "control", "ga")
    exp_root = os.path.join(ws, "experimental", "ga")

    if phase in ("prior", "control", "experimental"):
        for sid in sids:
            for target in targets:
                if phase == "prior":
                    dose_iter = [4.0]
                else:
                    dose_iter = list(doses)
                for dose in dose_iter:
                    if phase == "prior":
                        case_dir = os.path.join(prior_dir, str(sid), str(target), "4mA", "any")
                    elif phase == "control":
                        if abs(dose - 4.0) <= 1e-9:
                            continue
                        case_dir = os.path.join(control_root, str(sid), str(target),
                                                f"{int(round(dose))}mA", "any")
                    else:
                        case_dir = os.path.join(exp_root, str(sid), str(target),
                                                f"{int(round(dose))}mA", "prior_v4")
                    if phase == "experimental":
                        dense_cfg = os.path.join(dense_dir, str(sid), f"ALL_{sid}_dense_config.json")
                        voxel = os.path.join(lf_root, str(sid), "ext_voxel.h5")
                        cmd = list(base) + [
                            "run-ga", "--workspace", ws, "--config", cfg_path,
                            "--sid", str(sid), "--target", str(target),
                            "--itotal", str(float(dose)),
                            "--dense-config", dense_cfg,
                            "--pool", "target_dense",
                            "--pattern", "prior_v4",
                            "--patterns-v4", patterns_v4,
                            "--seeds", str(int(seeds)), "--gens", "26", "--rounds", "1",
                            "--eval-bed", "aal3v1", "--voxel", voxel,
                            "--stage1-grid", "ga21", "--stage2-adaptive",
                            "--stage2-gain-tol", "0.015", "--stage2-metric", "e_roi",
                            "--no-convergence", "--device", device, "--out-dir", case_dir,
                        ]
                        label = _label_npz(cfg, sid)
                        if label:
                            cmd += ["--labels-npz", label]
                    else:
                        extra = ["--stage1-only", "--no-convergence", "--stage1-grid", "ga21"]
                        cmd = _run_ga_cmd(base, ws, cfg_path, cfg, sid, target, dose,
                                          case_dir, "original", "none", "any", extra, device,
                                          seeds=seeds)
                    done = ((not dry_run) and resume and _case_is_done(
                        case_dir, experimental=(phase == "experimental"), seeds=seeds))
                    jobs.append({"phase": phase, "label": f"{sid}/{target}/{int(round(dose))}mA",
                                 "cmd": cmd, "out_dir": case_dir, "env": env,
                                 "skip": bool(done)})
        return jobs

    if phase == "infer-zones":
        cmd = list(base) + [
            "infer-prior", "--workspace", ws, "--config", cfg_path,
            "--phase", "zones", "--prior-dir", prior_dir,
            "--out-dir", out_prior,
            "--sids", ",".join(sids), "--targets", ",".join(targets),
        ]
        fr = cfg.get("paths", {}).get("features_root", "")
        if fr:
            cmd += ["--features-root", fr]
        done = (not dry_run) and resume and _zones_ready(ws, sids)
        jobs.append({"phase": phase, "label": "zones", "cmd": cmd, "out_dir": out_prior,
                     "env": env, "skip": bool(done)})
        return jobs

    if phase == "infer-patterns":
        zones = os.path.join(out_prior, "zones_v4.json")
        cmd = list(base) + [
            "infer-prior", "--workspace", ws, "--config", cfg_path,
            "--phase", "patterns", "--zones", zones,
            "--prior-dir", prior_dir, "--out-dir", out_prior,
            "--sids", ",".join(sids), "--targets", ",".join(targets),
        ]
        done = (not dry_run) and resume and _patterns_ready(patterns_v4, sids, targets)
        jobs.append({"phase": phase, "label": "patterns", "cmd": cmd, "out_dir": out_prior,
                     "env": env, "skip": bool(done)})
        return jobs

    if phase == "dense":
        for sid in sids:
            out_dir = os.path.join(dense_dir, str(sid))
            zones = os.path.join(out_prior, "zones_v4_subject", f"{sid}.json")
            cmd = list(base) + [
                "generate-dense", "--workspace", ws, "--config", cfg_path,
                "--sid", str(sid), "--zones", zones, "--patterns", patterns_v4,
                "--target-order", ",".join(targets),
                "--dense-total-per-target", str(int(dense_total_per_target)),
                "--d-min", "15", "--r-band", "30", "--margin", "5",
                "--out-dir", out_dir,
            ]
            done = (not dry_run) and resume and _dense_cfg_covers_targets(
                os.path.join(out_dir, f"ALL_{sid}_dense_config.json"), targets)
            jobs.append({"phase": phase, "label": str(sid), "cmd": cmd,
                         "out_dir": out_dir, "env": env, "skip": bool(done)})
        return jobs

    if phase == "leadfield":
        for sid in sids:
            out_dir = os.path.join(lf_root, str(sid))
            dense_cfg = os.path.join(dense_dir, str(sid), f"ALL_{sid}_dense_config.json")
            cmd = list(base) + [
                "prep-leadfield", "--workspace", ws, "--config", cfg_path,
                "--sid", str(sid), "--dense-config", dense_cfg,
                "--out-dir", out_dir, "--mode", str(leadfield_mode), "--cpus", str(cpus),
            ]
            if extra_voxel_rois:
                cmd += ["--extra-voxel-rois", extra_voxel_rois]
            done = (not dry_run) and resume and _leadfield_ready(out_dir, dense_cfg)
            jobs.append({"phase": phase, "label": str(sid), "cmd": cmd,
                         "out_dir": out_dir, "env": env, "skip": bool(done)})
        return jobs

    raise ValueError(f"unsupported phase {phase!r}")


def _execute_jobs(jobs: list[dict], dry_run: bool, workers: int, log_path: str):
    if dry_run:
        for j in jobs:
            print("[dry-run] " + " ".join(shlex.quote(str(x)) for x in j["cmd"]), flush=True)
        print(f"[experiment-v4] dry-run phase={jobs[0]['phase'] if jobs else 'none'} "
              f"planned_commands={len(jobs)}", flush=True)
        return 0
    ensure_dir(os.path.dirname(os.path.abspath(log_path)))
    todo = [j for j in jobs if not j.get("skip")]
    skipped = len(jobs) - len(todo)
    for j in jobs:
        if j.get("skip"):
            print(f"[experiment-v4] skip done: {j.get('label')}", flush=True)

    def run_one(j):
        ensure_dir(j["out_dir"])
        t0 = time.time()
        per_log = os.path.join(j["out_dir"], "run.log")
        with open(per_log, "a", encoding="utf-8") as lf:
            rc = subprocess.call(j["cmd"], env=j["env"], stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        _write_status(j["out_dir"], "ok" if rc == 0 else "failed", rc, j["cmd"], dt)
        return j, rc, dt

    rc_all = 0
    done = 0
    failed = 0
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(run_one, j) for j in todo]
            for fut in as_completed(futs):
                j, rc, dt = fut.result()
                done += 1
                if rc != 0:
                    rc_all = rc
                    failed += 1
                print(f"[experiment-v4] {j['phase']} {j.get('label')} rc={rc} {dt:.1f}s "
                      f"({done}/{len(todo)})", flush=True)
    print(f"[experiment-v4] phase={jobs[0]['phase'] if jobs else 'none'} "
          f"executed={done} skipped={skipped} failed={failed}", flush=True)
    return rc_all


def _copy_baseline_raw(src_root: str, dst_root: str, dose: float, sids: list[str],
                       targets: list[str], dry: bool) -> list[dict]:
    files = ("stage1_population.csv", "stage1_history.csv", "stage1_best.csv", "stage1_meta.json")
    manifest = []
    if not src_root:
        return manifest
    src_root = os.path.abspath(src_root)
    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"reuse baseline source directory not found: {src_root}")
    tag = f"{int(round(dose))}mA"
    for sid in sids:
        for target in targets:
            rel = os.path.join(str(sid), str(target), tag, "any")
            src_dir = os.path.join(src_root, rel)
            dst_dir = os.path.join(dst_root, rel)
            for fn in files:
                sp = os.path.join(src_dir, fn)
                dp = os.path.join(dst_dir, fn)
                if not os.path.exists(sp):
                    continue
                if dry:
                    print(f"[dry-run] copy {sp} -> {dp}", flush=True)
                    continue
                ensure_dir(dst_dir)
                shutil.copy2(sp, dp)
                manifest.append({"src": sp, "dst": dp, "dose_mA": float(dose)})
    return manifest


def run_experiment_v4(args) -> int:
    ws = os.path.abspath(args.workspace)
    cfg_path = args.config or os.path.join(ws, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"experiment-v4 config not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8-sig") as f:
        raw_cfg = json.load(f)
    cfg = load_config(ws, cfg_path)
    sids = _parse_list(args.sids, str) if getattr(args, "sids", "") else [str(x) for x in cfg.get("subjects", [])]
    targets = _parse_list(args.targets, str) if getattr(args, "targets", "") else [str(x) for x in cfg.get("target_order", [])]
    doses = _parse_list(args.doses, float) if getattr(args, "doses", "") else [4.0, 8.0]
    seeds = int(getattr(args, "seeds", 8))
    device = getattr(args, "device", "cuda") or "cuda"
    cpus = int(getattr(args, "cpus", 6))
    workers = int(getattr(args, "workers", 1) or 1)
    phase = getattr(args, "phase", "all") or "all"
    dry = bool(getattr(args, "dry_run", False))
    resume = bool(getattr(args, "resume", False)) or not bool(getattr(args, "no_resume", False))
    prior_dir = getattr(args, "prior_dir", "") or os.path.join(ws, "prior", "ga")
    control_dir = getattr(args, "control_dir", "") or os.path.join(ws, "control", "ga")
    patterns_v4 = getattr(args, "patterns_v4", "") or os.path.join(ws, "prior", "patterns_v4.json")
    extra_rois = getattr(args, "extra_voxel_rois", "") or ""
    dense_total = int(getattr(args, "dense_total_per_target", 12) or 12)
    leadfield_mode = getattr(args, "leadfield_mode", "all") or "all"
    if leadfield_mode not in ("all", "volume"):
        raise ValueError(f"unsupported leadfield mode {leadfield_mode!r} (use 'all' or 'volume')")
    log_path = os.path.join(ws, "logs", "experiment_v4.log")
    ensure_dir(ws)
    ensure_dir(os.path.join(ws, "logs"))
    _check_v3_derived(ws)

    if phase == "reuse-baselines":
        rp = getattr(args, "reuse_prior_dir", "") or ""
        rc_dir = getattr(args, "reuse_control_dir", "") or ""
        if not rp and not rc_dir:
            raise ValueError("--phase reuse-baselines requires --reuse-prior-dir and/or --reuse-control-dir")
        man_prior = _copy_baseline_raw(rp, prior_dir, 4.0, sids, targets, dry) if rp else []
        has8 = any(abs(d - 8.0) < 1e-9 for d in doses)
        man_ctrl = _copy_baseline_raw(rc_dir, control_dir, 8.0, sids, targets, dry) if (rc_dir and has8) else []
        if dry:
            print(f"[experiment-v4] dry-run phase=reuse-baselines planned_copies="
                  f"{len(man_prior) + len(man_ctrl)} (dry listing may omit counts)", flush=True)
            return 0
        write_json(os.path.join(ws, "reuse_manifest.json"), {
            "schema": "ti_planner.reuse_manifest.v1",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reuse_prior_dir": os.path.abspath(rp) if rp else None,
            "reuse_control_dir": os.path.abspath(rc_dir) if rc_dir else None,
            "sids": sids, "targets": targets, "doses_mA": doses,
            "copied_prior_files": man_prior, "copied_control_files": man_ctrl,
        })
        print(f"[experiment-v4] reuse-baselines copied prior_files={len(man_prior)} "
              f"control_files={len(man_ctrl)} -> {ws}", flush=True)
        return 0

    if not dry:
        _write_protocol_snapshot(ws, cfg_path, raw_cfg, cfg,
                                 [str(x) for x in cfg.get("subjects", [])] or sids,
                                 [str(x) for x in cfg.get("target_order", [])] or targets,
                                 doses, seeds)
    if phase == "analyze":
        if dry:
            print("[dry-run] experiment-v4 analyze paired cases -> "
                  f"{os.path.join(ws, 'analysis')}", flush=True)
            return 0
        rc = analyze_experiment_v4(ws, cfg, sids, targets, doses, seeds,
                                   prior_dir=prior_dir, control_dir=control_dir)
        _write_protocol_snapshot(ws, cfg_path, raw_cfg, cfg,
                                 [str(x) for x in cfg.get("subjects", [])] or sids,
                                 [str(x) for x in cfg.get("target_order", [])] or targets,
                                 doses, seeds)
        return rc
    if phase == "compare-v3":
        v3_ws = getattr(args, "v3_workspace", "") or ""
        if not v3_ws:
            raise ValueError("--phase compare-v3 requires --v3-workspace <v3 workspace>")
        out_dir = os.path.join(ws, "analysis_vs_v3")
        if dry:
            print(f"[dry-run] experiment-v4 compare-v3 paired cases (v4 experimental vs v3 "
                  f"experimental) -> {out_dir} from {os.path.abspath(v3_ws)}", flush=True)
            return 0
        rc_cmp = compare_experiment_v4_to_v3(
            ws=ws, v3_ws=os.path.abspath(v3_ws), sids=sids, targets=targets,
            doses=doses, seeds=seeds, prior_dir=prior_dir, control_dir=control_dir,
            out_dir=out_dir)
        _write_protocol_snapshot(ws, cfg_path, raw_cfg, cfg,
                                 [str(x) for x in cfg.get("subjects", [])] or sids,
                                 [str(x) for x in cfg.get("target_order", [])] or targets,
                                 doses, seeds)
        return rc_cmp
    if phase == "all":
        sequence = ["prior", "infer-zones", "infer-patterns", "dense", "leadfield",
                    "control", "experimental"]
        if dry:
            counts = {}
            total = 0
            for ph in sequence:
                jobs = build_phase_commands(ph, ws, cfg_path, raw_cfg, cfg, sids, targets,
                                            doses, seeds, device, cpus, resume, prior_dir,
                                            control_dir, patterns_v4, dry_run=True,
                                            extra_voxel_rois=extra_rois,
                                            dense_total_per_target=dense_total,
                                            leadfield_mode=leadfield_mode)
                counts[ph] = len(jobs)
                total += len(jobs)
                _execute_jobs(jobs, True, workers, log_path)
            n_sc = len(sids) * len(targets) * seeds
            matrix = {
                "prior_and_control_4mA": n_sc,
                "control_8mA": n_sc if any(abs(d - 8.0) < 1e-9 for d in doses) else 0,
                "experimental_4mA": n_sc if any(abs(d - 4.0) < 1e-9 for d in doses) else 0,
                "experimental_8mA": n_sc if any(abs(d - 8.0) < 1e-9 for d in doses) else 0,
            }
            matrix["unique_total_runs"] = sum(matrix.values())
            print(f"[experiment-v4] dry-run phase=all planned_commands={total} counts={counts}",
                  flush=True)
            print(f"[experiment-v4] run_matrix run_counts={matrix}", flush=True)
            print(f"[dry-run] experiment-v4 analyze paired cases -> {os.path.join(ws, 'analysis')}",
                  flush=True)
            return 0
        rc_all = 0
        for ph in sequence:
            jobs = build_phase_commands(ph, ws, cfg_path, raw_cfg, cfg, sids, targets,
                                        doses, seeds, device, cpus, resume, prior_dir,
                                        control_dir, patterns_v4, dry_run=False,
                                        extra_voxel_rois=extra_rois,
                                        dense_total_per_target=dense_total,
                                        leadfield_mode=leadfield_mode)
            rc = _execute_jobs(jobs, False, workers, log_path)
            if rc != 0:
                rc_all = rc
        rc_a = analyze_experiment_v4(ws, cfg, sids, targets, doses, seeds,
                                     prior_dir=prior_dir, control_dir=control_dir)
        _write_protocol_snapshot(ws, cfg_path, raw_cfg, cfg,
                                 [str(x) for x in cfg.get("subjects", [])] or sids,
                                 [str(x) for x in cfg.get("target_order", [])] or targets,
                                 doses, seeds)
        return rc_all or rc_a
    jobs = build_phase_commands(phase, ws, cfg_path, raw_cfg, cfg, sids, targets,
                                doses, seeds, device, cpus, resume, prior_dir,
                                control_dir, patterns_v4, dry_run=dry,
                                extra_voxel_rois=extra_rois,
                                dense_total_per_target=dense_total,
                                leadfield_mode=leadfield_mode)
    rc = _execute_jobs(jobs, dry, workers, log_path)
    if dry and phase in ("prior", "control"):
        print(f"[experiment-v4] dry-run phase={phase} planned_runs={len(jobs) * seeds} "
              f"(seed-level, {len(jobs)} case commands x {seeds} seeds)", flush=True)
    elif dry and phase == "experimental":
        n4 = sum(1 for j in jobs if os.sep + "4mA" + os.sep in j["out_dir"])
        n8 = sum(1 for j in jobs if os.sep + "8mA" + os.sep in j["out_dir"])
        print(f"[experiment-v4] dry-run phase=experimental planned_runs={(n4 + n8) * seeds} "
              f"(experimental_4mA={n4 * seeds}, experimental_8mA={n8 * seeds}, "
              f"{n4 + n8} case commands x {seeds} seeds)", flush=True)
    if not dry and phase not in ("analyze",):
        _write_protocol_snapshot(ws, cfg_path, raw_cfg, cfg,
                                 [str(x) for x in cfg.get("subjects", [])] or sids,
                                 [str(x) for x in cfg.get("target_order", [])] or targets,
                                 doses, seeds)
    return rc


# --------------------------------------------------------------------------
# P7 paired analysis + v4 audits
# --------------------------------------------------------------------------

def _f(x, default=None):
    try:
        return float(x)
    except Exception:
        return default


def _read_rows(path: str):
    if not os.path.exists(path):
        return None
    try:
        return read_csv(path)
    except Exception:
        return None


def _best_per_seed_stage1(pop_path: str, seeds: int):
    rows = _read_rows(pop_path)
    if rows is None:
        return None
    by_seed = {}
    for r in rows:
        try:
            si = int(round(float(r.get("seed_index"))))
            score = float(r.get("score"))
        except Exception:
            continue
        prev = by_seed.get(si)
        if prev is None or score > prev["score"]:
            by_seed[si] = {"score": score, "e_roi": _f(r.get("e_roi")),
                           "coverage": _f(r.get("coverage")),
                           "v_off_vox": _f(r.get("v_off_vox")), "row": r}
    if not all(s in by_seed for s in range(seeds)):
        return None
    return by_seed


def _stage2_seed_map(per_montage_path: str, seeds: int):
    rows = _read_rows(per_montage_path)
    if rows is None:
        return None
    by_seed = {}
    for r in rows:
        try:
            score = float(r.get("score"))
        except Exception:
            continue
        raw_seeds = r.get("source_seeds", "")
        toks = [x.strip() for x in str(raw_seeds).replace(",", ";").split(";") if x.strip() != ""]
        seed_ids = set()
        for t in toks:
            try:
                seed_ids.add(int(round(float(t))))
            except Exception:
                pass
        metrics = {"score": score, "e_roi": _f(r.get("e_roi")),
                   "coverage": _f(r.get("coverage")),
                   "v_off_vox": _f(r.get("v_off_vox")), "row": r}
        for s in seed_ids:
            prev = by_seed.get(s)
            if prev is None or score > prev["score"]:
                by_seed[s] = metrics
    if not all(s in by_seed for s in range(seeds)):
        return None
    return by_seed


def _mean(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _mean_metric(seed_map, key):
    return _mean([seed_map[s].get(key) for s in sorted(seed_map)])


def _tail_tests(deltas):
    out = {"mean": None, "sd": None, "cohens_d": None,
           "paired_t_stat": None, "paired_t_p": None,
           "wilcoxon_stat": None, "wilcoxon_p": None}
    d = [float(x) for x in deltas if x is not None and abs(float(x)) < 1e30]
    if not d:
        return out
    n = len(d)
    m = sum(d) / n
    sd = statistics.stdev(d) if n > 1 else 0.0
    out["mean"] = m
    out["sd"] = sd
    out["cohens_d"] = (m / sd) if sd > 0 else (0.0 if m == 0 else None)
    try:
        from scipy import stats as _st
        if n >= 2:
            if any(x != 0 for x in d):
                tt = _st.ttest_rel(d, [0.0] * n)
                out["paired_t_stat"] = float(tt.statistic)
                out["paired_t_p"] = float(tt.pvalue)
            else:
                out["paired_t_stat"] = 0.0
                out["paired_t_p"] = 1.0
            if any(x != 0 for x in d):
                try:
                    wx = _st.wilcoxon(d)
                    out["wilcoxon_stat"] = float(wx.statistic)
                    out["wilcoxon_p"] = float(wx.pvalue)
                except Exception:
                    pass
            else:
                out["wilcoxon_p"] = 1.0
    except Exception:
        if n >= 2 and sd > 0:
            t = m / (sd / (n ** 0.5))
            out["paired_t_stat"] = t
            try:
                import math
                out["paired_t_p"] = math.erfc(abs(t) / (2 ** 0.5))
            except Exception:
                pass
    return out


def _bootstrap_ci_subject(delta_by_sid: dict, sid_list: list[str], B: int = 2000,
                          seed: int = SEED_BASE):
    vals_by_sid = {s: [float(x) for x in delta_by_sid.get(s, []) if x is not None]
                   for s in sid_list}
    vals_by_sid = {s: v for s, v in vals_by_sid.items() if v}
    if not vals_by_sid:
        return [None, None]
    subjects = [s for s in sid_list if s in vals_by_sid]
    rng = random.Random(seed)
    means = []
    for _ in range(B):
        chosen = [subjects[rng.randrange(len(subjects))] for _ in range(len(subjects))]
        pool = []
        for s in chosen:
            pool.extend(vals_by_sid[s])
        if pool:
            means.append(sum(pool) / len(pool))
    if not means:
        return [None, None]
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return [float(lo), float(hi)]


def _bh_fdr(pvals):
    idx = [(i, p) for i, p in enumerate(pvals) if p is not None]
    if not idx:
        return [None] * len(pvals)
    idx.sort(key=lambda x: x[1])
    m = len(idx)
    q = [None] * len(pvals)
    running = 1.0
    for rank in range(m, 0, -1):
        i, p = idx[rank - 1]
        val = min(running, p * m / rank)
        running = val
        q[i] = float(val)
    return q


def _two_prop_fmt(x):
    return "" if x is None else f"{x:.10g}"


def _audit_experimental_case(ws: str, sid: str, target: str, dose: float):
    """Pattern feasibility + zone occupancy + dense usage audit for one experimental case."""
    dose_tag = f"{int(round(dose))}mA"
    exp_dir = os.path.join(ws, "experimental", "ga", str(sid), str(target), dose_tag, "prior_v4")
    pop_path = os.path.join(exp_dir, "stage1_population.csv")
    if not os.path.exists(pop_path):
        return None
    rows = _read_rows(pop_path) or []
    dense_path = os.path.join(ws, "dense", str(sid), f"ALL_{sid}_dense_config.json")
    patterns_path = os.path.join(ws, "prior", "patterns_v4.json")
    dense = _load_json_if(dense_path)
    patterns = _load_json_if(patterns_path)
    if not isinstance(dense, dict) or dense.get("schema") != "ti_planner.dense.v4":
        return {"sid": sid, "target": target, "dose_mA": float(dose), "error": "missing/invalid dense v4 config"}
    if not isinstance(patterns, dict) or patterns.get("schema") != "ti_planner.patterns.v4":
        return {"sid": sid, "target": target, "dose_mA": float(dose), "error": "missing/invalid patterns_v4"}
    key = f"{sid}|{target}"
    pat_entry = (patterns.get("targets") or {}).get(key)
    tc = (dense.get("targets") or {}).get(target)
    if pat_entry is None or tc is None:
        return {"sid": sid, "target": target, "dose_mA": float(dose),
                "error": "case missing from patterns_v4 or dense config"}
    allowed = [str(c) for c in pat_entry.get("allowed_zone_patterns", [])]
    zones = sorted(tc.get("zones", []), key=lambda z: int(z.get("zone_idx", 0)))
    n_zones = len(zones)
    zone_order = [z.get("zone_name") for z in zones]
    bg_eids = set()
    for z in zones:
        bg_eids.update(int(e) for e in z.get("background_eids", []))
    sampling_policy = tc.get("sampling_policy")
    eid2zone = {}
    zone_pool_eids = {}
    zone_dense_eids = {}
    zone_capacity = {}
    for z in zones:
        zi = int(z.get("zone_idx", 0))
        pe = [int(e) for e in z.get("zone_pool_eids", [])]
        for e in pe:
            if e in eid2zone:
                return {"sid": sid, "target": target, "dose_mA": float(dose),
                        "error": f"overlapping zone pools at eid {e}"}
            eid2zone[e] = zi
        zone_pool_eids[zi] = pe
        zone_dense_eids[zi] = [int(e) for e in z.get("dense_target_ids", [])]
        zone_capacity[zi] = len(pe)
    pool_eids = list(range(75)) + [int(e) for e in tc.get("dense_target_ids", [])]
    if sorted(eid2zone.keys()) != sorted(pool_eids):
        return {"sid": sid, "target": target, "dose_mA": float(dose),
                "error": "dense zone pools do not cover pool_eids exactly"}
    violations = []
    n_rows = 0
    pat_counts = Counter()
    n_dense_used_list = []
    n_background_list = []
    bg_pattern_counts = Counter()
    for ridx, r in enumerate(rows):
        n_rows += 1
        reasons = []
        try:
            local = [int(float(r.get(k))) for k in ("e0", "e1", "e2", "e3")]
        except Exception:
            local = None
            reasons.append("invalid e0..e3")
        if local is not None:
            if any(x < 0 or x >= len(pool_eids) for x in local):
                reasons.append("pool index out of range")
            if len(set(local)) != 4:
                reasons.append("duplicate electrodes")
            gids = [pool_eids[x] for x in local if 0 <= x < len(pool_eids)]
            if len(gids) != 4:
                reasons.append("cannot map gids")
            else:
                exp_gid = "-".join(str(x) for x in gids)
                if str(r.get("elec4_gid", "")) != exp_gid:
                    reasons.append(f"elec4_gid mismatch ({r.get('elec4_gid')} != {exp_gid})")
                if any(g not in eid2zone for g in gids):
                    reasons.append("electrode not in any zone pool")
                else:
                    zids = [eid2zone[g] for g in gids]
                    counts = [0] * n_zones
                    for z in zids:
                        counts[z] += 1
                    code = "".join(str(c) for c in counts)
                    occ = "-".join(str(c) for c in counts)
                    zids_s = ",".join(str(z) for z in zids)
                    nzu = sum(1 for c in counts if c > 0)
                    pat_counts[code] += 1
                    n_bg = sum(1 for g in gids if g in bg_eids)
                    n_background_list.append(n_bg)
                    if n_bg > 0:
                        bg_pattern_counts[code] += 1
                    if "n_background_used" in r and str(r.get("n_background_used", "")) != "":
                        if str(r.get("n_background_used")) != str(n_bg):
                            reasons.append(
                                f"n_background_used mismatch ({r.get('n_background_used')} != {n_bg})")
                    if str(r.get("zone_pattern", "")) != code:
                        reasons.append(f"zone_pattern mismatch ({r.get('zone_pattern')} != {code})")
                    if str(r.get("zone_occupancy", "")) != occ:
                        reasons.append(f"zone_occupancy mismatch ({r.get('zone_occupancy')} != {occ})")
                    if str(r.get("zone_ids", "")) != zids_s:
                        reasons.append(f"zone_ids mismatch ({r.get('zone_ids')} != {zids_s})")
                    if str(r.get("n_zones_used", "")) != str(nzu):
                        reasons.append(f"n_zones_used mismatch ({r.get('n_zones_used')} != {nzu})")
                    if allowed and code not in allowed:
                        reasons.append(f"zone_pattern {code} not in allowed {allowed}")
                    if sum(counts) != 4:
                        reasons.append("zone counts sum != 4")
                    if any(counts[k] > zone_capacity[k] for k in range(n_zones)):
                        reasons.append("zone count exceeds zone capacity")
        ndu = _f(r.get("n_dense_used"))
        if ndu is not None:
            n_dense_used_list.append(ndu)
        if reasons:
            violations.append({"row": ridx + 2, "seed_index": r.get("seed_index"),
                               "pop_index": r.get("pop_index"),
                               "zone_pattern": r.get("zone_pattern"),
                               "reasons": reasons[:6]})
    # top-5% per seed and best-per-seed patterns
    by_seed = defaultdict(list)
    for r in rows:
        try:
            si = int(round(float(r.get("seed_index"))))
            sc = float(r.get("score"))
        except Exception:
            continue
        by_seed[si].append((sc, r))
    top5_counts = Counter()
    best_patterns = {}
    for si in sorted(by_seed):
        ordered = sorted(by_seed[si], key=lambda x: x[0], reverse=True)
        for _, r in ordered[:5]:
            top5_counts[str(r.get("zone_pattern", ""))] += 1
        best_patterns[str(si)] = str(ordered[0][1].get("zone_pattern", "")) if ordered else ""
    # dense usage audit per zone
    top5_rows = []
    for si in sorted(by_seed):
        ordered = sorted(by_seed[si], key=lambda x: x[0], reverse=True)
        top5_rows.extend(r for _, r in ordered[:5])
    dense_usage_zones = []
    for zi in range(n_zones):
        dt = set(zone_dense_eids[zi])
        used_rows = 0
        used_top5_rows = 0
        used_eids = set()
        for r in rows:
            try:
                loc = [int(float(r.get(k))) for k in ("e0", "e1", "e2", "e3")]
                gids = [pool_eids[x] for x in loc if 0 <= x < len(pool_eids)]
            except Exception:
                gids = []
            hit = [g for g in gids if g in dt]
            if hit:
                used_rows += 1
                used_eids.update(hit)
        for r in top5_rows:
            try:
                loc = [int(float(r.get(k))) for k in ("e0", "e1", "e2", "e3")]
                gids = [pool_eids[x] for x in loc if 0 <= x < len(pool_eids)]
            except Exception:
                gids = []
            if any(g in dt for g in gids):
                used_top5_rows += 1
        dense_usage_zones.append({
            "zone_idx": zi, "zone_name": zone_order[zi] if zi < len(zone_order) else f"zone{zi}",
            "n_dense_target": len(dt), "dense_target_eids": sorted(dt),
            "rows_using_zone_dense": used_rows,
            "rows_usage_rate": used_rows / float(max(1, n_rows)),
            "top5_rows_using_zone_dense": used_top5_rows,
            "top5_usage_rate": used_top5_rows / float(max(1, len(top5_rows))),
            "distinct_dense_eids_used": len(used_eids),
            "distinct_dense_usage_rate": len(used_eids) / float(max(1, len(dt))),
        })
    nd_vals = n_dense_used_list
    return {
        "sid": sid, "target": target, "dose_mA": float(dose),
        "zone_scope": pat_entry.get("zone_scope") or tc.get("zone_scope"),
        "zone_order": zone_order,
        "allowed_zone_patterns": allowed,
        "n_rows_checked": n_rows,
        "n_violations": len(violations),
        "violations": violations[:50],
        "all_ok": len(violations) == 0,
        "zone_pattern_counts": dict(sorted(pat_counts.items())),
        "zone_pattern_shares": {k: round(v / float(max(1, n_rows)), 6)
                                for k, v in sorted(pat_counts.items())},
        "top5_zone_pattern_counts": dict(sorted(top5_counts.items())),
        "best_pattern_by_seed": best_patterns,
        "n_dense_used_mean": _mean(nd_vals),
        "n_dense_used_max": max(nd_vals) if nd_vals else None,
        "n_dense_used_zero_fraction": (sum(1 for x in nd_vals if x == 0) / float(len(nd_vals))
                                       if nd_vals else None),
        "sampling_policy": sampling_policy,
        "background_audit": {
            "enabled": bool(bg_eids),
            "n_background_eids": len(bg_eids),
            "rows_with_background": sum(1 for x in n_background_list if x > 0),
            "rows_with_background_frac": (sum(1 for x in n_background_list if x > 0)
                                          / float(len(n_background_list))
                                          if n_background_list else None),
            "mean_background_per_row": _mean(n_background_list),
            "max_background_per_row": max(n_background_list) if n_background_list else None,
            "background_pattern_counts": dict(sorted(bg_pattern_counts.items())),
        },
        "dense_usage_zones": dense_usage_zones,
    }


def _prior_v4_summary(ws: str):
    zones = _load_json_if(os.path.join(ws, "prior", "zones_v4.json"))
    patterns = _load_json_if(os.path.join(ws, "prior", "patterns_v4.json"))
    out = {"zones": None, "patterns": None}
    if isinstance(zones, dict) and zones.get("schema") == "ti_planner.zones.v4":
        sc_sum = {}
        for name, sc in (zones.get("scopes") or {}).items():
            diag = sc.get("diagnostics") or {}
            sc_sum[name] = {
                "targets": sc.get("targets"), "k": sc.get("k"),
                "zone_order": sc.get("zone_order"), "centers": sc.get("centers"),
                "zone_masses_target": sc.get("zone_masses_target"),
                "weighted_silhouette": diag.get("weighted_silhouette"),
                "bootstrap_ari": diag.get("bootstrap_ari"),
                "split_half_ari": diag.get("split_half_ari"),
                "gap_best_k": diag.get("gap_best_k"),
                "k_selection": diag.get("k_selection"),
            }
        out["zones"] = {
            "schema": zones.get("schema"), "reference_sid": zones.get("reference_sid"),
            "fallback_mode": zones.get("fallback_mode"), "mode": zones.get("mode"),
            "alignment_rms_mm_mean": (zones.get("alignment") or {}).get("rms_mm_mean"),
            "n_scopes": len(zones.get("scopes") or {}),
            "no_deep_shared": "deep_shared" not in (zones.get("scopes") or {}),
            "scopes": sc_sum,
        }
    if isinstance(patterns, dict) and patterns.get("schema") == "ti_planner.patterns.v4":
        tm = patterns.get("targets") or {}
        covs = [_f(v.get("top5_coverage")) for v in tm.values() if _f(v.get("top5_coverage")) is not None]
        out["patterns"] = {
            "schema": patterns.get("schema"), "n_cases": len(tm),
            "n_fallback_cases": sum(1 for v in tm.values() if v.get("fallback")),
            "fallback_cases": sorted(k for k, v in tm.items() if v.get("fallback")),
            "top5_coverage_mean": _mean(covs),
            "top5_coverage_min": min(covs) if covs else None,
            "deep_all_occupied_ge3": all(
                all(sum(1 for ch in str(code) if ch != "0") >= 3
                    for code in (v.get("allowed_zone_patterns") or []))
                for k, v in tm.items() if str(v.get("zone_scope", "")).startswith("deep_")),
        }
    return out


def analyze_experiment_v4(ws: str, cfg: dict, sids: list[str], targets: list[str],
                          doses: list[float], seeds: int = 8, prior_dir: str | None = None,
                          control_dir: str | None = None):
    ws = os.path.abspath(ws)
    out_dir = os.path.join(ws, "analysis")
    ensure_dir(out_dir)
    prior_dir = prior_dir or os.path.join(ws, "prior", "ga")
    control_dir = control_dir or os.path.join(ws, "control", "ga")
    exp_root = os.path.join(ws, "experimental", "ga")
    lf_root = os.path.join(ws, "leadfield")
    all_runs, paired, missing, cost_runs = [], [], [], []
    occ_rows, dense_rows, audit_cases = [], [], []
    for sid in sids:
        for target in targets:
            for dose in doses:
                dose_tag = f"{int(round(dose))}mA"
                if abs(dose - 4.0) <= 1e-9:
                    ctrl_dir = os.path.join(prior_dir, str(sid), str(target), "4mA", "any")
                else:
                    ctrl_dir = os.path.join(control_dir, str(sid), str(target), dose_tag, "any")
                exp_base = os.path.join(exp_root, str(sid), str(target), dose_tag)
                exp_dir = os.path.join(exp_base, "prior_v4")
                if not os.path.isdir(exp_dir) and os.path.isdir(exp_base):
                    for sub in sorted(os.listdir(exp_base)):
                        p = os.path.join(exp_base, sub)
                        if os.path.isdir(p) and (os.path.exists(os.path.join(p, "stage2", "stage2_meta.json"))
                                                 or os.path.exists(os.path.join(p, "stage1_population.csv"))):
                            exp_dir = p
                            break
                ctrl_map = _best_per_seed_stage1(os.path.join(ctrl_dir, "stage1_population.csv"), seeds)
                ctrl_status = "ok" if ctrl_map is not None else "missing"
                if ctrl_status != "ok":
                    missing.append({"arm": "control", "sid": sid, "target": target,
                                    "dose_mA": dose, "dir": ctrl_dir,
                                    "reason": "missing/incomplete stage1_population"})
                for arm, d in (("control", ctrl_dir), ("experimental", exp_dir)):
                    sp = os.path.join(d, "run_status.json")
                    if os.path.exists(sp):
                        sj = _load_json_if(sp) or {}
                        if sj.get("status") != "ok":
                            if arm == "control":
                                ctrl_status = sj.get("status", "failed")
                exp_s2 = _stage2_seed_map(os.path.join(exp_dir, "stage2", "stage2_per_montage.csv"), seeds)
                exp_s1 = _best_per_seed_stage1(os.path.join(exp_dir, "stage1_population.csv"), seeds)
                exp_status = "ok" if (exp_s2 is not None and exp_s1 is not None) else "missing"
                if exp_status != "ok":
                    missing.append({"arm": "experimental", "sid": sid, "target": target,
                                    "dose_mA": dose, "dir": exp_dir,
                                    "reason": "missing/incomplete stage1 or stage2 artifacts"})
                sp = os.path.join(exp_dir, "run_status.json")
                if os.path.exists(sp):
                    sj = _load_json_if(sp) or {}
                    if sj.get("status") != "ok":
                        exp_status = sj.get("status", "failed")
                ctrl_score = _mean_metric(ctrl_map, "score") if ctrl_map else None
                exp_score = _mean_metric(exp_s2, "score") if exp_s2 else None
                exp_s1_score = _mean_metric(exp_s1, "score") if exp_s1 else None
                delta = (exp_score - ctrl_score) if (exp_score is not None and ctrl_score is not None) else None

                def mm(mp, k):
                    return _mean_metric(mp, k) if mp else None
                row = {
                    "sid": sid, "target": target, "dose_mA": dose,
                    "control_score": ctrl_score, "experimental_score": exp_score,
                    "delta": delta,
                    "control_e_roi": mm(ctrl_map, "e_roi"),
                    "experimental_e_roi": mm(exp_s2, "e_roi"),
                    "control_coverage": mm(ctrl_map, "coverage"),
                    "experimental_coverage": mm(exp_s2, "coverage"),
                    "control_v_off_vox": mm(ctrl_map, "v_off_vox"),
                    "experimental_v_off_vox": mm(exp_s2, "v_off_vox"),
                    "experimental_stage1_score": exp_s1_score,
                    "stage2_gain": (exp_score - exp_s1_score) if (exp_score is not None and exp_s1_score is not None) else None,
                    "control_status": ctrl_status, "experimental_status": exp_status,
                    "status": "ok" if (ctrl_status == "ok" and exp_status == "ok") else "missing",
                    "control_seed_scores": ";".join(str(round(ctrl_map[s]["score"], 8)) for s in sorted(ctrl_map)) if ctrl_map else "",
                    "experimental_seed_scores": ";".join(str(round(exp_s2[s]["score"], 8)) for s in sorted(exp_s2)) if exp_s2 else "",
                    "experimental_stage1_seed_scores": ";".join(str(round(exp_s1[s]["score"], 8)) for s in sorted(exp_s1)) if exp_s1 else "",
                }
                paired.append(row)
                for arm, d, status in (("control", ctrl_dir, ctrl_status),
                                       ("experimental", exp_dir, exp_status)):
                    summary = _load_json_if(os.path.join(d, "case_summary.json"))
                    meta2 = _load_json_if(os.path.join(d, "stage2", "stage2_meta.json"))
                    all_runs.append({
                        "sid": sid, "target": target, "dose_mA": dose, "arm": arm,
                        "case_dir": d, "status": status,
                        "mean_score": ctrl_score if arm == "control" else exp_score,
                        "n_seeds": seeds,
                        "stage1_elapsed_sec": ((summary or {}).get("rounds") or [{}])[0].get("stage1_elapsed_sec") if summary else None,
                        "stage2_elapsed_sec": (meta2 or {}).get("elapsed_sec"),
                        "total_elapsed_sec": (summary or {}).get("total_elapsed_sec"),
                        "n_eval_calls": (meta2 or {}).get("n_eval_calls"),
                        "n_montage_current_evals": (meta2 or {}).get("n_montage_current_evals"),
                        "converged_step_mA": (meta2 or {}).get("converged_step_mA"),
                        "saturated": (meta2 or {}).get("saturated"),
                        "reached_min_step": (meta2 or {}).get("reached_min_step"),
                    })
                    if summary:
                        cost_runs.append({
                            "sid": sid, "target": target, "dose_mA": dose, "arm": arm,
                            "stage1_elapsed_sec": all_runs[-1]["stage1_elapsed_sec"],
                            "stage2_elapsed_sec": all_runs[-1]["stage2_elapsed_sec"],
                            "total_elapsed_sec": all_runs[-1]["total_elapsed_sec"],
                            "n_eval_calls": all_runs[-1]["n_eval_calls"],
                            "n_montage_current_evals": all_runs[-1]["n_montage_current_evals"],
                        })
                # v4 audits for experimental case
                audit = _audit_experimental_case(ws, str(sid), str(target), float(dose))
                if audit is not None:
                    audit_cases.append(audit)
                    if "error" not in audit:
                        occ_rows.append({
                            "sid": sid, "target": target, "dose_mA": dose,
                            "zone_scope": audit.get("zone_scope"),
                            "zone_order": json.dumps(audit.get("zone_order"), ensure_ascii=False),
                            "allowed_zone_patterns": ",".join(audit.get("allowed_zone_patterns", [])),
                            "n_rows": audit["n_rows_checked"],
                            "zone_pattern_counts": json.dumps(audit["zone_pattern_counts"], ensure_ascii=False),
                            "zone_pattern_shares": json.dumps(audit["zone_pattern_shares"], ensure_ascii=False),
                            "top5_zone_pattern_counts": json.dumps(audit["top5_zone_pattern_counts"], ensure_ascii=False),
                            "best_pattern_by_seed": json.dumps(audit["best_pattern_by_seed"], ensure_ascii=False),
                            "n_dense_used_mean": audit["n_dense_used_mean"],
                            "n_dense_used_max": audit["n_dense_used_max"],
                            "n_dense_used_zero_fraction": audit["n_dense_used_zero_fraction"],
                        })
                        for dz in audit["dense_usage_zones"]:
                            dense_rows.append({
                                "sid": sid, "target": target, "dose_mA": dose,
                                "zone_scope": audit.get("zone_scope"),
                                "zone_idx": dz["zone_idx"], "zone_name": dz["zone_name"],
                                "n_dense_target": dz["n_dense_target"],
                                "n_rows": audit["n_rows_checked"],
                                "rows_using_zone_dense": dz["rows_using_zone_dense"],
                                "rows_usage_rate": round(dz["rows_usage_rate"], 6),
                                "top5_rows_using_zone_dense": dz["top5_rows_using_zone_dense"],
                                "top5_usage_rate": round(dz["top5_usage_rate"], 6),
                                "distinct_dense_eids_used": dz["distinct_dense_eids_used"],
                                "distinct_dense_usage_rate": round(dz["distinct_dense_usage_rate"], 6),
                            })
    write_csv(os.path.join(out_dir, "all_runs.csv"), all_runs)
    write_csv(os.path.join(out_dir, "paired_cases.csv"), paired)
    if occ_rows:
        write_csv(os.path.join(out_dir, "zone_occupancy_summary.csv"), occ_rows)
    if dense_rows:
        write_csv(os.path.join(out_dir, "dense_usage_audit.csv"), dense_rows)
    feas = {
        "schema": "ti_planner.pattern_feasibility_audit.v4",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_cases_checked": len([c for c in audit_cases if "error" not in c]),
        "n_cases_missing": len([r for r in paired if r["experimental_status"] != "ok"]),
        "n_cases_error": len([c for c in audit_cases if "error" in c]),
        "all_ok": all(c.get("all_ok", False) for c in audit_cases if "error" not in c) if audit_cases else None,
        "total_rows_checked": sum(c.get("n_rows_checked", 0) for c in audit_cases if "error" not in c),
        "total_violations": sum(c.get("n_violations", 0) for c in audit_cases if "error" not in c),
        "cases": audit_cases,
    }
    write_json(os.path.join(out_dir, "pattern_feasibility_audit.json"), feas)

    ok_rows = [r for r in paired if r["status"] == "ok" and r["delta"] is not None]
    deltas = [r["delta"] for r in ok_rows]
    tests_primary = _tail_tests(deltas)
    delta_by_sid = {}
    for r in ok_rows:
        delta_by_sid.setdefault(str(r["sid"]), []).append(r["delta"])
    ci = _bootstrap_ci_subject(delta_by_sid, [str(s) for s in sids], B=2000, seed=SEED_BASE)
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    primary = {
        "n_cases": len(ok_rows),
        "delta_mean": _mean(deltas),
        "ci95_subject_cluster_bootstrap": ci,
        "bootstrap_B": 2000, "bootstrap_seed": SEED_BASE,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
        "tests_descriptive": tests_primary,
    }

    def paired_diff_metric(key_ctrl, key_exp):
        diffs = []
        for r in ok_rows:
            a, b = r.get(key_ctrl), r.get(key_exp)
            if a is not None and b is not None:
                diffs.append(float(b) - float(a))
        t = _tail_tests(diffs)
        return {"n": len(diffs), "diff_mean": _mean(diffs), "tests": t}

    secondary = {}
    for label, kc, ke in (("E_ROI", "control_e_roi", "experimental_e_roi"),
                          ("coverage", "control_coverage", "experimental_coverage"),
                          ("V_off_vox", "control_v_off_vox", "experimental_v_off_vox")):
        secondary[label] = paired_diff_metric(kc, ke)
    sec_ga = [r["experimental_stage1_score"] - r["control_score"] for r in ok_rows
              if r.get("experimental_stage1_score") is not None and r.get("control_score") is not None]
    secondary["experimental_stage1_vs_control"] = {
        "n": len(sec_ga), "diff_mean": _mean(sec_ga), "tests": _tail_tests(sec_ga)}
    sec_ref = [r["experimental_score"] - r["experimental_stage1_score"] for r in ok_rows
               if r.get("experimental_score") is not None and r.get("experimental_stage1_score") is not None]
    secondary["experimental_stage2_minus_stage1"] = {
        "n": len(sec_ref), "diff_mean": _mean(sec_ref), "tests": _tail_tests(sec_ref)}
    per_target = []
    for t in [str(x) for x in targets]:
        subset = [r for r in ok_rows if str(r["target"]) == t]
        diffs = [r["delta"] for r in subset]
        tt = _tail_tests(diffs)
        per_target.append({"target": t, "n": len(subset), "delta_mean": _mean(diffs),
                           "delta_sd": tt["sd"], "paired_t_p": tt["paired_t_p"],
                           "wilcoxon_p": tt["wilcoxon_p"], "cohens_d": tt["cohens_d"],
                           "win_tie_loss": {"win": sum(1 for d in diffs if d > 0),
                                            "tie": sum(1 for d in diffs if d == 0),
                                            "loss": sum(1 for d in diffs if d < 0)}})
    for x, q in zip(per_target, _bh_fdr([x["paired_t_p"] for x in per_target])):
        x["paired_t_p_bh"] = q
        x["exploratory"] = True
    per_dose = []
    for d in doses:
        subset = [r for r in ok_rows if abs(float(r["dose_mA"]) - float(d)) < 1e-9]
        diffs = [r["delta"] for r in subset]
        tt = _tail_tests(diffs)
        per_dose.append({"dose_mA": float(d), "n": len(subset), "delta_mean": _mean(diffs),
                         "delta_sd": tt["sd"], "paired_t_p": tt["paired_t_p"],
                         "wilcoxon_p": tt["wilcoxon_p"], "cohens_d": tt["cohens_d"],
                         "win_tie_loss": {"win": sum(1 for x in diffs if x > 0),
                                          "tie": sum(1 for x in diffs if x == 0),
                                          "loss": sum(1 for x in diffs if x < 0)}})
    for x, q in zip(per_dose, _bh_fdr([x["paired_t_p"] for x in per_dose])):
        x["paired_t_p_bh"] = q
        x["exploratory"] = True
    cost = {
        "n_cost_rows": len(cost_runs),
        "stage1_elapsed_sec_mean": _mean([r["stage1_elapsed_sec"] for r in cost_runs]),
        "stage2_elapsed_sec_mean": _mean([r["stage2_elapsed_sec"] for r in cost_runs]),
        "total_elapsed_sec_mean": _mean([r["total_elapsed_sec"] for r in cost_runs]),
        "n_eval_calls_mean": _mean([r["n_eval_calls"] for r in cost_runs]),
        "n_montage_current_evals_mean": _mean([r["n_montage_current_evals"] for r in cost_runs]),
        "leadfield_prep": {},
    }
    for sid in sids:
        ps_path = os.path.join(lf_root, str(sid), "prep_summary.json")
        if os.path.exists(ps_path):
            cost["leadfield_prep"][str(sid)] = (_load_json_if(ps_path) or {}).get("elapsed_sec")
    prior_summary = _prior_v4_summary(ws)
    summary = {
        "schema": ANALYSIS_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "case_unit": "(sid,target,dose); 30*6*2 = 360 paired cases",
        "per_case_value": "mean over 8 seeds of final best score (control = Stage1 final best; experimental = Stage2 final best on converged step grid)",
        "primary_endpoint": "score paired diff delta = experimental - control at case level",
        "primary": primary,
        "secondary_endpoints": secondary,
        "per_target": per_target,
        "per_dose": per_dose,
        "multiple_comparison": "per-target/per-dose are exploratory with Benjamini-Hochberg q-values",
        "cost": cost,
        "missing": missing,
        "missing_count": len(missing),
        "n_paired_rows": len(paired),
        "seed_rule": "seeds are nested replicates; not used as independent significance units",
        "prior_v4": prior_summary,
        "v4_audits": {
            "pattern_feasibility": {
                "n_cases_checked": feas["n_cases_checked"], "n_cases_missing": feas["n_cases_missing"],
                "n_cases_error": feas["n_cases_error"], "all_ok": feas["all_ok"],
                "total_rows_checked": feas["total_rows_checked"],
                "total_violations": feas["total_violations"],
                "json": os.path.join(out_dir, "pattern_feasibility_audit.json"),
            },
            "zone_occupancy_rows": len(occ_rows),
            "dense_usage_rows": len(dense_rows),
        },
    }
    write_json(os.path.join(out_dir, "summary.json"), summary)
    md = []
    md.append("# Protocol v4 analysis summary\n")
    md.append(f"- paired cases (status ok): {len(ok_rows)} / {len(paired)}")
    md.append(f"- primary delta (experimental - control): mean={_two_prop_fmt(primary['delta_mean'])} "
              f"95% CI={primary['ci95_subject_cluster_bootstrap']}")
    md.append(f"- win/tie/loss: {wins}/{ties}/{losses}")
    md.append(f"- paired t p={_two_prop_fmt(tests_primary['paired_t_p'])}; "
              f"Wilcoxon p={_two_prop_fmt(tests_primary['wilcoxon_p'])}; "
              f"Cohen's d={_two_prop_fmt(tests_primary['cohens_d'])}")
    md.append(f"- missing runs: {len(missing)}")
    md.append("\n## v4 Audits\n")
    md.append(f"- pattern feasibility: checked={feas['n_cases_checked']} rows={feas['total_rows_checked']} "
              f"violations={feas['total_violations']} all_ok={feas['all_ok']}")
    md.append(f"- zone occupancy summary rows: {len(occ_rows)}; dense usage audit rows: {len(dense_rows)}")
    if prior_summary.get("zones"):
        z = prior_summary["zones"]
        md.append(f"- zones_v4: scopes={z['n_scopes']} no_deep_shared={z['no_deep_shared']} "
                  f"fallback_mode={z['fallback_mode']} alignment_rms_mm_mean={z['alignment_rms_mm_mean']}")
    if prior_summary.get("patterns"):
        p = prior_summary["patterns"]
        md.append(f"- patterns_v4: cases={p['n_cases']} fallback={p['n_fallback_cases']} "
                  f"coverage_mean={_two_prop_fmt(p['top5_coverage_mean'])} "
                  f"coverage_min={_two_prop_fmt(p['top5_coverage_min'])}")
    md.append("\n## Secondary endpoints\n")
    md.append("| endpoint | n | diff mean | paired t p |")
    md.append("|---|---:|---:|---:|")
    for k, v in secondary.items():
        md.append(f"| {k} | {v['n']} | {_two_prop_fmt(v['diff_mean'])} | "
                  f"{_two_prop_fmt(v['tests']['paired_t_p'])} |")
    md.append("\n## Per-target (exploratory, BH)\n")
    md.append("| target | n | delta mean | paired t p | BH q |")
    md.append("|---|---:|---:|---:|---:|")
    for x in per_target:
        md.append(f"| {x['target']} | {x['n']} | {_two_prop_fmt(x['delta_mean'])} | "
                  f"{_two_prop_fmt(x['paired_t_p'])} | {_two_prop_fmt(x['paired_t_p_bh'])} |")
    md.append("\n## Per-dose (exploratory, BH)\n")
    md.append("| dose mA | n | delta mean | paired t p | BH q |")
    md.append("|---|---:|---:|---:|---:|")
    for x in per_dose:
        md.append(f"| {x['dose_mA']:g} | {x['n']} | {_two_prop_fmt(x['delta_mean'])} | "
                  f"{_two_prop_fmt(x['paired_t_p'])} | {_two_prop_fmt(x['paired_t_p_bh'])} |")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[ti-planner] analyze v4 done: paired_ok={len(ok_rows)}/{len(paired)} "
          f"delta_mean={primary['delta_mean']} feasibility_violations={feas['total_violations']} "
          f"-> {out_dir}", flush=True)
    return 0


# --------------------------------------------------------------------------
# v4 experimental vs v3 experimental (reference/control arm) paired analysis
# --------------------------------------------------------------------------

def _v4_exp_case_dir(ws: str, sid: str, target: str, dose: float) -> str:
    return os.path.join(ws, "experimental", "ga", str(sid), str(target),
                        f"{int(round(dose))}mA", "prior_v4")


def _v3_exp_case_dir(v3_ws: str, sid: str, target: str, dose: float) -> str:
    return os.path.join(v3_ws, "experimental", "ga", str(sid), str(target),
                        f"{int(round(dose))}mA", "prior_v2")


def _baseline_case_dir(prior_dir: str, control_dir: str, sid: str, target: str,
                       dose: float) -> str:
    if abs(float(dose) - 4.0) <= 1e-9:
        return os.path.join(prior_dir, str(sid), str(target), "4mA", "any")
    return os.path.join(control_dir, str(sid), str(target),
                        f"{int(round(dose))}mA", "any")


def _arm_maps(case_dir: str, seeds: int):
    """Return (stage1_seed_map, stage2_seed_map) from raw GA outputs; None if missing."""
    s1 = _best_per_seed_stage1(os.path.join(case_dir, "stage1_population.csv"), seeds)
    s2 = _stage2_seed_map(os.path.join(case_dir, "stage2", "stage2_per_montage.csv"), seeds)
    return s1, s2


def _map_mean(mp, key):
    return _mean_metric(mp, key) if mp else None


def _mean_of_rows(rows: list[dict], key: str):
    vals = []
    for r in rows:
        v = r.get(key)
        if v is None or v == "":
            continue
        try:
            vals.append(float(v))
        except Exception:
            pass
    return (sum(vals) / len(vals)) if vals else None


def _diff_values(rows: list[dict], key_a: str, key_b: str):
    vals = []
    for r in rows:
        a, b = r.get(key_a), r.get(key_b)
        if a is None or b is None or a == "" or b == "":
            continue
        try:
            vals.append(float(b) - float(a))
        except Exception:
            pass
    return vals


def _v3_recompute_check(v3_ws: str, rows: list[dict]):
    """Cross-check recomputed v3 raw values against v3's own analysis/paired_cases.csv."""
    pc = os.path.join(v3_ws, "analysis", "paired_cases.csv")
    out = {"path": pc, "exists": os.path.exists(pc)}
    if not os.path.exists(pc):
        return out
    prev = _read_rows(pc) or []
    exp_map, ctrl_map = {}, {}
    for r in prev:
        try:
            key = (str(r.get("sid")), str(r.get("target")),
                   round(float(r.get("dose_mA")), 6))
        except Exception:
            continue
        try:
            exp_map[key] = float(r.get("experimental_score"))
        except Exception:
            pass
        try:
            ctrl_map[key] = float(r.get("control_score"))
        except Exception:
            pass
    exp_diffs, ctrl_diffs = [], []
    n_compared = 0
    for r in rows:
        if r["status"] != "ok":
            continue
        key = (str(r["sid"]), str(r["target"]), round(float(r["dose_mA"]), 6))
        if key in exp_map and r.get("v3_score") is not None:
            exp_diffs.append(abs(float(r["v3_score"]) - exp_map[key]))
            n_compared += 1
        if key in ctrl_map and r.get("baseline_score") is not None:
            ctrl_diffs.append(abs(float(r["baseline_score"]) - ctrl_map[key]))
    out["n_compared_experimental"] = n_compared
    out["max_abs_diff_experimental"] = max(exp_diffs) if exp_diffs else None
    out["passed_experimental"] = (bool(exp_diffs) and max(exp_diffs) <= 1e-5)
    out["n_compared_control"] = len(ctrl_diffs)
    out["max_abs_diff_control"] = max(ctrl_diffs) if ctrl_diffs else None
    out["passed_control"] = (bool(ctrl_diffs) and max(ctrl_diffs) <= 1e-5) if ctrl_diffs else None
    out["tolerance"] = 1e-5
    return out


def _three_arm_entry(rows: list[dict]):
    def arm_stats(prefix):
        return {
            "score": _mean_of_rows(rows, f"{prefix}_score"),
            "e_roi": _mean_of_rows(rows, f"{prefix}_e_roi"),
            "coverage": _mean_of_rows(rows, f"{prefix}_coverage"),
            "v_off_vox": _mean_of_rows(rows, f"{prefix}_v_off_vox"),
        }
    sub_base = [r for r in rows if r.get("baseline_status") == "ok"]
    return {
        "n": len(rows),
        "n_baseline": len(sub_base),
        "baseline": arm_stats("baseline"),
        "v3": arm_stats("v3"),
        "v4": arm_stats("v4"),
        "delta_v4_minus_v3": _mean_of_rows(rows, "delta"),
        "delta_v4_minus_baseline": _mean_of_rows(rows, "delta_v4_minus_baseline"),
        "delta_v3_minus_baseline": _mean_of_rows(rows, "delta_v3_minus_baseline"),
    }


def compare_experiment_v4_to_v3(ws: str, v3_ws: str, sids: list[str],
                                targets: list[str], doses: list[float],
                                seeds: int = 8, prior_dir: str | None = None,
                                control_dir: str | None = None,
                                out_dir: str | None = None) -> int:
    """Paired case-level comparison: v4 experimental vs v3 experimental (reference),
    plus three-arm table (75-electrode GA baseline / v3 experimental / v4 experimental).

    Reads v3 workspace read-only. Writes to {ws}/analysis_vs_v3 by default.
    """
    ws = os.path.abspath(ws)
    v3_ws = os.path.abspath(v3_ws)
    out_dir = out_dir or os.path.join(ws, "analysis_vs_v3")
    ensure_dir(out_dir)
    prior_dir = prior_dir or os.path.join(ws, "prior", "ga")
    control_dir = control_dir or os.path.join(ws, "control", "ga")

    rows, missing = [], []
    for sid in sids:
        for target in targets:
            for dose in doses:
                sid_s, target_s = str(sid), str(target)
                dose_f = float(dose)
                dose_tag = f"{int(round(dose_f))}mA"
                v4_dir = _v4_exp_case_dir(ws, sid_s, target_s, dose_f)
                v3_dir = _v3_exp_case_dir(v3_ws, sid_s, target_s, dose_f)
                base_dir = _baseline_case_dir(prior_dir, control_dir, sid_s, target_s, dose_f)

                v4_s1, v4_s2 = _arm_maps(v4_dir, seeds)
                v3_s1, v3_s2 = _arm_maps(v3_dir, seeds)
                base_s1 = _best_per_seed_stage1(os.path.join(base_dir, "stage1_population.csv"),
                                                seeds)
                v4_status = "ok" if (v4_s1 is not None and v4_s2 is not None) else "missing"
                v3_status = "ok" if (v3_s1 is not None and v3_s2 is not None) else "missing"
                base_status = "ok" if base_s1 is not None else "missing"
                if v4_status != "ok":
                    missing.append({"arm": "v4_experimental", "sid": sid_s, "target": target_s,
                                    "dose_mA": dose_f, "dir": v4_dir,
                                    "reason": "missing/incomplete stage1_population or stage2/stage2_per_montage"})
                if v3_status != "ok":
                    missing.append({"arm": "v3_experimental", "sid": sid_s, "target": target_s,
                                    "dose_mA": dose_f, "dir": v3_dir,
                                    "reason": "missing/incomplete stage1_population or stage2/stage2_per_montage"})
                if base_status != "ok":
                    missing.append({"arm": "baseline_75", "sid": sid_s, "target": target_s,
                                    "dose_mA": dose_f, "dir": base_dir,
                                    "reason": "missing/incomplete stage1_population"})

                v3_score = _map_mean(v3_s2, "score")
                v4_score = _map_mean(v4_s2, "score")
                base_score = _map_mean(base_s1, "score")
                v3_s1_score = _map_mean(v3_s1, "score")
                v4_s1_score = _map_mean(v4_s1, "score")
                delta = (v4_score - v3_score) if (v4_score is not None and v3_score is not None) else None
                d_s1 = (v4_s1_score - v3_s1_score) if (v4_s1_score is not None and v3_s1_score is not None) else None
                d_base_v4 = (v4_score - base_score) if (v4_score is not None and base_score is not None) else None
                d_base_v3 = (v3_score - base_score) if (v3_score is not None and base_score is not None) else None
                v3_gain = (v3_score - v3_s1_score) if (v3_score is not None and v3_s1_score is not None) else None
                v4_gain = (v4_score - v4_s1_score) if (v4_score is not None and v4_s1_score is not None) else None

                def metric_diff(ma, mb, k):
                    a, b = _map_mean(ma, k), _map_mean(mb, k)
                    return (b - a) if (a is not None and b is not None) else None

                row = {
                    "sid": sid_s, "target": target_s, "dose_mA": dose_f,
                    "status": "ok" if (v3_status == "ok" and v4_status == "ok") else "missing",
                    "v3_status": v3_status, "v4_status": v4_status,
                    "baseline_status": base_status,
                    "baseline_score": base_score,
                    "v3_score": v3_score, "v4_score": v4_score, "delta": delta,
                    "v3_stage1_score": v3_s1_score, "v4_stage1_score": v4_s1_score,
                    "delta_stage1": d_s1,
                    "v3_stage2_gain": v3_gain, "v4_stage2_gain": v4_gain,
                    "delta_stage2_gain": (v4_gain - v3_gain) if (v3_gain is not None and v4_gain is not None) else None,
                    "delta_v4_minus_baseline": d_base_v4,
                    "delta_v3_minus_baseline": d_base_v3,
                    "baseline_e_roi": _map_mean(base_s1, "e_roi"),
                    "v3_e_roi": _map_mean(v3_s2, "e_roi"), "v4_e_roi": _map_mean(v4_s2, "e_roi"),
                    "delta_e_roi": metric_diff(v3_s2, v4_s2, "e_roi"),
                    "baseline_coverage": _map_mean(base_s1, "coverage"),
                    "v3_coverage": _map_mean(v3_s2, "coverage"),
                    "v4_coverage": _map_mean(v4_s2, "coverage"),
                    "delta_coverage": metric_diff(v3_s2, v4_s2, "coverage"),
                    "baseline_v_off_vox": _map_mean(base_s1, "v_off_vox"),
                    "v3_v_off_vox": _map_mean(v3_s2, "v_off_vox"),
                    "v4_v_off_vox": _map_mean(v4_s2, "v_off_vox"),
                    "delta_v_off_vox": metric_diff(v3_s2, v4_s2, "v_off_vox"),
                    "v3_seed_scores": ";".join(str(round(v3_s2[s]["score"], 8)) for s in sorted(v3_s2)) if v3_s2 else "",
                    "v4_seed_scores": ";".join(str(round(v4_s2[s]["score"], 8)) for s in sorted(v4_s2)) if v4_s2 else "",
                    "v3_stage1_seed_scores": ";".join(str(round(v3_s1[s]["score"], 8)) for s in sorted(v3_s1)) if v3_s1 else "",
                    "v4_stage1_seed_scores": ";".join(str(round(v4_s1[s]["score"], 8)) for s in sorted(v4_s1)) if v4_s1 else "",
                    "baseline_seed_scores": ";".join(str(round(base_s1[s]["score"], 8)) for s in sorted(base_s1)) if base_s1 else "",
                    "v4_dir": v4_dir, "v3_dir": v3_dir, "baseline_dir": base_dir,
                }
                rows.append(row)

    ok_rows = [r for r in rows if r["status"] == "ok" and r["delta"] is not None]
    deltas = [float(r["delta"]) for r in ok_rows]
    tests_primary = _tail_tests(deltas)
    delta_by_sid = {}
    for r in ok_rows:
        delta_by_sid.setdefault(str(r["sid"]), []).append(float(r["delta"]))
    if len(delta_by_sid) >= 2:
        ci = _bootstrap_ci_subject(delta_by_sid, [str(s) for s in sids], B=2000, seed=SEED_BASE)
        ci_note = "subject-cluster bootstrap, resample subjects, B=2000, seed=20261218"
    else:
        ci = [None, None]
        ci_note = ("fewer than 2 subjects with paired cases: subject-cluster bootstrap "
                   "not computed (descriptive pilot only)")
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    primary = {
        "n_cases": len(ok_rows),
        "delta_mean": _mean(deltas),
        "ci95_subject_cluster_bootstrap": ci,
        "ci_note": ci_note,
        "bootstrap_B": 2000, "bootstrap_seed": SEED_BASE,
        "win_tie_loss": {"win": wins, "tie": ties, "loss": losses},
        "tests_descriptive": tests_primary,
    }

    def secondary_diff(ka: str, kb: str):
        diffs = _diff_values(ok_rows, ka, kb)
        return {"n": len(diffs), "diff_mean": _mean(diffs), "tests": _tail_tests(diffs)}

    secondary = {
        "E_ROI": secondary_diff("v3_e_roi", "v4_e_roi"),
        "coverage": secondary_diff("v3_coverage", "v4_coverage"),
        "V_off_vox": secondary_diff("v3_v_off_vox", "v4_v_off_vox"),
        "v4_stage1_vs_v3_stage1": secondary_diff("v3_stage1_score", "v4_stage1_score"),
        "v4_stage2_gain_vs_v3_stage2_gain": {
            "n": len([r for r in ok_rows if r.get("delta_stage2_gain") is not None]),
            "diff_mean": _mean_of_rows(ok_rows, "delta_stage2_gain"),
            "tests": _tail_tests([float(r["delta_stage2_gain"]) for r in ok_rows
                                  if r.get("delta_stage2_gain") is not None]),
        },
    }

    def subgroup_stats(key: str, value):
        subset = [r for r in ok_rows if r.get(key) == value]
        diffs = [float(r["delta"]) for r in subset]
        tt = _tail_tests(diffs)
        return {
            key: value, "n": len(subset), "delta_mean": _mean(diffs),
            "delta_sd": tt["sd"], "paired_t_p": tt["paired_t_p"],
            "wilcoxon_p": tt["wilcoxon_p"], "cohens_d": tt["cohens_d"],
            "win_tie_loss": {"win": sum(1 for d in diffs if d > 0),
                             "tie": sum(1 for d in diffs if d == 0),
                             "loss": sum(1 for d in diffs if d < 0)},
        }

    per_target = [subgroup_stats("target", str(t)) for t in targets]
    for x, q in zip(per_target, _bh_fdr([x["paired_t_p"] for x in per_target])):
        x["paired_t_p_bh"] = q
        x["exploratory"] = True
    per_dose = [subgroup_stats("dose_mA", float(d)) for d in doses]
    for x, q in zip(per_dose, _bh_fdr([x["paired_t_p"] for x in per_dose])):
        x["paired_t_p_bh"] = q
        x["exploratory"] = True

    three_arm = {
        "overall": _three_arm_entry(ok_rows),
        "per_dose": [dict(_three_arm_entry([r for r in ok_rows
                                            if abs(float(r["dose_mA"]) - float(d)) < 1e-9]),
                          dose_mA=float(d)) for d in doses],
        "per_target": [dict(_three_arm_entry([r for r in ok_rows
                                              if str(r["target"]) == str(t)]),
                            target=str(t)) for t in targets],
        "note": "baseline = 75-electrode pure GA Stage1-only (4mA prior, 8mA control); "
                "v3/v4 experimental = mean over 8 seeds of Stage2 final best score",
    }

    v3check = _v3_recompute_check(v3_ws, rows)
    caveats = [
        "v4-vs-v3 is a pipeline-level package contrast: dense geometry/composition AND "
        "GA pattern constraint semantics both change; component attribution is not possible.",
        "Case-level values are mean over 8 seeds of the arm's final best score "
        "(v3/v4 = Stage2 final best on converged step grid).",
        "Seeds are nested replicates; not used as independent significance units.",
    ]
    if len(delta_by_sid) < 2:
        caveats.append("Single-subject (or <2 subjects) pilot: no subject-cluster bootstrap "
                       "CI; results are descriptive only and cannot establish population significance.")

    summary = {
        "schema": COMPARISON_SCHEMA,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "v4_workspace": ws,
        "v3_workspace": v3_ws,
        "v4_exp_root": os.path.join(ws, "experimental", "ga"),
        "v3_exp_root": os.path.join(v3_ws, "experimental", "ga"),
        "subjects": [str(s) for s in sids],
        "targets": [str(t) for t in targets],
        "doses_mA": [float(d) for d in doses],
        "seeds": int(seeds),
        "case_unit": "(sid,target,dose); paired v4 experimental - v3 experimental",
        "per_case_value": "mean over 8 seeds of final best score (Stage2 final best on converged step grid; both arms)",
        "primary_endpoint": "score paired diff delta = v4_score - v3_score at case level",
        "primary": primary,
        "secondary_endpoints": secondary,
        "per_target": per_target,
        "per_dose": per_dose,
        "three_arm_reference": three_arm,
        "v3_recompute_check": v3check,
        "multiple_comparison": "per-target/per-dose are exploratory with Benjamini-Hochberg q-values",
        "missing": missing,
        "missing_count": len(missing),
        "n_paired_rows": len(rows),
        "caveats": caveats,
    }
    write_csv(os.path.join(out_dir, "paired_cases_vs_v3.csv"), rows)
    write_json(os.path.join(out_dir, "comparison.json"), summary)

    def fmt(v):
        return _two_prop_fmt(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else ("" if v is None else str(v))

    md = ["# Protocol v4 vs v3 experimental paired comparison\n"]
    md.append(f"- v4 workspace: `{ws}`")
    md.append(f"- v3 workspace (read-only): `{v3_ws}`")
    md.append(f"- paired cases (status ok): {len(ok_rows)} / {len(rows)}")
    md.append(f"- primary delta (v4 - v3): mean={fmt(primary['delta_mean'])} "
              f"95% CI={primary['ci95_subject_cluster_bootstrap']}")
    md.append(f"- win/tie/loss: {wins}/{ties}/{losses}")
    md.append(f"- paired t p={fmt(tests_primary['paired_t_p'])}; "
              f"Wilcoxon p={fmt(tests_primary['wilcoxon_p'])}; "
              f"Cohen's d={fmt(tests_primary['cohens_d'])}")
    md.append(f"- missing entries: {len(missing)}")
    md.append(f"- v3 recompute check: {json.dumps({k: v for k, v in v3check.items() if k != 'path'}, ensure_ascii=False)}")
    if len(delta_by_sid) < 2:
        md.append("- NOTE: pilot with <2 subjects; CI not computed; descriptive only.")
    md.append("\n## Secondary endpoints\n")
    md.append("| endpoint | n | diff mean | paired t p |")
    md.append("|---|---:|---:|---:|")
    for k, v in secondary.items():
        md.append(f"| {k} | {v['n']} | {fmt(v['diff_mean'])} | {fmt(v['tests']['paired_t_p'])} |")
    md.append("\n## Per-target (exploratory, BH)\n")
    md.append("| target | n | delta mean | paired t p | BH q |")
    md.append("|---|---:|---:|---:|---:|")
    for x in per_target:
        md.append(f"| {x['target']} | {x['n']} | {fmt(x['delta_mean'])} | "
                  f"{fmt(x['paired_t_p'])} | {fmt(x['paired_t_p_bh'])} |")
    md.append("\n## Per-dose (exploratory, BH)\n")
    md.append("| dose mA | n | delta mean | paired t p | BH q |")
    md.append("|---|---:|---:|---:|---:|")
    for x in per_dose:
        md.append(f"| {x['dose_mA']:g} | {x['n']} | {fmt(x['delta_mean'])} | "
                  f"{fmt(x['paired_t_p'])} | {fmt(x['paired_t_p_bh'])} |")
    md.append("\n## Three-arm reference (75-electrode GA / v3 experimental / v4 experimental)\n")
    md.append("| subset | n | baseline | v3 | v4 | delta v4-v3 | delta v4-base | delta v3-base |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    entries = [("overall", three_arm["overall"])]
    entries += [(f"{x['dose_mA']:g} mA", x) for x in three_arm["per_dose"]]
    entries += [(x["target"], x) for x in three_arm["per_target"]]
    for label, e in entries:
        md.append(f"| {label} | {e['n']} | {fmt(e['baseline']['score'])} | {fmt(e['v3']['score'])} | "
                  f"{fmt(e['v4']['score'])} | {fmt(e['delta_v4_minus_v3'])} | "
                  f"{fmt(e['delta_v4_minus_baseline'])} | {fmt(e['delta_v3_minus_baseline'])} |")
    md.append("\n## Caveats\n")
    for c in caveats:
        md.append(f"- {c}")
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"[ti-planner] compare-v3 done: paired_ok={len(ok_rows)}/{len(rows)} "
          f"delta_mean={primary['delta_mean']} missing={len(missing)} "
          f"v3_recompute_passed={v3check.get('passed_experimental')} -> {out_dir}",
          flush=True)
    return 0 if not missing else 1
