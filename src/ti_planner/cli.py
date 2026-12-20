# -*- coding: utf-8 -*-
"""ti-planner command line interface."""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .core.config import init_workspace
from .planning.patterns import describe_patterns


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ti-planner",
        description="Dense-electrode + distribution-pattern constrained GA brain electrode planner",
    )
    p.add_argument("--version", action="version", version=f"ti-planner {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # init
    sp = sub.add_parser("init", help="initialize a workspace directory and config.json")
    sp.add_argument("workspace", nargs="?", default="ti_workspace")
    sp.add_argument("--force", action="store_true", help="overwrite existing config.json")
    sp.set_defaults(func=cmd_init)

    # patterns
    sp = sub.add_parser("patterns", help="list built-in electrode distribution patterns")
    sp.set_defaults(func=cmd_patterns)

    # infer-prior (per-target zones + occupancy patterns)
    sp = sub.add_parser("infer-prior",
                        help="infer independent per-target electrode zones and zone-occupancy patterns")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="")
    sp.add_argument("--phase", choices=["zones", "patterns", "all"], default="all")
    sp.add_argument("--prior-dir", default="", help="default {workspace}/prior/ga")
    sp.add_argument("--out-dir", default="", help="default {workspace}/prior")
    sp.add_argument("--zones", default="", help="zones_v4.json path (patterns phase; default {out_dir}/zones_v4.json)")
    sp.add_argument("--features-root", default="", help="override config paths.features_root")
    sp.add_argument("--sids", default="", help="optional comma-separated subject filter")
    sp.add_argument("--targets", default="", help="optional comma-separated target filter")
    sp.add_argument("--cohort", action="store_true", help="force cohort mode (D8-A)")
    sp.add_argument("--single-subject", action="store_true",
                    help="force single-subject unstable fallback (D8-A)")
    sp.set_defaults(func=cmd_infer_prior)

    # generate-dense (zone-aware)
    sp = sub.add_parser("generate-dense", help="generate zone-aware dense electrodes for one subject")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="", help="workspace config.json")
    sp.add_argument("--sid", required=True)
    sp.add_argument("--zones", default="", help="zones_v4_subject/{sid}.json (default {workspace}/prior/zones_v4_subject/{sid}.json)")
    sp.add_argument("--patterns", default="", help="patterns_v4.json (default {workspace}/prior/patterns_v4.json)")
    sp.add_argument("--hotspots", default="", help=argparse.SUPPRESS)
    sp.add_argument("--out-dir", default="")
    sp.add_argument("--features", default="", help="optional path to features.npz")
    sp.add_argument("--skin", default="", help="optional path to m2m skin.stl")
    sp.add_argument("--target-order", default="")
    sp.add_argument("--dense-total-per-target", type=int, default=12, help="total target dense budget per target (D6-A default 12)")
    sp.add_argument("--min-q", type=int, default=4, help="requested per-zone quota floor (default 4; capped by budget/K)")
    sp.add_argument("--n-anchor", type=int, default=3, help="anchors per zone (default 3, min 1)")
    sp.add_argument("--d-min", type=float, default=None)
    sp.add_argument("--r-band", type=float, default=None)
    sp.add_argument("--margin", type=float, default=None)
    sp.set_defaults(func=cmd_generate_dense)

    # prep-leadfield
    sp = sub.add_parser("prep-leadfield", help="rebuild surface+volume leadfields and extended h5")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="")
    sp.add_argument("--sid", required=True)
    sp.add_argument("--dense-config", default="")
    sp.add_argument("--out-dir", default="")
    sp.add_argument("--mode", choices=["all", "surface", "volume", "ext"], default="all")
    sp.add_argument("--cpus", type=int, default=6)
    sp.add_argument("--simnibs-python", default="")
    sp.add_argument("--extra-voxel-rois", default="DLPFC_L,SMA_L")
    sp.add_argument("--skip-volume", action="store_true")
    sp.add_argument("--overwrite", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_prep_leadfield)

    # run-ga
    sp = sub.add_parser("run-ga", help="run distribution-pattern constrained GA + Stage2")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="", help="workspace config.json")
    sp.add_argument("--sid", required=True)
    sp.add_argument("--target", required=True)
    sp.add_argument("--itotal", type=float, default=4.0)
    sp.add_argument("--dense-config", default="")
    sp.add_argument("--leadfield-dir", default="")
    sp.add_argument("--surface", default="")
    sp.add_argument("--voxel", default="")
    sp.add_argument("--pool", default="target_dense",
                    choices=["original", "target_dense", "target_and_control", "full"])
    sp.add_argument("--pool-eids", default="")
    sp.add_argument("--region", default="H_target",
                    choices=["H_target", "H_control", "none", "hotspot_original"],
                    help="legacy/debug option; zone patterns do not use --region")
    sp.add_argument("--region-eids", default="")
    sp.add_argument("--pattern", default="any",
                    help="'any' (unconstrained baseline) or 'prior_v4' (zone occupancy patterns)")
    sp.add_argument("--patterns-v4", default="",
                    help="patterns_v4.json path (auto reads per-case allowed_zone_patterns for --pattern prior_v4)")
    sp.add_argument("--allowed-zone-patterns", default="",
                    help="explicit zone occupancy codes, e.g. \"1111,2101\" (deep) or \"31,40\" (shallow); mutually exclusive with --patterns-v4")
    sp.add_argument("--k-in", default="", help=argparse.SUPPRESS)
    sp.add_argument("--allowed-masks", default="", help=argparse.SUPPRESS)
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--seed-indices", default="")
    sp.add_argument("--case-index", type=int, default=None)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--batch-candidates", type=int, default=96)
    sp.add_argument("--pop", type=int, default=None)
    sp.add_argument("--gens", type=int, default=None,
                    help="GA generations per seed (0 or --auto-gens: adaptive stop on metric plateau up to --max-gens)")
    sp.add_argument("--auto-gens", action="store_true",
                    help="stop each seed adaptively when relative gain over --plateau-patience generations < --plateau-tol")
    sp.add_argument("--max-gens", type=int, default=None, help="upper bound for auto gens (default 50)")
    sp.add_argument("--rounds", type=int, default=None,
                    help="outer optimization rounds (GA+Stage2 restarts with new seeds); 0 or --auto-rounds: stop on plateau")
    sp.add_argument("--auto-rounds", action="store_true", help="autonomously stop outer rounds on metric plateau")
    sp.add_argument("--min-rounds", type=int, default=None)
    sp.add_argument("--max-rounds", type=int, default=None, help="upper bound for auto rounds (default 5)")
    sp.add_argument("--round-tol", type=float, default=None, help="relative gain threshold for round plateau (default 0.002)")
    sp.add_argument("--round-patience", type=int, default=None, help="consecutive low-gain rounds before auto stop (default 2)")
    sp.add_argument("--plateau-tol", type=float, default=None,
                    help="relative gain threshold for GA generation plateau (default 0.002)")
    sp.add_argument("--plateau-patience", type=int, default=None,
                    help="generation window for plateau check (default 3)")
    sp.add_argument("--no-convergence", action="store_true",
                    help="skip fixed-total generation/current-step saturation analysis")
    sp.add_argument("--no-step-curve", action="store_true",
                    help="skip only the current-step refinement scan in convergence analysis")
    sp.add_argument("--convergence-top-k", type=int, default=None, help="top montages rescored across current steps (default 5)")
    sp.add_argument("--convergence-steps", default="", help="comma-separated current steps coarse->fine, e.g. 0.2,0.1,0.05,0.02,0.01,0.005,0.001")
    sp.add_argument("--trace-out", default="", help="optional path for per-run optimization_trace.csv")
    sp.add_argument("--stage1-step", type=float, default=None)
    sp.add_argument("--stage1-grid", choices=["ga21", "legacy"], default=None,
                    help="Stage1 current grid: ga21 = protocol v3.1 G-a 21 points; legacy = old 0.05 half grid")
    sp.add_argument("--stage2-step", type=float, default=None)
    sp.add_argument("--stage2-budget-sec", type=float, default=5400.0)
    sp.add_argument("--stage2-chunk-montages", type=int, default=16)
    sp.add_argument("--stage2-adaptive", action="store_true",
                    help="enable protocol v3.1 S2-adaptive saturation refinement")
    sp.add_argument("--stage2-fixed", action="store_true",
                    help="force legacy fixed-step Stage2 even if config sets adaptive_saturation")
    sp.add_argument("--stage2-gain-tol", type=float, default=None,
                    help="adaptive relative gain tolerance (default 0.015)")
    sp.add_argument("--stage2-metric", choices=["e_roi"], default=None,
                    help="adaptive saturation metric (default e_roi)")
    sp.add_argument("--stage2-steps", default="",
                    help="comma-separated adaptive current steps coarse->fine")
    sp.add_argument("--eval-bed", choices=["legacy", "aal3v1"], default="legacy",
                    help="evaluation backend: legacy surface+voxel CaseEvaluator or aal3v1 AAL labels")
    sp.add_argument("--labels-npz", default="",
                    help="AAL3v1 labels npz (default config paths.label_root/{sid}_aal3v1.npz)")
    sp.add_argument("--roi-label", type=int, default=None,
                    help="override AAL3v1 ROI label (default mapping per protocol v3.1)")
    sp.add_argument("--stage1-only", action="store_true")
    sp.add_argument("--no-stage2-resume", action="store_true")
    sp.add_argument("--no-early-stop", action="store_true",
                    help="explicitly disable early stopping")
    sp.add_argument("--eps", type=float, default=None)
    sp.add_argument("--lam", type=float, default=None)
    sp.add_argument("--early-stop-from", default="", help="saturation.json path")
    sp.add_argument("--early-stop-target", type=float, default=None)
    sp.add_argument("--early-stop-ratio", type=float, default=None)
    sp.add_argument("--min-gens", type=int, default=3)
    sp.add_argument("--patience", type=int, default=None)
    sp.add_argument("--out-dir", default="")
    sp.set_defaults(func=cmd_run_ga)

    # converge (fixed-total-current saturation)
    sp = sub.add_parser("converge", help="fixed-total-current saturation: GA generation saturation + current-step saturation")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="")
    sp.add_argument("--sid", required=True)
    sp.add_argument("--target", required=True)
    sp.add_argument("--itotal", type=float, default=4.0)
    sp.add_argument("--dense-config", default="")
    sp.add_argument("--leadfield-dir", default="")
    sp.add_argument("--surface", default="")
    sp.add_argument("--voxel", default="")
    sp.add_argument("--pool", default="target_dense",
                    choices=["original", "target_dense", "target_and_control", "full"])
    sp.add_argument("--pool-eids", default="")
    sp.add_argument("--ga-dir", default="", help="GA case dir with stage1_history.csv / stage2/stage2_per_montage.csv")
    sp.add_argument("--history-csv", default="", help="optional stage1_history.csv path")
    sp.add_argument("--montages-csv", default="", help="optional stage2_per_montage.csv for current-step scan")
    sp.add_argument("--top-k", type=int, default=None, help="top montages for current-step scan (default 5)")
    sp.add_argument("--steps", default="", help="current steps coarse->fine (default 0.2,...,0.001)")
    sp.add_argument("--ratio", type=float, default=None)
    sp.add_argument("--early-stop-ratio", type=float, default=None)
    sp.add_argument("--tol", type=float, default=None, help="relative-gain tolerance for generation plateau")
    sp.add_argument("--step-tol", type=float, default=None, help="relative-gain tolerance for current-step plateau")
    sp.add_argument("--eps", type=float, default=None)
    sp.add_argument("--lam", type=float, default=None)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--batch-candidates", type=int, default=96)
    sp.add_argument("--no-step-curve", action="store_true", help="history-only analysis (no torch required)")
    sp.add_argument("--require-history", action="store_true")
    sp.add_argument("--out-dir", default="")
    sp.set_defaults(func=cmd_converge)

    # saturation
    sp = sub.add_parser("saturation", help="multi-electrode / multi-current saturation test and early-stop target")
    sp.add_argument("--workspace", default="")
    sp.add_argument("--config", default="")
    sp.add_argument("--sid", required=True)
    sp.add_argument("--target", required=True)
    sp.add_argument("--itotal", type=float, default=4.0)
    sp.add_argument("--dense-config", default="")
    sp.add_argument("--leadfield-dir", default="")
    sp.add_argument("--surface", default="")
    sp.add_argument("--voxel", default="")
    sp.add_argument("--pool", default="target_dense",
                    choices=["original", "target_dense", "target_and_control", "full"])
    sp.add_argument("--pool-eids", default="")
    sp.add_argument("--montages-csv", default="")
    sp.add_argument("--ga-dir", default="")
    sp.add_argument("--top-k", type=int, default=20)
    sp.add_argument("--currents", default="2,4,6,8,10,12,16")
    sp.add_argument("--step", type=float, default=0.05)
    sp.add_argument("--metric", choices=["score", "e_roi"], default="score")
    sp.add_argument("--ratio", type=float, default=0.95)
    sp.add_argument("--early-stop-ratio", type=float, default=0.95)
    sp.add_argument("--eps", type=float, default=None)
    sp.add_argument("--lam", type=float, default=None)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--batch-candidates", type=int, default=96)
    sp.add_argument("--out-dir", default="")
    sp.set_defaults(func=cmd_saturation)

    # experiment-v4: full workflow orchestrator
    sp = sub.add_parser("experiment-v4",
                        help="run the full ti-planner workflow (reuse-baselines/infer-zones/infer-patterns/dense/leadfield/control/experimental/analyze)")
    sp.add_argument("--workspace", required=True)
    sp.add_argument("--config", default="", help="workspace config.json (default {workspace}/config.json)")
    sp.add_argument("--phase", default="all",
                    choices=["all", "reuse-baselines", "prior", "infer-zones", "infer-patterns",
                             "dense", "leadfield", "control", "experimental", "analyze",
                             "compare-v3"])
    sp.add_argument("--sids", default="", help="comma-separated subject ids (default config subjects)")
    sp.add_argument("--targets", default="", help="comma-separated targets (default config target_order)")
    sp.add_argument("--doses", default="4,8", help="comma-separated total currents mA (default 4,8)")
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--cpus", type=int, default=6)
    sp.add_argument("--workers", type=int, default=1)
    sp.add_argument("--resume", action="store_true",
                    help="skip runs whose status is already ok / artifacts complete")
    sp.add_argument("--no-resume", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--prior-dir", default="")
    sp.add_argument("--control-dir", default="")
    sp.add_argument("--patterns-v4", default="", help="default {workspace}/prior/patterns_v4.json")
    sp.add_argument("--extra-voxel-rois", default="")
    sp.add_argument("--dense-total-per-target", type=int, default=12)
    sp.add_argument("--leadfield-mode", choices=["all", "volume"], default="all",
                    help="leadfield phase: 'all' = surface+volume+ext; 'volume' = volume-only (volume + ext_voxel.h5)")
    sp.add_argument("--reuse-prior-dir", default="", help="v3 prior/ga root containing raw 4mA any stage1_population.csv to copy as read-only input")
    sp.add_argument("--reuse-control-dir", default="", help="v3 control/ga root containing raw 8mA any stage1_population.csv to copy")
    sp.add_argument("--v3-workspace", default="", help="v3 workspace root (read-only) for --phase compare-v3 against v3 experimental arm")
    sp.set_defaults(func=cmd_experiment_v4)

    # report
    sp = sub.add_parser("report", help="summarize GA/saturation outputs into Markdown")
    sp.add_argument("--workspace", default="ti_workspace")
    sp.add_argument("--ga-root", default="")
    sp.add_argument("--saturation-root", default="")
    sp.add_argument("--out", default="")
    sp.add_argument("--print", dest="print_stdout", action="store_true")
    sp.set_defaults(func=cmd_report)

    # target-check: validate arbitrary target spec against subject labels/voxel files
    sp = sub.add_parser("target-check", help="validate a target spec JSON and report ROI/exclusion voxel stats")
    sp.add_argument("--targets", required=True, help="target spec JSON (ti_planner.targets.v1)")
    sp.add_argument("--sids", default="", help="comma-separated subject ids; default uses target spec 'subjects'")
    sp.add_argument("--sid", default="", help="single subject id (optional)")
    sp.add_argument("--label-root", default="", help="root for {label_root} placeholder")
    sp.add_argument("--voxel-root", default="", help="root for {voxel_root} placeholder")
    sp.add_argument("--out", default="", help="optional output JSON path")
    sp.add_argument("--device", default="cpu")
    sp.set_defaults(func=cmd_target_check)

    # official-ga: official Stoupis objective + official/tool GA arms on arbitrary target specs
    sp = sub.add_parser("official-ga", help="run official Stoupis-aligned objective GA (official vs tool arms) for arbitrary target specs")
    sp.add_argument("--targets", required=True, help="target spec JSON")
    sp.add_argument("--target", required=True, help="target name from target spec")
    sp.add_argument("--sids", default="", help="comma-separated subject ids")
    sp.add_argument("--sid", default="", help="single subject id (optional)")
    sp.add_argument("--label-root", default="")
    sp.add_argument("--voxel-root", default="")
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--arms", default="official,tool")
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--gens", type=int, default=25,
                    help="official max_num_iteration (offspring rounds); tool uses gens+1 population generations")
    sp.add_argument("--pop", type=int, default=100)
    sp.add_argument("--seed-base", type=int, default=20261218)
    sp.add_argument("--threshold", type=float, default=0.2)
    sp.add_argument("--total-current-mA", type=float, default=2.0)
    sp.add_argument("--i-lo-mA", type=float, default=0.5)
    sp.add_argument("--i-step-mA", type=float, default=0.05)
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--batch-m", type=int, default=32)
    sp.add_argument("--current-chunk", type=int, default=21)
    sp.add_argument("--resume", action="store_true")
    sp.set_defaults(func=cmd_official_ga)

    # official-analyze: paired stats for official vs tool runs
    sp = sub.add_parser("official-analyze", help="paired statistics for official-ga results across targets")
    sp.add_argument("--results-dir", required=True)
    sp.add_argument("--targets", default="", help="optional target spec JSON for target order/metadata")
    sp.add_argument("--sids", default="", help="optional comma-separated subjects; default from target spec or results")
    sp.add_argument("--out-dir", default="")
    sp.add_argument("--seeds", type=int, default=8)
    sp.add_argument("--n-boot", type=int, default=5000)
    sp.add_argument("--boot-seed", type=int, default=20261218)
    sp.set_defaults(func=cmd_official_analyze)
    return p


def cmd_init(args) -> int:
    path = init_workspace(args.workspace, force=args.force)
    print(f"initialized workspace at {os.path.abspath(args.workspace)}")
    print(f"config: {path}")
    return 0


def cmd_patterns(args) -> int:
    print(describe_patterns())
    print("\nconstrained usage: run-ga --pattern prior_v4 --patterns-v4 <prior/patterns_v4.json> "
          "(or --allowed-zone-patterns \"1111,2101\" / \"31,40\")")
    return 0


def cmd_infer_prior(args) -> int:
    from .planning.prior import run_infer_prior
    try:
        return run_infer_prior(args)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_experiment_v4(args) -> int:
    from .workflows.experiment import run_experiment_v4
    try:
        return run_experiment_v4(args)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_generate_dense(args) -> int:
    try:
        from .planning.dense import run_generate_dense
    except ImportError as e:
        print(f"generate-dense requires numpy/scipy: {e}", file=sys.stderr)
        return 3
    try:
        return run_generate_dense(args)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_prep_leadfield(args) -> int:
    from .leadfield.prepare import run_prep_leadfield
    return run_prep_leadfield(args)


def cmd_run_ga(args) -> int:
    try:
        from .optimization.ga import run_ga_case
    except ImportError as e:
        print(f"run-ga import failed: {e}", file=sys.stderr)
        return 3
    try:
        return run_ga_case(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_converge(args) -> int:
    try:
        from .optimization.convergence import run_convergence
    except ImportError as e:
        print(f"converge import failed: {e}", file=sys.stderr)
        return 3
    try:
        return run_convergence(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_saturation(args) -> int:
    try:
        from .optimization.saturation import run_saturation
    except ImportError as e:
        print(f"saturation import failed: {e}", file=sys.stderr)
        return 3
    try:
        return run_saturation(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_report(args) -> int:
    from .workflows.report import run_report
    return run_report(args)


def cmd_target_check(args) -> int:
    from .core.target_spec import load_target_spec
    from .benchmark.runner import parse_sids, run_target_check
    try:
        spec = load_target_spec(args.targets)
        sids = parse_sids(args.sids or args.sid or ",".join(spec.get("subjects", [])))
        if not sids:
            print("[ti-planner] target-check requires --sids/--sid or 'subjects' in target spec",
                  file=sys.stderr)
            return 2
        report = run_target_check(args.targets, sids, label_root=args.label_root,
                                  voxel_root=args.voxel_root, out_json=args.out,
                                  device=args.device)
        print(f"target-check ok: {len(report['targets'])} targets x {len(report['subjects'])} subjects")
        if args.out:
            print(f"report: {os.path.abspath(args.out)}")
        return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_official_ga(args) -> int:
    try:
        from .benchmark.runner import parse_sids, run_official_trial
    except ImportError as e:
        print(f"official-ga import failed: {e}", file=sys.stderr)
        return 3
    try:
        sids = parse_sids(args.sids or args.sid)
        if not sids:
            print("[ti-planner] official-ga requires --sids or --sid", file=sys.stderr)
            return 2
        res = run_official_trial(
            args.targets, args.target, sids, args.out_dir,
            label_root=args.label_root, voxel_root=args.voxel_root,
            arms=args.arms, seeds=args.seeds, gens=args.gens, pop=args.pop,
            seed_base=args.seed_base, device=args.device,
            batch_m=args.batch_m, current_chunk=args.current_chunk,
            threshold=args.threshold, total_mA=args.total_current_mA,
            i_lo_mA=args.i_lo_mA, i_step_mA=args.i_step_mA, resume=args.resume)
        print(f"official-ga done: rows={res['n_rows']} ok={res['n_ok']} csv={res['out_csv']}")
        return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def cmd_official_analyze(args) -> int:
    try:
        from .benchmark.analysis import analyze_official_results
    except ImportError as e:
        print(f"official-analyze requires numpy/scipy: {e}", file=sys.stderr)
        return 3
    try:
        summary = analyze_official_results(
            args.results_dir, args.targets or None,
            sids=args.sids or None, out_dir=args.out_dir or args.results_dir,
            seeds=args.seeds, n_boot=args.n_boot, boot_seed=args.boot_seed)
        out_dir = args.out_dir or args.results_dir
        print(f"paired_runs={summary.get('n_paired_runs')} "
              f"targets={summary.get('targets_present')} out={os.path.abspath(out_dir)}")
        return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"[ti-planner] error: {e}", file=sys.stderr)
        return 3


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
