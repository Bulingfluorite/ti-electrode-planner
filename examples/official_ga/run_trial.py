#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example trial driver: run all targets from protocol.json via ti-planner CLI.

Usage:
  python examples/official_ga/run_trial.py \
    --label-root /path/to/labels --voxel-root /path/to/pre_deal_voxel \
    --out-root /path/to/results_root --workers 3 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=os.path.join(HERE, "protocol.json"))
    ap.add_argument("--targets", default="", help="optional comma-separated subset of target names")
    ap.add_argument("--label-root", required=True)
    ap.add_argument("--voxel-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-m", type=int, default=32)
    ap.add_argument("--current-chunk", type=int, default=21)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    proto_path = os.path.abspath(a.protocol)
    with open(proto_path, encoding="utf-8-sig") as f:
        proto = json.load(f)
    target_spec = os.path.abspath(os.path.join(os.path.dirname(proto_path), proto["target_spec"]))
    with open(target_spec, encoding="utf-8-sig") as f:
        spec = json.load(f)
    tnames = [t["name"] for t in spec["targets"]]
    if a.targets:
        wanted = [x.strip() for x in a.targets.split(",") if x.strip()]
        tnames = [x for x in wanted if x in tnames]
        if not tnames:
            raise SystemExit("no matching targets")
    sids = ",".join(str(x) for x in proto["subjects"])
    obj = proto.get("objective", {})
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    os.makedirs(a.out_root, exist_ok=True)

    procs = []
    results = {}
    for t in tnames:
        out_dir = os.path.join(a.out_root, "results", t)
        cmd = [
            sys.executable, "-m", "ti_planner", "official-ga",
            "--targets", target_spec, "--target", t, "--sids", sids,
            "--label-root", a.label_root, "--voxel-root", a.voxel_root,
            "--out-dir", out_dir, "--arms", ",".join(proto.get("arms", ["official", "tool"])),
            "--seeds", str(proto.get("seeds", 8)), "--gens", str(proto.get("gens", 25)),
            "--pop", str(proto.get("pop", 100)), "--seed-base", str(proto.get("seed_base", 20261218)),
            "--threshold", str(obj.get("threshold_V_per_m", 0.2)),
            "--total-current-mA", str(obj.get("total_current_mA", 2.0)),
            "--i-lo-mA", str(obj.get("i_lo_mA", 0.5)),
            "--i-step-mA", str(obj.get("i_step_mA", 0.05)),
            "--device", a.device, "--batch-m", str(a.batch_m),
            "--current-chunk", str(a.current_chunk),
        ]
        if a.resume:
            cmd.append("--resume")
        log_path = os.path.join(a.out_root, f"trial_{t}.log")
        lf = open(log_path, "w", encoding="utf-8")
        print("launch:", " ".join(cmd))
        procs.append((t, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), lf, log_path))
        while sum(1 for _, p, _, _ in procs if p.poll() is None) >= max(1, a.workers):
            for _, p, _, _ in procs:
                if p.poll() is None:
                    try:
                        p.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
    failed = []
    for t, p, lf, log_path in procs:
        rc = p.wait()
        lf.close()
        results[t] = rc
        print(f"target {t}: rc={rc} log={log_path}")
        if rc != 0:
            failed.append(t)
    if failed:
        raise SystemExit(f"failed targets: {failed}")
    print("all targets finished:", results)


if __name__ == "__main__":
    main()
