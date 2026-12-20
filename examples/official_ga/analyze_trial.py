#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example analysis driver: paired stats for protocol.json results."""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=os.path.join(HERE, "protocol.json"))
    ap.add_argument("--results-dir", required=True, help="directory containing <target>/all_runs.csv")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    proto_path = os.path.abspath(a.protocol)
    with open(proto_path, encoding="utf-8-sig") as f:
        proto = json.load(f)
    target_spec = os.path.abspath(os.path.join(os.path.dirname(proto_path), proto["target_spec"]))
    from ti_planner.benchmark.analysis import analyze_official_results
    summary = analyze_official_results(
        a.results_dir, target_spec, sids=proto["subjects"],
        out_dir=a.out_dir or a.results_dir, seeds=proto.get("seeds", 8),
        n_boot=a.n_boot, boot_seed=proto.get("seed_base", 20261218))
    md_path = os.path.join(a.out_dir or a.results_dir, "official_summary.md")
    print(open(md_path, encoding="utf-8").read())
    print("summary json:", os.path.join(a.out_dir or a.results_dir, "official_summary.json"))
    print("paired runs:", summary.get("n_paired_runs"))


if __name__ == "__main__":
    main()
