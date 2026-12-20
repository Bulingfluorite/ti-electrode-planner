# -*- coding: utf-8 -*-
"""Workspace configuration, default paths and dose/penalty rules."""
from __future__ import annotations

import copy
import json
import os
import time

DEFAULT_CONFIG = {
    "paths": {
        "task_root": "/path/to/ti_data",
        "dataset_root": "/path/to/Berger_Dataset/subjects_extracted",
        "snapshot_root": "{task_root}/data_snapshot",
        "voxel_root": "{task_root}/pre_deal_voxel",
        "label_root": "",
        "features_root": "{task_root}/pre_deal/per_subject",
        "simnibs_python": "/path/to/SimNIBS/simnibs_env/bin/python3",
        "python": "python3",
    },
    "subjects": [
        "559053", "102311", "257946", "195041", "459453",
        "299154", "159340", "519950", "102816", "151829",
    ],
    "target_order": ["M1_L", "rHC_deep", "DLPFC_L", "SMA_L"],
    "dense": {
        "d_min_mm": 15.0,
        "r_band_mm": 30.0,
        "margin_mm": 5.0,
        "patch_geometry": "plane ellipse 10x10 mm thickness 4 mm (same as original 75)",
    },
    "ga": {
        "pop": 100,
        "gens": 25,
        "rounds": 1,
        "auto_gens": False,
        "max_gens": 50,
        "auto_rounds": False,
        "min_rounds": 2,
        "max_rounds": 5,
        "round_tol": 0.002,
        "round_patience": 2,
        "plateau_tol": 0.002,
        "plateau_patience": 3,
        "mutation": 0.4,
        "elite": 0.05,
        "crossover": 0.5,
        "parents": 0.2,
        "stage1_step_mA": 0.05,
        "stage1_grid": "legacy",
        "stage2_step_mA": 0.01,
        "stage2": {
            "mode": "fixed",
            "metric": "e_roi",
            "gain_tol": 0.015,
            "steps_mA": [0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001],
            "min_step_mA": 0.001,
            "monotone_series": "running_max",
        },
        "seed_base": 20261215,
        "threshold_v_per_m": 0.2,
        "doses_mA": [4.0, 8.0],
        "penalty_rules": [
            {"max_mA": 4.0, "eps": 0.1, "lambda": 100.0},
            {"max_mA": 8.0, "eps": 0.3, "lambda": 30.0},
        ],
    },
    "saturation": {
        "currents_mA": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0],
        "metric": "score",
        "top_k": 20,
        "step_mA": 0.05,
        "early_stop_ratio": 0.95,
        "fit_ratio": 0.95,
    },
    "convergence": {
        "steps_mA": [0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.005, 0.0025, 0.002, 0.001],
        "top_k": 5,
        "ratio": 0.95,
        "early_stop_ratio": 0.95,
        "plateau_tol": 0.002,
        "step_tol": 0.0002,
    },
    "workspace": {
        "created": "",
    },
}

WORKSPACE_DIRS = [
    "dense", "leadfield", "ga", "saturation", "reports", "logs", "configs",
]


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def expand_paths(cfg: dict) -> dict:
    """Expand {task_root} style placeholders in cfg['paths'] in place."""
    cfg = deep_merge(DEFAULT_CONFIG, cfg or {})
    paths = cfg["paths"]
    task = paths.get("task_root", "")
    for key, val in list(paths.items()):
        if isinstance(val, str) and "{task_root}" in val:
            paths[key] = val.replace("{task_root}", task)
    return cfg


def load_config(workspace: str | None = None, config_path: str | None = None) -> dict:
    path = config_path or (os.path.join(workspace, "config.json") if workspace else None)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        return expand_paths(deep_merge(DEFAULT_CONFIG, user))
    return expand_paths(DEFAULT_CONFIG)


def init_workspace(workspace: str, force: bool = False) -> str:
    os.makedirs(workspace, exist_ok=True)
    for d in WORKSPACE_DIRS:
        os.makedirs(os.path.join(workspace, d), exist_ok=True)
    cfg_path = os.path.join(workspace, "config.json")
    if os.path.exists(cfg_path) and not force:
        return cfg_path
    cfg = deep_merge(DEFAULT_CONFIG, {"workspace": {"created": time.strftime("%Y-%m-%d %H:%M:%S")}})
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg_path


def penalty_for_total(total_mA: float, cfg: dict | None = None) -> tuple[float, float]:
    """Return (eps, lambda) for any total current using piecewise-linear interpolation.

    Rules sorted by max_mA. For totals <= first max, first rule; between anchors
    linearly interpolate eps and lambda; above last anchor, use last rule.
    """
    rules = None
    if cfg:
        rules = cfg.get("ga", {}).get("penalty_rules")
    if not rules:
        rules = DEFAULT_CONFIG["ga"]["penalty_rules"]
    rules = sorted(rules, key=lambda r: float(r["max_mA"]))
    s = float(total_mA)
    if s <= float(rules[0]["max_mA"]):
        return float(rules[0]["eps"]), float(rules[0]["lambda"])
    if s >= float(rules[-1]["max_mA"]):
        return float(rules[-1]["eps"]), float(rules[-1]["lambda"])
    for a, b in zip(rules[:-1], rules[1:]):
        sa, sb = float(a["max_mA"]), float(b["max_mA"])
        if sa <= s <= sb:
            t = (s - sa) / (sb - sa)
            eps = float(a["eps"]) + t * (float(b["eps"]) - float(a["eps"]))
            lam = float(a["lambda"]) + t * (float(b["lambda"]) - float(a["lambda"]))
            return eps, lam
    return float(rules[-1]["eps"]), float(rules[-1]["lambda"])
