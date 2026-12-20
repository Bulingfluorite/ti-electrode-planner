# -*- coding: utf-8 -*-
"""Target ROI specification loader and validator (stdlib only).

A target spec JSON makes target ROIs data rather than hard-coded code. Supported
target kinds:

  aal
      ROI = voxels whose integer AAL label is in ``labels`` (``label`` single is
      also accepted). Default denominator excludes the same labels.
  voxel_mask
      ROI = voxels where the subject mask file (``mask_file`` template with
      ``{sid}``) is true. Mask file can be .npz (key ``mask_key``, default
      ``mask``; fallback keys ``roi_mask`` / ``is_roi``) or .npy. Default
      denominator excludes every AAL label overlapping the ROI.
  mni_sphere
      ROI = voxels within ``radius_mm`` of ``center_mni`` (MNI mm), using
      ``mni_coords`` stored in the subject label .npz file.
  coord_sphere
      ROI = voxels within ``radius_mm`` of ``center`` in the subject coordinate
      space, using ``coords`` from the label .npz or leadingfield h5.

Every target may explicitly set ``exclude_labels`` to a list of integer AAL
labels or ``"overlap"``. For ``aal`` targets the default is its own labels;
for mask/sphere targets the default is overlap.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any

SCHEMA = "ti_planner.targets.v1"
KINDS = ("aal", "voxel_mask", "mni_sphere", "coord_sphere")
DEFAULT_LABELS_PATTERN = "{label_root}/{sid}_aal3v1.npz"
DEFAULT_VOXEL_PATTERN = "{voxel_root}/{sid}/voxel_gm.h5"
DEFAULT_LABELS_KEY = "labels"


class TargetSpecError(ValueError):
    """Raised for malformed target specs or missing target files."""


def _as_int_list(value: Any, field: str) -> list[int]:
    if isinstance(value, bool):
        raise TargetSpecError(f"{field} must be an integer or list of integers")
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for x in value:
            if isinstance(x, bool) or not isinstance(x, int):
                raise TargetSpecError(f"{field} must contain integers, got {x!r}")
            out.append(int(x))
        if not out:
            raise TargetSpecError(f"{field} must not be empty")
        return out
    raise TargetSpecError(f"{field} must be an integer or list of integers")


def _as_vec3(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise TargetSpecError(f"{field} must be a 3-number list [x, y, z]")
    out = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise TargetSpecError(f"{field} must contain numbers, got {x!r}")
        out.append(float(x))
    return out


def _parse_exclude(raw: Any, kind: str, roi_labels: list[int] | None) -> dict:
    if raw is None:
        if kind == "aal" and roi_labels:
            return {"mode": "labels", "labels": list(roi_labels)}
        return {"mode": "overlap", "labels": []}
    if isinstance(raw, str):
        if raw.strip().lower() == "overlap":
            return {"mode": "overlap", "labels": []}
        raise TargetSpecError("exclude_labels string must be 'overlap'")
    labels = _as_int_list(raw, "exclude_labels")
    return {"mode": "labels", "labels": labels}


def normalize_target(raw: dict, index: int = 0) -> dict:
    if not isinstance(raw, dict):
        raise TargetSpecError(f"target #{index} must be a JSON object")
    name = str(raw.get("name", "")).strip()
    if not name:
        raise TargetSpecError(f"target #{index} missing non-empty 'name'")
    kind = str(raw.get("kind", raw.get("type", ""))).strip().lower()
    if kind in ("mask", "voxel"):
        kind = "voxel_mask"
    if kind in ("sphere", "coord_ball"):
        kind = "coord_sphere"
    if kind in ("mni_ball", "mni"):
        kind = "mni_sphere"
    if kind not in KINDS:
        raise TargetSpecError(f"target {name!r}: kind must be one of {KINDS}, got {kind!r}")

    out = {
        "name": name,
        "kind": kind,
        "description": str(raw.get("description", "")).strip(),
        "labels_pattern": str(raw.get("labels_pattern", "")).strip(),
        "voxel_pattern": str(raw.get("voxel_pattern", "")).strip(),
        "labels_key": str(raw.get("labels_key", "")).strip(),
    }
    roi_labels = None
    if kind == "aal":
        if "labels" in raw:
            roi_labels = _as_int_list(raw["labels"], f"target {name!r} labels")
        elif "label" in raw:
            roi_labels = _as_int_list(raw["label"], f"target {name!r} label")
        else:
            raise TargetSpecError(f"target {name!r}: aal target requires 'labels' or 'label'")
        out["roi_labels"] = roi_labels
        out["label_names"] = raw.get("label_names", {})
    elif kind == "voxel_mask":
        mask_file = str(raw.get("mask_file", "")).strip()
        if not mask_file:
            raise TargetSpecError(f"target {name!r}: voxel_mask requires 'mask_file'")
        out["mask_file"] = mask_file
        out["mask_key"] = str(raw.get("mask_key", "mask")).strip() or "mask"
    elif kind == "mni_sphere":
        out["center_mni"] = _as_vec3(raw.get("center_mni"), f"target {name!r} center_mni")
        rad = raw.get("radius_mm")
        if isinstance(rad, bool) or not isinstance(rad, (int, float)) or float(rad) <= 0:
            raise TargetSpecError(f"target {name!r}: radius_mm must be > 0")
        out["radius_mm"] = float(rad)
    elif kind == "coord_sphere":
        out["center"] = _as_vec3(raw.get("center"), f"target {name!r} center")
        rad = raw.get("radius_mm")
        if isinstance(rad, bool) or not isinstance(rad, (int, float)) or float(rad) <= 0:
            raise TargetSpecError(f"target {name!r}: radius_mm must be > 0")
        out["radius_mm"] = float(rad)

    out["exclude"] = _parse_exclude(raw.get("exclude_labels"), kind, roi_labels)
    return out


def load_target_spec(path_or_obj) -> dict:
    """Load, validate and normalize a targets JSON file/dict."""
    if isinstance(path_or_obj, dict):
        obj = copy.deepcopy(path_or_obj)
    else:
        p = os.path.abspath(path_or_obj)
        if not os.path.exists(p):
            raise FileNotFoundError(f"target spec not found: {p}")
        with open(p, encoding="utf-8-sig") as f:
            obj = json.load(f)
    if not isinstance(obj, dict):
        raise TargetSpecError("target spec root must be a JSON object")
    defaults_raw = obj.get("defaults") or {}
    if not isinstance(defaults_raw, dict):
        raise TargetSpecError("'defaults' must be an object")
    defaults = {
        "labels_pattern": str(defaults_raw.get("labels_pattern", DEFAULT_LABELS_PATTERN)),
        "voxel_pattern": str(defaults_raw.get("voxel_pattern", DEFAULT_VOXEL_PATTERN)),
        "labels_key": str(defaults_raw.get("labels_key", DEFAULT_LABELS_KEY)),
    }
    raw_targets = obj.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise TargetSpecError("'targets' must be a non-empty list")
    targets = []
    seen = set()
    for i, raw in enumerate(raw_targets):
        t = normalize_target(raw, i)
        if t["name"] in seen:
            raise TargetSpecError(f"duplicate target name: {t['name']!r}")
        seen.add(t["name"])
        targets.append(t)
    subjects = obj.get("subjects", [])
    if subjects is None:
        subjects = []
    if not isinstance(subjects, list) or any(not isinstance(x, (str, int)) for x in subjects):
        raise TargetSpecError("'subjects' must be a list of subject ids")
    return {
        "schema": str(obj.get("schema", SCHEMA)),
        "path": os.path.abspath(path_or_obj) if not isinstance(path_or_obj, dict) else "",
        "defaults": defaults,
        "subjects": [str(x) for x in subjects],
        "targets": targets,
    }


def get_target(spec: dict, name: str) -> dict:
    for t in spec.get("targets", []):
        if t["name"] == name:
            return t
    names = [t["name"] for t in spec.get("targets", [])]
    raise TargetSpecError(f"target {name!r} not found in target spec; available: {names}")


def expand_pattern(pattern: str, *, sid: str, label_root: str = "", voxel_root: str = "") -> str:
    return (str(pattern)
            .replace("{sid}", str(sid))
            .replace("{label_root}", str(label_root))
            .replace("{voxel_root}", str(voxel_root)))


def resolve_subject_paths(target: dict, defaults: dict, sid: str,
                          label_root: str = "", voxel_root: str = "") -> tuple[str, str]:
    lp = target.get("labels_pattern") or defaults["labels_pattern"]
    vp = target.get("voxel_pattern") or defaults["voxel_pattern"]
    return (
        expand_pattern(lp, sid=sid, label_root=label_root, voxel_root=voxel_root),
        expand_pattern(vp, sid=sid, label_root=label_root, voxel_root=voxel_root),
    )
