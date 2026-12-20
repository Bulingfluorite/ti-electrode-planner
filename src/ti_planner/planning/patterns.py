# -*- coding: utf-8 -*-
"""Zone-occupancy electrode distribution patterns (protocol v4, D7-B).

Direct replacement of the v3 4-bit binary hotspot masks:

* a constrained pattern is a count vector ``c = (c0, ..., c_{K-1})`` over the
  K target-specific hot zones (shallow K=2, deep K=4), with ``sum(c) == 4``;
* the code is the decimal string of the vector, e.g. shallow ``"31"`` / ``"40"``
  and deep ``"1111"`` / ``"2101"``;
* slot order (e0..e3) is arbitrary (count-only semantics, D2-A);
* the unconstrained baseline (``--pattern any``) is still supported for the
  75-electrode prior/control GA runs and is represented by
  ``ZonePatternSpec(name="any", zone_names=(), allowed_patterns=None)``.

All old binary mask APIs (allowed_masks / 4-bit presets / prior_v2) were removed
and raise a clear migration error pointing at ``--pattern prior_v4`` with
``--patterns-v4`` / ``--allowed-zone-patterns``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

MIGRATION_HINT = (
    "v3 派生格式已直接替换，请用 v4 prior/dense 管线重新生成 "
    "(infer-prior --phase zones/patterns -> generate-dense) 并改用 "
    "--pattern prior_v4 --patterns-v4 <prior/patterns_v4.json> "
    "(或 --allowed-zone-patterns \"1111,2101\")；--pattern any 仅保留给 "
    "prior/control 75 电极 unconstrained 基线"
)


@dataclass(frozen=True)
class ZonePatternSpec:
    """Zone occupancy pattern constraint for one (sid, target) case."""

    name: str
    zone_names: tuple[str, ...]
    allowed_patterns: tuple[tuple[int, ...], ...] | None  # None == unconstrained

    @property
    def constrained(self) -> bool:
        return self.allowed_patterns is not None

    @property
    def n_zones(self) -> int:
        return len(self.zone_names)

    @property
    def allowed_codes(self) -> tuple[str, ...]:
        if not self.constrained:
            return ()
        return tuple(zone_pattern_code(p) for p in self.allowed_patterns)


def zone_pattern_code(counts) -> str:
    """Encode a zone occupancy count vector as its decimal string code."""
    vals = [int(x) for x in counts]
    if not vals:
        raise ValueError("empty zone occupancy vector")
    if any(v < 0 or v > 4 for v in vals):
        raise ValueError(f"zone occupancy counts must be in 0..4, got {vals}")
    if sum(vals) != 4:
        raise ValueError(f"zone occupancy counts must sum to 4, got {vals}")
    return "".join(str(v) for v in vals)


def _split_codes(codes) -> list:
    if isinstance(codes, str):
        s = codes.strip()
        if not s:
            raise ValueError("empty zone pattern code set")
        if s.startswith("["):
            try:
                loaded = json.loads(s)
            except Exception as e:
                raise ValueError(f"invalid zone pattern JSON: {codes!r} ({e})") from e
            if not isinstance(loaded, (list, tuple)):
                raise ValueError(
                    f"zone pattern JSON must be a list, got {type(loaded).__name__}")
            return list(loaded)
        return [x.strip() for x in s.replace(";", ",").split(",") if x.strip() != ""]
    if isinstance(codes, (list, tuple, set)):
        return list(codes)
    raise ValueError(f"unsupported zone pattern container {type(codes).__name__}: {codes!r}")


def normalize_zone_patterns(codes, n_zones: int) -> tuple[tuple[int, ...], ...]:
    """Parse / validate zone occupancy pattern codes into unique count tuples.

    Each code must have exactly ``n_zones`` digits (0..4) summing to 4.
    """
    try:
        nz = int(n_zones)
    except Exception as e:
        raise ValueError(f"invalid n_zones: {n_zones!r}") from e
    if nz <= 0:
        raise ValueError(f"n_zones must be positive, got {n_zones!r}")
    raw = _split_codes(codes)
    if not raw:
        raise ValueError("empty zone pattern set")
    out: list[tuple[int, ...]] = []
    for item in raw:
        if isinstance(item, str):
            s = item.strip()
            if len(s) != nz or any(ch < "0" or ch > "9" for ch in s):
                raise ValueError(
                    f"invalid zone pattern {item!r}: expected exactly {nz} digits (deep=4, shallow=2)")
            counts = tuple(int(ch) for ch in s)
        elif isinstance(item, (list, tuple)):
            if len(item) != nz:
                raise ValueError(
                    f"invalid zone pattern {item!r}: expected length {nz}, got {len(item)}")
            try:
                counts = tuple(int(x) for x in item)
            except Exception as e:
                raise ValueError(f"invalid zone pattern {item!r}: {e}") from e
            if any(int(x) != x for x in item):
                raise ValueError(f"zone pattern counts must be integers: {item!r}")
        else:
            raise ValueError(f"unsupported zone pattern item {item!r}")
        if any(v < 0 or v > 4 for v in counts):
            raise ValueError(f"zone pattern {item!r}: counts must be in 0..4")
        if sum(counts) != 4:
            raise ValueError(f"zone pattern {item!r}: counts must sum to 4, got {sum(counts)}")
        if counts not in out:
            out.append(counts)
    return tuple(out)


def parse_zone_patterns(codes, n_zones: int, zone_names=None,
                        name: str = "prior_v4") -> ZonePatternSpec:
    """Parse ``'1111,2101'`` / ``['31','40']`` into a ZonePatternSpec."""
    if zone_names is None:
        znames = tuple(f"zone{i}" for i in range(int(n_zones)))
    else:
        znames = tuple(str(x) for x in zone_names)
    if len(znames) != int(n_zones):
        raise ValueError(
            f"zone_names length {len(znames)} != n_zones {int(n_zones)}")
    if len(set(znames)) != len(znames) or any(z == "" for z in znames):
        raise ValueError(f"invalid zone_names: {znames!r}")
    pats = normalize_zone_patterns(codes, int(n_zones))
    return ZonePatternSpec(name=str(name), zone_names=znames, allowed_patterns=pats)


def load_patterns_v4(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"patterns_v4.json not found: {path}")
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    schema = data.get("schema")
    if schema != "ti_planner.patterns.v4":
        if schema in (None, "ti_planner.patterns.v2") or "allowed_masks" in json.dumps(data)[:2000]:
            raise ValueError(
                f"legacy prior patterns format ({schema!r}) rejected at {path}: {MIGRATION_HINT}")
        raise ValueError(f"unsupported patterns schema {schema!r} in {path}; expected ti_planner.patterns.v4")
    return data


def load_zone_pattern_entry(patterns_v4_path: str, sid: str, target: str) -> dict:
    data = load_patterns_v4(patterns_v4_path)
    key = f"{sid}|{target}"
    targets = data.get("targets", {})
    if key not in targets:
        raise KeyError(f"case {key!r} not found in patterns_v4.json ({patterns_v4_path})")
    return targets[key]


def parse_zone_pattern_from_json(patterns_v4_path: str, sid: str, target: str) -> ZonePatternSpec:
    """Load allowed zone occupancy patterns for one (sid, target) case."""
    entry = load_zone_pattern_entry(patterns_v4_path, sid, target)
    n_zones = int(entry.get("n_zones", 0))
    zone_order = entry.get("zone_order")
    if not n_zones or not zone_order or len(zone_order) != n_zones:
        raise ValueError(
            f"case {sid}|{target} in {patterns_v4_path}: invalid n_zones/zone_order "
            f"({n_zones}, {zone_order!r})")
    codes = entry.get("allowed_zone_patterns", [])
    if not codes:
        raise ValueError(f"case {sid}|{target} has empty allowed_zone_patterns in {patterns_v4_path}")
    return parse_zone_patterns(codes, n_zones, zone_names=zone_order, name="prior_v4")


def feasible_zone_patterns(spec: ZonePatternSpec,
                           zone_capacities: list[int]) -> list[tuple[int, ...]]:
    """Filter allowed patterns to those realizable with the zone pool sizes."""
    if not spec.constrained:
        return []
    caps = [int(x) for x in zone_capacities]
    if len(caps) != spec.n_zones:
        raise ValueError(
            f"zone_capacities length {len(caps)} != n_zones {spec.n_zones} for pattern {spec.name!r}")
    if any(c < 0 for c in caps):
        raise ValueError(f"zone capacities must be non-negative: {caps}")
    return [p for p in spec.allowed_patterns
            if all(int(c) <= cap for c, cap in zip(p, caps))]


def check_zone_pattern_feasible(spec: ZonePatternSpec,
                                zone_capacities: list[int]) -> list[tuple[int, ...]]:
    """Validate that at least one allowed zone pattern fits the zone pools."""
    if not spec.constrained:
        return []
    caps = [int(x) for x in zone_capacities]
    if sum(caps) < 4:
        raise ValueError(
            f"pool too small: total zone capacity {sum(caps)} (<4) for pattern {spec.name!r}")
    feasible = feasible_zone_patterns(spec, caps)
    if not feasible:
        raise ValueError(
            f"pattern {spec.name!r} infeasible: zone_capacities={caps}, "
            f"allowed_zone_patterns={list(spec.allowed_codes)}")
    return feasible


def parse_pattern(name: str | None = None, k_in=None, allowed_masks=None,
                  allowed_zone_patterns=None, n_zones=None, zone_names=None) -> ZonePatternSpec:
    """Resolve a v4 GA pattern spec (``any`` or ``prior_v4``).

    Old v3 binary-mask arguments / presets raise a migration error.
    """
    if allowed_masks is not None and str(allowed_masks).strip() != "":
        raise ValueError(f"--allowed-masks 已废弃（v3 4-bit binary mask 约束已移除）：{MIGRATION_HINT}")
    if k_in is not None and not (
            isinstance(k_in, str) and k_in.strip() == ""
            or isinstance(k_in, (list, tuple, set)) and len(k_in) == 0):
        raise ValueError(f"--k-in / 4-bit binary pattern presets 已移除：{MIGRATION_HINT}")
    nm = (name or "any").strip().lower()
    if nm == "any":
        if allowed_zone_patterns is not None and str(allowed_zone_patterns).strip() not in ("", "[]"):
            raise ValueError("--allowed-zone-patterns requires --pattern prior_v4 (not --pattern any)")
        return ZonePatternSpec("any", (), None)
    if nm == "prior_v4":
        if allowed_zone_patterns is None or str(allowed_zone_patterns).strip() in ("", "[]"):
            raise ValueError(
                "--pattern prior_v4 requires --patterns-v4 <patterns_v4.json> or "
                "--allowed-zone-patterns \"1111,2101,...\"")
        if n_zones is None:
            if zone_names is not None:
                n_zones = len(zone_names)
            else:
                raise ValueError("n_zones or zone_names is required to parse allowed_zone_patterns")
        return parse_zone_patterns(allowed_zone_patterns, int(n_zones),
                                   zone_names=zone_names, name="prior_v4")
    if nm in ("prior_v2", "all_in", "three_in_one_out", "one_in", "two_in", "pair_in",
              "pair_in_second_out", "pair_out", "second_pair_in", "custom") or nm.startswith("k_in_"):
        raise ValueError(f"pattern {nm!r} 已移除（v3 4-bit binary mask/preset）：{MIGRATION_HINT}")
    raise ValueError(
        f"unknown pattern {name!r}; v4 supports 'any' (unconstrained baseline) and "
        f"'prior_v4' (zone occupancy patterns)")


def describe_patterns() -> str:
    lines = [
        "any       no zone constraint (prior/control 75-electrode unconstrained baseline)",
        "prior_v4  per-(sid,target) allowed zone occupancy count patterns from patterns_v4.json",
        "          shallow (K=2): 2 digits, e.g. 31 (main3+secondary1), 22, 40 (all main)",
        "          deep    (K=4): 4 digits, e.g. 1111 (one per zone), 2101 (zone0x2,zone1x1,zone3x1)",
        "          count-only semantics: slot order e0..e3 is arbitrary; sum(counts)==4",
    ]
    return "\n".join(lines)
