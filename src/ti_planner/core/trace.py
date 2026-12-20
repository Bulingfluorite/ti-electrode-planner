# -*- coding: utf-8 -*-
"""Per-run optimization trace CSV writer (stdlib only)."""
from __future__ import annotations

import time

from .io_utils import ensure_dir, write_csv

TRACE_FIELDS = [
    "event_index", "timestamp", "event", "round", "generation",
    "score", "score_seed_mean", "coverage", "e_roi", "v_off_vox", "v_off_surf",
    "i1_mA", "i2_mA", "elec4",
    "stage_elapsed_sec", "total_elapsed_sec",
    "saturation_value", "early_stop_target", "note",
]


class RunTrace:
    """Collects GA initial / per-stage / final metrics with elapsed time."""

    def __init__(self, t0: float | None = None):
        self.t0 = float(t0 if t0 is not None else time.time())
        self.rows: list[dict] = []

    def elapsed(self) -> float:
        return time.time() - self.t0

    def add(self, event: str, **kw) -> dict:
        row = {k: "" for k in TRACE_FIELDS}
        row["event_index"] = len(self.rows) + 1
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        row["event"] = event
        for k, v in kw.items():
            if k in row:
                row[k] = v
        row["total_elapsed_sec"] = round(self.elapsed(), 3)
        if row.get("stage_elapsed_sec") not in ("", None):
            try:
                row["stage_elapsed_sec"] = round(float(row["stage_elapsed_sec"]), 3)
            except Exception:
                pass
        self.rows.append(row)
        return row

    def write(self, path: str) -> str:
        import os
        ensure_dir(os.path.dirname(os.path.abspath(path)))
        write_csv(path, self.rows, fieldnames=TRACE_FIELDS)
        return path
