# -*- coding: utf-8 -*-
"""Small shared IO helpers."""
from __future__ import annotations

import csv
import json
import os


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: str, rows: list[dict], fieldnames=None) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_eids(text: str | None) -> list[int] | None:
    if text is None or str(text).strip() == "":
        return None
    if isinstance(text, (list, tuple)):
        return [int(x) for x in text]
    out = []
    for tok in str(text).replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out
