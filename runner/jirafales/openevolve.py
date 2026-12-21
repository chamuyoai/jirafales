"""OpenEvolve-inspired 3-island population, 3x3 MAP-Elites grid (Brevity x Rigor), and cosine novelty dedup."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9_]+")

ISLANDS = [
    {"id": "island-strictness", "label": "Strictness", "weights": {"quality": 0.40, "strictness": 0.40, "brevity": 0.10, "freedom": 0.10}},
    {"id": "island-brevity", "label": "Brevity", "weights": {"quality": 0.30, "strictness": 0.15, "brevity": 0.30, "freedom": 0.25}},
    {"id": "island-factory", "label": "Factory", "weights": {"quality": 0.45, "strictness": 0.25, "brevity": 0.10, "freedom": 0.20}},
]


def cosine_similarity(a: str, b: str) -> float:
    va = Counter(TOKEN_RE.findall(a.lower()))
    vb = Counter(TOKEN_RE.findall(b.lower()))
    if not va or not vb:
        return 0.0
    common = set(va) & set(vb)
    dot = sum(va[k] * vb[k] for k in common)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return round(dot / (na * nb), 4) if na and nb else 0.0


def build_map_elites(skills: list[dict[str, Any]], scores: dict[str, float]) -> dict[str, Any]:
    """Populate a 3x3 Brevity x Rigor MAP-Elites grid directly from real catalog skills."""
    brevity_bins = ("Compact", "Balanced", "Verbose")
    rigor_bins = ("Light", "Solid", "Strict")
    cells: dict[str, dict[str, Any]] = {}

    for b in brevity_bins:
        for r in rigor_bins:
            cells[f"{b}:{r}"] = {"brevity": b, "rigor": r, "champion": None, "score": None, "members": []}

    for s in skills:
        tok = s["tokens"]["total"]
        b_bin = "Compact" if tok < 950 else ("Balanced" if tok < 1500 else "Verbose")
        md = s["skill_md"]
        bar_hits = sum(1 for ln in md.splitlines() if ln.startswith("- ") and any(c.isdigit() for c in ln))
        r_bin = "Strict" if bar_hits >= 4 else ("Solid" if bar_hits >= 2 else "Light")
        sc = scores.get(s["name"], 80.0)
        key = f"{b_bin}:{r_bin}"
        cell = cells[key]
        cell["members"].append(s["name"])
        if cell["score"] is None or sc > cell["score"]:
            cell["score"] = sc
            cell["champion"] = s["name"]

    filled = sum(1 for c in cells.values() if c["champion"] is not None)
    return {
        "schema": "chamuyador.map_elites.v1",
        "brevity_bins": list(brevity_bins),
        "rigor_bins": list(rigor_bins),
        "filled_cells": filled,
        "total_cells": 9,
        "islands": ISLANDS,
        "cells": list(cells.values()),
    }
