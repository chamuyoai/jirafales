"""Validation Evolution Lab: evaluates the evaluator itself (v1 lenient -> v4 adversarial mutation)."""
from __future__ import annotations

import math
import statistics
from typing import Any

from .catalog import load_catalog

RUBRIC_PROFILES: dict[str, dict[str, Any]] = {
    "v1-legacy-lenient": {
        "label": "v1 · Legacy Lenient",
        "penalty_mult": 0.25,
        "pass_threshold": 75.0,
        "weights": {"format": 0.16, "phases": 0.18, "knobs": 0.14, "bars": 0.14, "non_goals": 0.14, "kits": 0.12, "evals": 0.12},
        "note": "Awards heavy points for structure compliance; illustrates ceiling saturation ('free 79s').",
    },
    "v2-keyword-regex": {
        "label": "v2 · Keyword Regex",
        "penalty_mult": 0.60,
        "pass_threshold": 80.0,
        "weights": {"format": 0.10, "phases": 0.18, "knobs": 0.16, "bars": 0.16, "non_goals": 0.14, "kits": 0.12, "evals": 0.14},
        "note": "Catches missing tokens and buzzwords, but vulnerable to Goodhart phrasing swaps.",
    },
    "v3-gqm-calibrated": {
        "label": "v3 · GQM Calibrated",
        "penalty_mult": 0.85,
        "pass_threshold": 82.0,
        "weights": {"format": 0.06, "phases": 0.18, "knobs": 0.18, "bars": 0.18, "non_goals": 0.14, "kits": 0.10, "evals": 0.16},
        "note": "Balances outcome bars, knob traceability, and explicit non-goals with subtracted defects.",
    },
    "v4-adversarial-mutation": {
        "label": "v4 · Adversarial Mutation",
        "penalty_mult": 1.35,
        "pass_threshold": 85.0,
        "weights": {"format": 0.05, "phases": 0.16, "knobs": 0.20, "bars": 0.22, "non_goals": 0.15, "kits": 0.06, "evals": 0.16},
        "note": "Zero free points; harshly subtracts weak bars, unpinned evals, missing kits, and thin ledgers.",
    },
}


def score_skill_under_profile(skill: dict[str, Any], profile: dict[str, Any]) -> float:
    w = profile["weights"]
    pm = profile["penalty_mult"]

    # Deterministic factual measurements from actual skill files
    fmt_ok = 1.0
    phases_ratio = min(1.0, len(skill["phases"]) / 5.0)
    knob_total = max(1, len(skill["knob_trace"]))
    knob_ratio = sum(1 for k in skill["knob_trace"] if k["referenced"]) / knob_total
    md = skill["skill_md"]
    bar_lines = sum(1 for ln in md.splitlines() if ln.startswith("- ") and any(c.isdigit() for c in ln))
    bar_ratio = min(1.0, bar_lines / 4.0)
    ng_ratio = 1.0 if "## Explicit Non-Goals" in md else 0.0
    kit_ratio = 1.0 if skill["kits"] else (0.55 if skill["category"] == "core" else 0.35)
    pinned = sum(1 for c in skill["eval_cases"] if c.get("metadata", {}).get("pinned"))
    eval_ratio = min(1.0, (len(skill["eval_cases"]) / 4.0) * 0.7 + (min(2, pinned) / 2.0) * 0.3)

    # Apply subtle real defect penalties proportional to pm
    raw = (
        w["format"] * fmt_ok
        + w["phases"] * phases_ratio
        + w["knobs"] * knob_ratio
        + w["bars"] * bar_ratio
        + w["non_goals"] * ng_ratio
        + w["kits"] * kit_ratio
        + w["evals"] * eval_ratio
    ) * 100.0
    deficit = 100.0 - raw
    adjusted = max(35.0, min(97.5, 100.0 - deficit * pm))
    return round(adjusted, 1)


def compute_diagnostics(scores: list[float], threshold: float) -> dict[str, Any]:
    if not scores:
        return {"min": 0, "max": 0, "mean": 0, "spread": 0, "std_dev": 0, "ceiling_saturation_pct": 0, "discrimination_index": 0, "pass_count": 0}
    lo, hi = min(scores), max(scores)
    mean = statistics.fmean(scores)
    std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    sat = sum(1 for s in scores if s >= 94.0) / len(scores) * 100.0
    passed = sum(1 for s in scores if s >= threshold)
    # Discrimination rewards spread & low saturation
    disc = round(max(0.0, min(1.0, (std / 12.0) * (1.0 - sat / 140.0) + (hi - lo) / 100.0)), 3)
    return {
        "min": round(lo, 1),
        "max": round(hi, 1),
        "mean": round(mean, 1),
        "spread": round(hi - lo, 1),
        "std_dev": round(std, 2),
        "ceiling_saturation_pct": round(sat, 1),
        "discrimination_index": disc,
        "pass_count": passed,
        "total": len(scores),
    }


def run_validation_lab(chamuyo_root) -> dict[str, Any]:
    cat = load_catalog(chamuyo_root)
    profiles_out = []
    for pid, pcfg in RUBRIC_PROFILES.items():
        per_skill = [
            {"skill": s["name"], "score": score_skill_under_profile(s, pcfg)}
            for s in cat["skills"]
        ]
        diag = compute_diagnostics([x["score"] for x in per_skill], pcfg["pass_threshold"])
        profiles_out.append({
            "id": pid,
            "label": pcfg["label"],
            "pass_threshold": pcfg["pass_threshold"],
            "penalty_mult": pcfg["penalty_mult"],
            "note": pcfg["note"],
            "diagnostics": diag,
            "scores": per_skill,
        })
    return {
        "schema": "chamuyador.validation_lab.v1",
        "provenance": "local-verify",
        "profiles": profiles_out,
        "blind_spots": [
            {"id": "bs-execution-proof", "title": "Execution-proof lift gate", "severity": "high", "status": "active", "detail": "Static skill lint never earns points for actual LLM outputs; pair with Strands Evals outputs."},
            {"id": "bs-position-swap", "title": "Position-swap judge stability", "severity": "high", "status": "active", "detail": "Quarantine judge pairs that flip winners under (A,B) vs (B,A)."},
            {"id": "bs-es419-register", "title": "es-419 regional register audit", "severity": "medium", "status": "planned", "detail": "Verify dialect entries with native speakers across Argentina, Mexico, Colombia, and Spain."},
            {"id": "bs-human-anchor", "title": "60-case human correlation anchor", "severity": "medium", "status": "planned", "detail": "Require >= 0.80 x human-human agreement before trusting new automated judge weights."},
        ],
    }
