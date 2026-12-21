"""GEPA ActionableSideInfo, Opportunity Radar, and Phase-Level Casebook builders."""
from __future__ import annotations

from typing import Any


def scan_opportunities(catalog: dict[str, Any], drift: dict[str, Any], decay: dict[str, Any]) -> list[dict[str, Any]]:
    opps: list[dict[str, Any]] = []
    for s in catalog["skills"]:
        if s["dead_knobs"] > 0:
            opps.append({
                "id": f"opp-dead-knob-{s['name']}",
                "kind": "hygiene",
                "skill": s["name"],
                "impact": "medium",
                "effort": "low",
                "title": f"Trace or prune {s['dead_knobs']} dead knob(s) in {s['name']}",
                "rationale": "Parameters declared in taste-matrix.json must be wired into SKILL.md prose or removed.",
                "status": "open",
            })
        if not s["kits"] and s["category"] != "core":
            opps.append({
                "id": f"opp-kit-{s['name']}",
                "kind": "usability",
                "skill": s["name"],
                "impact": "medium",
                "effort": "low",
                "title": f"Add copy-ready prompt kit for {s['name']}",
                "rationale": "Zero-friction standalone kits let users fire this skill from any plain chat window.",
                "status": "open",
            })

    # Model-drift retirement recommendations
    for pid in drift.get("retired_candidates", []):
        opps.append({
            "id": f"opp-drift-retire-{pid}",
            "kind": "model_drift",
            "skill": "shared",
            "impact": "high",
            "effort": "low",
            "title": f"Retire absorbed phase '{pid}'",
            "rationale": "Base no-skill canary caught up while marginal lift collapsed near zero; pruning cuts token bloat.",
            "status": "open",
        })

    # Coalition / portfolio gap ideas
    opps.extend([
        {
            "id": "opp-coalition-deslop-comic",
            "kind": "coalition",
            "skill": "chamuyo",
            "impact": "high",
            "effort": "medium",
            "title": "Pre-wire deslopify → comic-pages coalition recipe",
            "rationale": "Frequent handoffs share 5-slot visual geometry and [CHAR]/[ENV]/[PROP] anchors.",
            "status": "radar",
        },
        {
            "id": "opp-gap-accessibility-i18n",
            "kind": "new_skill",
            "skill": "deslopify",
            "impact": "high",
            "effort": "medium",
            "title": "Consider promoting accessibility-and-i18n checks for flyers",
            "rationale": "Listed in _meta/gaps-and-opportunities.md; promotes once 3+ sessions show repeated audit need.",
            "status": "backlog",
        },
        {
            "id": "opp-gap-prosody-es419",
            "kind": "new_skill",
            "skill": "song-craft",
            "impact": "medium",
            "effort": "low",
            "title": "Expand regional rhythmic pockets & es-419 prosody examples",
            "rationale": "Pairs regional register authenticity with verified bass riff notation.",
            "status": "backlog",
        },
    ])

    if decay.get("evicted_count", 0) > 0:
        opps.append({
            "id": "opp-decay-review",
            "kind": "forgetting",
            "skill": "chamuyo",
            "impact": "low",
            "effort": "low",
            "title": f"{decay['evicted_count']} stale or contradicted lessons evicted",
            "rationale": "Smart active forgetting cleared decayed tactical heuristics outside chamuyo/.",
            "status": "auto_applied",
        })
    return opps


def build_asi_traces(lint_result: dict[str, Any]) -> list[dict[str, Any]]:
    traces = []
    for idx, f in enumerate(lint_result.get("findings", []), 1):
        traces.append({
            "id": f"asi-{idx:03d}",
            "file": f.get("file", ""),
            "line": 1,
            "code": f.get("code", "LINT_FINDING"),
            "severity": f.get("severity", "warn"),
            "cascade_stage": 0 if f.get("severity") == "tier1" else 1,
            "root_cause": f.get("detail", ""),
            "mutation_op": "tighten_contract" if f.get("severity") == "tier1" else "prune_or_trace",
        })
    return traces
