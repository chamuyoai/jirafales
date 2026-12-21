"""Model-Shift Drift Watch: detects when base models absorb a skill phase so obsolete scaffolding can retire."""
from __future__ import annotations

from typing import Any


def detect_capability_absorption(
    canary_history: list[dict[str, Any]],
    *,
    retire_delta_threshold: float = 0.03,
    min_observations: int = 2,
) -> dict[str, Any]:
    """Compare A0 (no-skill) vs A1 (with-skill) canary phase scores over model versions."""
    by_phase: dict[str, list[dict[str, Any]]] = {}
    for row in canary_history:
        by_phase.setdefault(row["phase_id"], []).append(row)

    assessments = []
    retired_candidates = []
    for phase_id, rows in sorted(by_phase.items()):
        rows = sorted(rows, key=lambda r: r["date"])
        if len(rows) < min_observations:
            assessments.append({"phase_id": phase_id, "status": "INSUFFICIENT_DATA", "rows": rows})
            continue
        first, latest = rows[0], rows[-1]
        a0_gain = round(latest["a0_score"] - first["a0_score"], 4)
        lift_now = round(latest["a1_score"] - latest["a0_score"], 4)
        lift_then = round(first["a1_score"] - first["a0_score"], 4)
        # Absorbed when base A0 caught up AND marginal skill lift shrank near zero
        if a0_gain >= 0.08 and lift_now <= retire_delta_threshold:
            status = "PRUNE_ABSORBED"
            retired_candidates.append(phase_id)
            tokens_saved = int(latest.get("phase_tokens", 120))
        elif lift_now < lift_then - 0.05:
            status = "WATCH_SHRINKING"
            tokens_saved = 0
        else:
            status = "KEEP_ACTIVE"
            tokens_saved = 0
        assessments.append({
            "phase_id": phase_id,
            "skill": latest.get("skill", "shared"),
            "status": status,
            "a0_then": first["a0_score"],
            "a0_now": latest["a0_score"],
            "a0_gain": a0_gain,
            "lift_then": lift_then,
            "lift_now": lift_now,
            "tokens_saved_if_pruned": tokens_saved,
            "latest_model": latest.get("model", "unknown"),
        })
    return {
        "schema": "chamuyador.drift_watch.v1",
        "retire_delta_threshold": retire_delta_threshold,
        "retired_candidates": retired_candidates,
        "estimated_tokens_saved_per_turn": sum(a.get("tokens_saved_if_pruned", 0) for a in assessments),
        "assessments": assessments,
    }
