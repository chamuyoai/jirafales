"""2026 Research Primitives for Jirafales: SkillAxe, SkillHone, Trace2Skill/SkillRevise,
jramos Held-Out Deploy Gate, Promptbreeder Operator Tracking, and Harness-Benefit Audit.

All functions are 100% deterministic, zero-server, and stdlib-only so they work identically
in local zero-server mode and inside Strands Evals / Bedrock optimization loops.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone
from typing import Any


# ---------------------------------------------------------------------------
# 1. SkillAxe: 4-Mode Failure Attribution
# ---------------------------------------------------------------------------
SKILLAXE_MODES = ("MISS_SKILL", "WRONG_SKILL", "BAD_EXECUTION", "NO_SKILL_GAP")


def classify_skillaxe_failure(trace: dict[str, Any]) -> dict[str, Any]:
    """Attribute a failed execution trace to one of 4 SkillAxe failure modes.

    Prevents blind prompt bloating by separating routing misses from execution failures
    and base-model limits (`NO_SKILL_GAP`).
    """
    expected_skill = str(trace.get("expected_skill") or "").strip().lower()
    loaded_skill = str(trace.get("loaded_skill") or "").strip().lower()
    skill_loaded = bool(loaded_skill)
    contract_violations = list(trace.get("contract_violations") or [])
    base_model_failed_with_gold_context = bool(trace.get("base_model_failed_with_gold_context", False))
    passed = bool(trace.get("passed", False))

    if passed:
        return {
            "mode": "PASS",
            "action": "keep",
            "rationale": "Trace passed all checks.",
            "target_surface": None,
        }

    if expected_skill and not skill_loaded:
        return {
            "mode": "MISS_SKILL",
            "action": "add_positive_trigger",
            "rationale": f"Expected '{expected_skill}' was never triggered.",
            "target_surface": f"subskills/{expected_skill}/PLAYBOOK.md#description",
        }

    if expected_skill and loaded_skill and loaded_skill != expected_skill:
        return {
            "mode": "WRONG_SKILL",
            "action": "add_negative_trigger_boundary",
            "rationale": f"Triggered '{loaded_skill}' instead of '{expected_skill}' (routing collision).",
            "target_surface": f"subskills/{loaded_skill}/PLAYBOOK.md#description",
        }

    if not expected_skill and skill_loaded:
        return {
            "mode": "WRONG_SKILL",
            "action": "add_abstention_boundary",
            "rationale": f"False-triggered '{loaded_skill}' on an abstain/non-maker prompt.",
            "target_surface": f"subskills/{loaded_skill}/PLAYBOOK.md#description",
        }

    if base_model_failed_with_gold_context and not contract_violations:
        return {
            "mode": "NO_SKILL_GAP",
            "action": "do_not_edit_skill",
            "rationale": "Skill instructions were followed; failure stems from base-model capability ceiling. Do not bloat prompt.",
            "target_surface": None,
        }

    return {
        "mode": "BAD_EXECUTION",
        "action": "tighten_playbook_or_rubric",
        "rationale": (
            f"Skill '{loaded_skill or expected_skill}' loaded but violated "
            f"{len(contract_violations) or 1} contract check(s): {', '.join(contract_violations[:4]) or 'unspecified'}."
        ),
        "target_surface": f"subskills/{loaded_skill or expected_skill}/PLAYBOOK.md" if (loaded_skill or expected_skill) else "SKILL.md",
    }


# ---------------------------------------------------------------------------
# 2. SkillHone + Agentic Harness Engineering (AHE): 4-Field Contracts & Ledger
# ---------------------------------------------------------------------------
AHE_REQUIRED_FIELDS = ("hypothesis", "diff_target", "expected_delta", "rollback_trigger")
LEDGER_OUTCOMES = ("PASS", "REJECT_BLOAT", "REJECT_NO_LIFT", "REJECT_HOLDOUT", "ROLLBACK")


def validate_ahe_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Validate an Agentic Harness Engineering 4-field change contract before running a mutation."""
    missing = [f for f in AHE_REQUIRED_FIELDS if not str(contract.get(f) or "").strip()]
    return {
        "ok": len(missing) == 0,
        "missing_fields": missing,
    }


def append_decision_ledger(
    ledger_path: pathlib.Path,
    *,
    contract: dict[str, Any],
    outcome: str,
    operator: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append an immutable SkillHone decision record (JSONL) with a deterministic hypothesis hash."""
    if outcome not in LEDGER_OUTCOMES:
        raise ValueError(f"outcome must be one of {LEDGER_OUTCOMES}, got {outcome!r}")
    check = validate_ahe_contract(contract)
    if not check["ok"]:
        raise ValueError(f"Invalid AHE contract; missing: {check['missing_fields']}")

    sig_src = f"{contract['diff_target']}|{operator}|{contract['hypothesis'].strip().lower()}"
    hypothesis_hash = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:12]
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "hypothesis_hash": hypothesis_hash,
        "operator": operator,
        "outcome": outcome,
        "contract": {k: contract[k] for k in AHE_REQUIRED_FIELDS},
        "metrics": metrics or {},
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load_decision_ledger(ledger_path: pathlib.Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return rows


def is_previously_falsified(ledger_path: pathlib.Path, *, diff_target: str, operator: str, hypothesis: str) -> bool:
    """Prevent SkillHone infinite retry loops on already-rejected hypotheses."""
    sig_src = f"{diff_target}|{operator}|{hypothesis.strip().lower()}"
    h = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:12]
    for row in load_decision_ledger(ledger_path):
        if row.get("hypothesis_hash") == h and row.get("outcome") != "PASS":
            return True
    return False


# ---------------------------------------------------------------------------
# 3. Trace2Skill / SkillRevise: Trace-Conditioned Revision Proposer
# ---------------------------------------------------------------------------
def propose_trace_conditioned_revision(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw execution failure traces into minimal, targeted SkillRevise patch proposals.

    Groups failures by (target_surface, mode) so one surgical edit addresses a whole cluster
    of traces without rewriting unrelated sections.
    """
    clusters: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tr in traces:
        attr = classify_skillaxe_failure(tr)
        if attr["mode"] in ("PASS", "NO_SKILL_GAP"):
            continue
        key = (str(attr["target_surface"] or "SKILL.md"), str(attr["mode"]))
        clusters.setdefault(key, []).append({"trace": tr, "attribution": attr})

    proposals: list[dict[str, Any]] = []
    for (surface, mode), items in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        sample_prompts = [str(it["trace"].get("prompt") or "")[:120] for it in items[:3]]
        operator = {
            "MISS_SKILL": "add_positive_trigger",
            "WRONG_SKILL": "add_negative_trigger",
            "BAD_EXECUTION": "tighten_rubric",
        }.get(mode, "tighten_rubric")
        proposals.append({
            "target_surface": surface,
            "skillaxe_mode": mode,
            "operator": operator,
            "supporting_trace_count": len(items),
            "sample_prompts": sample_prompts,
            "ahe_contract": {
                "hypothesis": f"Fix {len(items)} {mode} failure(s) on {surface} via {operator}.",
                "diff_target": surface,
                "expected_delta": f"Resolve >= {len(items)} failing trace(s) with <= 1.05x word count.",
                "rollback_trigger": "Any holdout regression or word bloat > 1.5x.",
            },
            "new_eval_case_stub": {
                "prompt": sample_prompts[0] if sample_prompts else "",
                "expected_skill": items[0]["trace"].get("expected_skill"),
                "origin": "trace2skill",
            },
        })
    return proposals


# ---------------------------------------------------------------------------
# 4. jramos Held-Out Deploy Gate + Harness-Benefit vs. Churn Audit
# ---------------------------------------------------------------------------
def evaluate_heldout_deploy_gate(
    *,
    train_baseline: float,
    train_candidate: float,
    selection_baseline: float,
    selection_candidate: float,
    holdout_baseline: float,
    holdout_candidate: float,
    baseline_tokens: int,
    candidate_tokens: int,
    holdout_regressions: int = 0,
    min_selection_lift: float = 0.01,
    min_holdout_lift: float = 0.0,
) -> dict[str, Any]:
    """jramos-style 3-split deploy gate + 2026 Harness-Updating vs. Harness-Benefit check."""
    train_lift = round(train_candidate - train_baseline, 4)
    selection_lift = round(selection_candidate - selection_baseline, 4)
    holdout_lift = round(holdout_candidate - holdout_baseline, 4)
    delta_tokens = int(candidate_tokens - baseline_tokens)
    token_ratio = round(candidate_tokens / max(1, baseline_tokens), 4)

    # Net benefit per 1k added tokens (if tokens decreased with non-negative lift, reward strongly)
    if delta_tokens <= 0 and holdout_lift >= 0:
        benefit_per_1k = round(max(holdout_lift, 0.01) * 10.0, 4)
    else:
        benefit_per_1k = round(holdout_lift / max(0.05, delta_tokens / 1000.0), 4)

    reasons: list[str] = []
    if selection_lift < min_selection_lift:
        reasons.append(f"selection_lift {selection_lift:+.4f} < {min_selection_lift}")
    if holdout_lift < min_holdout_lift:
        reasons.append(f"holdout_lift {holdout_lift:+.4f} < {min_holdout_lift} (overfit to train/selection)")
    if holdout_regressions > 0:
        reasons.append(f"{holdout_regressions} holdout regression(s)")
    if token_ratio > 1.5:
        reasons.append(f"token_ratio {token_ratio}x exceeds AtMost(1.5x) bloat ceiling")

    # Harness-updating vs harness-benefit guard: reject churn that adds >150 tokens with ~0 holdout lift
    churn_without_benefit = delta_tokens > 150 and holdout_lift <= 0.005
    if churn_without_benefit:
        reasons.append(f"harness_churn_without_benefit (+{delta_tokens} tokens for {holdout_lift:+.4f} holdout lift)")

    deploy_ok = len(reasons) == 0
    return {
        "deploy": deploy_ok,
        "verdict": "PROMOTE" if deploy_ok else "REJECT",
        "train_lift": train_lift,
        "selection_lift": selection_lift,
        "holdout_lift": holdout_lift,
        "delta_tokens": delta_tokens,
        "token_ratio": token_ratio,
        "net_benefit_per_1k_tokens": benefit_per_1k,
        "churn_without_benefit": churn_without_benefit,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 5. Promptbreeder / Reflexion: Self-Referential Mutation Operator Tracker
# ---------------------------------------------------------------------------
def rank_mutation_operators(ledger_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank mutation operators by historical holdout-verified win rate (Promptbreeder meta-evolution)."""
    stats: dict[str, dict[str, int]] = {}
    for row in ledger_rows:
        op = str(row.get("operator") or "unknown")
        bucket = stats.setdefault(op, {"trials": 0, "wins": 0, "bloat_rejects": 0, "holdout_rejects": 0})
        bucket["trials"] += 1
        out = row.get("outcome")
        if out == "PASS":
            bucket["wins"] += 1
        elif out == "REJECT_BLOAT":
            bucket["bloat_rejects"] += 1
        elif out == "REJECT_HOLDOUT":
            bucket["holdout_rejects"] += 1

    ranked = []
    for op, b in stats.items():
        # Laplace-smoothed win rate so untested operators still get exploration weight
        win_rate = round((b["wins"] + 1) / (b["trials"] + 2), 4)
        ranked.append({
            "operator": op,
            "trials": b["trials"],
            "wins": b["wins"],
            "bloat_rejects": b["bloat_rejects"],
            "holdout_rejects": b["holdout_rejects"],
            "smoothed_win_rate": win_rate,
        })
    ranked.sort(key=lambda r: (-r["smoothed_win_rate"], -r["wins"], r["operator"]))
    return ranked
