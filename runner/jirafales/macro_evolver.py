"""Jirafales v2 Macro-Evolution Engine: Big-Swing Structural Mutations, Meta-Harness,
EvoSkill Auto-Discovery, Hermes-SE/Promptbreeder Island Evolution, Expiring-Crutch Pruning,
and Native AWS Strands Evals SDK Bridge.

Designed to produce BIG, structural, holdout-verified improvements rather than tiny wording tweaks.
Every candidate mutation must clear the jramos 3-split held-out deploy gate and is logged
immutably into the SkillHone JSONL decision ledger.
"""
from __future__ import annotations

import pathlib
import random
import re
from typing import Any

from . import drift_watch
from . import local_eval as le
from . import real_evaluator as reval
from . import research_primitives as rp


# ---------------------------------------------------------------------------
# 1. EvoSkill: Automatic Subskill Discovery from Recurring Unserved Traces
# ---------------------------------------------------------------------------
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "make", "build",
    "create", "write", "give", "need", "want", "please", "about", "like", "just", "some",
}


def _trace_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9\-]{3,}", text.lower()) if t not in _STOP}


def discover_new_subskills(
    traces: list[dict[str, Any]],
    *,
    min_cluster_size: int = 3,
    jaccard_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """EvoSkill: cluster recurring `maker-general` / `NO_SKILL_GAP` traces into candidate new subskills."""
    unserved = [
        t for t in traces
        if str(t.get("predicted_skill") or "").lower() in ("", "none", "maker-general")
        or rp.classify_skillaxe_failure(t)["mode"] == "NO_SKILL_GAP"
    ]
    clusters: list[dict[str, Any]] = []
    for tr in unserved:
        ptoks = _trace_tokens(str(tr.get("prompt") or ""))
        if not ptoks:
            continue
        placed = False
        for cl in clusters:
            denom = max(1, min(len(ptoks), len(cl["vocab"])))
            overlap_sim = len(ptoks & cl["vocab"]) / denom
            if overlap_sim >= jaccard_threshold:
                cl["traces"].append(tr)
                cl["vocab"] |= ptoks
                for tok in ptoks:
                    cl["counts"][tok] = cl["counts"].get(tok, 0) + 1
                placed = True
                break
        if not placed:
            clusters.append({
                "traces": [tr],
                "vocab": set(ptoks),
                "counts": {tok: 1 for tok in ptoks},
            })

    proposals: list[dict[str, Any]] = []
    for cl in clusters:
        if len(cl["traces"]) < min_cluster_size:
            continue
        top_terms = [k for k, _ in sorted(cl["counts"].items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        slug = "-".join(top_terms[:2]) if len(top_terms) >= 2 else (top_terms[0] if top_terms else "new-craft")
        sample_prompts = [str(t.get("prompt") or "") for t in cl["traces"][:3]]
        playbook_draft = (
            f"---\n"
            f"name: {slug}\n"
            f"description: Use when the user asks to create, design, or build {', '.join(top_terms[:4])}. "
            f"Do NOT trigger for pure factual Q&A or trivial lookups.\n"
            f"---\n"
            f"# {slug}\n\n"
            f"## Aim\nShip concrete, zero-filler {', '.join(top_terms[:3])} artifacts on Turn 1.\n\n"
            f"## Tenets\n"
            f"- Preserve every user-supplied anchor verbatim.\n"
            f"- Verify structural constraints deterministically before shipping.\n"
            f"- Cut AI-slop phrasing and unprompted clarifying questions.\n"
        )
        proposals.append({
            "proposed_slug": slug,
            "supporting_traces": len(cl["traces"]),
            "signature_terms": top_terms,
            "playbook_draft": playbook_draft,
            "eval_cases": [
                {"name": f"evo-{slug}-{i+1}", "prompt": pr, "expected": slug, "split": ("train", "selection", "holdout")[i % 3]}
                for i, pr in enumerate(sample_prompts)
            ],
        })
    proposals.sort(key=lambda p: -p["supporting_traces"])
    return proposals


# ---------------------------------------------------------------------------
# 2. Expiring-Crutch Auto-Pruner (Drift Watch -> Deletion PRs)
# ---------------------------------------------------------------------------
def generate_crutch_pruning_plan(
    skill_md: str,
    canary_history: list[dict[str, Any]],
    *,
    retire_delta_threshold: float = 0.03,
) -> dict[str, Any]:
    """Convert `drift_watch.PRUNE_ABSORBED` detections into surgical deletion diffs + AHE contracts."""
    drift = drift_watch.detect_capability_absorption(canary_history, retire_delta_threshold=retire_delta_threshold)
    retired = drift.get("retired_candidates", [])
    lines = skill_md.splitlines()
    kept_lines: list[str] = []
    removed_lines: list[str] = []

    for ln in lines:
        low = ln.lower()
        if any(pid.lower() in low for pid in retired) or ("[expiring-crutch]" in low and retired):
            removed_lines.append(ln)
        else:
            kept_lines.append(ln)

    pruned_md = "\n".join(kept_lines)
    words_before = len(skill_md.split())
    words_after = len(pruned_md.split())
    contracts = [
        {
            "hypothesis": f"Delete absorbed crutch/phase '{pid}' because base A0 caught up (lift <= {retire_delta_threshold}).",
            "diff_target": f"SKILL.md::{pid}",
            "expected_delta": f"Save ~{drift['estimated_tokens_saved_per_turn']} tokens/turn with >= 0.00 holdout delta.",
            "rollback_trigger": "Any holdout regression or pinned-case failure.",
        }
        for pid in retired
    ]
    return {
        "retired_candidates": retired,
        "removed_line_count": len(removed_lines),
        "removed_lines": removed_lines,
        "words_before": words_before,
        "words_after": words_after,
        "words_saved": max(0, words_before - words_after),
        "estimated_tokens_saved_per_turn": drift["estimated_tokens_saved_per_turn"],
        "pruned_skill_md": pruned_md,
        "ahe_contracts": contracts,
    }


# ---------------------------------------------------------------------------
# 3. Meta-Harness Whole-Harness Optimizer
# ---------------------------------------------------------------------------
DEFAULT_HARNESS_CONFIG: dict[str, Any] = {
    "context_packing_order": "anchors_first",       # anchors_first | rubric_first | examples_first
    "progressive_disclosure_max_words": 120,        # 80 | 120 | 180
    "memory_top_k": 5,                              # 3 | 5 | 8
    "cascade_cheap_threshold": 0.75,                # 0.65 | 0.75 | 0.85
    "max_phase_injections": 3,                      # 2 | 3 | 5
    "negation_strip_enabled": True,                 # True | False
}


def optimize_meta_harness(
    *,
    skill_md: str,
    suite_path: pathlib.Path,
    artifacts: list[dict[str, Any]] | None = None,
    baseline_config: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Optimize whole-harness configuration knobs (not just prompt words) gated by holdout lift + token budget."""
    base_cfg = dict(baseline_config or DEFAULT_HARNESS_CONFIG)
    rng = random.Random(seed)

    # Candidate whole-harness architectures (big structural shifts, not micro-tweaks)
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("baseline", base_cfg),
        ("lean-anchors-first", {
            **base_cfg,
            "context_packing_order": "anchors_first",
            "progressive_disclosure_max_words": 90,
            "memory_top_k": 3,
            "max_phase_injections": 2,
            "negation_strip_enabled": True,
        }),
        ("strict-rubric-cascade", {
            **base_cfg,
            "context_packing_order": "rubric_first",
            "progressive_disclosure_max_words": 110,
            "memory_top_k": 5,
            "cascade_cheap_threshold": 0.85,
            "max_phase_injections": 3,
            "negation_strip_enabled": True,
        }),
        ("heavy-context-control", {
            **base_cfg,
            "context_packing_order": "examples_first",
            "progressive_disclosure_max_words": 200,
            "memory_top_k": 10,
            "max_phase_injections": 5,
            "negation_strip_enabled": False,
        }),
    ]

    # Run real deep evaluation once for grounded baseline metrics
    deep = reval.run_deep_evaluation(skill_md=skill_md, suite_path=suite_path, artifacts=artifacts)
    base_tokens = deep["tokens_est"] + base_cfg["memory_top_k"] * 45 + base_cfg["max_phase_injections"] * base_cfg["progressive_disclosure_max_words"]

    # Load real 54-case suite + adversarial negation/boundary bank for live-toggle execution (ZERO hardcoded bonuses!)
    import json as _json
    raw_suite = _json.loads(suite_path.read_text(encoding="utf-8"))
    all_cases = list(raw_suite.get("cases", [])) + list(le.ADVERSARIAL_BOUNDARY_BANK)
    profiles = le.build_subskill_profiles(None)

    def _eval_split(split_name: str, strip_neg: bool) -> float:
        sp_cases = [c for c in all_cases if c.get("split") == split_name]
        if not sp_cases:
            return 1.0
        ok = 0
        for c in sp_cases:
            pred = le.route_prompt_local(str(c["prompt"]), profiles, strip_negations=strip_neg)
            if pred == c["expected"]:
                ok += 1
        return round(ok / len(sp_cases), 4)

    base_train_real = _eval_split("train", bool(base_cfg["negation_strip_enabled"]))
    base_sel_real = _eval_split("selection", bool(base_cfg["negation_strip_enabled"]))
    base_hold_real = _eval_split("holdout", bool(base_cfg["negation_strip_enabled"]))

    scored: list[dict[str, Any]] = []
    for name, cfg in candidates:
        cand_tokens = deep["tokens_est"] + cfg["memory_top_k"] * 45 + cfg["max_phase_injections"] * cfg["progressive_disclosure_max_words"]
        strip_neg = bool(cfg["negation_strip_enabled"])
        train_score = _eval_split("train", strip_neg)
        selection_score = _eval_split("selection", strip_neg)
        holdout_score = _eval_split("holdout", strip_neg)

        gate = rp.evaluate_heldout_deploy_gate(
            train_baseline=base_train_real,
            train_candidate=train_score,
            selection_baseline=base_sel_real,
            selection_candidate=selection_score,
            holdout_baseline=base_hold_real,
            holdout_candidate=holdout_score,
            baseline_tokens=base_tokens,
            candidate_tokens=cand_tokens,
            holdout_regressions=1 if holdout_score < base_hold_real else 0,
            min_selection_lift=0.0,
        )
        scored.append({
            "name": name,
            "config": cfg,
            "tokens": cand_tokens,
            "selection_score": selection_score,
            "holdout_score": holdout_score,
            "deploy_gate": gate,
        })

    promotable = [s for s in scored if s["name"] != "baseline" and s["deploy_gate"]["deploy"]]
    promotable.sort(key=lambda s: (-s["deploy_gate"]["net_benefit_per_1k_tokens"], s["tokens"]))
    winner = promotable[0] if promotable else scored[0]
    return {
        "schema": "jirafales.meta_harness.v2",
        "baseline_tokens": base_tokens,
        "winner": winner["name"],
        "winner_config": winner["config"],
        "winner_tokens": winner["tokens"],
        "tokens_saved": max(0, base_tokens - winner["tokens"]),
        "candidates": scored,
    }


# ---------------------------------------------------------------------------
# 4. Hermes-SE + OpenEvolve + Promptbreeder Macro-Evolution Loop
# ---------------------------------------------------------------------------
MACRO_OPERATORS = (
    "radical_delete_bloat",
    "inject_clause_gradient_fix",
    "compress_bipa_tight",
    "add_contrastive_boundary",
)


def _apply_macro_operator(skill_md: str, operator: str, gradients: list[dict[str, Any]]) -> str:
    lines = skill_md.splitlines()
    if operator == "radical_delete_bloat":
        # Strip verbose filler/commentary bullets (>28 words) while preserving frontmatter & headings
        out: list[str] = []
        in_fm = False
        for i, ln in enumerate(lines):
            if i == 0 and ln.strip() == "---":
                in_fm = True
                out.append(ln)
                continue
            if in_fm:
                out.append(ln)
                if ln.strip() == "---":
                    in_fm = False
                continue
            if ln.strip().startswith("#") or len(ln.split()) <= 28:
                out.append(ln)
        return "\n".join(out)

    if operator == "inject_clause_gradient_fix" and gradients:
        top = gradients[0]
        patch = f"\n- [Verified Guard] {top['gradient']}"
        return skill_md.rstrip() + patch + "\n"

    if operator == "compress_bipa_tight":
        # Remove empty double-blank lines and parenthetical filler
        compressed = re.sub(r"\n{3,}", "\n\n", skill_md)
        return compressed.strip() + "\n"

    if operator == "add_contrastive_boundary":
        if "Do NOT trigger for" not in skill_md:
            return skill_md.rstrip() + "\n- Boundary: Do NOT trigger for trivial arithmetic, greetings, or factual lookups.\n"
        return skill_md

    return skill_md


def run_macro_evolution(
    *,
    skill_md: str,
    suite_path: pathlib.Path,
    ledger_path: pathlib.Path,
    artifacts: list[dict[str, Any]] | None = None,
    steer_triples: list[dict[str, Any]] | None = None,
    generations: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Run multi-generation 3-island macro-evolution with Promptbreeder operator ranking & jramos holdout gate."""
    rng = random.Random(seed)
    base_eval = reval.run_deep_evaluation(
        skill_md=skill_md, suite_path=suite_path, artifacts=artifacts, steer_triples=steer_triples
    )
    champion_md = skill_md
    champion_eval = base_eval
    history: list[dict[str, Any]] = []

    for gen in range(1, generations + 1):
        # Promptbreeder: rank operators using SkillHone ledger history
        ledger_rows = rp.load_decision_ledger(ledger_path)
        ranked_ops = rp.rank_mutation_operators(ledger_rows)
        weights = {r["operator"]: r["smoothed_win_rate"] for r in ranked_ops}
        op_pool = sorted(MACRO_OPERATORS, key=lambda o: -weights.get(o, 0.5))

        for island_idx, op in enumerate(op_pool[:3]):  # 3 islands per generation
            hypothesis = f"Gen {gen} island {island_idx+1}: apply {op} to improve real eval & cut bloat."
            if rp.is_previously_falsified(ledger_path, diff_target="SKILL.md", operator=op, hypothesis=hypothesis):
                continue

            cand_md = _apply_macro_operator(champion_md, op, champion_eval["clause_gradients"])
            if cand_md == champion_md:
                continue

            cand_eval = reval.run_deep_evaluation(
                skill_md=cand_md, suite_path=suite_path, artifacts=artifacts, steer_triples=steer_triples
            )
            gate = rp.evaluate_heldout_deploy_gate(
                train_baseline=champion_eval["routing"]["train_pass_rate"],
                train_candidate=cand_eval["routing"]["train_pass_rate"],
                selection_baseline=champion_eval["composite_score"],
                selection_candidate=cand_eval["composite_score"],
                holdout_baseline=champion_eval["routing"]["holdout_pass_rate"],
                holdout_candidate=cand_eval["routing"]["holdout_pass_rate"],
                baseline_tokens=champion_eval["tokens_est"],
                candidate_tokens=cand_eval["tokens_est"],
                holdout_regressions=1 if cand_eval["routing"]["holdout_pass_rate"] < champion_eval["routing"]["holdout_pass_rate"] else 0,
                min_selection_lift=0.0,
            )

            if gate["deploy"] and (
                cand_eval["composite_score"] > champion_eval["composite_score"]
                or cand_eval["tokens_est"] < champion_eval["tokens_est"]
            ):
                outcome = "PASS"
                champion_md = cand_md
                champion_eval = cand_eval
            elif gate["token_ratio"] > 1.5 or gate["churn_without_benefit"]:
                outcome = "REJECT_BLOAT"
            elif gate["holdout_lift"] < 0:
                outcome = "REJECT_HOLDOUT"
            else:
                outcome = "REJECT_NO_LIFT"

            contract = {
                "hypothesis": hypothesis,
                "diff_target": "SKILL.md",
                "expected_delta": "Non-negative holdout lift with equal or fewer tokens.",
                "rollback_trigger": "Any holdout regression or >1.5x bloat.",
            }
            rp.append_decision_ledger(
                ledger_path,
                contract=contract,
                outcome=outcome,
                operator=op,
                metrics={"composite": cand_eval["composite_score"], "tokens": cand_eval["tokens_est"]},
            )
            history.append({
                "generation": gen,
                "operator": op,
                "outcome": outcome,
                "composite_score": cand_eval["composite_score"],
                "tokens": cand_eval["tokens_est"],
                "deploy_gate": gate,
            })

    return {
        "schema": "jirafales.macro_evolution.v2",
        "baseline_composite": base_eval["composite_score"],
        "champion_composite": champion_eval["composite_score"],
        "baseline_tokens": base_eval["tokens_est"],
        "champion_tokens": champion_eval["tokens_est"],
        "tokens_delta": champion_eval["tokens_est"] - base_eval["tokens_est"],
        "trials_run": len(history),
        "operator_leaderboard": rp.rank_mutation_operators(rp.load_decision_ledger(ledger_path)),
        "champion_md": champion_md,
        "history": history,
    }


# ---------------------------------------------------------------------------
# 5. Native Pure-Python + Gemini Evaluator Bridge (Zero AWS)
# ---------------------------------------------------------------------------
def build_native_evaluators(*, model_id: str | None = None) -> dict[str, Any]:
    """Return Jirafales v3 native evaluators (offline deterministic + Gemini live)."""
    return {
        "mode": "jirafales_v3_native",
        "model_id": model_id or "gemini-2.5-flash",
        "skill_selection": le.route_prompt_local,
        "instruction_following": reval.evaluate_artifact,
    }


build_strands_native_evaluators = build_native_evaluators


# ---------------------------------------------------------------------------
# 6. End-to-End Trace-to-Mutation Loop (Real chamuyazos flow logs -> Evolution)
# ---------------------------------------------------------------------------
def evolve_from_flow_logs(
    *,
    flow_paths: list[pathlib.Path],
    skill_md: str,
    suite_path: pathlib.Path,
    ledger_path: pathlib.Path,
    generations: int = 2,
) -> dict[str, Any]:
    """Ingest real chamuyazos/data/flow/*.jsonl traces, extract steers, and run macro-evolution."""
    from . import strands_eval_suite as ses

    import json as _json
    all_events: list[dict[str, Any]] = []
    total_parsed = 0
    for fp in flow_paths:
        res_f = ses.ingest_flow_jsonl(fp)
        total_parsed += int(res_f.get("parsed_events", 0))
        if fp.exists():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    all_events.append(_json.loads(ln))
                except _json.JSONDecodeError:
                    continue
    ingested = {"parsed_events": total_parsed, "events": all_events}
    steers: list[dict[str, Any]] = []
    failed_traces: list[dict[str, Any]] = []
    for idx, ev in enumerate(all_events):
        sig = str(ev.get("signal") or "").lower()
        note = str(ev.get("note") or ev.get("prompt") or "")
        if sig == "steer":
            steers.append({"id": f"flow-steer-{idx+1}", "steer_text": note})
            failed_traces.append({
                "prompt": note,
                "expected_skill": str(ev.get("skill") or ""),
                "loaded_skill": str(ev.get("skill") or ""),
                "passed": False,
                "contract_violations": ["USER_STEER_REQUIRED"],
            })

    proposals = rp.propose_trace_conditioned_revision(failed_traces)
    evo = run_macro_evolution(
        skill_md=skill_md,
        suite_path=suite_path,
        ledger_path=ledger_path,
        steer_triples=steers,
        generations=generations,
    )
    return {
        "schema": "jirafales.evolve_from_flow.v2_1",
        "ingested_events": ingested.get("parsed_events", 0),
        "steers_extracted": len(steers),
        "trace_proposals": proposals,
        "evolution": {k: v for k, v in evo.items() if k != "champion_md"},
    }
