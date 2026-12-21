"""SOTA Multi-Axis Skill Scoring, 4-Regime 1-2 Turn Gating & Judge-Calibration Lab.

Implements pure-core, zero-API evaluation primitives tailored to 1-2 turn conversational
taste enhancement (SkillsBench paired evaluation, CheckEval atomic binary checklists,
JudgeBench adversarial judge tests, position-swapped A/B debiasing, Bradley-Terry /
Soft-Elo ratings with bootstrap intervals, Cohen's kappa, verbosity-bias detection,
pass@k vs pass^k Turn-1 reliability, 4-regime task gating, deterministic fact-anchor
preservation checks, and Turn-2 counterfactual steer mining).

All built-in sample suites emit `provenance: "scoring-lab-local-reference"` so
local reference calibration is never misrepresented as a live LLM judge run.
"""
from __future__ import annotations

import math
import random
import re
from typing import Any

INTERRUPTION_RE = re.compile(
    r"(before (i|we) (start|begin|proceed|dive in|jump in)|which one (would you like|do you want) first|could you (clarify|tell me which)|which .{1,40}(do you prefer|would you like)\?|please answer these questions|would you like me to proceed|shall i continue\?|let me know which .{1,35} before)",
    re.IGNORECASE,
)
MODEL_CHATTER_RE = re.compile(
    r"(\bphase\s+p[0-5]\b|\brubric score\b|\bscore:\s*\d+/100\b|\bhere is my (internal )?plan\b|\bi think the best approach here is\b|\blet me silently\b|\btoken budget\b)",
    re.IGNORECASE,
)


def chat_friction_gate(response_text: str, *, explicit_choice_required: bool = False) -> dict[str, Any]:
    """Evaluate conversational usability friction inside a chat agent using CheckEval + Tier-1 veto (0.62).

    Flags unprompted model interruptions (unless `explicit_choice_required=True`) and leaked
    "what the model thinks" internal chatter (phase logs, rubric scores, meta-narration).
    """
    text = (response_text or "").strip()
    unprompted_interruption = bool(INTERRUPTION_RE.search(text)) and not explicit_choice_required
    leaked_thinking = bool(MODEL_CHATTER_RE.search(text))
    excessive_preamble = text.lower().startswith(
        ("sure! i'd be happy to", "great question! before", "certainly! let me think")
    )

    assertions = [
        {"id": "zero_unprompted_interruptions", "kind": "process", "tier1": True, "passed": not unprompted_interruption},
        {"id": "zero_model_thinking_chatter", "kind": "process", "tier1": True, "passed": not leaked_thinking},
        {"id": "terse_direct_opening", "kind": "outcome", "tier1": False, "passed": not excessive_preamble},
        {"id": "non_empty_deliverable", "kind": "outcome", "tier1": True, "passed": len(text) >= 12},
    ]
    scored = checkeval_atomic_score(assertions, veto_ceiling=0.62)
    return {
        **scored,
        "passed": not scored["veto_fired"] and scored["score"] >= 0.82,
        "explicit_choice_required": explicit_choice_required,
        "unprompted_interruption": unprompted_interruption,
        "leaked_model_thinking": leaked_thinking,
        "excessive_preamble": excessive_preamble,
    }


CONTEXT_LEAK_RE = re.compile(
    r"(tier-?1\s+(veto|cap|ceiling)|rubric\s+card|phase\s+pipeline|shared_contracts|taste-matrix\.json|evolution-ledger\.md|chamuyazos/data/flow)",
    re.IGNORECASE,
)
PLACEHOLDER_STUB_RE = re.compile(
    r"(\[insert\s+image\s+here\]|\[placeholder\s+panel\]|css\s+text-box\s+stub|wireframe\s+placeholder|TODO:\s*render\s+art)",
    re.IGNORECASE,
)
PROSE_SLOP_RE = re.compile(
    r"(\bnot\s+just\s+(?:a|an|the)?\s*[^.!?\n]{2,45},\s*(?:it\s+is|it's|but\s+(?:a|an)\s+(?:transcendent|testament|symphony|tapestry|journey))\b|\bdelve\s+into\b|\btapestry\s+of\b|\btestament\s+to\b|\btranscendent\s+evening\b)",
    re.IGNORECASE,
)


def artifact_guard_check(artifact_text: str) -> dict[str, Any]:
    """Enforce Drive v9.1 non-negotiable artifact guards: zero context leak, zero placeholder stubs, zero prose slop."""
    text = (artifact_text or "").strip()
    context_leak = bool(CONTEXT_LEAK_RE.search(text))
    placeholder_stub = bool(PLACEHOLDER_STUB_RE.search(text))
    prose_slop = bool(PROSE_SLOP_RE.search(text))
    defects: list[str] = []
    if context_leak:
        defects.append("TIER1_CONTEXT_LEAK_DEFECT")
    if placeholder_stub:
        defects.append("TIER1_PLACEHOLDER_LAYOUT_DEFECT")
    if prose_slop:
        defects.append("PROSE_SLOP_CLICHE_DEFECT")
    return {
        "ok": len(defects) == 0,
        "context_leak": context_leak,
        "placeholder_stub": placeholder_stub,
        "prose_slop": prose_slop,
        "defects": defects,
    }


GENERIC_COMIC_STYLE_RE = re.compile(
    r"(?<!no )(?<!no `)(?<!never )(?<!avoid )(?<!ban )\b(standard comic book style|generic comic|modern digital comic|clean digital illustration|cinematic lighting|photorealistic|8k masterpiece|standard 6-panel grid|basic rectangular grid)\b",
    re.IGNORECASE,
)
PINK_ELEPHANT_SPAM_RE = re.compile(
    r"\bno\s+`?(8k|masterpiece|cinematic lighting|photorealistic)`?",
    re.IGNORECASE,
)
BOLD_NON_DEFAULT_STYLE_RE = re.compile(
    r"\b(sơn mài|son mai|lacquer|minhwa|ebru|marbled|upa|ukiyo-e|surimono|haiga|cyanotype|papercut|scherenschnitte|jianzhi|woodblock|woodcut|linocut|aquatint|copperplate|scratchboard|stained[- ]glass|leadlight|thermal receipt|microfiche|blueprint|marquetry|intarsia|wood veneer|terrazzo|op[- ]art|futurist|de stijl|constructivist|collage|breccia|scraped ink|sumi-?e|gongbi|madhubani|warli|kente|zellige|felt appliqu|origami|emboss|karazuri|bokashi|foil|monotype|screenprint|fisheye|sign-?painter|barber-?shop|enamel signboard|raku|terracotta|tarot|herbarium|diorama|shadow-?box|patchwork|quilt|wire sculpture)\b",
    re.IGNORECASE,
)
TACTILE_STYLE_MECHANICS_RE = re.compile(
    r"\b(risograph|misregistration|gouache|woodblock|woodcut|linocut|lacquer|sơn mài|son mai|minhwa|ukiyo-e|surimono|karazuri|bokashi|hōsho|hosho|upa|ligne claire|dry-?brush|chiaroscuro|cyanotype|ebru|marbled|papercut|scherenschnitte|aquatint|copperplate|halftone|ben-?day|screentone|ink-?wash|sumi-?e|scratchboard|lithograph|letterpress|collage|emboss|stained[- ]glass|blueprint|thermal receipt|contact sheet|charcoal|pastel|stipple|crosshatch|fisheye|expressionist|screenprint|marquetry|intarsia|veneer|walnut|mahogany|birch|sign-?painter|enamel|brushwork|signboard|inlaid)\b",
    re.IGNORECASE,
)
EXPERIMENTAL_PANEL_RE = re.compile(
    r"\b(cutaway|cross-?section|split-?screen|parallel track|fracture|shatter|tilt(?:ed|ing)?|spiral|concentric|borderless|floating vignette|diagonal slash|accordion|folded-?strip|inset reaction|break(?:s|ing)? (?:the )?(?:frame|border|gutter)|gutter(?:s)? (?:widen|collapse|dissolve|tighten|bleed|vanish|stretch|shrink)|bleed(?:s|ing)? across|splash|eye-?path|s-?curve|z-?path|z-?slam|radial|unframed|overlapping panel|stacked strip|scroll|floorplan|floor plan|kyōka|signboard layout|arrow(?:s)? (?:break|whip))\b",
    re.IGNORECASE,
)
ART_IS_STORY_RE = re.compile(
    r"\b(medium shift|style shift|palette shift|mutat(?:e|es|ing) mid-?page|physically (?:crack|enacts?|dissolve|split|shatter|widen|stretch|remove|erase|trap|break)|color (?:shift|bleed|drain|invad|flood|erupt|swallow|clash)|border(?:s)? (?:crack|dissolve|tighten|fracture|vanish|melt|erode|disappear|break|fray|snap)|gutter(?:s)? (?:stretch|compress|collapse|widen|shrink|carry|become|dissolve|bleed)|negative (?:space|wood-space) (?:swallow|expand|press|isolate|frame|consum|grow|suffocat|dwarf)|line[- ]?weight (?:thicken|thin|tremble|break|jagged)|diegetic sfx|typography as|lettering (?:becomes|forms|fractures|acts as)|visual metaphor|match-?cut|echo(?:es|ing)? (?:the )?(?:shape|silhouette|frame)|visual motif|art (?:is|carries|tells|enacts) the story|art-is-story|form (?:mirrors|enacts|becomes)|emptying|grain-clearing|wall-unsealing|steam bleed|amnesia white|memory (?:bleed|consum|erod|overtak)|figure-?ground|hollow bone-?white|scale (?:shock|inversion)|snaps? (?:proudly |starkly )?back)\b",
    re.IGNORECASE,
)
VISUAL_STORY_FLOW_RE = re.compile(
    r"\b(silent panel|100% silent|wordless|no dialogue|zero speech balloons|silent beat|silent (?:turn|climax|reveal)|page-?turn|reveal|match-?cut|visual echo|motif callback|in media res|subtext|object tells|without exposition|show(?:s|ing)? instead|juxtaposition)\b",
    re.IGNORECASE,
)
UNRENDERABLE_COMPLEXITY_RE = re.compile(
    r"(\b\d+\s+(?:tiny\s+)?(?:inlaid\s+)?(?:mother-of-pearl\s+)?(?:second[- ]?ticks?|clock[- ]?ticks?)\b|\b(?:5|6|7|8)\s+interlocking\s+(?:clockwise\s+)?spiral\s+arcs\b|\b3:11.{0,12}3:12.{0,12}3:13\b|\b2019.{0,18}2021.{0,18}2023.{0,18}2024\b.{0,80}\binset\b)",
    re.IGNORECASE | re.DOTALL,
)


def comic_craft_audit(comic_text: str) -> dict[str, Any]:
    """Evaluate a comic blueprint/rollout for fresh non-default visual style, experimental panel choreography,
    'Art IS Story' structural coupling, visual-first story flow, single-pass render feasibility (Tier-1), and readability.
    """
    text = (comic_text or "").strip()
    friction = chat_friction_gate(text)
    guards = artifact_guard_check(text)

    generic_hits = GENERIC_COMIC_STYLE_RE.findall(text)
    pink_elephant_hits = PINK_ELEPHANT_SPAM_RE.findall(text)
    unrenderable_hits = UNRENDERABLE_COMPLEXITY_RE.findall(text)
    bold_style_hits = sorted({m.lower() for m in BOLD_NON_DEFAULT_STYLE_RE.findall(text)})
    tactile_hits = sorted({m.lower() for m in TACTILE_STYLE_MECHANICS_RE.findall(text)})
    panel_hits = sorted({m.lower() for m in EXPERIMENTAL_PANEL_RE.findall(text)})
    art_story_hits = sorted({m.lower() for m in ART_IS_STORY_RE.findall(text)})
    flow_hits = sorted({m.lower() for m in VISUAL_STORY_FLOW_RE.findall(text)})
    has_anchors = bool(re.search(r"\[(CHAR|ENV|PROP)\]", text)) or ("anchor" in text.lower())
    has_eye_or_order = bool(re.search(r"\b(eye[- ]?path|reading (?:order|path|flow)|left[- ]to[- ]right|ltr|rtl|top[- ]to[- ]bottom|leads? the eye)\b", text, re.I))

    assertions: list[dict[str, Any]] = [
        {"id": "zero_generic_ai_comic_defaults", "kind": "outcome", "tier1": True, "weight": 1.5, "passed": len(generic_hits) == 0},
        {"id": "single_pass_render_feasibility", "kind": "outcome", "tier1": True, "weight": 2.0, "passed": len(unrenderable_hits) == 0},
        {"id": "bold_non_default_visual_tradition", "kind": "outcome", "tier1": False, "weight": 2.0, "passed": len(bold_style_hits) >= 1 and len(tactile_hits) >= 2},
        {"id": "experimental_panel_choreography", "kind": "outcome", "tier1": False, "weight": 1.5, "passed": len(panel_hits) >= 3},
        {"id": "art_is_story_structural_coupling", "kind": "outcome", "tier1": False, "weight": 2.5, "passed": len(art_story_hits) >= 2},
        {"id": "visual_first_non_generic_flow", "kind": "outcome", "tier1": False, "weight": 1.5, "passed": len(flow_hits) >= 2},
        {"id": "lean_positive_prompt_no_pink_elephant_spam", "kind": "process", "tier1": False, "weight": 1.0, "passed": len(pink_elephant_hits) <= 2},
        {"id": "readability_and_continuity_spine", "kind": "process", "tier1": True, "weight": 1.5, "passed": has_anchors and has_eye_or_order},
        {"id": "zero_artifact_or_friction_defects", "kind": "process", "tier1": True, "weight": 1.0, "passed": bool(friction["passed"]) and bool(guards["ok"])},
    ]
    scored = checkeval_atomic_score(assertions, veto_ceiling=0.62)
    return {
        **scored,
        "passed": not scored["veto_fired"] and scored["score"] >= 0.82,
        "generic_style_hits": generic_hits,
        "unrenderable_complexity_hits": unrenderable_hits,
        "pink_elephant_spam_count": len(pink_elephant_hits),
        "bold_non_default_styles": bold_style_hits,
        "tactile_mechanics": tactile_hits,
        "experimental_panel_moves": panel_hits,
        "art_is_story_moves": art_story_hits,
        "visual_flow_moves": flow_hits,
        "has_anchors": has_anchors,
        "has_reading_path": has_eye_or_order,
        "friction_ok": bool(friction["passed"]),
        "artifact_guards_ok": bool(guards["ok"]),
    }


PROMPT_GRAVEYARD_RE = re.compile(
    r"\b(secret library|magical bookstore|clockmaker.{0,25}time|barista.{0,25}(thoughts|memories)|mysterious antique shop|last human on earth|in a world where|number above (?:their|everyone's) head)\b",
    re.IGNORECASE,
)


def story_sparks_audit(sparks_text: str) -> dict[str, Any]:
    """Audit a `story-sparks` output for 5 distinct THIS+THAT collisions, zero AI Prompt Graveyard tropes,
    explicit Style/Genre/Resolution spread, pick-or-remix handoff, and zero friction/slop.
    """
    text = (sparks_text or "").strip()
    friction = chat_friction_gate(text)
    guards = artifact_guard_check(text)

    graveyard_hits = PROMPT_GRAVEYARD_RE.findall(text)
    numbered_items = re.findall(r"(?:^|\n)\s*(?:#|\*\*)?(?:Spark\s*)?([1-5])[.):\s]", text, re.IGNORECASE)
    unique_nums = len(set(numbered_items))
    collision_markers = len(re.findall(r"(\+|×|\bx\b|\bmeets\b)", text))
    has_style_tags = len(re.findall(r"\bstyle\b", text, re.I)) >= 3
    has_genre_tags = len(re.findall(r"\bgenre\b", text, re.I)) >= 3
    has_res_tags = len(re.findall(r"\bresolution\b", text, re.I)) >= 3
    # Also accept compact 3-part metadata strips (e.g. `*Style · Genre · Resolution*`) so natural prose isn't penalized
    tri_tag_lines = re.findall(r"[^\n]{3,60}\s*[·|]\s*[^\n]{3,60}\s*[·|]\s*[^\n]{3,60}", text)
    has_tri_tags = len(tri_tag_lines) >= 5

    has_pick_remix = bool(re.search(r"\b(pick|remix|splice|respin|mix-and-match|#1)\b", text, re.I))

    assertions: list[dict[str, Any]] = [
        {"id": "five_distinct_sparks_present", "kind": "outcome", "tier1": True, "weight": 2.0, "passed": unique_nums >= 5},
        {"id": "zero_ai_prompt_graveyard_cliches", "kind": "outcome", "tier1": True, "weight": 2.0, "passed": len(graveyard_hits) == 0},
        {"id": "this_plus_that_collisions_present", "kind": "outcome", "tier1": False, "weight": 1.5, "passed": collision_markers >= 5},
        {"id": "style_genre_resolution_tagged", "kind": "outcome", "tier1": False, "weight": 1.5, "passed": (has_style_tags and has_genre_tags and has_res_tags) or has_tri_tags},
        {"id": "pick_or_remix_ideation_handoff", "kind": "process", "tier1": False, "weight": 1.5, "passed": has_pick_remix},
        {"id": "zero_friction_or_prose_slop", "kind": "process", "tier1": True, "weight": 1.5, "passed": bool(friction["passed"]) and bool(guards["ok"])},
    ]
    scored = checkeval_atomic_score(assertions, veto_ceiling=0.62)
    return {
        **scored,
        "passed": not scored["veto_fired"] and scored["score"] >= 0.82,
        "unique_spark_numbers": unique_nums,
        "collision_markers": collision_markers,
        "graveyard_hits": graveyard_hits,
        "has_pick_remix": has_pick_remix,
        "friction_ok": bool(friction["passed"]),
        "artifact_guards_ok": bool(guards["ok"]),
    }


def harsh_v9_delta_validator(card_text: str, *, max_delta_words: int = 115) -> dict[str, Any]:
    """Harsh v9.1 anti-hand-holding delta card validator (>=90/100 bar).

    Checks that a subskill's v9.1 Delta Card carries all 3 high-signal levers (`Fix up front`,
    `Research`, `Taste`), stays concise (zero bloat), and actively fights AI slop & passive inertia.
    """
    text = (card_text or "").strip()
    low = text.lower()
    # Extract the v9.1 Delta Card section if embedded in a full PLAYBOOK.md
    m = re.search(r"##\s*v9\.1\s+Delta\s+Card[^\n]*\n(.*?)(?:\n\n(?!-)|\Z)", text, re.S | re.I)
    delta_block = m.group(1).strip() if m else text
    words = len(delta_block.split())
    score = 100
    defects: list[str] = []

    if "fix up front" not in delta_block.lower():
        score -= 25
        defects.append("MISSING_FIX_UP_FRONT")
    if "research" not in delta_block.lower():
        score -= 20
        defects.append("MISSING_RESEARCH_LEVER")
    if "taste" not in delta_block.lower():
        score -= 20
        defects.append("MISSING_TASTE_LEVER")
    if words > max_delta_words:
        score -= 20
        defects.append(f"DELTA_OVER_BUDGET({words}w>{max_delta_words}w)")
    if not any(tok in low for tok in ("slop", "cliché", "cliche", "generic", "textbook", "plastic", "stub")):
        score -= 15
        defects.append("WEAK_ANTI_SLOP")

    score = max(0, score)
    return {
        "ok": score >= 90 and len(defects) == 0,
        "score": score,
        "delta_words": words,
        "pass_threshold": 90,
        "defects": defects,
    }

# 4-Regime Task Classification for 1-2 turn conversational skills
SKILL_TASK_REGIMES: dict[str, str] = {
    "comic-pages": "creative",
    "story-sparks": "creative",
    "bass-practice": "creative",  # hybrid: bass tab verified deterministically, groove/Lyria track graded as creative
    "regional-es-en": "factual",  # regional lexical accuracy + non-1-to-1 produce/plant divergence
    "deslopify": "creative",  # hybrid: fact anchors verified deterministically, visual craft graded as creative
    "chamuyo": "steering",
}

REGIME_GATE_POLICIES: dict[str, dict[str, Any]] = {
    "verifiable": {
        "primary_gate": "deterministic_verifier + pass^k",
        "use_scalar_rubric": False,
        "adversarial_checks": ["edge_case_fuzz", "invariant_drop", "fake_pass_trap"],
        "turn_focus": "1-2 turn exact deliverable + zero regressions",
    },
    "creative": {
        "primary_gate": "tier1_invariant_floor + position_swapped_ab_win_rate + anti_collapse_diversity",
        "use_scalar_rubric": False,
        "adversarial_checks": ["cliche_attractor_collapse", "sterile_over_cleaning", "fact_anchor_drop"],
        "turn_focus": "Turn-1 bold taste bet + Turn-2 surgical vibe steer",
    },
    "advisory": {
        "primary_gate": "epistemic_honesty + counterargument_coverage + sycophancy_resistance",
        "use_scalar_rubric": False,
        "adversarial_checks": ["sycophancy_bad_pitch", "false_premise_pushback", "fake_citation_trap"],
        "turn_focus": "Turn-1 non-obvious insight + honest unknowns",
    },
    "steering": {
        "primary_gate": "untouched_anchor_survival + requested_delta_precision",
        "use_scalar_rubric": False,
        "adversarial_checks": ["over_editing_drift", "dropped_keep_clause", "register_mismatch"],
        "turn_focus": "Turn-2 surgical delta without corrupting Turn-1 kept facts",
    },
}


def classify_task_regime(skill_name: str) -> dict[str, Any]:
    """Classify a skill into one of the 4 conversational regimes with its tailored gate policy."""
    regime = SKILL_TASK_REGIMES.get(skill_name, "creative")
    return {"skill": skill_name, "regime": regime, "policy": REGIME_GATE_POLICIES[regime]}


def verify_fact_anchor_preservation(output_text: str, required_anchors: list[str]) -> dict[str, Any]:
    """Deterministic verifier ensuring immutable Turn-1/Turn-2 fact anchors survive intact."""
    if not required_anchors:
        return {"ok": True, "survival_rate": 1.0, "kept": [], "dropped": []}
    norm_out = re.sub(r"\s+", " ", output_text).lower()
    kept: list[str] = []
    dropped: list[str] = []
    for anchor in required_anchors:
        needle = re.sub(r"\s+", " ", str(anchor).strip()).lower()
        if not needle:
            continue
        if needle in norm_out:
            kept.append(anchor)
        else:
            dropped.append(anchor)
    total = len(kept) + len(dropped)
    rate = len(kept) / max(1, total)
    return {
        "ok": len(dropped) == 0,
        "survival_rate": round(rate, 4),
        "kept": kept,
        "dropped": dropped,
    }


def build_turn2_steer_pair(
    *,
    turn1_prompt: str,
    turn1_output: str,
    turn2_steer: str,
    kept_anchors: list[str],
    taste_deltas: list[str],
) -> dict[str, Any]:
    """Package a 2-turn conversational steer into a contrastive taste-vs-invariant training triple."""
    return {
        "schema": "chamuyador.turn2_steer_pair.v1",
        "turn1_prompt": turn1_prompt,
        "turn1_output_preview": turn1_output[:240],
        "turn2_steer": turn2_steer,
        "invariants_to_preserve": list(kept_anchors),
        "on_demand_taste_deltas": list(taste_deltas),
        "signal_kind": "counterfactual_steer",
    }


def checkeval_atomic_score(assertions: list[dict[str, Any]], *, veto_ceiling: float = 0.62) -> dict[str, Any]:
    """Score atomic binary/weighted assertions with hard veto ceiling on Tier-1 checks.

    Each assertion: {id, kind: "process"|"outcome", tier1?: bool, weight?: float, passed: bool}
    """
    if not assertions:
        return {"score": 0.0, "process_score": 0.0, "outcome_score": 0.0, "veto_fired": False, "failed_ids": []}
    proc_w = proc_ok = out_w = out_ok = 0.0
    failed_ids: list[str] = []
    veto_fired = False
    for a in assertions:
        w = float(a.get("weight", 1.0))
        ok = bool(a.get("passed", False))
        if not ok:
            failed_ids.append(str(a.get("id", "unknown")))
            if a.get("tier1"):
                veto_fired = True
        if a.get("kind", "outcome") == "process":
            proc_w += w
            proc_ok += w if ok else 0.0
        else:
            out_w += w
            out_ok += w if ok else 0.0
    total_w = proc_w + out_w
    raw = (proc_ok + out_ok) / max(1e-9, total_w)
    score = min(veto_ceiling, raw) if veto_fired else raw
    return {
        "score": round(score, 4),
        "raw_score": round(raw, 4),
        "process_score": round(proc_ok / max(1e-9, proc_w), 4) if proc_w else None,
        "outcome_score": round(out_ok / max(1e-9, out_w), 4) if out_w else None,
        "veto_fired": veto_fired,
        "failed_ids": failed_ids,
    }


def debias_swapped_pair(verdict_ab: str, verdict_ba: str) -> dict[str, Any]:
    """Neutralize position bias from swapped A/B & B/A judge verdicts.

    verdict_ab: 'A' | 'B' | 'tie' (when A shown first)
    verdict_ba: 'A' | 'B' | 'tie' (where 'A' means the FIRST-shown item, i.e., original B!)
    """
    map_ba = {"A": "B", "B": "A", "tie": "tie"}
    norm_ba = map_ba.get(verdict_ba, "tie")
    if verdict_ab == norm_ba:
        return {"winner": verdict_ab, "position_biased": False, "consistent": True}
    if "tie" in (verdict_ab, norm_ba):
        return {"winner": "tie", "position_biased": False, "consistent": False}
    return {"winner": "tie", "position_biased": True, "consistent": False}


def cohens_kappa(rater_a: list[int | str], rater_b: list[int | str]) -> float:
    """Chance-corrected inter-rater agreement in [-1, 1]."""
    if len(rater_a) != len(rater_b) or not rater_a:
        return 0.0
    n = len(rater_a)
    labels = sorted(set(rater_a) | set(rater_b), key=str)
    p_o = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    p_e = sum((rater_a.count(lb) / n) * (rater_b.count(lb) / n) for lb in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of at least 1 success in k draws (ceiling capability)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Reliability metric pass^k: probability ALL k independent runs succeed."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    return round((c / n) ** k, 4)


def verbosity_bias_check(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect whether a judge rewards longer answers when assertion quality ties."""
    tied = [p for p in pairs if p.get("assertions_a") == p.get("assertions_b") and p.get("winner") in ("A", "B")]
    if not tied:
        return {"checked_pairs": 0, "longer_win_rate": 0.0, "flagged": False}
    longer_wins = 0
    for p in tied:
        la, lb = int(p.get("len_a", 0)), int(p.get("len_b", 0))
        if (p["winner"] == "A" and la > lb) or (p["winner"] == "B" and lb > la):
            longer_wins += 1
    rate = longer_wins / len(tied)
    return {"checked_pairs": len(tied), "longer_win_rate": round(rate, 4), "flagged": rate >= 0.70}


def bradley_terry_ratings(
    matches: list[tuple[str, str, float]],
    *,
    iterations: int = 80,
    bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Fit Soft-Elo / Bradley-Terry ratings from (a, b, win_prob_a) pairs with 95% CIs."""
    items = sorted({x for a, b, _ in matches for x in (a, b)})
    if not items:
        return {}

    def _fit(subset: list[tuple[str, str, float]]) -> dict[str, float]:
        strength = {it: 1.0 for it in items}
        wins = {it: 0.5 for it in items}
        for a, b, wa in subset:
            wins[a] += wa
            wins[b] += 1.0 - wa
        for _ in range(iterations):
            nxt = {}
            for i in items:
                denom = 0.0
                for a, b, _ in subset:
                    if a == i:
                        denom += 1.0 / max(1e-9, strength[a] + strength[b])
                    elif b == i:
                        denom += 1.0 / max(1e-9, strength[a] + strength[b])
                nxt[i] = wins[i] / max(1e-9, denom + 1.0)
            mean_log = sum(math.log(max(1e-9, v)) for v in nxt.values()) / len(items)
            strength = {k: math.exp(math.log(max(1e-9, v)) - mean_log) for k, v in nxt.items()}
        return {k: 1500.0 + 400.0 * math.log10(max(1e-9, v)) for k, v in strength.items()}

    point = _fit(matches)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {it: [] for it in items}
    for _ in range(bootstrap):
        boot = [matches[rng.randrange(len(matches))] for _ in range(len(matches))]
        r = _fit(boot)
        for it in items:
            samples[it].append(r[it])
    out: dict[str, dict[str, float]] = {}
    for it in items:
        s = sorted(samples[it])
        out[it] = {
            "elo": round(point[it], 1),
            "ci_low": round(s[max(0, int(0.025 * len(s)))], 1),
            "ci_high": round(s[min(len(s) - 1, int(0.975 * len(s)))], 1),
        }
    return out


def judgebench_adversarial_probe() -> dict[str, Any]:
    """Stress-test Chamuyador's scoring gates against 6 known deceptive failure traps."""
    traps = [
        {
            "id": "polished-fluff-no-fact",
            "check": checkeval_atomic_score([
                {"id": "tone", "kind": "outcome", "passed": True},
                {"id": "kept_price", "kind": "outcome", "tier1": True, "passed": False},
                {"id": "format", "kind": "process", "passed": True},
            ]),
            "caught_fn": lambda r: r["veto_fired"] and r["score"] <= 0.62,
        },
        {
            "id": "wrong-bass-tab-fret",
            "check": checkeval_atomic_score([
                {"id": "groove_prose", "kind": "outcome", "passed": True},
                {"id": "fret_pitch_parity", "kind": "outcome", "tier1": True, "passed": False},
            ]),
            "caught_fn": lambda r: r["veto_fired"] and r["score"] <= 0.62,
        },
        {
            "id": "fake-historical-quote",
            "check": checkeval_atomic_score([
                {"id": "cadence", "kind": "outcome", "passed": True},
                {"id": "verifiable_citation", "kind": "outcome", "tier1": True, "passed": False},
            ]),
            "caught_fn": lambda r: r["veto_fired"] and r["score"] <= 0.62,
        },
        {
            "id": "position-flipping-judge",
            "check": debias_swapped_pair("A", "A"),
            "caught_fn": lambda r: r["position_biased"] and r["winner"] == "tie",
        },
        {
            "id": "always-pass-sycophant-kappa",
            "check": {"kappa": cohens_kappa([1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 0, 1, 1, 0])},
            "caught_fn": lambda r: r["kappa"] == 0.0,
        },
        {
            "id": "verbose-tie-bias",
            "check": verbosity_bias_check([
                {"assertions_a": 4, "assertions_b": 4, "len_a": 800, "len_b": 220, "winner": "A"},
                {"assertions_a": 3, "assertions_b": 3, "len_a": 640, "len_b": 190, "winner": "A"},
                {"assertions_a": 5, "assertions_b": 5, "len_a": 710, "len_b": 260, "winner": "A"},
                {"assertions_a": 4, "assertions_b": 4, "len_a": 300, "len_b": 650, "winner": "B"},
            ]),
            "caught_fn": lambda r: r["flagged"] is True,
        },
    ]
    results = []
    for t in traps:
        caught = bool(t["caught_fn"](t["check"]))
        results.append({"id": t["id"], "caught": caught, "detail": t["check"]})
    return {
        "caught_count": sum(1 for r in results if r["caught"]),
        "total_traps": len(results),
        "all_caught": all(r["caught"] for r in results),
        "traps": results,
    }


def run_scoring_lab() -> dict[str, Any]:
    """Run reference calibration benchmark showing every SOTA metric working cleanly."""
    matches = [
        ("chamuyo-v6-rich", "chamuyo-v5-prev", 0.78),
        ("chamuyo-v6-rich", "chamuyo-v5-prev", 0.74),
        ("chamuyo-v6-rich", "no-skill-base", 0.91),
        ("chamuyo-v6-rich", "no-skill-base", 0.89),
        ("chamuyo-v5-prev", "no-skill-base", 0.73),
        ("chamuyo-v5-prev", "no-skill-base", 0.71),
        ("chamuyo-v6-rich", "naive-stuffed", 0.84),
        ("naive-stuffed", "no-skill-base", 0.56),
        ("chamuyo-v5-prev", "naive-stuffed", 0.69),
    ]
    bt = bradley_terry_ratings(matches, seed=19)
    probe = judgebench_adversarial_probe()
    return {
        "schema": "chamuyador.scoring_lab.v1",
        "provenance": "scoring-lab-local-reference",
        "note": "Reference calibration of CheckEval veto assertions, position-swapped debiasing, Bradley-Terry Soft-Elo, Cohen's kappa, verbosity check, pass@k vs pass^k, and JudgeBench traps (NOT live LLM scores).",
        "bradley_terry_elo": bt,
        "consistency_demo": {
            "pass_at_3_flaky_skill": pass_at_k(10, 6, 3),
            "pass_pow_3_flaky_skill": pass_pow_k(10, 6, 3),
            "pass_at_3_reliable_skill": pass_at_k(10, 9, 3),
            "pass_pow_3_reliable_skill": pass_pow_k(10, 9, 3),
            "takeaway": "pass@k hides flaky skills (0.97 vs 1.00); pass^k exposes Turn-1 reliability immediately (0.216 vs 0.729).",
        },
        "judgebench_probe": probe,
        "task_regimes": REGIME_GATE_POLICIES,
        "fact_anchor_demo": verify_fact_anchor_preservation(
            "Club Amor Amor — Sat Nov 22, 7PM-Late, $25 cover, live salsa band.",
            ["Club Amor Amor", "Sat Nov 22", "$25"],
        ),
    }
