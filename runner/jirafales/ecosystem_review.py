"""All-Skills Holistic Ecosystem Review for Chamuyo.

Evaluates the entire 17-subskill, 45-phase, 9-contract graph together as one living system:
  - Pairwise description & phase overlap matrix (flags merge/boundary candidates >= 40%)
  - Missing cross-cutting shared phase detector (recurring playbook rules in >= 3 subskills)
  - Orphan phase, thin eval suite (< 6 cases), and expiring-crutch audit
  - Deterministic Cascade check + 151-prompt routing & single-SKILL.md check
  - Prioritized Top-5 concrete ecosystem recommendations
"""
from __future__ import annotations

import pathlib
import re
from typing import Any

from .catalog import load_catalog
from .checks import check_layers, lint_chamuyo
from .routing_lab import _toks, run_routing_lab
from .real_evaluator import run_cascade_check, validate_bass_tab

CROSS_CUTTING_MOTIFS: tuple[tuple[str, str, str], ...] = (
    ("honest_unknowns_guard", r"\b(unknown|verify locally|never fabricate|never invent|unverified)\b", "Extract shared `honest-unknowns-guard` phase if repeated widely without shared phase link."),
    ("anti_cliche_register", r"\b(clich[eé]|tourist[- ]gaze|throat-clearing|buzzword)\b", "Consolidate anti-cliché rules via `gravity-scan` + `cultural-and-register-depth`."),
    ("a11y_and_readability", r"\b(alt[- ]text|wcag|reduced[- ]motion|safe zone|subtitles|contrast)\b", "Consider shared `accessibility-and-safe-zones` silent phase across UI, media, video, and games."),
    ("continuity_ledger", r"\b(continuity|state delta|ledger|motif|callback)\b", "Ensure longform continuity rules share `anti-repetition-longform` + `fragment-continuity`."),
)

EXPIRING_CRUTCHES: tuple[tuple[str, str], ...] = (
    ("rendered_balloon_words", "comic-pages — retire once image generators render 15–25w lettering crisply."),
    ("shadow_rehearsal_max_tokens", "chamuyo core — widen when deeper native thinking outperforms 150-token sketches."),
)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def run_ecosystem_review(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    cat = load_catalog(chamuyo_root)
    layer = check_layers(chamuyo_root)
    lint = lint_chamuyo(chamuyo_root)
    routing = run_routing_lab(chamuyo_root)
    cascade = run_cascade_check(cat["skills"], chamuyo_root=chamuyo_root)

    skills = cat["skills"]
    # 1. Pairwise overlap across all subskills
    overlap_pairs: list[dict[str, Any]] = []
    for i in range(len(skills)):
        for j in range(i + 1, len(skills)):
            sa, sb = skills[i], skills[j]
            da, db = set(_toks(sa["description"])), set(_toks(sb["description"]))
            pa, pb = set(sa["phases"]), set(sb["phases"])
            desc_j = _jaccard(da, db)
            phase_j = _jaccard(pa, pb)
            combined = round(0.6 * desc_j + 0.4 * phase_j, 4)
            if combined >= 0.30 or desc_j >= 0.30:
                overlap_pairs.append({
                    "pair": f"{sa['name']} <-> {sb['name']}",
                    "description_jaccard": round(desc_j, 4),
                    "phase_jaccard": round(phase_j, 4),
                    "combined": combined,
                    "flag": "merge_or_sharpen" if combined >= 0.40 else "watch",
                })
    overlap_pairs.sort(key=lambda x: -x["combined"])

    # 2. Missing shared phase candidates (recurring playbook motifs across >= 3 subskills)
    phase_ids = {p["id"] for p in cat["phases"]}
    missing_phases: list[dict[str, Any]] = []
    for motif_id, pat, advice in CROSS_CUTTING_MOTIFS:
        rx = re.compile(pat, re.IGNORECASE)
        matched = [s["name"] for s in skills if rx.search(s["skill_md"])]
        if len(matched) >= 3 and motif_id not in phase_ids:
            missing_phases.append({
                "candidate_phase": motif_id,
                "appearing_in_count": len(matched),
                "subskills": matched,
                "recommendation": advice,
            })

    # 3. Orphan phases, thin evals, and expiring crutches
    orphan_phases = [
        p["id"]
        for p in cat["phases"]
        if not p["used_by"] and p["id"] not in ("nightly-quota-fill",)
    ]
    thin_eval_skills = [
        {"skill": s["name"], "cases": len(s["eval_cases"])}
        for s in skills
        if len(s["eval_cases"]) < 6
    ]
    crutches = [
        {"knob": k, "status": "watching", "note": note}
        for k, note in EXPIRING_CRUTCHES
    ]

    # 4. Bass tab sanity check on worked example in bass-practice reference
    bass_ref = chamuyo_root / "subskills" / "bass-practice" / "references" / "bass-riff-notation-guide.md"
    bass_check = {"ok": True, "checked": False}
    if bass_ref.exists():
        m = re.search(r"```text\n(.*?)\n```", bass_ref.read_text(encoding="utf-8"), re.DOTALL)
        if m:
            res = validate_bass_tab(m.group(1))
            bass_check = {"ok": res["ok"], "checked": True, "event_count": res["event_count"], "notes": res["actual_notes"]}

    # 5. Concise Top-5 actionable recommendations
    recs: list[dict[str, str]] = []
    if any(p["flag"] == "merge_or_sharpen" for p in overlap_pairs):
        top = overlap_pairs[0]
        recs.append({"priority": "P1", "area": "boundaries", "action": f"Tighten boundary between {top['pair']} (combined overlap {top['combined']})."})
    if thin_eval_skills:
        names = ", ".join(x["skill"] for x in thin_eval_skills[:5])
        recs.append({"priority": "P1", "area": "eval-power", "action": f"Expand eval suites to >=6 cases (20+ for BH-FDR power) on {len(thin_eval_skills)} subskills: {names}."})
    if missing_phases:
        top_m = missing_phases[0]
        recs.append({"priority": "P2", "area": "shared-phases", "action": f"Extract recurring '{top_m['candidate_phase']}' pattern shared across {top_m['appearing_in_count']} subskills."})
    if orphan_phases:
        recs.append({"priority": "P2", "area": "phase-hygiene", "action": f"Wire or prune {len(orphan_phases)} unlinked phase(s): {', '.join(orphan_phases[:4])}."})
    recs.append({"priority": "P2", "area": "live-evals", "action": "Wire opt-in Bedrock Cascade / Stability inpaint probes to replace local deterministic proxies when ready."})

    # Health index (honest composite out of 100)
    live_route_acc = routing["results"][0]["accuracy"]
    adv_acc = routing["boundary"]["accuracy"]
    cascade_pass = cascade["passed_count"] / max(1, cascade["skills_checked"])
    health = round(
        (25.0 if layer["ok"] else 0.0)
        + (20.0 if lint["ok"] and lint["warn_count"] == 0 else 10.0)
        + 20.0 * live_route_acc
        + 15.0 * adv_acc
        + 20.0 * cascade_pass,
        1,
    )

    return {
        "schema": "chamuyador.ecosystem_review.v1",
        "provenance": "ecosystem-review-local-verify",
        "health_score": health,
        "summary": {
            "installable_skill_md_count": len(list(chamuyo_root.rglob("SKILL.md"))),
            "subskills_count": len(skills),
            "phases_count": len(cat["phases"]),
            "contracts_count": len(cat["contracts"]),
            "total_eval_cases": sum(len(s["eval_cases"]) for s in skills),
            "layer_ok": layer["ok"],
            "lint_clean": lint["ok"] and lint["warn_count"] == 0,
            "untagged_hard_caps": lint["restriction_audit"]["untagged_hard_cap_count"],
        },
        "routing_snapshot": {
            "live_accuracy": live_route_acc,
            "holdout_accuracy": routing["holdout"]["accuracy"],
            "adversarial_accuracy": adv_acc,
        },
        "strands_cascade": cascade,
        "overlap_watch": overlap_pairs[:8],
        "missing_shared_phases": missing_phases,
        "orphan_phases": orphan_phases,
        "thin_eval_skills": thin_eval_skills,
        "expiring_crutches": crutches,
        "bass_tab_check": bass_check,
        "recommendations": recs[:5],
    }
