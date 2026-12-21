"""Jirafales v2 Deep Real Evaluator (Multi-Axis Artifact, Trace, Clause-Blame & Counterfactual Steer).

Replaces synthetic algebraic proxies with real deterministic verification across 5 axes:
  1. Routing & Boundary Precision (3-split canonical suite + user-negation stripping + collision matrix)
  2. Artifact Craft & Domain Verifiers (non-quoted AI slop, P14c zero-adjectives, P4 deadpan HOA,
     P14a compression, E-A-D-G bass-tab pitch verifier, WCAG AA/AAA contrast, fact-anchor preservation)
  3. Clause-Level Blame / TextGrad-Style Attribution (maps failed checks & Turn-2 steers to exact
     clauses/headings in SKILL.md or PLAYBOOK.md)
  4. Counterfactual Turn-2 Steer Evaluation (Invariant Preservation vs. Steer Resolution on real flow logs)
  5. Net-Benefit & Anti-Overfitting Scorecard (jramos 3-split holdout gate + BH-FDR + AtMost(1.5x) bloat)
"""
from __future__ import annotations

import pathlib
import re
from typing import Any

from . import eval_scoring as es
from . import local_eval as le
from . import research_primitives as rp
from .checks import BANNED_LAYER_RE, HARD_CAP_PHRASE_RE, SHELF_LIFE_TAG_RE
import ast
import json


# ---------------------------------------------------------------------------
# Axis 2 Helpers: WCAG Contrast & Fact-Anchor Preservation
# ---------------------------------------------------------------------------
_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6})\b")


def _relative_luminance(hex_code: str) -> float:
    h = hex_code.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def check_wcag_contrast(fg_hex: str, bg_hex: str, *, large_text: bool = False) -> dict[str, Any]:
    """Deterministic WCAG 2.1 contrast ratio checker for UI/poster/comic palettes."""
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    ratio = round((lighter + 0.05) / (darker + 0.05), 2)
    aa_min = 3.0 if large_text else 4.5
    aaa_min = 4.5 if large_text else 7.0
    return {
        "fg": fg_hex,
        "bg": bg_hex,
        "ratio": ratio,
        "aa_pass": ratio >= aa_min,
        "aaa_pass": ratio >= aaa_min,
        "required_aa": aa_min,
    }


def verify_fact_anchor_preservation(text: str, required_anchors: list[str]) -> dict[str, Any]:
    """Verify that concrete user-provided anchors (names, dates, numbers, URLs) survive generation/edits."""
    low = text.lower()
    preserved = [a for a in required_anchors if a.lower() in low]
    dropped = [a for a in required_anchors if a.lower() not in low]
    rate = round(len(preserved) / max(1, len(required_anchors)), 4) if required_anchors else 1.0
    return {
        "ok": len(dropped) == 0,
        "preservation_rate": rate,
        "preserved": preserved,
        "dropped": dropped,
    }


def evaluate_artifact(
    artifact_text: str,
    *,
    probe_kind: str = "general",
    required_anchors: list[str] | None = None,
    declared_notes: list[str] | None = None,
    color_pairs: list[tuple[str, str]] | None = None,
    source_words: int = 86,
) -> dict[str, Any]:
    """Run all applicable real deterministic verifiers against an actual generated artifact."""
    checks: dict[str, Any] = {}
    penalties = 0.0
    failures: list[str] = []

    # 1. Layer firewall veto
    if BANNED_LAYER_RE.search(artifact_text):
        checks["layer_firewall"] = {"ok": False}
        failures.append("TIER1_LAYER_LEAK")
        penalties += 0.50
    else:
        checks["layer_firewall"] = {"ok": True}

    # 2. Non-quoted AI slop detector
    slop = le.check_ai_slop(artifact_text)
    slop_hits = slop.get("hits") or slop.get("matches") or []
    checks["ai_slop"] = {"ok": len(slop_hits) == 0, "hit_count": len(slop_hits), "hits": slop_hits[:6]}
    if slop_hits:
        failures.append(f"AI_SLOP({len(slop_hits)})")
        penalties += min(0.30, 0.08 * len(slop_hits))

    # 3. Probe-specific verifiers
    pk = probe_kind.lower()
    if pk == "p14c":
        p14c = le.check_p14c_zero_adjectives(artifact_text)
        checks["p14c_zero_adjectives"] = p14c
        if not p14c.get("passed", False):
            failures.append("P14C_ADJECTIVE_VIOLATION")
            penalties += 0.35
    elif pk == "p4":
        p4 = le.check_p4_deadpan_hoa(artifact_text)
        checks["p4_deadpan_hoa"] = p4
        if not p4.get("passed", False):
            failures.append("P4_DEADPAN_VIOLATION")
            penalties += 0.35
    elif pk == "p14a":
        p14a = le.check_p14a_compression(artifact_text, source_words=source_words)
        checks["p14a_compression"] = p14a
        if not p14a.get("passed", False):
            failures.append("P14A_COMPRESSION_VIOLATION")
            penalties += 0.30

    # 4. Bass tab pitch verifier (auto-triggered when E|/A| tab lines exist)
    if "E|" in artifact_text and "A|" in artifact_text:
        tab = validate_bass_tab(artifact_text, declared_notes=declared_notes)
        checks["bass_tab"] = tab
        if not tab.get("ok", False):
            failures.append("BASS_TAB_PITCH_MISMATCH")
            penalties += 0.35

    # 5. Fact-anchor preservation
    if required_anchors:
        anc = verify_fact_anchor_preservation(artifact_text, required_anchors)
        checks["fact_anchors"] = anc
        if not anc["ok"]:
            failures.append(f"DROPPED_ANCHORS({len(anc['dropped'])})")
            penalties += min(0.35, 0.12 * len(anc["dropped"]))

    # 6. WCAG contrast check (explicit pairs or first two hex colors in UI artifacts)
    pairs = list(color_pairs or [])
    if not pairs and pk in ("ui", "deslopify", "poster"):
        found_hex = _HEX_COLOR_RE.findall(artifact_text)
        if len(found_hex) >= 2:
            pairs = [(f"#{found_hex[0]}", f"#{found_hex[1]}")]
    if pairs:
        wcag_results = [check_wcag_contrast(fg, bg) for fg, bg in pairs]
        wcag_ok = all(r["aa_pass"] for r in wcag_results)
        checks["wcag_contrast"] = {"ok": wcag_ok, "pairs": wcag_results}
        if not wcag_ok:
            failures.append("WCAG_CONTRAST_FAIL")
            penalties += 0.20

    # 6b. Domain craft & chat-friction gates (eval_scoring integration)
    if pk in ("general", "chat", "turn1"):
        fg = es.chat_friction_gate(artifact_text)
        checks["chat_friction"] = fg
        if not fg.get("passed", True):
            failures.append("CHAT_FRICTION_GATE")
            penalties += 0.15
    elif pk == "comic":
        cc = es.comic_craft_audit(artifact_text)
        checks["comic_craft"] = cc
        if not cc.get("passed", True):
            failures.append("COMIC_CRAFT_FAIL")
            penalties += 0.20
    elif pk == "story_sparks":
        ss = es.story_sparks_audit(artifact_text)
        checks["story_sparks"] = ss
        if not ss.get("passed", True):
            failures.append("STORY_SPARKS_FAIL")
            penalties += 0.20
    elif pk == "sync_head":
        sh = es.harsh_v9_delta_validator(artifact_text)
        checks["sync_head_delta"] = sh
        if not sh.get("passed", True):
            failures.append("SYNC_HEAD_DELTA_FAIL")
            penalties += 0.20

    # 7. Structural conciseness & empty-output guard
    words = len(artifact_text.split())
    if words < 8:
        failures.append("UNDERDEVELOPED_OUTPUT")
        penalties += 0.40

    score = round(max(0.0, 1.0 - penalties), 4)
    return {
        "score": score,
        "passed": len(failures) == 0 and score >= 0.75,
        "words": words,
        "failures": failures,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Axis 3: TextGrad-Style Clause-Level Blame Attribution
# ---------------------------------------------------------------------------
def _split_clauses(markdown_text: str) -> list[dict[str, Any]]:
    clauses: list[dict[str, Any]] = []
    heading = "ROOT"
    for idx, raw in enumerate(markdown_text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            continue
        clauses.append({"line": idx, "section": heading, "text": line})
    return clauses


def attribute_clause_blame(
    skill_md: str,
    failures: list[str],
    *,
    steer_notes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Map concrete failure codes and user steers to exact clauses in SKILL.md / PLAYBOOK.md.

    Produces TextGrad-style structured textual gradients: (target_line, section, gradient_action, rationale).
    """
    clauses = _split_clauses(skill_md)
    gradients: list[dict[str, Any]] = []

    # Check existing clauses for untagged hard caps or bloat targets
    for c in clauses:
        if HARD_CAP_PHRASE_RE.search(c["text"]) and not SHELF_LIFE_TAG_RE.search(c["text"]):
            gradients.append({
                "line": c["line"],
                "section": c["section"],
                "action": "TAG_OR_DELETE_HARD_CAP",
                "clause_excerpt": c["text"][:100],
                "gradient": "Untagged hard cap constrains stronger models; tag with [expiring-crutch] or delete.",
            })

    # Map failure codes to missing or weak clauses
    low = skill_md.lower()
    failure_rules = {
        "AI_SLOP": ("anti-slop", "INSERT_NEGATIVE_CONSTRAINT", "Add explicit ban on 'not just X', 'delve', 'tapestry', and filler transitions."),
        "BASS_TAB_PITCH_MISMATCH": ("bass", "INSERT_VERIFIER_RULE", "Require explicit fret-to-MIDI verification on E1-A1-D2-G2 before outputting tab."),
        "DROPPED_ANCHORS": ("anchor", "TIGHTEN_INVARIANT_RULE", "Require immutable [ANCHOR] keep-list verified before shipping output."),
        "WCAG_CONTRAST_FAIL": ("contrast", "INSERT_VERIFIER_RULE", "Enforce WCAG AA >= 4.5:1 body contrast on all foreground/background hex pairs."),
        "P14C_ADJECTIVE_VIOLATION": ("adjective", "TIGHTEN_CONSTRAINED_CRAFT", "Require explicit post-draft adjective audit when constrained-writing mode triggers."),
        "TIER1_LAYER_LEAK": ("layer", "INSERT_FIREWALL_RULE", "Forbid internal harness/tool identifiers in user-facing output."),
    }
    for fcode in failures:
        prefix = fcode.split("(")[0]
        if prefix in failure_rules:
            kw, act, grad = failure_rules[prefix]
            matched = next((c for c in clauses if kw in c["text"].lower()), None)
            gradients.append({
                "line": matched["line"] if matched else 0,
                "section": matched["section"] if matched else "MISSING_SECTION",
                "action": act,
                "clause_excerpt": matched["text"][:100] if matched else "<no matching clause>",
                "gradient": grad,
                "triggered_by": fcode,
            })

    # Map user Turn-2 steer complaints to sections via keyword overlap
    for note in (steer_notes or []):
        ntoks = {w for w in re.findall(r"[a-z0-9\-]{4,}", note.lower())}
        best = None
        best_ov = 0
        for c in clauses:
            ctoks = set(re.findall(r"[a-z0-9\-]{4,}", c["text"].lower()))
            ov = len(ntoks & ctoks)
            if ov > best_ov:
                best_ov = ov
                best = c
        gradients.append({
            "line": best["line"] if best else 0,
            "section": best["section"] if best else "NEW_STEER_RULE",
            "action": "REVISE_CLAUSE_FROM_STEER" if best else "INSERT_STEER_GUARD",
            "clause_excerpt": best["text"][:100] if best else "<no matching clause>",
            "gradient": f"User steer complaint: '{note[:120]}' -> tighten rule so Turn 1 satisfies this without steering.",
        })

    return gradients


# ---------------------------------------------------------------------------
# Axis 4: Counterfactual Turn-2 Steer Evaluation
# ---------------------------------------------------------------------------
def evaluate_turn2_steers(steer_triples: list[dict[str, Any]]) -> dict[str, Any]:
    """Grade real (Turn-1 output, Turn-2 steer, Turn-2 output) triples on Invariant Preservation & Resolution."""
    if not steer_triples:
        return {"count": 0, "mean_invariant_preservation": 1.0, "mean_resolution_rate": 1.0, "rows": []}

    rows: list[dict[str, Any]] = []
    inv_scores: list[float] = []
    res_scores: list[float] = []
    for tr in steer_triples:
        anchors = list(tr.get("keep_anchors") or [])
        must_include = list(tr.get("steer_must_include") or [])
        must_exclude = list(tr.get("steer_must_exclude") or [])
        t2_out = str(tr.get("turn2_output") or "")
        low = t2_out.lower()

        inv = verify_fact_anchor_preservation(t2_out, anchors)["preservation_rate"] if anchors else 1.0
        inc_ok = sum(1 for m in must_include if m.lower() in low)
        exc_ok = sum(1 for m in must_exclude if m.lower() not in low)
        total_req = len(must_include) + len(must_exclude)
        res = round((inc_ok + exc_ok) / total_req, 4) if total_req else 1.0

        inv_scores.append(inv)
        res_scores.append(res)
        rows.append({
            "id": tr.get("id", "steer"),
            "invariant_preservation": inv,
            "steer_resolution": res,
            "passed": inv >= 0.9 and res >= 0.8,
        })

    return {
        "count": len(rows),
        "mean_invariant_preservation": round(sum(inv_scores) / len(inv_scores), 4),
        "mean_resolution_rate": round(sum(res_scores) / len(res_scores), 4),
        "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Full Multi-Axis Evaluation Entrypoint
# ---------------------------------------------------------------------------
def run_deep_evaluation(
    *,
    skill_md: str,
    suite_path: pathlib.Path,
    artifacts: list[dict[str, Any]] | None = None,
    steer_triples: list[dict[str, Any]] | None = None,
    taste_matrix: dict[str, Any] | None = None,
    sync_head_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute the full 5-axis Jirafales v2 real evaluation (100% deterministic, $0 offline)."""
    # Axis 1: 3-split routing & boundary suite
    suite = le.evaluate_suite(suite_path, sync_head_path=sync_head_path)
    splits = suite["splits"]

    # Skill hygiene + GEPA dead-knob scan
    hygiene = le.audit_skill_text(skill_md)
    dead_knobs = le.scan_dead_knobs(taste_matrix, skill_md) if taste_matrix else {"total_knobs": 0, "dead_count": 0, "dead_knobs": [], "coverage": 1.0}

    # Axis 2: Artifact verifiers
    art_rows = []
    all_failures: list[str] = []
    for a in (artifacts or []):
        res = evaluate_artifact(
            str(a.get("text") or ""),
            probe_kind=str(a.get("probe_kind") or "general"),
            required_anchors=a.get("required_anchors"),
            declared_notes=a.get("declared_notes"),
            color_pairs=a.get("color_pairs"),
        )
        art_rows.append({"id": a.get("id", "artifact"), **res})
        all_failures.extend(res["failures"])
    artifact_mean = round(sum(r["score"] for r in art_rows) / len(art_rows), 4) if art_rows else 1.0

    # Axis 3: TextGrad clause-level blame
    steer_notes = [str(t.get("steer_text") or "") for t in (steer_triples or []) if t.get("steer_text")]
    clause_gradients = attribute_clause_blame(skill_md, all_failures, steer_notes=steer_notes)

    # Axis 4: Turn-2 counterfactual steers
    steer_eval = evaluate_turn2_steers(steer_triples or [])

    # Composite grounded score (weighted real signals — zero synthetic jitter)
    routing_holdout = float(splits["holdout"]["pass_rate"])
    routing_selection = float(splits["selection"]["pass_rate"])
    routing_train = float(splits["train"]["pass_rate"])
    composite = round(
        0.35 * routing_holdout
        + 0.15 * routing_selection
        + 0.30 * artifact_mean
        + 0.10 * steer_eval["mean_resolution_rate"]
        + 0.10 * (1.0 if hygiene["passed"] else 0.5) * dead_knobs["coverage"],
        4,
    )

    return {
        "schema": "jirafales.deep_eval.v2",
        "composite_score": composite,
        "hygiene": hygiene,
        "dead_knobs": dead_knobs,
        "routing": {
            "train_pass_rate": routing_train,
            "selection_pass_rate": routing_selection,
            "holdout_pass_rate": routing_holdout,
            "pinned_gate_ok": suite["pinned_gate_ok"],
        },
        "artifacts": {
            "count": len(art_rows),
            "mean_score": artifact_mean,
            "failures": all_failures,
            "rows": art_rows,
        },
        "turn2_steers": steer_eval,
        "clause_gradients": clause_gradients,
        "tokens_est": int(len(skill_md.split()) * 1.33),
    }


# ---------------------------------------------------------------------------
# Release Canary Gate (Single Authoritative Go/No-Go Health Check)
# ---------------------------------------------------------------------------
def run_release_canary(
    *,
    skill_md: str,
    suite_path: pathlib.Path,
    min_composite: float = 0.70,
    min_holdout: float = 0.85,
    max_words: int = 1600,
    bus_dir: pathlib.Path | None = None,
    chamuyo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run all release invariants in one shot and return a binary PASS/FAIL release gate."""
    from . import checks as chk_mod
    from . import drive_bus as dbus

    ev = run_deep_evaluation(skill_md=skill_md, suite_path=suite_path)
    words = len(skill_md.split())
    holdout = float(ev.get("routing", {}).get("holdout_pass_rate", 0.0))
    composite = float(ev.get("composite_score", 0.0))

    blocking: list[str] = []
    if composite < min_composite:
        blocking.append(f"composite_score {composite:.4f} < {min_composite:.4f}")
    if holdout < min_holdout:
        blocking.append(f"holdout_accuracy {holdout:.4f} < {min_holdout:.4f}")
    if words > max_words:
        blocking.append(f"word_count {words} > {max_words}")

    layers_res = None
    if chamuyo_root is not None and chamuyo_root.exists():
        layers_res = chk_mod.check_layers(chamuyo_root)
        if not layers_res.get("ok", True):
            blocking.append("layer_firewall_violation")

    authority = dbus.check_authority(bus_dir) if bus_dir is not None else None
    return {
        "schema": "jirafales.release_canary.v1",
        "release_gate_ok": len(blocking) == 0,
        "blocking_reasons": blocking,
        "metrics": {
            "composite_score": composite,
            "holdout_accuracy": holdout,
            "word_count": words,
            "dead_knob_count": len(ev.get("dead_knobs") or []),
        },
        "layers": layers_res,
        "drive_bus_authority": authority,
    }


# ---------------------------------------------------------------------------
# Self-Contained Bass Tab Validator & Lightweight Cascade Check (Zero AWS)
# ---------------------------------------------------------------------------
OPEN_BASS_MIDI = {"E": 28, "A": 33, "D": 38, "G": 43}
NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def midi_to_note(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES_SHARP[midi % 12]}{octave}"


def normalize_note_name(note: str) -> str:
    m = re.match(r"^([A-G][b#]?)(\d)$", note.strip())
    if not m:
        return note.strip()
    pitch, octv = m.group(1), m.group(2)
    return f"{FLAT_TO_SHARP.get(pitch, pitch)}{octv}"


def validate_bass_tab(tab_block: str, declared_notes: list[str] | None = None) -> dict[str, Any]:
    """Deterministic E-A-D-G bass tab pitch-to-fret validator for `song-craft`."""
    lines: dict[str, str] = {}
    for ln in tab_block.splitlines():
        m = re.match(r"^\s*([EADG])\|(.+)\|\s*$", ln)
        if m:
            lines[m.group(1)] = m.group(2)
    if not lines:
        return {"ok": False, "error": "No valid E/A/D/G tab lines found.", "events": []}
    width = max(len(v) for v in lines.values())
    events: list[dict[str, Any]] = []
    col = 0
    while col < width:
        found = []
        for s_name in ("E", "A", "D", "G"):
            seg = lines.get(s_name, "")
            if col < len(seg) and seg[col].isdigit():
                if col > 0 and seg[col - 1].isdigit():
                    continue
                fret_s = seg[col : col + 2] if (col + 1 < len(seg) and seg[col + 1].isdigit()) else seg[col]
                fret = int(fret_s)
                midi = OPEN_BASS_MIDI[s_name] + fret
                found.append({"col": col, "string": s_name, "fret": fret, "note": midi_to_note(midi)})
        events.extend(found)
        col += 1
    actual_notes = [e["note"] for e in events]
    mismatches = []
    if declared_notes is not None:
        exp_norm = [normalize_note_name(n) for n in declared_notes]
        if len(exp_norm) != len(actual_notes):
            mismatches.append({"reason": f"count mismatch: declared {len(exp_norm)} vs tab {len(actual_notes)}"})
        for idx, (e, a) in enumerate(zip(exp_norm, actual_notes)):
            if e != a:
                mismatches.append({"index": idx, "declared": e, "tab_note": a})
    return {
        "ok": len(events) > 0 and len(mismatches) == 0,
        "event_count": len(events),
        "actual_notes": actual_notes,
        "mismatches": mismatches,
    }


def run_cascade_check(
    skills: list[dict[str, Any]],
    *,
    chamuyo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Pure-Python deterministic cascade health check over catalog skills."""
    results: list[dict[str, Any]] = []
    passed = 0
    for s in skills:
        name = str(s.get("name", "unknown"))
        desc = str(s.get("description") or "").strip()
        skill_md = str(s.get("skill_md") or "")
        knobs = list(s.get("knob_trace") or [])
        dead_knobs = [k["key"] for k in knobs if isinstance(k, dict) and not k.get("referenced", True)]
        has_content = len(skill_md.split()) >= 15 or bool(desc)
        ok = has_content and len(dead_knobs) == 0
        if ok:
            passed += 1
        results.append({
            "skill": name,
            "ok": ok,
            "has_description": bool(desc),
            "dead_knobs": dead_knobs,
            "stage": "fast_deterministic" if ok else "veto_flagged",
        })
    return {
        "schema": "jirafales.cascade.v3",
        "skills_checked": len(skills),
        "passed_count": passed,
        "failed_count": len(skills) - passed,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Deterministic Artifact Verifiers (Python AST, JSON, Placeholders, MD Tables)
# ---------------------------------------------------------------------------
_PLACEHOLDER_RE = re.compile(
    r"\[(?:TBD|TODO|INSERT[^\]]*|PLACEHOLDER[^\]]*|YOUR[_\s][^\]]*|XX+\s*%?|FILL[_\s][^\]]*)\]|\bTODO:\s",
    re.IGNORECASE,
)


def verify_python_syntax(code_or_text: str) -> dict[str, Any]:
    """Extract ```python fenced blocks (or treat raw text as Python) and verify via ast.parse."""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", code_or_text, flags=re.DOTALL | re.IGNORECASE)
    targets = blocks if blocks else [code_or_text]
    errors: list[dict[str, Any]] = []
    for idx, src in enumerate(targets):
        try:
            ast.parse(src)
        except SyntaxError as exc:
            errors.append({"block_index": idx, "line": exc.lineno, "offset": exc.offset, "msg": exc.msg})
    return {
        "ok": len(errors) == 0,
        "blocks_checked": len(targets),
        "errors": errors,
    }


def verify_json_payload(text: str) -> dict[str, Any]:
    """Extract ```json fenced blocks (or parse raw text) and verify strict JSON validity."""
    blocks = re.findall(r"```json\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    targets = blocks if blocks else [text]
    errors: list[dict[str, Any]] = []
    for idx, raw in enumerate(targets):
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append({"block_index": idx, "line": exc.lineno, "col": exc.colno, "msg": exc.msg})
    return {
        "ok": len(errors) == 0,
        "blocks_checked": len(targets),
        "errors": errors,
    }


def verify_no_placeholder_leaks(text: str) -> dict[str, Any]:
    """Detect leaked placeholder tokens such as [TBD], [Insert Date], [TODO], [XX]%."""
    matches = [m.group(0) for m in _PLACEHOLDER_RE.finditer(text)]
    return {
        "ok": len(matches) == 0,
        "leak_count": len(matches),
        "leaks": matches[:20],
    }


def verify_markdown_tables(text: str) -> dict[str, Any]:
    """Verify every Markdown pipe table has consistent column counts and a valid separator row."""
    lines = text.splitlines()
    tables_checked = 0
    errors: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 2:
            block: list[tuple[int, str]] = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                block.append((i + 1, lines[i].strip()))
                i += 1
            if len(block) >= 2:
                tables_checked += 1
                header_cols = len([c for c in block[0][1].strip("|").split("|")])
                sep_cells = [c.strip() for c in block[1][1].strip("|").split("|")]
                sep_valid = len(sep_cells) == header_cols and all(
                    bool(re.match(r"^:?-{2,}:?$", c)) for c in sep_cells
                )
                if not sep_valid:
                    errors.append({"line": block[1][0], "reason": "invalid_separator_row"})
                for lineno, row_s in block[2:]:
                    cols = len(row_s.strip("|").split("|"))
                    if cols != header_cols:
                        errors.append({"line": lineno, "reason": f"column_mismatch: expected {header_cols}, got {cols}"})
            continue
        i += 1
    return {
        "ok": len(errors) == 0,
        "tables_checked": tables_checked,
        "errors": errors,
    }


def verify_artifact_bundle(
    text: str,
    *,
    kind: str = "auto",
    declared_bass_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Unified deterministic verifier suite for code, JSON, Markdown, placeholders, and bass tabs."""
    checks: dict[str, Any] = {
        "placeholder_leaks": verify_no_placeholder_leaks(text),
        "markdown_tables": verify_markdown_tables(text),
    }
    if kind == "python" or (kind == "auto" and re.search(r"```(?:python|py)\s*\n", text, re.IGNORECASE)):
        checks["python_syntax"] = verify_python_syntax(text)
    if kind == "json" or (kind == "auto" and (re.search(r"```json\s*\n", text, re.IGNORECASE) or text.strip().startswith("{"))):
        checks["json_payload"] = verify_json_payload(text)
    if kind == "bass_tab" or (kind == "auto" and re.search(r"^\s*[EADG]\|.+\|\s*$", text, re.MULTILINE)):
        checks["bass_tab"] = validate_bass_tab(text, declared_notes=declared_bass_notes)

    failed = [name for name, res in checks.items() if not res.get("ok", True)]
    return {
        "schema": "jirafales.artifact_verify.v1",
        "ok": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
    }
