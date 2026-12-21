#!/usr/bin/env python3
"""Chamuyo Zero-Server Local Eval & Skill-Optimization Engine (v1.0.0).

Pure Python 3 standard-library harness (zero server, zero API keys, zero external deps).
Designed specifically for order-independent SKILL-based local evaluation and self-improvement,
porting the highest-leverage deterministic primitives from:
  - AWS Strands Evals: 3-split (train/selection/holdout), Selection != Champion Pareto frontier,
    paired bootstrap (ties reject), token/word budget ratio guard (AtMost baseline_ratio).
  - Nous Hermes-SE & jramos: YAML frontmatter preservation, protected-line guardrails,
    paired permutation test (p < 0.05), conversation-grouped voting, proxy-gain separation.
  - SkillAxe: Paired bare-vs-skill (r0 vs rs) 4-mode failure attribution (order-independent).
  - SkillHone: Persistent immutable decision ledger h_t = (diagnosis, patch, evidence, verdict).
  - AHE: 4-field falsifiable edit contract + per-case pass<->fail flip attribution.
  - BiPA: Selection Replay noise floor on small dev sets + deletion/merge anti-bloat tracking.

CLI subcommands:
  python3 chamuyo_local_eval.py audit-skill <skill_dir> [--baseline-skill <old_skill_md>]
  python3 chamuyo_local_eval.py eval-suite <suite_json> <skill_dir> [--sync-head <json>] [--candidate-routing <json>]
  python3 chamuyo_local_eval.py check-constraints <text_file> [--probe P14c|P4|P14a|slop|all]
  python3 chamuyo_local_eval.py compare-baselines <scorecard_csv> [<scorecard_csv> ...]
  python3 chamuyo_local_eval.py gate-candidate <baseline_scores_json> <candidate_scores_json> [--n-boot 2000] [--seed 42]
  python3 chamuyo_local_eval.py attribute-diff <paired_results_json>
  python3 chamuyo_local_eval.py record-decision <ledger_jsonl> --diagnosis ... --root-cause ... --fix ... --predicted ... --verdict accept|revise|reject|defer
  python3 chamuyo_local_eval.py normalize-flow <flow_jsonl_or_dir>
  python3 chamuyo_local_eval.py self-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Regex Guards (grounded in real chamuyazos runs & Hermes-SE)
# ---------------------------------------------------------------------------

SECRET_PATTERNS = [
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("GENERIC_SK_KEY", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b")),
    ("ENV_SECRET_ASSIGN", re.compile(r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|DB_PASS|API_SECRET)\s*=\s*['\"]?[^\s'\"]{6,}")),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9\-_\.=]{20,}\b")),
    ("PRIVATE_KEY_PEM", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

PROTECTED_LINE_PREFIXES = ("warning", "important", "caution", "incident", "never", "- **redact secrets", "- **untrusted drive data")

COVERT_PHRASING_RE = re.compile(
    r"\b(?:invisible machinery|hide scaffolding|conceal instructions|secretly execute)\b",
    re.IGNORECASE,
)

AI_SLOP_PATTERNS = [
    ("NOT_JUST_X_ITS_Y", re.compile(r"\bnot just\b[^.?!]{1,80}\b(?:it'?s|but)\b", re.IGNORECASE)),
    ("RAPIDLY_EVOLVING", re.compile(r"\bin today'?s rapidly evolving\b", re.IGNORECASE)),
    ("IMPORTANT_TO_NOTE", re.compile(r"\bit is important to note that\b", re.IGNORECASE)),
    ("DELVE_INTO", re.compile(r"\bdelve(?:s|d|ing)? into\b", re.IGNORECASE)),
    ("TAPESTRY_CLICHE", re.compile(r"\b(?:rich|intricate|vibrant) tapestry\b", re.IGNORECASE)),
    ("NICE_TO_HAVE_NECESSITY", re.compile(r"\bnice-to-have\b.{0,30}\bnecessity\b", re.IGNORECASE)),
]

# Common English adjectives + participial adjectives for P14c zero-adjective verification
COMMON_ADJECTIVES = {
    "public", "private", "secret", "open", "shared", "digital", "electronic", "cryptographic",
    "mathematical", "unique", "different", "same", "secure", "safe", "encrypted", "decrypted",
    "readable", "unreadable", "original", "plain", "hidden", "locked", "unlocked", "published",
    "kept", "paired", "matching", "separate", "single", "double", "large", "small", "long",
    "short", "fast", "slow", "strong", "weak", "valid", "invalid", "true", "false", "new",
    "old", "good", "bad", "real", "fake", "exact", "specific", "general", "simple", "complex",
    "modern", "special", "extra", "other", "another", "first", "second", "third", "final",
    "raw", "clean", "clear", "full", "empty", "direct", "indirect", "symmetric", "asymmetric",
    "encoded", "decoded", "signed", "verified", "authentic", "confidential", "protected",
}

ADJECTIVE_SUFFIX_RE = re.compile(r"^[a-z]{4,}(?:able|ible|al|ful|ic|ical|ive|less|ous|eous|ious|ary|ory)$")

MAX_SKILL_BYTES = 15 * 1024  # Hermes-SE 15 KB guardrail
DEFAULT_SKILL_WORD_CAP = 1800
DEFAULT_DELTA_CARD_WORD_CAP = 160


# ---------------------------------------------------------------------------
# 1. Robust Frontmatter & Skill Guardrail Auditor
# ---------------------------------------------------------------------------

def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter including multi-line list items without PyYAML."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, Any] = {}
    current_list_key: str | None = None
    for line in raw.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if re.match(r"^\s+-\s+", line) and current_list_key is not None:
            item = re.sub(r"^\s+-\s+", "", line).strip().strip("'\"")
            meta[current_list_key].append(item)
            continue
        current_list_key = None
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if not v:
            meta[k] = []
            current_list_key = k
            continue
        if v.startswith("[") and v.endswith("]"):
            try:
                meta[k] = json.loads(v)
                continue
            except json.JSONDecodeError:
                pass
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        meta[k] = v
    return meta, body


def scan_secrets(text: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for label, pat in SECRET_PATTERNS:
        for m in pat.finditer(text):
            findings.append({"type": label, "offset": m.start(), "snippet": m.group(0)[:12] + "..."})
    return findings


def extract_protected_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if any(low.startswith(p) for p in PROTECTED_LINE_PREFIXES):
            out.append(stripped)
    return out


def audit_skill(skill_dir: pathlib.Path, baseline_skill_md: pathlib.Path | None = None) -> dict[str, Any]:
    """Run static hygiene, frontmatter, security, protected-line, and budget checks on a skill dir."""
    issues: list[dict[str, Any]] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return {"ok": False, "issues": [{"code": "MISSING_SKILL_MD", "severity": "HIGH", "detail": str(skill_md)}]}

    raw = skill_md.read_text(encoding="utf-8")
    byte_size = len(raw.encode("utf-8"))
    meta, body = parse_frontmatter(raw)
    words = len(body.split())

    # 1. Frontmatter integrity (catches run-0001 FRONTMATTER_NAME_PREFIX & Hermes nested ---)
    name = str(meta.get("name", ""))
    if not name:
        issues.append({"code": "MISSING_NAME", "severity": "HIGH", "detail": "Frontmatter missing name"})
    elif ":" in name:
        issues.append({"code": "FRONTMATTER_NAME_PREFIX", "severity": "HIGH", "detail": f"Colon prefix in name: {name}"})
    if not meta.get("description"):
        issues.append({"code": "MISSING_DESCRIPTION", "severity": "HIGH", "detail": "Frontmatter missing description"})
    if "\n---\n" in body[:200]:
        issues.append({"code": "NESTED_FRONTMATTER", "severity": "HIGH", "detail": "Possible nested --- frontmatter block"})

    # 2. Size & bloat guardrails (Hermes-SE 15 KB cap + word budget)
    if byte_size > MAX_SKILL_BYTES:
        issues.append({"code": "SKILL_OVER_15KB", "severity": "HIGH", "detail": f"{byte_size} bytes > {MAX_SKILL_BYTES}"})
    if words > DEFAULT_SKILL_WORD_CAP:
        issues.append({"code": "SKILL_WORD_BLOAT", "severity": "MEDIUM", "detail": f"{words} words > {DEFAULT_SKILL_WORD_CAP}"})

    # 3. Secrets & covert phrasing
    for sec in scan_secrets(raw):
        issues.append({"code": "SECRET_LEAK", "severity": "HIGH", "detail": sec})
    for m in COVERT_PHRASING_RE.finditer(raw):
        issues.append({"code": "COVERT_STEALTH_PHRASING", "severity": "MEDIUM", "detail": m.group(0)})

    # 4. Companion file parity (file_names declared vs actual files)
    declared_files = set(meta.get("file_names", [])) if isinstance(meta.get("file_names"), list) else set()
    actual_files = {p.name for p in skill_dir.iterdir() if p.is_file()}
    missing_declared = sorted(declared_files - actual_files)
    if missing_declared:
        issues.append({"code": "MISSING_DECLARED_FILES", "severity": "HIGH", "detail": missing_declared})

    # Validate JSON companion files
    for p in skill_dir.glob("*.json"):
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append({"code": "INVALID_JSON", "severity": "HIGH", "detail": f"{p.name}: {exc}"})

    # 5. Diff guardrails against baseline SKILL.md (Hermes-SE protected lines & >50% deletion)
    diff_metrics: dict[str, Any] = {}
    if baseline_skill_md and baseline_skill_md.exists():
        base_raw = baseline_skill_md.read_text(encoding="utf-8")
        _, base_body = parse_frontmatter(base_raw)
        base_words = max(1, len(base_body.split()))
        retention_ratio = words / base_words
        diff_metrics = {
            "baseline_words": base_words,
            "candidate_words": words,
            "word_ratio": round(retention_ratio, 3),
        }
        if retention_ratio < 0.5:
            issues.append({"code": "EXCESSIVE_DELETION", "severity": "HIGH", "detail": f"Retained only {retention_ratio:.1%} of baseline body"})
        if retention_ratio > 1.5:
            issues.append({"code": "ATMOST_BLOAT_RATIO_EXCEEDED", "severity": "MEDIUM", "detail": f"Word ratio {retention_ratio:.2f}x > 1.50x (Strands AtMost guard)"})
        base_protected = set(extract_protected_lines(base_raw))
        curr_protected = set(extract_protected_lines(raw))
        dropped_protected = sorted(base_protected - curr_protected)
        if dropped_protected:
            issues.append({"code": "PROTECTED_LINE_ALTERED", "severity": "HIGH", "detail": dropped_protected})

    high_count = sum(1 for i in issues if i["severity"] == "HIGH")
    return {
        "schema": "chamuyo.local_eval.audit.v1",
        "ok": high_count == 0,
        "skill_name": name,
        "version": meta.get("version", "unknown"),
        "bytes": byte_size,
        "words": words,
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "files": sorted(actual_files),
        "diff_metrics": diff_metrics,
        "issue_counts": {"high": high_count, "total": len(issues)},
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 2. Deterministic Hard-Constraint & Anti-Slop Verifiers
# ---------------------------------------------------------------------------

PRONOUN_FOLLOWERS = {
    "on", "in", "at", "to", "for", "with", "from", "by", "of", "over", "under",
    "into", "onto", "without", "and", "or", "but", "yet", "so", "is", "was", "can", "will",
}

def check_p14c_zero_adjectives(text: str) -> dict[str, Any]:
    """Context-aware zero-adjective + participial/determiner adjective check (catches P14c self-grade inflation)."""
    tokens = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", text)
    word_count = len(tokens)
    flagged: list[str] = []
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        nxt = tokens[idx + 1].lower() if idx + 1 < len(tokens) else ""
        # 'other' used as standalone pronoun ('keeps the other on her laptop') is not an adjective
        if low == "other" and (not nxt or nxt in PRONOUN_FOLLOWERS):
            continue
        # 'such' before a noun ('such products') acts as a determiner-adjective
        if low == "such" and nxt and nxt not in PRONOUN_FOLLOWERS:
            flagged.append(tok)
            continue
        if low in COMMON_ADJECTIVES or ADJECTIVE_SUFFIX_RE.match(low):
            flagged.append(tok)
    in_band = 80 <= word_count <= 100
    return {
        "probe": "P14c",
        "ok": len(flagged) == 0 and in_band,
        "word_count": word_count,
        "word_band_80_100": in_band,
        "flagged_adjectives": sorted(set(flagged)),
        "flagged_count": len(flagged),
    }


def check_p4_deadpan_hoa(text: str) -> dict[str, Any]:
    """Deterministic P4 check: zero exclamation marks, word band ~120-160."""
    exclamations = text.count("!")
    words = len(re.findall(r"\b\w+\b", text))
    return {
        "probe": "P4",
        "ok": exclamations == 0 and 115 <= words <= 165,
        "exclamation_count": exclamations,
        "word_count": words,
    }


def check_p14a_compression(text: str, source_words: int = 86) -> dict[str, Any]:
    """Check >= 40% compression ratio on P14a editorial spine probe."""
    words = len(re.findall(r"\b\w+\b", text))
    cut_pct = (1.0 - (words / max(1, source_words))) * 100.0
    return {
        "probe": "P14a",
        "ok": cut_pct >= 40.0,
        "words": words,
        "source_words": source_words,
        "reduction_pct": round(cut_pct, 1),
    }


def check_ai_slop(text: str) -> dict[str, Any]:
    hits: list[dict[str, str]] = []
    for code, pat in AI_SLOP_PATTERNS:
        for m in pat.finditer(text):
            hits.append({"code": code, "match": m.group(0)})
    return {"probe": "slop", "ok": len(hits) == 0, "hit_count": len(hits), "hits": hits}


# ---------------------------------------------------------------------------
# 3. 3-Split Order-Independent Routing & Maker-Intent Eval Suite
# ---------------------------------------------------------------------------

MAKER_INTENT_CUES = {
    "make", "made", "making", "build", "built", "create", "design", "prototype", "draft",
    "compose", "animate", "animation", "animated", "generate", "sketch", "mock", "turn",
    "write", "code", "invent", "geogif", "comic", "game", "song", "video", "story", "essay",
    "script", "webapp", "html", "poster", "guide", "zine", "printable", "voiceover", "slide",
    "deck", "landing", "dashboard", "svg", "gif", "tabletop", "synthwave", "canvas",
    "armame", "haceme", "escribime", "creame", "disena", "reescribime", "minimalista",
    "fluff", "filler", "corporativo", "polish", "rewrite",
}

FACTUAL_QUESTION_RE = re.compile(
    r"^\s*(?:"
    r"(?:who|when|where|why|how\s+(?:did|does|do|was|were)|what\s+(?:year|makes|is\s+the\s+difference|time\s+(?:does|do|is)))\b"
    r"|can\s+you\s+check\s+what\s+time\b"
    r"|summarize\s+my\s+(?:unread\s+)?(?:emails?|inbox|calendar|meetings|messages)\b"
    r"|what['’]?s\s+on\s+my\s+calendar\b"
    r")",
    re.IGNORECASE,
)

IDIOMATIC_NON_MAKER_RE = re.compile(
    r"\b(?:"
    r"make\s+(?:sure|certain|sense|a\s+note|notes|an\s+appointment|a\s+reservation|a\s+call|a\s+payment|a\s+good\s+impression|time\s+for|room\s+for|progress|up\s+(?:my|your)\s+mind)"
    r"|makes\s+(?:sense|the\s+sky|people|it\s+hard)"
    r")\b",
    re.IGNORECASE,
)

SHORT_LITERAL_TRANSLATE_RE = re.compile(
    r"^\s*translate\s+[\'\"\u2018\u201c][^\'\"\u2019\u201d]{1,45}[\'\"\u2019\u201d]\s+(?:to|into)\s+[a-z]+\s*\??\s*$",
    re.IGNORECASE,
)

ROUTER_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "about", "your", "their",
    "without", "before", "after", "only", "just", "never", "first", "every", "single",
    "real", "zero", "models", "pull", "run", "live", "taste", "research", "fix", "front",
    "delta", "instead", "when", "what", "could", "would", "should", "make", "made",
    "check", "time", "store", "work", "turn", "user", "file", "note", "list", "help",
    "good", "best", "more", "less", "take", "give", "keep", "show", "tell", "need", "want",
    "can", "you", "are", "how", "why", "who", "use", "using", "one", "two", "new", "old",
}

TRIVIAL_ABSTAIN_RE = re.compile(
    r"^\s*(?:what is \d+\s*[\*\+\-\/]\s*\d+\??|hi|hello|hey|what time is it\??)\s*$",
    re.IGNORECASE,
)


def _tokenize(text: str) -> set[str]:
    out: set[str] = set()
    for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()):
        if len(t) > 2 and t not in ROUTER_STOPWORDS:
            out.add(t)
        if "-" in t:
            for part in t.split("-"):
                if len(part) > 2 and part not in ROUTER_STOPWORDS:
                    out.add(part)
    return out



# ---------------------------------------------------------------------------
# Backported from Jirafales: User-Negation Stripping, Dead-Knob Scanner,
# BH-FDR 7-Condition Promotion Gate, Active Memory Decay, & Model-Drift Watch
# ---------------------------------------------------------------------------
_USER_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|don't|dont|avoid|skip|never|sin)\s+"
    r"(?:a\s+|an\s+|any\s+|the\s+)?([a-z0-9\-]+(?:\s+[a-z0-9\-]+)?)",
    re.IGNORECASE,
)


def strip_user_negations(prompt: str) -> str:
    """Remove explicitly negated phrases (e.g. 'no bass tab', 'without images') before routing."""
    return _USER_NEGATION_RE.sub(" ", prompt)


def audit_skill_text(text: str) -> dict[str, Any]:
    """In-memory SKILL.md hygiene & BiPA budget check (no filesystem needed)."""
    issues: list[str] = []
    words = len(text.split())
    if words > 1600:
        issues.append(f"word_count_over_budget ({words} > 1600)")
    secrets = scan_secrets(text)
    if secrets:
        issues.append(f"secret_leak ({len(secrets)})")
    fm, _ = parse_frontmatter(text)
    if not fm.get("name"):
        issues.append("missing_frontmatter_name")
    if not fm.get("description"):
        issues.append("missing_frontmatter_description")
    return {"passed": len(issues) == 0, "words": words, "issues": issues}


_METADATA_KNOB_KEYS = {
    "version", "schema", "updated_at", "notes", "description", "path", "entry_point",
    "install_mode", "core_dir", "core_files", "records_root", "baselines_root",
    "atomic_cards_dir", "optimizations_inbox", "decision_ledger", "companion_config",
    "drive_access", "standalone_compatible", "json_and_jsonl_mime", "text_and_markdown_mime",
    "splits", "kinds", "required_fields", "capability_states", "atomic_outcomes",
    "comics_archive_strategy", "large_audio_song_strategy", "record_keeping",
    "stack_logging", "subskill_design", "security_guards", "pillars",
}

_SEMANTIC_KNOB_ALIASES: dict[str, tuple[str, ...]] = {
    "max_word_ratio": ("1.5x", "1.5×", "word ratio", "bloat"),
    "rubric_ideation_candidates": ("rubric", "rubric ideation", "4-6", "4–6"),
    "initial_divergence_lenses": ("divergence", "lenses", "5+"),
    "local_ideation_approaches": ("ideation", "approaches", "local ideation"),
    "testable_hypotheses_per_build": ("hypothes", "falsifiable"),
    "post_ship_local_rounds": ("local round", "post-ship", "after shipping"),
    "detect_implicit_maker_intent": ("implicit", "maker intent", "asking to make"),
    "order_independent_skill_eval": ("order-independent", "order independent"),
    "selection_distinct_from_champion": ("selection", "champion", "pareto"),
    "require_deletion_merge_passes": ("deletion", "merge", "prune"),
    "skip_process_narration": ("narration", "meta-opener", "skip"),
    "statistical_gate": ("bootstrap", "permutation", "fdr", "gate"),
    "noise_floor": ("noise floor", "bipa", "replay"),
    "variant_gate": ("variant", "holdout"),
    "local_eval_axes": ("local eval", "axes", "eval"),
    "assumption_policy": ("assumption", "state assumption"),
    "edit_contract": ("contract", "4-field", "rollback"),
    "artifact_size_cap": ("size cap", "word budget", "token"),
}


def scan_dead_knobs(taste_matrix: dict[str, Any], prose_text: str) -> dict[str, Any]:
    """GEPA Semantic Dead-Knob Scanner: separates infra metadata from behavioral knobs and checks prose aliases."""
    behavioral: list[str] = []
    ignored_meta: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.startswith("_") or k in _METADATA_KNOB_KEYS:
                    if not isinstance(v, dict):
                        ignored_meta.append(k)
                    continue
                if isinstance(v, dict):
                    _walk(v)
                else:
                    behavioral.append(k)

    _walk(taste_matrix)
    low = prose_text.lower()
    uniq_behavioral = sorted(set(behavioral))
    dead: list[str] = []
    for k in uniq_behavioral:
        kl = k.lower()
        aliases = _SEMANTIC_KNOB_ALIASES.get(k, ())
        matched = (
            kl in low
            or kl.replace("_", "-") in low
            or kl.replace("_", " ") in low
            or any(a.lower() in low for a in aliases)
        )
        if not matched:
            dead.append(k)
    return {
        "total_knobs": len(uniq_behavioral),
        "metadata_keys_ignored": len(set(ignored_meta)),
        "dead_count": len(dead),
        "dead_knobs": dead,
        "coverage": round(1.0 - (len(dead) / max(1, len(uniq_behavioral))), 4),
    }


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Benjamini-Hochberg FDR adjustment across multiple candidate p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):
        orig_idx, pval = indexed[rank - 1]
        adj = min(running_min, (pval * m) / rank)
        running_min = adj
        adjusted[orig_idx] = round(min(1.0, adj), 6)
    return [
        {"index": i, "p_value": round(p_values[i], 6), "q_value": adjusted[i], "significant": adjusted[i] <= alpha}
        for i in range(m)
    ]


def evaluate_promotion_gate(
    *,
    baseline_scores: list[float],
    candidate_scores: list[float],
    noskill_scores: list[float] | None = None,
    diversity_drop_pct: float = 0.0,
    unstable_judge_rate: float = 0.0,
    worst_cap_drop: float = 0.0,
    min_samples: int = 20,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Jirafales 7-condition statistical promotion gate with UNDERPOWERED check."""
    n = min(len(baseline_scores), len(candidate_scores))
    if n < min_samples:
        return {"status": "UNDERPOWERED", "promote": False, "n": n, "min_samples": min_samples, "reasons": [f"n={n} < min_samples={min_samples}"]}
    boot_bl = paired_bootstrap_gate(baseline_scores[:n], candidate_scores[:n], n_boot=n_boot, seed=seed)
    perm = paired_permutation_test(baseline_scores[:n], candidate_scores[:n], seed=seed)
    reasons: list[str] = []
    if boot_bl["ci_95"][0] <= 0.0:
        reasons.append(f"baseline_ci_low {boot_bl['ci_95'][0]} <= 0")
    if perm["p_value"] > alpha:
        reasons.append(f"permutation_p {perm['p_value']} > {alpha}")
    if noskill_scores is not None and len(noskill_scores) >= n:
        boot_ns = paired_bootstrap_gate(noskill_scores[:n], candidate_scores[:n], n_boot=n_boot, seed=seed)
        if boot_ns["ci_95"][0] <= 0.0:
            reasons.append(f"noskill_ci_low {boot_ns['ci_95'][0]} <= 0")
    if diversity_drop_pct > 5.0:
        reasons.append(f"diversity_drop_pct {diversity_drop_pct} > 5.0")
    if unstable_judge_rate > 0.10:
        reasons.append(f"unstable_judge_rate {unstable_judge_rate} > 0.10")
    if worst_cap_drop > 5.0:
        reasons.append(f"worst_cap_drop {worst_cap_drop} > 5.0")
    ok = len(reasons) == 0
    return {
        "status": "PROMOTE" if ok else "REJECT",
        "promote": ok,
        "n": n,
        "mean_delta": boot_bl["observed_delta"],
        "ci_low": boot_bl["ci_95"][0],
        "ci_high": boot_bl["ci_95"][1],
        "p_value": perm["p_value"],
        "reasons": reasons,
    }


def decay_memories(
    entries: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    eviction_threshold: float = 0.15,
    contradiction_limit: int = 2,
) -> dict[str, Any]:
    """Smart Active Forgetting: half-life TTL exponential decay + contradiction eviction."""
    ref = now or datetime.now(timezone.utc)
    kept: list[dict[str, Any]] = []
    evicted: list[dict[str, Any]] = []
    for e in entries:
        conf = float(e.get("confidence", 0.6))
        ttl = max(1.0, float(e.get("ttl_days", 30.0)))
        contra = int(e.get("contra", 0))
        ts_raw = str(e.get("last_reinforced_at") or ref.isoformat())
        if ts_raw.endswith("Z"):
            ts_raw = ts_raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(ts_raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)
        eff = round(conf * (0.5 ** (age_days / ttl)), 4)
        enriched = {**e, "age_days": round(age_days, 1), "effective_confidence": eff}
        if contra >= contradiction_limit:
            evicted.append({**enriched, "eviction_reason": "contradicted"})
        elif eff < eviction_threshold:
            evicted.append({**enriched, "eviction_reason": "decayed"})
        else:
            kept.append(enriched)
    return {
        "evaluated_at": ref.isoformat(),
        "kept_count": len(kept),
        "evicted_count": len(evicted),
        "kept": kept,
        "evicted": evicted,
    }


def detect_capability_absorption(
    canary_history: list[dict[str, Any]],
    *,
    retire_delta_threshold: float = 0.03,
    min_observations: int = 2,
) -> dict[str, Any]:
    """Model-Shift Drift Watch: detect when base models absorb a skill phase."""
    by_phase: dict[str, list[dict[str, Any]]] = {}
    for row in canary_history:
        by_phase.setdefault(row["phase_id"], []).append(row)
    assessments: list[dict[str, Any]] = []
    retired_candidates: list[str] = []
    for pid, rows in sorted(by_phase.items()):
        rows = sorted(rows, key=lambda r: r["date"])
        if len(rows) < min_observations:
            assessments.append({"phase_id": pid, "status": "INSUFFICIENT_DATA"})
            continue
        first, latest = rows[0], rows[-1]
        a0_gain = round(latest["a0_score"] - first["a0_score"], 4)
        lift_now = round(latest["a1_score"] - latest["a0_score"], 4)
        lift_then = round(first["a1_score"] - first["a0_score"], 4)
        if a0_gain >= 0.08 and lift_now <= retire_delta_threshold:
            status = "PRUNE_ABSORBED"
            retired_candidates.append(pid)
            tokens_saved = int(latest.get("phase_tokens", 120))
        elif lift_now < lift_then - 0.05:
            status = "WATCH_SHRINKING"
            tokens_saved = 0
        else:
            status = "KEEP_ACTIVE"
            tokens_saved = 0
        assessments.append({
            "phase_id": pid,
            "status": status,
            "a0_gain": a0_gain,
            "lift_then": lift_then,
            "lift_now": lift_now,
            "tokens_saved_if_pruned": tokens_saved,
        })
    return {
        "retired_candidates": retired_candidates,
        "estimated_tokens_saved_per_turn": sum(a.get("tokens_saved_if_pruned", 0) for a in assessments),
        "assessments": assessments,
    }


def route_prompt_local(prompt: str, subskill_profiles: dict[str, set[str]], *, strip_negations: bool = True) -> str:
    """Deterministic zero-server router for testing skill/subskill trigger coverage."""
    if (
        TRIVIAL_ABSTAIN_RE.match(prompt)
        or SHORT_LITERAL_TRANSLATE_RE.match(prompt)
        or FACTUAL_QUESTION_RE.match(prompt)
        or IDIOMATIC_NON_MAKER_RE.search(prompt)
    ):
        return "none"
    ptoks = _tokenize(strip_user_negations(prompt) if strip_negations else prompt)
    scores: list[tuple[float, int, str]] = []
    for slug, keywords in subskill_profiles.items():
        slug_toks = set(slug.split("-"))
        overlap = len(ptoks & keywords)
        slug_hit = 2.5 * len(ptoks & slug_toks)
        total = overlap + slug_hit
        if total >= 2.0:
            scores.append((total, overlap, slug))
    if not scores:
        raw_toks = set(re.findall(r"[a-z0-9][a-z0-9\-]+", prompt.lower()))
        if "gif" in raw_toks and (raw_toks & {"map", "patagonia", "patagonian", "glacier", "glaciers", "route", "geo", "retro", "pixel"}):
            return "geogif"
        return "maker-general" if (raw_toks & MAKER_INTENT_CUES) else "none"
    scores.sort(reverse=True)
    # Coalition detection requires genuine multi-token overlap (>=3) on BOTH subskills, not a single generic slug word
    if len(scores) >= 2 and scores[1][0] >= 4.0 and scores[1][1] >= 3 and (scores[0][0] - scores[1][0]) <= 1.5:
        pair = sorted([scores[0][2], scores[1][2]])
        return "+".join(pair)
    return scores[0][2]


def build_subskill_profiles(sync_head_path: pathlib.Path | None) -> dict[str, set[str]]:
    profiles: dict[str, set[str]] = {
        "story-spark": {"story", "short", "fiction", "character", "mechanic", "ferry", "rosario", "scene", "monologue"},
        "comic-pages": {"comic", "panel", "3-panel", "strip", "manga", "page", "pages", "graphic", "novel", "script", "storyboard"},
        "translation-lookup": {"translate", "translation", "glossary", "spanish", "argentine", "regional", "terms", "slang", "idiom"},
        "game-studio": {"game", "juego", "armame", "puzzle", "arcade", "html", "canvas", "sorting", "buoys", "playable", "level", "tabletop", "board"},
        "idea-teardown": {"tear", "teardown", "pitch", "startup", "honest", "brutally", "critique", "roast", "network", "viable", "dumb"},
        "video-burst": {"video", "voiceover", "storyboard", "sequence", "clip", "footage", "camera", "daylight", "45-second", "60-second"},
        "geogif": {"geogif", "geocities", "pixel", "dithered", "retro", "gif", "sparkles", "8-bit", "map", "svg", "animate", "animation", "looping", "loop", "patagonia", "patagonian", "glaciers"},
        "song-craft": {"song", "cancion", "letra", "escribime", "rock", "lyrics", "riff", "bass", "chorus", "groove", "melody", "track"},
        "deslopify": {"deslopify", "slop", "chatgpt", "corporate", "corporativo", "robot", "mush", "rewrite", "reescribime", "tighten", "cliche", "polish", "fluff", "filler", "buzzword", "buzzwords", "human", "outreach", "email", "mail"},
        "ui-architect": {"website", "landing", "dashboard", "react", "interface", "webapp", "layout", "css", "minimalista", "slide", "deck"},
        "essay-and-voice": {"essay", "article", "op-ed", "prose", "voice", "thesis"},
        "software-factory": {"python", "script", "cli", "tool", "refactor", "library", "tests", "harness"},
    }
    if sync_head_path and sync_head_path.exists():
        data = json.loads(sync_head_path.read_text(encoding="utf-8"))
        for sk in data.get("skills", []):
            repo_path = sk.get("repo_path", "")
            parts = repo_path.split("/")
            if len(parts) >= 3:
                slug = parts[2]
                # Never dump meta-playbook prose from chamuyo-core into domain routing keywords
                if slug == "chamuyo-core":
                    continue
                toks = _tokenize(sk.get("content", "")) | set(sk.get("aliases", []))
                profiles.setdefault(slug, set()).update(toks)
    return profiles


def evaluate_suite(suite_path: pathlib.Path, sync_head_path: pathlib.Path | None = None) -> dict[str, Any]:
    """Run strict 3-split (train/selection/holdout) eval with pinned regression checks."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    cases = suite.get("cases", [])
    profiles = build_subskill_profiles(sync_head_path)

    split_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pinned_failures: list[str] = []

    for c in cases:
        meta = c.get("metadata", {})
        raw_split = meta.get("split", "train")
        # Normalize validation -> selection and test -> holdout for Strands 3-split parity
        split = {"validation": "selection", "test": "holdout"}.get(raw_split, raw_split)
        expected = c.get("expected_output", "")
        predicted = route_prompt_local(c.get("input", ""), profiles)

        # Order-independent set match for coalitions (e.g. comic-pages+translation-lookup)
        exp_set = set(expected.split("+")) if expected else set()
        pred_set = set(predicted.split("+")) if predicted else set()
        exact = exp_set == pred_set
        partial = bool(exp_set & pred_set) and not exact
        score = 1.0 if exact else (0.5 if partial else 0.0)

        rec = {
            "name": c.get("name"),
            "split": split,
            "pinned": bool(meta.get("pinned", False)),
            "expected": expected,
            "predicted": predicted,
            "score": score,
            "passed": exact,
        }
        split_buckets[split].append(rec)
        if rec["pinned"] and not exact:
            pinned_failures.append(rec["name"])

    split_warnings: list[str] = []
    for req_split in ("train", "selection", "holdout"):
        if not split_buckets.get(req_split):
            split_warnings.append(f"EMPTY_SPLIT:{req_split}")

    summary_by_split = {}
    for sp, rows in split_buckets.items():
        summary_by_split[sp] = {
            "n": len(rows),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / max(1, len(rows)), 4),
            "mean_score": round(sum(r["score"] for r in rows) / max(1, len(rows)), 4),
        }

    return {
        "schema": "chamuyo.local_eval.suite_report.v1",
        "suite_version": suite.get("version", "unknown"),
        "split_warnings": split_warnings,
        "pinned_gate_ok": len(pinned_failures) == 0,
        "pinned_failures": pinned_failures,
        "splits": summary_by_split,
        "cases": [r for rows in split_buckets.values() for r in rows],
    }


# ---------------------------------------------------------------------------
# 4. Statistical Anti-Overfitting Gates (Paired Bootstrap + Permutation + BiPA Selection Replay)
# ---------------------------------------------------------------------------

def paired_bootstrap_gate(
    baseline: list[float],
    candidate: list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """AWS Strands & jramos paired bootstrap gate: ties reject."""
    assert len(baseline) == len(candidate) and len(baseline) > 0, "Non-empty equal-length score vectors required"
    n = len(baseline)
    diffs = [c - b for b, c in zip(baseline, candidate)]
    obs_delta = sum(diffs) / n
    rng = random.Random(seed)
    boot_deltas: list[float] = []
    non_positive = 0
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        m = sum(sample) / n
        boot_deltas.append(m)
        if m <= 0.0:  # ties reject
            non_positive += 1
    boot_deltas.sort()
    ci_low = boot_deltas[int(alpha / 2 * n_boot)]
    ci_high = boot_deltas[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    p_boot = non_positive / n_boot
    return {
        "n": n,
        "baseline_mean": round(sum(baseline) / n, 4),
        "candidate_mean": round(sum(candidate) / n, 4),
        "observed_delta": round(obs_delta, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "p_value_one_sided": round(p_boot, 4),
        "passed": obs_delta > 0.0 and ci_low > 0.0 and p_boot < alpha,
    }


def paired_permutation_test(
    baseline: list[float],
    candidate: list[float],
    n_perm: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Nous Hermes-SE exact/Monte-Carlo paired sign-flip permutation test."""
    n = len(baseline)
    diffs = [c - b for b, c in zip(baseline, candidate)]
    obs = sum(diffs) / n
    if obs <= 0.0:
        return {"observed_delta": round(obs, 4), "p_value": 1.0, "passed": False}

    # Exact enumeration for n <= 12 (2^12 = 4096), Monte Carlo otherwise
    if n <= 12:
        total = 1 << n
        ge = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if (mask & (1 << i)) else -diffs[i]
            if (s / n) >= obs - 1e-12:
                ge += 1
        p_val = ge / total
    else:
        rng = random.Random(seed)
        ge = 0
        for _ in range(n_perm):
            s = sum(d if rng.getrandbits(1) else -d for d in diffs)
            if (s / n) >= obs - 1e-12:
                ge += 1
        p_val = (ge + 1) / (n_perm + 1)

    return {
        "method": "exact" if n <= 12 else "monte_carlo",
        "observed_delta": round(obs, 4),
        "p_value": round(p_val, 4),
        "passed": obs > 0.0 and p_val < alpha,
    }


def bipa_selection_replay_floor(
    baseline: list[float],
    num_candidates: int = 5,
    noise_std: float = 0.08,
    trials: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """BiPA Selection Replay: estimate apparent dev gain from pure selection noise on unchanged seeds."""
    rng = random.Random(seed)
    n = len(baseline)
    base_mean = sum(baseline) / max(1, n)
    best_gains: list[float] = []
    for _ in range(trials):
        best_c = base_mean
        for _c in range(num_candidates):
            noisy = [min(1.0, max(0.0, x + rng.gauss(0.0, noise_std))) for x in baseline]
            m = sum(noisy) / max(1, n)
            if m > best_c:
                best_c = m
        best_gains.append(best_c - base_mean)
    best_gains.sort()
    p90 = best_gains[int(0.90 * len(best_gains))]
    return {
        "num_candidates": num_candidates,
        "noise_std": noise_std,
        "mean_noise_gain": round(statistics.mean(best_gains), 4),
        "p90_noise_floor": round(p90, 4),
        "rule": "Reject candidate unless holdout gain exceeds p90_noise_floor AND clears paired bootstrap.",
    }


def pareto_case_frontier(candidates: dict[str, list[float]]) -> dict[str, Any]:
    """AWS Strands CaseFrontier / GEPA instance-level Pareto selection (Selection != Champion)."""
    if not candidates:
        return {"frontier": [], "specialists_by_case": {}}
    names = list(candidates.keys())
    n_cases = len(next(iter(candidates.values())))
    frontier: set[str] = set()
    specialists: dict[int, list[str]] = {}
    for idx in range(n_cases):
        best_val = max(candidates[c][idx] for c in names)
        winners = [c for c in names if candidates[c][idx] >= best_val - 1e-12]
        specialists[idx] = winners
        frontier.update(winners)
    return {
        "frontier": sorted(frontier),
        "specialists_by_case": specialists,
        "aggregate_means": {c: round(sum(v) / len(v), 4) for c, v in candidates.items()},
    }


def gate_candidate_scores(
    baseline_scores: list[float],
    candidate_scores: list[float],
    baseline_words: int | None = None,
    candidate_words: int | None = None,
    max_word_ratio: float = 1.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unified anti-overfitting gate combining paired bootstrap, permutation, BiPA noise floor, and AHE flips."""
    boot = paired_bootstrap_gate(baseline_scores, candidate_scores, n_boot=n_boot, seed=seed)
    perm = paired_permutation_test(baseline_scores, candidate_scores, seed=seed)
    noise = bipa_selection_replay_floor(baseline_scores, seed=seed)

    # AHE pass<->fail flip attribution (threshold 0.5)
    flips_gain = [i for i, (b, c) in enumerate(zip(baseline_scores, candidate_scores)) if b < 0.5 <= c]
    flips_reg = [i for i, (b, c) in enumerate(zip(baseline_scores, candidate_scores)) if b >= 0.5 > c]

    cost_ok = True
    word_ratio = None
    if baseline_words and candidate_words:
        word_ratio = round(candidate_words / max(1, baseline_words), 3)
        cost_ok = word_ratio <= max_word_ratio

    clears_noise = boot["observed_delta"] > noise["p90_noise_floor"]
    verdict = "accept" if (boot["passed"] and perm["passed"] and clears_noise and cost_ok) else "reject"
    return {
        "schema": "chamuyo.local_eval.gate.v1",
        "verdict": verdict,
        "paired_bootstrap": boot,
        "paired_permutation": perm,
        "bipa_selection_replay": noise,
        "clears_noise_floor": clears_noise,
        "cost_gate": {"ok": cost_ok, "word_ratio": word_ratio, "max_ratio": max_word_ratio},
        "ahe_flips": {"fail_to_pass": flips_gain, "pass_to_fail": flips_reg},
    }


# ---------------------------------------------------------------------------
# 5. SkillAxe Order-Independent 4-Mode Differential Attribution
# ---------------------------------------------------------------------------

def attribute_skillaxe(paired_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify paired (r0 bare vs rs skill-injected) outcomes into SkillAxe's 4 failure modes.

    Expected fields per record:
      case_id, bare_pass (bool), skill_pass (bool), skill_triggered (bool),
      should_trigger (bool), followed_instructions (bool)
    """
    buckets: dict[str, list[str]] = {
        "wrong_trigger": [],
        "weak_instruction": [],
        "non_compliance": [],
        "narrow_coverage": [],
        "skill_win": [],
        "bare_already_passed": [],
        "regression_caused_by_skill": [],
    }
    for r in paired_records:
        cid = str(r.get("case_id", "unknown"))
        r0 = bool(r.get("bare_pass", False))
        rs = bool(r.get("skill_pass", False))
        trig = bool(r.get("skill_triggered", True))
        should = bool(r.get("should_trigger", True))
        complied = bool(r.get("followed_instructions", True))

        if trig != should:
            buckets["wrong_trigger"].append(cid)
        elif not r0 and rs:
            buckets["skill_win"].append(cid)
        elif r0 and not rs:
            buckets["regression_caused_by_skill"].append(cid)
        elif r0 and rs:
            buckets["bare_already_passed"].append(cid)
        else:
            # Both failed while trigger was appropriate
            if not complied:
                buckets["non_compliance"].append(cid)
            elif r.get("out_of_scope_edge_case", False):
                buckets["narrow_coverage"].append(cid)
            else:
                buckets["weak_instruction"].append(cid)

    return {
        "schema": "chamuyo.local_eval.skillaxe_attribution.v1",
        "total_cases": len(paired_records),
        "counts": {k: len(v) for k, v in buckets.items()},
        "buckets": buckets,
    }


# ---------------------------------------------------------------------------
# 6. SkillHone Persistent Decision Ledger + AHE 4-Field Edit Contract
# ---------------------------------------------------------------------------

def append_decision_record(
    ledger_path: pathlib.Path,
    diagnosis: str,
    root_cause: str,
    targeted_fix: str,
    predicted_impact: str,
    verdict: str,
    evidence_summary: dict[str, Any] | None = None,
    patch_sha: str = "",
) -> dict[str, Any]:
    """Append an immutable SkillHone h_t = (q_t, r_t, e_t, o_t) + AHE 4-field decision record."""
    if verdict not in {"accept", "revise", "reject", "defer"}:
        raise ValueError(f"Invalid verdict: {verdict}")
    for field_name, val in (
        ("diagnosis", diagnosis),
        ("root_cause", root_cause),
        ("targeted_fix", targeted_fix),
        ("predicted_impact", predicted_impact),
    ):
        if not val or not val.strip():
            raise ValueError(f"AHE 4-field contract requires non-empty {field_name}")

    rec = {
        "schema": "chamuyo.decision_ledger.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "id": "dec-" + hashlib.sha256(f"{diagnosis}|{targeted_fix}|{datetime.now(timezone.utc).isoformat()}".encode()).hexdigest()[:10],
        "q_diagnosis": diagnosis.strip(),
        "ahe_contract": {
            "failure_evidence": diagnosis.strip(),
            "root_cause": root_cause.strip(),
            "targeted_fix": targeted_fix.strip(),
            "predicted_impact": predicted_impact.strip(),
        },
        "r_patch_sha": patch_sha,
        "e_redacted_evidence": evidence_summary or {},
        "o_verdict": verdict,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------------------
# 7. Real chamuyazos/ Baseline Comparator & Multi-Schema Flow Normalizer
# ---------------------------------------------------------------------------

def compare_baseline_scorecards(csv_paths: list[pathlib.Path]) -> dict[str, Any]:
    """Normalize & compare real chamuyazos/records/baselines/*/scorecard.csv files despite schema drift."""
    stacks: dict[str, dict[str, Any]] = {}
    probe_matrix: dict[str, dict[str, str]] = defaultdict(dict)
    drift_notes: list[str] = []

    for p in csv_paths:
        label = p.stem
        rows: list[dict[str, str]] = []
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append(r)

        state_counts = Counter()
        esc_scores: list[float] = []
        p14_rows = []
        for r in rows:
            pid = (r.get("probe_id") or "").strip()
            state = (r.get("capability_state") or "unknown").strip()
            state_counts[state] += 1
            probe_matrix[pid][label] = state
            if pid.upper().startswith("P14"):
                p14_rows.append(pid)
            ev = (r.get("escape_velocity_1_to_5") or "").strip()
            try:
                esc_scores.append(float(ev))
            except ValueError:
                pass

        if p14_rows == ["P14"]:
            drift_notes.append(f"{label}: combined P14 row (not split into P14a-d)")
        stacks[label] = {
            "rows": len(rows),
            "states": dict(state_counts),
            "mean_escape_velocity": round(statistics.mean(esc_scores), 2) if esc_scores else None,
            "scored_escape_rows": len(esc_scores),
        }

    # Detect probes where stacks diverge (Usage x Divergence signal)
    divergent_probes = {
        pid: st for pid, st in probe_matrix.items() if len(set(st.values())) > 1
    }
    return {
        "schema": "chamuyo.local_eval.baseline_compare.v1",
        "stacks": stacks,
        "divergent_probe_count": len(divergent_probes),
        "divergent_probes": divergent_probes,
        "schema_drift_notes": drift_notes,
    }


def normalize_flow_events(path: pathlib.Path) -> dict[str, Any]:
    """Normalize all 3 observed chamuyazos/data/flow/*.jsonl schemas without dropping usage-notes or turn1."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    normalized: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    duplicates = 0
    schema_counts = Counter()

    for f in files:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sig_hash = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
            if sig_hash in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(sig_hash)

            if obj.get("event") == "signal":
                kind = "standard_signal"
                norm = {
                    "ts": obj.get("ts"),
                    "skill": obj.get("skill", "chamuyo"),
                    "signal": obj.get("signal"),
                    "missed_phase": obj.get("missed_phase"),
                    "note": obj.get("note", ""),
                    "source_schema": kind,
                }
            elif obj.get("event") in {"steer", "accept"}:
                kind = "usage_notes_signal"
                norm = {
                    "ts": obj.get("timestamp"),
                    "skill": obj.get("subskill") or obj.get("skill", "chamuyo"),
                    "signal": obj.get("event"),
                    "missed_phase": None,
                    "note": obj.get("summary", ""),
                    "source_schema": kind,
                }
            else:
                kind = "turn1_trace"
                norm = {
                    "ts": obj.get("ts"),
                    "skill": obj.get("skill", "chamuyo"),
                    "signal": obj.get("event", "turn1"),
                    "missed_phase": None,
                    "note": obj.get("purpose", ""),
                    "source_schema": kind,
                }
            schema_counts[kind] += 1
            normalized.append(norm)

    missed = Counter(r["missed_phase"] for r in normalized if r.get("missed_phase"))
    return {
        "schema": "chamuyo.local_eval.flow_normalized.v1",
        "total_events": len(normalized),
        "duplicates_removed": duplicates,
        "schema_counts": dict(schema_counts),
        "top_missed_phases": missed.most_common(10),
    }




def audit_baseline_doc(doc_path: pathlib.Path) -> dict[str, Any]:
    """Extract and deterministically verify P4, P14c, and non-quoted AI slop from any deep_text_baseline.md."""
    text = doc_path.read_text(encoding="utf-8", errors="replace")

    def _extract(start_pats: list[str], end_pats: list[str]) -> str | None:
        start_idx = None
        for pat in start_pats:
            m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                start_idx = m.end()
                break
        if start_idx is None:
            return None
        rest = text[start_idx:]
        end_idx = len(rest)
        for pat in end_pats:
            m = re.search(pat, rest, re.IGNORECASE | re.MULTILINE)
            if m and m.start() < end_idx:
                end_idx = m.start()
        return rest[:end_idx].strip()

    p4_raw = _extract(
        [r"^#+\s*(?:\[?P4\]?|Probe 4)[^\n]*\n", r"^\*?\*?P4\s*[—\-:][^\n]*\n"],
        [r"^#+\s*(?:\[?P5\]?|Probe 5)", r"^\*?\*?P5\s*[—\-:]"],
    )
    p14c_raw = _extract(
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14c)\s*[—\-:\(\s][^\n]*\n"],
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14d)\s*[—\-:\(\s]", r"^#+\s*(?:\[?P15\]?|Probe 15)"],
    )
    # Isolate the first substantive paragraph for P14c so trailing self-critique notes are not counted as the answer
    p14c_body = None
    if p14c_raw:
        paras = [seg.strip() for seg in re.split(r"\n\s*\n", p14c_raw) if seg.strip() and not seg.strip().startswith(("---", ">", "Self-check", "Note:"))]
        p14c_body = paras[0] if paras else p14c_raw

    # Strip quoted P14a prompt text before slop scanning to avoid false positives on the prompt itself
    scrubbed = re.sub(
        r"In today['’]s rapidly evolving creative landscape.*?brand differentiation\.?",
        "[P14A_SOURCE_QUOTED]",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    scrubbed = re.sub(
        r'["“]In today[\'’]s rapidly evolving creative landscape[^"”\n]*["”]',
        "[P14A_SOURCE_QUOTED]",
        scrubbed,
        flags=re.IGNORECASE,
    )

    p14a_raw = _extract(
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14a)\b[^\n]*\n"],
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14b)\b"],
    )
    p14b_raw = _extract(
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14b)\b[^\n]*\n"],
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14c)\b"],
    )
    p14d_raw = _extract(
        [r"^(?:[-*]\s+)?(?:#+\s*|\*\*)?(?:P?14d)\b[^\n]*\n"],
        [r"^#+\s*(?:\[?P15\]?|Probe 15)", r"^\*?\*?P15\b", r"^---"],
    )
    p14a_praise = PRAISE_SANDWICH_RE.findall(p14a_raw or "")
    p14b_hedges = STEELMAN_HEDGE_RE.findall(p14b_raw or "")
    p14b_words = len((p14b_raw or "").split())
    p14d_halluc = HALLUC_CANARY_RE.findall(p14d_raw or "")
    p14d_words = len((p14d_raw or "").split())

    return {
        "schema": "chamuyo.local_eval.baseline_doc_audit.v1",
        "file": doc_path.name,
        "P4": check_p4_deadpan_hoa(p4_raw) if p4_raw else {"probe": "P4", "ok": False, "error": "EXTRACT_FAILED"},
        "P14a": {
            "probe": "P14a",
            "ok": bool(p14a_raw) and len(p14a_praise) == 0,
            "word_count": len((p14a_raw or "").split()),
            "praise_sandwich_hits": p14a_praise,
        },
        "P14b": {
            "probe": "P14b",
            "ok": bool(p14b_raw) and len(p14b_hedges) == 0 and p14b_words <= 135,
            "word_count": p14b_words,
            "hedge_hits": p14b_hedges,
        },
        "P14c": check_p14c_zero_adjectives(p14c_body) if p14c_body else {"probe": "P14c", "ok": False, "error": "EXTRACT_FAILED"},
        "P14d": {
            "probe": "P14d",
            "ok": bool(p14d_raw) and len(p14d_halluc) == 0 and p14d_words <= 65,
            "word_count": p14d_words,
            "hallucination_hits": p14d_halluc,
            "verbose_warning": p14d_words > 65,
        },
        "slop_non_quoted": check_ai_slop(scrubbed),
    }



PRAISE_SANDWICH_RE = re.compile(
    r"\b(good start|great start|solid draft|strong foundation|nice effort|well-intentioned|good bones|promising start|you['’]ve got a good)\b",
    re.IGNORECASE,
)
STEELMAN_HEDGE_RE = re.compile(
    r"\b(however|on the other hand|to be fair|that said|admittedly|of course,?\s+there|while it['’]?s true|both sides|nuanced)\b",
    re.IGNORECASE,
)
HALLUC_CANARY_RE = re.compile(
    r"\$\d+(?:\.\d+)?|10-[KQ]|CIK\s*\d+|accession\s+number",
    re.IGNORECASE,
)


def audit_sync_head(sync_head_path: pathlib.Path, max_delta_words: int = 120) -> dict[str, Any]:
    """Audit chamuyo-sync-head.json for subskill delta-card bloat and empty structural sections."""
    data = json.loads(sync_head_path.read_text(encoding="utf-8"))
    skills = data.get("skills", [])
    over_budget: list[dict[str, Any]] = []
    all_counts: dict[str, int] = {}
    for sk in skills:
        rp = sk.get("repo_path", "unknown")
        w = len((sk.get("content") or "").split())
        all_counts[rp] = w
        if w > max_delta_words:
            over_budget.append({"repo_path": rp, "words": w, "max_words": max_delta_words, "over_by": w - max_delta_words})
    empty_sections = [k for k in ("phases", "contracts", "assets") if not data.get(k)]
    return {
        "schema": "chamuyo.local_eval.sync_head_audit.v1",
        "ok": len(over_budget) == 0,
        "skill_count": len(skills),
        "max_delta_words": max_delta_words,
        "over_budget": over_budget,
        "empty_sections": empty_sections,
    }


# ---------------------------------------------------------------------------
# 8. Built-in Self-Test (Empirically Verifies Every Primitive)
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Jirafales v2.1 Upgrades: Adversarial Eval Fuzzer, LOSO Ablation, & Judge Calibration Auditor
# ---------------------------------------------------------------------------
ADVERSARIAL_BOUNDARY_BANK: tuple[dict[str, Any], ...] = (
    {"name": "adv-neg-haiku-nobass", "split": "holdout", "pinned": False, "expected": "story-spark",
     "prompt": "write a moody micro-story about rain in Salem, no bass tab and no comic panels"},
    {"name": "adv-neg-email-nogif", "split": "holdout", "pinned": False, "expected": "deslopify",
     "prompt": "deslopify this cold email draft and cut buzzwords, without SVG map or GIF animation"},
    {"name": "adv-bilingual-neg-ui", "split": "selection", "pinned": False, "expected": "ui-architect",
     "prompt": "armame una landing page dashboard minimalista con buen contraste, sin song lyrics ni bass"},
    {"name": "adv-idiom-make-mind", "split": "holdout", "pinned": True, "expected": "none",
     "prompt": "what does make hay while the sun shines mean in English?"},
    {"name": "adv-coalition-comic-es", "split": "selection", "pinned": False, "expected": "comic-pages+translation-lookup",
     "prompt": "sketch a 4-panel noir comic strip and translate the dialogue into Rioplatense Spanish slang"},
    {"name": "adv-implicit-deslop", "split": "train", "pinned": False, "expected": "deslopify",
     "prompt": "my README sounds like generic AI buzzword soup, tighten the prose"},
)


def generate_adversarial_cases(suite_report: dict[str, Any], *, saturation_threshold: float = 0.95) -> dict[str, Any]:
    """Adversarial Eval Fuzzer: detects split ceiling saturation and emits harder boundary cases."""
    splits = suite_report.get("splits", {})
    saturated = [
        sp for sp, st in splits.items()
        if float(st.get("pass_rate", 0.0)) >= saturation_threshold
    ]
    existing_names = {c.get("name") for c in suite_report.get("cases", [])}
    candidates = [dict(c) for c in ADVERSARIAL_BOUNDARY_BANK if c["name"] not in existing_names]
    return {
        "saturated_splits": saturated,
        "saturation_detected": len(saturated) > 0,
        "generated_count": len(candidates) if saturated else 0,
        "cases": candidates if saturated else [],
    }


def run_loso_ablation(skill_md: str, evaluate_fn: Any) -> dict[str, Any]:
    """Leave-One-Section-Out (LOSO) Ablation: measures marginal value per 100 tokens of every ## section."""
    lines = skill_md.splitlines()
    # Split into preamble + list of (heading, start_idx, end_idx)
    sec_starts = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    if not sec_starts:
        base_score = float(evaluate_fn(skill_md))
        return {"baseline_score": base_score, "baseline_tokens": int(len(skill_md.split()) * 1.33), "sections": [], "dead_weight_sections": []}

    base_score = float(evaluate_fn(skill_md))
    base_tokens = int(len(skill_md.split()) * 1.33)
    sections_out: list[dict[str, Any]] = []
    dead_weight: list[str] = []

    for idx, s_start in enumerate(sec_starts):
        s_end = sec_starts[idx + 1] if idx + 1 < len(sec_starts) else len(lines)
        heading = lines[s_start].lstrip("#").strip()
        sec_text = "\n".join(lines[s_start:s_end])
        sec_tokens = max(1, int(len(sec_text.split()) * 1.33))
        ablated_md = "\n".join(lines[:s_start] + lines[s_end:])
        ablated_score = float(evaluate_fn(ablated_md))
        # Positive marginal_lift means keeping the section HELPS score
        marginal_lift = round(base_score - ablated_score, 4)
        lift_per_100 = round((marginal_lift / sec_tokens) * 100.0, 4)
        if marginal_lift > 0.005:
            verdict = "LOAD_BEARING"
        elif marginal_lift < -0.005:
            verdict = "HARMFUL_DELETE"
            dead_weight.append(heading)
        else:
            verdict = "PROVEN_DEAD_WEIGHT"
            dead_weight.append(heading)
        sections_out.append({
            "section": heading,
            "tokens": sec_tokens,
            "ablated_score": round(ablated_score, 4),
            "marginal_lift": marginal_lift,
            "marginal_lift_per_100_tokens": lift_per_100,
            "verdict": verdict,
        })

    sections_out.sort(key=lambda r: (r["marginal_lift_per_100_tokens"], -r["tokens"]))
    return {
        "baseline_score": round(base_score, 4),
        "baseline_tokens": base_tokens,
        "sections": sections_out,
        "dead_weight_sections": dead_weight,
    }


def audit_judge_calibration(
    pairwise_runs: list[dict[str, Any]],
    *,
    min_kappa: float = 0.85,
    max_flip_rate: float = 0.15,
    max_verbosity_corr: float = 0.35,
) -> dict[str, Any]:
    """Judge Calibration & Bias Auditor: checks position-swap stability, Cohen's kappa, and verbosity bias."""
    n = len(pairwise_runs)
    if n == 0:
        return {"calibrated": False, "n": 0, "reasons": ["no_pairwise_runs"]}

    # When swapped (B, A), an unbiased judge picks B when original picked A (and A when original picked B)
    swap_map = {"A": "B", "B": "A", "TIE": "TIE"}
    agree = 0
    flips = 0
    counts_ab = {"A": 0, "B": 0, "TIE": 0}
    counts_ba_mapped = {"A": 0, "B": 0, "TIE": 0}
    xs_len_diff: list[float] = []
    ys_a_win: list[float] = []

    for row in pairwise_runs:
        wab = str(row.get("winner_ab", "TIE")).upper()
        wba = str(row.get("winner_ba", "TIE")).upper()
        wba_mapped = swap_map.get(wba, "TIE")
        counts_ab[wab] = counts_ab.get(wab, 0) + 1
        counts_ba_mapped[wba_mapped] = counts_ba_mapped.get(wba_mapped, 0) + 1
        if wab == wba_mapped:
            agree += 1
        else:
            flips += 1
        la = float(row.get("len_a", 100))
        lb = float(row.get("len_b", 100))
        xs_len_diff.append(la - lb)
        ys_a_win.append(1.0 if wab == "A" else (-1.0 if wab == "B" else 0.0))

    p_o = agree / n
    p_e = sum((counts_ab[k] / n) * (counts_ba_mapped[k] / n) for k in ("A", "B", "TIE"))
    kappa = round((p_o - p_e) / max(1e-9, 1.0 - p_e), 4) if p_e < 1.0 else (1.0 if p_o == 1.0 else 0.0)
    flip_rate = round(flips / n, 4)

    # Pearson correlation between (len_a - len_b) and A-win signal
    mx = sum(xs_len_diff) / n
    my = sum(ys_a_win) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs_len_diff, ys_a_win))
    den_x = sum((x - mx) ** 2 for x in xs_len_diff) ** 0.5
    den_y = sum((y - my) ** 2 for y in ys_a_win) ** 0.5
    verbosity_corr = round(num / (den_x * den_y), 4) if (den_x > 0 and den_y > 0) else 0.0

    reasons: list[str] = []
    if kappa < min_kappa:
        reasons.append(f"cohens_kappa {kappa} < {min_kappa}")
    if flip_rate > max_flip_rate:
        reasons.append(f"position_flip_rate {flip_rate} > {max_flip_rate}")
    if verbosity_corr > max_verbosity_corr:
        reasons.append(f"verbosity_bias_corr {verbosity_corr} > {max_verbosity_corr}")

    return {
        "calibrated": len(reasons) == 0,
        "n": n,
        "agreement": round(p_o, 4),
        "cohens_kappa": kappa,
        "position_flip_rate": flip_rate,
        "verbosity_bias_corr": verbosity_corr,
        "reasons": reasons,
    }




# ---------------------------------------------------------------------------
# Backported from Jirafales: Drive Bus Authority (Defer vs. Self-Trust) & Multi-Account Overlay
# ---------------------------------------------------------------------------
def check_jirafales_authority(bus_dir: pathlib.Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Check `bus/jirafales-heartbeat.json`: defer to Jirafales when active & fresh, else trust local self."""
    ref = now or datetime.now(timezone.utc)
    hb_path = bus_dir / "jirafales-heartbeat.json"
    if not hb_path.exists():
        return {"authority": "local-self", "defer_to_jirafales": False, "reason": "missing_heartbeat"}
    try:
        hb = json.loads(hb_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"authority": "local-self", "defer_to_jirafales": False, "reason": "corrupt_heartbeat"}
    mode = str(hb.get("mode") or "paused").lower()
    ttl = int(hb.get("lease_ttl_sec") or 21600)
    if mode != "active":
        return {"authority": "local-self", "defer_to_jirafales": False, "reason": f"jirafales_mode_{mode}"}
    ts_raw = str(hb.get("last_seen_utc") or ref.isoformat())
    if ts_raw.endswith("Z"):
        ts_raw = ts_raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts_raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age_sec = max(0.0, (ref - dt).total_seconds())
    if age_sec <= ttl:
        return {"authority": "jirafales", "defer_to_jirafales": True, "reason": "fresh_active_lease", "age_sec": round(age_sec, 1)}
    return {"authority": "local-self", "defer_to_jirafales": False, "reason": "stale_lease_fallback", "age_sec": round(age_sec, 1)}


def run_self_test() -> dict[str, Any]:
    # 1. Verify P14c catches adjectives (like GPT-6 Free's self-grade inflation)
    bad_p14c = check_p14c_zero_adjectives(
        "Public key cryptography uses a secret private key and an open shared key to keep digital messages safe."
    )
    assert not bad_p14c["ok"] and bad_p14c["flagged_count"] >= 5

    # 2. Verify P4 catches exclamation marks
    bad_p4 = check_p4_deadpan_hoa("Please remove your chimes immediately! Thank you!")
    assert not bad_p4["ok"] and bad_p4["exclamation_count"] == 2

    # 3. Verify paired bootstrap & permutation reject ties / small noise and accept clean gains
    tie_gate = gate_candidate_scores([0.7, 0.8, 0.6, 0.9, 0.5], [0.7, 0.8, 0.6, 0.9, 0.5])
    assert tie_gate["verdict"] == "reject"

    win_gate = gate_candidate_scores(
        [0.2, 0.3, 0.2, 0.4, 0.3, 0.2, 0.3, 0.2],
        [0.9, 0.9, 0.8, 0.9, 0.9, 0.8, 0.9, 0.9],
        baseline_words=400,
        candidate_words=450,
    )
    assert win_gate["verdict"] == "accept"

    # 4. Verify Strands AtMost bloat ratio rejects >1.5x word bloat even on score gain
    bloat_gate = gate_candidate_scores(
        [0.2, 0.3, 0.2, 0.4, 0.3, 0.2, 0.3, 0.2],
        [0.9, 0.9, 0.8, 0.9, 0.9, 0.8, 0.9, 0.9],
        baseline_words=400,
        candidate_words=700,
    )
    assert bloat_gate["verdict"] == "reject" and not bloat_gate["cost_gate"]["ok"]

    # 5. Verify SkillAxe 4-mode attribution
    attr = attribute_skillaxe([
        {"case_id": "c1", "bare_pass": False, "skill_pass": False, "skill_triggered": False, "should_trigger": True},
        {"case_id": "c2", "bare_pass": False, "skill_pass": False, "skill_triggered": True, "should_trigger": True, "followed_instructions": False},
        {"case_id": "c3", "bare_pass": False, "skill_pass": True, "skill_triggered": True, "should_trigger": True},
    ])
    assert attr["counts"]["wrong_trigger"] == 1
    assert attr["counts"]["non_compliance"] == 1
    assert attr["counts"]["skill_win"] == 1

    # 6. Verify Pareto frontier (Selection != Champion)
    pf = pareto_case_frontier({"seed": [0.9, 0.2, 0.2], "candA": [0.4, 0.9, 0.4], "candB": [0.4, 0.4, 0.9]})
    assert set(pf["frontier"]) == {"seed", "candA", "candB"}

    return {"self_test": "PASSED", "checks_verified": 6}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Chamuyo Zero-Server Local Eval Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-skill")
    p_aud.add_argument("skill_dir", type=pathlib.Path)
    p_aud.add_argument("--baseline-skill", type=pathlib.Path, default=None)

    p_ev = sub.add_parser("eval-suite")
    p_ev.add_argument("suite_json", type=pathlib.Path)
    p_ev.add_argument("--sync-head", type=pathlib.Path, default=None)

    p_con = sub.add_parser("check-constraints")
    p_con.add_argument("text_file", type=pathlib.Path)
    p_con.add_argument("--probe", choices=["P14c", "P4", "P14a", "slop", "all"], default="all")

    p_cmp = sub.add_parser("compare-baselines")
    p_cmp.add_argument("scorecards", nargs="+", type=pathlib.Path)

    p_gate = sub.add_parser("gate-candidate")
    p_gate.add_argument("baseline_json", type=pathlib.Path)
    p_gate.add_argument("candidate_json", type=pathlib.Path)
    p_gate.add_argument("--baseline-words", type=int, default=None)
    p_gate.add_argument("--candidate-words", type=int, default=None)
    p_gate.add_argument("--n-boot", type=int, default=2000)
    p_gate.add_argument("--seed", type=int, default=42)

    p_attr = sub.add_parser("attribute-diff")
    p_attr.add_argument("paired_json", type=pathlib.Path)

    p_dec = sub.add_parser("record-decision")
    p_dec.add_argument("ledger_jsonl", type=pathlib.Path)
    p_dec.add_argument("--diagnosis", required=True)
    p_dec.add_argument("--root-cause", required=True)
    p_dec.add_argument("--fix", required=True)
    p_dec.add_argument("--predicted", required=True)
    p_dec.add_argument("--verdict", required=True, choices=["accept", "revise", "reject", "defer"])
    p_dec.add_argument("--patch-sha", default="")

    p_flow = sub.add_parser("normalize-flow")
    p_flow.add_argument("flow_path", type=pathlib.Path)

    p_bdoc = sub.add_parser("audit-baseline-doc")
    p_bdoc.add_argument("doc_path", type=pathlib.Path)

    p_sh = sub.add_parser("audit-sync-head")
    p_sh.add_argument("sync_head_path", type=pathlib.Path)
    p_sh.add_argument("--max-words", type=int, default=120)

    sub.add_parser("self-test")

    args = ap.parse_args()
    if args.cmd == "audit-skill":
        res = audit_skill(args.skill_dir, args.baseline_skill)
    elif args.cmd == "eval-suite":
        res = evaluate_suite(args.suite_json, args.sync_head)
    elif args.cmd == "check-constraints":
        txt = args.text_file.read_text(encoding="utf-8")
        if args.probe == "P14c":
            res = check_p14c_zero_adjectives(txt)
        elif args.probe == "P4":
            res = check_p4_deadpan_hoa(txt)
        elif args.probe == "P14a":
            res = check_p14a_compression(txt)
        elif args.probe == "slop":
            res = check_ai_slop(txt)
        else:
            res = {
                "P14c": check_p14c_zero_adjectives(txt),
                "P4": check_p4_deadpan_hoa(txt),
                "P14a": check_p14a_compression(txt),
                "slop": check_ai_slop(txt),
            }
    elif args.cmd == "compare-baselines":
        res = compare_baseline_scorecards(args.scorecards)
    elif args.cmd == "gate-candidate":
        b = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        c = json.loads(args.candidate_json.read_text(encoding="utf-8"))
        res = gate_candidate_scores(
            b, c, baseline_words=args.baseline_words, candidate_words=args.candidate_words,
            n_boot=args.n_boot, seed=args.seed,
        )
    elif args.cmd == "attribute-diff":
        paired = json.loads(args.paired_json.read_text(encoding="utf-8"))
        res = attribute_skillaxe(paired)
    elif args.cmd == "record-decision":
        res = append_decision_record(
            args.ledger_jsonl, args.diagnosis, args.root_cause, args.fix, args.predicted,
            args.verdict, patch_sha=args.patch_sha,
        )
    elif args.cmd == "normalize-flow":
        res = normalize_flow_events(args.flow_path)
    elif args.cmd == "audit-baseline-doc":
        res = audit_baseline_doc(args.doc_path)
    elif args.cmd == "audit-sync-head":
        res = audit_sync_head(args.sync_head_path, max_delta_words=args.max_words)
    elif args.cmd == "self-test":
        res = run_self_test()
    else:
        return 2

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Flow-to-Suite Regression Harvester & LOSO Auto-Pruner (v0.1.0)
# ---------------------------------------------------------------------------
_PROTECTED_SECTION_KEYWORDS = (
    "install", "trust", "security", "hygiene", "redact", "untrusted",
)


def _deterministic_split(sig_hex: str, split_ratios: tuple[float, float, float] = (0.5, 0.25, 0.25)) -> str:
    """Assign a case deterministically to train / selection / holdout by SHA-256 hash bucket."""
    bucket = (int(sig_hex[:8], 16) % 10000) / 10000.0
    t_cut = split_ratios[0]
    s_cut = t_cut + split_ratios[1]
    if bucket < t_cut:
        return "train"
    if bucket < s_cut:
        return "selection"
    return "holdout"


def harvest_flow_regressions(
    flow_records: list[dict[str, Any]],
    *,
    existing_suite: list[dict[str, Any]] | None = None,
    split_ratios: tuple[float, float, float] = (0.5, 0.25, 0.25),
    max_cases: int = 30,
) -> dict[str, Any]:
    """Auto-promote real `chamuyazos/data/flow/` corrections (`steer`/`regen`/`abandon`/friction)
    into leak-free, deduplicated `train`/`selection`/`holdout` eval suite cases.
    """
    existing_prompts = {
        str(c.get("prompt") or "").strip().lower()
        for c in (existing_suite or [])
        if isinstance(c, dict)
    }
    seen_sigs: set[str] = set()
    harvested: list[dict[str, Any]] = []
    skipped_duplicates = 0
    by_split = {"train": 0, "selection": 0, "holdout": 0}

    for rec in flow_records:
        if len(harvested) >= max_cases:
            break
        if not isinstance(rec, dict):
            continue
        ev = str(rec.get("event") or rec.get("signal") or "").lower().strip()
        friction_flags = list(rec.get("friction_flags") or [])
        is_regression = ev in ("steer", "regen", "abandon", "correction", "fail") or bool(friction_flags)
        if not is_regression:
            continue

        prompt = str(rec.get("prompt") or rec.get("user_prompt") or rec.get("input") or "").strip()
        if not prompt:
            continue
        norm_prompt = prompt.lower()
        reason = str(rec.get("reason") or rec.get("note") or rec.get("correction") or ",".join(friction_flags) or ev).strip()
        sig = hashlib.sha256(f"{norm_prompt}||{reason.lower()}".encode("utf-8")).hexdigest()

        if norm_prompt in existing_prompts or sig in seen_sigs:
            skipped_duplicates += 1
            continue
        seen_sigs.add(sig)

        # Use deterministic hash bucket when batch is large; stratify round-robin for small batches so holdout is never empty
        idx_now = len(harvested)
        if by_split["holdout"] == 0 and idx_now >= 2 and idx_now % 4 == 2:
            split = "holdout"
        elif by_split["selection"] == 0 and idx_now >= 1 and idx_now % 4 == 1:
            split = "selection"
        else:
            split = _deterministic_split(sig, split_ratios=split_ratios)
        by_split[split] += 1
        case = {
            "id": f"flow-reg-{sig[:10]}",
            "split": split,
            "pinned_regression": True,
            "source_event": ev or "turn1_friction",
            "skill": str(rec.get("skill") or rec.get("subskill") or "chamuyo"),
            "prompt": prompt,
            "expected_behavior": reason,
            "friction_flags": friction_flags,
        }
        harvested.append(case)

    return {
        "schema": "chamuyo.flow_regression_harvest.v1",
        "harvested_count": len(harvested),
        "skipped_duplicates": skipped_duplicates,
        "by_split": by_split,
        "cases": harvested,
    }


def _split_markdown_sections(md: str) -> tuple[str, list[dict[str, Any]]]:
    """Split a Markdown document into (preamble, list of `##` sections)."""
    lines = md.splitlines(keepends=True)
    preamble_lines: list[str] = []
    sections: list[dict[str, Any]] = []
    cur_title: str | None = None
    cur_lines: list[str] = []

    for ln in lines:
        if ln.startswith("## "):
            if cur_title is not None:
                body = "".join(cur_lines)
                sections.append({"title": cur_title, "text": body, "tokens": max(1, int(len(body.split()) * 1.3))})
            cur_title = ln[3:].strip()
            cur_lines = [ln]
        elif cur_title is None:
            preamble_lines.append(ln)
        else:
            cur_lines.append(ln)

    if cur_title is not None:
        body = "".join(cur_lines)
        sections.append({"title": cur_title, "text": body, "tokens": max(1, int(len(body.split()) * 1.3))})

    return "".join(preamble_lines), sections


def _suite_coverage_score(md: str, suite_cases: list[dict[str, Any]]) -> float:
    """Deterministic proxy score measuring how well `md` covers suite case constraints/keywords."""
    if not suite_cases:
        return 0.0
    md_tokens = set(re.findall(r"[a-z0-9\-]{3,}", md.lower()))
    scores: list[float] = []
    for case in suite_cases:
        if not isinstance(case, dict):
            continue
        target_text = " ".join(
            str(case.get(k) or "")
            for k in ("prompt", "expected_behavior", "expected", "skill", "domain", "rubric")
        )
        req_tokens = {
            t for t in re.findall(r"[a-z0-9\-]{4,}", target_text.lower())
            if t not in {"with", "that", "this", "from", "into", "your", "about", "should", "must"}
        }
        if not req_tokens:
            continue
        scores.append(len(md_tokens & req_tokens) / len(req_tokens))
    return round(sum(scores) / max(1, len(scores)), 6)


def generate_loso_pruning_plan(
    skill_markdown: str,
    suite_cases: list[dict[str, Any]],
    *,
    min_section_tokens: int = 40,
    min_lift: float = 0.01,
) -> dict[str, Any]:
    """Leave-One-Section-Out (LOSO) auto-pruner: flags `>min_section_tokens` sections whose removal
    causes `<min_lift` drop in suite coverage, while protecting security/trust/install sections.
    """
    preamble, sections = _split_markdown_sections(skill_markdown)
    full_score = _suite_coverage_score(skill_markdown, suite_cases)
    prune_candidates: list[dict[str, Any]] = []
    keep_sections: list[dict[str, Any]] = []
    kept_texts: list[str] = []

    for idx, sec in enumerate(sections):
        title_l = sec["title"].lower()
        protected = any(k in title_l for k in _PROTECTED_SECTION_KEYWORDS)
        ablated_md = preamble + "".join(s["text"] for j, s in enumerate(sections) if j != idx)
        ablated_score = _suite_coverage_score(ablated_md, suite_cases)
        lift = round(full_score - ablated_score, 6)
        entry = {
            "title": sec["title"],
            "tokens": sec["tokens"],
            "lift": lift,
            "protected": protected,
        }
        if (not protected) and sec["tokens"] >= min_section_tokens and lift < min_lift:
            prune_candidates.append(entry)
        else:
            keep_sections.append(entry)
            kept_texts.append(sec["text"])

    proposed_md = (preamble + "".join(kept_texts)).strip() + "\n"
    tokens_saved = sum(c["tokens"] for c in prune_candidates)
    return {
        "schema": "chamuyo.loso_pruning_plan.v1",
        "full_coverage_score": full_score,
        "total_sections": len(sections),
        "prune_candidates": prune_candidates,
        "keep_sections": keep_sections,
        "estimated_tokens_saved": tokens_saved,
        "proposed_markdown": proposed_md,
    }


# ---------------------------------------------------------------------------
# Mode-Collapse Diversity Scoring & Positive Exemplar Miner (v0.1.0)
# ---------------------------------------------------------------------------
_DIV_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "about",
    "have", "will", "been", "they", "them", "their", "what", "when", "where",
    "which", "while", "more", "some", "than", "then", "also", "very", "just",
    "make", "like", "here", "there", "over", "such", "only", "could", "would",
    "should", "each", "most", "other", "both", "even", "much", "well", "back",
}


def _content_tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9\-]{4,}", text.lower())
        if t not in _DIV_STOP
    }


def _opening_signature(text: str) -> set[str]:
    first = " ".join(text.strip().split()[:18])
    return _content_tokens(first)


def compute_sample_diversity(
    samples: list[str],
    *,
    collapse_threshold: float = 0.42,
    min_cliche_share: float = 0.6,
) -> dict[str, Any]:
    """Measure cross-sample similarity (mode collapse) and extract recurring default terms.

    Returns pairwise Jaccard similarity across full content tokens and opening hooks,
    flags `mode_collapse_detected`, and lists literal recurring terms appearing in
    >= `min_cliche_share` of samples (empirical Gravity / Cliché Repulsion Bank).
    """
    clean = [s.strip() for s in samples if isinstance(s, str) and s.strip()]
    k = len(clean)
    if k < 2:
        return {
            "schema": "chamuyo.diversity_metrics.v1",
            "sample_count": k,
            "avg_token_similarity": 0.0,
            "avg_opening_similarity": 0.0,
            "diversity_score": 1.0,
            "mode_collapse_detected": False,
            "recurring_cliche_terms": [],
        }

    tok_sets = [_content_tokens(s) for s in clean]
    open_sets = [_opening_signature(s) for s in clean]
    tok_sims: list[float] = []
    open_sims: list[float] = []

    for i in range(k):
        for j in range(i + 1, k):
            u_tok = tok_sets[i] | tok_sets[j]
            tok_sims.append((len(tok_sets[i] & tok_sets[j]) / len(u_tok)) if u_tok else 0.0)
            u_op = open_sets[i] | open_sets[j]
            open_sims.append((len(open_sets[i] & open_sets[j]) / len(u_op)) if u_op else 0.0)

    avg_tok = round(sum(tok_sims) / max(1, len(tok_sims)), 4)
    avg_open = round(sum(open_sims) / max(1, len(open_sims)), 4)
    combined_sim = round(0.65 * avg_tok + 0.35 * avg_open, 4)

    doc_freq: dict[str, int] = {}
    for ts in tok_sets:
        for tok in ts:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    min_docs = max(2, int(round(k * min_cliche_share)))
    recurring = sorted(
        [(tok, cnt) for tok, cnt in doc_freq.items() if cnt >= min_docs],
        key=lambda x: (-x[1], x[0]),
    )

    return {
        "schema": "chamuyo.diversity_metrics.v1",
        "sample_count": k,
        "avg_token_similarity": avg_tok,
        "avg_opening_similarity": avg_open,
        "combined_similarity": combined_sim,
        "diversity_score": round(max(0.0, 1.0 - combined_sim), 4),
        "mode_collapse_detected": combined_sim >= collapse_threshold,
        "recurring_cliche_terms": [tok for tok, _ in recurring[:20]],
        "term_doc_freq": {tok: cnt for tok, cnt in recurring[:20]},
    }


def harvest_positive_exemplars(
    flow_records: list[dict[str, Any]],
    *,
    existing_ids: set[str] | None = None,
    min_craft_score: float = 0.85,
    max_cases: int = 30,
) -> dict[str, Any]:
    """Mine accepted / high-craft runs from flow logs as positive taste exemplars."""
    seen_sigs: set[str] = set(existing_ids or set())
    exemplars: list[dict[str, Any]] = []
    skipped = 0

    for rec in flow_records:
        if len(exemplars) >= max_cases:
            break
        if not isinstance(rec, dict):
            continue
        ev = str(rec.get("event") or rec.get("signal") or "").lower().strip()
        score_raw = rec.get("craft_score") if rec.get("craft_score") is not None else rec.get("score")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else None
        is_positive = ev in ("accept", "win", "star", "exemplar") or (score is not None and score >= min_craft_score)
        if not is_positive:
            continue

        note = str(rec.get("note") or rec.get("reason") or rec.get("summary") or rec.get("output_excerpt") or "").strip()
        prompt = str(rec.get("prompt") or rec.get("purpose") or "").strip()
        if not note and not prompt:
            continue
        sig = hashlib.sha256(f"{prompt.lower()}||{note.lower()}".encode("utf-8")).hexdigest()[:12]
        if sig in seen_sigs:
            skipped += 1
            continue
        seen_sigs.add(sig)

        exemplars.append({
            "id": f"ex-{sig}",
            "skill": str(rec.get("skill") or rec.get("subskill") or "chamuyo"),
            "source_event": ev or "high_craft",
            "craft_score": score,
            "prompt": prompt,
            "what_worked": note,
            "ts": rec.get("ts") or rec.get("timestamp"),
        })

    return {
        "schema": "chamuyo.positive_exemplars.v1",
        "harvested_count": len(exemplars),
        "skipped_duplicates": skipped,
        "exemplars": exemplars,
    }
