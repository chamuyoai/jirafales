"""Catalog builder: inspects unified chamuyo/ core, 12 skills, inherited phases, tokens, knobs, and reuse matrix."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any

from .checks import parse_frontmatter, resolve_subskills_dir, subskill_playbook_path

PRIMITIVE_MAP = {
    "shadow-rehearse-x2": "P0",
    "gravity-scan": "P0",
    "infer-and-commit": "P1",
    "before-core-after": "P1",
    "fragment-continuity": "P1",
    "noun-swap-gate": "P1",
    "route-skill": "P0",
    "diagnose-correction": "P4",
    "replay-from-phase": "P4",
    "expand-bounded": "P2",
    "worldview-and-turn": "P2",
    "diverge-3-angles": "P2",
    "converge-pick": "P2",
    "extract-and-categorize": "P2",
    "dialect-map": "P2",
    "genre-grammar": "P2",
    "burst-keyframes": "P2",
    "panel-geometry": "P2",
    "lettering-budget": "P2",
    "spec-and-freedom-split": "P2",
    "react-micro-step": "P2",
    "prior-art-and-domino": "P3",
    "dialectic-tension": "P3",
    "premortem-scan": "P3",
    "five-policy-duel": "P3",
    "fresh-critic": "P3",
    "prune-and-tighten": "P3",
    "explain-run": "P5",
    "harvest-friction": "P5",
    "decay-stale": "P5",
    "propose-bounded-diff": "P5",
    "runtime-tier-adapt": "P0",
    "modality-retry-and-pacing": "P2",
    "post-wave-visual-qa": "P3",
    "honest-unknowns-guard": "P3",
    "accessibility-and-safe-zones": "P3",
    "holistic-ecosystem-review": "P5",
}


def est_tokens(text: str) -> int:
    return int(math.ceil(len(text) / 4))


def load_catalog(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    version = (chamuyo_root / "VERSION").read_text(encoding="utf-8").strip()

    # Shared phases
    phases: dict[str, dict[str, Any]] = {}
    for p in sorted((chamuyo_root / "shared" / "phases").glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        pid = meta.get("id", p.stem)
        phases[pid] = {
            "id": pid,
            "lineage": meta.get("lineage", ""),
            "turn_mode": meta.get("turn_mode", "silent"),
            "prevents": meta.get("prevents", ""),
            "primitive": PRIMITIVE_MAP.get(pid, "P2"),
            "words": len(body.split()),
            "tokens": est_tokens(raw),
            "body": body.strip(),
            "used_by": [],
        }

    # Shared contracts (carry full text + sha256 for Amplify DB versioning!)
    contracts = []
    for c in sorted((chamuyo_root / "shared").glob("*.md")):
        raw = c.read_text(encoding="utf-8")
        contracts.append({
            "name": c.name,
            "repo_path": f"chamuyo/shared/{c.name}",
            "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
            "tokens": est_tokens(raw),
            "words": len(raw.split()),
            "content": raw,
            "used_by": [],
        })
    contract_idx = {c["name"]: c for c in contracts}

    # Core skill (#0)
    core_md = (chamuyo_root / "SKILL.md").read_text(encoding="utf-8")
    core_matrix = json.loads((chamuyo_root / "taste-matrix.json").read_text(encoding="utf-8"))
    core = {
        "name": "chamuyo",
        "version": core_matrix.get("version", version),
        "category": "core",
        "description": "Root Chamuyo orchestrator: zero-question act-first laws, shared P0–P5 phase spine, and out-of-band telemetry contract.",
        "skill_tokens": est_tokens(core_md),
        "knobs": core_matrix.get("knobs", {}),
        "templates_count": len(list((chamuyo_root / "shared" / "rubrics").glob("*.md"))),
        "contracts_count": len(contracts),
        "phases_count": len(phases),
        "skill_md": core_md,
        "ledger": (chamuyo_root / "evolution-ledger.md").read_text(encoding="utf-8") if (chamuyo_root / "evolution-ledger.md").exists() else "",
    }

    # Subskills (stored under subskills/*/PLAYBOOK.md so installers see ONLY 1 root SKILL.md!)
    skills = []
    subskills_dir = resolve_subskills_dir(chamuyo_root)
    sub_prefix = subskills_dir.name
    for sdir in sorted(d for d in subskills_dir.iterdir() if d.is_dir()):
        entry_file = subskill_playbook_path(sdir)
        raw_md = entry_file.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw_md)
        matrix = json.loads((sdir / "taste-matrix.json").read_text(encoding="utf-8"))
        phase_ids = meta.get("phases", [])
        shared_ids = meta.get("shared_contracts", [])
        for pid in phase_ids:
            if pid in phases:
                phases[pid]["used_by"].append(sdir.name)
        for cid in shared_ids:
            if cid in contract_idx:
                contract_idx[cid]["used_by"].append(sdir.name)

        kits = []
        if (sdir / "kits").exists():
            for kf in sorted((sdir / "kits").glob("*.txt")):
                ktxt = kf.read_text(encoding="utf-8")
                kits.append({
                    "name": kf.name,
                    "repo_path": f"chamuyo/{sub_prefix}/{sdir.name}/kits/{kf.name}",
                    "sha256": hashlib.sha256(ktxt.encode("utf-8")).hexdigest()[:16],
                    "content": ktxt,
                })

        refs = []
        for sub in ("references", "library", "scripts"):
            sd = sdir / sub
            if sd.exists():
                for rf in sorted(sd.rglob("*")):
                    if rf.is_file():
                        rtxt = rf.read_text(encoding="utf-8", errors="replace")
                        rel_p = str(rf.relative_to(sdir))
                        refs.append({
                            "path": rel_p,
                            "repo_path": f"chamuyo/{sub_prefix}/{sdir.name}/{rel_p}",
                            "kind": "script" if sub == "scripts" else "reference",
                            "sha256": hashlib.sha256(rtxt.encode("utf-8")).hexdigest()[:16],
                            "tokens": est_tokens(rtxt),
                            "content": rtxt,
                        })

        suite_path = sdir / "evals" / "suite.json"
        eval_cases = []
        if suite_path.exists():
            eval_cases = json.loads(suite_path.read_text(encoding="utf-8")).get("cases", [])

        rubric_path = chamuyo_root / "shared" / "rubrics" / f"{sdir.name}.md"
        rubric_md = rubric_path.read_text(encoding="utf-8") if rubric_path.exists() else ""

        # Knob traceability (real prose check!)
        knob_trace = [
            {
                "key": k,
                "value": v,
                "referenced": k in raw_md,
            }
            for k, v in matrix.get("knobs", {}).items()
        ]

        skill_tok = est_tokens(raw_md)
        phase_tok = sum(phases[pid]["tokens"] for pid in phase_ids if pid in phases)
        kit_tok = sum(est_tokens(k["content"]) for k in kits)

        skills.append({
            "name": sdir.name,
            "version": matrix.get("version", version),
            "category": meta.get("category", matrix.get("category", "creative")),
            "visibility": meta.get("visibility", matrix.get("visibility", "non-oss")),
            "status": meta.get("status", "active"),
            "description": meta.get("description", ""),
            "phases": phase_ids,
            "primitives": sorted({PRIMITIVE_MAP.get(pid, "P2") for pid in phase_ids}),
            "shared_contracts": shared_ids,
            "knobs": matrix.get("knobs", {}),
            "knob_trace": knob_trace,
            "dead_knobs": sum(1 for kt in knob_trace if not kt["referenced"]),
            "tokens": {
                "skill": skill_tok,
                "phases": phase_tok,
                "kits": kit_tok,
                "total": skill_tok + phase_tok + kit_tok,
            },
            "eval_cases": eval_cases,
            "kits": kits,
            "refs": refs,
            "skill_md": raw_md,
            "rubric_md": rubric_md,
            "ledger": (sdir / "evolution-ledger.md").read_text(encoding="utf-8") if (sdir / "evolution-ledger.md").exists() else "",
        })

    vis_counts = {
        "oss": sum(1 for s in skills if s.get("visibility") == "oss"),
        "non-oss": sum(1 for s in skills if s.get("visibility") != "oss"),
    }
    return {
        "schema": "chamuyador.catalog.v1",
        "version": version,
        "visibility_counts": vis_counts,
        "core": core,
        "skills": skills,
        "phases": list(phases.values()),
        "contracts": contracts,
    }
