"""Layer isolation firewall, lint, format guard, dead-knob traceability, and self-contained pack compiler."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import zipfile
from typing import Any

BANNED_LAYER_TOKENS = (
    "strands",
    "gepa",
    "optimizer",
    "harness",
    "chamuyador",
    "bedrock",
    "amplify",
    "helium",
)
BANNED_LAYER_RE = re.compile(r"\b(" + "|".join(BANNED_LAYER_TOKENS) + r")\b", re.IGNORECASE)
ALLOWED_EXTS = {".md", ".json", ".txt", ".jsonl", ".py", ".yaml", ".yml"}
BANNED_QUESTION_RE = re.compile(
    r"(before i start.{0,40}question|please answer .{0,25}question|could you clarify|tell me first before)",
    re.IGNORECASE,
)
MAX_PHASE_WORDS = 200
MAX_SHARED_CONTRACT_WORDS = 900
HARD_CAP_PHRASE_RE = re.compile(
    r"\b(never exceed|strictly under|hard cap|strictly `<=|strictly A–Z|only for tiny|at most `?\d+)\b",
    re.IGNORECASE,
)
SHELF_LIFE_TAG_RE = re.compile(r"\b(timeless|default|expiring-crutch)\b", re.IGNORECASE)
SECRET_RE = re.compile(
    r"(AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
DRIVE_ID_RE = re.compile(r"\b1[A-Za-z0-9_\-]{28,}\b")


def resolve_subskills_dir(chamuyo_root: pathlib.Path) -> pathlib.Path:
    """Return canonical `subskills/` directory (falling back to legacy `skills/` if present)."""
    sub = chamuyo_root / "subskills"
    return sub if sub.exists() else chamuyo_root / "skills"


def subskill_playbook_path(sdir: pathlib.Path) -> pathlib.Path:
    """Return canonical `PLAYBOOK.md` inside a subskill folder (fallback `SKILL.md`)."""
    pb = sdir / "PLAYBOOK.md"
    return pb if pb.exists() else sdir / "SKILL.md"


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, Any] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            try:
                meta[k] = json.loads(v)
                continue
            except json.JSONDecodeError:
                pass
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1]
        elif v.startswith("'") and v.endswith("'"):
            v = v[1:-1]
        meta[k] = v
    return meta, body


def check_layers(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    scanned = 0
    for p in sorted(chamuyo_root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or "__pycache__" in p.parts:
            continue
        scanned += 1
        rel = str(p.relative_to(chamuyo_root))
        if p.name not in ("VERSION", "LICENSE") and p.suffix.lower() not in ALLOWED_EXTS:
            findings.append({"code": "TIER1_GOOGLE_DOC_FORMAT_DEFECT", "file": rel, "detail": f"Disallowed extension: {p.suffix}"})
            continue
        if p.name.startswith("DEFECT_GDOC_") or p.name.endswith(".md.docx"):
            findings.append({"code": "TIER1_GOOGLE_DOC_FORMAT_DEFECT", "file": rel, "detail": "Legacy proprietary doc artifact"})
            continue
        if p.name == "SKILL.md" and p.parent != chamuyo_root:
            findings.append({"code": "NESTED_SKILL_MD_BLOCK", "file": rel, "detail": "Only root chamuyo/SKILL.md is allowed; name subskills PLAYBOOK.md to prevent multi-skill install warnings."})
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in BANNED_LAYER_RE.finditer(text):
            findings.append({"code": "LAYER_LEAK", "file": rel, "detail": f"Forbidden token '{m.group(0)}'"})
        if SECRET_RE.search(text):
            findings.append({"code": "SECRET_LEAK", "file": rel, "detail": "Potential credential detected"})
        if DRIVE_ID_RE.search(text):
            findings.append({"code": "HARDCODED_DRIVE_ID", "file": rel, "detail": "Hardcoded Drive ID detected"})
    return {"ok": len(findings) == 0, "scanned_files": scanned, "findings": findings}


def audit_restrictions(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    """Non-blocking advisory scan separating rigid cap phrasing from shelf-life-aware defaults."""
    untagged_caps: list[dict[str, Any]] = []
    shelf_life_refs = 0
    for md in sorted(chamuyo_root.rglob("*.md")):
        if "evals" in md.parts or "_meta" in md.parts:
            continue
        rel = str(md.relative_to(chamuyo_root))
        for idx, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if SHELF_LIFE_TAG_RE.search(line):
                shelf_life_refs += 1
            if HARD_CAP_PHRASE_RE.search(line) and not SHELF_LIFE_TAG_RE.search(line):
                # Skip explicit anti-pattern warnings discussing words to avoid
                if "Before writing" in line or "anti-pattern" in line.lower():
                    continue
                untagged_caps.append({"file": rel, "line": idx, "excerpt": line.strip()[:120]})
    return {
        "advisory_only": True,
        "untagged_hard_cap_count": len(untagged_caps),
        "shelf_life_mentions": shelf_life_refs,
        "freedom_contract_present": (chamuyo_root / "shared" / "evolving-model-freedom.md").exists(),
        "freedom_phase_present": (chamuyo_root / "shared" / "phases" / "freedom-and-shortcomings-check.md").exists(),
        "untagged_hard_caps": untagged_caps,
    }


def lint_chamuyo(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    core_version = (chamuyo_root / "VERSION").read_text(encoding="utf-8").strip() if (chamuyo_root / "VERSION").exists() else ""

    # 1. Layer check
    layer = check_layers(chamuyo_root)
    for f in layer["findings"]:
        findings.append({"severity": "tier1", **f})

    # 2. Phases word budget & frontmatter
    phase_dir = chamuyo_root / "shared" / "phases"
    known_phases: set[str] = set()
    for p in sorted(phase_dir.glob("*.md")):
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8"))
        pid = meta.get("id", p.stem)
        known_phases.add(pid)
        wc = len(body.split())
        if wc > MAX_PHASE_WORDS:
            findings.append({"severity": "warn", "code": "PHASE_OVER_BUDGET", "file": str(p.relative_to(chamuyo_root)), "detail": f"{wc} words > {MAX_PHASE_WORDS}"})
        if meta.get("turn_mode") != "silent":
            findings.append({"severity": "warn", "code": "PHASE_NOT_SILENT", "file": str(p.relative_to(chamuyo_root)), "detail": f"turn_mode={meta.get('turn_mode')}"})
        for m in BANNED_QUESTION_RE.finditer(body):
            # Ignore negated instructions
            ctx = body[max(0, m.start() - 25) : m.start()].lower()
            if not any(neg in ctx for neg in ("never", "zero", "no ", "avoid")):
                findings.append({"severity": "tier1", "code": "TURN1_QUESTION_GATE", "file": str(p.relative_to(chamuyo_root)), "detail": m.group(0)})

    # 3. Shared contract word budget
    for c in sorted((chamuyo_root / "shared").glob("*.md")):
        wc = len(c.read_text(encoding="utf-8").split())
        if wc > MAX_SHARED_CONTRACT_WORDS:
            findings.append({"severity": "warn", "code": "CONTRACT_BLOATED", "file": str(c.relative_to(chamuyo_root)), "detail": f"{wc} words > {MAX_SHARED_CONTRACT_WORDS}"})

    # 4. Skills version sync, dead knobs, rubric cards, boilerplate uniqueness
    seen_ledgers: dict[str, str] = {}
    skills_dir = resolve_subskills_dir(chamuyo_root)
    skill_count = 0
    dead_knobs_total = 0
    visibility_counts = {"oss": 0, "non-oss": 0}
    for sdir in sorted(d for d in skills_dir.iterdir() if d.is_dir()):
        skill_count += 1
        rel_dir = str(sdir.relative_to(chamuyo_root))
        smd = subskill_playbook_path(sdir)
        tjson = sdir / "taste-matrix.json"
        if not smd.exists() or not tjson.exists():
            findings.append({"severity": "tier1", "code": "MISSING_SKILL_CORE", "file": rel_dir, "detail": "PLAYBOOK.md/SKILL.md or taste-matrix.json missing"})
            continue
        meta, body = parse_frontmatter(smd.read_text(encoding="utf-8"))
        matrix = json.loads(tjson.read_text(encoding="utf-8"))
        full_md = smd.read_text(encoding="utf-8")
        vis_md = str(meta.get("visibility", "")).strip()
        vis_tm = str(matrix.get("visibility", "")).strip()
        if vis_md not in ("oss", "non-oss") or vis_md != vis_tm:
            findings.append({
                "severity": "tier1",
                "code": "VISIBILITY_MISMATCH",
                "file": rel_dir,
                "detail": f"PLAYBOOK visibility={vis_md!r} vs taste-matrix visibility={vis_tm!r}",
            })
        else:
            visibility_counts[vis_md] += 1
        if str(meta.get("version", "")) != str(matrix.get("version", "")) or str(meta.get("version", "")) != core_version:
            findings.append({
                "severity": "warn",
                "code": "VERSION_SKEW",
                "file": rel_dir,
                "detail": f"SKILL={meta.get('version')} taste-matrix={matrix.get('version')} VERSION={core_version}",
            })
        for pid in meta.get("phases", []):
            if pid not in known_phases:
                findings.append({"severity": "tier1", "code": "UNKNOWN_PHASE", "file": rel_dir, "detail": f"Phase '{pid}' not found"})
        for knob in matrix.get("knobs", {}):
            if knob not in full_md:
                dead_knobs_total += 1
                findings.append({"severity": "warn", "code": "DEAD_KNOB", "file": f"{rel_dir}/taste-matrix.json", "detail": f"Knob '{knob}' not referenced in SKILL.md"})
        if not (chamuyo_root / "shared" / "rubrics" / f"{sdir.name}.md").exists():
            findings.append({"severity": "warn", "code": "MISSING_RUBRIC", "file": rel_dir, "detail": "Missing shared rubric card"})
        # Check duplicate ledger boilerplate
        ledger = sdir / "evolution-ledger.md"
        if ledger.exists():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if len(stripped) > 45 and not stripped.startswith("#"):
                    if stripped in seen_ledgers:
                        findings.append({"severity": "warn", "code": "CROSS_SKILL_BOILERPLATE_DUP", "file": f"{rel_dir}/evolution-ledger.md", "detail": f"Duplicates {seen_ledgers[stripped]}"})
                    else:
                        seen_ledgers[stripped] = sdir.name
        # Ensure zero duplicated shared phase files inside skill dir
        ref_phases = sdir / "references" / "phases"
        if ref_phases.exists():
            for rp in ref_phases.glob("*.md"):
                if rp.stem in known_phases:
                    findings.append({"severity": "warn", "code": "DUPLICATED_SHARED_PHASE", "file": str(rp.relative_to(chamuyo_root)), "detail": "Duplicates shared/phases/"})

    tier1 = sum(1 for f in findings if f["severity"] == "tier1")
    warns = sum(1 for f in findings if f["severity"] == "warn")
    contract_audit = audit_phase_contracts_and_variants(chamuyo_root, known_phases)
    findings.extend(contract_audit["tier1_findings"])
    tier1 = sum(1 for f in findings if f["severity"] == "tier1")
    return {
        "ok": tier1 == 0,
        "version": core_version,
        "skills_checked": skill_count,
        "visibility_counts": visibility_counts,
        "phases_checked": len(known_phases),
        "dead_knobs": dead_knobs_total,
        "tier1_count": tier1,
        "warn_count": warns,
        "restriction_audit": audit_restrictions(chamuyo_root),
        "phase_contract_audit": contract_audit,
        "findings": findings,
    }


def audit_phase_contracts_and_variants(
    chamuyo_root: pathlib.Path,
    known_phases: set[str] | None = None,
) -> dict[str, Any]:
    """Audit phase typed contracts (`requires`/`emits`/`shelf_life`) and variant conflicts (`base_phase`/`when`/`mode`)."""
    phases_dir = chamuyo_root / "shared" / "phases"
    if known_phases is None:
        known_phases = {p.stem for p in phases_dir.glob("*.md")} if phases_dir.exists() else set()

    typed_phases = 0
    advisory_gaps: list[dict[str, str]] = []
    tier1_findings: list[dict[str, str]] = []
    valid_modes = {"replace", "append", "tighten"}
    valid_shelf = {"timeless", "default", "expiring-crutch"}

    if phases_dir.exists():
        for pf in sorted(phases_dir.glob("*.md")):
            meta, _ = parse_frontmatter(pf.read_text(encoding="utf-8"))
            has_contract = any(k in meta for k in ("requires", "emits", "capabilities", "shelf_life"))
            if has_contract:
                typed_phases += 1
            if "shelf_life" in meta and str(meta["shelf_life"]) not in valid_shelf:
                tier1_findings.append({
                    "severity": "tier1",
                    "code": "INVALID_SHELF_LIFE",
                    "file": str(pf.relative_to(chamuyo_root)),
                    "detail": f"Invalid shelf_life={meta['shelf_life']!r}; expected {sorted(valid_shelf)}",
                })

    variants_dir = phases_dir / "variants"
    seen_predicates: dict[tuple[str, str], str] = {}
    variants_checked = 0
    if variants_dir.exists():
        for vf in sorted(variants_dir.glob("*.md")):
            variants_checked += 1
            rel = str(vf.relative_to(chamuyo_root))
            meta, _ = parse_frontmatter(vf.read_text(encoding="utf-8"))
            base = str(meta.get("base_phase", "")).strip()
            when = str(meta.get("when", "")).strip().lower()
            mode = str(meta.get("mode", "")).strip().lower()
            if base and base not in known_phases and base != "runtime-tier-adapt":
                # Allow base prefix match (e.g. creative-drive-rotation)
                if base not in known_phases:
                    tier1_findings.append({
                        "severity": "tier1",
                        "code": "ORPHAN_PHASE_VARIANT",
                        "file": rel,
                        "detail": f"Variant references unknown base_phase={base!r}",
                    })
            if mode and mode not in valid_modes:
                tier1_findings.append({
                    "severity": "tier1",
                    "code": "INVALID_VARIANT_MODE",
                    "file": rel,
                    "detail": f"Invalid variant mode={mode!r}; expected {sorted(valid_modes)}",
                })
            elif not mode:
                advisory_gaps.append({
                    "code": "VARIANT_MODE_UNDECLARED",
                    "file": rel,
                    "detail": "Add explicit `mode: replace | append | tighten` for deterministic host compilation.",
                })
            if base and when:
                key = (base, when)
                if key in seen_predicates:
                    tier1_findings.append({
                        "severity": "tier1",
                        "code": "CONFLICTING_VARIANT_PREDICATE",
                        "file": rel,
                        "detail": f"Duplicate (base_phase={base!r}, when={when!r}) conflicts with {seen_predicates[key]}",
                    })
                else:
                    seen_predicates[key] = rel

    return {
        "ok": len(tier1_findings) == 0,
        "phases_total": len(known_phases),
        "typed_contract_phases": typed_phases,
        "variants_checked": variants_checked,
        "conflict_count": len(tier1_findings),
        "advisory_upgrade_count": len(advisory_gaps),
        "tier1_findings": tier1_findings,
        "advisory_gaps": advisory_gaps[:20],
    }


def pack_skills(chamuyo_root: pathlib.Path, out_dir: pathlib.Path, make_zip: bool = True) -> dict[str, Any]:
    """Compile self-contained Agent Skills packages with ZERO `../` path references."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skills_out = out_dir / "skills"
    skills_out.mkdir(parents=True, exist_ok=True)

    manifest_skills = []
    sub_dir = resolve_subskills_dir(chamuyo_root)
    for sdir in sorted(d for d in sub_dir.iterdir() if d.is_dir()):
        name = sdir.name
        dest = skills_out / name
        (dest / "references" / "phases").mkdir(parents=True, exist_ok=True)
        (dest / "references" / "contracts").mkdir(parents=True, exist_ok=True)

        entry_file = subskill_playbook_path(sdir)
        raw_md = entry_file.read_text(encoding="utf-8")
        meta, _ = parse_frontmatter(raw_md)
        # Rewrite relative shared paths to self-contained references/
        packed_md = raw_md.replace("../../shared/rubrics/" + name + ".md", "references/rubric.md")
        packed_md = packed_md.replace("../../shared/", "references/contracts/")
        assert "../" not in packed_md, f"Unresolved relative parent ref in {name}"
        (dest / "SKILL.md").write_text(packed_md, encoding="utf-8")

        for pid in meta.get("phases", []):
            src_p = chamuyo_root / "shared" / "phases" / f"{pid}.md"
            if src_p.exists():
                shutil.copy2(src_p, dest / "references" / "phases" / f"{pid}.md")
        for cid in meta.get("shared_contracts", []):
            src_c = chamuyo_root / "shared" / cid
            if src_c.exists():
                shutil.copy2(src_c, dest / "references" / "contracts" / cid)
        rubric_src = chamuyo_root / "shared" / "rubrics" / f"{name}.md"
        if rubric_src.exists():
            shutil.copy2(rubric_src, dest / "references" / "rubric.md")
        for extra in ("taste-matrix.json", "evolution-ledger.md"):
            if (sdir / extra).exists():
                shutil.copy2(sdir / extra, dest / extra)
        for sub in ("kits", "scripts", "references", "library"):
            sp = sdir / sub
            if sp.exists() and sp.is_dir():
                for f in sp.rglob("*"):
                    if f.is_file():
                        rel = f.relative_to(sdir)
                        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dest / rel)

        sha = hashlib.sha256()
        for f in sorted(dest.rglob("*")):
            if f.is_file():
                sha.update(str(f.relative_to(dest)).encode())
                sha.update(f.read_bytes())
        zip_path = None
        if make_zip:
            zp = out_dir / f"{name}.skill"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(dest.rglob("*")):
                    if f.is_file():
                        zf.write(f, f"{name}/{f.relative_to(dest)}")
            zip_path = str(zp.name)
        manifest_skills.append({"name": name, "sha256": sha.hexdigest()[:16], "zip": zip_path})

    manifest = {
        "schema": "chamuyo.pack_manifest.v1",
        "version": (chamuyo_root / "VERSION").read_text(encoding="utf-8").strip(),
        "skills": manifest_skills,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
