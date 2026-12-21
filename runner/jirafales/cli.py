"""Jirafales v2.4 CLI — Lean, Headless Skill Evaluation, Macro-Evolution, Live Gemini & Drive Bus Runner."""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
from typing import Any

from . import ai_studio_runtime as ais
from . import catalog as cat_mod
from . import checks as chk_mod
from . import drift_watch as dw
from . import drive_bus as dbus
from . import ecosystem_review as eco
from . import gemini_live as glive
from . import gepa_asi as gas
from . import local_eval as le
from . import macro_evolver as me
from . import memory_decay as mdec
from . import openevolve as oe
from . import ratchet as rat
from . import real_evaluator as reval
from . import routing_lab as rlab
from . import stats_gate as sg
from . import strands_eval_suite as ses
from . import validation_lab as vlab

DEFAULT_SUITE = pathlib.Path(__file__).resolve().parent / "chamuyo_eval_suite.json"


def _print_json(data: Any) -> int:
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return 0


def _load_json_or_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _maybe_emit_bus_proposal(
    *,
    bus_dir: pathlib.Path | None,
    target_relpath: str,
    base_md: str,
    result: dict[str, Any],
    operator: str,
) -> dict[str, Any] | None:
    if not bus_dir:
        return None
    dbus.write_heartbeat(bus_dir, mode="active", version="jirafales-0.1.0")
    champion_md = str(result.get("champion_md") or "")
    accepted = int(result.get("accepted_count") or 0)
    if not champion_md or champion_md == base_md or accepted <= 0:
        return {"emitted": False, "reason": "no_accepted_improvement"}
    delta = round(float(result.get("champion_score", 0.0)) - float(result.get("seed_score", 0.0)), 4)
    prop = dbus.emit_proposal(
        bus_dir,
        target_relpath=target_relpath,
        base_text=base_md,
        proposed_text=champion_md,
        contract={
            "hypothesis": f"{operator} macro-evolution improves composite score by {delta:+.4f}",
            "diff_target": target_relpath,
            "expected_delta": f"{delta:+.4f}",
            "rollback_trigger": f"composite_score < {float(result.get('seed_score', 0.0)):.4f}",
        },
        operator=operator,
        metrics={
            "seed_score": result.get("seed_score"),
            "champion_score": result.get("champion_score"),
            "accepted_count": accepted,
        },
    )
    return {"emitted": True, "proposal_id": prop["proposal_id"], "path": prop["path"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jirafales",
        description="Jirafales v2.4: headless skill evaluator, macro-evolver, live Gemini adapter, Drive bus & AI Studio runner.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # Core evaluation, release canary & diagnostics
    sub.add_parser("self-test", help="Run zero-server deterministic self-tests.")

    p_suite = sub.add_parser("eval-suite", help="Run 3-split routing & boundary suite (train/selection/holdout).")
    p_suite.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_suite.add_argument("--sync-head", type=pathlib.Path, default=None)

    p_real = sub.add_parser("eval-real", help="Run 5-axis real artifact, routing, WCAG, domain craft, clause-blame & steer eval.")
    p_real.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_real.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_real.add_argument("--artifacts-json", type=pathlib.Path, default=None)
    p_real.add_argument("--steers-json", type=pathlib.Path, default=None)
    p_real.add_argument("--taste-matrix", type=pathlib.Path, default=None)

    p_can = sub.add_parser("canary-check", help="Single binary go/no-go release gate (5-axis, holdout, word budget, layers, Drive bus).")
    p_can.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_can.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_can.add_argument("--min-composite", type=float, default=0.70)
    p_can.add_argument("--min-holdout", type=float, default=0.85)
    p_can.add_argument("--max-words", type=int, default=1600)
    p_can.add_argument("--bus-dir", type=pathlib.Path, default=None)
    p_can.add_argument("--chamuyo-root", type=pathlib.Path, default=None)

    p_fuzz = sub.add_parser("fuzz-suite", help="Detect ceiling saturation and generate harder adversarial boundary cases.")
    p_fuzz.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)

    p_loso = sub.add_parser("ablate-loso", help="Run Leave-One-Section-Out ablation to measure marginal lift per 100 tokens.")
    p_loso.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_loso.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)

    p_judge = sub.add_parser("audit-judge", help="Audit pairwise judge runs for Cohen's kappa, position-swap flips, and verbosity bias.")
    p_judge.add_argument("--pairwise-json", type=pathlib.Path, required=True)

    # Ecosystem, catalog, lint, GEPA, MAP-Elites, ratchet, stats-gate, memory & drift
    for name, hlp in [
        ("lint-chamuyo", "Run layer isolation firewall, format guard, and dead-knob lint across chamuyo/."),
        ("catalog", "Build full skill/phase/token inventory catalog for chamuyo/."),
        ("validate-eval", "Meta-evaluate the evaluator itself across v1-lenient to v4-adversarial profiles."),
        ("ecosystem-review", "Run holistic cross-skill ecosystem review across all subskills."),
        ("routing-lab", "Run progressive-disclosure routing & trigger collision lab."),
    ]:
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--chamuyo-root", type=pathlib.Path, required=True)

    p_mem = sub.add_parser("decay-memory", help="Run half-life TTL decay and contradiction eviction on memory JSON/JSONL.")
    p_mem.add_argument("--memory-path", type=pathlib.Path, required=True)
    p_mem.add_argument("--eviction-threshold", type=float, default=0.15)
    p_mem.add_argument("--contradiction-limit", type=int, default=2)

    p_dw = sub.add_parser("drift-watch", help="Detect model-shift capability absorption from A0/A1 canary history.")
    p_dw.add_argument("--canary-json", type=pathlib.Path, required=True)
    p_dw.add_argument("--retire-delta", type=float, default=0.03)
    p_dw.add_argument("--min-obs", type=int, default=2)

    p_opp = sub.add_parser("scan-opportunities", help="GEPA ActionableSideInfo opportunity scanner.")
    p_opp.add_argument("--payload-json", type=pathlib.Path, required=True)

    p_me = sub.add_parser("map-elites", help="Build 3x3 Brevity x Rigor MAP-Elites grid across skill candidates.")
    p_me.add_argument("--payload-json", type=pathlib.Path, required=True)

    p_rat = sub.add_parser("ratchet-eval", help="Run monotonic ratchet & negative-memory storyboard benchmark.")
    p_rat.add_argument("--extra-cycle", action="store_true")

    p_sg = sub.add_parser("stats-gate", help="Run 7-condition statistical promotion gate (BH-FDR, bootstrap CI, permutation).")
    p_sg.add_argument("--payload-json", type=pathlib.Path, required=True)

    # Macro-evolution & harness optimization
    p_evo = sub.add_parser("evolve-macro", help="Run multi-generation 3-island macro-evolution with SkillHone ledger.")
    p_evo.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_evo.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_evo.add_argument("--ledger", type=pathlib.Path, default=pathlib.Path("jirafales-ledger.jsonl"))
    p_evo.add_argument("--generations", type=int, default=3)
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--emit-bus", type=pathlib.Path, default=None)
    p_evo.add_argument("--target-relpath", default="SKILL.md")

    p_eflow = sub.add_parser("evolve-from-flow", help="Ingest chamuyazos flow logs and run trace-conditioned macro-evolution.")
    p_eflow.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_eflow.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_eflow.add_argument("--ledger", type=pathlib.Path, default=pathlib.Path("jirafales-ledger.jsonl"))
    p_eflow.add_argument("--emit-bus", type=pathlib.Path, default=None)
    p_eflow.add_argument("--target-relpath", default="SKILL.md")
    p_eflow.add_argument("flow_paths", nargs="+", type=pathlib.Path)

    p_mh = sub.add_parser("meta-harness", help="Optimize whole-harness configuration (packing, top-k, cascade, disclosure).")
    p_mh.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_mh.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)

    p_evo_disc = sub.add_parser("discover-skills", help="EvoSkill: cluster unserved traces into new candidate subskills.")
    p_evo_disc.add_argument("--traces-json", type=pathlib.Path, required=True)
    p_evo_disc.add_argument("--min-cluster", type=int, default=3)

    p_prune = sub.add_parser("prune-crutches", help="Auto-generate deletion patches for absorbed A0-vs-A1 crutches.")
    p_prune.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_prune.add_argument("--canary-json", type=pathlib.Path, required=True)

    p_flow = sub.add_parser("ingest-flow", help="Ingest and deduplicate chamuyazos/data/flow/*.jsonl traces.")
    p_flow.add_argument("flow_paths", nargs="+", type=pathlib.Path)

    # Live Gemini API actions (zero-dependency, uses GEMINI_API_KEY)
    p_lab = sub.add_parser("live-ab", help="Run live Gemini A0 vs. A1 rollout + optional Turn-2 steer.")
    p_lab.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_lab.add_argument("--prompt", required=True)
    p_lab.add_argument("--steer-prompt", default=None)
    p_lab.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)
    p_lab.add_argument("--probe-kind", default="general")

    p_lj = sub.add_parser("live-judge", help="Run position-swapped pairwise Gemini LLM-as-Judge on two outputs.")
    p_lj.add_argument("--prompt", required=True)
    p_lj.add_argument("--candidate-a", type=pathlib.Path, required=True)
    p_lj.add_argument("--candidate-b", type=pathlib.Path, required=True)
    p_lj.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)

    p_ld = sub.add_parser("live-diff", help="Run cross-tier Gemini A0/A1 behavioral diff and emit drift canaries.")
    p_ld.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_ld.add_argument("--prompt", required=True)
    p_ld.add_argument("--models", nargs="+", default=[glive.DEFAULT_FLASH_MODEL, glive.DEFAULT_PRO_MODEL])
    p_ld.add_argument("--probe-kind", default="general")

    p_lm = sub.add_parser("live-mutate", help="Synthesize a live Gemini semantic mutation from failure traces and gate offline.")
    p_lm.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_lm.add_argument("--traces-json", type=pathlib.Path, required=True)
    p_lm.add_argument("--model", default=glive.DEFAULT_PRO_MODEL)
    p_lm.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)

    p_le = sub.add_parser("live-evolve", help="Closed-loop live cycle: mutate -> live A/B -> pairwise judge -> offline gate -> Drive bus.")
    p_le.add_argument("--skill-md", type=pathlib.Path, required=True)
    p_le.add_argument("--traces-json", type=pathlib.Path, required=True)
    p_le.add_argument("--eval-prompt", required=True)
    p_le.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)
    p_le.add_argument("--proposer-model", default=glive.DEFAULT_PRO_MODEL)
    p_le.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_le.add_argument("--emit-bus", type=pathlib.Path, default=None)

    p_lmm = sub.add_parser("live-multimodal", help="Verify an image or audio artifact via Gemini Vision/Audio.")
    p_lmm.add_argument("--prompt", required=True)
    p_lmm.add_argument("--artifact-file", type=pathlib.Path, required=True)
    p_lmm.add_argument("--mime-type", default="image/png")
    p_lmm.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)

    # Drive Bus & AI Studio
    p_hb = sub.add_parser("bus-heartbeat", help="Write Jirafales Drive bus heartbeat lease.")
    p_hb.add_argument("--bus-dir", type=pathlib.Path, required=True)
    p_hb.add_argument("--mode", choices=("active", "paused"), default="active")
    p_hb.add_argument("--ttl-sec", type=int, default=21600)

    p_bc = sub.add_parser("bus-check", help="Check Drive bus authority (defer to Jirafales vs. trust local self).")
    p_bc.add_argument("--bus-dir", type=pathlib.Path, required=True)

    p_bcon = sub.add_parser("bus-consume", help="Consume Drive bus inbox proposals through the 5-axis local evaluator gate.")
    p_bcon.add_argument("--bus-dir", type=pathlib.Path, required=True)
    p_bcon.add_argument("--target-root", type=pathlib.Path, required=True)
    p_bcon.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_bcon.add_argument("--min-score", type=float, default=0.5)

    p_ais = sub.add_parser("ai-studio-handle", help="Run a stateless AI Studio action (backup_history=False).")
    p_ais.add_argument("--action", required=True)
    p_ais.add_argument("--payload-json", type=pathlib.Path, default=None)

    p_va = sub.add_parser("verify-artifact", help="Run deterministic Python/JSON/placeholder/Markdown/bass-tab verifiers.")
    p_va.add_argument("artifact_file", type=pathlib.Path)
    p_va.add_argument("--kind", default="auto", choices=["auto", "python", "json", "bass_tab"])

    p_hf = sub.add_parser("harvest-flow", help="Promote real flow regressions into leak-free train/selection/holdout cases.")
    p_hf.add_argument("flow_json", type=pathlib.Path)
    p_hf.add_argument("--max-cases", type=int, default=30)

    p_lp = sub.add_parser("loso-prune", help="Run LOSO auto-pruner to flag >40-token zero-lift sections.")
    p_lp.add_argument("skill_md", type=pathlib.Path)
    p_lp.add_argument("--suite", type=pathlib.Path, default=DEFAULT_SUITE)
    p_lp.add_argument("--min-tokens", type=int, default=40)

    p_dbs = sub.add_parser("drive-bus-sync", help="Sync Jirafales heartbeat directly to Drive via REST API v3.")
    p_dbs.add_argument("--status", default="active")
    p_dbs.add_argument("--lease-hours", type=int, default=24)

    p_lbe = sub.add_parser("live-batch-evolve", help="Batch live Gemini evolution gated by stats_gate 7-gate.")
    p_lbe.add_argument("skill_md", type=pathlib.Path)
    p_lbe.add_argument("prompts_json", type=pathlib.Path)
    p_lbe.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)
    p_lbe.add_argument("--emit-bus", type=pathlib.Path, default=None)

    p_lup = sub.add_parser("live-upgrade-prune", help="Automated model-upgrade pruner (live-diff -> drift-watch -> prune-crutches).")
    p_lup.add_argument("skill_md", type=pathlib.Path)
    p_lup.add_argument("prompts_json", type=pathlib.Path)
    p_lup.add_argument("--model-a", default=glive.DEFAULT_FLASH_MODEL)
    p_lup.add_argument("--model-b", default=glive.DEFAULT_PRO_MODEL)
    p_lup.add_argument("--emit-bus", type=pathlib.Path, default=None)

    p_lrf = sub.add_parser("live-replay-friction", help="Replay real Turn-1 friction traces live against the current skill.")
    p_lrf.add_argument("skill_md", type=pathlib.Path)
    p_lrf.add_argument("flow_json", type=pathlib.Path)
    p_lrf.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)
    p_lrf.add_argument("--max-cases", type=int, default=5)

    p_ldiv = sub.add_parser("live-diversity", help="Sample K outputs to detect mode collapse and recurring cliché terms.")
    p_ldiv.add_argument("prompt")
    p_ldiv.add_argument("--skill-md", type=pathlib.Path, default=None)
    p_ldiv.add_argument("--k", type=int, default=4)
    p_ldiv.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)

    p_lj2 = sub.add_parser("live-judge-2axis", help="Position-swapped 2-axis Pareto judge (Craft vs Originality).")
    p_lj2.add_argument("prompt")
    p_lj2.add_argument("candidate_a", type=pathlib.Path)
    p_lj2.add_argument("candidate_b", type=pathlib.Path)
    p_lj2.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)

    p_lbb = sub.add_parser("live-burned-bridge", help="Run Burned-Bridge distillation to extract Turn-1 shortcuts and cliché repulsion list.")
    p_lbb.add_argument("prompt")
    p_lbb.add_argument("--domain", default="general")
    p_lbb.add_argument("--model", default=glive.DEFAULT_FLASH_MODEL)

    p_hex = sub.add_parser("harvest-exemplars", help="Mine accepted high-craft flow records as positive taste exemplars.")
    p_hex.add_argument("flow_json", type=pathlib.Path)
    p_hex.add_argument("--max-cases", type=int, default=30)

    args = parser.parse_args(argv)

    if args.cmd == "self-test":
        return _print_json(le.run_self_test())
    if args.cmd == "eval-suite":
        return _print_json(le.evaluate_suite(args.suite, sync_head_path=args.sync_head))
    if args.cmd == "eval-real":
        skill_md = args.skill_md.read_text(encoding="utf-8")
        artifacts = json.loads(args.artifacts_json.read_text(encoding="utf-8")) if args.artifacts_json else None
        steers = json.loads(args.steers_json.read_text(encoding="utf-8")) if args.steers_json else None
        taste = json.loads(args.taste_matrix.read_text(encoding="utf-8")) if args.taste_matrix else None
        return _print_json(reval.run_deep_evaluation(skill_md=skill_md, suite_path=args.suite, artifacts=artifacts, steer_triples=steers, taste_matrix=taste))
    if args.cmd == "canary-check":
        res = reval.run_release_canary(
            skill_md=args.skill_md.read_text(encoding="utf-8"),
            suite_path=args.suite,
            min_composite=args.min_composite,
            min_holdout=args.min_holdout,
            max_words=args.max_words,
            bus_dir=args.bus_dir,
            chamuyo_root=args.chamuyo_root,
        )
        _print_json(res)
        return 0 if res["release_gate_ok"] else 1
    if args.cmd == "fuzz-suite":
        return _print_json(le.generate_adversarial_cases(le.evaluate_suite(args.suite)))
    if args.cmd == "ablate-loso":
        skill_md = args.skill_md.read_text(encoding="utf-8")
        return _print_json(le.run_loso_ablation(skill_md, lambda md: reval.run_deep_evaluation(skill_md=md, suite_path=args.suite)["composite_score"]))
    if args.cmd == "audit-judge":
        return _print_json(le.audit_judge_calibration(json.loads(args.pairwise_json.read_text(encoding="utf-8"))))
    if args.cmd == "lint-chamuyo":
        return _print_json(chk_mod.lint_chamuyo(args.chamuyo_root))
    if args.cmd == "catalog":
        return _print_json(cat_mod.load_catalog(args.chamuyo_root))
    if args.cmd == "validate-eval":
        return _print_json(vlab.run_validation_lab(args.chamuyo_root))
    if args.cmd == "ecosystem-review":
        return _print_json(eco.run_ecosystem_review(args.chamuyo_root))
    if args.cmd == "routing-lab":
        return _print_json(rlab.run_routing_lab(args.chamuyo_root))
    if args.cmd == "decay-memory":
        return _print_json(mdec.decay_memories(_load_json_or_jsonl(args.memory_path), eviction_threshold=args.eviction_threshold, contradiction_limit=args.contradiction_limit))
    if args.cmd == "drift-watch":
        return _print_json(dw.detect_capability_absorption(_load_json_or_jsonl(args.canary_json), retire_delta_threshold=args.retire_delta, min_observations=args.min_obs))
    if args.cmd == "scan-opportunities":
        d = json.loads(args.payload_json.read_text(encoding="utf-8"))
        return _print_json(gas.scan_opportunities(d.get("catalog", {}), d.get("drift", {}), d.get("decay", {})))
    if args.cmd == "map-elites":
        d = json.loads(args.payload_json.read_text(encoding="utf-8"))
        return _print_json(oe.build_map_elites(d.get("skills", []), d.get("scores", {})))
    if args.cmd == "ratchet-eval":
        return _print_json(rat.run_ratchet_evolution(extra_cycle=args.extra_cycle))
    if args.cmd == "stats-gate":
        d = json.loads(args.payload_json.read_text(encoding="utf-8"))
        return _print_json(sg.evaluate_seven_gate(
            lint_ok=bool(d.get("lint_ok", True)),
            holdout_replicated=bool(d.get("holdout_replicated", True)),
            candidate_vs_noskill=[tuple(x) for x in d.get("candidate_vs_noskill", [])],
            candidate_vs_baseline=[tuple(x) for x in d.get("candidate_vs_baseline", [])],
            wave_p_values=[float(x) for x in d.get("wave_p_values", [0.01])],
            min_samples=int(d.get("min_samples", 5)),
        ))
    if args.cmd == "evolve-macro":
        skill_md = args.skill_md.read_text(encoding="utf-8")
        res = me.run_macro_evolution(skill_md=skill_md, suite_path=args.suite, ledger_path=args.ledger, generations=args.generations, seed=args.seed)
        bus_status = _maybe_emit_bus_proposal(bus_dir=args.emit_bus, target_relpath=args.target_relpath, base_md=skill_md, result=res, operator="evolve-macro")
        if bus_status is not None:
            res["bus_emit"] = bus_status
        res.pop("champion_md", None)
        return _print_json(res)
    if args.cmd == "evolve-from-flow":
        skill_md = args.skill_md.read_text(encoding="utf-8")
        res = me.evolve_from_flow_logs(flow_paths=args.flow_paths, skill_md=skill_md, suite_path=args.suite, ledger_path=args.ledger)
        bus_status = _maybe_emit_bus_proposal(bus_dir=args.emit_bus, target_relpath=args.target_relpath, base_md=skill_md, result=res.get("evolution", {}), operator="evolve-from-flow")
        if bus_status is not None:
            res["bus_emit"] = bus_status
        return _print_json(res)
    if args.cmd == "meta-harness":
        return _print_json(me.optimize_meta_harness(skill_md=args.skill_md.read_text(encoding="utf-8"), suite_path=args.suite))
    if args.cmd == "discover-skills":
        return _print_json(me.discover_new_subskills(_load_json_or_jsonl(args.traces_json), min_cluster_size=args.min_cluster))
    if args.cmd == "prune-crutches":
        res = me.generate_crutch_pruning_plan(args.skill_md.read_text(encoding="utf-8"), _load_json_or_jsonl(args.canary_json))
        res.pop("pruned_skill_md", None)
        return _print_json(res)
    if args.cmd == "ingest-flow":
        return _print_json([ses.ingest_flow_jsonl(fp) for fp in args.flow_paths])
    if args.cmd == "live-ab":
        return _print_json(glive.run_ab_rollout(args.prompt, skill_md=args.skill_md.read_text(encoding="utf-8"), model=args.model, steer_prompt=args.steer_prompt, probe_kind=args.probe_kind))
    if args.cmd == "live-judge":
        return _print_json(glive.run_pairwise_judge(args.prompt, args.candidate_a.read_text(encoding="utf-8"), args.candidate_b.read_text(encoding="utf-8"), model=args.model))
    if args.cmd == "live-diff":
        return _print_json(glive.run_cross_tier_diff(args.prompt, skill_md=args.skill_md.read_text(encoding="utf-8"), models=args.models, probe_kind=args.probe_kind))
    if args.cmd == "live-mutate":
        return _print_json(glive.propose_semantic_mutation(args.skill_md.read_text(encoding="utf-8"), _load_json_or_jsonl(args.traces_json), model=args.model, suite_path=args.suite))
    if args.cmd == "live-evolve":
        return _print_json(glive.run_live_evolution_cycle(args.skill_md.read_text(encoding="utf-8"), _load_json_or_jsonl(args.traces_json), eval_prompt=args.eval_prompt, model=args.model, proposer_model=args.proposer_model, suite_path=args.suite, bus_dir=args.emit_bus))
    if args.cmd == "live-multimodal":
        b64 = base64.b64encode(args.artifact_file.read_bytes()).decode("ascii")
        return _print_json(glive.verify_multimodal_artifact(args.prompt, mime_type=args.mime_type, base64_data=b64, model=args.model))
    if args.cmd == "bus-heartbeat":
        return _print_json(dbus.write_heartbeat(args.bus_dir, mode=args.mode, lease_ttl_sec=args.ttl_sec))
    if args.cmd == "bus-check":
        return _print_json(dbus.check_authority(args.bus_dir))
    if args.cmd == "bus-consume":
        def _gate(proposed_md: str) -> bool:
            ev = reval.run_deep_evaluation(skill_md=proposed_md, suite_path=args.suite)
            return float(ev.get("composite_score", 0.0)) >= float(args.min_score)

        return _print_json(dbus.consume_proposals(args.bus_dir, target_root=args.target_root, local_gate_fn=_gate))
    if args.cmd == "ai-studio-handle":
        payload = json.loads(args.payload_json.read_text(encoding="utf-8")) if args.payload_json else {}
        return _print_json(ais.handle_ai_studio_request(args.action, payload))

    if args.cmd == "verify-artifact":
        return _print_json(reval.verify_artifact_bundle(args.artifact_file.read_text(encoding="utf-8"), kind=args.kind))
    if args.cmd == "harvest-flow":
        return _print_json(le.harvest_flow_regressions(_load_json_or_jsonl(args.flow_json), max_cases=args.max_cases))
    if args.cmd == "loso-prune":
        suite_data = json.loads(args.suite.read_text(encoding="utf-8"))
        cases = suite_data.get("cases", suite_data) if isinstance(suite_data, dict) else suite_data
        res = le.generate_loso_pruning_plan(args.skill_md.read_text(encoding="utf-8"), list(cases), min_section_tokens=args.min_tokens)
        res.pop("proposed_markdown", None)
        return _print_json(res)
    if args.cmd == "drive-bus-sync":
        cfg = dbus.DriveRestConfig.from_env()
        return _print_json(dbus.sync_heartbeat_to_drive_rest(cfg, status=args.status, lease_hours=args.lease_hours))
    if args.cmd == "live-batch-evolve":
        prompts = [str(p) for p in _load_json_or_jsonl(args.prompts_json)]
        return _print_json(glive.run_batch_live_evolution_cycle(prompts, args.skill_md.read_text(encoding="utf-8"), target_model=args.model, bus_dir=args.emit_bus))
    if args.cmd == "live-upgrade-prune":
        prompts = [str(p) for p in _load_json_or_jsonl(args.prompts_json)]
        return _print_json(glive.run_model_upgrade_pruner(prompts, args.skill_md.read_text(encoding="utf-8"), model_a=args.model_a, model_b=args.model_b, bus_dir=args.emit_bus))
    if args.cmd == "live-replay-friction":
        return _print_json(glive.replay_turn1_friction(_load_json_or_jsonl(args.flow_json), args.skill_md.read_text(encoding="utf-8"), target_model=args.model, max_cases=args.max_cases))
    if args.cmd == "live-diversity":
        smd = args.skill_md.read_text(encoding="utf-8") if args.skill_md else None
        return _print_json(glive.measure_diversity_and_mode_collapse(args.prompt, skill_md=smd, k=args.k, model=args.model))
    if args.cmd == "live-judge-2axis":
        return _print_json(glive.run_two_axis_judge(args.prompt, args.candidate_a.read_text(encoding="utf-8"), args.candidate_b.read_text(encoding="utf-8"), model=args.model))
    if args.cmd == "live-burned-bridge":
        return _print_json(glive.run_burned_bridge_distillation(args.prompt, domain=args.domain, model=args.model))
    if args.cmd == "harvest-exemplars":
        return _print_json(le.harvest_positive_exemplars(_load_json_or_jsonl(args.flow_json), max_cases=args.max_cases))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
