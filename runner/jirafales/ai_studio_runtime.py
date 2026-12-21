"""Jirafales AI Studio / Ephemeral Cloud Runtime.

Automatically detects Google AI Studio / Cloud Run / Colab environments and enforces
stateless guardrails:
  - `backup_history = False`  (NEVER backs up chat history, Postgres dumps, or archives)
  - `vault_sync = False`      (NEVER syncs local disk vault trees)
  - `aws_bedrock = False`     (NEVER calls boto3/Bedrock; uses Gemini API or $0 deterministic eval)
  - `ephemeral_ledger = True` (returns all evals, proposals, and receipts cleanly as JSON)
"""
from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Any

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
from . import validation_lab as vlab

DEFAULT_SUITE = pathlib.Path(__file__).resolve().parent / "chamuyo_eval_suite.json"


def detect_runtime_profile(explicit_profile: str | None = None) -> dict[str, Any]:
    """Detect whether Jirafales is running in Google AI Studio / ephemeral cloud vs. local."""
    env_rt = (explicit_profile or os.environ.get("JIRAFALES_RUNTIME") or "").strip().lower()
    is_ai_studio = (
        env_rt in ("ai_studio", "ai-studio", "aistudio", "cloud_run", "ephemeral")
        or os.environ.get("AI_STUDIO", "").strip().lower() in ("1", "true", "yes")
        or bool(os.environ.get("K_SERVICE"))
        or bool(os.environ.get("COLAB_RELEASE_TAG"))
    )
    if is_ai_studio:
        return {
            "profile": "ai_studio",
            "backup_history": False,
            "vault_sync": False,
            "aws_bedrock": False,
            "ephemeral_ledger": True,
            "gemini_api_configured": bool(os.environ.get("GEMINI_API_KEY")),
        }
    return {
        "profile": "local",
        "backup_history": False,
        "vault_sync": False,
        "aws_bedrock": bool(os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")),
        "ephemeral_ledger": False,
        "gemini_api_configured": bool(os.environ.get("GEMINI_API_KEY")),
    }


def handle_ai_studio_request(action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stateless JSON request handler for Google AI Studio / Cloud Run deployments.

    Never attempts history backups, local vault sync, or AWS calls.
    """
    profile = detect_runtime_profile("ai_studio")
    data = dict(payload or {})
    act = action.strip().lower().lstrip("/")

    if act == "health":
        return {"ok": True, "service": "jirafales-v3.1", **profile}

    if act == "eval":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        res = reval.run_deep_evaluation(
            skill_md=skill_md,
            suite_path=DEFAULT_SUITE,
            artifacts=data.get("artifacts"),
            steer_triples=data.get("steer_triples"),
            taste_matrix=data.get("taste_matrix"),
        )
        return {"ok": True, "runtime": profile, "result": res}

    if act == "canary-check":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        res = reval.run_release_canary(
            skill_md=skill_md,
            suite_path=DEFAULT_SUITE,
            min_composite=float(data.get("min_composite", 0.70)),
            min_holdout=float(data.get("min_holdout", 0.85)),
            max_words=int(data.get("max_words", 1600)),
            bus_dir=pathlib.Path(str(data["bus_dir"])) if data.get("bus_dir") else None,
            chamuyo_root=pathlib.Path(str(data["chamuyo_root"])) if data.get("chamuyo_root") else None,
        )
        return {"ok": True, "runtime": profile, "result": res}

    if act == "fuzz":
        return {"ok": True, "runtime": profile, "result": le.generate_adversarial_cases(le.evaluate_suite(DEFAULT_SUITE))}

    if act == "ablate":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        tm = data.get("taste_matrix")
        res = le.run_loso_ablation(
            skill_md,
            lambda md: reval.run_deep_evaluation(skill_md=md, suite_path=DEFAULT_SUITE, taste_matrix=tm)["composite_score"],
        )
        return {"ok": True, "runtime": profile, "result": res}

    if act == "audit-judge":
        return {"ok": True, "runtime": profile, "result": le.audit_judge_calibration(list(data.get("pairwise_runs") or []))}

    if act == "meta-harness":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        return {"ok": True, "runtime": profile, "result": me.optimize_meta_harness(skill_md=skill_md, suite_path=DEFAULT_SUITE)}

    if act == "prune-crutches":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        return {"ok": True, "runtime": profile, "result": me.generate_crutch_pruning_plan(skill_md, list(data.get("canaries") or []))}

    if act == "decay-memory":
        return {
            "ok": True,
            "runtime": profile,
            "result": mdec.decay_memories(
                list(data.get("entries") or []),
                eviction_threshold=float(data.get("eviction_threshold", 0.15)),
                contradiction_limit=int(data.get("contradiction_limit", 2)),
            ),
        }

    if act == "drift-watch":
        return {
            "ok": True,
            "runtime": profile,
            "result": dw.detect_capability_absorption(
                list(data.get("canary_history") or []),
                retire_delta_threshold=float(data.get("retire_delta_threshold", 0.03)),
                min_observations=int(data.get("min_observations", 2)),
            ),
        }

    if act == "map-elites":
        return {"ok": True, "runtime": profile, "result": oe.build_map_elites(list(data.get("skills") or []), dict(data.get("scores") or {}))}

    if act == "ratchet-eval":
        return {"ok": True, "runtime": profile, "result": rat.run_ratchet_evolution(extra_cycle=bool(data.get("extra_cycle", False)))}

    if act == "stats-gate":
        return {
            "ok": True,
            "runtime": profile,
            "result": sg.evaluate_seven_gate(
                lint_ok=bool(data.get("lint_ok", True)),
                holdout_replicated=bool(data.get("holdout_replicated", True)),
                candidate_vs_noskill=[tuple(x) for x in data.get("candidate_vs_noskill") or []],
                candidate_vs_baseline=[tuple(x) for x in data.get("candidate_vs_baseline") or []],
                wave_p_values=[float(x) for x in data.get("wave_p_values") or [0.01]],
                min_samples=int(data.get("min_samples", 5)),
            ),
        }

    if act == "scan-opportunities":
        return {
            "ok": True,
            "runtime": profile,
            "result": gas.scan_opportunities(
                dict(data.get("catalog") or {}),
                dict(data.get("drift") or {}),
                dict(data.get("decay") or {}),
            ),
        }

    if act in ("lint-chamuyo", "catalog", "validate-eval", "ecosystem-review", "routing-lab"):
        root = data.get("chamuyo_root")
        if not root:
            return {"ok": False, "error": "chamuyo_root is required"}
        rp = pathlib.Path(str(root))
        fn_map = {
            "lint-chamuyo": chk_mod.lint_chamuyo,
            "catalog": cat_mod.load_catalog,
            "validate-eval": vlab.run_validation_lab,
            "ecosystem-review": eco.run_ecosystem_review,
            "routing-lab": rlab.run_routing_lab,
        }
        return {"ok": True, "runtime": profile, "result": fn_map[act](rp)}

    if act == "evolve":
        skill_md = str(data.get("skill_md") or "")
        if not skill_md.strip():
            return {"ok": False, "error": "skill_md is required"}
        with tempfile.TemporaryDirectory() as td:
            res = me.run_macro_evolution(
                skill_md=skill_md,
                suite_path=DEFAULT_SUITE,
                ledger_path=pathlib.Path(td) / "ephemeral-ledger.jsonl",
                artifacts=data.get("artifacts"),
                steer_triples=data.get("steer_triples"),
                generations=int(data.get("generations") or 2),
            )
        return {"ok": True, "runtime": profile, "result": res}

    if act == "discover-skills":
        return {"ok": True, "runtime": profile, "result": me.discover_new_subskills(list(data.get("traces") or []), min_cluster_size=int(data.get("min_cluster_size") or 3))}

    if act == "bus-status":
        bus_dir = data.get("bus_dir")
        if not bus_dir:
            return {"ok": True, "runtime": profile, "result": {"authority": "local-self", "defer_to_jirafales": False, "reason": "stateless_ai_studio_no_bus_dir"}}
        return {"ok": True, "runtime": profile, "result": dbus.check_authority(pathlib.Path(str(bus_dir)))}

    # --- Live Gemini API Actions (require GEMINI_API_KEY) ---
    if act == "live-ab":
        return {"ok": True, "runtime": profile, "result": glive.run_ab_rollout(str(data.get("prompt") or ""), skill_md=str(data.get("skill_md") or ""), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL), steer_prompt=data.get("steer_prompt"), probe_kind=str(data.get("probe_kind") or "general"))}
    if act == "live-judge":
        return {"ok": True, "runtime": profile, "result": glive.run_pairwise_judge(str(data.get("prompt") or ""), str(data.get("candidate_a") or ""), str(data.get("candidate_b") or ""), rubric=str(data.get("rubric") or "Directness, craft quality, zero fluff, and user intent."), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL))}
    if act == "live-diff":
        return {"ok": True, "runtime": profile, "result": glive.run_cross_tier_diff(str(data.get("prompt") or ""), skill_md=str(data.get("skill_md") or ""), models=list(data.get("models") or [glive.DEFAULT_FLASH_MODEL, glive.DEFAULT_PRO_MODEL]), probe_kind=str(data.get("probe_kind") or "general"), phase_name=str(data.get("phase_name") or "core"))}
    if act == "live-mutate":
        return {"ok": True, "runtime": profile, "result": glive.propose_semantic_mutation(str(data.get("skill_md") or ""), list(data.get("failure_traces") or []), model=str(data.get("model") or glive.DEFAULT_PRO_MODEL), suite_path=DEFAULT_SUITE)}
    if act == "live-evolve":
        return {"ok": True, "runtime": profile, "result": glive.run_live_evolution_cycle(str(data.get("skill_md") or ""), list(data.get("failure_traces") or []), eval_prompt=str(data.get("eval_prompt") or ""), probe_kind=str(data.get("probe_kind") or "general"), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL), proposer_model=str(data.get("proposer_model") or glive.DEFAULT_PRO_MODEL), suite_path=DEFAULT_SUITE, bus_dir=pathlib.Path(str(data["bus_dir"])) if data.get("bus_dir") else None)}
    if act == "live-multimodal":
        return {"ok": True, "runtime": profile, "result": glive.verify_multimodal_artifact(str(data.get("prompt") or ""), mime_type=str(data.get("mime_type") or "image/png"), base64_data=str(data.get("base64_data") or ""), rubric=str(data.get("rubric") or "Visual hierarchy, text legibility, and craft polish."), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL))}
    if act == "verify-artifact":
        return {"ok": True, "runtime": profile, "result": reval.verify_artifact_bundle(str(data.get("text") or ""), kind=str(data.get("kind") or "auto"), declared_bass_notes=data.get("declared_bass_notes"))}
    if act == "harvest-flow":
        return {"ok": True, "runtime": profile, "result": le.harvest_flow_regressions(list(data.get("flow_records") or []), existing_suite=data.get("existing_suite"), max_cases=int(data.get("max_cases") or 30))}
    if act == "loso-prune":
        return {"ok": True, "runtime": profile, "result": le.generate_loso_pruning_plan(str(data.get("skill_md") or ""), list(data.get("suite_cases") or []), min_section_tokens=int(data.get("min_section_tokens") or 40), min_lift=float(data.get("min_lift") or 0.01))}
    if act == "drive-bus-sync":
        cfg = dbus.DriveRestConfig(access_token=str(data.get("access_token") or ""), bus_folder_id=str(data.get("bus_folder_id") or "")) if data.get("access_token") else dbus.DriveRestConfig.from_env()
        return {"ok": True, "runtime": profile, "result": dbus.sync_heartbeat_to_drive_rest(cfg, status=str(data.get("status") or "active"), lease_hours=int(data.get("lease_hours") or 24), runner_id=str(data.get("runner_id") or "jirafales-ai-studio"))}
    if act == "live-batch-evolve":
        return {"ok": True, "runtime": profile, "result": glive.run_batch_live_evolution_cycle(list(data.get("prompts") or []), str(data.get("skill_md") or ""), failure_traces=data.get("failure_traces"), target_model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL), proposer_model=str(data.get("proposer_model") or glive.DEFAULT_PRO_MODEL), judge_model=str(data.get("judge_model") or glive.DEFAULT_FLASH_MODEL), suite_path=DEFAULT_SUITE, bus_dir=pathlib.Path(str(data["bus_dir"])) if data.get("bus_dir") else None)}
    if act == "live-upgrade-prune":
        return {"ok": True, "runtime": profile, "result": glive.run_model_upgrade_pruner(list(data.get("prompts") or []), str(data.get("skill_md") or ""), model_a=str(data.get("model_a") or glive.DEFAULT_FLASH_MODEL), model_b=str(data.get("model_b") or glive.DEFAULT_PRO_MODEL), bus_dir=pathlib.Path(str(data["bus_dir"])) if data.get("bus_dir") else None)}
    if act == "live-replay-friction":
        return {"ok": True, "runtime": profile, "result": glive.replay_turn1_friction(list(data.get("flow_records") or []), str(data.get("skill_md") or ""), target_model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL), max_cases=int(data.get("max_cases") or 5))}
    if act == "live-diversity":
        return {"ok": True, "runtime": profile, "result": glive.measure_diversity_and_mode_collapse(str(data.get("prompt") or ""), skill_md=data.get("skill_md"), k=int(data.get("k") or 4), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL))}
    if act == "live-judge-2axis":
        return {"ok": True, "runtime": profile, "result": glive.run_two_axis_judge(str(data.get("prompt") or ""), str(data.get("candidate_a") or ""), str(data.get("candidate_b") or ""), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL))}
    if act == "live-burned-bridge":
        return {"ok": True, "runtime": profile, "result": glive.run_burned_bridge_distillation(str(data.get("prompt") or ""), domain=str(data.get("domain") or "general"), model=str(data.get("model") or glive.DEFAULT_FLASH_MODEL))}
    if act == "harvest-exemplars":
        return {"ok": True, "runtime": profile, "result": le.harvest_positive_exemplars(list(data.get("flow_records") or []), max_cases=int(data.get("max_cases") or 30))}

    return {"ok": False, "error": f"Unknown action '{action}'."}
