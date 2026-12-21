"""Zero-dependency offline test suite for Jirafales core statistical, memory, drift, flow, and local-eval modules."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timedelta, timezone

from jirafales import drift_watch, local_eval, memory_decay, openevolve, stats_gate, strands_eval_suite


def test_stats_gate_full_stack() -> None:
    base = [0.2, 0.3, 0.2, 0.4, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2]
    cand = [0.9, 0.9, 0.8, 0.9, 0.9, 0.8, 0.9, 0.9, 0.9, 0.8]
    perm = stats_gate.paired_permutation_test(cand, base)
    assert perm["passed"] is True and perm["p_value"] < 0.05

    noise = stats_gate.bipa_selection_replay_floor(base)
    assert noise["p90_noise_floor"] > 0.0

    pf = stats_gate.pareto_case_frontier({"seed": [0.9, 0.1], "c1": [0.2, 0.9]})
    assert set(pf["frontier"]) == {"seed", "c1"}

    bloat = stats_gate.evaluate_bloat_and_flips(base, cand, baseline_words=400, candidate_words=700)
    assert bloat["cost_gate_ok"] is False and len(bloat["fail_to_pass_indices"]) == 10


def test_memory_decay_and_drift_watch() -> None:
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    entries = [
        {"id": "fresh", "confidence": 0.9, "ttl_days": 30, "contra": 0, "last_reinforced_at": (now - timedelta(days=5)).isoformat()},
        {"id": "stale", "confidence": 0.5, "ttl_days": 10, "contra": 0, "last_reinforced_at": (now - timedelta(days=40)).isoformat()},
        {"id": "contra", "confidence": 0.9, "ttl_days": 30, "contra": 2, "last_reinforced_at": now.isoformat()},
    ]
    res = memory_decay.decay_memories(entries, now=now)
    assert res["kept_count"] == 1 and res["evicted_count"] == 2

    drift = drift_watch.detect_capability_absorption([
        {"phase_id": "p1", "date": "2026-01-01", "a0_score": 0.60, "a1_score": 0.85, "phase_tokens": 140},
        {"phase_id": "p1", "date": "2026-12-01", "a0_score": 0.86, "a1_score": 0.87, "phase_tokens": 140},
    ])
    assert "p1" in drift["retired_candidates"]


def test_flow_ingest_three_schemas_and_dedup(tmp_path: pathlib.Path) -> None:
    f = tmp_path / "flow.jsonl"
    lines = [
        json.dumps({"event": "signal", "skill": "chamuyo", "signal": "accept"}),
        json.dumps({"event": "signal", "skill": "chamuyo", "signal": "accept"}),  # exact dup
        json.dumps({"event": "steer", "subskill": "geogif", "summary": "keep 100px border"}),
        json.dumps({"event": "turn1", "skill": "chamuyo", "purpose": "init"}),
    ]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = strands_eval_suite.ingest_flow_jsonl(f)
    assert res["parsed_events"] == 3
    assert res["duplicates_removed"] == 1
    assert res["schema_counts"]["standard_signal"] == 1
    assert res["schema_counts"]["usage_notes_signal"] == 1
    assert res["schema_counts"]["turn1_trace"] == 1


def test_local_eval_canonical_suite_and_self_test() -> None:
    assert local_eval.run_self_test()["self_test"] == "PASSED"
    suite_path = pathlib.Path(local_eval.__file__).parent / "chamuyo_eval_suite.json"
    ev = local_eval.evaluate_suite(suite_path, None)
    assert ev["pinned_gate_ok"] is True
    for sp in ("train", "selection", "holdout"):
        assert ev["splits"][sp]["n"] == 18
        assert ev["splits"][sp]["pass_rate"] == 1.0
