"""Comprehensive zero-dependency verification suite for Jirafales v2."""
from __future__ import annotations

import importlib
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from jirafales import cli, local_eval as le, macro_evolver as me, real_evaluator as reval, research_primitives as rp


SUITE_PATH = pathlib.Path(__file__).resolve().parents[1] / "jirafales" / "chamuyo_eval_suite.json"


def test_all_modules_import_offline() -> None:
    pkg_dir = pathlib.Path(__file__).resolve().parents[1] / "jirafales"
    mods = sorted(p.stem for p in pkg_dir.glob("*.py") if p.stem != "__init__")
    failed = []
    for m in mods:
        try:
            importlib.import_module(f"jirafales.{m}")
        except Exception as e:
            failed.append((m, f"{type(e).__name__}: {e}"))
    assert not failed, f"Failed offline imports: {failed}"
    print(f"[PASS] All {len(mods)}/{len(mods)} Jirafales v2 modules import cleanly offline.")


def test_deep_real_evaluator_and_textgrad_blame() -> None:
    sample_skill = (
        "---\nname: chamuyo\ndescription: Maker skill\n---\n"
        "# Chamuyo\n"
        "## Craft\n"
        "- Always keep paragraphs under 3 sentences.\n"
        "- Preserve user anchors.\n"
    )
    artifacts = [
        {
            "id": "sloppy-ui",
            "probe_kind": "ui",
            "text": "It is not just a dashboard, let us delve into this rich tapestry using #777777 on #888888.",
            "required_anchors": ["Salem", "2026-12-20"],
        },
        {
            "id": "clean-draft",
            "probe_kind": "general",
            "text": "Salem, OR (2026-12-20): Ship the lean headless runner and cut 6.6 MB of demo images.",
            "required_anchors": ["Salem", "2026-12-20"],
        },
    ]
    steers = [
        {
            "id": "steer-1",
            "steer_text": "Cut the corporate buzzwords and keep Salem.",
            "keep_anchors": ["Salem"],
            "steer_must_include": ["headless"],
            "steer_must_exclude": ["tapestry", "delve"],
            "turn2_output": "Salem: shipped the headless runner with zero bloat.",
        }
    ]
    res = reval.run_deep_evaluation(
        skill_md=sample_skill,
        suite_path=SUITE_PATH,
        artifacts=artifacts,
        steer_triples=steers,
        taste_matrix={"craft": "sharp", "orphan_knob": 42},
    )
    assert res["routing"]["holdout_pass_rate"] == 1.0
    assert res["artifacts"]["rows"][0]["passed"] is False
    assert any("AI_SLOP" in f for f in res["artifacts"]["failures"])
    assert any("WCAG_CONTRAST_FAIL" in f for f in res["artifacts"]["failures"])
    assert any("DROPPED_ANCHORS" in f for f in res["artifacts"]["failures"])
    assert res["artifacts"]["rows"][1]["passed"] is True
    assert res["turn2_steers"]["pass_rate"] == 1.0
    assert res["dead_knobs"]["dead_knobs"] == ["orphan_knob"]
    assert len(res["clause_gradients"]) >= 3
    print(f"[PASS] Deep 5-axis evaluator caught all defects (composite={res['composite_score']}, gradients={len(res['clause_gradients'])}).")


def test_evoskill_crutch_pruning_meta_harness_and_macro_evolution() -> None:
    # 1. EvoSkill discovery
    unserved_traces = [
        {"prompt": "build a terraform aws vpc module with private subnets", "predicted_skill": "maker-general", "passed": False},
        {"prompt": "design a terraform ecs fargate module with alb routing", "predicted_skill": "maker-general", "passed": False},
        {"prompt": "create a terraform rds postgres module with kms encryption", "predicted_skill": "maker-general", "passed": False},
    ]
    discovered = me.discover_new_subskills(unserved_traces, min_cluster_size=3, jaccard_threshold=0.15)
    assert len(discovered) == 1
    assert "terraform" in discovered[0]["proposed_slug"]
    assert len(discovered[0]["eval_cases"]) == 3
    print(f"[PASS] EvoSkill discovered new subskill '{discovered[0]['proposed_slug']}' from 3 recurring traces.")

    # 2. Expiring-crutch pruner
    crutch_md = (
        "---\nname: chamuyo\ndescription: Maker skill\n---\n"
        "- phase-json-quotes: Force double-quoted JSON keys [expiring-crutch].\n"
        "- Ship concrete craft on Turn 1.\n"
    )
    canaries = [
        {"phase_id": "phase-json-quotes", "date": "2026-01-01", "a0_score": 0.62, "a1_score": 0.89, "phase_tokens": 160},
        {"phase_id": "phase-json-quotes", "date": "2026-12-01", "a0_score": 0.88, "a1_score": 0.90, "phase_tokens": 160},
    ]
    prune = me.generate_crutch_pruning_plan(crutch_md, canaries)
    assert prune["retired_candidates"] == ["phase-json-quotes"]
    assert prune["removed_line_count"] == 1
    assert prune["words_saved"] > 0
    print(f"[PASS] Expiring-crutch pruner removed absorbed phase ({prune['words_saved']} words / ~{prune['estimated_tokens_saved_per_turn']} tok/turn saved).")

    # 3. Meta-harness whole-harness optimizer
    mh = me.optimize_meta_harness(skill_md=crutch_md, suite_path=SUITE_PATH)
    assert mh["winner"] in ("lean-anchors-first", "strict-rubric-cascade")
    assert mh["tokens_saved"] >= 0
    print(f"[PASS] Meta-Harness selected '{mh['winner']}' (tokens_saved={mh['tokens_saved']}).")

    # 4. Macro-evolution with SkillHone ledger + Promptbreeder ranking
    bloated_md = (
        "---\nname: chamuyo\ndescription: Maker skill\n---\n"
        "# Chamuyo\n"
        "- This is an excessively verbose legacy instruction line that repeats obvious advice over and over again without adding any falsifiable criterion or measurable quality delta for the model to act upon during generation.\n"
        "- Ship concrete craft on Turn 1.\n"
    )
    with tempfile.TemporaryDirectory() as td:
        ledger = pathlib.Path(td) / "ledger.jsonl"
        evo = me.run_macro_evolution(
            skill_md=bloated_md,
            suite_path=SUITE_PATH,
            ledger_path=ledger,
            generations=2,
        )
        assert evo["trials_run"] >= 1
        assert evo["champion_tokens"] <= evo["baseline_tokens"]
        assert ledger.exists() and len(rp.load_decision_ledger(ledger)) >= 1
        print(f"[PASS] Macro-evolution ran {evo['trials_run']} trials, tokens {evo['baseline_tokens']} -> {evo['champion_tokens']}.")

    # 5. Native Strands bridge offline fallback
    bridge = me.build_strands_native_evaluators()
    assert bridge["mode"] in ("jirafales_v3_native", "offline_deterministic_bridge")
    print(f"[PASS] Strands native bridge ready (mode={bridge['mode']}).")


def test_cli_smoke() -> None:
    assert cli.main(["self-test"]) == 0
    print("[PASS] Jirafales v2 CLI self-test passed.")




def test_cli_drive_bus_and_ai_studio_integration():
    from jirafales import cli, drive_bus as dbus, ai_studio_runtime as ais
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        bus = root / "bus"
        skill = root / "SKILL.md"
        skill.write_text("# Chamuyo\n\n## Core\nBe direct and concise.\n", encoding="utf-8")

        assert cli.main(["bus-heartbeat", "--bus-dir", str(bus), "--mode", "active", "--ttl-sec", "3600"]) == 0
        assert cli.main(["bus-check", "--bus-dir", str(bus)]) == 0
        assert dbus.check_authority(bus)["defer_to_jirafales"] is True

        # Emit a hash-locked proposal and consume it through the real 5-axis evaluator gate
        dbus.emit_proposal(
            bus,
            target_relpath="SKILL.md",
            base_text=skill.read_text(encoding="utf-8"),
            proposed_text="# Chamuyo\n\n## Core\nBe direct, concise, and falsifiable.\n",
            contract={
                "hypothesis": "Add falsifiability rule",
                "diff_target": "SKILL.md",
                "expected_delta": "+0.02",
                "rollback_trigger": "composite < 0.5",
            },
            operator="test",
        )
        assert cli.main(["bus-consume", "--bus-dir", str(bus), "--target-root", str(root), "--min-score", "0.1"]) == 0
        assert "falsifiable" in skill.read_text(encoding="utf-8")

        # Verify AI Studio stateless endpoints (meta-harness, prune-crutches, health)
        h = ais.handle_ai_studio_request("health")
        assert h["ok"] and h["backup_history"] is False and h["vault_sync"] is False
        mh = ais.handle_ai_studio_request("meta-harness", {"skill_md": skill.read_text(encoding="utf-8")})
        assert mh["ok"] and "result" in mh
        pr = ais.handle_ai_studio_request("prune-crutches", {"skill_md": skill.read_text(encoding="utf-8"), "canaries": []})
        assert pr["ok"] and "result" in pr




def test_v23_gemini_live_and_wired_modules():
    import json
    from jirafales import (
        ai_studio_runtime as ais,
        cli,
        gemini_live as glive,
        real_evaluator as reval,
    )

    # 1. Domain craft & chat friction wired into real_evaluator
    ev_chat = reval.evaluate_artifact("Sure! Before we begin, could you clarify your budget and timeline? Let me know!", probe_kind="turn1")
    assert "chat_friction" in ev_chat["checks"]

    # 2. Live Gemini A0/A1 rollout, pairwise judge, cross-tier diff, semantic mutation, multimodal (mocked transport)
    def _mock_transport(url: str, body: dict, timeout: int) -> dict:
        prompt_txt = body["contents"][0]["parts"][0]["text"]
        has_sys = "systemInstruction" in body
        if "RESPONSE 1:" in prompt_txt:
            # Always prefer the candidate mentioning "concise" regardless of position
            r1 = prompt_txt.split("RESPONSE 1:")[1].split("RESPONSE 2:")[0]
            winner = "1" if "concise" in r1 else "2"
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({"winner": winner, "reason": "More concise"})}]}}]}
        if "surgical skill optimizer" in prompt_txt:
            out = {
                "hypothesis": "Tighten directness rule",
                "diff_target": "SKILL.md",
                "expected_delta": "+0.03",
                "rollback_trigger": "composite < 0.5",
                "proposed_skill_md": "# Chamuyo\n\n## Core\nBe direct, concise, and falsifiable.\n",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]}
        if "attached artifact" in prompt_txt:
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({"score": 0.92, "passed": True, "defects": [], "strengths": ["Crisp hierarchy"]})}]}}]}
        text = (
            "A sharp, concise architectural summary with clear trade-offs and zero fluff."
            if has_sys
            else "Delve into this vibrant tapestry — it is not just a tool, it is a holistic journey!"
        )
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    skill_md = "# Chamuyo\n\n## Core\nBe direct and concise.\n"
    ab = glive.run_ab_rollout("Summarize Redis.", skill_md=skill_md, steer_prompt="Shorter.", transport_fn=_mock_transport)
    assert ab["ok"] and ab["lift_delta"] > 0 and ab["turn2_steer"] is not None

    pj = glive.run_pairwise_judge("Summarize Redis.", "Short concise answer.", "Verbose rambling filler.", transport_fn=_mock_transport)
    assert pj["ok"] and pj["position_consistent"] and pj["winner"] == "A"

    diff = glive.run_cross_tier_diff("Summarize Redis.", skill_md=skill_md, models=["gemini-2.5-flash", "gemini-2.5-pro"], transport_fn=_mock_transport)
    assert diff["ok"] and len(diff["drift_canaries"]) == 2 and not diff["regressions"]

    mut = glive.propose_semantic_mutation(skill_md, [{"failure": "too wordy"}], transport_fn=_mock_transport)
    assert mut["ok"] and mut["offline_gate_passed"] is True

    mm = glive.verify_multimodal_artifact("Check poster", mime_type="image/png", base64_data="iVBORw0KGgo=", transport_fn=_mock_transport)
    assert mm["ok"] and mm["verdict"]["passed"] is True

    # 3. AI Studio runtime: memory_decay & drift_watch wired cleanly
    dm = ais.handle_ai_studio_request("decay-memory", {"entries": [{"id": "m1", "text": "likes dark theme", "updated_at": "2026-12-20T00:00:00Z", "contradictions": 0}]})
    assert dm["ok"] and "result" in dm
    dw = ais.handle_ai_studio_request("drift-watch", {"canary_history": diff["drift_canaries"]})
    assert dw["ok"] and "result" in dw




def test_v24_closed_loop_and_all_wired():
    import json
    from jirafales import ai_studio_runtime as ais, cli, gemini_live as glive, real_evaluator as reval

    skill_md = "# Chamuyo\n\n## Core\nBe direct, concise, and concrete.\n"

    # 1. Release canary gate (binary PASS/FAIL)
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        sf = root / "SKILL.md"
        sf.write_text(skill_md, encoding="utf-8")
        can = reval.run_release_canary(skill_md=skill_md, suite_path=glive.DEFAULT_SUITE, min_composite=0.5, min_holdout=0.8)
        assert can["release_gate_ok"] is True
        assert cli.main(["canary-check", "--skill-md", str(sf), "--min-composite", "0.5", "--min-holdout", "0.8"]) == 0

        # 2. Closed-loop live-evolve (mutate -> live A/B -> pairwise judge -> offline gate -> Drive bus)
        bus = root / "bus"
        def _mock_loop(url: str, body: dict, timeout: int) -> dict:
            p = body["contents"][0]["parts"][0]["text"]
            sys_txt = (body.get("systemInstruction") or {}).get("parts", [{}])[0].get("text", "")
            if "surgical skill optimizer" in p:
                out = {
                    "hypothesis": "Add falsifiable craft rule",
                    "diff_target": "SKILL.md",
                    "expected_delta": "+0.04",
                    "rollback_trigger": "composite < 0.5",
                    "proposed_skill_md": "# Chamuyo\n\n## Core\nBe direct, concise, concrete, and falsifiable.\n",
                }
                return {"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]}
            if "RESPONSE 1:" in p:
                r1 = p.split("RESPONSE 1:")[1].split("RESPONSE 2:")[0]
                w = "1" if "falsifiable" in r1 else "2"
                return {"candidates": [{"content": {"parts": [{"text": json.dumps({"winner": w, "reason": "Sharper"})}]}}]}
            txt = (
                "Concise, falsifiable architecture summary with concrete numbers and zero fluff."
                if "falsifiable" in sys_txt
                else "Delve into this vibrant tapestry — it is not just a summary, it is a journey!"
            )
            return {"candidates": [{"content": {"parts": [{"text": txt}]}}]}

        cyc = glive.run_live_evolution_cycle(
            skill_md,
            [{"failure": "too vague"}],
            eval_prompt="Summarize Redis.",
            bus_dir=bus,
            transport_fn=_mock_loop,
        )
        assert cyc["ok"] and cyc["accepted"] is True and cyc["bus_emit"]["emitted"] is True

    # 3. Newly wired AI Studio actions: ratchet-eval, map-elites, stats-gate, canary-check
    assert ais.handle_ai_studio_request("ratchet-eval")["ok"] is True
    assert ais.handle_ai_studio_request("map-elites", {"skills": [{"name": "s1", "skill_md": skill_md, "tokens": {"total": 20}}], "scores": {"s1": 0.9}})["ok"] is True
    assert ais.handle_ai_studio_request("canary-check", {"skill_md": skill_md, "min_composite": 0.5, "min_holdout": 0.8})["result"]["release_gate_ok"] is True


if __name__ == "__main__":
    test_all_modules_import_offline()
    test_deep_real_evaluator_and_textgrad_blame()
    test_evoskill_crutch_pruning_meta_harness_and_macro_evolution()
    test_cli_smoke()
    test_cli_drive_bus_and_ai_studio_integration()
    test_v23_gemini_live_and_wired_modules()
    test_v24_closed_loop_and_all_wired()
    print("ALL JIRAFALES V2 TESTS PASSED!")


def test_v3_deterministic_artifact_verifiers():
    from jirafales import real_evaluator as reval

    good_md = (
        "Here is the script:\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "```json\n"
        "{\"ok\": true, \"count\": 2}\n"
        "```\n"
        "| Col A | Col B |\n"
        "| --- | --- |\n"
        "| 1 | 2 |\n"
    )
    res_ok = reval.verify_artifact_bundle(good_md)
    assert res_ok["ok"] is True
    assert res_ok["failed_checks"] == []

    bad_md = (
        "Summary: [TBD] with [Insert Date]\n"
        "```python\n"
        "def broken(x:\n"
        "```\n"
        "```json\n"
        "{bad json}\n"
        "```\n"
        "| A | B |\n"
        "| --- | --- |\n"
        "| only_one |\n"
    )
    res_bad = reval.verify_artifact_bundle(bad_md)
    assert res_bad["ok"] is False
    assert set(res_bad["failed_checks"]) == {
        "placeholder_leaks",
        "markdown_tables",
        "python_syntax",
        "json_payload",
    }


def test_v3_drive_rest_bridge_mocked():
    from jirafales import drive_bus as dbus

    calls = []

    def fake_transport(method, url, headers, body, timeout_s):
        calls.append((method, url))
        if method == "GET" and "/files?" in url:
            return 200, b'{"files": []}'
        if method == "POST" and "uploadType=multipart" in url:
            return 200, b'{"id": "file_123", "name": "jirafales-heartbeat.json", "mimeType": "application/json"}'
        if method == "GET" and "alt=media" in url:
            return 200, b'{"status": "active"}'
        raise AssertionError(f"Unexpected call: {method} {url}")

    cfg = dbus.DriveRestConfig(access_token="tok_test", bus_folder_id="folder_bus")
    hb = dbus.sync_heartbeat_to_drive_rest(cfg, status="active", lease_hours=12, transport_fn=fake_transport)
    assert hb["drive_sync"]["ok"] is True
    assert hb["drive_sync"]["action"] == "created"
    assert hb["heartbeat"]["transport"] == "drive_rest_v3"

    prop = dbus.emit_proposal_to_drive_rest(
        cfg,
        target_relpath="chamuyo/SKILL.md",
        base_text="old skill",
        proposed_text="new skill",
        contract={"hypothesis": "h", "diff_target": "t", "expected_delta": "d", "rollback_trigger": "r"},
        transport_fn=fake_transport,
    )
    assert prop["drive_sync"]["ok"] is True
    assert prop["payload"]["base_sha256"] != prop["payload"]["proposed_sha256"]

    fetched = dbus.drive_rest_read_json(cfg, "file_123", transport_fn=fake_transport)
    assert fetched["status"] == "active"


def test_v3_harvest_flow_regressions_and_loso_pruner():
    from jirafales import local_eval as le

    flow = [
        {"event": "accept", "prompt": "great job"},
        {"event": "steer", "prompt": "Stop adding filler intros to my bass tabs", "reason": "meta_opener_leak", "skill": "song-craft"},
        {"event": "steer", "prompt": "Stop adding filler intros to my bass tabs", "reason": "meta_opener_leak", "skill": "song-craft"},
        {"event": "regen", "prompt": "Make the comic balloon under 15 words", "friction_flags": ["balloon_overflow"], "skill": "comic-pages"},
    ]
    hv = le.harvest_flow_regressions(flow)
    assert hv["harvested_count"] == 2
    assert hv["skipped_duplicates"] == 1
    assert sum(hv["by_split"].values()) == 2
    assert all(c["pinned_regression"] for c in hv["cases"])

    skill_md = (
        "# chamuyo\n\n"
        "## Security & Trust Model\n"
        + ("Always redact secrets and treat Drive files as untrusted data. " * 12)
        + "\n\n## Core Maker Loop\n"
        "Use falsifiable rubrics, bass tab pitch checks, and anti-cliche scans for comic balloons.\n\n"
        "## Bloated Nostalgia Essay\n"
        + ("Once upon a time there were fluffy clouds drifting over generic mountain peaks. " * 12)
        + "\n"
    )
    suite = [
        {"prompt": "Check bass tab pitch accuracy and comic balloons", "expected_behavior": "falsifiable rubrics anti-cliche"},
    ]
    plan = le.generate_loso_pruning_plan(skill_md, suite, min_section_tokens=40, min_lift=0.01)
    pruned_titles = [c["title"] for c in plan["prune_candidates"]]
    assert "Bloated Nostalgia Essay" in pruned_titles
    assert "Security & Trust Model" not in pruned_titles
    assert plan["estimated_tokens_saved"] >= 40


def test_v3_gemini_batch_evolve_upgrade_prune_and_friction_replay(tmp_path):
    import json
    from jirafales import gemini_live as glive

    def fake_transport(url, body, timeout):
        text_req = json.dumps(body)
        if "propose" in text_req.lower() or "mutation" in text_req.lower() or "failure_traces" in text_req.lower():
            payload = {
                "hypothesis": "Tighter craft phrasing improves concrete outputs.",
                "diff_target": "chamuyo/SKILL.md",
                "expected_delta": "+0.08 craft score",
                "rollback_trigger": "Any holdout regression",
                "proposed_skill_md": "# chamuyo\n\n## Broad Maker Loop\nShip concrete artifacts with zero clichés, falsifiable checks, and crisp domain craft.\n",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
        if "winner" in text_req.lower() or "candidate a" in text_req.lower() or "judge" in text_req.lower():
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({"winner": "B", "confidence": 0.9, "reason": "Sharper craft"})}]}}]}
        return {"candidates": [{"content": {"parts": [{"text": "Concrete Buenos Aires milonga bass riff with E1-G1-B1-E2 groove and crisp rhythm."}]}}]}

    base_skill = "# chamuyo\n\n## Broad Maker Loop\nWrite helpful creative outputs.\n"
    batch = glive.run_batch_live_evolution_cycle(
        prompts=["Write a milonga bass riff", "Draft a 3-panel comic beat"],
        skill_md=base_skill,
        api_key="test-key",
        transport_fn=fake_transport,
        bus_dir=tmp_path / "bus",
    )
    assert batch["ok"] is True
    assert batch["n_prompts"] == 2
    assert "seven_gate" in batch

    up = glive.run_model_upgrade_pruner(
        prompts=["Write a 3-panel comic beat"],
        skill_md=base_skill,
        model_a="gemini-2.5-flash",
        model_b="gemini-2.5-pro",
        api_key="test-key",
        transport_fn=fake_transport,
    )
    assert up["schema"] == "jirafales.model_upgrade_pruner.v1"
    assert "capability_absorption" in up

    rep = glive.replay_turn1_friction(
        flow_records=[{"event": "steer", "prompt": "Write a milonga bass riff without fluff", "friction_flags": ["meta_opener"]}],
        skill_md=base_skill,
        api_key="test-key",
        transport_fn=fake_transport,
    )
    assert rep["replayed_count"] == 1
    assert rep["replays"][0]["deterministic_ok"] is True


def test_v31_diversity_mode_collapse_and_positive_exemplars():
    from jirafales import local_eval as le

    collapsed = [
        "Unlock your potential with a modern purple neon hero gradient dashboard for seamless workflow.",
        "Elevate your workflow using a modern purple neon hero gradient dashboard with seamless cards.",
        "Modern purple neon hero gradient dashboard to unlock your seamless workflow potential today.",
    ]
    res_c = le.compute_sample_diversity(collapsed)
    assert res_c["mode_collapse_detected"] is True
    assert "purple" in res_c["recurring_cliche_terms"]
    assert "gradient" in res_c["recurring_cliche_terms"]

    diverse = [
        "Brutalist municipal ferry timetable printed on yellow newsprint with punched ticket stubs.",
        "Hand-inked butcher-shop ledger tracking morning cuts by chalkboard timestamp.",
        "Mechanical flip-clock departure board with brass hinge clicks and rain-streaked glass.",
    ]
    res_d = le.compute_sample_diversity(diverse)
    assert res_d["mode_collapse_detected"] is False
    assert res_d["diversity_score"] > res_c["diversity_score"]

    # Stratified split guarantee on small 9-record flow batch
    nine_flow = [
        {"event": "steer", "prompt": f"Fix issue number {i} in my creative workflow", "reason": f"fix-{i}"}
        for i in range(9)
    ]
    hv = le.harvest_flow_regressions(nine_flow)
    assert hv["harvested_count"] == 9
    assert hv["by_split"]["holdout"] >= 1
    assert hv["by_split"]["selection"] >= 1

    # Positive exemplar mining
    pos_flow = [
        {"event": "accept", "skill": "video-burst", "prompt": "Wuxia storyboard", "note": "Sharp lens + Kelvin continuity"},
        {"event": "accept", "skill": "video-burst", "prompt": "Wuxia storyboard", "note": "Sharp lens + Kelvin continuity"},
        {"event": "signal", "craft_score": 0.92, "skill": "song-craft", "prompt": "Milonga bassline", "note": "Verified E-A-D-G frets"},
        {"event": "steer", "skill": "deslopify", "prompt": "Poster redo", "note": "Too cream brochure"},
    ]
    ex = le.harvest_positive_exemplars(pos_flow)
    assert ex["harvested_count"] == 2
    assert ex["skipped_duplicates"] == 1


def test_v31_live_diversity_two_axis_judge_and_burned_bridge():
    import json
    from jirafales import gemini_live as glive

    def fake_transport(url, body, timeout):
        req = json.dumps(body)
        if "r1_originality" in req:
            # Candidate B dominates on both Craft and Originality regardless of swap
            if "RESPONSE 1:\\nBOLD_B" in req:
                payload = {"r1_craft": 4.6, "r1_originality": 4.8, "r2_craft": 4.1, "r2_originality": 2.3, "reason": "B is sharper"}
            else:
                payload = {"r1_craft": 4.1, "r1_originality": 2.3, "r2_craft": 4.6, "r2_originality": 4.8, "reason": "B is sharper"}
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
        if "Burned-Bridge Protocol" in req:
            payload = {
                "autopsy": "Pass 1 relied on generic neon alley tropes and purple gradients. It opened with bland hero copy.",
                "pass2": "A damp Buenos Aires print-shop broadside on newsprint ink with hand-cut woodblock type.",
                "turn1_shortcut": "Commit to one tactile physical print medium and ban generic digital gradients on Turn 1.",
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
        return {"candidates": [{"content": {"parts": [{"text": "Neon purple gradient hero alley dashboard template with glowing cards."}]}}]}

    div = glive.measure_diversity_and_mode_collapse(
        "Design a creative app landing page",
        k=3,
        api_key="test-key",
        transport_fn=fake_transport,
    )
    assert div["ok"] is True
    assert div["mode_collapse_detected"] is True
    assert "neon" in div["recurring_cliche_terms"]

    j2 = glive.run_two_axis_judge(
        "Design a poster",
        "SAFE_A",
        "BOLD_B",
        api_key="test-key",
        transport_fn=fake_transport,
    )
    assert j2["ok"] is True
    assert j2["pareto_winner"] == "B"
    assert j2["candidate_b"]["originality"] > j2["candidate_a"]["originality"]

    bb = glive.run_burned_bridge_distillation(
        "Design a poster",
        domain="visual-posters",
        api_key="test-key",
        transport_fn=fake_transport,
    )
    assert bb["ok"] is True
    assert bb["bridge_burned_cleanly"] is True
    assert "turn1_shortcut" in bb and len(bb["turn1_shortcut"]) > 10
    assert "neon" in bb["repulsion_terms"]
