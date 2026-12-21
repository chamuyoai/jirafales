# Jirafales v3.1 Architecture (Pure Python Stdlib + Live Gemini + Drive REST Bus)

Jirafales is the lean, headless, single-account offline evaluation and macro-evolution engine for **Chamuyo** (`v9.9.0`). As of **v3.1.0**, all legacy AWS Bedrock / Strands SDK dependencies have been stripped out—Jirafales runs on **100% Python 3.11+ standard library** plus direct **Gemini REST API** and **Google Drive REST API v3** calls.

## Core Architecture

1. **Zero-AWS Core (`21` stdlib modules)**
   - Removed `strands_engine.py`, `strands_cascade.py`, `_optional_deps.py`, `bedrock_ergo.py`, and `[aws]` extras.
   - Pure-Python `validate_bass_tab`, `run_cascade_check`, `routing_lab`, `macro_evolver`, and `strands_eval_suite` run identically offline and in stateless containers.

2. **Deterministic Artifact Verifiers (`real_evaluator.py`)**
   - `verify-artifact` (`verify_artifact_bundle`): runs `ast.parse` Python syntax checks, strict `json.loads` checks, placeholder leak detection (`[TBD]`, `[Insert ...]`, `[XX]%`), Markdown pipe-table integrity checks, and E-A-D-G bass-tab pitch verification.
   - Wired alongside `canary-check` (single binary release gate) and 5-axis deep evaluation.

3. **Closed-Loop Flow Harvesting & LOSO Auto-Pruning (`local_eval.py` & `chamuyo_local_eval.py`)**
   - `harvest-flow` (`harvest_flow_regressions`): promotes real `chamuyazos/data/flow/*.jsonl` `steer`/`regen`/`abandon`/friction events into SHA-256 deduplicated, leak-free `train`/`selection`/`holdout` eval suite cases.
   - `loso-prune` (`generate_loso_pruning_plan`): runs Leave-One-Section-Out ablation to flag `>40`-token zero-lift sections while protecting Install/Trust/Security sections.

4. **Live Gemini Engine (`gemini_live.py`)**
   - Single-case loops: `live-ab`, `live-judge` (position-swapped), `live-diff`, `live-mutate`, `live-evolve`, `live-multimodal`.
   - **v3.0 Batch & Fleet Loops**:
     - `live-batch-evolve`: mutates once, runs paired A/B across `N` prompts, judges position-swapped, and gates promotion through `stats_gate.evaluate_seven_gate` + paired bootstrap/permutation.
     - `live-upgrade-prune`: chains `live-diff` -> `drift-watch` -> `prune-crutches` -> Drive bus proposal whenever a newer Gemini model absorbs old prompt crutches.
     - `live-replay-friction`: replays real Turn-1 friction traces live against the current skill to confirm fixes hold.

5. **Google Drive Async Bus & REST Bridge (`drive_bus.py`)**
   - **Single-Account Authority Lease**: `bus/jirafales-heartbeat.json` controls whether Chamuyo defers to Jirafales proposals (`bus/inbox/optimizations/`) or trusts its local self-optimizer.
   - **Hash-Locked Proposals**: Every proposal carries `base_sha256` and `proposed_sha256`; stale or gate-failing proposals are rejected cleanly with receipts in `bus/outbox/`.
   - **Stateless REST v3 Bridge** (`drive-bus-sync`): uses `GOOGLE_DRIVE_ACCESS_TOKEN` + `JIRAFALES_DRIVE_BUS_FOLDER_ID` via `urllib.request` so stateless AI Studio / Cloud Run containers read and write `jirafales-heartbeat.json` and JSON proposals directly to Drive without a local filesystem mount.

6. **Stateless AI Studio Runtime (`ai_studio_runtime.py` + `ai_studio/`)**
   - Runs with `backup_history=False`, `vault_sync=False`, `aws_bedrock=False`, `ephemeral_ledger=True`.
   - Exposes all offline, Drive REST, and live Gemini actions over a single HTTP JSON endpoint (`POST /action`).

7. **First-Pass Creativity, Mode-Collapse Diversity & 2-Axis Pareto Judging (v3.1.0)**
   - `live-diversity` (`measure_diversity_and_mode_collapse` + `compute_sample_diversity`): samples $K$ outputs for the same prompt, computes pairwise Jaccard similarity across content tokens and opening hooks, flags mode collapse, and extracts recurring cliché terms into `chamuyo_gravity_bank.json`.
   - `live-judge-2axis` (`run_two_axis_judge`): position-swapped judge scoring **Craft/Usability** (`0–5`) and **Originality/Surprise** (`0–5`) independently with Pareto dominance (`A` | `B` | `PARETO_TRADEOFF` | `TIE`).
   - `live-burned-bridge` (`run_burned_bridge_distillation`): executes *Pass 1 → 2-line autopsy → Pass 2 rebuild* offline and distills a literal cliché-repulsion list plus a 1-line Turn-1 shortcut heuristic.
   - `harvest-exemplars` (`harvest_positive_exemplars`) + stratified `harvest-flow` splits guaranteeing `holdout >= 1` even on small flow batches.
