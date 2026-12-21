# Deploying Jirafales on Google AI Studio / Cloud Run

Jirafales runs **100% statelessly** on Google AI Studio / Cloud Run with zero third-party Python dependencies required for the deterministic engine:

- `backup_history = False` — never backs up conversation history, Postgres dumps, or archives
- `vault_sync = False` — never writes local vault trees
- `aws_bedrock = False` — never touches AWS/boto3
- `ephemeral_ledger = True` — every `/evolve` run uses an ephemeral temp ledger and returns clean JSON

## Run Locally or in Google AI Studio / Cloud Run

```bash
JIRAFALES_RUNTIME=ai_studio PORT=8080 python3 ai_studio/app.py
```

Or deploy directly to Cloud Run from the `Jirafales/` root:

```bash
gcloud run deploy jirafales \
  --source . \
  --dockerfile ai_studio/Dockerfile \
  --set-env-vars JIRAFALES_RUNTIME=ai_studio \
  --allow-unauthenticated
```

## Endpoints

- `GET /health` — confirms `profile: "ai_studio"`, `backup_history: false`, `vault_sync: false`
- `POST /eval` — body: `{"skill_md": "...", "artifacts": [...], "steer_triples": [...], "taste_matrix": {...}}`
- `POST /evolve` — body: `{"skill_md": "...", "generations": 2}` (ephemeral ledger, zero history backup)
- `POST /fuzz` — detects 54-case suite saturation and emits harder adversarial boundary cases
- `POST /ablate` — body: `{"skill_md": "..."}` (Leave-One-Section-Out ablation)
- `POST /audit-judge` — body: `{"pairwise_runs": [...]}` (Cohen's kappa, position-swap, verbosity bias)
- `POST /discover-skills` — body: `{"traces": [...], "min_cluster_size": 3}` (EvoSkill discovery)
- `POST /bus-status` — checks Drive bus `jirafales-heartbeat.json` authority (`jirafales` vs `local-self`)
