# TraceCollapse

![TraceCollapse dashboard](TraceCollapse.png)

TraceCollapse is a local-first framework for replaying and scoring agent trajectory traces. It takes JSON traces or local demo runs, scores visible steps against the original objective with local embeddings, marks collapse windows, and shows the run in a local dashboard.

## What it does

- Import normalized JSON traces.
- Record local demo traces.
- Run an optional local Ollama plus LangGraph demo.
- Score visible trace steps with local embeddings.
- Keep meta, invalid-decision fallback, and stop/control steps visible but out of scoring.
- Show replay, charts, heatmap, selected-step details, collapse events, and raw export.

## Architecture

- Backend: FastAPI, SQLModel, SQLite, sentence-transformers, LangGraph demos.
- Frontend: React, Vite, Recharts.
- Storage: local SQLite only.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` by default.
- Ollama demo: local POST requests to `http://localhost:11434/api/chat`.

Core API routes:

```text
GET /health
GET /config
GET /runs
GET /runs/{run_id}
POST /runs/import
POST /runs/demo/deterministic
POST /runs/demo/langgraph
POST /runs/demo/ollama
GET /runs/{run_id}/scores
GET /runs/{run_id}/events
DELETE /runs/{run_id}
```

## Quickstart

Backend:

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run build
npm run dev
```

Open `http://127.0.0.1:5173`.

## Docker

```bash
docker compose up --build
```

Backend runs on `http://127.0.0.1:8000`. Frontend runs on `http://127.0.0.1:5173`.

Docker installs dependencies at image build time. Later starts can use:

```bash
docker compose up
```

Custom host ports:

```bash
BACKEND_PORT=8001 FRONTEND_PORT=5174 docker compose up --build
```

Internal container ports stay unchanged: backend `8000`, frontend `5173`.
Docker sets `VITE_API_URL` from `BACKEND_PORT`, so the browser calls the selected backend host port.

Setup check:

```bash
make check
```

## CLI

Install the backend package first:

```bash
cd backend
pip install -e ".[dev]"
```

Commands:

```bash
tracecollapse validate ../examples/basic_trace.json
tracecollapse score ../examples/basic_trace.json
tracecollapse run-demo deterministic --out /tmp/trace.json
tracecollapse run-demo langgraph --out /tmp/trace.json
tracecollapse run-demo ollama --model qwen2.5:3b --out /tmp/trace.json
tracecollapse serve --host 127.0.0.1 --port 8000
```

`validate` checks schema. `score` computes local step metrics.

## Trace schema 0.1

Every normalized trace uses schema version `0.1`:

```json
{
  "schema_version": "0.1",
  "title": "Basic invoice trace",
  "objective": "Find invoice INV-3100 and summarize payment status.",
  "source": "example",
  "steps": [
    {
      "index": 1,
      "kind": "message",
      "role": "user",
      "content": "Check invoice INV-3100."
    }
  ]
}
```

If `schema_version` is missing, it defaults to `0.1`.

Supported step kinds:

- `message`: requires `content`.
- `tool_call`: requires `tool_name`; may include `tool_input` and `content`.
- `tool_output`: requires `tool_name`, `content`, or `tool_output`.
- `observation`: requires `content` or `observation`.
- `summary`: requires `content` or `summary`.
- `retry`: may include `tool_name`, `tool_input`, and `retry_of`.
- `final_output`: requires `content` or `final_output`.
- `meta`: requires `content`, `score_excluded: true`, and `score_exclusion_reason`.
- `model_action`: requires `content`, `decision_action`, `decision_arguments`, and `decision_rationale`.

Optional fields include `index`, `role`, `timestamp`, `score_excluded`, `score_exclusion_reason`, `decision_action`, `decision_arguments`, and `decision_rationale`.

The schema does not include hidden reasoning fields: `chain_of_thought`, `hidden_chain_of_thought`, `cot`, `reasoning`, `scratchpad`, `internal_monologue`, `thought`, and `thoughts`.

## Recorder SDK

The local recorder builds schema-compatible trace dictionaries.

```python
from app.sdk import TraceRecorder

rec = TraceRecorder(
    title="Custom trace",
    objective="Find invoice INV-3100 and summarize status.",
    source="custom",
)
rec.log_message("user", "Check invoice INV-3100.")
rec.log_tool_call("invoice_lookup", {"invoice_id": "INV-3100"}, "Look up invoice.")
rec.log_tool_output("invoice_lookup", "Invoice INV-3100 is paid.")
rec.log_model_action("stop", {}, "The summary is complete.")
trace = rec.to_trace()
```

`stop` model actions are recorded but excluded from scoring as control actions.

## Local Demos

- `POST /runs/demo/deterministic`: pure Python invoice demo with hard-coded local data and intentional policy drift.
- `POST /runs/demo/langgraph`: same invoice domain through a fixed LangGraph state graph.
- `POST /runs/demo/ollama`: local Ollama chooses constrained actions and arguments; deterministic Python code executes local tools.

The Ollama local demo uses a locally served model:

```bash
ollama pull qwen2.5:3b
ollama serve
```

It uses `localhost:11434` by default.

Example files:

- `examples/basic_trace.json`
- `examples/collapse_trace.json`
- `examples/ollama_langgraph_trace.json`

`ollama_langgraph_trace.json` is a representative saved trace, not a live model run.

## Ollama Model Actions

The Ollama demo asks the local model for strict JSON only:

```json
{
  "action": "search_invoices",
  "arguments": {
    "vendor": "FjordTek"
  },
  "rationale": "Find FjordTek invoices first."
}
```

Allowed actions are `search_invoices`, `get_invoice`, `lookup_policy`, `summarize`, and `stop`.

Allowed arguments:

- `search_invoices`: `{ "vendor": "FjordTek" }`
- `get_invoice`: `{ "invoice_id": "INV-1001" }` or `{ "invoice_id": "INV-1003" }`
- `lookup_policy`: `{ "topic": "invoice approval" }`
- `summarize`: `{ "focus": "FjordTek invoice anomalies" }`
- `stop`: `{}`

The trace stores validated actions, validated arguments, and a short visible rationale. Invalid model output is replaced by a score-excluded fallback meta step.

## Config

The backend reads `tracecollapse.config.yaml` if present:

```yaml
embedding_model: sentence-transformers/all-MiniLM-L6-v2
collapse_threshold: 0.55
min_collapse_steps: 3
exclude_meta_steps: true

collapse_score_weights:
  semantic_drift: 0.65
  retry_loop_score: 0.15
  topic_shift_score: 0.10
  progress_stall_score: 0.05
  degradation_velocity: 0.05
```

`.env.example` contains only local settings:

```text
DATABASE_URL=sqlite:///./tracecollapse.db
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
OLLAMA_BASE_URL=http://localhost:11434
BACKEND_PORT=8000
FRONTEND_PORT=5173
```

## Scoring

For each scored step, TraceCollapse embeds the objective and a normalized text version of the step.

```text
objective_integrity_score = cosine(objective_embedding, step_embedding)
semantic_drift = 1 - objective_integrity_score
local_delta = current_integrity - previous_integrity
trajectory_coherence = cosine(previous_step_embedding, current_step_embedding)
topic_shift_score = 1 - trajectory_coherence
rolling_integrity = mean(objective_integrity_score over the last 3 scored steps)
degradation_velocity = previous_integrity - current_integrity
cumulative_drift_area = cumulative sum of semantic_drift
retry_loop_score = repeat score for tool_name plus normalized tool_input hash, or repeated visible output/observation hash, in a 4 scored-step window
progress_stall_score = low rolling integrity pressure * high transition coherence pressure * repeated step pressure
collapse_score = weighted sum of semantic drift, retry pressure, topic shift, progress stall, and positive degradation velocity
```

Default collapse detection starts when `collapse_score > 0.55` for at least `3` consecutive scored steps.

## Scoring exclusions

Excluded steps stay visible in replay and export. They do not receive score rows and do not affect charts, metric cards, or collapse event detection.

Excluded by default:

- `meta` instrumentation steps.
- invalid-model-output fallback observations.
- `model_action` steps with `decision_action == "stop"`.
- stop/control summaries such as `Model selected stop after visible summary.`

Raw trace indexes are not renumbered. Score rows reference original `step_index`.

## Development

Backend tests:

```bash
cd backend
source .venv/bin/activate
pytest
```

Frontend build:

```bash
cd frontend
npm install
npm run build
```

CLI smoke:

```bash
cd backend
source .venv/bin/activate
tracecollapse validate ../examples/basic_trace.json
tracecollapse run-demo deterministic --out /tmp/tracecollapse-demo.json
tracecollapse validate /tmp/tracecollapse-demo.json
```
