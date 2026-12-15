# API Specification (Phase 1.1)

All request and response bodies are the Pydantic models in `src/aimd/contracts.py`.
Errors use HTTP status codes with a body of `{"error": JobError}` (`code`, `message`, `hint`).

## Topology

```
Browser UI (frontend/, Vite dev server :5173, proxies /api)
      │
      ▼
API backend  aimd.api   (FastAPI, :8000)   ── ExperimentStore (aimd.storage, SQLite file data/aimd.db)
      │  WorkerClient (HTTP)
      ▼
GPU worker   aimd.worker (FastAPI, :8001)  ── one resident model, jobs run one at a time
```

Rules that apply everywhere:
- **Tokenize once** (ADR-001 obs. 6). The first job on an experiment returns `repro.input_token_ids`. The API stores them on the experiment and sends them as `JobRequest.input_token_ids` on every later job. The worker must use them when present.
- **Attribution values are estimates.** Edge weights are never presented as validated causal effects (PRD §10.5).
- **Never modify model weights.** Interventions are hooks on a forward pass.

---

## Worker API (`aimd.worker`, default `http://localhost:8001`)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok"}` |
| GET | `/capabilities` | | `WorkerCapabilities` |
| POST | `/fit-check` | `FitCheckRequest` | `FitCheckResponse` |
| POST | `/jobs` | `JobRequest` | `JobInfo` (status `queued`), 202 |
| GET | `/jobs/{job_id}` | | `JobInfo` |
| GET | `/jobs/{job_id}/result` | | `JobResult` JSON; 409 if not succeeded |
| POST | `/jobs/{job_id}/cancel` | | `JobInfo` |
| GET | `/jobs/{job_id}/activations` | `?component&layer&positions&summary` | `ActivationView` (below) for a succeeded `capture_activations` job |

Behavior:
- Jobs run **one at a time** in a background thread. The model and transcoders load lazily on the first job and stay resident. If a job asks for a different `LoadConfig`, the worker unloads and reloads.
- Before loading, the worker runs `aimd.fitcheck.check` against its own capabilities. If it doesn't fit, the job fails with `ErrorCode.does_not_fit` and the fit-check suggestions in `hint`. A CUDA OOM is caught and reported as `ErrorCode.out_of_memory`.
- Every succeeded job carries `ReproMetadata`.
- Capture files (Parquet, `aimd.activations.write`) live on the **worker's** disk, which may be a remote machine, so the worker serves them through `/jobs/{job_id}/activations` and the API proxies that endpoint. The browser never reads the Parquet file.
- `WORKER_DRY_RUN=1` runs a fake runtime (no torch/GPU) that returns well-formed results, for API/UI development and tests.

## Backend API (`aimd.api`, default `http://localhost:8000`, all under `/api`)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | | `{"status": "ok", "worker": "ok" \| "unavailable"}` |
| GET | `/api/models` | | `{"models": [ModelSpec], "transcoder_sets": [TranscoderSetSpec]}` from the registry |
| GET | `/api/worker` | | `WorkerCapabilities`, or 503 with `worker_unavailable` |
| POST | `/api/fit-check` | `FitCheckRequest` | `FitCheckResponse` (computed locally from the worker's capabilities) |
| POST | `/api/experiments` | `ExperimentCreate` | `Experiment`, 201. Validates model/transcoder against the registry (400 `incompatible_assets` / `unsupported_model`) |
| GET | `/api/experiments` | `?limit&offset` | `[Experiment]` newest first |
| GET | `/api/experiments/{id}` | | `{"experiment": Experiment, "jobs": [JobInfo]}` |
| PATCH | `/api/experiments/{id}` | `ExperimentUpdate` (see below) | `Experiment` |
| POST | `/api/experiments/{id}/jobs` | `{"params": JobParams}` | `JobInfo`, 202. The API builds the `JobRequest` (load from the experiment, token ids if known) |
| GET | `/api/jobs/{job_id}` | | `JobInfo`. Refreshes from the worker while not finished, persists, and stores token ids on the experiment when first returned |
| GET | `/api/jobs/{job_id}/result` | | `JobResult` JSON. Cached in storage after the first fetch |
| GET | `/api/jobs/{job_id}/activations` | `?component&layer&positions&summary` | `ActivationView`, proxied from the worker (not cached) |
| GET | `/api/experiments/{id}/graphs` | | Saved attribution graphs for the experiment, newest first, each with its job id and what it explains (`target_mode` `auto` or `chosen`, targets) |
| GET | `/api/jobs/{job_id}/graph/neighbours` | `?node&direction=in\|out&limit=1..200 (25)&offset` | `{total, offset, limit, edges, nodes}`: connections of `node` that the displayed graph left out, strongest first, from the graph's saved reserve. 404 for graphs built before reserves were saved; 409 if the job's result hasn't been fetched yet |

### Experiment record (PRD §9.5)

`Experiment` carries the research record alongside the prompt and configuration:

```jsonc
{
  "id": "…", "title": "…", "prompt": "…", "load": {…}, "input_token_ids": [1, 2], "created_at": "…",
  "notes": "free text",                  // or null
  "hypothesis": "A France feature drives ' Paris'",   // or null
  "expected_result": "Ablating it lowers p(' Paris')", // or null
  "observed_result": "p dropped from 0.62 to 0.08",   // or null
  "validation_status": "untested"       // "untested" | "supported" | "refuted" | "inconclusive"
}
```

`POST /api/experiments` (`ExperimentCreate`) also accepts the optional `hypothesis`, `expected_result`, `observed_result` (default null) and `validation_status` (default `"untested"`).

`PATCH /api/experiments/{id}` takes an `ExperimentUpdate`: any subset of `title`, `notes`, `hypothesis`, `expected_result`, `observed_result`, `validation_status`. Only the fields present in the body change; a text field sent as `null` is cleared. Returns the updated `Experiment`.

```json
{"hypothesis": "…", "validation_status": "supported"}
```

Errors: 422 `invalid_request` for an empty body `{}`, an unknown field (including `prompt` and `load`, which are immutable), `validation_status` that is `null` or not one of the four values; 404 `not_found` for an unknown experiment. `{"notes": …}` alone still works as before.

Existing SQLite databases are upgraded on start-up: missing columns are added with `ALTER TABLE` (existing rows get null text fields and `"untested"`).

### Activation inspector (`/jobs/{job_id}/activations`, `/api/jobs/{job_id}/activations`)

Query parameters (same on worker and API):

| Param | Default | Meaning |
|---|---|---|
| `component` | `resid_pre` | `resid_pre`, `mlp_in`, `mlp_out`, `attn_out` or `logits` (logits use layer `-1`) |
| `layer` | all captured layers | One layer index |
| `positions` | all positions | Comma-separated token positions, e.g. `1,2` |
| `summary` | `true` when `layer` is omitted, else `false` | `true` omits the raw `values` vector from every row, to keep payloads small |

Response (`ActivationView`). These are **measured** activations (PRD §10.5), not estimates:

```jsonc
{
  "component": "resid_pre",
  "layers": [0, 1, 2],                 // every layer captured for this component
  "tokens": ["<|bos|>", "The", " capital"],
  "rows": [                            // one per (layer, position), sorted by layer then position
    {"layer": 0, "position": 1, "token": "The",
     "norm": 12.3, "mean": 0.01, "std": 0.4,           // L2 norm, mean and std over the hidden dimension
     "top": [{"dim": 87, "value": -3.2}],              // top 16 dimensions by |value|
     "values": [0.1, -0.2]}                            // full vector; omitted when summary=true
  ]
}
```

Errors: 404 `not_found` (unknown job; the API returns 404 `worker_lost_job` when it knows the job but the worker no longer does), 409 `invalid_request` (not a `capture_activations` job, or not succeeded), 400 `invalid_request` (unknown component, a layer or position that was not captured, unparsable `layer`/`positions`). The API relays the worker's 400 errors unchanged and maps an unreachable worker to 503 `worker_unavailable`.

The configuration comes from environment variables: `AIMD_WORKER_URL` (default `http://localhost:8001`) and `AIMD_DB_URL` (default `sqlite:///data/aimd.db`).

### Attribution graphs

`AttributeParams` takes `target_tokens` (strings, each must be exactly one token, usually with a leading space) and/or `target_token_ids`; together at most 10. With neither, the worker explains the most likely next tokens (up to 95% of the probability, at most 10). A string that splits into several tokens fails with 400 `invalid_request` before any GPU work.

The worker returns the displayed graph (at most 200 feature nodes and 3,000 edges) plus a **reserve**: every edge that survived `prune_graph` but was cut by those caps, and each surviving node's 10 strongest incoming and outgoing edges from the full adjacency matrix, capped at 50,000 edges. The API stores the reserve separately (`<job_id>.graph-reserve`) on the first result fetch and strips it from `/api/jobs/{job_id}/result`; the `pruning` dict records the rule and counts. Semantics: [ADR-003](../PRD_and_Documentation/ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md).

### Interventions

`InterveneParams` `{prompt, interventions: [{layer, position, feature, value}], freeze_attention=true, constrained_layers?, generation?}` runs a real forward pass with the listed feature activations replaced (circuit-tracer `feature_intervention`). `InterveneResult` gives the baseline and modified top-k next tokens, their KL divergence, optional generated text, and echoes `interventions` and `generation` so saved runs can be matched to a feature. Generating text re-runs the full model per token (no KV cache): about 25 s per token on the RTX 2060 with lazy transcoders.
