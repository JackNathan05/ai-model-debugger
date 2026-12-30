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
| POST | `/jobs/{job_id}/cancel` | | `JobInfo`. A queued job is `cancelled` at once. A running one is still `running` here, with the message `stopping`, and becomes `cancelled` at its next check |
| GET | `/jobs/{job_id}/activations` | `?component&layer&positions&summary` | `ActivationView` (below) for a succeeded `capture_activations` job |

Behavior:
- Jobs run **one at a time** in a background thread. The model and transcoders load lazily on the first job and stay resident. If a job asks for a different `LoadConfig`, the worker unloads and reloads.
- With `python -m aimd.worker`, jobs are also kept in `data/worker_jobs/` (a dry run uses `worker_jobs_dry_run/`). After a restart the queued ones run, in order; the one that was running is `failed` with `worker_lost_job` and is not repeated by itself; finished results can still be fetched. The newest 200 finished jobs are kept. Only one worker can use a folder; a second one logs a warning and works from memory.
- At most 100 jobs can be queued; one more is refused with 429 `limit_reached`.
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
| GET | `/api/jobs/{job_id}/result` | | `JobResult` JSON. Saved as soon as a status read sees that the job finished, so it outlives the worker; else on the first fetch. Intervene results are enriched once (evidence, out-of-range, reproduction; see Interventions) |
| POST | `/api/jobs/{job_id}/cancel` | | `JobInfo`: cancels a queued job at once and asks a running one to stop (poll it until it is `cancelled`; it keeps its result if it finishes first). A finished job is returned unchanged. 409 only when the worker is an older version that cannot stop a running job |
| POST | `/api/jobs/{job_id}/reproduce` | | `JobInfo`, 202: re-runs an intervene job with the same params, experiment, load and token ids, with `reproduces_job_id` set. 400 for other job types, 404 for unknown jobs |
| GET | `/api/jobs/{job_id}/activations` | `?component&layer&positions&summary` | `ActivationView`, proxied from the worker (not cached) |
| GET | `/api/experiments/{id}/graphs` | | Saved attribution graphs for the experiment, newest first, each with its job id and what it explains (`target_mode` `auto` or `chosen`, targets) |
| GET | `/api/jobs/{job_id}/graph/neighbours` | `?node&direction=in\|out&limit=1..200 (25)&offset` | `{total, offset, limit, edges, nodes}`: connections of `node` that the displayed graph left out, strongest first, from the graph's saved reserve. 404 for graphs built before reserves were saved; 409 if the job's result hasn't been fetched yet |
| GET | `/api/experiments/{id}/circuits` | `?all_prompts=false` | `{circuits, n_prompts, patterns}`: saved circuits, newest first, each with the best evidence level a test of it reached. With `all_prompts=true`, also those of other experiments on the same model and feature set, and `patterns`: features in the circuits of two or more prompts (see Circuits) |
| GET | `/api/experiments/{id}/plans` | | `{plans, tally, notes, max_open}`: suggested experiments, each with its state and, once finished, its results next to its prediction (see Suggested experiments) |
| POST | `/api/experiments/{id}/plans` | `{suggest_job_id}` | Same as above, 201: saves what a finished `suggest` job found as suggestions. Runs nothing |
| PATCH | `/api/plans/{id}` | `{min_change?, control_seed?}` | The changed plan. 409 once it is no longer waiting |
| POST | `/api/plans/{id}/approve` | `{fingerprint}` | The plan, 202: locks it and starts its tests. 409 if it changed since that fingerprint, or was already approved |
| POST | `/api/plans/{id}/dismiss`, `/api/plans/{id}/restore` | | The plan |
| GET | `/api/plans/{id}/report` | `?format=html\|md` | The validation report of one experiment that was run |
| GET | `/api/plans/{id}/prompts` | | `{prompts, min, max}`: other prompts with a graph, for checking a supported result. 409 if it is not supported |
| POST | `/api/plans/{id}/across` | `{experiment_ids}` | The list, 201: one new suggestion that repeats the test on 5 to 10 prompts. Runs nothing |
| POST | `/api/plans/{id}/variants` | `{kind: "amplify" \| "other_words"}` | The list, 201: more tests of the same feature |
| DELETE | `/api/experiments/{id}` | | `{"deleted": true, "experiment_id", "jobs_deleted", "worker_files_deleted"}`. Removes the experiment, its jobs and their stored files. 409 while any of its jobs is queued or running, 404 for unknown experiments (see "Experiment data") |
| GET | `/api/investigations` | | `{investigations, consent, claude_model}` (see Investigations) |
| POST | `/api/investigations` | `{question, use_claude, consent, share_saved}` | The investigation, 201. Refused when `use_claude` is set without `consent` |
| GET | `/api/investigations/{id}` | | The investigation with its steps, tests, limits used, and what it waits for |
| POST | `/api/investigations/{id}/setup` | the setup, `use_rule?` | Locks the setup and starts. 409 once locked. `unattended` approves every test within the limits in advance; `other_prompts` (5 to 9, only with `unattended`) are used for the check on other prompts |
| POST | `/api/investigations/{id}/decide` | `{step}` and one of `approve` (`{plan_id: fingerprint}`), `prompts`, `skip`, `answer`, `do` | Answers what it waits for. 409 if that is no longer the question |
| POST | `/api/investigations/{id}/continue`, `/stop`, `/replay` | | Goes on after a pause; ends it and its jobs; repeats the same choices without Claude (201) |
| DELETE | `/api/investigations/{id}` | | 204, once it has ended. Its experiments stay |
| GET | `/api/investigations/{id}/report` | `?format=html\|md` | Its report |
| GET | `/api/experiments/{id}/report` | `?format=html\|md` (`html`) | The experiment report as a download (`Content-Disposition: attachment`), built from saved results only |
| GET | `/api/experiments/{id}/export` | `?activations=true\|false` (`false`) | A zip of the experiment, its jobs, saved results and the report in both formats |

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

**Record gating (ADR-004 decision 7).** Setting `validation_status` to `"supported"` returns 409 `invalid_request` ("Mark a hypothesis Supported only after an intervention reaches evidence level 2 …") unless one of the experiment's intervene jobs has `evidence.level >= 2` (results not yet fetched are fetched and enriched for the check). Other statuses are not gated, an experiment already stored as `"supported"` keeps it, and `POST /api/experiments` is not gated.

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

The configuration comes from environment variables: `AIMD_WORKER_URL` (default `http://localhost:8001`), `AIMD_DB_URL` (default `sqlite:///data/aimd.db`), `AIMD_UI_DIR` (default `frontend/dist` in the repository), `AIMD_MAX_JOBS_PER_EXPERIMENT` (default 200: the most jobs one experiment can start over its whole life; one more is refused with 409 `limit_reached`, and an experiment suggestion can only be approved when all its tests fit) and `AIMD_DATA_DIR` (default: the folder that holds the results directory, i.e. `data/`).

### Collecting a feature's firings (`collect_firings`, ADR-007)

A worker job that is not part of an experiment: `POST /api/experiments/{id}/jobs` refuses it with 400.
The API starts it from `POST /api/dictionary/{set}/features/{layer}/{feature}/firings` and sends the
corpus texts' token ids in `params.contexts`, because the worker may be on another machine. The result
lists `[context, position, activation]` for each feature, with positions counting the prefix token.
ReLU and JumpReLU transcoders are supported. Routes: [feature-dictionary.md](feature-dictionary.md).

### Attribution graphs

`AttributeParams` takes `target_tokens` (strings, each must be exactly one token, usually with a leading space) and/or `target_token_ids`; together at most 10. With neither, the worker explains the most likely next tokens (up to 95% of the probability, at most 10). A string that splits into several tokens fails with 400 `invalid_request` before any GPU work.

The worker returns the displayed graph (at most 200 feature nodes and 3,000 edges) plus a **reserve**: every edge that survived `prune_graph` but was cut by those caps, and each surviving node's 10 strongest incoming and outgoing edges from the full adjacency matrix, capped at 50,000 edges. The API stores the reserve separately (`<job_id>.graph-reserve`) on the first result fetch and strips it from `/api/jobs/{job_id}/result`; the `pruning` dict records the rule and counts. Semantics: [ADR-003](../PRD_and_Documentation/ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md).

### Circuits

Semantics: [ADR-008](../PRD_and_Documentation/ADRs/ADR-008%20Circuit%20Definition%20and%20Discovery.md). A `circuit` job reads the full graph the worker saved for an attribute job and picks the features that carry the most influence on one output token. It runs on the CPU and never loads the model. The same graph and settings always give the same circuit.

**Request** (`CircuitParams`): `graph_job_id` (an attribute job of the same experiment), `target_token_id` (`null` = the graph's most likely output), `size` (1 to 64, default 20), `exclude_broad` (400 if the feature set has no example texts, since broad features are then unknown), and `exclude[]` of `{layer, feature}`, used to find an alternative. The API fills `broad` and `input_tokens`. If the worker no longer has the graph file, build the graph again.

**Result** (`CircuitResult`): `features[]` (`importance` = throughput, `influence`, `traceable`, `net`, `direct`, `broad`), `groups[]` (same word, connection cosine at least 0.5), `edges[]`, `pathways[]` (`share`, `sign`, `n_features`, `in_circuit`), `share_carried` and `share_direct` (of the influence features can explain), `share_unexplained` (of everything), and the graph's scores.

**Testing one:** an intervene job with `circuit_job_id` set, suppressing exactly that circuit's features; anything else is a 400. The API sets the target token and `control_match: "loose"` (ADR-004 Amendment 2), and ignores any `control_match` a client sends. The result carries `control_quality` (`within_half`, `same_layer`, `total_activation`).

### Stronger tests of a circuit, words and changed texts

Semantics: [ADR-016](../PRD_and_Documentation/ADRs/ADR-016%20Advanced%20Circuits.md), [ADR-017](../PRD_and_Documentation/ADRs/ADR-017%20Cross-Model%20Comparison.md) and
[ADR-019](../PRD_and_Documentation/ADRs/ADR-019%20Autonomous%20Research.md). All run on the model. `GET /api/jobs/{id}/reading` turns a finished one into fixed words; no request can change them.

| Job `kind` | Main fields | What it measures |
|---|---|---|
| `alone` | `features[]`, `controls` | Every other active feature is switched off |
| `elsewhere` | `features[]`, `others[]` | "Needed" and "enough" on this prompt and up to 10 others |
| `interact` | `a[]`, `b[]` | Two groups switched off apart and together, in log-odds |
| `heads` | `feature`, `top` | How much of a feature's connection to the answer each attention head carries, then the strongest heads held fixed in the model |
| `words` | `graph_job_id`, `per_piece` | For each word: what the graph finds there, switched off together |
| `swaps` | `groups[]` of texts | How likely the same answer is when the text is changed. Nothing is switched off |

### Feature quality and comparisons

`GET /api/feature-quality` returns `config/feature_quality.json`, by feature set. `GET /api/watch` and `GET /api/comparisons` list what the commands `aimd.watch` and `aimd.compare` saved;
`/{id}` returns one, `DELETE` removes it. `POST /api/watch/{id}/marks` (`layer`, `feature`, `mark`: `expected`, `not_important` or `null` to take it back, `reason`) keeps every earlier mark.

### Suggested experiments

Semantics: [ADR-009](../PRD_and_Documentation/ADRs/ADR-009%20Experiment%20Generation%20and%20Approval.md). A `suggest` job (`graph_job_id`, `target_token_id`) reads a saved graph on the CPU, without the model, and returns up to 20 candidate features with their influence, the features each one feeds, and how many similar features exist as controls. The API turns that into plans from fixed templates: `needed`, `circuit`, `contributes`, `direct`, `two_prompts`, `unexpected`, `together`, `swap`, and on request `amplify` and `across`. `swap` needs another prompt of the same shape (as many tokens, at least half of them the same) with another answer and a saved circuit. Up to 10 more such prompts, each with an answer of its own, are used as comparisons.

**A plan's `spec`** holds the hypothesis, features, exact intervene jobs (`tests[]`, at most 10; `confirm[]`, the same at half strength; for `swap` followed by 10 jobs, one per random set from the source prompt), `source_experiment_id` (`swap`: the prompt whose circuit is put in), `min_controls` (comparisons needed per test: 5 at the tested word, or 4 for `across`; 10 for a whole circuit), `template_version` (3 = judged by ADR-010 Amendment 1, 4 = Amendment 2, 5 = Amendment 3, 6 = Amendment 4, 7 = Amendment 5), `watch`, `prediction` (`direction`, `min_change`, `beats_controls`, `text`), `if_not`, `rival`, `rival_ruled_out`, `why_suggested` and `checks`. `fingerprint` is a hash of the spec. After approval nothing in it can change.

**Status:** `suggested`, `approved`, `dismissed`, or `known` (the same test had already been run by hand). `state` adds `queued`, `running`, `done` and `failed`. A failed plan can be approved again.

**`outcome`** compares results with the prediction: `parts[]` of `{text, met, measured}` (`met: null` = this test could not check it; for `across` each part is a prompt, and `null` = open), `all_met`, `evidence_level`, `evidence_label`, and `answer` (`before`, `moved`, `fixed`: the answer's probability, its change, and its change with attention fixed). `tally` counts all approved plans, including those that failed their prediction.

**Second run ([ADR-010](../PRD_and_Documentation/ADRs/ADR-010%20Causal%20Evidence%20Standards.md)):** when a first test passes and no safeguard failed, the API starts its `confirm` job by itself the next time the plan is read (the app reads it every 2 seconds while something runs). It is part of what was approved. `confirm_job_ids` lines up with `confirm`; `""` means not started. If the worker cannot be reached, the plan stays `queued` and the next read tries again. For `swap` the same step also starts the comparison circuits. Its half-strength run is shown but does not affect the verdict.

**`verdict`** (`null` for `known` plans): `{id, label, reasons, conclusion, checks, rival, against_graph}`. `id` is `supported`, `partial`, `not_supported`, `inconclusive` or `invalid`. `checks[].status` is `passed`, `failed`, `partly`, `warning`, `skipped` or `not_possible`. The rules are in `src/aimd/api/verdicts.py`. For `across`, `prompts` has `supported`, `open`, `tested`, `needed` and `moved[]` (per prompt: `answer`, `before`, `moved`, and `says`: `true` = yes, `false` = no, `null` = open). There is no score, and no request can change a verdict. `tally.verdicts` counts them. `outcome.interaction` compares two features switched off together with the sum of each alone.

**Limits:** 10 waiting, 8 per search, 2 per feature, 20 features per test. There is no way to approve several plans in one call.

### Investigations

Semantics: [ADR-011](../PRD_and_Documentation/ADRs/ADR-011%20Research%20Agent%20Architecture.md). `status` is `running`, `waiting`, `paused`, `stopped` or `finished`. `chooser` is `rule`, `claude` or `replay`. `waiting.kind` is `setup`, `round`, `prompts`, `question`, `wrong_answer` or `explanations`; `waiting.step` must be sent back with the decision. `steps` only grows: every choice with its options and reason, every text sent to Claude, and every job started. `conclusion.kind` (`repeated`, `found`, `lead`, `none`, `not_enough`) follows from the verdicts, and no request can change it. Experiments it makes carry `investigation_id`.

With `setup.compare` the investigation lets explanations compete (ADR-019). `waiting.candidates[]` lists what can be tested, with the changed texts each would use; `decide` takes 2 or 3 of them as `explanations`.
The step `locked` holds what each expects of every test, before the first one runs. `rivals` in the answer has the tests, results and `verdict`. `conclusion.kind` is then `favoured`, `favoured_here`,
`undecided`, `contradict` or `none_of_these`. `earlier[]` names finished work on the same model and prompt; it never counts as evidence.

### Projects, notes and project files

Semantics: [ADR-012](../PRD_and_Documentation/ADRs/ADR-012%20Research%20Workspace%20and%20Data.md).

| Endpoint | What it does |
|---|---|
| `GET, POST /api/projects`, `GET, PATCH, DELETE /api/projects/{id}` | Projects. Deleting one keeps its contents, except with `?contents=true` for a project that came from a file |
| `POST /api/projects/move` | Move investigations and experiments into a project, or into none |
| `GET, POST /api/notes`, `PATCH, DELETE /api/notes/{id}` | Notes on a project, investigation, experiment, graph, feature or circuit |
| `GET /api/compare?ids=a,b` | 2 to 4 investigations side by side, from saved verdicts |
| `GET /api/projects/{id}/report?format=html\|md` | Project report |
| `GET /api/projects/{id}/file/contents` | What the project file would contain, and what blocks saving it |
| `GET /api/projects/{id}/file?notes=&captures=` | The project file (zip) |
| `POST /api/projects/open` | Open a project file. The body is the raw zip. A bad file is refused as a whole |
| `GET /api/investigations/{id}/setup-file`, `POST /api/setup-file` | Save and open a setup without results |
| `GET /api/investigations/{id}/replay-check` | Differences in GPU, model and software before repeating |
| `GET /api/storage`, `POST /api/storage/delete-big` | Space per project; delete full graphs and captures |

Work that came from a file is read-only: requests that would change it are refused.

### Interventions

Semantics: [ADR-004](../PRD_and_Documentation/ADRs/ADR-004%20Intervention%20Semantics%20and%20Evidence.md). An intervention sets one transcoder feature at one layer and prompt token to an absolute target value, by adding `(target − current) × decoder vector` to that layer's MLP output (circuit-tracer `feature_intervention`); the rest of the pass is the real model. Weights are never written; hooks are scoped to the job and a failed job leaves none behind.

**Request** (`InterveneParams`):

| Field | Default | Meaning |
|---|---|---|
| `interventions[]` | (1 to 64) | `{layer, position, feature, op?, value, scale?, source?}` |
| `op` | `null` | `suppress` (target 0), `scale` (target = `scale` × the feature's clean activation at that token; 0 stays 0), `set` (target = `value`), `patch` (target = the same feature's clean activation at `source.position`, on this prompt or on `source.experiment_id`'s prompt). `null` = legacy: `value` is the target |
| `source` | | `{experiment_id?, position}`. The API fills `token_ids` from the source experiment; it must exist, use the same model and transcoder set, and have been run at least once (else 400 `invalid_request`) |
| `modes` | `null` | `["frozen", "free"]` = attention patterns fixed / free; each listed mode is one run. `null` = legacy: one run with `freeze_attention` |
| `generation`, `generation_modes` | `null`, `["free"]` | Generated text (re-runs the full sequence per token, no KV cache), only for the listed modes |
| `target_token_id` | baseline top-1 | Token whose probability change is measured (read from the full distribution) |
| `controls`, `control_seed` | `0`, `0` | Random comparisons (attention free): each one swaps every intervened feature for a different feature at the same token, in the same layer or up to 2 layers away (nearest first), with a strength within ±50% of the target's, and applies the same relative change. Strength = clean activation × length of the decoder vector. Features that cannot reach what is measured are left out (ADR-010 Amendment 4). Repeats and plans locked earlier (`control_match: "close"`) keep the old rule: same layer, activation within ±50%, same token first, then others. If fewer can be matched, as many as possible run and `controls_note` says why |
| `control_graph_job_id` | none | A graph of this prompt. The 10 features it rates highest for the target token are not used as controls (ADR-010 Amendment 2), and `controls_left_out` lists those that could have been. The worker needs that graph's saved file |
| `capture_changes` | `true` | Report the 20 non-intervened features whose activation changed most (later-or-equal layers, positions ≥ the earliest intervened one) |
| `watch[]` | `[]` | Up to 20 `{layer, position, feature}` whose activation is recorded in every run and every control, as `watched[]` of `{layer, position, feature, before, after}`. They cannot also be intervened on |
| `reproduces_job_id` | `null` | Set by `POST /api/jobs/{id}/reproduce` |

Out-of-range layer/token/feature, a patch source token past the end of its prompt, or a target token outside the vocabulary fail with `invalid_request`.

**Result** (`InterveneResult`): `target_token` (with its baseline probability); `runs[]`, one per mode: `{mode, baseline_top_k, modified_top_k, kl_divergence, target_prob_before, target_prob_after, delta_target_prob, generated_text?, changed_features[], seconds}`; `applied[]`: `{intervention (value = the target actually applied), original_activation, location ("MLP output, layer L, token t"), reference_max, out_of_range}`; `controls[]`: `{interventions, original_activations, delta_target_prob, kl_divergence}`; `controls_note`; `out_of_range`; `evidence`; `reproduction`. The legacy top-level fields (`freeze_attention`, `baseline_top_k`, `modified_top_k`, `kl_divergence`, `generated_text`) are copied from the first run, and `interventions`/`generation` echo the request. Results saved before ADR-004 have no `runs` and are served unchanged.

**API enrichment** (on the first fetch, saved with the result):
- `applied[i].reference_max` = the feature's corpus maximum from the feature dictionary (`null` without stats); `out_of_range` = target < 0 or target > `reference_max`; `result.out_of_range` = any.
- `evidence.graph_direction`: the newest saved attribution graph of the experiment whose logit targets include the measured token. The edge from each intervened feature node to that token's logit node is looked up in the displayed edges, then in the saved reserve. Prediction = Σ edge_weight × (target − original) / original (edge weights are activation-scaled, so this is the graph's linear estimate of the logit change). `agrees` if its sign matches the measured `delta_target_prob`, else `disagrees`; `not_in_graph` if no such edge; `no_graph` if no graph explains the token.
- `evidence` (measured on the free run, else the frozen one). Thresholds are provisional:

| Level | Rule | `label` |
|---|---|---|
| 0 | \|Δp\| < 0.05 and KL < 0.01 | No measurable effect on this prompt |
| 1 | otherwise | Changes the output on this prompt |
| 2 | level 1, \|Δp\| ≥ 0.05 (since 2026-12-26; older results keep the level they were saved with), graph direction not `disagrees`, at least 5 controls at the changed word (`control_match: "word"`, all runs since 2026-12-29) or 10 (older ones and circuits), \|Δp\| larger than every control's, no target out of range | Larger than all N comparisons on this prompt |
| 3 | never by a single job; an `across` plan reports it when at least 4 of 5 prompts are supported | |

  `reasons` explains each check (and why a result is not level 2); also `controls_beaten`, `controls_run`, `thresholds` (`delta_target_prob` 0.05, `kl` 0.01, `controls_required` 5 or 10).
- `reproduction` (when `reproduces_job_id` is set): `max_abs_diff` over every run matched by mode, of `target_prob_before/after` and the probabilities of tokens in both top-k lists; `matches` = `max_abs_diff` ≤ 1e-4.

The params of each intervene job are stored as `<job_id>.intervene-params` next to its result, for Reproduce. Frozen runs cost about 25 s on the RTX 2060 with lazy transcoders (an extra clean pass); free runs and controls are fast, except that capturing changed features encodes every layer from the earliest intervened one.

### Serving the UI

The API serves the built UI (ADR-005 decision 1), so `python -m aimd.api` plus a worker is the whole product at http://localhost:8000. Build it once with `npm --prefix frontend run build`; the Vite dev server (`npm --prefix frontend run dev`, port 5173) is for development only.

- With a build (`AIMD_UI_DIR`, default `frontend/dist`): `/assets/*` are static files, other files at the top of the build (e.g. a favicon) are served as they are, and every other GET outside `/api` returns `index.html`, so client-side routes survive a reload. A path that would leave the build folder gets `index.html`, never the file.
- `/api/*` always wins: API routes are matched first, and an unknown `/api` path (any method) still returns the JSON 404 `not_found`. A missing `/assets/*` file is also a JSON 404.
- Without a build: `GET /` returns `{"message", "hint", "api"}`, where the hint says to run `npm --prefix frontend run build`.

### Experiment data: delete, report, export (ADR-005 decision 3, PRD §10.4, §10.5)

**`DELETE /api/experiments/{id}`** removes, in this order:
1. The experiment row and its job rows (one transaction).
2. Every result file stored under its job ids: `<job_id>.json` and its side files (`<job_id>.graph-reserve.json`, `<job_id>.intervene-params.json`, interrupted-write temp files). A file that belongs to another experiment's job id is kept, even if the names look alike.
3. Files the worker wrote for its jobs in the local data folder (`AIMD_DATA_DIR`): `activations/<job_id>.parquet`, `graphs/<job_id>.pt`, `worker_jobs/<job_id>*.json`, and a result's `storage_ref` when its file name contains the job id. Anything that resolves outside the data folder is never deleted. When the worker runs on another machine, its files stay there.

Jobs whose stored status is `queued` or `running` are refreshed from the worker first. If any is still queued or running (or the worker cannot be reached to check), the answer is 409 `invalid_request` ("This experiment still has N job(s) queued or running: …"), with a hint to wait until they finish. The UI asks before calling this; the API does not ask again.

**`GET /api/experiments/{id}/report?format=html|md`** (default `html`) returns `text/html` or `text/markdown` with `Content-Disposition: attachment; filename="<slug of the title>-<created date>.<ext>"` (the prompt is used when there is no title). It never runs anything. Results already saved are read from storage; a finished result that was never opened in the app is fetched from the worker once (read-only) and saved first. If the worker cannot be reached, those results are listed as "not fetched" and left out. The HTML is one self-contained file (inline CSS, no scripts, images, fonts or links; prints cleanly), and all user and model text is escaped (HTML-escaped in HTML; Markdown special characters backslash-escaped, prompt, notes and generated text in code blocks).

Contents, each numeric section tagged with its §10.5 category (`Measured`, `Extracted feature (transcoder)`, `Estimated attribution`, `Generated description (Claude)`, `Observed through intervention`), after a legend and a limitations list:

| Section | Source | Tag |
|---|---|---|
| Title, report and experiment dates, id | experiment | |
| Prompt and configuration: model, transcoder set, dtype, offload, model and transcoder revisions, tokenizer, token ids, worker, software, seed | experiment + the first succeeded job's `repro` | |
| Model output: output text, generation settings, top 10 next tokens | newest saved `generate` result | Measured |
| Top features: the 10 strongest (layer, token, activation), with Claude labels from the dictionary's `labels.jsonl` marked "Claude-written, not verified" | newest saved `extract_features` result | Extracted (labels: Generated) |
| Attribution graphs: for each saved graph and each of its first 3 target tokens, the target's probability, the 5 strongest direct inputs and the 5 strongest paths (beam search backwards from the logit node; a path's strength is its weakest edge) | saved `attribute` results | Estimated (target probability: Measured) |
| Interventions: what was changed (op, feature, token, before → target, range flag with corpus max), p(target) before → after, change, KL and top token for each attention mode, generated text, downstream changed features, evidence level, label and reasons, controls, graph direction, the fixed caveat, reproduction result | saved `intervene` results (+ `<job_id>.intervene-params`) | Observed (graph direction: Estimated) |
| Research record: hypothesis, expected and observed result, status, notes | experiment | Written by the researcher (no §10.5 category) |
| Jobs: id, type, status, finished, whether the result is saved | job rows | |

Old results are handled: intervene results saved before ADR-004 (no `runs`, `applied`, `evidence`) show their single run and "Evidence level not assessed".

**`GET /api/experiments/{id}/export?activations=false`** returns `application/zip` named `<slug>-<created date>.zip`:

```
experiment.json                      format, version, exported_at, experiment (with the research record),
                                     research_record, jobs[], files[], skipped[] (what was left out and why)
report.html, report.md               the report above
jobs/<job_id>/job.json               JobInfo (status, error, reproducibility metadata)
jobs/<job_id>/result.json            the saved result, when fetched
jobs/<job_id>/intervene-params.json  intervene jobs: the exact request (used by Reproduce)
jobs/<job_id>/graph-reserve.json     attribute jobs: the hidden-edge reserve
jobs/<job_id>/activations.parquet    capture jobs, only with ?activations=true and when the file is in the local data folder
```

Only intervene jobs store their request parameters; for the other job types `job.json`'s `repro` records the configuration they ran with. Like the report, the export reads storage only.
