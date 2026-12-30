# Architecture

Technical documentation for developers: the parts of AI Model Debugger, how they talk, where the
code lives, how a job moves through the system, where data is stored, and how to test and extend
it. The decisions behind it are in the ADRs, mainly
[ADR-001](../PRD_and_Documentation/ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)
(worker contract, execution) and
[ADR-005](../PRD_and_Documentation/ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md)
(product architecture, persistence, modes). Endpoint details are in [api-spec.md](api-spec.md).
What the system can't do is in [known-limitations.md](known-limitations.md).

## 1. Three parts

| Part | Code | Runs as | Owns |
|---|---|---|---|
| **UI** | `frontend/` (React 19 + TypeScript, Vite, Cytoscape for graphs) | Static files served by the API at `/`; or the Vite dev server on :5173 for development | Presentation only. Talks only to `/api/*` |
| **API** | `src/aimd/api/` (FastAPI) | `python -m aimd.api --host 127.0.0.1 --port 8000` | Experiments, job records, saved results, reports, the feature dictionary, evidence judgements |
| **GPU worker** | `src/aimd/worker/` (FastAPI) | `python -m aimd.worker --host 127.0.0.1 --port 8001`, or the Docker image `docker/worker/Dockerfile` on a rented GPU | The loaded model and transcoders. Runs jobs one at a time |

```mermaid
flowchart TD
    B["Browser UI<br/>frontend/ (React)"] -- "HTTP /api/*" --> A
    A["API (aimd.api, FastAPI, :8000)<br/>serves frontend/dist at /"] -- "ExperimentStore (aimd.ports)" --> S[("SQLite data/aimd.db<br/>+ data/results/*.json")]
    A -- "reads (pyarrow)" --> D[("Feature dictionary<br/>data/dictionary/&lt;set&gt;/&lt;rev&gt;/")]
    A -- "WorkerClient over HTTP<br/>(worker contract, ADR-001)<br/>AIMD_WORKER_URL" --> W["GPU worker (aimd.worker, :8001)<br/>one resident model, one job at a time"]
    W -- "writes" --> F[("Worker data folder<br/>activations/*.parquet, graphs/*.pt")]
    A -. "Describe with Claude<br/>(only on request)" .-> C["Anthropic<br/>(Claude Code CLI or API)"]
```

### How they talk

- **UI → API.** The typed client `frontend/src/api.ts` calls `/api/*` only. In development, Vite
  proxies `/api` to `http://127.0.0.1:8000` (`frontend/vite.config.ts`). The API allows CORS from
  `http://localhost:5173` and `http://127.0.0.1:5173` (`CORS_ORIGINS` in `src/aimd/api/app.py`).
- **API → worker: the worker contract (ADR-001).** The API depends only on the `WorkerClient`
  and `ExperimentStore` Protocols in `src/aimd/ports.py`, never on `aimd.worker` or
  `aimd.storage` directly. The HTTP implementation is `HttpWorkerClient`
  (`src/aimd/worker/client.py`). All messages are the Pydantic models in `src/aimd/contracts.py`:
  - capabilities (`GET /capabilities`): device, GPU memory, dtypes, loaded model, software versions;
  - fit check (`POST /fit-check`): whether a `LoadConfig` fits before anything is loaded;
  - jobs (`POST /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/result`, `POST /jobs/{id}/cancel`) of
    type `generate`, `capture_activations`, `extract_features`, `attribute`, `intervene`;
  - activation reads (`GET /jobs/{id}/activations`), because the Parquet capture lives on the
    worker's disk, which may be another machine;
  - `ReproMetadata` on every succeeded job (model and transcoder revisions, dtype, token ids,
    seed, software versions).

  Because the API never reads the worker's disk, a worker on the local PC and one on a rented GPU
  are interchangeable: only `AIMD_WORKER_URL` changes ([cloud-worker.md](cloud-worker.md)).
- **Errors.** Every error leaves the API as `{"error": {code, message, hint}}`
  (`src/aimd/api/errors.py`). The UI shows `message` and `hint` (`frontend/src/components/ErrorBox.tsx`).

## 2. Where the code lives

### Python (`src/aimd/`)

| Module | What it does |
|---|---|
| `contracts.py` | The worker contract: `LoadConfig`, `JobRequest`, `JobInfo`, all `*Params` and `*Result` models, `ReproMetadata`, `GraphNode`/`GraphEdge`, `Experiment`. The single source of truth for shapes |
| `ports.py` | `ExperimentStore` and `WorkerClient` Protocols, plus the shared errors (`NotFoundError`, `WorkerUnavailableError`, `WorkerRequestError`) |
| `registry.py` | Loads and validates `config/models.yaml` (`ModelSpec`, `TranscoderSetSpec`); rejects unknown or mismatched model/transcoder pairs |
| `families.py` | What each model family does differently (ADR-014): start marker, loading, attention, first positions. A family without an entry is refused |
| `check_model.py` | The five checks a model must pass (ADR-014). Its results are in `config/model_checks.json` |
| `compare.py` | Command: the same prompts in several models (ADR-017). Saves to `data/compare/` |
| `watch.py` | Command: two versions of one model on a watch list (ADR-018). Saves to `data/watch/` |
| `fitcheck.py` | Memory estimate for a `LoadConfig` against a worker's capabilities |
| `activations.py` | Activation capture from a TransformerLens model and its Parquet read/write |
| `api/__main__.py` | Entry point; reads the environment variables in section 5 |
| `api/app.py` | `create_app`: health, models, worker, fit check, experiments, job submit/status/result, activations proxy; tokenize-once; result caching |
| `api/graph_routes.py` | Saved graphs of an experiment; the hidden-edge reserve and `GET /api/jobs/{id}/graph/neighbours` |
| `api/intervention_routes.py` | Intervention enrichment (out-of-range, graph direction, evidence level), patch sources, Reproduce, research-record gating |
| `api/plans.py` | Experiment templates, checks, comparing results with the locked prediction. No I/O |
| `api/verdicts.py` | What a finished experiment means for its hypothesis: fixed rules (ADR-010). No I/O |
| `api/plan_routes.py` | Suggested experiments: saving, editing, approving and running them (ADR-009) |
| `api/agent.py` | The research agent (ADR-011): the loop, its limits, stop and restart, the simple rule. All state is in the saved steps |
| `api/agent_claude.py` | What the agent asks Claude, and the checks on its answers and text |
| `api/rivals.py` | Explanations that exclude each other (ADR-019): what each expects of a test, and the fixed rule that favours one. No I/O |
| `api/readings.py` | What the stronger circuit tests say, in fixed words (ADR-016). No I/O |
| `api/watch_routes.py` | Saved comparisons of versions and of models |
| `api/agent_routes.py`, `api/agent_report.py` | Investigations: endpoints and report |
| `api/workspace_routes.py` | Projects, notes, comparing, project and setup files, storage (ADR-012) |
| `api/project_file.py` | Saves and opens project files. An opened file is untrusted: limits, checksums, every value checked, then a trial in a temporary store |
| `api/project_report.py`, `api/paths_picture.py` | Comparison and project report; the picture of a graph's main paths |
| `filelock.py` | One program at a time per folder (the worker's queue, the agent) |
| `api/circuit_routes.py` | Circuits: broad features, test validation, saved circuits and features that repeat across prompts |
| `api/experiment_routes.py` | Delete, report and export |
| `api/report.py` | Builds the HTML and Markdown report from saved results |
| `api/dictionary_routes.py` | Feature dictionary lookups and "Describe with Claude" |
| `api/ui.py` | Serves the built UI and the single-page-app fallback |
| `api/errors.py` | `ApiError` and the error handlers |
| `storage/sql_store.py`, `storage/models.py` | `SqlExperimentStore`: SQLAlchemy tables `experiments` and `jobs`, result JSON files, additive schema migration (`_ADDED_COLUMNS`) |
| `worker/__main__.py` | Entry point (`--host`, `--port`, `--dry-run`, `--log-level`) |
| `worker/server.py` | The worker's FastAPI app |
| `worker/service.py` | `JobManager`: in-memory job table, one background thread, one job at a time |
| `worker/runtime.py` | `TorchRuntime`: circuit-tracer `ReplacementModel` on TransformerLens; load with pinned revisions, generate, capture, extract, attribute (prune, caps, reserve), intervene |
| `worker/lean_load.py` | Loads Qwen3 and Llama without extra full copies in main memory (same weights, bit for bit). Other models use circuit-tracer's own loading |
| `worker/torch_intervene.py` | Real intervention passes (attention fixed / free, controls, changed features) |
| `worker/advanced.py`, `worker/odds.py` | Stronger tests on the real model (ADR-016, 017, 019): a circuit alone, two groups together, attention heads, other prompts, each word, changed texts. Log-odds |
| `worker/interventions.py` | Intervention logic shared by both runtimes (validation, targets, controls). No torch |
| `worker/suggest.py` | Reads a saved graph for testable features: influence, what feeds what, available controls (ADR-009). No model |
| `worker/circuits.py` | Finds a circuit in a saved graph (ADR-008). NumPy only, no model |
| `worker/fake_runtime.py` | `FakeRuntime`: deterministic, well-formed results with no torch (tests and `--dry-run`) |
| `dictionary/build_examples.py` | Offline GPU build of each feature's top corpus examples and stats |
| `dictionary/store.py` | Read side of the dictionary (pyarrow only) |
| `dictionary/label.py` | Claude-written descriptions, appended to `labels.jsonl` |
| `dictionary/quality.py` | Command: how good a feature set is (ADR-015). Results in `config/feature_quality.json` |
| `dictionary/train.py` | Command: trains an own feature set (ADR-015). Needs `eai-sparsify` |
| `dictionary/match.py` | Command: which features of two sets fire alike (ADR-017) |

### UI (`frontend/src/`)

The rule is: **pure logic in `.ts` files** (unit-tested with vitest), **rendering in `.tsx`**.

| File | What it does |
|---|---|
| `main.tsx`, `App.tsx` | Entry point; the page layout, experiment loading, health polling, the new-experiment form and mode/progress contexts |
| `api.ts` | Typed client for `/api/*`, `pollJob` and the run-and-fetch flows; switches to `mock.ts` when `VITE_MOCK=1` |
| `types.ts` | TypeScript mirrors of `contracts.py` and `registry.py` |
| `mock.ts`, `graphMock.ts`, `graphSynth.ts` | In-browser fake backend for `npm run dev:mock`, and synthetic graphs for performance tests |
| `logic.ts`, `activations.ts`, `features.ts`, `linking.ts`, `graph.ts`, `intervention.ts`, `lab.ts`, `modes.ts`, `categories.ts`, `circuits.ts` | Pure logic for each area: fit-check display, inspector, explorer, feature↔activation links, graph view and export, interventions, evidence, modes, §10.5 category names |
| `components/Sidebar.tsx`, `WorkerStatus.tsx`, `FitCheckView.tsx`, `OutputView.tsx` | Experiment list, worker dot, memory check, prompt output |
| `components/LinkedAnalysis.tsx`, `ActivationInspector.tsx`, `FeatureExplorer.tsx`, `FeatureDictionary.tsx` | Activations and features, linked by selection |
| `components/AttributionGraph.tsx` | Cytoscape graph view |
| `components/PlanPanel.tsx`, `plans.ts` | Suggested experiments: review, approve, results next to the prediction |
| `components/InvestigationPanel.tsx`, `investigations.ts` | The research agent: setup, rounds, steps, conclusion |
| `components/RivalsView.tsx`, `rivals.ts` | Competing explanations in an investigation |
| `components/QualityPanel.tsx`, `quality.ts` | The page "Feature sets" |
| `components/VersionsPanel.tsx`, `versions.ts` | The page "Versions" |
| `components/ModelsPanel.tsx`, `compareModels.ts` | The page "Compare models" |
| `components/ProjectPanel.tsx`, `ComparePanel.tsx`, `StoragePanel.tsx`, `Notes.tsx`, `workspace.ts` | Projects, comparing, storage and notes |
| `components/CircuitPanel.tsx` | Finding, showing, testing and comparing circuits |
| `components/InterventionControls.tsx`, `InterventionLab.tsx`, `labContext.ts` | Intervention laboratory |
| `components/ResearchRecord.tsx`, `ExperimentActions.tsx` | Research record; report, export and delete |
| `components/ModeControls.tsx`, `modeContext.ts`, `CategoryTag.tsx`, `Help.tsx`, `ErrorBox.tsx` | Mode switch and its building blocks, §10.5 tags, "?" help, errors |

### Other folders

| Path | |
|---|---|
| `config/models.yaml` | The model and transcoder registry |
| `config/model_checks.json`, `config/feature_quality.json` | Measured, not written by hand: checks and feature quality |
| `docker/worker/` | Worker image (`Dockerfile`, pinned `requirements.txt`) |
| `experiments/` | Measurement scripts (`memory_test.py`, `intervention_test.py`, `validate_level1.py`) and their JSON results in `experiments/results/` |
| `tests/` | pytest suite |
| `.github/workflows/ci.yml` | CI ([ci.md](ci.md)) |

## 3. Job lifecycle

Everything that needs the GPU is a background job on the worker. Everything else answers
synchronously from the API (ADR-005 decision 6).

1. **Create an experiment.** `POST /api/experiments` with a prompt and a `LoadConfig`. The API
   checks the model/transcoder pair against the registry and stores the row. The prompt is fixed
   for the experiment's lifetime.
2. **Submit.** `POST /api/experiments/{id}/jobs` with `{"params": ...}`. The API rejects a
   prompt different from the experiment's, builds a `JobRequest` (load config from the experiment,
   `input_token_ids` if known), and, for an intervention, resolves patch sources and stores its
   params as `<job_id>.intervene-params`. It forwards the request to the worker
   (`POST /jobs`), saves the returned `JobInfo` (status `queued`) and answers 202.
3. **Worker queue.** `JobManager` (`worker/service.py`) puts the job on a queue that is
   also saved on disk, so queued jobs continue after a restart. One background thread runs jobs in
   order. Before loading, the worker runs the fit check against
   its own capabilities; a configuration that doesn't fit fails with `does_not_fit`, and a CUDA
   out-of-memory error is reported as `out_of_memory`. The model stays loaded between jobs and is
   reloaded only when a job's `LoadConfig` differs. A queued job is cancelled at
   once (`POST /api/jobs/{id}/cancel`); a running one stops at its next check, which the worker
   makes before every module of the model and every batch of a graph (`stoppable` in
   `worker/runtime.py`). The model stays loaded.
4. **Status polling.** The UI's `pollJob` (`frontend/src/api.ts`) calls `GET /api/jobs/{id}`
   every second until the status is `succeeded`, `failed` or `cancelled`. Each call makes the API
   refresh the job from the worker and save it. If the worker no longer knows the job, the API marks it failed with `worker_lost_job`. Opening an experiment also
   refreshes any of its jobs still marked queued or running.
5. **Tokenize once.** When the first job of an experiment succeeds, the API stores its
   `repro.input_token_ids` on the experiment, and every later job is sent those ids (ADR-001
   observation 6), so graph positions and intervention positions line up.
6. **Result, saved once.** The first `GET /api/jobs/{id}/result` fetches the result from the
   worker, validates it against `JobResult`, and saves it as `data/results/<job_id>.json`. Before
   saving:
   - an `attribute` result's hidden-edge **reserve** is split off and saved beside it as
     `<job_id>.graph-reserve.json` (`split_graph_reserve`);
   - an `intervene` result is **enriched** with `applied[].reference_max` / `out_of_range` from
     the dictionary, the `evidence` level (including the graph-direction check), and
     `reproduction` when it re-ran an earlier job. The enrichment is part of the saved JSON. If it
     could not be computed, it is retried on the next fetch.

   Later fetches read the saved file and never contact the worker. Results are not edited after
   that.
7. **Reproduce.** `POST /api/jobs/{id}/reproduce` re-submits a saved intervention with its stored
   params, the same experiment, load and token ids, and `reproduces_job_id` set.

## 4. Storage layout

Default paths when the API and worker are started from the repository folder on the same machine:

```
data/                                  (gitignored)
  aimd.db                              SQLite: experiments, jobs, plans, investigations, projects, notes (AIMD_DB_URL)
  aimd-before-version-<N>.db           copy made before the database structure changes
  results/
    <job_id>.json                      saved job result (immutable once saved; intervene results include enrichment)
    <job_id>.graph-reserve.json        attribute: edges hidden by pruning and the display caps
    <job_id>.intervene-params.json     intervene: the exact request, for Reproduce
  activations/<job_id>.parquet         written by the worker: activation capture
  graphs/<job_id>.pt                   written by the worker: full unpruned circuit-tracer graph
  worker_jobs/<job_id>.json            written by the worker: a queued job with its request, or a finished one's status
  worker_jobs/<job_id>.result.json     written by the worker: its result (newest 200 finished jobs)
  dictionary/<transcoder_set_id>/<revision[:12]>/
    manifest.json                      how it was built (corpus, revisions, software)
    contexts.parquet                   corpus contexts
    layer_<L>.parquet                  top examples per feature
    stats_<L>.parquet                  max activation and firing frequency per feature
    labels.jsonl                       Claude-written descriptions, append-only
```

Where each path comes from:

- **SQLite:** `AIMD_DB_URL`, default `sqlite:///data/aimd.db` (relative to the API's working
  directory). The store is `SqlExperimentStore` behind the `ExperimentStore` Protocol, so a
  PostgreSQL URL is possible later (ADR-005 defers it).
- **Result files:** `SqlExperimentStore(results_dir="data/results")`, relative to the API's
  working directory. `python -m aimd.api` does not override it, so it is not configurable through
  the environment.
- **Worker files:** `TorchRuntime(data_dir=DEFAULT_DATA_DIR)`, which is `data/` in the
  repository (or `/app/data` in the Docker image). They stay on the worker's machine.
- **Feature dictionary:** `DEFAULT_DICTIONARY_DIR` in `src/aimd/dictionary/__init__.py`,
  `data/dictionary/` in the repository. The API reads it with pyarrow only.

Because the result folder is relative to the working directory while the worker and dictionary
folders are relative to the repository, start the API from the repository folder.

## 5. Configuration

| Setting | Read by | Default | Meaning |
|---|---|---|---|
| `AIMD_WORKER_URL` | API (`api/__main__.py`) | `http://localhost:8001` | The worker's address (local or rented) |
| `AIMD_DB_URL` | API | `sqlite:///data/aimd.db` | Database URL |
| `AIMD_UI_DIR` | API | `frontend/dist` in the repository | The built UI served at `/` |
| `AIMD_DATA_DIR` | API | parent of the results folder (`data/`) | The only folder from which deleting an experiment removes worker files |
| `AIMD_MAX_JOBS_PER_EXPERIMENT` | API | 200 | The most jobs one experiment can start |
| `AIMD_LABELER` | API and `aimd.dictionary.label` | `auto` | How to reach Claude: `auto`, `claude-code` or `api` ([feature-dictionary.md](feature-dictionary.md)) |
| `ANTHROPIC_API_KEY` | `aimd.dictionary.label` (route `api`) | | Anthropic API credentials (or `ant auth login`) |
| `WORKER_DRY_RUN` | worker (`worker/server.py`) | off | `1`/`true`/`yes`/`on` runs `FakeRuntime` (same as `--dry-run`) |
| `HF_TOKEN` | worker (Hugging Face) | | Needed for gated models (Gemma, Llama) |
| `VITE_MOCK` | UI build (`frontend/.env.mock`) | | `1` makes the UI use its in-browser mock backend |

CLI flags: `python -m aimd.api --host --port` (defaults `127.0.0.1`, `8000`);
`python -m aimd.worker --host --port --dry-run --log-level` (defaults `127.0.0.1`, `8001`).

## 6. API surface by area

All under `/api`. Full request and response shapes: [api-spec.md](api-spec.md).

| Area | Endpoints |
|---|---|
| Health, models, worker | `GET /health`, `GET /models`, `GET /worker`, `POST /fit-check` |
| Experiments | `POST /experiments`, `GET /experiments`, `GET /experiments/{id}`, `PATCH /experiments/{id}` (title, notes, research record), `DELETE /experiments/{id}` |
| Jobs | `POST /experiments/{id}/jobs`, `GET /jobs/{job_id}`, `GET /jobs/{job_id}/result` |
| Activations | `GET /jobs/{job_id}/activations` (proxied from the worker) |
| Attribution graphs | `GET /experiments/{id}/graphs`, `GET /jobs/{job_id}/graph/neighbours` |
| Interventions | submitted as `intervene` jobs; `POST /jobs/{job_id}/reproduce` |
| Feature dictionary | `GET /dictionary/{set}`, `GET /dictionary/{set}/features/{layer}/{feature}`, `GET /dictionary/{set}/labels`, `POST /dictionary/{set}/features/{layer}/{feature}/label` |
| Investigations | `GET, POST /investigations`, `GET, DELETE /investigations/{id}`, `POST /investigations/{id}/setup`, `/decide`, `/continue`, `/stop`, `/replay`, `GET /investigations/{id}/report` |
| Feature quality | `GET /feature-quality` |
| Comparisons | `GET /watch`, `GET, DELETE /watch/{id}`, `POST /watch/{id}/marks`, `GET /comparisons`, `GET, DELETE /comparisons/{id}` |
| Projects and sharing | `/projects`, `/notes`, `/compare`, `/storage`, `/setup-file`: see [api-spec.md](api-spec.md#projects-notes-and-project-files) |
| Reports and export | `GET /experiments/{id}/report?format=html\|md`, `GET /experiments/{id}/export?activations=` |

FastAPI's generated docs are at `http://localhost:8000/docs` while the API runs.

## 7. Modes (ADR-005 decision 5)

Exploration Mode and Research Mode are **presentation only**: the same experiment, the same API
calls and the same numbers. The UI keeps it that way by construction:

- The mode lives in a React context (`frontend/src/components/modeContext.ts`), provided by
  `App.tsx` and remembered per browser in `localStorage` under `aimd.ui-mode`
  (`frontend/src/modes.ts`). A first visit starts in Exploration.
- Components read the mode (`useMode`, `useExploration`) only to choose how to show data they have
  already loaded: never to decide what to fetch or compute. Switching makes no API calls and keeps
  the selection.
- The only mode-dependent defaults are presentational: for example the graph's starting edge
  threshold, which follows a mode switch only while the user hasn't changed it (`modes.ts`,
  tested in `modes.test.ts`).
- Shown in both modes: evidence levels and caveats, out-of-range warnings, the "Claude-written, not
  verified" mark and the §10.5 category tags (`categories.ts`, `CategoryTag.tsx`, which use the
  same names as the report in `src/aimd/api/report.py`).
- The API has no notion of mode, and the report is the same whichever mode the user is in.

When adding a panel, give it both presentations and keep any data loading outside the mode check.

## 8. Testing

```bash
pytest -q                                   # Python, CPU only
npm --prefix frontend test                  # vitest (pure logic in frontend/src/**/*.test.ts)
npm --prefix frontend run build             # tsc type check + vite build
```

- **Python** (`tests/`) runs on CPU with no downloads:
  - the API is tested through FastAPI's test client with in-memory fakes or the real
    `SqlExperimentStore`, and end to end through `HttpWorkerClient` → worker service →
    `FakeRuntime` (`test_api.py`, `test_intervention.py`, `test_intervention_lab.py`,
    `test_experiment_data.py`, `test_graph_api.py`, `test_dictionary.py`, `test_worker.py`,
    `test_storage.py`, `test_core.py`);
  - real torch code runs on tiny random models: a TransformerLens `HookedTransformer` for capture
    (`test_activations.py`) and a small circuit-tracer `ReplacementModel` for interventions
    (`test_intervention_runtime.py`), plus graph pruning and reserve code (`test_graph_runtime.py`).
    These skip themselves when torch, transformer-lens or circuit-tracer are not installed.
  - The Claude labeller is always faked; no test calls Anthropic.
- **UI:** vitest in a Node environment, on the pure `.ts` modules (`api.test.ts`, `graph.test.ts`,
  `graph.perf.test.ts`, `intervention.test.ts` (which also covers `lab.ts`), `modes.test.ts`, and
  so on). There are no component render tests.
- **CI** (`.github/workflows/ci.yml`, described in [ci.md](ci.md)) runs both suites on every push
  and pull request to `main` with CPU-only torch and `HF_HUB_OFFLINE=1`, and builds and publishes the
  worker image on pushes to `main`. There are no GPU tests in CI; real-model runs are checked
  locally or on a rented GPU (`experiments/validate_level1.py` runs the whole workflow through the
  public API).
- **Without a GPU:** run the worker with `--dry-run` (or `WORKER_DRY_RUN=1`) to drive the real API
  and UI with fake results, or run `npm run dev:mock` in `frontend/` to use the UI with no backend
  at all.

## 9. Adding a model

Models are predefined (ADR-001 decision 4). A model needs circuit-tracer support on the
TransformerLens backend and a per-layer transcoder set (ADR-002). Its family must be described in
`src/aimd/families.py`; the app refuses any other (ADR-014).

1. **Add the model** under `models:` in `config/models.yaml`. Required fields (`ModelSpec` in
   `src/aimd/registry.py`): `id`, `display_name`, `hf_repo`, `revision` (a pinned commit hash,
   never `main`), `architecture`, `role` (`development` or `reference`), `gated`, `n_params`,
   `n_layers`, `d_model`, `d_mlp`, `vocab_size`, `native_dtype` (`float32`, `float16` or
   `bfloat16`); `backend` defaults to `transformerlens`. Read sizes and shapes from the Hugging
   Face safetensors metadata, as the existing entries were.
2. **Add its transcoder set** under `transcoder_sets:`: `id`, `model_id`, `hf_repo`, `revision`
   (pinned), `circuit_tracer_ref` (the name or repo circuit-tracer accepts), `kind` (`per_layer`),
   `n_layers`, `d_model`, `width`, `stored_dtype`, `has_skip`, `download_gb`,
   `feature_input_hook`, `feature_output_hook`. The registry refuses to load if `n_layers` or
   `d_model` differ from the model's, or if ids are duplicated.
3. **Run the check:** `python -m aimd.check_model <set>` on a GPU that nothing else uses. It saves its result in
   `config/model_checks.json`, and the app shows it beside the model: "checked", "runs" or "not checked". A result counts only
   for the exact versions it was made with. Then measure the features: `python -m aimd.dictionary.quality <set>`.
4. **Check the fit** with the fit check (`POST /api/fit-check`, or the memory check in the
   new-experiment form), which uses these numbers. `experiments/memory_test.py` measures the real
   peak on a GPU.
5. **Build its feature dictionary** (optional, needed for example texts, labels and out-of-range
   flags): `python -m aimd.dictionary.build_examples --transcoder-set <id>`. The labelling prompt
   currently names Qwen3 0.6B (`src/aimd/dictionary/label.py`); change it before labelling another
   model's features (ADR-002 follow-up).
6. **Run the tests** (`pytest -q`), which load and validate the real registry, then restart the
   API and worker. The new model appears in `GET /api/models` and in the UI's model list.

Bump a `revision` deliberately: results record the revision they ran with, and a retrained
transcoder set reuses feature indices for different features (ADR-002).
