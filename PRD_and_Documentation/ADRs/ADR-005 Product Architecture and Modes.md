# ADR-005: Product Architecture, Persistence and the Two Modes

**Status:** Accepted (2026-12-15, Jack)
**Date:** 2026-12-15
**Decision gate:** DG 1.5 (Product Architecture and UX)
**Owner:** Jack

---

## Problem

PRD §1.5 Decision Gate 1.5 asks us to determine:

1. Whether the product is a standalone desktop application or browser-based application.
2. Whether model execution is local, remote, or both.
3. How model and experiment state will persist.
4. Whether users need accounts and project workspaces.
5. How Research Mode and Exploration Mode will differ.
6. Which operations should be synchronous versus background jobs.

Required outcome: a complete architecture and user experience specification.

## Context

What exists after Phases 1.1–1.4 (all verified on the RTX 2060):

- **Three processes:**
  - A React 19 + TypeScript UI (Vite dev server on port 5173).
  - A FastAPI API (port 8000) that owns experiments and storage.
  - A GPU worker (port 8001, or a rented machine running the published Docker image) that owns the model.
  - The API reaches the worker only through the ADR-001 worker contract.
- **Persistence:**
  - Experiments and the job index live in SQLite.
  - Each job result is an immutable JSON file.
  - Activation captures and the feature dictionary are Parquet.
  - Claude-written labels are JSON with their provenance.
  - Results are never edited after a job finishes; derived fields (evidence, graph direction) are computed once and saved beside the result.
- **Jobs:**
  - generate, capture activations, extract features, attribute, and intervene/reproduce all run on the worker.
  - The worker runs them one at a time from an in-process queue (one GPU).
  - Observed times: generate takes seconds, a graph 1–3 min, an intervention 60–90 s.
  - Everything else (lists, metadata, dictionary lookups, graph neighbour queries, fit check) answers in well under a second.
  - Labelling a feature with Claude is a synchronous call of 10–60 s.
- **Single user:** one researcher on one PC, no accounts. The repository is public and MIT-licensed, so other people will run it on their own machines.
- **One interface for everyone:** the UI already explains terms (help "?" buttons, plain-language summaries next to numbers), but it shows the expert and beginner views together on one screen. There is no Research / Exploration split yet.
- **Gaps against PRD §1.5 and §10:**
  - No exportable experiment report.
  - The UI is not served by the API: running it needs Node and `npm run dev`.
  - No way to delete an experiment (§10.4 "users control their stored data").
  - The §10.5 categories (measured, extracted, estimated, generated, observed) are shown piecemeal, not consistently.

## Options Considered

### Q1: Desktop or browser

#### Option A: Browser app served locally by the API (recommended)
- **Advantages:**
  - It is what exists.
  - Works the same with a local or a rented worker.
  - No packaging per OS.
  - Easy to move to a hosted multi-user deployment later (Phase 2.6).
- **Disadvantages:**
  - The user starts the services themselves (one command once the API serves the built UI).

#### Option B: Desktop wrapper (Electron / Tauri)
- **Advantages:**
  - One installer, one window.
- **Disadvantages:**
  - A Python + CUDA environment still has to be installed underneath, so the installer hides little.
  - Doubles the build and test matrix.
  - Nothing in the PRD needs native OS access.

### Q3: Storage

#### Option A: Keep SQLite + JSON + Parquet; defer PostgreSQL (recommended)
- **Advantages:**
  - Zero setup for a single local user.
  - Immutable result files are easy to export, copy, and reproduce.
  - The store sits behind one module (`aimd.storage`), so a swap later is contained.
- **Disadvantages:**
  - No concurrent multi-user writes.
  - Migration work if hosting arrives.

#### Option B: PostgreSQL now, as the PRD proposes
- **Advantages:**
  - Ready for multiple users.
- **Disadvantages:**
  - A database server to install and run for every user of a single-user tool.
  - No Level 1 requirement needs it.

### Q5: Modes

#### Option A: One screen with an expert/beginner toggle that only changes presentation (recommended)
- **Advantages:**
  - Same data, same API, same experiment (PRD §3.3).
  - Switching never loses context.
  - Less code than two separate apps.
- **Disadvantages:**
  - Every panel needs to respect the mode, which is ongoing discipline for new UI.

#### Option B: Two separate front ends (a guided wizard and an expert workbench)
- **Advantages:**
  - Each can be designed freely.
- **Disadvantages:**
  - Duplicated UI.
  - The two drift apart.
  - Moving between them loses the selection and the open panels.

### Q6: Background jobs

#### Option A: Keep the worker's own single queue (recommended)
- **Advantages:**
  - One GPU means one job at a time anyway.
  - Already built and tested: cancel, failure isolation, restart behaviour.
- **Disadvantages:**
  - Queued jobs are lost if the worker process restarts (the API marks them failed with a plain message).

#### Option B: Redis + Celery, as the PRD proposes
- **Advantages:**
  - Durable queue, multiple workers.
- **Disadvantages:**
  - Two more services to install for no Level 1 gain.
  - The worker contract already decouples the API from where jobs run.

## Decision

1. **Browser-based, local-first.**
   - The API serves the built UI, so `python -m aimd.api` plus a worker is the whole product at http://localhost:8000.
   - The Vite dev server stays for development only.
   - No desktop wrapper and no hosted service in Level 1.
2. **Execution is local or remote, one worker at a time** (ADR-001 unchanged).
   - The header shows which worker is in use (local / remote address) and its GPU.
3. **Persistence:**
   - SQLite for experiments and the job index.
   - Immutable JSON result files, Parquet for activations and the dictionary, all under one data folder.
   - PostgreSQL is deferred until there is more than one user.
   - Add **delete experiment** (removes its jobs and files; asks first).
   - Add **experiment export** (§10.4): the report below, plus a raw bundle of the experiment's JSON results.
4. **No accounts and no project workspaces in Level 1.**
   - The experiment list is the workspace: experiments have titles, notes, a research record, and search by title or prompt.
   - Accounts and shared projects are Phase 2.6 (research workspace) decisions.
5. **Research Mode and Exploration Mode**
   - One switch in the header, remembered per browser. Default is Exploration for a first visit.
   - Same experiment, same selection, same API calls, same numbers.
   - **Nothing is computed differently**, and switching never re-runs anything.

   | | Exploration Mode | Research Mode |
   |---|---|---|
   | Features | Name first (Claude-written label when there is one), with ID shown small; plain-language strength ("strong / moderate / weak") next to the number | ID, layer, token, exact activation, all metadata |
   | Feature explorer | Top features with labels and a sentence of explanation; layer filter collapsed | Full table: search, layer filter, sorting, all columns |
   | Attribution graph | Starts with fewer nodes (most important path) and labels on nodes; explanation panel open | Full controls: thresholds, pruning, edge weights, path finder, export |
   | Interventions | Suppress (and "Add to group"); attention "Both"; controls on; the measured token preset to the top prediction. Advanced operations (scale, set, patch) behind "More options" | All operations, modes, target token, controls count, seed |
   | Results | Evidence level and plain summary first, tables collapsed | Per-mode tables, KL, applied values, changed features, controls, all expanded |
   | Guidance | A "What next?" strip that walks the 8-step workflow (prompt → features → graph → feature → intervene → compare → record) and points at the next step | Hidden (available from Help) |
   | Help | The same "?" help in both | The same "?" help in both |

   **Always shown in both modes** (scientific transparency, PRD §10.5):
   - Evidence levels and their caveats.
   - Out-of-range warnings.
   - The "Claude-written, not verified" marking on labels.
   - Which category each number belongs to.
6. **Synchronous vs background**
   - **Synchronous** (no GPU, under ~1 s): lists, experiment metadata and research-record edits, dictionary and label lookups, graph neighbour queries, the fit check, exports and reports.
   - **Feature labelling** stays a synchronous call (10–60 s) with a visible spinner. It is not GPU work.
   - **Background jobs** (GPU, the worker's single queue): generate, capture activations, extract features, attribute, intervene, reproduce. Each returns a job ID, shows progress, and can be cancelled.
   - Redis and Celery are deferred.

### Experiment report (PRD §1.5 "exportable experiment reports", §10.5)

- **Format:** a downloadable, self-contained HTML file (one file, prints cleanly to PDF) and the same content as Markdown.
- **Contents:**
  - The prompt and the model output.
  - The model and transcoder revisions and the reproducibility details.
  - Top features (with labels).
  - Each saved graph's top paths.
  - Each intervention with its evidence level, reasons, and caveat.
  - The research record (hypothesis, status, notes).
- **Category tags:** every number and statement is tagged with its §10.5 category:
  - measured activation / output
  - extracted feature (transcoder)
  - estimated attribution
  - generated description (Claude)
  - observed through intervention
  - (Level 3 "repeated experiments" does not apply yet)
- **Built by the API** from saved results only. Nothing is re-run, and nothing the experiment did not produce appears.
- **Same in both modes:** the report is the same whichever mode the user is in.

### Responsive layout

- Desktop-first. Designed for widths of 1280 px and up, and usable down to 1024 px.
- Below 1024 px the experiment list collapses to a menu and panels stack.
- Phones are not a target.

## Reasoning

- **Browser app and SQLite:** both describe what is already built and proven. The PRD calls its stack "proposed, not mandatory". PostgreSQL and Celery solve multi-user and multi-GPU problems that Level 1 does not have, and each would add an install step for every user of an open-source, single-user tool.
- **One screen with a presentation toggle** is the only design that satisfies PRD §3.3 ("both modes must operate on the same underlying data") without two front ends drifting apart. It also preserves context when switching, which PRD §4 requires between workflow steps.
- **Transparency in both modes:** evidence levels and category tags are kept in both modes because the most likely misuse of a beginner view is over-reading an effect. Simplifying the presentation must not simplify the claim.
- **The report** reads only saved results, so it cannot claim anything the experiment did not produce. This follows ADR-004's rule that evidence is computed once and stored.

## Consequences

**To build in Phase 1.5:**
- The API serves `frontend/dist`.
- A mode switch, with each panel's Exploration presentation.
- The "What next?" guide.
- Delete experiment.
- The report endpoint (HTML + Markdown) and a raw-JSON bundle.
- §10.5 category tags on numbers.
- A layout pass at 1024–1280 px.
- User documentation (a getting-started guide and a walkthrough of the Tokyo → yen experiment in both modes).

**Becomes easier:**
- One command to run.
- Reports to share.
- An open path to hosting later, since nothing in the UI assumes a local file system.

**Becomes harder:**
- Every new panel needs both presentations.
- A test checks that each mode renders without errors on the same experiment.

**Deferred:**
- PostgreSQL, Redis/Celery, accounts, and shared projects. These are revisited at Phase 2.6, or earlier if a trigger below fires.

## Revisit If

- More than one person needs to use the same instance at once (accounts, PostgreSQL, a durable queue).
- More than one GPU worker is needed at the same time (a real job queue).
- User testing in Phase 1.6 shows that Exploration users need a separate guided flow rather than a simplified view of the same screen.
- A user cannot install Python and Node, or will not (a packaged desktop build becomes worth its cost).

## References

- **PRD sections:** §1.5 (interface areas, additional requirements, DG 1.5), §3.3 (two modes), §4 (workflow context), §10.4 (data control), §10.5 (scientific transparency).
- **Related ADRs:** ADR-001 (worker contract, execution topology), ADR-004 (evidence levels, stored once).

## Note (2026-12-15, during Phase 1.6): cancelling jobs

*Replaced by Amendment 1 below.*

- **Can be cancelled:** a job that has not started yet, from the API (`POST /api/jobs/{id}/cancel`)
  and from the UI.
- **Cannot be stopped:** a job already running on the GPU. The worker cannot interrupt a forward
  pass safely, so the job finishes and is saved. Jobs take seconds to a couple of minutes on the
  development GPU.
- **Revisit if:** jobs get long enough that this matters (larger models, prompt sets).

## Amendment 1 (2026-12-27, before Phase 2.5): stopping, limiting and saving jobs

ADR-006 requires these three before the research agent, because an agent runs unattended. Jack asked for them on
2026-12-27. Q6 Option A stays: the worker's own single queue, no Redis.

1. **A running job can be stopped.** The worker checks for a stop between operations: at every progress report, before
   every module of the model and before every batch of an attribution graph. It never interrupts a GPU operation, which is
   what the note above was worried about. The model stays loaded and everything the job attached to it is removed. A job
   that finishes before the check keeps its result. Loading a model is not interrupted. In the app, **Stop** replaces
   "Stop waiting"; going to another page does not stop a job.
2. **One experiment can start at most 200 jobs**, over its whole life, whoever starts them
   (`AIMD_MAX_JOBS_PER_EXPERIMENT`). The most any experiment had used so far is 32. A suggested experiment can only be
   approved when all its tests, second runs included, still fit. The worker also refuses more than 100 waiting jobs.
   This is a safety net against a runaway loop. A tighter budget for each agent investigation belongs to ADR-011.
3. **The queue survives a worker restart.** Each job is a small file in the worker's data folder, written before the
   request is answered. After a restart the waiting jobs run in order and finished results can still be fetched. The job
   that was running is marked failed and **not repeated by itself**: it may be what stopped the worker, and repeating it
   could stop it again and again. One worker per folder, enforced with a lock.

**Checked:** with the real graph and intervention code on a very small model, stopped at the first, second, several middle
and the last check: the same work afterwards gave exactly the same numbers. A worker process killed with one job running
and two waiting: the two finished after the restart and the first was reported. **Not checked yet:** a stop on a real GPU.

**Revisit if:** more than one worker is needed at once, or a job needs to continue halfway instead of starting over.
