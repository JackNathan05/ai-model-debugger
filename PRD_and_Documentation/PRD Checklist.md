# AI Model Debugger: PRD Checklist

Tracks progress through [PRD.md](PRD.md). Section numbers match the PRD.

**How to use this file**
- Mark an item done by changing `- [ ]` to `- [x]`.
- For decision gates, fill in the **Decision** and **ADR** lines when the gate is closed. Then record the ADR in the [ADR Log](#adr-log).
- Do not start a phase until the previous phase's decision gate is closed. The PRD requires this.
- Update the [Progress Summary](#progress-summary) table when a phase changes status.

**Status key:** ⬜ Not started · 🟨 In progress · ✅ Done · ⛔ Blocked

---

## Progress Summary

| Milestone | Phase | Status | Gate closed | Notes |
|---|---|---|---|---|
| **Proof of Concept** | §15 Initial reference implementation | ✅ | n/a | Full workflow and demo done on Qwen3 0.6B with the Tokyo → yen prompt (ADR-001 Amendment 1, 2026-12-15). CI passing on GitHub (2026-12-15) |
| **Level 1: Visualization** | 1.1 Model integration & execution | ✅ | ✅ | All items done (2026-12-15). Worker, API, storage and UI working end to end on Qwen3 0.6B; Docker worker image verified on the GPU; repeat runs identical |
| | 1.2 Feature extraction & explorer | ✅ | ✅ | DG 1.2 closed (ADR-002, 2026-12-15). Feature explorer working on Qwen3 0.6B (1,920 features, 28 layers, 2026-12-15). Example texts for all 28 layers; features linked to their source activations and graph connections; intervention controls; feature descriptions by Claude via the Claude Code CLI (2026-12-15) |
| | 1.3 Attribution engine & graph | ✅ | ✅ | All build items done and verified on the GPU (2026-12-15): output-token picker, saved graphs per prompt, hidden connections via a saved reserve, large-graph drawing. DG 1.3 closed: [ADR-003](ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md) accepted 2026-12-15 |
| | 1.4 Intervention laboratory | ✅ | ✅ | DG 1.4 closed: [ADR-004](ADRs/ADR-004%20Intervention%20Semantics%20and%20Evidence.md) accepted 2026-12-15. Suppress / scale / set / patch, combined groups, compare table, both attention modes, matched controls and evidence levels, reproduce. Verified on the GPU (Tokyo → yen: 4 Japan features reach evidence level 2) |
| | 1.5 Core application & UX | ✅ | ✅ | DG 1.5 closed: [ADR-005](ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md) accepted 2026-12-15. All five interface areas, Research and Exploration modes, reports and export, delete, the UI served by the API, the user guide |
| | 1.6 Level 1 validation & release | ✅ | ✅ | Functional validation, benchmarks, technical docs and the limitations document done on Qwen3 0.6B (2026-12-15, [Level 1 Validation](Research/Level%201%20Validation.md)). Dallas → Austin reproduced on Gemma 2 2B on a rented GPU 2026-12-26. DG 1.6 closed: [ADR-006](ADRs/ADR-006%20Level%201%20Readiness.md) accepted 2026-12-24. Released as [v0.1.0](https://github.com/JackNathan05/ai-model-debugger/releases/tag/v0.1.0) on 2026-12-27. Closed by Jack without a recorded walkthrough by another person |
| **Level 2: Automated Research** | 2.1 Automated feature interpretation | ✅ | ✅ | Started 2026-12-24. Built and tried on the GPU: collecting firings, describing, testing on unseen texts, confirm / correct / reject, search by meaning. [ADR-007](ADRs/ADR-007%20Feature%20Interpretation%20Strategy.md) accepted. Not built: suppressing examples ("where applicable"). 36 features described; on 30 new ones 18 were Supported, 10 Partly, 2 Not supported. Cut-offs stay provisional |
| | 2.2 Automated circuit discovery | ✅ | ✅ | Started 2026-12-24. [ADR-008](ADRs/ADR-008%20Circuit%20Definition%20and%20Discovery.md) accepted 2026-12-25. Built: finding, grouping, alternatives, comparison, testing, report. Run on four real saved graphs. Four whole circuits tested in the real model 2026-12-26: all four beat all 10 controls |
| | 2.3 Automated experiment generation | ✅ | ✅ | [ADR-009](ADRs/ADR-009%20Experiment%20Generation%20and%20Approval.md) accepted and built 2026-12-26: suggestions from a graph, review, approval, locked predictions, results, tally, report. Suggestions checked on four real graphs. "A affects B" and "direct or not" each run once on the real model: one came true, one did not |
| | 2.4 Automated causal validation | ✅ | ✅ | [ADR-010](ADRs/ADR-010%20Causal%20Evidence%20Standards.md) accepted 2026-12-26 and built: five verdicts, second run at half strength, pairs, swap, several prompts, reports. Checked with 87 experiments on Qwen3 0.6B on a rented GPU. "Robust across prompts" was not reached: too few similar features to compare with. Amendment 1 (new rules for several prompts and swaps) is accepted, built and checked with 39 more experiments: 12 of 12 swaps and 3 of 3 repeats on 10 prompts supported. The swap comparison proved too easy, and the limit set for luck was missed (6.5% against 5%). Amendment 2 (fairer comparisons) is accepted, built and checked with 36 more experiments: luck fell to 1.9%. The swap comparison is still weak |
| | 2.5 Automated research agent | ✅ | ✅ | [ADR-011](ADRs/ADR-011%20Research%20Agent%20Architecture.md) accepted 2026-12-27 and built: question, setup, approval by round, limits, stop, report, repeat. Checked on Qwen3 0.6B on a rented GPU: a stop, a restart, and 8 investigations each with the app's ranking and with Claude. Claude did not answer more, so the ranking stays the default. Running unattended is built, and ran 3 times on the real model without a question |
| | 2.6 Research workspace & reporting | ✅ | ✅ | [ADR-012](ADRs/ADR-012%20Research%20Workspace%20and%20Data.md) accepted 2026-12-27 and built: projects, notes, comparing, project report, project files, storage. All 5 checks passed. An investigation from the rented L4, repeated on the RTX 2060, gave the same 9 verdicts and numbers within 0.0000032 |
| | 2.7 Level 2 validation & release | ✅ | ✅ | [ADR-013](ADRs/ADR-013%20Level%202%20Readiness.md) accepted 2026-12-28. The 16 questions and Dallas on Gemma ran 2026-12-28: no false claims, 6 of 11 answered. Repeats on another GPU passed with new questions, after two fixes. Reading of the 6 reports (by Claude, at Jack's request): main conclusions hold, but texts about single tests said too much, also in 12 other reports. Corrected. "Supported" now needs 5 different compared features (ADR-010 Amendment 3): 5 of 11 answered by that rule. Checked on 12 new questions (2026-12-29): 3 of 8 answered, no false answers, but the texts failed again, and some comparisons cannot act at all. ADR-010 Amendment 4 (fairer comparisons, numbers instead of strong words) accepted and built; its texts passed the reading of the 30 rebuilt reports in the fourth round. The new comparisons passed their check on the real model. 12 more new questions (2026-12-29): 6 of 8 answered, no false answers, 51 of 51 numbers match, 12 of 12 finished, but "too strong" failed again: a prediction that already failed is sometimes called "could not be judged". That rule is corrected (ADR-010 Amendment 5, accepted and built); four readers found nothing too strong in 34 rebuilt reports. 12 new questions (2026-12-29): 6 of 8 answered, one of them repeated on several prompts, no false answers, 49 of 49 numbers match, 12 of 12 finished. "Too strong" failed a fifth time, on one sentence about prompts that were not tested. That kind of sentence was taken out, and the last 12 new questions passed all limits (2026-12-29): 7 of 8 answered, none held on other prompts, no false answers, 54 of 54 numbers match, no sentence too strong. So every must-pass limit has passed. Jack accepted the result (2026-12-29). [v0.2.0](https://github.com/JackNathan05/ai-model-debugger/releases/tag/v0.2.0) is published (2026-12-29). Whether the app saves work was not measured |
| **Level 3: General-Purpose Engine** | 3.1 Multi-architecture support | ✅ | ✅ | [ADR-014](ADRs/ADR-014%20Model%20Abstraction.md) accepted 2026-12-29, built 2026-12-30. Five models with seven feature sets (Qwen3 0.6B, Gemma 3 270M and 1B, Llama 3.2 1B, Gemma 2 2B) passed all five checks on a rented GPU; unknown families are refused. 12 new questions on Gemma 3 1B: 6 of 8 answered, 2 on several prompts, no false answers. Not built: other ways of running models, families outside these three makers |
| | 3.2 Automated feature discovery | ✅ | ✅ | [ADR-015](ADRs/ADR-015%20Feature%20Discovery.md) accepted 2026-12-29, built 2026-12-30. Three published sets measured the same way; our own full set for Gemma 3 270M passes all limits (KL 1.28 times the published set, 18.7% never fire, 5 of 5 checks). Only 8% to 11% of the features come back in a second training. Not built: the marks "stable" per feature, the description test of a set |
| | 3.3 Advanced circuit discovery | ✅ | ✅ | [ADR-016](ADRs/ADR-016%20Advanced%20Circuits.md) accepted 2026-12-29, built 2026-12-30: circuits alone, on other prompts, two parts together, attention heads, separate routes. Tested on 18 circuits: 10 are needed, **none is enough**, so none is "well tested"; no random set is either. It takes 500 to 1,000 features to bring an answer back. Cross-layer features gain nothing on Gemma 2 2B and stay refused |
| | 3.4 Cross-model comparison | ✅ | ✅ | [ADR-017](ADRs/ADR-017%20Cross-Model%20Comparison.md) accepted 2026-12-29, built 2026-12-30. The method passed its tests (itself 100%, mixed-up texts at most 0.8%). Between three models 23% to 35% of the features have a partner, but 0 of 218 pairs could be shown to have the same role. Not built: comparing groups of features, refusals |
| | 3.5 Continuous monitoring | ✅ | ✅ | [ADR-018](ADRs/ADR-018%20Model%20Monitoring.md) accepted 2026-12-29, built 2026-12-30: comparing two versions of a model, started by you. No false alarms in 20 lists, 8 of 10 different planted changes found (limit 8), Qwen3 against its base version gives 10 to 28 alarms per list. Not built on purpose: live monitoring |
| | 3.6 Advanced research agent | ✅ | ✅ | [ADR-019](ADRs/ADR-019%20Autonomous%20Research.md) accepted 2026-12-29, built 2026-12-30: two or three competing explanations, tests on which they disagree, "favoured", "not decided", "none of these", "contradict each other", and a list of earlier work. Tested on 20 models with a planted rule: a wrong explanation was favoured in 0 of 20, the right one in only 2, because the features seldom show the rule. Not built: Claude as second reader, questions about several models |
| | 3.7 Level 3 validation & release | 🟨 | ✅ | [ADR-020](ADRs/ADR-020%20Level%203%20Readiness.md) accepted 2026-12-29. All tests done and [0.8.0](https://github.com/JackNathan05/ai-model-debugger/releases/tag/v0.8.0) published 2026-12-30. The full model check passed again on 0.8.0 for all eight feature sets (2026-12-31). Open: a person from outside, before 1.0 ([invitation](Outside%20Test%20Invitation.md) is ready) |
| **Cross-cutting** | §8 Architecture · §9 Data structures · §10 NFRs · §11 Metrics · §12 Risks · §13 ADRs | ⬜ | n/a | |

---

## Table of Contents

- [Proof of Concept (§15)](#proof-of-concept-15)
- [Level 1: Visualization Platform](#level-1-visualization-platform)
  - [Phase 1.1](#phase-11-model-integration-and-execution-infrastructure) · [1.2](#phase-12-feature-extraction-and-feature-explorer) · [1.3](#phase-13-attribution-engine-and-graph-generation) · [1.4](#phase-14-intervention-laboratory) · [1.5](#phase-15-core-application-and-user-experience) · [1.6](#phase-16-level-1-validation-and-release)
- [Level 2: Automated Research Platform](#level-2-automated-research-platform)
  - [Phase 2.1](#phase-21-automated-feature-interpretation) · [2.2](#phase-22-automated-circuit-discovery) · [2.3](#phase-23-automated-experiment-generation) · [2.4](#phase-24-automated-causal-validation) · [2.5](#phase-25-automated-research-agent) · [2.6](#phase-26-research-workspace-and-reporting) · [2.7](#phase-27-level-2-validation-and-release)
- [Level 3: General-Purpose Interpretability Engine](#level-3-general-purpose-interpretability-engine)
  - [Phase 3.1](#phase-31-multi-architecture-model-support) · [3.2](#phase-32-automated-feature-discovery) · [3.3](#phase-33-advanced-circuit-discovery) · [3.4](#phase-34-cross-model-mechanistic-comparison) · [3.5](#phase-35-continuous-model-monitoring-and-behavior-investigation) · [3.6](#phase-36-advanced-research-agent) · [3.7](#phase-37-level-3-validation-and-release)
- [Cross-Cutting Requirements](#cross-cutting-requirements)
  - [System Architecture (§8)](#system-architecture-8) · [Core Data Structures (§9)](#core-data-structures-9) · [Non-Functional Requirements (§10)](#non-functional-requirements-10) · [Success Metrics (§11)](#success-metrics-11) · [Risk Mitigations (§12)](#risk-mitigations-12) · [ADR Log](#adr-log)
- [Out of Scope Reminders (§14)](#out-of-scope-reminders-14)

---

## Proof of Concept (§15)

> Keep the first build narrow. It only needs to prove the complete workflow works end to end before the platform expands.

### Reference Implementation Setup
- [x] Verify that compatible pretrained interpretability assets exist for **Gemma 2 2B** (SAEs, transcoders, Neuronpedia data). See [DG-1.1 findings](Research/DG-1.1%20Assets%20and%20Hardware%20Findings.md)
- [x] Confirm the hardware can run the reference model. **Result: it can't.** Gemma 2 2B crashes while loading on the RTX 2060 (tested 2026-12-14), so reference runs use a rented GPU (see `docs/cloud-worker.md`)
- [x] Build and test the cloud worker image before the first rental. _Image built and tested in Docker on the local GPU (2026-12-15): torch sees the RTX 2060 and `/capabilities` answers. No rental yet: the PoC runs locally (ADR-001 Amendment 1); first Gemma run on a rented GPU comes with Phase 1.6_
- [x] CI on GitHub: Python tests (CPU), frontend tests and build, worker image build. _Public repo [JackNathan05/ai-model-debugger](https://github.com/JackNathan05/ai-model-debugger) (MIT); first run passed 2026-12-15: Python 1m23s, frontend 29s, worker image 13m15s. Since 2026-12-15 each push to main also publishes the worker image, public, as `ghcr.io/jacknathan05/aimd-worker:<sha>` and `:latest` (docs/ci.md)_
- [x] If assets are unavailable, revisit model selection **before** building the rest of the prototype. _Not needed: Gemma Scope assets exist (see DG-1.1 findings)_
- [x] Set up a local or dedicated GPU execution environment (RTX 2060 + CUDA PyTorch + circuit-tracer in `.venv`)
- [x] Desktop-first web application shell. _Vite + React + TypeScript app with prompt, activation and feature panels (`frontend/`)_

### Processing Pipeline
> **Spike (2026-12-14):** steps 1, 3, 4, 7, 8 and 9 ran end-to-end via `experiments/memory_test.py` on the **development model** (Qwen3 0.6B) on the RTX 2060. They stay unchecked until they run on the reference model through the product, not a script. See ADR-001.
>
> **Update (2026-12-15):** steps 1 to 6 now run through the product (UI → API → worker) on the development model. Steps 7 to 9 need interventions (Phase 1.4). On Qwen3 0.6B the Dallas prompt is not answered with "Austin" (top tokens: " the" 21%, " a" 15%), so the demonstration scenario needs the reference model.
>
> **Done (2026-12-15):** all 9 steps run through the product on Qwen3 0.6B in the experiment "PoC demo: Tokyo to yen" (checked in the browser on the GPU). Jack decided the proof of concept runs on the development model with a prompt it answers correctly ([ADR-001 Amendment 1](ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)). Write-up: [PoC Demo: Tokyo → yen](Research/PoC%20Demo%20Tokyo%20to%20Yen.md)

- [x] 1. Execute the model on a user-submitted text prompt
- [x] 2. Capture internal activations
- [x] 3. Extract interpretable features
- [x] 4. Generate an attribution graph
- [x] 5. Display the graph
- [x] 6. Allow the user to select a feature
- [x] 7. Modify the selected feature's activation
- [x] 8. Re-execute the original model
- [x] 9. Compare the results

### Demonstration Scenario: *"Fact: the capital of the state containing Dallas is..."*
> **Replaced (2026-12-15, ADR-001 Amendment 1):** run as *"Fact: the currency of the country containing Tokyo is the"* → " yen" on Qwen3 0.6B, the same two-hop shape (city → hidden country → answer). Details: [PoC Demo: Tokyo → yen](Research/PoC%20Demo%20Tokyo%20to%20Yen.md)
- [x] Observe the original answer _" yen" 51%_
- [x] Identify geographic and relationship-related features _Japan features at " Tokyo" (L16:139039, L17:109547, …), "Japanese" and currency features at the last token_
- [x] Explore the relevant attribution graph _graph built for " yen" in the app_
- [x] Investigate the Texas-related representation _here the Japan representation: corpus examples and token activations in the feature details_
- [x] Suppress or modify the relevant feature
- [x] Execute the intervention
- [x] Compare the original and modified outputs _L17:109547 alone: " yen" 51% → 35%; six Japan features: 51% → 11%, with " US"/" dollar" rising_
- [x] Save the experiment _saved with research record (Supported); reopening restores output, graphs, interventions and record_
- [x] Establish the observed pathway experimentally; do not assume it from the published example

### PoC Acceptance Criteria
- [x] The model executes locally or on the designated GPU worker
- [x] Internal activations are captured
- [x] Compatible pretrained features can be extracted
- [x] An attribution graph is generated
- [x] The graph is interactively explorable
- [x] A feature can be selected and investigated
- [x] A real intervention can be applied to the original model
- [x] The modified execution can be compared with the baseline
- [x] The complete experiment can be saved and reproduced. _Repeat runs give identical results (sampled generation with a fixed seed, feature extraction), 2026-12-15_

---

# Level 1: Visualization Platform

**Objective:** A working AI model debugger for investigating individual prompts and exploring the internal computations behind model outputs, built on existing research and libraries.

## Phase 1.1: Model Integration and Execution Infrastructure

### Functional Requirements: Model Management
- [x] Support loading locally hosted open-weight models
- [x] Model selection interface
- [x] Display model name, architecture, parameter count and configuration
- [x] Display available interpretability assets for each model
- [x] Allow selecting an available feature dictionary or transcoder
- [x] Detect unsupported model architectures and incompatible interpretability assets (registry-level: `aimd.registry.resolve`, `aimd.fitcheck`)
- [x] Maintain a registry of supported models (`config/models.yaml`, `aimd.registry`)

### Functional Requirements: Model Execution
- [x] Allow users to submit text prompts
- [x] Generate model outputs
- [x] Capture token-level model activity
- [x] Support configurable generation parameters
- [x] Store prompt, output, model configuration and experiment metadata
- [x] Support deterministic execution where possible (fixed seeds, controlled sampling)

### Functional Requirements: Activation Extraction
- [x] Capture activations from supported transformer components (`aimd.activations`: resid_pre, mlp_in, mlp_out, attn_out, logits)
- [x] Support extraction from multiple model layers
- [x] Capture the residual stream and relevant intermediate computations
- [x] Store activations in a format suitable for downstream interpretability operations (Parquet, one row per component/layer/position)
- [x] Support token-level activation inspection (filtered single-token reads; UI view comes in Phase 1.2/1.5)

### Technical Requirements
- [x] Python
- [x] PyTorch
- [x] Hugging Face Transformers
- [x] GPU execution environment
- [x] FastAPI
- [x] Docker. _Worker image `aimd-worker:dev` (4.1 GB) built locally; verified 2026-12-15: torch 2.14.1+cu126 sees the RTX 2060 inside the container and `/capabilities` answers on the GPU. CI builds it on every push to main (passing 2026-12-15)_
- [x] Model execution separated from the frontend
- [x] GPU-intensive operations run in dedicated backend workers

### Deliverables
- [x] Functional model loader
- [x] Model registry
- [x] Prompt execution interface
- [x] Activation extraction pipeline
- [x] Backend API
- [x] Basic experiment storage

### Acceptance Criteria
- [x] A user can load a supported model
- [x] A user can submit a prompt and receive a model response
- [x] The system can capture internal activations
- [x] Activation data can be retrieved and inspected. _Activation inspector in the UI via `/api/jobs/{id}/activations` (verified on GPU 2026-12-15)_
- [x] Model and experiment metadata are saved
- [x] Unsupported configurations produce understandable errors

### 🚦 Decision Gate 1.1: Model and Execution Architecture
- [x] 1. Which model architecture will serve as the initial reference implementation?
- [x] 2. Gemma 2 2B, or choose the model by availability and maturity of pretrained interpretability assets?
- [x] 3. Which transformer components must be captured in the first release?
- [x] 4. One GPU worker or a distributed execution environment?
- [x] 5. Bring-your-own local model, or predefined models only?
- [x] **Required outcome:** documented reference model, supported execution configuration and agreed activation extraction interface
- [x] Reference implementation is reliable before model support expands. _The PoC implementation (Qwen3 0.6B, ADR-001 Amendment 1): full workflow verified on the GPU, repeat runs identical, 148 Python + 99 frontend tests. Gemma 2 2B still to run on a rented GPU before Phase 1.6 scientific validation_

**Decision:** _Accepted: Gemma 2 2B as the reference model (on a rented GPU, on demand); Qwen3 0.6B with lazy transcoders as the local development model; a single worker at a configurable address; predefined models only._
**ADR:** [ADR-001](ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)

---

## Phase 1.2: Feature Extraction and Feature Explorer

### Functional Requirements: Feature Extraction
- [x] Integrate an existing SAE, transcoder or cross-layer transcoder implementation
- [x] Load compatible pretrained feature dictionaries
- [x] Convert captured model activations into feature activations
- [x] Identify active features at each relevant token position
- [x] Display activation strengths
- [x] Support feature extraction across multiple layers
- [x] Preserve the relationship between original activations and extracted features. _A feature at layer L, position p links to the `mlp_in` vector at (L, p) it was computed from; the Feature explorer opens that row in the Activation inspector and checks that both jobs used the same tokens (`frontend/src/linking.ts`, 2026-12-15)_

### Functional Requirements: Feature Explorer
- [x] View active features associated with a prompt
- [x] Search features by identifier or description. _Identifier (16259, L24:16259, L24) or any words, matched against descriptions; checked in the UI 2026-12-15 (mock descriptions; no real ones yet)_
- [x] Sort features by activation strength
- [x] Filter by model layer
- [x] Inspect feature activation patterns across tokens
- [x] View example text that activates a feature. _Top 10 contexts per feature from 3,000 Pile-10k contexts, all 28 layers (data/dictionary, 187 MB, built locally in 55 min); verified on L24:16259 2026-12-15_
- [x] Inspect feature descriptions and metadata. _Metadata, corpus frequency and max activation shown; descriptions via "Describe with Claude", which uses the signed-in Claude Code CLI (or the Anthropic API). First real labels 2026-12-15, e.g. L17:109547 "Japanese name/word continuation subword tokens", L20:60979 "currency and monetary instrument terms"_
- [x] Navigate from a feature to its related connections. _"Show in attribution graph" in the feature details; "Open in Feature explorer" goes back_

### Functional Requirements: Feature Details Panel
- [x] Feature identifier
- [x] Layer or computational location
- [x] Activation strength
- [x] Associated token positions
- [x] Feature description, when available. _Shown in the details panel and feature list when one exists (Claude-written, marked as an LLM suggestion with the model and date; checked in the app 2026-12-15); Neuronpedia link for Gemma Scope (untested until we run Gemma)_
- [x] Example activating contexts. _Top 10 corpus contexts in the details panel, firing token highlighted_
- [x] Relevant upstream and downstream features. _In the attribution graph's details panel, reached from the feature details_
- [x] Available intervention controls. _"Intervene" section: choose tokens, suppress / scale / set a value, keep attention fixed, optional generated text; results compared with the baseline and listed under the feature (checked on the GPU 2026-12-15)_

### Deliverables
- [x] Feature extraction integration
- [x] Feature dictionary management. _Transcoder sets in the model registry with pinned revisions and cache detection_
- [x] Feature browser
- [x] Feature details panel. _Example contexts, descriptions, links to the feature's connections in the graph, and intervention controls_
- [x] Token-level activation visualization

### Acceptance Criteria
- [x] Features can be extracted from captured activations using a compatible pretrained dictionary
- [x] Active features are displayed with numerical activation values
- [x] Users can inspect individual features
- [x] Feature details stay in sync with the selected prompt and model
- [x] Feature metadata is traceable to its source

### 🚦 Decision Gate 1.2: Feature Representation Strategy (major architectural decision)
- [x] 1. SAEs, transcoders, cross-layer transcoders, or several approaches?
- [x] 2. Abstract the extraction methods behind a common interface?
- [x] 3. How will feature identifiers and metadata be stored?
- [x] 4. How will overlapping, polysemantic or poorly understood features be handled?
- [x] 5. Import feature descriptions from existing research, or generate them in the app? _Both: Neuronpedia links for Gemma Scope; generated in the app for the Qwen dev transcoders, which Neuronpedia does not cover (decided 2026-12-15, see docs/feature-dictionary.md)_
- [x] **Required outcome:** standardized feature representation schema that supports future extraction methods without a frontend redesign
- [x] The platform does not assume every feature maps to one clean, human-understandable concept

**Decision:** _Accepted 2026-12-15: per-layer transcoders for Level 1 (cross-layer next, SAEs deferred); one method-neutral schema with a small adapter per method in the worker; features keyed by (set, revision, layer, index); descriptions are optional, versioned LLM suggestions shown with the evidence._
**ADR:** [ADR-002](ADRs/ADR-002%20Feature%20Representation%20Strategy.md)

---

## Phase 1.3: Attribution Engine and Graph Generation

### Functional Requirements: Attribution Calculation
- [x] Integrate an existing attribution graph implementation. _circuit-tracer 0.5.5 `attribute()` in the worker; about 2 minutes per graph on the RTX 2060 including model load_
- [x] Calculate contributions between relevant features
- [x] Identify influential upstream and downstream features. _Strongest inputs and outputs listed for each node_
- [x] Support attribution tracing from a selected output token. _Picker: the most likely tokens (automatic), or any of the top-10 predictions or a typed single token; several saved graphs per prompt with a switcher (checked on the GPU: " yen" graph, multi-token " New York" rejected with a clear message)_
- [x] Rank connections by estimated contribution
- [x] Preserve attribution values and computational metadata. _Pruned graph and pruning settings saved as the job result, with the experiment's reproducibility record_

### Functional Requirements: Graph Generation (auto-generated directed graph)
- [x] Feature nodes
- [x] Input and output token nodes where appropriate
- [x] Directed connections
- [x] Attribution values
- [x] Layer information
- [x] Computational relationships
- [x] Relevant model output information

### Functional Requirements: Graph Interaction
- [x] Zoom and pan
- [x] Select individual nodes
- [x] Select individual connections
- [x] Expand upstream connections
- [x] Expand downstream connections
- [x] Hide irrelevant nodes
- [x] Filter by layer
- [x] Filter by attribution strength
- [x] Highlight paths between selected nodes
- [x] Isolate a feature and its surrounding circuit
- [x] Reorganize the graph
- [x] Reset the graph to its original state

### Functional Requirements: Node Details
- [x] Selecting a node opens a details panel: feature info, activation strength, attribution relationships, available interventions. _Intervene section in the node details (same controls as the feature details)_

### Functional Requirements: Graph Performance
- [x] Support graphs with large numbers of nodes and connections. _Benchmarked on synthetic graphs: 1,500 nodes / 25,000 edges filters in 11 ms; WebGL drawing for large graphs (zoom frames 66–71 ms vs 240–310 ms); real 3,000-edge graphs draw at ~33 ms per frame_
- [x] Graph pruning and relevance filtering. _Worker prunes with circuit-tracer (node 0.8, edge 0.98), keeps at most 200 features and 3,000 edges; the UI hides edges under 5% of the strongest by default_
- [x] Do not render every possible connection by default
- [x] Hidden connections remain reachable through expansion. _Filtered edges expand in place; edges cut by pruning or the display caps load from a saved reserve (up to 50,000 edges per graph) via "Load hidden inputs/outputs" (API checked on the GPU 2026-12-15)_

### Deliverables
- [x] Attribution calculation integration
- [x] Graph generation pipeline
- [x] Interactive graph interface
- [x] Node and connection inspection
- [x] Graph filtering and expansion

### Acceptance Criteria
- [x] A user can generate an attribution graph for a supported prompt. _verified on the GPU in the UI 2026-12-15 (Dallas prompt, Qwen3 0.6B)_
- [x] Graph nodes correspond to actual extracted features or explicitly identified model components
- [x] Connections display their attribution values
- [x] Selecting a node displays relevant feature information
- [x] Users can explore upstream and downstream relationships
- [x] Graph data can be exported and saved. _Saved with the experiment (reopening shows it); "Export JSON" downloads it with model and transcoder revisions_

### 🚦 Decision Gate 1.3: Attribution and Graph Semantics
- [x] 1. Which attribution algorithm is used initially?
- [x] 2. Which connections are represented as edges?
- [x] 3. How are attribution values normalized and displayed?
- [x] 4. How are positive and negative contributions represented?
- [x] 5. How does graph pruning work?
- [x] 6. How are direct contributions distinguished from reconstructed or estimated relationships?
- [x] 7. Graphs around the entire output, or per output token?
- [x] **Required outcome:** documented graph data schema, attribution methodology and visualization standard
- [x] The interface clearly distinguishes an attribution estimate from a validated causal relationship

**Decision:** _Accepted 2026-12-15 (Jack): circuit-tracer direct effects, signed raw weights scaled to the strongest edge, blue positive / red negative, node 0.8 / edge 0.98 pruning with a saved reserve, graphs per next-token target. See ADR-003._
**ADR:** [ADR-003](ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md) (Accepted)

---

## Phase 1.4: Intervention Laboratory

> The PRD calls this one of the most important components of the product.

### Functional Requirements: Intervention Controls
- [x] Suppress a selected feature _"Suppress" in feature and graph-node details (2026-12-15)_
- [x] Amplify a selected feature _"Scale" by any factor_
- [x] Set a feature to a specified activation value
- [x] Replace or patch one feature activation with another _"Patch from…": the same feature's value at another token, or from another experiment's prompt (same model and transcoders). GPU check 2026-12-15: patching from an identical prompt changes nothing (KL 0.000)_
- [x] Intervene at selected token positions _Choose tokens; defaults to where the feature fired_
- [x] Intervene at selected computational locations _Per ADR-004 the location is the chosen feature's layer (its MLP output) at the chosen tokens; results record it, e.g. "MLP output, layer 17, token 9". Other locations (attention heads, arbitrary directions) are out of scope for Level 1_
- [x] Compare multiple interventions _Intervention laboratory: several features in one run ("Add to group"), and a compare table over any past runs_

### Functional Requirements: Experiment Execution
- [x] Preserve the original model execution as a baseline
- [x] Apply the requested intervention to the original model _circuit-tracer feature_intervention on the real model, attention frozen by default_
- [x] Execute the modified model
- [x] Capture the modified activations _Each run reports the 20 downstream features whose activation changed most, plus each intervened feature before and after_
- [x] Record the modified output _Next-token probabilities, and optional generated text_
- [x] Calculate differences between baseline and intervention _Probability change per token and KL divergence_
- [x] Preserve all intervention parameters _Echoed into each saved result_

### Functional Requirements: Comparison Interface
- [x] Original model output
- [x] Modified model output
- [x] Token probability differences
- [x] Changes in relevant feature activations _"Changed downstream features", linked to the Feature explorer_
- [x] Changes in attribution relationships, where available _Not available in Level 1 by decision (ADR-004): re-tracing a graph under an intervention takes minutes. Results instead check the change against the saved graph's predicted direction ("agrees" / "disagrees")_
- [x] Intervention parameters
- [x] Side-by-side original vs. modified view

### Functional Requirements: Experiment Safety
- [x] Interventions run on isolated execution instances or controlled model state _Temporary hooks during the forward pass_
- [x] Original model weights are never modified _Interventions are hooks; weights are not written_
- [x] Every intervention is reversible _Nothing persists after the job_
- [x] Experiments preserve the original baseline
- [x] Failed interventions do not corrupt future experiments _Tested on the real intervention code (CPU) and through the worker service: after a failure mid-intervention, no hooks remain and the next baseline equals a clean run_

### Deliverables
- [x] Intervention execution engine
- [x] Feature manipulation controls
- [x] Original-vs-modified comparison interface _Both attention modes side by side, with the evidence level_
- [x] Intervention history _Listed under the feature, restored on reopen_
- [x] Experiment metadata storage

### Acceptance Criteria
- [x] A user can select a feature and suppress or amplify it _Done in the app for the PoC (L17:109547: yen 51% to 35%)_
- [x] The intervention is applied to the original model, not just to a visualization
- [x] The system produces a new model execution
- [x] The resulting output can be compared with the original
- [x] Intervention parameters and results are saved
- [x] The user can reproduce an experiment _"Reproduce" re-runs a saved intervention and compares; on the GPU (2026-12-15) the reproduction matched exactly (max difference 0.0)_

### 🚦 Decision Gate 1.4: Intervention Semantics and Scientific Validity
- [x] 1. How will feature activations be modified?
- [x] 2. Which intervention operations are supported?
- [x] 3. How do feature interventions map back into the original model's computational space?
- [x] 4. How are token positions and intervention locations selected?
- [x] 5. How are out-of-distribution activation values handled?
- [x] 6. How are intervention results distinguished from natural model behavior?
- [x] 7. What counts as sufficient evidence that an intervention had a causal effect?
- [x] **Required outcome:** validated intervention methodology and documented experiment execution contract
  - Early evidence: [DG-1.4 Early Intervention Evidence](Research/DG-1.4%20Early%20Intervention%20Evidence.md) (development model; frozen vs unfrozen attention differ a lot)
- [x] A change in output is never automatically presented as proof of a simple or exclusive causal role

**Decision:** _Accepted 2026-12-15 (Jack): set the feature to a target value via circuit-tracer `feature_intervention` on the real model (error term kept); suppress / scale / set / patch, combined and compared; both attention modes by default; out-of-range values flagged, not blocked; evidence levels 0–3 with matched random controls. See ADR-004._
**ADR:** [ADR-004](ADRs/ADR-004%20Intervention%20Semantics%20and%20Evidence.md) (Accepted)

---

## Phase 1.5: Core Application and User Experience

### Interface Area 1: Prompt and Output Panel
- [x] Model selection
- [x] Prompt editor
- [x] Generation controls
- [x] Original model response
- [x] Token-level inspection

### Interface Area 2: Feature Explorer
- [x] Active features
- [x] Feature search
- [x] Layer filtering
- [x] Activation strengths
- [x] Feature metadata. _Including Claude-written descriptions (2026-12-15)_

### Interface Area 3: Attribution Graph
- [x] Interactive directed graph
- [x] Feature nodes
- [x] Connection weights
- [x] Path exploration
- [x] Graph filtering

### Interface Area 4: Intervention Laboratory
- [x] Feature modification controls
- [x] Intervention execution
- [x] Experiment comparison _Compare table across interventions_
- [x] Intervention history

### Interface Area 5: Experiment Workspace
- [x] Saved experiments
- [x] Experiment metadata
- [x] Previous results _Reopening restores output, graphs, interventions and the research record_
- [x] Graph snapshots _Saved graphs per prompt_
- [x] Reproducibility information _"Reproducibility details" panel_

### Additional Requirements
- [x] Responsive, desktop-first interface _Checked at 1024 px with no horizontal overflow (2026-12-15); below 1024 px the experiment list moves above the panels (ADR-005)_
- [x] Persistent experiment context
- [x] Clear loading and execution states
- [x] Useful error messages
- [x] Tooltips for technical terminology
- [x] Research Mode (detailed technical data: activations, layers, feature IDs, attribution values, intervention settings) _Every ID, number, setting and table, expanded (ADR-005)_
- [x] Exploration Mode (simplified descriptions, guided workflows) _Claude-written names first, strength words, a simpler graph, Suppress-first interventions, plain summaries, and a "What next?" guide through the 8 steps_
- [x] Both modes run on the same underlying data and experiment infrastructure (§3.3) _One screen, two presentations: switching makes no API calls and keeps the selection (checked in the browser 2026-12-15). Evidence levels, out-of-range warnings, "Claude-written" marks and §10.5 category tags show in both_
- [x] Exportable graph data
- [x] Exportable experiment reports _"Download report" (one HTML page, or Markdown) built from saved results, every section tagged with its §10.5 category; "Export all data" zips every result as JSON_
- [x] Users can move between workflow steps without losing the original experiment's context (§4)

### Technology Stack (proposed; confirm at decision gates)
- [x] Frontend: React + TypeScript + Cytoscape.js. _React 19, TypeScript, Cytoscape.js 3.35 (graph view loaded on demand)_
- [x] Backend: Python + FastAPI + PyTorch
- [x] Interpretability: Circuit Tracer (where compatible), TransformerLens (where appropriate), Neuronpedia-compatible feature data. _circuit-tracer 0.5.5 on TransformerLens; Neuronpedia links for Gemma Scope_
- [x] Storage: PostgreSQL + Parquet for large activation datasets. _Confirmed at DG 1.5 ([ADR-005](ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md)): SQLite + Parquet; PostgreSQL deferred until there is more than one user_
- [x] Infrastructure: Docker, separate GPU execution workers, Redis + Celery for background jobs. _Confirmed at DG 1.5 ([ADR-005](ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md)): Docker worker image and a separate GPU worker; jobs run in the worker's own queue. Redis/Celery deferred until there is more than one worker_

### Deliverables
- [x] Complete application interface _All five interface areas, both modes, reports and export_
- [x] Integrated backend services _The API serves the built interface: worker + API is the whole product at http://localhost:8000_
- [x] Graph visualization environment
- [x] Experiment workspace _Experiment list, reopen, research record, delete, report and export (no accounts or projects in Level 1, per ADR-005)_
- [x] User documentation _[docs/user-guide.md](../docs/user-guide.md): getting started, both modes, and the Tokyo → yen walkthrough_

### Acceptance Criteria: full workflow without touching backend code
- [x] 1. Load a supported model
- [x] 2. Submit a prompt
- [x] 3. Inspect its internal features
- [x] 4. Generate an attribution graph
- [x] 5. Select and investigate a feature
- [x] 6. Perform an intervention _PoC walkthrough 2026-12-15_
- [x] 7. Compare the results
- [x] 8. Save the experiment

### 🚦 Decision Gate 1.5: Product Architecture and UX
- [x] 1. Standalone desktop app or browser-based app? _Browser app served locally by the API_
- [x] 2. Model execution local, remote, or both? _Both, one worker at a time (ADR-001)_
- [x] 3. How will model and experiment state persist? _SQLite + immutable JSON results + Parquet in one data folder; delete and export per experiment_
- [x] 4. Do users need accounts and project workspaces? _Not in Level 1; revisit at Phase 2.6_
- [x] 5. How do Research Mode and Exploration Mode differ? _One screen, two presentations of the same data; transparency markers in both_
- [x] 6. Which operations are synchronous and which are background jobs? _GPU work is background jobs in the worker queue; everything else synchronous_
- [x] **Required outcome:** complete architecture and user experience specification

**Decision:** Browser-based and local-first, with a local or rented worker. SQLite + JSON + Parquet; PostgreSQL, Redis/Celery and accounts deferred. Research and Exploration modes are two presentations of one screen. Accepted by Jack 2026-12-15.
**ADR:** [ADR-005](ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md)

---

## Phase 1.6: Level 1 Validation and Release

### Functional Validation
- [x] Model loading _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Activation extraction _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Feature extraction _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Attribution graph generation _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Graph navigation _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Intervention execution _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Output comparison _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Experiment persistence _Passed on 4 prompts on the GPU, 2026-12-15 ([Level 1 Validation](Research/Level%201%20Validation.md))_

### Scientific Validation (using published interpretability examples)
- [x] Dallas → Texas → Austin reference experiment (if compatible assets are available) _Run 2026-12-26 on Gemma 2 2B on a rented L4: matches the published example within 2 points ([Level 1 Validation](Research/Level%201%20Validation.md))_
- [x] Expected features activate _All 18 published features fire_
- [x] Relevant connections appear _All the published links between the groups are in the graph_
- [x] Graph is consistent with the documented experiment _All 18 features are in the shown graph_
- [x] Interventions produce the expected changes _All six published interventions, with attention fixed. With attention free, "capital" no longer flips the answer_
- [x] Limitations are clearly communicated _[docs/known-limitations.md](../docs/known-limitations.md); evidence levels and caveats in the UI and reports_

### Deliverables
- [x] Stable Level 1 release _[v0.1.0](https://github.com/JackNathan05/ai-model-debugger/releases/tag/v0.1.0), 2026-12-27_
- [x] Reference experiments _Tokyo → yen (PoC), Madrid → Spanish, Jordan → basketball, France → Paris on Qwen3 0.6B, rerunnable with `experiments/validate_level1.py`. Dallas → Austin on Gemma 2 2B with `experiments/validate_dallas.py` (2026-12-26)_
- [x] Technical documentation _[docs/architecture.md](../docs/architecture.md), [docs/api-spec.md](../docs/api-spec.md)_
- [x] Known limitations document _[docs/known-limitations.md](../docs/known-limitations.md)_
- [x] Initial performance benchmarks _RTX 2060: full investigation ≈ 2½ min of GPU time per prompt, peak 4.0 GB ([Level 1 Validation](Research/Level%201%20Validation.md))_

### 🚦 Decision Gate 1.6: Level 1 Product Readiness
- [x] 1. Is the platform reliable enough for repeated experiments? _Yes, for one user on one PC_
- [x] 2. Are graph outputs scientifically useful? _For forming hypotheses, not as proof; compared with one published example on 2026-12-26, which it matched_
- [x] 3. Can users independently understand and operate the interface? _Accepted by Jack 2026-12-27. No walkthrough by another person is recorded, so nothing may claim that others have used it (ADR-006)_
- [x] 4. Are interventions reproducible? _Yes, on the same machine_
- [x] 5. Are the core interfaces stable enough for automation? _Mostly; saved results get a format version before 2.1_
- [x] 6. Which limitations must be addressed before automated research is introduced? _Table in ADR-006, by phase_

**Decision:** _Accepted 2026-12-24 (Jack): start Level 2, with each known gap tied to the phase that needs it closed_
**ADR:** [ADR-006](ADRs/ADR-006%20Level%201%20Readiness.md) (Accepted)

### ✅ Level 1 Exit Criteria
- [x] The application reliably supports manual investigations of model internals using supported models and pretrained interpretability assets _Validated on Qwen3 0.6B and Gemma 2 2B. Llama 3.2 1B is listed but untested_

---

# Level 2: Automated Research Platform

**Objective:** An AI-assisted research environment that investigates model behavior automatically and produces evidence-backed reports.

## Phase 2.1: Automated Feature Interpretation

### Functional Requirements: Feature Context Collection (per feature)
- [x] Strongly activating examples _At least 40% of the feature's maximum, from all its firings on the corpus_
- [x] Weakly activating examples _Medium, 10% to 40%. Below 10% is counted but not used: measured to be mostly noise (ADR-007)_
- [ ] Suppressing examples, where applicable _Not built. Transcoder features are never negative, so no text "suppresses" one directly; texts where it stays silent on the same token are used instead_
- [x] Associated tokens
- [x] Layer information
- [x] Activation distributions _Counts of strong, medium and faint firings_
- [x] Related features _Features that share at least 2 of the 10 strongest examples_

### Functional Requirements: Automated Description Generation (LLM)
_Pipeline built 2026-12-15 (aimd.dictionary.label: label, explanation, example contexts, self-reported confidence). Run through the Claude Code CLI: Since 2026-12-24 written from strong, medium and silent texts. 30 more described and tested in one batch, 2026-12-24._
- [x] Short feature label
- [x] Detailed feature description
- [x] Example contexts
- [x] Potential semantic interpretations _"Would also fit", from Claude_
- [x] Confidence or uncertainty indicators _Test status and score, next to Claude's own guess_

### Functional Requirements: Feature Validation
- [x] Test generated descriptions against additional examples _Up to 40 unseen texts per test_
- [x] Identify examples consistent with the description _Counted per group; only the wrong texts are listed_
- [x] Identify examples inconsistent with the description
- [x] Identify potentially polysemantic behavior _Claude's flag, plus a warning on features that fire on over 1% of tokens_
- [x] Identify features that cannot be reliably interpreted _Status "Not supported"_

### Functional Requirements: Feature Search
- [x] Natural-language feature search (e.g. "Find features associated with geographic locations") _Local embedding model; covers described features only_
- [x] Return candidate features with supporting evidence

### Deliverables
- [x] Automated feature labeling pipeline _One feature at a time, on request_
- [x] Feature interpretation model integration
- [x] Feature description database _Append-only files next to the dictionary_
- [x] Semantic feature search
- [x] Description validation interface

### Acceptance Criteria
- [x] Descriptions can be generated for previously unlabeled features
- [x] Descriptions include supporting examples
- [x] Users can inspect the evidence behind each description
- [x] Ambiguous or inconsistent features can be flagged
- [x] Generated labels are not automatically treated as ground truth

### 🚦 Decision Gate 2.1: Feature Interpretation Strategy
- [x] 1. Which LLM generates feature descriptions? _Claude Opus 5.5 (`claude-opus-5-5`), low effort, with server-side refusal fallback; the model that actually answered is stored with each label_
- [x] 2. Descriptions from a single feature's examples, or from relationships with surrounding features? _A single feature's own texts. Related features are shown to the user but not given to Claude_
- [x] 3. How is confidence calculated? _A test on unseen texts. It rejects unrelated descriptions, but can't tell similar ones apart; cut-offs are provisional_
- [x] 4. How are feature descriptions versioned? _Append-only labels.jsonl per dictionary (transcoder set + revision); each line has model, prompt_version, date and examples used; the latest line wins_
- [x] 5. Can users correct labels? _Yes: confirm, correct, reject, or write their own. A person's version is shown first_
- [x] 6. How are contradictory interpretations handled? _All are kept and shown with their tests, never merged_
- [x] **Required outcome:** standardized feature interpretation process with evidence tracking and human review

**Decision:** Accepted by Jack, 2026-12-24
**ADR:** [ADR-007](ADRs/ADR-007%20Feature%20Interpretation%20Strategy.md) (Accepted)

---

## Phase 2.2: Automated Circuit Discovery

### Functional Requirements
- [x] Identify high-attribution pathways
- [x] Detect clusters of related features
- [x] Identify features with unusually high influence
- [x] Find repeated computational patterns _Features that appear in the circuits of two or more prompts_
- [x] Detect potential shortcuts and direct associations _Pathways through no feature or one feature are labelled_
- [x] Identify alternative pathways contributing to the same output
- [x] Highlight features with significant positive or negative contributions
- [x] Generate simplified circuit summaries

### Functional Requirements: Circuit Exploration
- [x] Handle requests like "Find the most influential pathways contributing to this output"
- [x] Return candidate pathways
- [x] Return important features
- [x] Return attribution values
- [x] Return supporting graph evidence
- [x] Return alternative pathways
- [x] Return potential uncertainties

### Functional Requirements: Circuit Comparison
- [x] Across different prompts
- [x] Across different output tokens
- [x] Across different model layers
- [ ] Across different model versions _Left for later (ADR-008 decision 8): feature numbers mean different things there_
- [ ] Across different feature extraction configurations _Left for later: one feature set per model today_

### Deliverables
- [x] Automated graph analysis engine
- [x] Circuit discovery algorithms
- [x] Circuit clustering
- [x] Circuit ranking
- [x] Circuit comparison interface

### Acceptance Criteria
- [x] Candidate pathways are identified without manual node selection
- [x] Candidate circuits can be ranked and filtered
- [x] Users can inspect the original graph behind every identified circuit
- [x] Alternative pathways are preserved, not hidden
- [x] Results are reproducible

### Still open
- [x] Test whole circuits against the new controls in the real model _2026-12-26: Paris, basketball, Spanish and yen each beat all 10 controls (ADR-008, findings 17 and 18). Loading first had to be changed to use less memory: `worker/lean_load.py`_

### 🚦 Decision Gate 2.2: Circuit Definition and Discovery
- [x] 1. What qualifies as a circuit?
- [x] 2. Define circuits by attribution thresholds, graph topology, functional behavior, or a combination?
- [x] 3. How are multiple pathways contributing to one output handled?
- [x] 4. How does graph simplification work?
- [x] 5. Which circuit discovery methods are computationally practical?
- [x] 6. How is circuit importance measured?
- [x] **Required outcome:** documented circuit definition and repeatable circuit discovery methodology

**Decision:** A candidate circuit is a small set of features (20 by default) with the edges between them, found in a saved graph and ranked by throughput. It becomes a tested circuit only at evidence level 2. Accepted by Jack 2026-12-25.
**ADR:** [ADR-008](ADRs/ADR-008%20Circuit%20Definition%20and%20Discovery.md) (Accepted)

---

## Phase 2.3: Automated Experiment Generation

### Functional Requirements: Hypothesis Generation
- [x] "Feature A appears to contribute to Feature B"
- [x] "Feature B may be necessary for the model to produce Output C"
- [x] "Feature A may be a direct association rather than an intermediate computation"
- [x] "Two prompts may use different internal pathways to produce the same answer"
- [x] "A specific feature may contribute to an unexpected model behavior"

### Functional Requirements: Experiment Planning (per hypothesis)
- [x] The hypothesis being tested
- [x] Relevant features
- [x] Intended intervention
- [x] Expected results
- [x] Alternative possible results
- [x] Reasoning behind the experiment

### Functional Requirements: Experiment Types
- [x] Feature ablation
- [x] Feature amplification
- [ ] Feature replacement (by hand with Set value; not suggested)
- [ ] Activation patching (by hand with Patch; not suggested)
- [x] Prompt comparison
- [x] Token position comparison
- [x] Feature necessity testing
- [ ] Feature sufficiency testing, where methodologically appropriate (not built: ADR-009 treats it as exploratory only)

### Deliverables
- [x] Hypothesis generation engine
- [x] Experiment planning system
- [x] Experiment configuration interface
- [x] Experiment queue (approved tests run one at a time; the queue survives a worker restart since 2026-12-27)

### Acceptance Criteria
- [x] Experiments can be proposed from an existing attribution graph
- [x] Every experiment has an explicit hypothesis
- [x] Expected outcomes are documented before execution
- [x] Users can review and approve experiments
- [x] Experiments can be executed individually
- [x] _Added by ADR-009:_ run "A affects B" and "direct or not" once on the real model _2026-12-26, results in ADR-009_

### 🚦 Decision Gate 2.3: AI Research Assistant Autonomy
- [x] 1. Should the AI only recommend experiments, or also execute them automatically?
- [x] 2. Which experiments require explicit user approval?
- [x] 3. How is experiment complexity limited?
- [x] 4. How are invalid or redundant experiments prevented?
- [x] 5. Predefined templates or LLM-generated plans?
- [x] 6. How is an interesting hypothesis distinguished from a well-supported one?
- [x] **Required outcome:** defined autonomy model, approval process and experiment specification format
- [x] Initial implementation requires user approval before any experiment that modifies model activity

**Decision:** The app suggests, the user approves each experiment. Seven fixed templates, no LLM. The prediction is locked at approval, repeats and oversized tests are refused, and failures are always counted. Accepted by Jack 2026-12-26.
**ADR:** [ADR-009](ADRs/ADR-009%20Experiment%20Generation%20and%20Approval.md) (Accepted)

---

## Phase 2.4: Automated Causal Validation

### Functional Requirements
- [ ] Automatically execute proposed interventions
- [x] Compare intervention results with baseline behavior
- [x] Measure changes in token probabilities
- [x] Measure changes in feature activations
- [x] Test whether proposed pathways are necessary for a behavior
- [ ] Test whether selected features can reproduce aspects of a behavior
- [x] Identify interventions with unexpected results
- [x] Flag inconsistencies between attribution predictions and observed behavior

### Functional Requirements: Validation Categories (based on documented criteria)
- [x] Supported by intervention
- [x] Partially supported
- [x] Not supported
- [x] Inconclusive
- [x] Invalid experiment
- [x] Classification criteria documented

### Functional Requirements: Validation Report Contents
- [x] Original hypothesis
- [x] Original graph
- [x] Intervention details
- [x] Expected result
- [x] Observed result
- [x] Quantitative comparison
- [x] Limitations
- [x] Conclusion

### Deliverables
- [ ] Automated intervention execution
- [x] Validation scoring system
- [x] Experiment comparison engine
- [x] Causal validation reports

### Acceptance Criteria
- [ ] Experiments generated in Phase 2.3 can be executed
- [x] Observed outcomes are compared against predicted outcomes
- [x] Results are recorded against the original hypothesis
- [x] Unsupported hypotheses are explicitly identified
- [x] Users can inspect validation evidence

### 🚦 Decision Gate 2.4: Causal Evidence Standards (critical scientific decision)
- [x] 1. What evidence is sufficient to classify a hypothesis as supported?
- [x] 2. Which metrics are used?
- [x] 3. How are interactions between features tested?
- [x] 4. How are confounding effects identified?
- [x] 5. How are intervention artifacts detected?
- [x] 6. When does the system report inconclusive results?
- [x] 7. Are multiple independent interventions required before assigning confidence?
- [x] **Required outcome:** documented causal validation framework
- [x] Automated confidence scores never imply stronger evidence than the experiments provide

**Decision:** Five verdicts from fixed rules, no score. "Supported" needs every part of a locked prediction, 10 matched controls, both attention modes and a second run at half strength.
**ADR:** [ADR-010](ADRs/ADR-010%20Causal%20Evidence%20Standards.md) (accepted 2026-12-26)

---

## Phase 2.5: Automated Research Agent

### Before starting (ADR-006)
- [x] A way to stop a running job (ADR-005 Amendment 1)
- [x] A limit on jobs per investigation (200 per experiment)
- [x] A queue that survives a worker restart
- [x] Stopping a job checked on a real GPU (2026-12-27: a running test ended 0.8 seconds after Stop)

### Functional Requirements: Agent Workflow (e.g. "Investigate why the model associates Dallas with Austin")
- [x] 1. Identify the relevant model and prompt
- [x] 2. Retrieve available interpretability assets
- [x] 3. Execute the prompt
- [x] 4. Inspect active features
- [x] 5. Generate an attribution graph
- [x] 6. Identify relevant pathways
- [x] 7. Form hypotheses
- [x] 8. Generate proposed experiments
- [x] 9. Execute approved experiments
- [x] 10. Evaluate the results
- [x] 11. Produce a final report

### Functional Requirements: Agent Capabilities
- [x] Natural-language task interpretation
- [x] Tool selection
- [x] Experiment planning
- [x] Graph analysis
- [x] Feature interpretation
- [x] Controlled experiment execution
- [x] Result evaluation
- [x] Report generation

### Functional Requirements: Agent Restrictions
- [x] Never fabricates features, activations or attribution values
- [x] Never reports an experiment as completed unless it was executed
- [x] Distinguishes generated interpretations from measured results
- [x] Preserves experiment provenance
- [x] Never silently modifies baseline configurations
- [x] Exposes uncertainty and incomplete investigations

### Deliverables
- [x] Research agent
- [x] Tool orchestration layer
- [x] Agent execution history
- [x] Research task interface
- [x] Automated research reports

### Acceptance Criteria
- [x] A user can start an investigation in natural language
- [x] The agent can complete the supported research workflow (2026-12-27, Qwen3 0.6B, tests chosen by the app's ranking, not by Claude)
- [x] Every reported result links to actual experiment data
- [x] The user can inspect each step
- [x] The agent can tell when it lacks sufficient information

### Still open (ADR-011)
- [x] ADR-010 Amendment 2 checked on the real model (2026-12-27: all three limits held, one only just)
- [x] The real Claude tried once (2026-12-27)
- [x] 8 investigations on the real model with the simple rule (2026-12-27; the one on refusals did not test what it was meant to)
- [x] The same 8 with Claude (2026-12-27: it answered 2 of 6, the ranking 3 of 6, so the ranking stays the default)
- [x] Links between features alone no longer count as "Found on this prompt" (decided by Jack, 2026-12-27)
- [x] Running a whole investigation without approval (2026-12-27, tested with a pretend model)
- [x] One such investigation on the real model (2026-12-27: 3 on Qwen3 0.6B, nothing asked after the setup)
- [x] The last test of the limit is kept free for the check on other prompts (2026-12-27)

### 🚦 Decision Gate 2.5: Agent Architecture
- [x] 1. Single orchestrator or specialized agents?
- [x] 2. Which tools can the agent invoke?
- [x] 3. How is execution state maintained?
- [x] 4. How are failed experiments retried?
- [x] 5. Which operations require approval?
- [x] 6. How does the agent avoid circular or redundant investigations?
- [x] 7. Should the agent support parallel experiment execution?
- [x] **Required outcome:** defined agent architecture with explicit tool permissions, execution boundaries and reproducibility requirements

**Decision:** accepted 2026-12-27. One loop run by the app; Claude picks from a list; approval by round; fixed limits; everything saved and repeatable
**ADR:** [ADR-011](ADRs/ADR-011%20Research%20Agent%20Architecture.md)

---

## Phase 2.6: Research Workspace and Reporting

### Functional Requirements
- [x] Save research projects
- [x] Organize experiments
- [x] Compare investigation results
- [x] Annotate features and circuits
- [x] Add notes to graphs
- [x] Share experiment configurations
- [x] Export reports
- [x] Reproduce previous experiments

### Functional Requirements: Report Contents
- [x] Research question
- [x] Model and configuration
- [x] Prompt and output
- [x] Feature interpretations
- [x] Attribution graph
- [x] Identified pathways
- [x] Hypotheses
- [x] Interventions
- [x] Experimental results
- [x] Confidence and limitations
- [x] Final findings

### Deliverables
- [x] Research project management
- [x] Experiment history
- [x] Report generation
- [x] Export functionality
- [x] Reproducibility tools

### Checks before calling it done (ADR-012)
- [x] The present database opens in the new version and every report has the same numbers
- [x] A project is saved, opened in an empty installation and saved again, all equal
- [x] At least 20 harmful files refused, nothing left behind _(37)_
- [x] One investigation made on the rented GPU is repeated on the PC _(9 of 9 tests the same)_
- [x] No key, computer name or folder path in a project file

### 🚦 Decision Gate 2.6: Research Data and Collaboration
- [x] 1. Are projects private or shareable?
- [x] 2. Is multi-user collaboration required?
- [x] 3. How is experiment data versioned?
- [x] 4. How long is activation data retained?
- [x] 5. How do reports reference the underlying data?
- [x] 6. Can experiments be exported and reproduced on another installation?
- [x] **Required outcome:** durable research data model and project management strategy

**Decision:** private on your computer, shared by sending one project file, no accounts. Results never change. Nothing is deleted automatically. _Accepted 2026-12-27._
**ADR:** [ADR-012](ADRs/ADR-012%20Research%20Workspace%20and%20Data.md) (Accepted)

---

## Phase 2.7: Level 2 Validation and Release

### Validation Scenarios
- [x] Known interpretability examples _(opposites, alphabet, counting; Dallas on Gemma)_
- [x] Simple factual associations
- [x] Multi-step factual relationships _(Madrid, Munich, euro. Other candidates the model got wrong)_
- [x] Mathematical reasoning examples _(sums and number series)_
- [x] Known refusal-related mechanisms _(only the next word after a warning, not how the model refuses)_
- [x] Unexpected or incorrect model behavior

### Evaluation Criteria
- [x] Quality of generated feature descriptions _(tested in Phase 2.1; most features in findings have none)_
- [x] Relevance of discovered circuits _(16 of 18 partially supported, the most a circuit can reach)_
- [x] Accuracy of experiment predictions _(50 of 172 supported in the last two sets)_
- [x] Reproducibility of interventions _(29 of 29 verdicts the same on another GPU)_
- [x] Quality of research reports _(read by Claude against the raw results. No person judged them)_
- [ ] Reduction in manual investigation steps _(not measured; Jack knew this when accepting, 2026-12-29)_
- [x] Ability to identify inconclusive findings _(no question that must not be answered was answered)_

### 🚦 Decision Gate 2.7: Automation Readiness
- [x] 1. Are automated investigations producing useful results? _(in part: findings on one prompt, few hold on others)_
- [x] 2. Do generated hypotheses have sufficient supporting evidence? _(yes, for one prompt)_
- [x] 3. Are intervention experiments reproducible? _(yes)_
- [x] 4. Does the agent reliably distinguish evidence from speculation? _(yes, with the checks used)_
- [ ] 5. Is automation meaningfully reducing research effort? _(not measured)_
- [x] 6. Which processes remain too model-specific to generalize? _(listed in ADR-013 decision 6)_

**Decision:** Test the app on 16 new questions with limits fixed first. False claims block the release, few answers only change what we say
**ADR:** [ADR-013](ADRs/ADR-013%20Level%202%20Readiness.md) (Accepted)

### ✅ Level 2 Exit Criteria
- [x] The platform autonomously assists with end-to-end investigations of supported model behavior, while keeping users informed and in control of consequential experimental decisions

---

# Level 3: General-Purpose Interpretability Engine

**Objective:** A general-purpose environment for understanding the internal mechanisms of neural networks across architectures, sizes and computing environments.

## Phase 3.1: Multi-Architecture Model Support

### Functional Requirements
- [x] Standardized model adapter interface _One description per family in `src/aimd/families.py`; a family without one is refused_
- [x] Identify architecture-specific computational components _Start marker, loading, attention, first positions, what the features read_
- [x] Architecture-specific activation extraction
- [x] Support different attention implementations _Gemma 2 and 3 switch between near and full attention_
- [ ] Support different model execution backends _Not built: only TransformerLens. ADR-014 leaves others for later_
- [x] Manage architecture-specific feature extraction assets
- [x] Detect unsupported components _Unknown families and cross-layer sets are refused before anything is downloaded_
- [x] Consistent frontend behavior across supported models _The model's state (checked, runs, not checked) is shown where it is chosen_

### Target Model Families (added by feasibility and asset availability)
- [x] Gemma _Gemma 2 2B, Gemma 3 270M and 1B_
- [x] Llama _Llama 3.2 1B_
- [x] Qwen _Qwen3 0.6B_
- [ ] Other compatible open-weight transformer architectures _None yet_

### Deliverables
- [x] Model adapter framework
- [x] Architecture registry
- [x] Standardized activation interface
- [x] Expanded model support _Three new model and feature set pairs, two sizes of Gemma 3_
- [x] Compatibility testing framework _`python -m aimd.check_model`, five checks with fixed limits_

### 🚦 Decision Gate 3.1: Universal Model Interface
- [x] 1. Which internal components can be standardized?
- [x] 2. Which components need architecture-specific implementations?
- [x] 3. How are non-transformer architectures supported?
- [x] 4. Should multimodal models be supported?
- [x] 5. Which model execution backends are supported?
- [x] 6. How are architecture-specific interpretability methods integrated?
- [x] **Required outcome:** stable abstraction layer that handles architectural differences without forcing every model into an inaccurate common representation

**Decision:** one description per model family, and a fixed check each model must pass before it counts as supported. Gemma 3 first. _Accepted 2026-12-29._
**ADR:** [ADR-014](ADRs/ADR-014%20Model%20Abstraction.md) (Accepted)

---

## Phase 3.2: Automated Feature Discovery

### Functional Requirements
- [ ] Training or fine-tuning sparse autoencoders _Not built on purpose (ADR-015): the app's graphs need transcoders_
- [x] Training or integrating transcoders _`python -m aimd.dictionary.train`_
- [x] Feature extraction across selected model layers
- [x] Feature dictionary evaluation _`python -m aimd.dictionary.quality`_
- [x] Dead feature detection
- [x] Feature splitting and merging analysis _Only near copies within a set, and which features two trainings share_
- [x] Feature activation distribution analysis _How often each fires_
- [x] Feature quality benchmarking _The same texts for every set_

### Functional Requirements: Feature Quality Assessment
- [x] Reconstruction quality
- [x] Sparsity
- [x] Feature activation frequency
- [ ] Interpretability _Not measured: needs readers_
- [x] Stability _Two trainings with different random starts, on 3 of 18 layers: 8% to 11% come back_
- [ ] Feature completeness _Only through how much of each layer is missed_
- [ ] Polysemanticity _Not measured_
- [x] Consistency across contexts _Same frequency in both halves of the texts_

### Functional Requirements: Feature Dictionary Management
- [x] Store feature dictionaries
- [x] Track training configurations _Settings and a fingerprint are saved with each set_
- [x] Version dictionaries
- [x] Compare dictionary quality _Page "Feature sets"_
- [x] Associate dictionaries with model versions
- [x] Maintain compatibility metadata

### Deliverables
- [x] Feature training pipeline
- [x] Automated feature discovery tools
- [x] Feature dictionary evaluation framework
- [x] Feature registry
- [x] Dictionary version management

### 🚦 Decision Gate 3.2: Feature Discovery Strategy
- [x] 1. Which feature extraction algorithms are developed internally?
- [x] 2. Which stay as external integrations?
- [x] 3. How is feature quality measured?
- [x] 4. What computational resources are required?
- [x] 5. Train dictionaries for entire models or selected layers?
- [x] 6. How are feature splitting and superposition handled?
- [x] 7. How is dictionary quality benchmarked across models?
- [x] **Required outcome:** validated feature discovery and quality assessment strategy

**Decision:** measure every feature set the same way; train our own on Gemma 3 270M with an existing library, twice, and use it only if it is about as good as the published one. _Accepted 2026-12-29._
**ADR:** [ADR-015](ADRs/ADR-015%20Feature%20Discovery.md) (Accepted)

---

## Phase 3.3: Advanced Circuit Discovery

### Functional Requirements: Investigation Targets
- [x] Multi-layer circuits
- [x] Interacting features _Test "Together"_
- [x] Parallel computational pathways _Two groups that can replace each other_
- [x] Attention-mediated relationships _Test "Attention heads"_
- [ ] Residual stream contributions _Not tested on its own_
- [x] Nonlinear interactions
- [x] Feature competition
- [x] Alternative computational routes
- [x] Circuits associated with specific behaviors

### Functional Requirements: Advanced Graph Capabilities
- [x] Hierarchical graph representations _Opening a graph in steps_
- [ ] Circuit clustering _Only groups the user makes_
- [x] Cross-layer graph exploration
- [x] Circuit comparison across models _By words and by matched features (3.4)_
- [x] Circuit decomposition
- [x] Graph-level annotations
- [x] Automated circuit summaries _Fixed sentences from the results_

### Functional Requirements: Functional Circuit Testing
- [x] Evaluate whether identified circuits are associated with specific model behaviors _"Well tested": needed, enough, and on 4 of 5 other prompts_
- [x] Support controlled experiments involving multiple features and interactions

### Deliverables
- [x] Advanced circuit discovery algorithms
- [x] Multi-layer graph support
- [x] Hierarchical visualization
- [x] Circuit comparison engine
- [x] Functional circuit evaluation

### 🚦 Decision Gate 3.3: Circuit Completeness and Representation
- [x] 1. How does the platform define a complete circuit?
- [x] 2. How are nonlinear interactions represented?
- [x] 3. How are parallel pathways handled?
- [x] 4. Can multiple attribution methods be combined?
- [x] 5. How are circuits compared across different models?
- [x] 6. What counts as a sufficiently validated circuit?
- [x] **Required outcome:** consistent framework for representing and evaluating complex circuits

**Decision:** no circuit is called complete; needed, enough and other prompts together make it well tested; interactions and heads are measured. _Accepted 2026-12-29._
**ADR:** [ADR-016](ADRs/ADR-016%20Advanced%20Circuits.md) (Accepted)

---

## Phase 3.4: Cross-Model Mechanistic Comparison

### Functional Requirements
- [x] Run the same prompt across multiple models _`python -m aimd.compare`_
- [x] Compare model outputs
- [x] Compare feature activation patterns
- [x] Compare candidate circuits _By words and matched features, not node by node_
- [x] Identify shared representations
- [x] Identify different computational pathways _Which words matter to each model_
- [ ] Compare refusal mechanisms _Not tried: the three models are base models that rarely refuse_
- [x] Investigate differences in factual recall
- [x] Compare behavior across model versions _Phase 3.5_

### Reference Comparison Questions
- [x] Does Gemma use the same internal mechanism as Llama to answer a factual question? _Tried, cannot tell: 34% of Gemma's features have a partner in Llama, none with the same tested role_
- [x] Do two models use similar representations for geographic relationships? _Partly: features for capitals and languages fire alike. The closest pair (languages, Qwen3 and Llama) is needed on 5 of 5 and 3 of 5 prompts, just short of "same role"_
- [ ] Does a newer model use a different pathway to generate the same output? _Not answered: Phase 3.5 finds changed features between two versions, not pathways_
- [ ] Are refusal-related features structurally similar between models? _Not tried_

### Deliverables
- [x] Multi-model experiment runner
- [x] Cross-model feature comparison
- [x] Circuit comparison interface _Page "Compare models"_
- [x] Comparative reports

### 🚦 Decision Gate 3.4: Cross-Model Representation Alignment
- [x] 1. How are features from different models aligned?
- [x] 2. Can feature similarity be measured meaningfully?
- [x] 3. Base alignment on activation behavior, functional effects, or both?
- [x] 4. How are differences in architecture handled?
- [x] 5. How are incomparable features represented?
- [x] 6. What evidence is required before calling two features equivalent?
- [x] **Required outcome:** defensible cross-model comparison methodology

**Decision:** compare answers, words and features; match by firing on the same texts and then by effect; "same role on these prompts" is the highest label. _Accepted 2026-12-29._
**ADR:** [ADR-017](ADRs/ADR-017%20Cross-Model%20Comparison.md) (Accepted)

---

## Phase 3.5: Continuous Model Monitoring and Behavior Investigation

### Functional Requirements
- [x] Monitor selected model behaviors _A watch list of prompts_
- [x] Identify unusual activation patterns
- [x] Detect changes in feature distributions
- [x] Compare behavior between model versions _`python -m aimd.watch`_
- [x] Flag unexpected internal activity
- [x] Associate internal changes with evaluation failures _"Same prompt as a changed answer", which is not a cause_
- [x] Generate investigation tasks _Button "Investigate this"_
- [x] Preserve monitoring history
- [x] Monitor only executions where the required internal access is available

### Target Use Cases
- [x] Detecting unexpected changes after fine-tuning
- [x] Investigating regressions between model versions
- [ ] Identifying changes in refusal-related mechanisms _Possible with a list of such prompts, not tried_
- [ ] Investigating new hallucination patterns _Not tried_
- [ ] Monitoring selected internal features in controlled deployments _Not built on purpose (ADR-018): no live monitoring_

### Deliverables
- [x] Monitoring pipeline _In batches, started by the user (ADR-018)_
- [x] Feature activity baselines
- [x] Anomaly detection
- [x] Model version comparison
- [x] Automated investigation triggers _The user starts it with one click_

### 🚦 Decision Gate 3.5: Monitoring Architecture
- [x] 1. Real-time monitoring or batch analysis?
- [x] 2. Which activations are captured continuously?
- [x] 3. How does monitoring affect inference performance?
- [x] 4. How are anomaly thresholds established?
- [x] 5. How are false positives handled?
- [x] 6. How is monitoring data stored and secured?
- [x] **Required outcome:** monitoring architecture balancing computational cost, scientific usefulness and performance

**Decision:** batches started by the user, on a fixed list of prompts; alarms mean "look at this"; tested with a planted change. _Accepted 2026-12-29._
**ADR:** [ADR-018](ADRs/ADR-018%20Model%20Monitoring.md) (Accepted)

---

## Phase 3.6: Advanced Research Agent

### Functional Requirements
- [x] Identify an observed model behavior
- [x] Generate multiple competing hypotheses _From what the app can test_
- [x] Determine which evidence is missing
- [x] Design experiments that distinguish between hypotheses
- [x] Execute controlled experiments
- [x] Analyze conflicting results _"The results contradict each other" is a possible end_
- [x] Explore alternative computational pathways
- [x] Identify limitations in its own investigation
- [x] Recommend additional experiments _Suggested tests for a graph_
- [x] Produce comprehensive research reports

### Functional Requirements: Advanced Capabilities
- [x] Multi-stage research planning
- [ ] Parallel experiment execution _Not built: one GPU, one job at a time_
- [ ] Cross-model investigations _Not built. Models are compared with their own command_
- [x] Automated literature and experiment reference management _Links in notes and a list of earlier work. It does not search the web_
- [x] Adaptive experiment selection
- [x] Research memory _"Seen before"_
- [x] Experiment prioritization
- [x] Automated reproducibility checks _Built in 2.6_

### Deliverables
- [x] Advanced research agent
- [x] Multi-hypothesis investigation engine
- [x] Adaptive experiment planner
- [ ] Cross-model research workflows _Not built_
- [x] Research knowledge base _The list of earlier work_

### 🚦 Decision Gate 3.6: Autonomous Research Boundaries
- [x] 1. Which investigations can run without user approval?
- [x] 2. Which experiments require human review?
- [x] 3. How does the agent decide it has sufficient evidence?
- [x] 4. How does it avoid reinforcing its own incorrect hypotheses?
- [x] 5. How are conflicting experimental results resolved?
- [x] 6. How are research conclusions independently verified?
- [x] **Required outcome:** autonomy framework that allows complex investigations while preserving scientific reliability and user control

**Decision:** at least two competing explanations, tests that separate them, fixed rules decide; Claude must first beat the ranking on planted answers. _Accepted 2026-12-29._
**ADR:** [ADR-019](ADRs/ADR-019%20Autonomous%20Research.md) (Accepted)

---

## Phase 3.7: Level 3 Validation and Release

### Validation Requirements: Test Across
- [x] Multiple model architectures _Four families from three makers_
- [x] Multiple model sizes _270 million to 2.6 billion. Qwen3 4B was planned, but its feature set is over 100 GB_
- [x] Different feature extraction approaches _Published sets, sparse and dense, one that writes to several layers, and our own_
- [ ] Different attribution methods _One method (the graph) with two additions: shares of attention heads and measured effects. No second method_
- [x] Different computational environments _Level 2 results repeated on two kinds of GPU. The new parts of Level 3 ran on a rented L4 only_
- [ ] Different types of model behavior _Facts, several steps, maths, known examples, mistakes and warnings. Refusals were not tried_

### Validation Criteria
- [x] Model compatibility _Five models passed all five checks_
- [x] Feature discovery quality _Our own set passes all limits; few features come back in a second training_
- [x] Circuit discovery quality _18 circuits: 10 needed, none enough_
- [x] Intervention reproducibility _Level 2: 29 of 29 verdicts the same on another GPU. Level 3: every number matches the raw results_
- [x] Cross-model comparison reliability _Itself 100%, mixed-up texts at most 0.8%_
- [x] Automated investigation quality _Final test: 19 of 40 answered, 0 of 10 answered that must not be_
- [x] Computational efficiency _Reported: about 4 minutes per investigation on a rented L4_
- [x] Scientific transparency _Failed limits and corrections are published. Two readers found no sentence that is too strong_

### 🚦 Decision Gate 3.7: General-Purpose Readiness
- [x] 1. Is the system genuinely architecture-independent where claimed? _For the five checked models. Unknown families are refused_
- [x] 2. Can it discover features without relying entirely on external dictionaries? _For one small model. The set is usable, but weaker than the published one_
- [x] 3. Are discovered circuits supported by causal experiments? _Partly: 10 of 18 are needed for the answer, none is enough. No random set is called well tested_
- [x] 4. Are cross-model comparisons scientifically defensible? _Yes for "fires alike". "Same role" was never reached, and the app says so_
- [x] 5. Can automated research operate reliably at scale? _50 investigations in a row on three models, none stopped or gave a false answer_
- [ ] 6. Are the results useful to researchers outside the development team? _Open: nobody other than Jack has used it. This blocks version 1.0_

**Decision:** a small release per part; 1.0 only after the final test and a successful outside person. _Accepted 2026-12-29._
**ADR:** [ADR-020](ADRs/ADR-020%20Level%203%20Readiness.md) (Accepted)

### ✅ Level 3 Exit Criteria
- [ ] The platform supports a broad range of models and interpretability approaches, with automated feature discovery, circuit investigation, causal testing and research workflows _Everything named here is built and tested on five small models. Open: larger models, and a person from outside (ADR-020)_

---

# Cross-Cutting Requirements

## System Architecture (§8)

### Services
- [ ] **Frontend** (React, TypeScript, Cytoscape.js): UI, prompt submission, feature exploration, graph visualization, intervention configuration, experiment comparison, research workspace
- [ ] **API & Application Backend** (Python, FastAPI): user/project management, experiment orchestration, model selection, job management, data retrieval, authentication/authorization, frontend communication
- [ ] **Model Execution Service** (PyTorch, HF Transformers, CUDA): load models, execute prompts, capture activations, modified forward passes, GPU resource management, model state isolation
- [ ] **Interpretability Service** (Circuit Tracer, TransformerLens, SAE/transcoder implementations): feature extraction, dictionary management, attribution, circuit discovery, intervention mapping, causal validation
- [ ] **Research Agent Service** (Level 2): hypothesis generation, experiment planning, tool orchestration, automated execution, result interpretation, report generation
- [ ] **Data Layer** (PostgreSQL, Parquet, object storage): model metadata, feature dictionaries, experiment configs, activations, attribution graphs, intervention results, research reports
- [ ] **Background Processing** (Redis + Celery, subject to performance validation): model loading, GPU execution, attribution generation, feature extraction, experiment execution, automated research tasks

### Architectural Principles (§8.2)
- [ ] Frontend is never tightly coupled to a specific model architecture or interpretability algorithm
- [ ] All model execution and interpretability methods communicate through standardized backend interfaces
- [ ] New models and research methods can be integrated without rebuilding the application

---

## Core Data Structures (§9)

> Establish these schemas early. Every artifact must be traceable back to the exact experiment and model configuration that produced it.

### 9.1 Model
- [ ] Schema defined: Model ID, name, architecture, parameter count, version, weight source, execution configuration, supported operations, compatibility info

### 9.2 Feature
- [ ] Schema defined: Feature ID, Model ID, Feature dictionary ID, layer/computational location, activation info, description, description source, example contexts, interpretation confidence, metadata

### 9.3 Attribution Graph
- [ ] Schema defined: Graph ID, Experiment ID, Model ID, source token, target output token, nodes, edges, attribution values, generation method, pruning configuration, generation metadata

### 9.4 Intervention
- [ ] Schema defined: Intervention ID, target feature, original activation, modified activation, intervention type, token position, computational location, execution configuration, resulting output

### 9.5 Experiment
- [ ] Schema defined: Experiment ID, Research project ID, Model ID, prompt, original output, graph reference, intervention references, hypothesis, expected result, observed result, validation status, execution configuration, timestamp. _Done: ID, model, prompt, output (via jobs), hypothesis, expected/observed result, validation status, execution config, timestamp, editable in the UI's Research record. Missing: research project ID, graph and intervention references_

### 9.6 Research Report
- [ ] Schema defined: Report ID, research question, model configuration, experiment references, graph references, hypotheses, findings, supporting evidence, limitations, conclusions

### Relationships
- [ ] All stored artifacts preserve their relationships (conclusion → experiment → model configuration)

---

## Non-Functional Requirements (§10)

### 10.1 Performance
- [x] Frontend stays responsive during GPU-intensive operations
- [x] Long-running operations run asynchronously
- [x] Users receive execution status updates
- [ ] Graph rendering handles large datasets through filtering and progressive expansion
- [ ] Large activation datasets are never loaded entirely into browser memory
- [x] GPU resources are managed independently of frontend sessions

### 10.2 Reliability
- [x] Failed experiments do not corrupt saved experiments
- [ ] Model executions are isolated
- [ ] Interventions never permanently modify baseline model weights
- [x] All experiments preserve execution metadata
- [ ] Background jobs support failure handling and retry policies

### 10.3 Reproducibility: every experiment preserves
- [x] Model weights or immutable model revision. _Model config, weights and tokenizer load at the registry commit (verified on GPU 2026-12-14)_
- [x] Model configuration
- [x] Prompt
- [x] Tokenization details
- [x] Generation settings
- [x] Random seeds, where applicable
- [x] Feature dictionary version. _Transcoders load via `repo@commit`_
- [ ] Attribution method and parameters
- [x] Intervention configuration
- [x] Relevant software versions

### 10.4 Security
- [ ] Protect locally stored model files and research data
- [ ] Access controls for shared projects
- [x] No prompts or model data sent to external services without user consent
- [ ] External LLM services used for labeling or research are clearly identified
- [ ] Model execution environments are isolated
- [ ] Users control their stored experiment data

### 10.5 Scientific Transparency: the UI and exported reports distinguish
- [ ] 1. Directly measured model activations
- [ ] 2. Features extracted with an interpretability model
- [ ] 3. Estimated attribution values
- [ ] 4. Automatically generated feature descriptions
- [ ] 5. Hypotheses generated by the research agent
- [ ] 6. Results observed through interventions
- [ ] 7. Conclusions supported by repeated experiments
- [ ] No visualization implies more certainty than the underlying research supports (§1.3)

---

## Success Metrics (§11)

> Primary metric: the number of useful, reproducible, evidence-backed investigations the platform enables. Not the number of graphs or experiments.

### Level 1 Metrics (tracking set up)
- [ ] % of supported models that load successfully
- [ ] Activation extraction success rate
- [ ] Feature extraction success rate
- [ ] Attribution graph generation success rate
- [ ] Average graph generation time
- [ ] Intervention execution success rate
- [ ] Experiment reproducibility
- [ ] User ability to complete the primary workflow

### Level 2 Metrics (tracking set up)
- [ ] Accuracy and consistency of generated feature descriptions
- [ ] Relevance of discovered circuits
- [ ] % of hypotheses receiving useful experimental results
- [ ] Intervention prediction accuracy
- [ ] % of investigations completed without manual backend intervention
- [ ] Reduction in manual research steps
- [ ] Quality of generated research reports

### Level 3 Metrics (tracking set up)
- [x] Number of supported model architectures _Four families, five models_
- [x] Feature discovery quality _KL 1.28 times the published set, 18.7% never fire, 8% to 11% come back_
- [x] Cross-model comparison reliability _Itself 100%, mixed-up texts at most 0.8%_
- [x] Circuit discovery quality _10 of 18 needed, 0 enough_
- [x] Research agent completion rate _50 of 50_
- [x] Computational cost per investigation _About 4 minutes, $0.06 on a rented L4_
- [x] Reproducibility across environments _Level 2 only: 29 of 29 verdicts on another GPU_
- [ ] Researcher adoption and usefulness

---

## Risk Mitigations (§12)

- [ ] **R1 Scientific inaccuracy:** validate against the original model; preserve intervention evidence; display uncertainty; distinguish approximations from measurements; never present generated descriptions as fact
- [ ] **R2 Model compatibility:** model adapters; standardized interfaces; compatibility registry; incremental expansion
- [ ] **R3 Computational cost:** separate GPU workers; background execution; cache reusable artifacts; configurable graph complexity; prioritize local and smaller models
- [ ] **R4 Feature quality:** preserve example contexts; support multiple extraction methods; track quality; flag ambiguous features; allow human corrections
- [ ] **R5 Graph complexity:** progressive expansion; relevance ranking; clustering; hierarchical visualization; configurable pruning
- [ ] **R6 Automation reinforcing incorrect hypotheses:** explicit hypotheses; competing explanations; expected results defined beforehand; preserve contradictory evidence; validate against the original model; human review
- [ ] **R7 Dependence on external tools:** modular integrations; no hard dependencies in the data model; versioned dependencies; abstraction layers; build internal alternatives only when justified

---

## ADR Log

> Every major decision gets an Architecture Decision Record (§13) containing: Decision ID, problem, context, options considered, pros/cons, chosen approach, reasoning, consequences, and conditions for revisiting. Each decision gate needs: a defined question, alternatives, supporting technical evidence, expected implementation impact, a documented decision, and an owner.

- [x] ADR template created: [ADR-000 Template](ADRs/ADR-000%20Template.md)

### Critical Decisions Requiring Explicit Approval

| Done | Decision | Stage | ADR | Owner | Date |
|---|---|---|---|---|---|
| ✅ | Initial model architecture | 1.1 | [ADR-001](ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md) (Accepted) | Jack | 2026-12-14 |
| ✅ | Feature extraction method | 1.2 | [ADR-002](ADRs/ADR-002%20Feature%20Representation%20Strategy.md) (Accepted) | Jack | 2026-12-15 |
| ✅ | Attribution methodology | 1.3 | [ADR-003](ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md) | Jack | 2026-12-15 |
| ✅ | Graph data schema | 1.3 | [ADR-003](ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md) | Jack | 2026-12-15 |
| ✅ | Intervention methodology | 1.4 | [ADR-004](ADRs/ADR-004%20Intervention%20Semantics%20and%20Evidence.md) | Jack | 2026-12-15 |
| ✅ | Application architecture | 1.5 | [ADR-005](ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md) | Jack | 2026-12-15 |
| ✅ | Feature interpretation approach | 2.1 | [ADR-007](ADRs/ADR-007%20Feature%20Interpretation%20Strategy.md) (Accepted) | Jack | 2026-12-24 |
| ✅ | Circuit definition | 2.2 | [ADR-008](ADRs/ADR-008%20Circuit%20Definition%20and%20Discovery.md) (Accepted) | Jack | 2026-12-25 |
| ✅ | Experiment generation and approval | 2.3 | [ADR-009](ADRs/ADR-009%20Experiment%20Generation%20and%20Approval.md) (Accepted) | Jack | 2026-12-26 |
| ✅ | Causal evidence standards | 2.4 | [ADR-010](ADRs/ADR-010%20Causal%20Evidence%20Standards.md) (Accepted) | Jack | 2026-12-26 |
| ✅ | Agent autonomy | 2.5 | [ADR-011](ADRs/ADR-011%20Research%20Agent%20Architecture.md) (Accepted) | Jack | 2026-12-27 |
| ✅ | Research data and collaboration | 2.6 | [ADR-012](ADRs/ADR-012%20Research%20Workspace%20and%20Data.md) (Accepted) | Jack | 2026-12-27 |
| ✅ | Model abstraction architecture | 3.1 | [ADR-014](ADRs/ADR-014%20Model%20Abstraction.md) (Accepted) | Jack | 2026-12-29 |
| ✅ | Feature discovery methodology | 3.2 | [ADR-015](ADRs/ADR-015%20Feature%20Discovery.md) (Accepted) | Jack | 2026-12-29 |
| ✅ | Cross-model alignment | 3.4 | [ADR-017](ADRs/ADR-017%20Cross-Model%20Comparison.md) (Accepted) | Jack | 2026-12-29 |
| ✅ | Autonomous research boundaries | 3.6 | [ADR-019](ADRs/ADR-019%20Autonomous%20Research.md) (Accepted) | Jack | 2026-12-29 |

---

## Out of Scope Reminders (§14)

These are **not** required for Level 1. Use this list to push back on scope creep:

- Training foundation models from scratch
- Supporting every neural network architecture
- Directly inspecting proprietary models through inaccessible APIs
- Automatically proving model reasoning
- Fully autonomous research without human oversight
- Building a general-purpose neural network training platform
- Replacing existing model evaluation tools
- Real-time interpretability for every production inference
- Automatically identifying every internal feature
- Guaranteeing that feature labels correspond to single human-understandable concepts
