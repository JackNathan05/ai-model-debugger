# ADR-002: Feature Representation Strategy

**Status:** Accepted (2026-12-15, Jack)
**Date:** 2026-12-15
**Decision gate:** DG 1.2: Feature Representation Strategy
**Owner:** Jack

---

## Problem

Decision Gate 1.2 requires answers to:

1. SAEs, transcoders, cross-layer transcoders, or several approaches?
2. Abstract the extraction methods behind a common interface?
3. How will feature identifiers and metadata be stored?
4. How will overlapping, polysemantic or poorly understood features be handled?
5. Import feature descriptions from existing research, or generate them in the app? *(Already answered: both. See [docs/feature-dictionary.md](../../docs/feature-dictionary.md).)*

**Required outcome:** a standardized feature representation schema that supports future extraction methods without a frontend redesign. The platform must not assume every feature maps to one clean, human-understandable concept.

## Context

- **ADR-001** fixed the models: Gemma 2 2B (reference, rented GPU) and Qwen3 0.6B (development, local RTX 2060). Both run through circuit-tracer 0.5.5 on the TransformerLens backend.
- **Attribution needs transcoders.** circuit-tracer builds attribution graphs (Phase 1.3) from transcoders, which replace each MLP with a sparse, readable layer. SAEs only decompose an activation; they do not give the feature-to-feature connections the graph needs.
- **Assets available today:**

  | Model | Per-layer transcoders (PLT) | Cross-layer transcoders (CLT) | SAEs |
  |---|---|---|---|
  | Qwen3 0.6B | `mwhanna/qwen3-0.6b-transcoders-lowl0` (163,840 features per layer) | none | none we use |
  | Llama 3.2 1B | `mntss/transcoder-Llama-3.2-1B` | yes | none we use |
  | Gemma 2 2B | Gemma Scope transcoders (16k per layer) | two sets | Gemma Scope SAEs, with Neuronpedia labels |

- **What is already built and working** (Phase 1.2, 2026-12-15):
  - Registry entries for transcoder sets with a `kind` field (`per_layer` today), pinned revision, width, and the hooks each set reads from and writes to (`config/models.yaml`).
  - Feature extraction through the worker, returning `ActiveFeature {layer, position, feature, activation}` (`src/aimd/contracts.py`).
  - Graph nodes already planned with stable ids such as `f:L24:P5:87001` and an `error` node kind (`GraphNode`).
  - A feature dictionary per transcoder set and revision: corpus statistics, top example texts and LLM descriptions in an append-only `labels.jsonl` (`src/aimd/dictionary/`).
  - The UI shows feature ids as `L24:16259` and treats descriptions as optional suggestions.
- **Hardware:** the 6 GB RTX 2060 already needs lazy transcoder loading for Qwen3 0.6B. Holding a second dictionary type (for example SAEs alongside transcoders) at the same time is not realistic locally.

## Options Considered

### Q1: Which feature method

#### Option A: SAEs only
- **Advantages:** Most published feature sets and Neuronpedia labels for Gemma are SAEs.
- **Disadvantages:** No attribution graph through the MLPs, so Phases 1.3 and 1.4 would need a second method anyway. No SAEs for the development model.

#### Option B: Per-layer transcoders now, cross-layer transcoders and SAEs added later through the same schema ✅
- **Advantages:** Works for all three models today. Exactly what circuit-tracer needs for graphs and interventions. Already built and tested.
- **Disadvantages:** Per-layer transcoders explain less of the model than cross-layer ones, so graphs have larger error nodes. Gemma's SAE labels on Neuronpedia don't apply directly to transcoder features.

#### Option C: Support all three from the start
- **Advantages:** Most complete.
- **Disadvantages:** Triples the work before the first graph exists. Doesn't fit in GPU memory locally. No development model has all three.

### Q2: Common interface

#### Option A: A full plugin framework for extraction methods
- **Disadvantages:** Designing for methods we can't test yet; likely to be wrong.

#### Option B: One method-neutral data schema at the API boundary, with a small adapter per method inside the worker ✅
- **Advantages:** The frontend and storage only ever see the schema, so a new method is a worker change plus a registry entry. Keeps the code we have.
- **Disadvantages:** The adapter shape is only proven against one method until CLTs are added.

### Q3: Identifiers and metadata
A single global feature id string versus a structured key. We already use a structured key everywhere; the choice is to make it official and add the missing pieces (see Decision).

### Q4: Unclear features
Hide features without a clean description, versus always show the evidence and treat descriptions as optional, versioned suggestions. Hiding them would bias every investigation toward features that happen to be easy to name.

## Decision

1. **Method (Q1):** **Per-layer transcoders** are the supported feature method for Level 1, for all models. **Cross-layer transcoders** are the next method to add (Gemma 2 2B and Llama 3.2 1B have them), once the attribution graph works on per-layer ones. **SAEs** are deferred: they may be added later for the feature explorer only, never as graph nodes.

2. **Common interface (Q2):** Yes, at the data level, not as a plugin framework.
   - Everything outside the worker (API, storage, UI) uses one method-neutral schema: `ActiveFeature`, `GraphNode`, `GraphEdge` and the feature dictionary records.
   - Inside the worker, each method has a small adapter that turns the model's activations into that schema (today: circuit-tracer's `ReplacementModel` for per-layer transcoders).
   - The registry's `kind` field (`per_layer`, later `cross_layer`, `sae`) says which adapter a transcoder set uses.

3. **Identifiers and metadata (Q3):**
   - **Feature key:** `(set_id, revision, layer, index)`.
     - `set_id` is the registry id of the transcoder set (for example `qwen3-0.6b-plt-lowl0`).
     - `revision` is the pinned commit of that set.
     - `layer` is the layer the feature **reads** from. For cross-layer transcoders, which write to several later layers, this is still the read layer.
     - `index` is the feature's number within that layer.
   - **Display form:** `L24:16259`, shown within the context of the experiment's transcoder set. The full key is used whenever a feature leaves its experiment (exports, labels, reports).
   - **A feature firing at one token** adds `position`: the `ActiveFeature` and graph node `f:L24:P5:16259`.
   - **Where metadata lives:**

     | What | Where | Versioned by |
     |---|---|---|
     | Set-level metadata (width, hooks, kind, size) | `config/models.yaml` registry | pinned revision |
     | Corpus statistics and example texts | `data/dictionary/<set_id>/<revision>/` (Parquet + `manifest.json`) | set revision + corpus revision |
     | Descriptions | `labels.jsonl` in the same folder, append-only | model, prompt version and date on each line |
     | Per-prompt activations and features | the experiment's job results and Parquet files | experiment and job id |

4. **Unclear and polysemantic features (Q4):**
   - **Evidence first.** A feature is always shown with its numbers and example texts. A description is optional and never replaces the examples.
   - **Descriptions are suggestions.** Each is marked as LLM-written, with its model, confidence (low, medium, high) and date. Several descriptions can exist; the history is kept.
   - **"No clear description" is a normal state**, not an error. The labelling prompt allows the model to say a feature is unclear or mixed, and that is shown as such.
   - **Density warning.** Features that fire on a large share of tokens are flagged as likely not to mean one thing (the threshold is set when the UI shows it).
   - **What the features don't explain is shown.** Attribution graphs include the transcoders' reconstruction error as explicit `error` nodes, so users can see how much of the computation no feature accounts for.
   - **No "verified" status yet.** Marking a feature's meaning as checked waits for the validation work in Level 2 (Phase 2.4).

## Reasoning

- Per-layer transcoders are the only method available for every model in ADR-001 and the only one that gives both features and the graph needed by Phases 1.3 and 1.4. Choosing them costs nothing now because they are already built and working.
- Keeping the boundary at the data schema rather than a framework matches the PRD's requirement (no frontend redesign for a new method) with the least speculative code. Adding cross-layer transcoders will test the adapter; if it doesn't fit, only worker code changes.
- The key `(set_id, revision, layer, index)` is the smallest one that stays unique across models, dictionary versions and methods. The revision matters because a retrained dictionary reuses the same indices for different features.
- Treating descriptions as optional, versioned suggestions alongside the evidence is the direct answer to the PRD rule that features may not map to one clean concept.

## Consequences

- **Easier:** Phase 1.3 can start straight away on the existing worker and schema. A new model with per-layer transcoders is a registry entry plus a dictionary build.
- **Harder:** Gemma's Neuronpedia SAE labels can't be shown on transcoder features. Only the Gemma Scope transcoder pages on Neuronpedia apply.
- **Follow-up work:**
  - Carry `set_id` and `revision` with feature data that leaves an experiment (exports, reports). Today they are on the job and the experiment, not on each `ActiveFeature`.
  - Add the density warning to the feature explorer.
  - Show low-confidence labels as "no clear pattern" in the UI. The labelling prompt already tells the model to say so and give low confidence when the examples share no pattern.
  - The labelling prompt names Qwen3 0.6B; take the model name from the registry before labelling Gemma features.
  - Add a cross-layer transcoder set after the first graph works (likely on a rented GPU with Gemma, or Llama 3.2 1B once access is granted).

## Revisit If

- Cross-layer transcoders don't fit the adapter and schema without changes visible to the frontend.
- A model we need has SAEs but no transcoders.
- A newer feature method replaces transcoders in circuit-tracer or the wider research community.
- Dictionary sizes make per-feature storage in Parquet too slow (for example, millions of features with many examples each).

## References

- PRD section(s): Phase 1.2, Decision Gate 1.2; §3.3; §9 (data structures)
- ADR-001: [Reference Model and Execution Architecture](ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)
- Research / measurements: [DG-1.1 Assets and Hardware Findings](../Research/DG-1.1%20Assets%20and%20Hardware%20Findings.md); [docs/feature-dictionary.md](../../docs/feature-dictionary.md)
- Code: `src/aimd/contracts.py` (`ActiveFeature`, `GraphNode`, `GraphEdge`), `config/models.yaml` (`transcoder_sets`), `src/aimd/dictionary/`
