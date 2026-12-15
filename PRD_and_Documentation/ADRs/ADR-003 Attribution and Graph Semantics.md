# ADR-003: Attribution and Graph Semantics

**Status:** Accepted (2026-12-15, Jack)
**Date:** 2026-12-15
**Decision gate:** DG 1.3: Attribution and Graph Semantics
**Owner:** Jack

---

## Problem

Decision Gate 1.3 requires answers to:

1. Which attribution algorithm is used initially?
2. Which connections are represented as edges?
3. How are attribution values normalized and displayed?
4. How are positive and negative contributions represented?
5. How does graph pruning work?
6. How are direct contributions distinguished from reconstructed or estimated relationships?
7. Graphs around the entire output, or per output token?

**Required outcome:** a documented graph data schema, attribution methodology and visualization standard. The interface must clearly distinguish an attribution estimate from a validated causal relationship.

## Context

- **ADR-001** fixed the models (Qwen3 0.6B for development, Gemma 2 2B as reference) and circuit-tracer 0.5.5 on the TransformerLens backend. **ADR-002** fixed per-layer transcoders as the feature method and committed to explicit `error` nodes.
- **What is already built and working** (Phase 1.3, 2026-12-15):
  - The worker's `attribute` job (`TorchRuntime._attribute` in `src/aimd/worker/runtime.py`) calls circuit-tracer's `attribute()` with the defaults in `AttributeParams` (`src/aimd/contracts.py`): `max_n_logits=10`, `desired_logit_prob=0.95`, `max_feature_nodes=4096`, `batch_size=64`. It saves the full, unpruned graph on the worker (`data/graphs/<job_id>.pt`, returned as `storage_ref`).
  - `_graph_to_result` prunes with circuit-tracer's `prune_graph` (node threshold 0.8, edge threshold 0.98), caps what is returned at 200 feature nodes and 3,000 edges, and converts the result to `GraphNode` / `GraphEdge`.
  - The graph view (`frontend/src/components/AttributionGraph.tsx`, logic in `frontend/src/graph.ts`) draws it with Cytoscape, with filters, expansion, isolation, path highlighting and JSON export (`aimd.attribution_graph` v1).
- **How circuit-tracer computes attribution** (read from the installed package):
  - **A linearised local replacement model.** `TransformerLensReplacementModel._configure_gradient_flow` detaches the attention patterns (`hook_pattern`) and every layernorm scale (`ln1`, `ln2`, `ln1_post`, `ln2_post`, `ln_final` `hook_scale`), and routes the MLP's gradient only through the transcoder's (linear) skip path, if any. With those frozen at their values for this prompt, the residual stream is linear in the node outputs.
  - **Nodes.** `setup_attribution` runs the prompt once and records every active transcoder feature, an **error vector** per (layer, position) (the real MLP output minus the transcoder's reconstruction), and the token embeddings. Features and errors at position 0 are zeroed: `ensure_tokenized` prepends a BOS/PAD token there to avoid first-position artefacts.
  - **Edges.** `AttributionContext.compute_batch` injects a target node's input direction as a custom gradient and contracts the resulting gradients with each source's output vector (feature decoder × activation, error vector, or embedding). Because the model is linear under the freezes, this equals the **direct effect** of the source on the target. Feature targets use the encoder vector (so the weight is a contribution to the feature's pre-activation). Logit targets use the unembedding column minus the mean column (`AttributionTargets._compute_logit_vecs`), at the last position only.
  - **Which features get rows.** When more features are active than `max_feature_nodes`, `attribute_transformerlens._run_attribution` picks them greedily by their estimated influence on the logit targets (`compute_partial_influences`). The rest stay as sources only through their effect on other nodes.
  - **Logit targets.** With no explicit targets, `AttributionTargets._from_salient` takes the most likely next tokens until their cumulative probability reaches `desired_logit_prob`, up to `max_n_logits`. With `target_tokens`, `_from_str` uses exactly those tokens (each must encode to a single token).
  - **Pruning.** `prune_graph` takes |weights|, normalises each target's incoming edges to sum to 1 (`normalize_matrix`), and computes each node's total influence on the logits, weighted by their probabilities, over all paths (`compute_influence`). It keeps nodes covering 80% of total influence (tokens and logits always kept), then edges covering 98% of edge influence, and repeatedly drops feature and error nodes left without an outgoing edge (and feature nodes without an incoming one).
- **Evidence that estimates can mislead:** [DG-1.4 Early Intervention Evidence](../Research/DG-1.4%20Early%20Intervention%20Evidence.md). Zeroing the top-5 features by attribution moved p(" Paris") from 0.887 to 0.112 with attention frozen but only to 0.335 without. The estimate and the measured effect can differ substantially.

## Options Considered

### Q1: Attribution algorithm

#### Option A: circuit-tracer transcoder attribution (direct effects in the linearised replacement model) ✅
- **Advantages:** Already integrated and working on both models. Gives feature-to-feature edges, not just input saliency. Exact for the linearised model in one backward pass per batch of targets. Matches the published method and Neuronpedia graphs, so results can be compared. Error nodes make the unexplained part visible.
- **Disadvantages:** Edges describe the replacement model with frozen attention and normalisation, not the real model. Per-layer transcoders leave large error nodes (ADR-002). Cost grows with active features (33 s for 11 tokens on the RTX 2060, ADR-001).

#### Option B: Integrated gradients on input tokens or activations
- **Advantages:** Model-agnostic, well known, needs no transcoders.
- **Disadvantages:** Attributes to tokens or raw dimensions, not interpretable features, and gives no node-to-node graph. Many forward and backward passes per target.

#### Option C: Attribution patching (gradient-based linear approximation of patching)
- **Advantages:** Cheap estimate of the effect of patching each component.
- **Disadvantages:** Needs a counterfactual prompt per question. Scores components, not a connected graph. Its linear approximation is known to fail for large activations, so it is no more trustworthy than Option A.

#### Option D: Activation patching / ablation of every node
- **Advantages:** Measures real causal effects in the real model.
- **Disadvantages:** One forward pass per node (thousands per prompt), and pairwise edges would need one per pair. Not feasible on a 6 GB card. This is the right tool for **testing** selected edges, which is how the intervention lab uses it (see Q6).

### Q2: Edges
All pairwise direct effects (dense, about 4,000 × 4,000) versus only direct effects that survive influence pruning. Showing indirect (multi-hop) effects as edges was rejected: they double count, and a path in the graph already shows them.

### Q3–Q5: Normalisation, sign and pruning
Raw weights everywhere versus per-target normalised weights versus raw weights with display scaled to the strongest edge. Pruning: by raw |weight| only, versus by influence on the outputs (circuit-tracer), versus fixed top-k per node.

### Q7: Scope of a graph

#### Option A: One graph for the whole generated output
- **Disadvantages:** circuit-tracer attributes logits at one position. A multi-token output would need one graph per generated token, merged in a way no reference method defines.

#### Option B: Per output token only
- **Advantages:** Clear question ("why this token?").
- **Disadvantages:** The user must already know which candidate to ask about. Hides competition between candidates.

#### Option C: Both, at the next-token position: default graph over the top candidates, and per-token graphs on request ✅
- **Advantages:** The default shows the model's main options together, weighted by probability. Picking a token answers "why this one?" with the same schema. No new method needed.
- **Disadvantages:** Two graphs of the same prompt can disagree on node sets, because pruning is relative to their targets.

## Decision

1. **Algorithm (Q1):** circuit-tracer 0.5.5 `attribute()` on the per-layer transcoder replacement model (Option A), with the `AttributeParams` defaults above. The full, unpruned graph is saved on the worker for every job. Integrated gradients and attribution patching are not added. Activation patching is used only to test selected relationships, in the intervention lab.

2. **Edges (Q2):** An edge is the **estimated direct effect** of an upstream node on a downstream node, through the residual stream and attention (with this prompt's attention patterns), in the linearised replacement model. Edges point `source → target` (cause to effect).
   - **Sources:** features, error nodes and input tokens. **Targets:** features and logits. Error and token nodes never have incoming edges; logits never have outgoing ones.
   - A source's layer is always below a feature target's layer, and its position is at or before the target's.
   - Only edges kept after pruning and the caps (Q5) are returned. Indirect effects are never drawn as edges; they appear as paths.

3. **Values and display (Q3):**
   - The **stored** weight is circuit-tracer's raw value: a contribution to the target feature's pre-activation, or to the target's logit relative to the mean logit. It is never rescaled in the API or in exports.
   - Pruning uses circuit-tracer's per-target normalisation internally (incoming |weights| sum to 1); those normalised values are not exposed.
   - The **display** scales to the strongest edge in the returned graph: line width maps |weight| / max |weight| from 0.4 to 5 px, the details panel shows the signed raw weight plus "N% of the strongest edge", and the strength filter is a share of the strongest edge (0–50%, default 5%).
   - Weights are comparable within one graph, not across graphs.

4. **Sign (Q4):** Positive edges are **blue (#2563eb)**, "pushes up" (excites the target feature or raises the logit). Negative edges are **red (#c23a3a)**, "pushes down". Both count equally towards influence and pruning (absolute values), so inhibitory paths are not dropped for being negative.

5. **Pruning (Q5):** two stages, both recorded in `AttributeResult.pruning`.
   - **circuit-tracer `prune_graph`**, node threshold 0.8, edge threshold 0.98 (influence-based, see Context).
   - **Display caps:** at most 200 feature nodes, the most influential first (lowest cumulative influence score), then at most 3,000 edges by |weight|. Error, token and logit nodes that survive pruning are not capped.
   - **Nothing is lost.** The full graph stays on the worker (`storage_ref`). Expanding a node in the UI first reveals its edges hidden by the strength filter, and, through the API's neighbours endpoint backed by a reserve of edges removed by pruning and the caps, its edges removed by the worker as well. This meets PRD 1.3's "preserve access to hidden connections through expansion".

6. **Estimates versus validated relationships (Q6):** three categories, always distinct in the UI and in exports (PRD §10.5):

   | Category | Examples | How it is marked |
   |---|---|---|
   | **Measured** | Activations, token probabilities, logit-target probabilities | "measured" badge (activation inspector) |
   | **Reconstructed** | Feature nodes and their activations (transcoder output) and **error nodes** (what the transcoder fails to reconstruct) | Error nodes shown by default as grey diamonds labelled "error (unexplained)"; may be hidden, never removed from data |
   | **Estimated** | Every edge weight | "estimate" badge on the graph, the graph note "estimated attributions, not tested causal effects; test them with an intervention", the edge panel line "Estimated direct attribution … not a tested causal effect", and `edge_weight` in `pruning` and in exports |

   - **No edge is ever shown as causal.** A relationship becomes **tested** only through the intervention lab: a real feature intervention on the model's forward pass (attention frozen by default, as in DG-1.4), compared with the unmodified baseline. Its result is recorded on the experiment (`validation_status`: untested, supported, refuted, inconclusive), not on the edge.

7. **Scope (Q7):** graphs explain the **next token after the prompt** (logits at the last position). Option C:
   - **Default:** circuit-tracer picks the top candidates until 95% of the probability mass, up to 10 tokens. The graph explains all of them, weighted by probability, and lists them with their probabilities ("Explaining: …").
   - **Per token:** the user picks one or more output tokens; the job passes them as `target_tokens` and the graph explains only those (single-token strings only).
   - Graphs for later tokens of a generated continuation are **not** in Level 1. They would be a new prompt that includes the earlier tokens.

## Graph Data Schema

`AttributeResult` (`src/aimd/contracts.py`):

| Field | Meaning |
|---|---|
| `input_tokens` | Token strings, including the special token circuit-tracer puts at position 0 |
| `logit_targets` | `TokenProb {token, token_id, prob}` for each explained output token |
| `nodes` | `GraphNode` list (below) |
| `edges` | `GraphEdge {source, target, weight}`: node ids and the raw signed estimate |
| `n_active_features` | All active features on the prompt, before selection and pruning |
| `pruning` | Method, thresholds, caps, ranking rules, counts before and after each stage, and `edge_weight: "estimated direct attribution (not a validated causal effect)"` |
| `storage_ref` | The full unpruned circuit-tracer graph on the worker, if saved |

| `GraphNode.kind` | `id` format | Fields set |
|---|---|---|
| `feature` | `f:L{layer}:P{position}:{feature}` | `layer`, `position`, `feature`, `activation` |
| `error` | `e:L{layer}:P{position}` | `layer`, `position` |
| `token` | `t:P{position}` | `position`, `label` (token string) |
| `logit` | `l:{vocab_idx}` | `position` (last), `label` (token string) |

The feature key follows ADR-002: the job's `repro` carries the transcoder set id and revision. The job id is the graph id; the experiment, model and generation metadata are on the job.

**Export envelope** (`exportGraph` in `frontend/src/graph.ts`): `format: "aimd.attribution_graph"`, `format_version: 1`, `exported_at`, `experiment_id`, `job_id`, `prompt`, `model {id, revision}`, `transcoder_set {id, revision}`, `edge_weight` (the estimate wording above), `node_id_format`, `repro` (full `ReproMetadata`), and `graph` (the `AttributeResult` unchanged). Any change to these fields' meaning bumps `format_version`.

## Visualization Standard

- **Layout:** fixed, not force-directed. x = token position, y = layer. Input tokens at the bottom, logits at the top above the last position, features and errors in between. Nodes sharing a layer and position sit side by side (features by activation, then errors).
- **Nodes:** feature = orange circle (#ea580c); error = grey diamond (#9aa3b2); input token = dark rounded box (#1d2330) with the token text; output token = green box (#1f8a4c) with token and probability. Node size is fixed: size never encodes importance.
- **Edges:** arrow from source to target; colour = sign (Q4); width = |weight| relative to the strongest edge (Q3); edges are semi-transparent until selected.
- **Defaults:** strength filter 5%, error nodes shown, unconnected feature and error nodes hidden, all layers. Token and logit nodes always shown.
- **Labelling:** the "estimate" badge, the graph note and the edge-panel wording from Q6 are required wherever edge weights are shown. The feature-name suffix is a description from the feature dictionary, marked as a suggestion (ADR-002).
- **Counts:** the view always states how much is shown ("Showing N of M nodes…") and how much the worker removed ("kept X of Y influential features … and A of B edges after pruning").

## Reasoning

- circuit-tracer's method is the only option that gives a feature-level graph on a 6 GB card at all, and it is the published reference, so Gemma 2 2B results can be checked against Neuronpedia. Its known weakness (it describes a frozen, linearised replacement) is handled by labelling every edge an estimate and testing with real interventions, rather than by switching to a method with the same weakness.
- Keeping raw weights in the data and scaling only the display keeps exports faithful while making the drawing readable. Scaling across graphs would suggest a comparability the method doesn't give.
- Influence-based pruning keeps what matters for the outputs, including long inhibitory paths that a raw |weight| cut would drop. The fixed caps exist only because the browser can't usefully draw thousands of nodes; the reserve and the saved full graph keep them reversible.
- Per-token graphs at the next-token position need no new method (just `target_tokens`), while the default answers the most common question without the user guessing a token.

## Consequences

- **Easier:** Phase 1.4 can test any edge or node in the graph with the same feature keys. Exports are self-describing.
- **Harder:** Users must be taught that a strong edge is a hypothesis. Weights can't be compared across prompts or between the default and per-token graphs.
- **Follow-up work:**
  - Document the attribute result and the neighbours endpoint in `docs/api-spec.md`.
  - Show circuit-tracer's replacement and completeness scores (`compute_graph_scores`) so users see how much of the computation the features explain.
  - Show, on an edge or node, whether an intervention on the experiment has tested it, once the intervention lab records which features it changed.
  - Offer a cross-layer transcoder graph when ADR-002's next method lands (smaller error nodes).

## Revisit If

- Interventions regularly contradict strong edges (for example, the top edges' features have little measured effect), which would call the method or the frozen-attention assumption into question.
- Cross-layer transcoders or a newer circuit-tracer change the node or edge semantics (for example, attention-pattern attribution).
- Users need graphs for whole generated continuations, not just the next token.
- Graphs on Gemma 2 2B or longer prompts exceed the display caps so often that the caps hide relevant structure.

## References

- PRD section(s): Phase 1.3, Decision Gate 1.3; §9.3 (attribution graph); §10.5 (scientific transparency); Risk 5 (graph complexity)
- ADR-001: [Reference Model and Execution Architecture](ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md); ADR-002: [Feature Representation Strategy](ADR-002%20Feature%20Representation%20Strategy.md)
- Research / measurements: [DG-1.4 Early Intervention Evidence](../Research/DG-1.4%20Early%20Intervention%20Evidence.md)
- Code: `src/aimd/worker/runtime.py` (`_attribute`, `_graph_to_result`), `src/aimd/contracts.py` (`AttributeParams`, `GraphNode`, `GraphEdge`, `AttributeResult`), `frontend/src/graph.ts`, `frontend/src/components/AttributionGraph.tsx`
- circuit-tracer 0.5.5: `attribution/attribute_transformerlens.py`, `attribution/context_transformerlens.py`, `attribution/targets.py`, `replacement_model/replacement_model_transformerlens.py` (`_configure_gradient_flow`, `setup_attribution`), `graph.py` (`prune_graph`, `compute_influence`); method: https://transformer-circuits.pub/2025/attribution-graphs/methods.html
