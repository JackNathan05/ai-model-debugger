# ADR-004: Intervention Semantics and Evidence

**Status:** Accepted (2026-12-15, Jack)
**Date:** 2026-12-15
**Decision gate:** DG 1.4
**Owner:** Jack

---

## Problem

Decision Gate 1.4 (PRD Phase 1.4) asks:

1. How will feature activations be modified?
2. Which intervention operations are supported?
3. How will feature interventions map back into the original model's computational space?
4. How will token positions and intervention locations be selected?
5. How will out-of-distribution activation values be handled?
6. How will intervention results be distinguished from natural model behavior?
7. What constitutes sufficient evidence that an intervention had a causal effect?

**Required outcome:** a validated intervention methodology and a documented experiment
execution contract. A change in output must never be presented automatically as proof of a
simple or exclusive causal role.

## Context

**What exists (built for the proof of concept, 2026-12-15).** The worker runs
`ReplacementModel.feature_intervention` from circuit-tracer 0.5.5 on the real model. The UI
offers Suppress, Scale and Set value for one feature at chosen tokens, with "Keep attention
fixed" on by default and optional generated text. The result holds the baseline and modified
top-k next-token probabilities, the KL divergence, and an echo of the parameters. Results are
saved with the experiment and listed as history.

**How circuit-tracer applies an intervention** (read from
`replacement_model_transformerlens.py`, 0.5.5):

- An intervention is `(layer, position, feature, value)`. `value` is an absolute target for
  the feature's activation.
- During the forward pass, the transcoder encodes the MLP input at that layer, giving the
  feature's current activation `a`. The hook adds `(value − a) × decoder_vector` to that
  layer's MLP output at that position.
- The real MLP output is otherwise kept, so the transcoder's reconstruction error stays in the
  model. With no intervention, the run is exactly the original model.
- Effects propagate downstream through the real model: later MLPs, the residual stream, and
  attention value vectors. If an earlier intervention changes a later feature's input, `a` is
  recomputed, so several interventions compose in order.
- `freeze_attention=True` replaces every attention pattern with its value from a clean run of
  the same tokens. LayerNorm scales and MLPs are *not* frozen. They are frozen only when
  `constrained_layers` covers all layers, which gives direct effects only.
- Weights are never written. Hooks are attached with a context manager and are removed when
  the pass ends, including on an error.

**Evidence so far, all on Qwen3 0.6B:**

| Run | Effect | Source |
|---|---|---|
| France → Paris, zero the top 5 features, attention fixed | p(Paris) 0.89 → 0.11 | [DG-1.4 Early Intervention Evidence](../Research/DG-1.4%20Early%20Intervention%20Evidence.md) |
| Same, attention free | p(Paris) 0.89 → 0.34 | same |
| France → Paris, amplify a feature ×3 | Barely moved the output; one mode moved it slightly *down* | same |
| Tokyo → yen, suppress 6 Japan features, attention fixed | yen 51% → 11% (KL 0.55); " US" and " dollar" rise | [PoC Demo Tokyo to Yen](../Research/PoC%20Demo%20Tokyo%20to%20Yen.md) |
| Same, attention free | yen 51% → 17% | same |
| Single feature L16:139039 | 51% → 48%, KL 0.002 | same |
| Single feature L17:109547 | 51% → 35% | same |

- **Speed and repeatability:** frozen-mode runs take about 25 s with lazy transcoders, because
  of the extra clean pass that reads every transcoder from disk. Unfrozen runs take under 1 s.
  Repeat runs give identical results.
- **Baseline tokenization:** the baseline depends on the exact token ids. ADR-001
  observation 6 already requires every job to use the experiment's stored ids.

**What the PRD needs stored (§9.4):** the target feature, the original and modified
activation, the intervention type, the token position, the computational location, the
execution configuration and the resulting output.

## Options Considered

### Q1/Q3: Mechanism

#### Option A: circuit-tracer `feature_intervention`, setting the feature to a target value and adding the difference along its decoder vector to the real MLP output ✅
- **Advantages:**
  - It is the same library and model object that builds the graphs, so graph and
    intervention refer to the same features.
  - It keeps the reconstruction error, so it changes the original model rather than an
    approximation of it (PRD §2: "interventions against the original model").
  - It is already built and verified.
- **Disadvantages:**
  - The effect is only as meaningful as the decoder direction.
  - "Scale" on a feature that is not firing does nothing.

#### Option B: Our own residual-stream steering hooks using decoder vectors
- **Advantages:** full control, and it works for any direction.
- **Disadvantages:** it reimplements Option A and could drift from the graph's definitions.
  Arbitrary directions are not features, which is Level 3 territory.

#### Option C: Run the full replacement model (MLPs replaced by transcoders) and edit there
- **Advantages:** clean, linear semantics.
- **Disadvantages:** it drops the reconstruction error, so results describe the replacement
  model, not the original. This fails the PRD's causal-validation principle.

### Default execution mode

#### Option A: Attention fixed only (the current default)
- **Advantages:** it matches the attribution graph, which also holds attention fixed.
- **Disadvantages:** it is not how the real model behaves, and it is the slow mode
  (about 25 s).

#### Option B: Attention free only
- **Advantages:** it is the real model's behavior, and fast.
- **Disadvantages:** you can't tell how much of the graph's predicted effect is undone by the
  model compensating.

#### Option C: Both, side by side ✅
- **Advantages:** the gap between them measures compensation (0.11 vs 0.34 above). The extra
  cost is under 1 s.
- **Disadvantages:** one more number to explain in the UI.

### Q7: Evidence standard

#### Option A: Output-change threshold only
- **Disadvantages:** large features move outputs whatever they encode. It says nothing about
  specificity.

#### Option B: Threshold, direction check and matched random controls on the same prompt ✅
- **Advantages:** a cheap, honest claim about one prompt. It catches "any big edit here would
  do this".
- **Disadvantages:** a single prompt still does not generalise.

#### Option C: Require a prompt set and statistics before any claim
- **Advantages:** the strongest evidence.
- **Disadvantages:** heavy for an interactive tool. This is the Level 2 automated-validation
  job (PRD Phase 2.4). ADR-004 defines it as the top evidence level, but Level 1 does not
  require it.

## Decision

### 1. How feature activations are modified (Q1)

An intervention sets one transcoder feature, at one layer and token position, to a target
activation value. The worker adds `(target − current activation) × decoder vector` to that
layer's MLP output, using circuit-tracer `feature_intervention`. The rest of the forward pass
is the original model, reconstruction error included. Weights are never written. Several
interventions in one run are applied together, in layer order.

### 2. Supported operations (Q2)

| Operation | Target value | Status |
|---|---|---|
| **Suppress** | 0 | built |
| **Scale** (amplify > 1, weaken < 1) | k × the activation observed at that position in this prompt (k ≥ 0) | built |
| **Set value** | a number the user types | built |
| **Patch** | the same feature's activation from another prompt (a source experiment and position) or from another position in this prompt | to build |
| **Combined** | several of the above in one run, e.g. suppress all six Japan features | API ready, UI to build |
| **Compare** | several separate interventions on one prompt, shown as one table against the same baseline | to build |

Out of scope for Level 1: arbitrary steering directions, attention-head or error-node
interventions, and weight edits.

### 3. Mapping back into the model (Q3)

As in decision 1, the edit enters the model as a change to one layer's MLP output at one
position, along the feature's decoder vector. The UI and results record the location as
`MLP output, layer L, token t`. The modified activation stored is the target value. The
original activation is the one measured in the clean run.

### 4. Positions and locations (Q4)

- **Location:** fixed by the feature, as its transcoder's layer, at the MLP output.
- **Positions:**
  - Default: every prompt token where the feature fired (activation > 0).
  - The user can choose any subset of prompt tokens.
  - A graph node starts with its own token.
- **Generated tokens:** interventions apply only at prompt positions, never at generated
  tokens. Generated text re-runs the full sequence each step (no KV cache), so positions
  always line up. The UI says this in the generation option.

### 5. Out-of-distribution values (Q5)

- **The usual range:** the reference is the feature's dictionary statistics, its maximum
  activation over the corpus.
- **Allowed, never blocked:** a target is out of distribution if it is negative, or more than
  the feature's corpus maximum. The worker still runs it, because researchers sometimes want
  that.
- **Flagged:** the result carries `out_of_range: true` with the reference maximum, and the UI
  shows "outside the range this feature reaches on real text".
- **Scaling a silent feature:** "Scale" on a position where the feature is 0 is a no-op. The
  UI says so instead of reporting "no effect".
- **Weaker evidence:** evidence from out-of-distribution interventions can reach at most
  "effect on this prompt" (see decision 7).

### 6. Separating intervention results from natural behavior (Q6)

- **Never overwritten:** an intervention result is a separate saved record. It never
  overwrites the experiment's natural output.
- **Baseline in the same job:** every result recomputes its baseline in the same job, from the
  same token ids, and shows the two side by side.
- **Always labelled:** the result is labelled "modified" with its operation, positions,
  location, mode (attention fixed or free) and out-of-range flag.
- **Both modes by default:** each intervention runs with attention fixed and attention free.
  The gap between them is reported as "how much the rest of the model compensates".
- **Text a model never produced:** generated text under an intervention is labelled
  "generated with the intervention applied".

### 7. Sufficient evidence of a causal effect (Q7)

Each result is classified at one of four levels. It is shown in words, never as "proven" or
"the cause".

| Level | Rule (attention free unless stated) | Shown as |
|---|---|---|
| 0 No measurable effect | Target token's probability changes by less than 0.05 absolute **and** KL < 0.01 | "No measurable effect on this prompt" |
| 1 Effect on this prompt | Above either threshold | "Changes the output on this prompt" |
| 2 Specific effect (since 2026-12-29 named "Larger than all its comparisons", with the matching of ADR-010 Amendment 4) | Level 1, **and** the change is in the direction the attribution graph predicts (when a graph exists), **and** it exceeds the same operation applied to each of 10 control features: features at the same layer with activation within ±50% of the target's, same token first, then other prompt tokens (Amendment 1), picked at random with a recorded seed | "Specific effect on this prompt: larger than 10 matched controls" |
| 3 Robust effect | Level 2 on most prompts of a prompt set that share the behavior | "Robust across N prompts". Level 2 (Phase 2.4) |

Other rules:
- **Thresholds are provisional.** They are calibrated on Qwen3 0.6B and will be checked
  against Gemma 2 2B and the published examples in Phase 1.6.
- **The research record:** "Supported" requires Level 2. "Partially supported" is allowed at
  Level 1. Out-of-range interventions cap at Level 1.
- **Overlapping pathways:** the results view always notes that an effect shows the feature
  *contributes* on this prompt. It does not show that the feature is the only route, or that
  the model has a single mechanism.

### Experiment execution contract

**Request** (`InterveneParams`, extended):

```text
prompt, interventions[], freeze_attention (kept), modes: ["frozen","free"] (default both),
generation (optional), controls: int (default 0; Level 2 check uses 10), control_seed
interventions[i] = {
  layer, position, feature,
  op: "suppress" | "scale" | "set" | "patch",
  value,                      # the absolute target actually applied
  scale?: number,             # for op=scale
  source?: {experiment_id, position}   # for op=patch
}
```

**Result** (`InterveneResult`, extended). Per mode, it stores:

- `baseline_top_k`, `modified_top_k` and `kl_divergence`.
- `target_token`, `delta_target_prob`.
- `generated_text` (optional).
- `modified_activations`: for each intervened feature, the original and new value. Also the
  20 features at later layers whose activation changed most.

Shared across modes:

- `interventions` (echoed), `out_of_range` (with each feature's reference max) and
  `evidence_level` (0–3), with the numbers behind it.
- `controls[]` when run.
- The usual `ReproMetadata`: model and transcoder revisions, token ids, seed and software
  versions.

**Guarantees:**

- **No lasting effect:** hooks are scoped to the job. A failed job leaves no state, and the
  next job's baseline equals a clean run. A test must cover this.
- **Reproducible:** re-running a saved intervention on the same assets reproduces its
  probabilities within 1e-4 in fp32. A "Reproduce" action re-runs it and reports any
  difference.
- **Attribution changes:** not computed in Level 1. Rebuilding a graph under an intervention
  takes minutes, so the result says "not computed". This is revisited in Level 2.

## Reasoning

- **Mechanism:** Option A keeps interventions on the original model, which is the PRD's
  core causal-validation principle. It also shares feature definitions with the graphs
  (ADR-003), and it is already built and verified on the GPU.
- **Both modes:** the frozen/free gap was large in both of our experiments (0.11 vs 0.34;
  11% vs 17%). Showing only one would hide either the graph's prediction or the model's real
  behavior. The free run costs under a second.
- **Evidence levels:** they turn "the output changed" into a claim scaled to what was
  actually tested. The matched controls answer the most common objection to a single
  ablation: any large edit at this layer might do the same. That check is cheap at Level 1,
  because control runs are in the fast free mode. The full statistical standard belongs to
  Level 2's automated validation, as the PRD plans.
- **Flag, don't block:** out-of-range values are flagged rather than blocked because
  amplification is non-linear (the ×3 result). Researchers need to try it, but such results
  must not be over-trusted.

## Consequences

**Easier:**
- Every result says what was done, where, in which mode, and how strong the evidence is.
- Research records cannot claim "Supported" on a single unspecific ablation.

**Harder:**
- Each intervention runs at least twice. The frozen run dominates (about 25 s on the dev GPU
  with lazy transcoders).
- A Level 2 check adds 10 fast control runs.

**Follow-up work (Phase 1.4 build items this creates):**
1. Extend the contract with `op`, `scale`, `source`, `modes`, `controls`,
   `modified_activations`, `out_of_range` and `evidence_level`. Keep old saved results
   readable.
2. Patch operation, with a source experiment and position.
3. Combined interventions in the UI (several features in one run), and a compare table for
   several runs.
4. Capture changed activations (`return_activations=True`, top 20 downstream changes).
5. Matched controls and the evidence-level classifier, with research-record gating.
6. Out-of-range flagging from dictionary maxima.
7. A Reproduce action, and a test that a failed intervention leaves the next run clean.
8. Correct the [early evidence note](../Research/DG-1.4%20Early%20Intervention%20Evidence.md):
   "attention fixed" freezes attention patterns only, not LayerNorms or MLPs.

## Amendment 1 (2026-12-15, made during the build; confirmed by Jack 2026-12-15): controls may come from other tokens

**What changed.** (**Replaced for new runs on 2026-12-29 by ADR-010 Amendment 4:** comparisons only at the same token, from up to 2 layers away, by strength, at least 5. The label is now "Larger than all N comparisons on this prompt".) Matched controls are features at the same layer whose clean activation is
within ±50% of the target's. Candidates at the same token are used first. When there are too
few, candidates at the other prompt tokens (from token 1, since circuit-tracer zeroes token 0)
are added, and each control is changed at its own token. The relative change, the seed and
the count (10) are unchanged.

**Why.** The first GPU run hit this ADR's "controls often unavailable" condition at once.
These transcoders are sparse:

- **Per token:** a median of 9 features are active per layer and token on the Tokyo prompt.
  At layer 17, token 9 there are only 7, and just one is within ±50% of L17:109547. So 10
  same-token controls is impossible by construction, and level 2 could never be reached.
- **Across the prompt:** at the same layer over all prompt tokens there are 21–39 matches.

**Cost.** A control at another token is a weaker match: it edits an equally strong feature
at the same layer, but in a different place. The results show which token each control used.
Revisit this if Gemma Scope, which has more active features per token, makes same-token
controls routinely available.

## Amendment 2 (2026-12-25, accepted by Jack with ADR-008): looser controls for whole circuits

**Change.** When an intervention switches off exactly the features of a saved circuit, each of its
10 controls swaps every feature for a random active feature outside the circuit: in the same layer
where possible, picked among the 8 closest activations, without requiring ±50%. The result
reports how close the match was. Every other intervention keeps the rule above, and the other
conditions for level 2 are unchanged.

**Why.** Ten close matches for 10 or more features at once do not exist on these prompts: no set
got more than 7 (ADR-008, finding 12), so level 2 was out of reach whatever the effect.

**Cost.** The controls add up to 78% to 92% of the circuit's total activation, so they are
slightly weaker than what they are compared with. Level 2 for a circuit is weaker evidence than level 2 for
one feature.

**Result (2026-12-26).** All four circuits tested in the real model beat all 10 controls (ADR-008, findings 17 and 18).

## Amendment 3 (2026-12-26, accepted by Jack with ADR-010): level 2 needs the answer itself to move

Level 2 also requires the measured token to change by at least 5 points. Before, a change in the rest of the output (KL) was
enough, and one Gemma feature reached level 2 while the answer moved 1 point. Results saved earlier keep their level.

## Threshold check on Gemma 2 2B (2026-12-26)

The published Dallas → Austin groups were each switched off on Gemma 2 2B. The thresholds (0.05 and 0.01)
put every group where its published role says it belongs: three at level 2, "capital" at level 1 because it
had no matched controls, and the "largely ineffective" "state" at level 0. **No change to the thresholds.**
Numbers and caveats: [Level 1 Validation](../Research/Level%201%20Validation.md).

## Revisit If

- The thresholds misclassify known effects when checked on Gemma 2 2B and the published
  examples (Phase 1.6).
- Controls are often unavailable, because too few features are active at a layer and
  position to match.
- Cross-layer transcoders are adopted: their decoders write to several layers, which changes
  "location".
- Level 2 automated validation needs effects across positions or generated tokens, such as
  open-ended interventions during generation.
- circuit-tracer changes `feature_intervention` semantics, for example what
  `freeze_attention` freezes.

## References

- PRD sections: §2 (causal validation), Phase 1.4 and DG 1.4, §9.4 (intervention data),
  §10.2–10.3 (reliability, reproducibility), Phase 2.4 (automated causal validation).
- Research and measurements:
  - [DG-1.4 Early Intervention Evidence](../Research/DG-1.4%20Early%20Intervention%20Evidence.md)
  - [PoC Demo Tokyo to Yen](../Research/PoC%20Demo%20Tokyo%20to%20Yen.md)
  - `experiments/results/intervention_Qwen_Qwen3-0.6B.json`
- Code:
  - circuit-tracer 0.5.5 `ReplacementModel.feature_intervention` and
    `setup_intervention_with_freeze`
  - `src/aimd/worker/runtime.py` `_intervene`
  - `frontend/src/intervention.ts`
- Related ADRs: ADR-001 (token ids, execution), ADR-002 (transcoder features), ADR-003 (graph
  semantics, estimate vs validated).
