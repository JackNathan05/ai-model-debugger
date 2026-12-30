# ADR-015: Feature Discovery

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.2 (Feature Discovery Strategy)
**Owner:** Jack
**Needs first:** ADR-014 (the model check)

---

## In short

- The app gets **one way to measure how good a feature set is**, used for published sets and for our own.
- We can then **train our own features**, starting with one layer of Gemma 3 270M. We use an existing training library and do not invent a new method.
- Published feature sets stay the default. Our own set may be used only if it is about as good as the published one.
- We always train twice with different starting numbers. That shows which features come back and which are chance.
- Nobody knows yet how long training takes on your PC. The first step measures that, and stops there.

## Problem

PRD Decision Gate 3.2 asks:

1. Which feature extraction algorithms should be developed internally?
2. Which should remain external integrations?
3. How should feature quality be measured?
4. What computational resources are required?
5. Should dictionaries be trained for entire models or selected layers?
6. How will the platform handle feature splitting and superposition?
7. How will dictionary quality be benchmarked across models?

Required outcome: a validated feature discovery and quality assessment strategy.

## Context

**What our present feature set looks like** (Qwen3 0.6B, 28 layers, 163,840 features each, 3,000 texts of 64 words or word parts, counted 2026-12-29):

| Measure | Value |
|---|---|
| Features that never fired | 30% (1% to 49% per layer) |
| Features that fire on more than 1% of the text, of those that fired | 0.04% |
| Share of the answer that features explain in a graph | 38% to 41% on five prompts |

- "Never fired" may only mean that 3,000 texts are too few. Still, it is a number to compare a new set with.
- **Training twice gives different features.** For one large feature set on Llama 3 8B, only about 30% of the features came back when only the random start was changed
  ([Paulo and Belrose](https://arxiv.org/abs/2501.16615)). The features that did not come back were often understandable too. Another paper says that the right training choices make this better
  ([ACL 2026](https://aclanthology.org/2026.acl-long.99.pdf)).
- **A library exists.** [sparsify](https://github.com/EleutherAI/sparsify) by EleutherAI (MIT licence) trains transcoders on any Hugging Face model and can train several random starts at once. It needs no large
  storage, because it does not save activations. By default it reports to an online service, Weights & Biases. **We turn that off**, so nothing leaves your machine.
- circuit-tracer can load per-layer sets of the kind sparsify trains (it has settings for "top k" and for a skip connection). The files must be converted, which is not tried yet.
- **Size:** 16,384 features for one layer of Gemma 3 270M are about 21 million numbers, which is small. For Qwen3 0.6B with 163,840 features it is 336 million per layer.
- I found no reliable figure for training time.

## Options Considered

### Option A: only measure, never train
- **Advantages:** cheap. Useful at once for every set we load.
- **Disadvantages:** the app stays dependent on what others publish. The PRD asks for more.

### Option B: measure, and train with an existing library (recommended)
- **Advantages:** no research on training methods. Works for models without a published set.
- **Disadvantages:** needs GPU time. Our set will probably be worse than one made with far more computing power.

### Option C: write our own training method
- **Advantages:** full control.
- **Disadvantages:** a research project in itself, with no sign that we would do better.

## Decision

### 1. What we build and what we take from others

| We build | We take from others |
|---|---|
| The quality measurement, the version list, the conversion, the start and stop of training | The training method (sparsify, "top k" per-layer transcoders), published sets, the training texts |

SAEs that describe a value instead of a step in the computation are not added. Our graphs need transcoders (ADR-002).

### 2. How quality is measured

One command and one page in the app, the same for every set. All on texts that were not used for training.

| PRD asks for | How we measure it |
|---|---|
| Reconstruction | How much of the MLP output is missed, and how much the next-word chances change (KL) when the features replace the real MLPs |
| Sparsity | Average number of active features per word |
| Activation frequency, dead features | Share that never fires, and share that fires on more than 1% of words |
| Completeness | The replacement score of graphs on 10 fixed prompts |
| Interpretability | The description test of ADR-007, on 50 random features. Uses Claude, so it is optional |
| Stability | Share of features that come back in a second training. Two features match if they point the same way for both reading and writing (cosine above 0.7) |
| Consistency | Whether a feature fires equally often in two halves of the texts |
| Several meanings in one feature | Only roughly: a low score in the description test, or firing very broadly. **We say so** |
| Splitting and merging | Features in one layer with nearly the same direction (cosine above 0.7) are listed as "similar features" |

### 3. When our own set may be used

Fixed before any training. Compared with the published set for the same model, at about the same number of active features:

| Question | Limit |
|---|---|
| Does it copy the model well enough? | KL at most 1.5 times that of the published set |
| Are too many features unused? | At most 30% never fire (as in the Qwen set we use), on the same amount of text |
| Do graphs hold? | Passes checks 3 and 4 of ADR-014 |

If there is no published set, the page shows the numbers with "no comparison possible", and verdicts end at "partially supported" at most.

### 4. Which layers

**First one layer, then all of them.** One layer is enough to learn how long it takes and how good it gets. A graph needs every layer, so a set for only some layers can be measured and explored, but not used for graphs.

### 5. Splitting and superposition

- We do not claim to solve them. Similar features are **shown together, never merged silently**.
- A feature that came back in the second training is marked "stable". Others are marked "seen in one training only". Reports show this mark.

### 6. Comparing between models

The page puts sets for different models side by side, but gives no single score and no ranking. A larger model is harder to copy, so the raw numbers do not mean the same thing.

### 7. Versions

- Each set is saved in its own folder with the model and its exact version, the settings, the texts, the random start and the quality numbers. A set is never overwritten.
- Results always name the set they used. This exists already for published sets.
- Nothing is uploaded. Publishing a set would be a separate question to you.

## Order of building

1. The quality measurement. Run on Gemma 3 270M's two published versions, and on Qwen3 0.6B.
2. **Time test:** train one layer of Gemma 3 270M for 15 minutes, look at speed and memory. Then I tell you how long a full training would take and ask.
3. One layer, two random starts, compared with the published set.
4. All 18 layers, twice, if step 3 meets the limits. On your PC overnight or on a rented GPU.
5. Conversion for circuit-tracer, the check of ADR-014, the version list and the page.
6. One saved question asked again with our own features.

**Done means:** the quality page works for at least three published sets, and we have one full set of our own that is either usable or honestly marked as not good enough.

**Money limit (proposed):** at most 10 hours of a rented GPU for this phase, about $9 at the rate we noted in December. Each rental still needs your OK.

## Results (2026-12-30)

**We have our own full feature set for Gemma 3 270M (`own-g270m-seed0`). It passes every limit from section 3, but it is weaker than the published set, and most of its features do not come back in a second training.**

All sets on the same texts (`config/feature_quality.json`):

| | Our set | Published, small | Published, big | Qwen3 0.6B | Limit for ours |
|---|---|---|---|---|---|
| KL, one layer replaced at a time | **0.110** | 0.086 | 0.060 | 0.078 | 0.129 |
| Never fire | **18.7%** | 6.1% | 0.8% | 26.7% | 30% |
| MLP output missed | 15% | 11% | 7% | 43% | |
| Active features per word | 34 | 32 | 143 | 13 | |
| KL, all layers replaced | 3.7 | 3.2 | 1.9 | 4.1 | |
| Replacement score of graphs | 0.54 | 0.67 | 0.79 | 0.37 | |

- **Checks 3 and 4 of ADR-014: passed**, and the other three as well. The graph matched the real change for 20 of 20 features, and 0 of 120 random features were called "supported".
- **The early layers are weak.** The limits are about the average of all layers. In layer 0, 90% of the features never fire, in layers 1 and 4 more than half.
- **Stability: 8% to 11%** of the features came back in a second training (11% in layer 3, 11% in layer 9, 8% in layer 15; `experiments/results/own_stability.json`).
- **Three questions with both sets** (`experiments/results/own_question.json`): one ended the same way ("a lead, not an answer"), one could not be asked because the model does not give the expected word,
  and one was "repeated on several prompts" with the published set but only "a lead" with ours. Three questions are too few for a conclusion.

**"Revisit if" has happened:** fewer than half of the features come back. Which single features our set has depends mostly on that one training. A finding about it says that
switching off *this direction* changes the answer. It does not say that the model has such a part.

**Different from the plan:**

- **Our own training step.** It follows the method of sparsify, but the number of active features is an average over all words (BatchTopK) and not fixed per word. With a fixed number, the set did not survive the change to the format the app needs.
- **The second training covers three layers, not 18,** to save rented time. So only for those layers is it known how much comes back.
- **The marks "stable" and "seen in one training only" are not built.** With 8% to 11% found again in three layers, nearly every mark would be the second one. The warning above applies to the whole set.
- **The description test** of 50 random features was not run.

**Time:** 60 million words, 3.8 hours of training for the full set on an L4, partly with other work beside it.

## Reasoning

- **Measuring comes first.** Without it, we could not say whether our own set is any good, and it is useful even if training fails.
- **The smallest model first.** A mistake costs minutes there.
- **Two trainings.** One training cannot show which features are chance. This number is also needed for comparing models (ADR-017).

## Decided by Jack (2026-12-29: all as proposed)

1. **Train at all?** Proposed: yes, but only the small model, and stop after the time test to decide. Alternative: only measure published sets.
2. **The limit "at most 1.5 times the published KL".** It is a first guess. A stricter limit makes failure more likely, a looser one makes weaker evidence.
3. **The money limit of 10 rented hours.**

## Consequences

- New: training as a kind of job that can run for hours, with stop and continue. The present queue handles one job at a time, so other work waits.
- The training library is a new dependency. It is installed separately, so that it cannot break the app.
- Your PC needs free memory and disk space. Today it has 1.6 GB and 22 GB.

## Revisit If

- The time test shows that a full training costs more than the limit.
- Published sets appear for every model we want.
- Fewer than half of the features come back in the second training. Then findings about single features need a stronger warning.

## References

- PRD section(s): Phase 3.2
- ADR-002 (features), ADR-007 (descriptions), ADR-014 (model check)
- Measurements: `data/dictionary/` (statistics per layer), [known limitations](../../docs/known-limitations.md) 1.1
