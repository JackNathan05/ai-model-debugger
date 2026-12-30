# ADR-017: Cross-Model Comparison

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.4 (Cross-Model Representation Alignment)
**Owner:** Jack
**Needs first:** ADR-014, the second training from ADR-015, "enough" from ADR-016

---

## In short

- Two models are compared on three levels: **what they answer, which words matter to them, and which features do the same job.**
- Two features count as similar if they **fire on the same texts**. They have "the same role on these prompts" only if switching them off also does the same.
- The app never says that two features are the same, and never says that something exists "only in this model". It says "no match found".
- Before anyone uses it, the method must pass a test with a known answer: a model compared with itself, and with mixed-up texts.

## Problem

PRD Decision Gate 3.4 asks:

1. How will features from different models be aligned?
2. Can feature similarity be measured meaningfully?
3. Should alignment be based on activation behavior, functional effects, or both?
4. How will differences in architecture be handled?
5. How should incomparable features be represented?
6. What evidence is required before describing two features as equivalent?

Required outcome: a defensible cross-model comparison methodology.

## Context

- **Feature numbers and directions mean nothing in another model.** Number 500 in Gemma has no relation to number 500 in Llama, and the two models have different sizes inside.
- **Firing on the same texts is the usual method** in research ([Lan and others](https://arxiv.org/abs/2410.06981)). Results are mixed: groups of features on one theme are similar across models, but single features often have no partner.
- **Even one model does not match itself fully.** Two trainings on Llama 3 8B shared about 30% of features ([Paulo and Belrose](https://arxiv.org/abs/2501.16615)). So a missing partner may come from the training of the features and say nothing about the model.
- **"Only in this model" is often a mistake of the method.** A study of Gemma 2 2B and its chat version found that most features that looked new were present in both, just with a different strength ([Minder and others](https://arxiv.org/abs/2504.02922)).
- Models cut text into different pieces. " Beijing" is one piece in all three families we checked, but other words are not.
- Your PC can hold one model at a time. Saved graphs and results can still be compared afterwards.

## Options Considered

### Option A: compare only answers and word influence
- **Advantages:** solid and simple.
- **Disadvantages:** does not answer "do they use the same mechanism?"

### Option B: match features by firing, then test their effect (recommended)
- **Advantages:** both parts are measured. Needs no training.
- **Disadvantages:** many features will have no match.

### Option C: train one shared feature set for two models
- **Advantages:** features are shared by design.
- **Disadvantages:** must be trained for every pair, and has the known mistake described above. Our graphs cannot use it.

## Decision

### 1. Three levels, each with its own evidence

| Level | Question | How |
|---|---|---|
| **Answer** | Do they say the same, and how surely? | Run the same prompt. Exact |
| **Words** | Do the same words of the prompt matter? | Switch off what the graph finds at each word, in both models. Measured |
| **Features** | Do features with the same job exist? | Match by firing, then test. Measured |

**Models are compared on a prompt only if both give the expected answer.** Otherwise the app shows the different answers and stops there.

### 2. Matching by firing

- Both models read the same texts, about 1 million words. Firing is lined up **by place in the text**, not by word piece.
- Two features match if each is the other's best partner, and their agreement (correlation) is higher than 99.9% of best partners in mixed-up texts.
- Depth is compared as a share of the model's layers. A match between very different depths is allowed and shown.

### 3. Both firing and effect

| Label | Evidence |
|---|---|
| **No match found** | Nothing passed. The app adds: "This does not mean the other model lacks it" |
| **Fires alike** | The match above |
| **Same role on these prompts** | Fires alike, **and** switching each off is "supported" for the same answer in its own model, on at least 4 of 5 prompts |

- The word "equivalent" is not used. "Same role" is the highest label.
- Effects are compared by direction and by share of the answer lost, not by raw strength.

### 4. The method must pass this first

Fixed before any comparison is shown to users:

| Test | Limit |
|---|---|
| A model against itself, same features | At least 99% matched |
| Against mixed-up texts | At most 1% matched |
| One model, two feature trainings (ADR-015) | No limit. This is the **ceiling**: how much can be matched at all. Shown beside every result |

If the first two fail, only levels "answer" and "words" are released.

### 5. Different architectures

ADR-014 describes each family. A part that one model lacks shows "not available". Circuits are compared by which words they start from, how deep they go, how many features they need, and how many have a match.

### 6. What can be asked

- **Facts:** yes. This is the best case.
- **Two versions of one model:** yes, and easier, because one feature set may serve both. See ADR-018.
- **Refusals:** only the next word, and only between chat models. Whether a model refuses is a longer behaviour that the app cannot explain yet.

## Order of building

1. One prompt on several models, one after another, with one page for the answers.
2. Word level.
3. Matching by firing, and the tests in section 4.
4. "Same role" tests, circuits side by side, the report.
5. **Trial:** 10 facts that at least two of Qwen3 0.6B, Gemma 3 1B and Llama 3.2 1B know. Reported whatever comes out.

**Done means:** the tests in section 4 passed or their failure is reported, and the 10 facts have a report in which every claim has a label from section 3.

## Results (2026-12-30)

**The method passed its own tests. In the trial, no pair of features reached "same role".** Result: `experiments/results/compare_facts.json`, also shown on the page "Compare models".

| Test | Limit | Result |
|---|---|---|
| A set against itself | at least 99% | **100%. Passed** |
| Mixed-up texts | at most 1% | **0.0% to 0.8%** in all pairs. **Passed** |
| Two feature sets of one model: the ceiling | none | 28% (the small and the big published set of Gemma 3 270M) |

**The trial:** 20 prompts that at least two of the three models answer as expected: capitals, languages, opposites, and "what comes next". Gemma 3 1B answers " a" to four of the five capitals, so it was compared on 16.

| Features from the circuits of | with a partner in | |
|---|---|---|
| Qwen3 0.6B | Gemma 3 1B / Llama 3.2 1B | 27% / 24% |
| Gemma 3 1B | Qwen3 0.6B / Llama 3.2 1B | 23% / 34% |
| Llama 3.2 1B | Qwen3 0.6B / Gemma 3 1B | 30% / 35% |

- **Different models match about as well as two feature sets of one model** (28%). So a missing partner says little about the models.
- **Same role: 0 of 218 pairs.** The closest: a feature for "The official language of ..." is needed on 5 of 5 prompts in Qwen3 (layer 22, 71219), and its partner in Llama on 3 of 5 (layer 11, 105416). 4 are needed.
- **Why so few:** of 1,699 tests, 1,064 were on prompts where the feature does not fire. Only 36 showed a clear effect. In only 30 of the 218 pairs do both features fire on at least 4 of their prompts.
  In the 45 capital pairs, 24 include Gemma, which had one usable prompt, so they could not reach the label.
- **Words:** two models lose most at the same word in 5 of 16, 2 of 20 and 4 of 16 prompts. This measures what each feature set finds at a word, so part of the difference comes from the sets.

**What this means:** the app can show that features in different models fire alike. It cannot show that these models answer a fact in the same way, and it does not show that they answer differently.

**"Revisit if" has happened:** nothing reached "same role". Single features are probably too small a unit, as in Phase 3.3, where no circuit of 20 features was enough by itself.
The next step would be to compare **groups** of features that fire alike. That is a new decision and is not built. The label and its limit stay as they are; I did not lower them after seeing the result.

**Different from the plan:**

- **250,000 words** were read for matching, not 1 million, to save rented time.
- **The ceiling** comes from two published sets of different size, not from two trainings of our own.
- **20 prompts of four kinds**, not 10 facts.

## Reasoning

- **Two kinds of evidence fail in different ways.** Features can fire together by habit without doing the same. Features can have the same effect for different reasons. Both together say more.
- **The ceiling is the honest yardstick.** "20% matched" sounds poor, until you know that two trainings on one model shared only about 30%.
- **"No match found"** is what we measure. "Does not exist" is not.

## Decided by Jack (2026-12-29: all as proposed)

1. **The strict words** ("same role on these prompts" as the highest, "no match found" instead of "only here"). Proposed: yes.
2. **The first comparison.** Proposed: facts, on Qwen3 0.6B, Gemma 3 1B and Llama 3.2 1B. Alternative: a chat model against its base model, which is easier and leads straight to Phase 3.5.

## Consequences

- An investigation can now belong to several models. The data model gets a new "comparison" that points to one experiment per model.
- Running a million words through three models takes GPU time once per feature set. The result is saved and used again.
- Llama 3.2 1B needs a rented GPU, which asks first.
- Many comparisons will end with "no match found". The app must present that as a normal result.

## Revisit If

- The ceiling is below 20%. Then single features are the wrong unit, and groups of features should be compared.
- Nothing reaches "same role" in the trial, even where both models know the fact.

## References

- PRD section(s): Phase 3.4
- ADR-010 (evidence), ADR-014 (families), ADR-015 (two trainings), ADR-016 (circuits)
