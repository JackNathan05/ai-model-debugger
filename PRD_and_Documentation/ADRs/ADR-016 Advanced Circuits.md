# ADR-016: Advanced Circuits

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.3 (Circuit Completeness and Representation)
**Owner:** Jack
**Needs first:** ADR-014

---

## In short

- The app never calls a circuit "complete". It shows two measured numbers: how much the answer **needs** the circuit, and how much of the answer the circuit gives **alone**.
- Features that work together, or replace each other, are shown **only when a test in the real model showed it**, never as a guess in the graph.
- New: which **attention heads** carry a connection. Today the graph treats attention as fixed and says nothing about it.
- Large graphs can be opened in steps: route, group, feature.
- Features that write to several layers come last, and only if they explain clearly more.

## Problem

PRD Decision Gate 3.3 asks:

1. How should the platform define a complete circuit?
2. How should it represent nonlinear interactions?
3. How should it handle parallel pathways?
4. Can multiple attribution methods be combined?
5. How should circuits be compared across different models?
6. What constitutes a sufficiently validated circuit?

Required outcome: a consistent framework for representing and evaluating complex computational circuits.

## Context

From the 172 tests of the last two sets of questions (Qwen3 0.6B), counted 2026-12-29:

| Question | What the data says |
|---|---|
| How much does a circuit explain? | 20 features carry 9% to 17% of what features can explain, and features miss about 60% (ADR-008) |
| How far do circuit tests get? | 16 of 18 "partially supported", the highest a circuit can reach today |
| Does letting attention react change the result? | For single features, 6 of 25 clear effects were clear in only one of the two attention modes. In 20 of 25 the effect was smaller when attention could react |
| Do two features do more together than apart? | Rarely. In 26 pairs, the difference from simply adding up was 0.6 points in the middle case. It was above 3 points in 3 pairs, at most 6.0 |

- So interactions exist but are uncommon, at least between the pairs our ranking picks. Attention matters more often.
- **Attention is a known gap.** Anthropic's team writes that missing attention makes these graphs useless for many prompts. They describe a way to show how much each head carries of a connection
  ([attention update](https://transformer-circuits.pub/2025/attention-qk/index.html)). Explaining *why* a head looks at a word is harder, and they list open problems.
- **The circuit for a task can change with the wording** ([2026 preprint](https://arxiv.org/abs/2602.13483)). This fits our own result that only 1 of 8 checks on other prompts held.

## Options Considered

### Option A: better search only
Find larger or smarter circuits from the same graph.
- **Advantages:** no GPU work.
- **Disadvantages:** the graph is an estimate. A cleverer search in an estimate gives no better evidence.

### Option B: measure more, and show attention (recommended)
- **Advantages:** answers the open questions with tests in the real model. Uses what exists.
- **Disadvantages:** more GPU time per circuit.

### Option C: change to features that write to several layers now
- **Advantages:** shorter paths, possibly fewer features per circuit.
- **Disadvantages:** changes graphs, tests and comparisons at once. We have not measured whether they explain more on our prompts.

## Decision

### 1. No circuit is called complete

Every circuit shows:
- **Needed:** how much of the answer is lost when the circuit is switched off. This exists.
- **Enough:** how much of the answer stays when every *other* active feature is switched off and only the circuit is left. New.
- **Not seen:** the part of the model that features miss. This exists.

The parts that features miss stay on in the "enough" test. The app says so beside the number.

### 2. Interactions

- Measured as the difference between switching off both and adding up the two single effects. This is computed on the log-odds of the answer, where independent effects add up better, and also shown in points.
- **Shown as an interaction only if** it is at least 3 points and larger than the same difference in 10 similar pairs. Otherwise the app says "no interaction found".
- **Competition** is the case where switching one off makes the other stronger. It is measured, not guessed.
- Interactions are drawn as a different kind of line, never mixed with the estimated connections.

### 3. Parallel routes

- Routes are groups of features that lead to the answer without sharing features (ADR-008 finds these already).
- **"Can replace each other"** needs a test: each route off alone does little, both off do much. The limits: less than 5 points each, at least 10 points together, and more than 10 random sets.

### 4. Several methods side by side

Three views on one connection, **never averaged into one number**:

| View | Kind |
|---|---|
| The graph's connection strength | Estimate |
| Which attention heads carry it, and their shares | Estimate, exact as long as attention is held fixed |
| The measured effect | Measured |

Where they disagree, the app points that out. A disagreement is often the most useful thing to look at.

New test: hold **one head's** attention fixed, or switch one head off, and see whether the effect is still there. *Why* a head looks at a word is not explained.

### 5. Comparing between models

By the rules of ADR-017. Feature numbers of two models are never compared directly.

### 6. When a circuit is well tested

| Level | Needs |
|---|---|
| Candidate | From the graph only |
| Tested | "Needed" passes as today. Ends at "partially supported" |
| **Well tested** (new) | Needed passes, **and** alone it keeps at least half of the answer's advantage, more than 10 random sets of the same size, **and** both hold on 4 of 5 other prompts of the same kind |

Only "well tested" may be called "supported", always with the words "on these prompts".

### 7. Large graphs

- Three levels to open: **route → group → feature**. Every level shows how much it leaves out.
- Notes on a graph exist already. New: notes on a route or group.
- A short summary of a circuit is written by the app from its data. Claude may add text under the rules of ADR-011.

### 8. Features that write to several layers

Last step, with a condition. On 10 prompts with Gemma 2 2B we compare the published set of this kind with the present one. **We go on only if the replacement score is at least 10 points higher.** Otherwise they stay refused.

## Order of building

1. The "enough" test and its comparison sets. First a trial: switching off thousands of features at once must fit in memory.
2. Interactions and "can replace each other".
3. Shares of attention heads, and the test on one head.
4. Opening graphs in steps.
5. "Well tested" as a level, in reports and in the investigation.
6. The comparison for features that write to several layers (rented GPU, asks first).

**Check before calling it done:** the 18 circuits from the last two sets of questions are tested again with the new rules. The number that becomes "well tested" is reported, whatever it is. **It may be zero.**
Random sets of features must not become "well tested" in more than 1 of 20 tries.

## Results of the tests (2026-12-30)

On Qwen3 0.6B, with 18 circuits from earlier investigations (`experiments/well_tested.py`, numbers in `experiments/results/well_tested.json`):

| Question | Result |
|---|---|
| Needed: switching the circuit off lowers the answer, more than 10 random sets, also at half strength | 10 of 18 |
| Enough: it keeps at least half of the answer when everything else is off | **0 of 18** |
| Well tested | **0 of 18** |
| Random sets of the same size that are called "well tested" | 0 of 20. **Limit kept** (at most 1) |
| How many of the highest-ranked features bring back at least half | 200: in 0 of 18. 500: in 11. 1,000: in all 18 |

**What this means:** the limit against luck holds, but only because nothing passes. The circuits the app shows (up to 20 features) are parts that an answer needs, never the whole
of it. The rules stay as they are. Making them easier so that something passes would say less, not more.

**Features that write to several layers (decision 8):** on Gemma 2 2B and 10 prompts, the published cross-layer set reaches a replacement score of 69.5% on average, and the app's per-layer
set 69.6% (`experiments/cross_layer.py`). The limit was 10 points more. So such sets **stay refused**. They do reach the same score with about a third of the active features, which would make graphs
smaller. That was not what we asked, so it does not change the decision.

## Reasoning

- **"Needed" alone is weak.** Switching off something that breaks the model also passes it. "Enough" catches that.
- **The data says where to look.** Attention changed results more often than interactions did, so heads get real work and interactions get a simple test.
- **A high limit for "well tested"** is right because our own results rarely held on other prompts.

## Decided by Jack (2026-12-29: all as proposed)

1. **"Well tested" as proposed.** It is strict, and perhaps no present circuit reaches it. The alternative is to leave out the other prompts, which makes it easier and says less.
2. **Attention heads now.** Proposed: yes, how much each carries, but not why. Alternative: leave attention for later.
3. **Features that write to several layers only with a 10-point gain.** Alternative: leave them out completely.

## Consequences

- A fully tested circuit needs several times more GPU jobs than today. The limits of an investigation must allow for that.
- ADR-004 and ADR-010 get an amendment for heads and for "well tested".
- Old circuits keep their verdicts.

## Revisit If

- Almost no circuit keeps half of the answer alone. Then features miss too much, and better feature sets (ADR-015) matter more than better circuits.
- More than a quarter of tested pairs show an interaction.
- A tested method for *why* a head looks at a word becomes available in circuit-tracer.

## References

- PRD section(s): Phase 3.3
- ADR-003 (graphs), ADR-004 and ADR-010 (evidence), ADR-008 (circuits), ADR-017 (comparing models)
- Measurements: the saved tests in `data/level2-check/new2` and `new3`
