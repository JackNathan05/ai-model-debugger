# ADR-007: Feature Interpretation Strategy

**Status:** Draft (the measurements under "Pending evidence" have not been run)
**Date:** 2026-12-24
**Decision gate:** DG 2.1 (Feature Interpretation Strategy)
**Owner:** Jack

---

## Problem

PRD Decision Gate 2.1 asks:

1. Which LLM will generate feature descriptions?
2. Will descriptions use a single feature's examples or relationships with surrounding features?
3. How will confidence be calculated?
4. How will feature descriptions be versioned?
5. Will users be able to correct labels?
6. How will contradictory interpretations be handled?

Required outcome: a standard process with evidence tracking and human review.

## Context

**What exists:** Claude writes a label, an explanation and a low/medium/high confidence from a
feature's 10 strongest corpus texts. Seven labels are saved. Each records its model, prompt
version, date and the examples used.

**What is missing:**
- **Nothing checks a description.** The confidence is Claude's own opinion.
- **Only the strongest texts are stored.** A description that fits the top 10 can be wrong for the
  weaker firings, or too loose to rule anything out.

**Measured on the Qwen3 0.6B dictionary (2026-12-24, 189,000 corpus tokens):**

| Fact | Number | Consequence |
|---|---|---|
| Features that fired at least once | 3.2 million | They can't all be described. Describe on request |
| Fired fewer than 5 times | 44% | Too little evidence to describe. Flagged "rare" |
| Fire on over 1% of tokens | 0.04% (1,284) | Likely to mean several things. Flagged "broad" |

The Jordan → basketball feature that contradicted its graph in the Level 1 validation
(L23:90418) is one of the "broad" ones.

## Options Considered

### Q3: Confidence

#### Option A: Keep Claude's own rating
- **Advantages:** Free, already there.
- **Disadvantages:** Never checked against anything.

#### Option B: Test the description on unseen texts (recommended)
Give a separate Claude call only the description and 20 texts, some where the feature fires and
some where it doesn't, and score how well it tells them apart.
- **Advantages:** A measured number. The texts it gets wrong are the inconsistent examples the
  PRD asks for.
- **Disadvantages:** One more Claude call per feature, and a corpus pass on the GPU to find the
  texts. It measures whether the description predicts firing, not whether the feature
  *causes* anything.

#### Option C: Have Claude simulate the exact activation on every token
- **Disadvantages:** Many more output tokens, for detail we don't need yet.

### Natural-language search

#### Option A: Keep text matching
- **Disadvantages:** "Geographic locations" doesn't find "major city names".

#### Option B: A small embedding model on this PC (recommended)
- **Advantages:** Searches stay on the machine and cost nothing.
- **Disadvantages:** One more download. Only finds features that already have a description.

#### Option C: Send each search to Claude with the list of labels
- **Disadvantages:** Slow, uses the plan on every search, and grows with the number of labels.

## Decision (proposed)

1. **LLM:** Claude Opus 5.5 at low effort, as now. The model that answered is saved with each label.
2. **Evidence per feature:** its own examples, in four groups: strong firings, weak firings, random
   silent tokens, and tokens with the same text where it stays silent. Related features are shown
   to the user but not given to Claude, so a wrong neighbouring label can't spread.
   - "Suppressing examples" don't apply: these features are never negative.
3. **Confidence is measured** by the unseen-text test (Option B). Texts used to write the
   description are never used to test it. Claude's own rating is kept, as "Claude's guess".
4. **Status**, worked out from the test:

   | Status | Meaning |
   |---|---|
   | Untested | No test has been run |
   | Supported | It predicts both strong and weak firings, and rejects silent tokens |
   | Partly supported | It works for some groups only, e.g. strong firings but not weak ones. May mean several things |
   | Not supported | Little better than guessing. Shown as "could not be interpreted reliably" |

   The cut-offs are set from the pending measurement, not guessed here.
5. **Versions:** append-only, as now. A new description, a test result or a correction each adds a
   record. Nothing is overwritten.
6. **Users can confirm, correct or reject a label.** Their version is shown first and marked as
   written by a person. It can be tested the same way. Claude's version stays in the history.
7. **Contradictions stay visible.** If two descriptions of a feature disagree, both are shown with
   their scores. The app never merges them or silently picks one.
8. **Search:** a local embedding model over labels and explanations (Option B). Each hit shows its
   status and examples.
9. **No label is treated as fact.** Even "supported" means "predicts firing on this corpus".

## Pending evidence

Both scripts are written and have not been run:

1. `experiments/feature_profile_spike.py`: how long it takes to find every firing of chosen
   features in the corpus. It decides whether this can be an on-request job.
2. `experiments/label_check_spike.py`: whether the test separates right from wrong descriptions.
   It tests each saved label, then repeats with another feature's label as a control. If the
   wrong labels score as well as the right ones, the test is useless and Q3 must be reopened.

## Consequences

- A new worker job collects a feature's firings, on the same queue as other GPU jobs.
- Each tested feature costs two Claude calls instead of one.
- The feature panel gains the test result, the texts the description got wrong, and the
  confirm / correct / reject buttons.
- Only public corpus text goes to Anthropic, as before (PRD §10.6).

## Revisit If

- The control in the pending measurement scores close to the real labels.
- Gemma runs: Neuronpedia already has labels for Gemma Scope, which would be a useful comparison.
- Phase 2.2 shows that a feature's neighbours in the graph are needed to describe it.

## References

- **PRD sections:** Phase 2.1, §10.5, §10.6.
- **Related ADRs:** ADR-002 (features, label provenance), ADR-006 (what Phase 2.1 must fix).
