# ADR-009: Experiment Generation and Approval

**Status:** Accepted (Jack, 2026-12-26)
**Date:** 2026-12-26
**Decision gate:** DG 2.3 (AI Research Assistant Autonomy)
**Owner:** Jack

---

## Problem

PRD Decision Gate 2.3 asks:

1. Should the AI only recommend experiments, or also run them?
2. Which experiments need explicit approval?
3. How is experiment complexity limited?
4. How are invalid or redundant experiments prevented?
5. Predefined templates or plans written by an LLM?
6. How is an interesting hypothesis told apart from a well-supported one?

Required outcome: an autonomy model, an approval process and an experiment format. The PRD already
requires approval before any experiment that changes model activity in the first version.

## Context

**What exists:** saved graphs, circuits, and an intervention job with four operations, both attention
modes, 10 matched controls and evidence levels 0 to 3 (ADR-004, ADR-008). An experiment has one free-text
hypothesis and one expected result, both typed by the user and editable at any time.

**What is missing:** nothing suggests what to test. Nothing fixes the expected result before
a run. One experiment cannot hold several hypotheses.

**The main risk** is PRD Risk 6: the system proposes an idea, tests it in a way that favours it, and reads
the result as confirmation.

## Evidence (2026-12-26, Qwen3 0.6B)

From `experiments/hypothesis_spike.py`, on saved graphs and saved results only. No model was run.

**The 20 features with the most throughput, in each of four graphs:**

| Output | Have the 10 close controls level 2 needs | Act mostly directly on the output | Pairs where A supplies at least 5% of B's input |
|---|---|---|---|
| " yen" | 18 of 20 | 14 | 14 |
| " Spanish" | 17 of 20 | 14 | 14 |
| " basketball" | 17 of 20 | 14 | 11 |
| " Paris" | 10 of 20 | 9 | 14 |

**Every single feature switched off so far, by its latest saved test:**

| Feature | Output | Change in probability | Controls beaten | Level |
|---|---|---|---|---|
| L21:70583 | " Spanish" | -17 points | 10 of 10 | 2 |
| L24:16259 | " Paris" | -18 points | 5 of 5 | 1 |
| L17:109547 | " yen" | -10 points | 9 of 10 | 1 |
| L24:137304 | " yen" | -10 points | 9 of 10 | 1 |
| L23:90418 | " basketball" | +1 point, against the graph | 6 of 8 | 1 |
| L16:139039 | " yen" | -1 point | 8 of 10 | 0 |

1. **Most single-feature ideas will not reach level 2.** One of six did, while all four whole circuits did
   (ADR-008). These six were hand-picked, so the true rate for proposed ones is unknown.
2. **Some tests cannot succeed, and we can know that first.** 18 of the 80 features have too few close
   controls for level 2. The saved graph shows this without a run.
3. **A graph offers far more ideas than anyone can test.** Each has 1,039 to 2,277 pairs where one feature supplies
   at least 5% of another's input. Ranking and a hard limit are needed.
4. **"A contributes to B" can be seen but not yet tested properly.** Of the 30 features the graph says
   these six feed most, 28 were in the recorded list of changes, all moving in the predicted direction. But
   the controls do not record what happened to B, so we cannot say whether A is special.
5. **Testing many ideas produces false passes.** If a feature were no different from its 10 controls, it
   would still beat all 10 about 1 time in 11. Level 2 also needs a minimum effect and the
   right direction, so the real rate is lower, but it grows with every idea tested.
6. **Cost:** saved single-feature tests took 28 to 82 seconds. Whole circuits took 2 to 5 minutes.

## Options Considered

### Q1 and Q2: Autonomy

#### Option A: Suggest only, and the user sets up each test by hand
- **Advantages:** Safest.
- **Disadvantages:** Retyping a plan invites mistakes, and the result is not tied to the prediction.

#### Option B: Suggest, then run each one the user approves (recommended)
- **Advantages:** Meets the PRD. What runs is exactly what was approved.
- **Disadvantages:** One click per experiment.

#### Option C: Run everything automatically
- **Disadvantages:** Against the PRD for this version. It also needs stopping a running job, limits and a queue that
  survives a restart, which ADR-006 requires before Phase 2.5.

### Q5: Who writes the plan

#### Option A: Templates filled in from the graph (recommended)
- **Advantages:** Repeatable, free, works offline, and cannot invent a feature. Each prediction comes from a
  written rule. Nothing the user typed leaves the PC.
- **Disadvantages:** Only finds the kinds of idea we wrote down. The wording is plain.

#### Option B: Claude writes the plan
- **Advantages:** Can combine labels and context into new ideas.
- **Disadvantages:** Can propose tests that make no sense, and different ones each time. It would send the user's
  prompt to Anthropic. Until now only public corpus text is sent (ADR-007).

#### Option C: Templates make the candidates, and Claude picks and explains them
- **Advantages:** Claude cannot invent a test, only choose one.
- **Disadvantages:** Also sends the prompt. Feature labels are often wrong or unchecked, and a fluent explanation makes
  a weak idea look strong. There is nothing yet to show that Claude picks better than the graph's ranking.

## Decision

1. **Autonomy:** the app suggests, and the user approves (Option B). Suggesting reads saved graphs only and changes
   nothing.
2. **Approval:** every experiment that changes model activity needs its own approval. There is no "approve all".
   (ADR-011, 2026-12-27: inside an investigation, up to 4 tests can be approved together, or all tests within its limits in advance.)
   Building a new graph, which some comparisons need, also needs a click because it takes minutes of GPU time.
3. **Templates** (Option A). Each hypothesis type has a fixed test, prediction and rival explanation:

   | Hypothesis | Test | Predicted if true | Rival explanation | Ready today? |
   |---|---|---|---|---|
   | B is needed for output C on this prompt | Switch B off | C falls by 5 points or more, and by more than with all 10 controls | Any edit this strong would do it | Yes |
   | This circuit is needed for C | Switch the circuit off (ADR-008) | Same, against 10 random sets | Same | Yes |
   | A contributes to B | Switch A off and watch B | B moves the way the graph says, by more than with the controls | B reacts to any change at that layer | Needs B recorded in control runs |
   | A acts directly, not through other features | Switch A off twice: normally, and with the features it feeds held at their normal values | The effect stays when they are held | The effect travels through features the graph missed | Needs a check that holding values works with attention free |
   | Two prompts reach the same answer by different routes | Switch off prompt 1's circuit features in both prompts, wherever they are active | Prompt 1 falls much more than prompt 2 | The features have the same role at other words | Yes, as two linked tests |
   | B contributes to an unexpected output | The user picks the output. Switch off its strongest supporter | That output falls | As in the first row | Yes |

4. **Other experiment types in the PRD:**
   - **Amplification:** 2 times the normal value, never above the feature's highest value on real text. Only on request:
     in our one saved test, 3 times the value was out of range and had no measurable effect.
   - **Replacement and activation patching:** the existing Patch operation, from another prompt or word.
   - **Word position:** the same feature switched off at each word where it fires, as separate tests.
   - **Sufficiency:** patch a circuit into a prompt where it is silent. Offered as exploratory only. A silent
     feature has no matched controls, so it cannot reach level 2 today.
5. **The prediction is locked at approval.** The app saves the hypothesis, settings, prediction, rival explanation and
   time before the job starts. Changing any of them afterwards makes a new experiment. The old one stays.
6. **Limits:** at most 10 suggestions at a time, at most 2 for the same feature, at most 20 features in one test
   and at most 2 prompts. Each shows an estimated time. Approved experiments run one at a time.
7. **Checks before anything is shown:**
   - The feature is active at that word, and the graph explains that output.
   - The number of close controls. With fewer than 10, the suggestion says "cannot reach level 2" and ranks lower.
   - Values are inside the feature's normal range.
   - No repeats. If the same test has already been run, the app shows that result instead.
   - Features that fire on over 1% of text are marked "broad", because their effect is often general.
8. **Interesting is not the same as supported.** Two separate fields that are never combined:
   - **Why suggested:** its share of influence in the graph. An estimate, used only for ordering.
   - **Evidence:** "untested" until it runs, then the ADR-004 level. A high rank never raises it.
9. **Failures stay visible.** The list shows how many of the approved experiments from this graph reached level 2, for
   example "1 of 8", and says that some passes are expected by chance. Failed ones cannot be hidden from the
   report.
10. **No automatic verdict yet.** After a run the app shows the prediction next to the result and whether each part was
    met. Labels such as "supported" and "not supported" are defined in Phase 2.4, after the Gemma run (ADR-006).

### Experiment format

```text
id, experiment_id, graph_job_id, template, template_version
hypothesis            one sentence, always "on this prompt"
features[]            layer, word, feature, and its label with the label's own status
test                  the exact intervention settings, measured token, controls and seed
watch[]               features whose change is measured, if any
prediction            direction, minimum size, "beats all controls"
if_not                what it would mean if the prediction fails
rival                 the other explanation, and whether this test can rule it out
why_suggested         influence share and rank in the graph
checks                close controls available, broad, in range, estimated seconds
status                suggested, approved, running, done, failed, dismissed
approved_at, job_ids[]
```

It gets its own table in SQLite, linked to the experiment. The existing free-text hypothesis stays as it is.

## Reasoning

- **Templates first:** they meet every acceptance criterion in Phase 2.3. The hard part is honest predictions and
  proper controls, not wording. Claude can be added later, and compared with the template ranking on real results.
- **Locking the prediction** is the simplest protection against Risk 6. The rival explanation makes the user look at the other
  reading before the result is known.
- **Showing the pass rate** matters because the app makes it easy to test many ideas and remember only the ones that worked.

## Consequences

- New: a suggestions panel, an experiments table, and a section in the report.
- The intervention job gains a list of features to watch, recorded in control runs too. Those runs become slower.
  How much has not been measured.
- Many suggestions will fail. That is expected, and the interface has to say so before the user starts.
- Thresholds stay provisional, as in ADR-004.

**Suggested build order:** format and storage; the four templates that work today; review and approval; then
"A contributes to B" and "direct or not", each after a check on the real model.

## Implementation Notes (2026-12-26)

Choices made while building, inside the decision above:

- **Eight per search:** one search adds at most 8 suggestions, so there is room for variants within the limit of 10 waiting.
- **One first test per feature:** "needed" and "direct or not" both start by switching the same feature off, so a feature
  gets only one of them per search.
- **The tally shows two numbers:** how often every part of the prediction came true, and how often evidence level 2 was
  reached. Level 2 is about the output, so "A contributes to B" is left out of the second number.
- **"A contributes to B"** predicts that B falls by at least 10% of its normal value and moves more than with any
  control. The 10% is provisional.
- **Tests you had already run by hand** are listed with their result, but do not count in the tally: no prediction
  was locked before them.
- **Checked on the real model:** Qwen3 0.6B, "The capital of France is", one test each.
  - *A contributes to B* came true. Switching off L21:24464 lowered L23:123952 by 52%. The largest of 10 controls moved it 6%.
    The output reached only level 1. It took 63 seconds, including loading the model.
  - *Direct or not* did not come true. Switching off L17:65679 raised " Paris" by 1.4 points instead of lowering it, so there
    was no effect to split. It took 52 seconds.
  - Holding the 19 later features while changing nothing else left the output exactly the same.
  - Watching and holding features also match an independent calculation on a small random model.
- **Not built:** suggested tests of sufficiency, activation patching and feature replacement. Patch and Set value
  are still available by hand in the Intervention laboratory.

## Revisit If

- Level 2 is reached so rarely that single-feature suggestions waste the user's time. Then lead with circuits.
- Users keep writing hypotheses that the templates do not cover. Then try Option C.
- Phase 2.4 sets stricter evidence rules, for example for testing many ideas at once.

## References

- **PRD sections:** Phase 2.3, Phase 2.4, Risk 6, §10.6.
- **Related ADRs:** ADR-004 (evidence levels), ADR-006 (gates), ADR-007 (labels, what is sent to Claude), ADR-008 (circuits).
