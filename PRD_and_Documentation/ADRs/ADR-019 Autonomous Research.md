# ADR-019: Autonomous Research

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.6 (Autonomous Research Boundaries)
**Owner:** Jack
**Needs first:** ADR-014 and ADR-016. ADR-017 for questions about several models

---

## In short

- An investigation starts with **at least two competing explanations**, plus "none of these".
- A test counts only if the explanations expect **different** results. That is written down before the test runs.
- The app decides by fixed rules which explanation is favoured. Claude never decides that.
- We measure the agent on **models with a planted answer**, where we know what is true. Claude is used for choosing only if it does better than the app's own ranking there.
- What it may do without asking stays almost as it is today.

## Problem

PRD Decision Gate 3.6 asks:

1. Which investigations can run without user approval?
2. Which experiments require human review?
3. How will the agent decide when it has sufficient evidence?
4. How will it avoid reinforcing its own incorrect hypotheses?
5. How will conflicting experimental results be resolved?
6. How will research conclusions be independently verified?

Required outcome: an autonomy framework that allows complex investigations while preserving scientific reliability and user control.

## Context

**What today's agent does well and badly**

| Observation | Source |
|---|---|
| 13 of the last 16 new questions ended with a finding on their own prompt, none of the 8 that must not be answered did | ADR-013 |
| 1 of 8 findings held on other prompts | ADR-013 |
| 50 of 172 tests were supported | The same runs |
| Claude chose no better than the app's ranking: 2 against 3 of 6 answered | ADR-011 |
| It tests one idea at a time: "is this feature needed?" It never asks "is it this **or** that?" | The code |

- So the weak point is not the number of tests. It is that a finding says little about *why*, and rarely holds elsewhere.
- **Judging such agents is hard.** A 2026 study warns that agreement with published explanations can hide weaknesses, and that an agent may simply remember published answers
  ([Haklay and others](https://arxiv.org/abs/2603.20101)). Dallas → Austin is such a published answer. Another study finds that agents often form good ideas and fail when checking them
  ([Khan and others](https://arxiv.org/abs/2606.24026)).
- **Models with a planted answer exist.** [Pando](https://github.com/AR-FORUM/Pando) (MIT licence) offers over 1,000 small models that were trained to follow a hidden rule, for example "say yes if the car is cheap and new".
  The answer is one word, yes or no, which fits our app. The training command in its README uses the chat version of Gemma 2 2B, so this needs a rented GPU. Our feature set was made for the version without chat, so it may fit worse.
- **A warning from the same study** ([paper](https://arxiv.org/abs/2604.11061)): on these models, circuit tracing and sparse features gave **no reliable benefit** for guessing what the model will decide. Simpler gradient methods helped a little.
  Their question is not ours: they predict decisions, we test causes by switching features off. But it could mean that our features do not see such a rule at all.

## Options Considered

### Option A: give Claude free choice, with tools and code
- **Advantages:** could find things nobody planned for.
- **Disadvantages:** no fixed prediction, hard to repeat, and it can talk itself into an answer. The saved comparison gives no reason to trust it more.

### Option B: competing explanations inside fixed rules (recommended)
- **Advantages:** attacks the weak point directly. Every step can still be checked and repeated.
- **Disadvantages:** limited to kinds of explanations that the app knows.

### Option C: more tests of the present kind
- **Disadvantages:** more tests mean more lucky hits, not better reasons.

## Decision

### 1. What may run without asking

| Without asking, inside an approved setup | Always asks |
|---|---|
| All tests of known kinds, with locked predictions, on approved prompts and approved models | New prompts, unless you gave a list at the start |
| Reading earlier results | Another model |
| Repeats and checks | Raising a limit |
| | Renting a GPU, training features, sending anything to Claude for the first time |

**Never:** changing a limit, prediction or verdict, deleting, using the web, running code that it wrote itself. The lists in ADR-011 stay valid.

### 2. Competing explanations

- The app has a fixed set of kinds: "the answer depends on this feature", "on this route", "on this word directly", "on attention from here to there", "on general habit" (the model says it whatever the prompt).
- At least two are chosen before the first test, plus **"none of these"**. "General habit" is always tested, because it is cheap and often forgotten.
- Claude may put them into words and suggest which ones to choose. You see and approve them in the setup.

### 3. Choosing tests

- For each test, the app writes down what every explanation expects.
- **A test on which all agree is not offered.** Of the others, the one that separates them best comes first.
- The present ranking is used for the rest, and as a fallback.

### 4. When the evidence is enough

An explanation is **favoured** only if all of this holds:
- it made at least **two correct predictions of different kinds**
- in at least one of them, another explanation expected something else and was wrong
- none of its own predictions clearly failed
- it held on at least 4 of 5 other prompts

If only the last point is missing: "favoured on this prompt". _Changed 2026-12-30: not for "general habit". It claims to hold on every prompt of the kind, so failing on others makes it wrong. Also not: "all features at this word are off and nothing falls" is no longer a failed prediction for that word, only an open one, because the features may not show what the model does there._ Anything else ends as "not decided", with what is missing. The agent stops when no test on the list could still change this, or at a limit.

### 5. Not believing itself

- Predictions of **all** explanations are locked before a test.
- Failed predictions are shown first in the report.
- **Earlier investigations are shown as "seen before" and never count as evidence.** Otherwise one early mistake would support all later ones.
- A second reader checks the report against the raw results, without seeing the reasons that were written along the way. This is Claude if you allow it, and otherwise the automatic checks only.

### 6. Conflicting results

- The same test is not repeated until it passes.
- One tie-breaking test may be run, and it is chosen before its result is known. If the conflict stays, the report says **"the results contradict each other"** and shows both sides.

### 7. Checking a conclusion independently

| Check | When |
|---|---|
| Other prompts | Always, for the highest conclusion |
| Replay without Claude | A button, exists |
| Another feature set for the same model (ADR-015) | If one exists. A conclusion that holds in both is marked |
| Another GPU | Through a project file, exists |

### 8. The other wishes of the PRD

| Wish | Proposal |
|---|---|
| Memory | The app lists earlier work on the same model, prompt or feature |
| Literature | You can attach links and notes to a project. The agent does not search the web and cites only what you attached |
| Several tests at the same time | Only with more than one GPU. Not now |
| Several models | One investigation may name up to three approved models, compared by ADR-017 |
| Limits | 3 explanations, 20 tests, 3 hours of GPU time. First guesses. You can change them in the setup |

## Order of building

1. Explanations, their predictions, and the choice of tests by separation. Without Claude.
2. The rules for "favoured", "not decided" and "contradict each other", and the new report.
3. The list of earlier work, links in a project.
4. **The test with planted answers**, fixed now: 20 models with a rule, and 10 questions that have no true answer among the explanations offered.

| Question | Limit |
|---|---|
| How often is a wrong explanation favoured? | At most 1 of 20 |
| How often is one favoured when none is true? | 0 of 10 |
| How often is the right one favoured? | No limit. Reported |
| Does Claude choose better than the ranking? | Claude becomes the default only if it is right in at least 3 more of the 20, with no more mistakes |

5. Questions about several models.

A trial with 2 of the planted models comes first, because of the warning above. If our features do not see the rule, that is reported as a limit of the app, and we make our own planted changes as in ADR-018. I tell you before going on.

## Results of the test with planted answers (2026-12-30)

20 published copies of Gemma 2 2B (instruction-tuned) that were trained to say yes or no to a car by a hidden rule, such as "yes unless the color is Black". Each time the app got three explanations to choose from: once with the true one
among them, once without. It was never told which (`experiments/planted.py`, numbers in `experiments/results/planted.json`). Our copies give the authors' own numbers within 0.00003.

| Question | Result | |
|---|---|---|
| A wrong explanation is favoured | 0 of 20 | **Passed** (at most 1) |
| One is favoured when none is true | 0 of 10, and 0 of 20 when all are counted | **Passed** (0 of 10) |
| The right one is favoured | 2 of 20, 1 of them also on other prompts | Reported |
| Replacing the word named by the rule changes the answer | 20 of 20 | Reported |
| Switching off the app's features at that word changes the answer | 3 of 20 | Reported |
| Does Claude choose better than the ranking? | **Not tested.** It would send prompts to Claude outside an investigation, which needs an OK of its own. The ranking stays the default | |

**What this means:** the app does not fool itself here, but it seldom decides. The warning before the trial was right: the features come from the model before it was trained on the rule, and they mostly do not
show it. The app now says so: "these features do not show how the model uses it".

**Changed during the trial, after the first 2 of the 20:** (1) the start marker was missing on chat texts, so the first run tested a different model and does not count. (2) Features that show nothing no longer
speak against a word, and are no evidence for another one. Before, the app had said "None of these" about a true explanation. The other 18 models were first seen under the final rules.

**Not done:** our own planted changes, which this ADR names as the way on if the features do not see the rule. They would show how often the app decides when the features do see it.

## Reasoning

- **"Is it this or that?" is a better question than "is it this?"** A test that every explanation passes teaches nothing.
- **Planted answers** are the only way to count wrong conclusions. On real models nobody knows the truth.
- **No more freedom than the evidence allows.** The agent did not earn more in the last comparison. If it does better on the planted models, there is a reason to widen its limits.

## Decided by Jack (2026-12-29: all as proposed)

1. **What may run without asking**, as in section 1. Alternative: also new prompts, if Claude writes them. I advise against it: the choice of prompts can decide the result.
2. **Claude must prove itself first.** Alternative: Claude as the default now, because it is better at putting explanations into words.
3. **Never using the web.** Alternative: let it search for papers. That sends your question out and brings in text we cannot check.

## Consequences

- Investigations take longer and use more tests. More of them will end as "not decided", which is more honest than today's "found on this prompt".
- The present kind of investigation stays, as the quick one.
- The planted test needs one or two rented sessions, which ask first.
- Claude's cost stays under a limit that you see in the setup.

## Revisit If

- The right explanation is favoured in fewer than 5 of 20 planted models. Then the kinds of explanations are wrong.
- "None of these" is right most of the time.
- The planted models confirm that circuit tracing does not help. Then the goal of the whole app needs a talk, not only this phase.
- More than one GPU becomes available.

## References

- PRD section(s): Phase 3.6, Risk 6
- ADR-010 (evidence), ADR-011 (agent), ADR-013 (results), ADR-016, ADR-017
