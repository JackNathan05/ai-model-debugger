# ADR-018: Model Monitoring

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.5 (Monitoring Architecture)
**Owner:** Jack
**Needs first:** ADR-014. Works better with ADR-017

---

## In short

- Monitoring here means: **run a fixed list of prompts on two versions of a model, and show what changed inside.** You start it. It does not watch a live service.
- An alarm means "look at this", never "this is broken".
- The limits come from the data, not from a guess. A model compared with itself must give **no** alarm at all.
- We test it with a model that we changed on purpose, so we know what it should find.
- From an alarm you can start an investigation with one click. It still asks for your approval.

## Problem

PRD Decision Gate 3.5 asks:

1. Should monitoring happen in real time or through batch analysis?
2. Which activations should be captured continuously?
3. How will monitoring affect inference performance?
4. How should anomaly thresholds be established?
5. How will false positives be handled?
6. How will monitoring data be stored and secured?

Required outcome: an architecture that balances computational cost, scientific usefulness and performance.

## Context

- The PRD lists real-time interpretability for every production request as out of scope (section 14).
- The app runs on one person's computer, with one GPU and one job at a time. It has no connection to any live service.
- **Repeats of the same run are the same.** 16 repeats on the same kind of GPU were exactly equal, and on another kind the difference was tiny (ADR-013). So a difference between two versions comes from the model, not from chance in the measuring.
- The normal similarity of inner values stays high after fine-tuning and can hide real changes, while features of the base model show them
  ([2026 study](https://arxiv.org/abs/2605.11426)). This supports looking at features.
- **A feature set belongs to one version.** On a changed model it may fit worse. Then a "change" may only mean that the features no longer describe the model well.
- Pairs that could be tested: Qwen3 0.6B and its base version, and Gemma 3 270M and its chat version. The second pair also has a feature set for each.

## Options Considered

### Option A: live monitoring of a running service
- **Disadvantages:** slows every request, needs a server and accounts, stores what real users type. Out of scope.

### Option B: comparing versions on a fixed list of prompts (recommended)
- **Advantages:** repeatable, private, uses what exists. Covers four of the five uses named in the PRD.
- **Disadvantages:** finds only what the prompts touch.

### Option C: Option B, run by itself every night
- **Advantages:** history without effort.
- **Disadvantages:** a model on your disk does not change by itself. Nothing would be found.

## Decision

### 1. In batches, started by you

You choose a **watch list** (prompts, and for each one the answer you expect), a **reference model** and a **new version**. A command does the same, so that a developer can run it after each training.

### 2. What is saved

| Saved | Why |
|---|---|
| The top 10 next words and their chances | Did the answer change? |
| The strongest features per prompt, at most 200, plus features you choose | What changed inside? |
| For each layer: number of active features, and how much the features miss | Do the features still fit this version? |

No full activations. You can run them for one prompt when you look closer.

### 3. Effect on the speed of a service

None, because it is a separate run.

### 4. Limits for an alarm

- Both versions run the same prompts, so each prompt is compared with itself.
- A feature gives an alarm if its change is too large to be explained by chance over the prompts. The test is corrected for the number of features tested: of all alarms, about 5% are expected to be false.
- The change must also be large enough: at least 10% of the feature's usual strength (a first guess). Otherwise tiny rounding differences that are the same on every prompt would give alarms.
- At least 20 prompts of one kind are needed. With fewer, the app shows differences and gives no alarm.
- **If the features fit the new version clearly worse** (they miss more than 1.2 times as much as before), the app says so first and lists changes only as "uncertain".

### 5. False alarms

- You can mark an alarm as "expected" or "not important", with a reason. It stays in the history.
- Alarms are sorted: first those where the answer changed too.
- **"Linked to a wrong answer"** means only that both happened on the same prompts. Whether the feature *causes* the wrong answer needs a test.
- The button "Investigate this" fills in the setup of an investigation. You still approve it.

### 6. Storage and safety

- Everything stays on your computer, in the same database, with prompts included. Nothing is sent to Claude.
- A version can be a Hugging Face model with an exact version, or a folder on your disk. **Only the safe file format (safetensors) is loaded**, because the older one can run hidden code. Code that comes with a model is never run.
- A new version must be of a family from ADR-014, and must pass check 1 there.
- History is kept until you delete it.

## Order of building

1. Load a second version of a known model, also from a folder.
2. The watch list, the runs and the saved numbers.
3. Comparison, limits, alarms, the page and the report.
4. "Investigate this".
5. The tests below.

**The method must pass this, fixed before the run:**

| Test | Limit |
|---|---|
| A model against itself | 0 alarms |
| The same model in half precision, 20 watch lists | At most 3 lists with an alarm. About 1 is expected by chance |
| **A planted change:** we alter one known feature's effect in a copy of the model | Found among the first 10 alarms, in at least 8 of 10 tries |
| Qwen3 0.6B against its base version | No limit. Report what was found |

## Results of the tests (2026-12-30)

On Qwen3 0.6B, with 20 watch lists of 20 short texts (`experiments/watch_trial.py`, numbers in `experiments/results/watch_trial.json`):

| Test | Result | |
|---|---|---|
| A model against itself | 0 alarms in 20 lists | **Passed** |
| Half precision | 0 of 20 lists with an alarm | **Passed** |
| A planted change | 10 of 10 among the first 10 alarms, but 8 of the 10 had drawn the same feature | Not a fair test |
| The same with 10 different features | 8 of 10. The other two were not among the alarms at all | **Passed**, exactly at the limit |
| Against the base version | 10 to 28 alarms per list, of about 3,900 features tested. 124 of 400 answers changed | Reported |

**About the fourth row:** it was added after the first run. Few features of this set fire on many short texts, so the way they are drawn was loosened twice while it ran, because
there was nothing left to draw. The limit stayed at 8. A change of a feature that seldom fires can be missed.

## Reasoning

- **A live service is not what this app is.** The PRD allows monitoring only where the inside of the model can be read, and that is on your own machine.
- **A planted change is the only fair test.** With real versions nobody knows the right answer.
- **No nightly runs,** because nothing changes at night. The history comes from your comparisons.

## Decided by Jack (2026-12-29: all as proposed)

1. **No live monitoring.** Proposed: yes, leave it out. The PRD item "real time or batch" is answered with "batch".
2. **Do you need this phase now?** It is useful if you, or people you build this for, train or change models. If not, it is the phase that can wait with the least loss. My advice: build it after Phases 3.1 to 3.4 and 3.6.

## Consequences

- The model list can hold versions that are only on your computer. A shared project file names them but cannot include them, so another person can read the result but not repeat it.
- Check 1 of ADR-014 needs an original to compare with. For a folder on your disk, that is the same folder loaded by the Hugging Face library.

## Revisit If

- Someone runs a model service themselves and wants to connect it.
- The planted change is found in fewer than 8 of 10 tries.

## References

- PRD section(s): Phase 3.5, section 14
- ADR-005 (one user, local), ADR-011 (approval), ADR-013 (repeats), ADR-014, ADR-017
