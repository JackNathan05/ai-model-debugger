# ADR-014: Model Abstraction

**Status:** Accepted (Jack, 2026-12-29), with all three proposed choices. Nothing is built yet
**Date:** 2026-12-29
**Decision gate:** DG 3.1 (Universal Model Interface)
**Owner:** Jack

---

## In short

- Everything the app must know about a kind of model goes into **one description per model family**. Today it is spread over at least eight places in the code.
- **A model counts as supported only after it passes a fixed check** against the original model. Loading without an error is not enough: today Gemma 3 would load, and give wrong results.
- First new models: **Gemma 3 270M, then Gemma 3 1B**. By the app's estimate both fit your PC. Then Llama 3.2 1B on a rented GPU.
- Not in this phase: images and sound, models that are not transformers, a second way of running models, and cross-layer features.
- Jack accepted the three proposed choices. See "Decided by Jack".

## Problem

PRD Decision Gate 3.1 asks:

1. Which internal components can be standardized?
2. Which components need architecture-specific implementations?
3. How will non-transformer architectures be supported?
4. Should the platform support multimodal models?
5. Which model execution backends will be supported?
6. How will architecture-specific interpretability methods be integrated?

Required outcome: a stable abstraction layer that accommodates architectural differences without forcing all models into an inaccurate common representation.

## Context

### A model can load and still be wrong

The app runs models with circuit-tracer 0.5.5. Gemma 3 uses two kinds of attention layers, each with its own table for word positions. Version 0.5.5 gives every layer the table
of the last layer. In Gemma 3 270M that is the wrong table for 15 of 18 layers, and **there is no error or warning**
([circuit-tracer pull request 143](https://github.com/decoderesearch/circuit-tracer/pull/143)). Version 0.5.6, released on 2026-12-29, fixes it. We found this by reading its release notes, not
through a check in the app. The app has no check that could have found it.

The models used so far are not affected: Qwen3 0.6B has one kind of table, and the fix says the same for Gemma 2.

### Where the app depends on a model today

| What | Where | Problem |
|---|---|---|
| Whether a text starts with a start marker | `worker/runtime.py`, a fixed list | A new family must be added by hand, or its texts are cut up wrongly |
| Which families can be loaded with little memory | `worker/lean_load.py`, a fixed list | The same |
| What "MLP input" means | `activations.py`, one name for all | Llama's features read the value *before* normalization. The app shows the one after it |
| Which stored value belongs to a feature | `frontend/src/linking.ts` | The same: right for Qwen, wrong for Llama |
| Memory needed for the work itself | `fitcheck.py`, measured on Qwen | Too low for Gemma 2 2B: 11.4 GB estimated, 14.3 GB used |
| Limits for "supported" (5 points, KL 0.01, within 50%, 2 layers) | `intervention_routes.py`, `verdicts.py` | Set on Qwen3 0.6B. Only one example was checked on Gemma |
| Link to public feature pages | `frontend/src/features.ts`, one feature set | Others get no link |
| Default for building example texts | `dictionary/` | Always Qwen unless you say otherwise |

The parts above that (graph, circuits, plans, verdicts, investigations, reports) name no model. They work with layers, words and features, and can stay as they are.

### Models with a usable feature set (checked 2026-12-29)

The app needs a feature set with one part per layer (ADR-002). "Memory" is the app's own estimate for a graph.

| Model | Download, model + features | Memory | Your PC (6 GB GPU) | Access |
|---|---|---|---|---|
| **Gemma 3 270M** | 0.6 + 1.5 GB | 2.7 to 4.1 GB in full precision | Fits | Yes |
| **Gemma 3 1B** | 2.0 + 4.1 GB | 5.4 GB full, 3.5 GB half precision | Fits in half precision. Full is at the limit | Yes |
| Llama 3.2 1B | 2.5 + 17.3 GB | 6.5 GB full, 4.1 GB half precision | Your disk has 22 GB free, so too tight | Yes |
| Qwen3 1.7B | 4.1 + 37.6 GB | 9.3 GB full, 5.5 GB half precision | No | Open |
| Qwen3 4B | 8.1 + 60.4 GB | Not estimated | No | Open |
| Gemma 2 2B (in the app) | | 14.3 GB measured | No | Yes |

- **Llama access works now.** Earlier documents say it was not granted yet.
- Feature sets also exist for larger Gemma 3 models (4B to 27B) and Qwen3 8B and 14B. They need a larger rented GPU.
- circuit-tracer has a second way to run models, NNsight. In its table are Gemma 2 and 3, Llama, Qwen3 and GPT-OSS. The way we use now lists all of these too. The circuit-tracer README says that Gemma 3 features need NNsight, and also that NNsight is experimental, slower and uses more memory. With 0.5.6 the present way may be enough. Check 1 decides that; if Gemma 3 fails it, point 3 below is open again.
- Cross-layer feature sets exist for Gemma 2 2B, Llama 3.2 1B, Gemma 3 and Qwen3 1.7B. In them one feature writes to several layers. Our graphs, comparisons and "similar feature" rule assume one layer.

## Options Considered

### Option A: only add entries to the model list
- **Advantages:** almost no work.
- **Disadvantages:** Gemma 3 would have been added this way, with wrong results. Differences stay hidden in the code.

### Option B: one description per family, and a check each model must pass (recommended)
- **Advantages:** differences are written down in one place. A mistake in our code or in a library is found before anyone uses the model. The upper parts do not change.
- **Disadvantages:** each model needs a test run, for large ones on a rented GPU.

### Option C: a general layer for any model, with a second way of running models
- **Advantages:** could take in later models that the present library does not know.
- **Disadvantages:** every measurement would have to be built and checked twice. No model in the table above needs it, unless Gemma 3 fails the check on the present way.

## Decision

### 1. What is the same for every model

Words, layers, the value passed from layer to layer, what attention adds, what the MLP adds, the final scores, and features with a layer, a word and a strength. The app keeps these names.

### 2. What each family describes itself

One Python file with one entry per family: `qwen3`, `llama`, `gemma2`, `gemma3`.

- Start marker: yes or no, and how many first words have no features.
- Where its features read and write, in the library's words and in plain words. **The app shows the value the features really read.** If a model lacks a part, the app says "not available" and does not show something similar.
- Attention: one kind or two, and which layers have which.
- How it may be loaded, and in which precision it was checked.
- Extra memory, measured.

A family without a description is refused with a clear message before anything is downloaded. The same goes for a feature set of an unknown kind.

### 3. The check every model must pass

One command, `python -m aimd.check_model <model>`. It saves its result with the exact versions. **The limits are fixed here, before any run.**

| # | Question | Limit |
|---|---|---|
| 1 | Does the model give the same next words as the original from Hugging Face? 20 texts, full precision | The same top word at 99% of positions or more, and an average KL of at most 0.001 |
| 2 | Does a change of nothing change nothing, and is a repeated run the same? | No probability moves by more than 0.00001 |
| 3 | Does the graph agree with a real change, with everything else held fixed? 20 connections to the answer | Within 5% for at least 19 of 20 |
| 4 | How often does a random feature pass as "supported"? At least 100 tests on 10 prompts | At most 5% (ADR-010 used the same limit) |
| 5 | Is the memory estimate high enough? | Measured use is not above the estimate |

- Checks 1 to 3 show that the app measures correctly. Check 4 shows that the limits for "supported" make sense for this model.
- If the model is used in half precision, check 1 is repeated in half precision against the original in full precision, with the same limits.
- The check runs again whenever a library changes.

### 4. What the user sees

| Label in the model list | Meaning |
|---|---|
| **Checked** | Passed all five |
| **Runs correctly, limits not checked** | Passed 1, 2, 3 and 5. No test can end higher than "partially supported" |
| **Not checked** | Can be chosen only after a warning. Reports carry it too |

Saved results keep their verdicts. The numbers in the app on how often it finds an answer stay tied to Qwen3 0.6B.

### 5. One way of running models

TransformerLens through circuit-tracer, as now. The family description has a field for it, so another can be added. We add NNsight when a model we want needs it.

### 6. Other methods

- **Cross-layer features:** refused with a message for now. They need changes in graphs and comparisons, so they belong with Phase 3.3 (advanced circuits).
- **Feature sets trained by ourselves:** Phase 3.2. They will use the same description and the same check.
- **Models that are not transformers:** not supported. The features and graphs we use have no agreed meaning there. The app refuses them.
- **Images and sound:** not supported. Only the text models of a family are added.

### 7. Your own models

A developer can add a model to `config/models.yaml` if its family is described, and then run the check. There is no field in the app for typing in any model name.

## Order of building

1. Move to circuit-tracer 0.5.6. Repeat one saved Qwen investigation: all verdicts must stay the same.
2. Family descriptions for the four families, the existing code moved to them, and clear refusals.
3. The check. Run it on **Qwen3 0.6B** first, since the app already depends on it. If Qwen fails, we stop and look at that.
4. Show that the check works: with the old table mistake put back on purpose, Gemma 3 270M must **fail** check 1.
5. **Gemma 3 270M** on your PC. Its features come in a sparser and a denser version. We take the one where more tests find 5 comparison features.
6. **Gemma 3 1B** on your PC.
7. Labels in the app and in reports.
8. **Llama 3.2 1B and Gemma 2 2B** in one rented session. This asks for your OK first.
9. 12 new questions on one new model that passed, with the limits of ADR-013. This is a report, not a condition: a small model may simply know few answers.

Steps 3, 5 and 6 need your PC to have more free memory than now (1.6 GB of 16 GB). A rented GPU is the alternative.

**Done means:** at least one Gemma 3 model and Llama 3.2 1B are "Checked" or "Runs correctly", Qwen3 0.6B is "Checked", and every unknown family is refused.

## Results of the checks (2026-12-30)

On a rented L4, in float32 (`config/model_checks.json`, limits in decision 3). All five models with seven feature sets passed all five checks:

| Model and features | Average KL to the original | Graph within 5% | Random features "supported" (limit 5%) | GPU memory, measured / estimated |
|---|---|---|---|---|
| Qwen3 0.6B | below 0.00000001 | 20 of 20 | 1 of 120 | 4.1 / 4.3 GB |
| Gemma 3 270M, small / big set | below 0.00000001 | 20 of 20 | 0 / 2 of 120 | 3.9 / 4.1 GB |
| Gemma 3 1B, small / big set | below 0.00000001 | 20 of 20 | 1 / 0 of 120 | 9.9 / 10.0 GB |
| Llama 3.2 1B | below 0.00000001 | 20 of 20 | 0 of 120 | 7.6 / 7.7 GB |
| Gemma 2 2B | below 0.00000001 | 20 of 20 | 0 of 120 | 14.5 / 15.0 GB |

- **The check works:** with the old mistake put back, Gemma 3 270M fails check 1 (same next word at only 69% of positions).
- **Check 5 failed at first** for every model: the estimate left out a second copy of a large matrix. The estimate was corrected, not the limit, and measured again.
- **What the checks missed:** a text that begins with a marker of its own, such as a chat text, was given to Gemma and Llama without the start marker. That changes answers completely.
  Found with the planted rules of ADR-019, and corrected with a test. Finished work with ordinary prompts is not affected.
- **12 new questions on Gemma 3 1B** (`experiments/results/new_model.json`): 6 of 8 answered, 2 of them on several prompts, 0 of 4 answered that must not be, 51 of 51 numbers match, all 12
  ended by themselves, and `nothing_hidden.py` found no problem in 80 tests.

## Reasoning

- **The largest danger is a quiet mistake.** A model that does not load is a nuisance. One that loads wrongly fills reports with false evidence. The Gemma 3 mistake shows that this happens.
- **The original model is the best judge.** Comparing with Hugging Face finds mistakes in our code and in libraries, without knowing in advance what they are.
- **Small models first.** They run on your PC, cost nothing, and cover a second family with other attention and other features.
- **No invented sameness.** Where Llama and Qwen differ, the app says so. That is what the PRD asks for.

## Decided by Jack (2026-12-29: all three as proposed)

1. **The first new models.** Proposed: Gemma 3 270M and 1B on your PC, then Llama 3.2 1B on a rented GPU. Alternative: larger models, which know more, but every run then costs rented time.
2. **Verdicts on a model whose limits were not checked.** Proposed: never higher than "partially supported". Alternative: allow "supported" with a warning.
3. **One way of running models.** Proposed: only the present one. Alternative: also NNsight now, which means building and checking every measurement a second time.

## Consequences

- **Easier:** adding a model from a known family is a list entry and one command.
- **Harder:** a new library version means running the checks again.
- **Results on new models start from zero.** They have no example texts or descriptions until those are built, and nobody knows yet how often the app finds an answer there.
- **Gemma 2 2B gets a lower label** until it passes check 4. One investigation there does not show that the limits fit.
- `known-limitations.md`, `architecture.md` and the user guide must be updated.

## Revisit If

- A model you want is only supported by NNsight.
- Good feature sets for one-layer features stop appearing, and cross-layer sets become the norm.
- Several models fail check 4. Then the limits themselves are wrong, not only the models.

## References

- PRD section(s): Phase 3.1, Decision Gate 3.1
- ADR-001 (models), ADR-002 (features), ADR-010 (limits for "supported"), ADR-013 decision 6 (what is tied to one model)
- circuit-tracer [release 0.5.6](https://github.com/decoderesearch/circuit-tracer/releases/tag/v0.5.6)
- Feature sets on Hugging Face: `mwhanna/gemma-scope-2-270m-pt`, `mwhanna/gemma-scope-2-1b-pt`, `mntss/transcoder-Llama-3.2-1B`, `mwhanna/qwen3-1.7b-transcoders-lowl0`
