# Level 1 Validation and Benchmarks (Phase 1.6)

**Date:** 2026-12-15 (Qwen3 0.6B), 2026-12-26 ([Gemma 2 2B](#gemma-2-2b-on-a-rented-gpu-2026-12-26), including Dallas → Texas → Austin)
**Model:** Qwen3 0.6B + `qwen3-0.6b-plt-lowl0` per-layer transcoders (fp32, lazy encoder/decoder)
**Hardware:** RTX 2060 6 GB (local worker)
**Script:** [`experiments/validate_level1.py`](../../experiments/validate_level1.py)
**Raw results:** [`experiments/results/level1_validation_qwen3-0.6b.json`](../../experiments/results/level1_validation_qwen3-0.6b.json)

The script drives the product only through its public API, the same calls the UI makes.

For each prompt it runs the whole manual workflow:
1. Generate.
2. Capture activations.
3. Extract features.
4. Build an attribution graph for the top token.
5. Load the hidden connections of the graph's strongest feature input.
6. Suppress that feature with both attention modes and 10 matched controls.
7. Reproduce the intervention.
8. Reopen the experiment.
9. Download the report and the export.

## Functional validation

Every check passed on all four prompts.

| Check | Tokyo → yen | Madrid → Spanish | Jordan → basketball | France → Paris |
|---|---|---|---|---|
| Model loading | ✓ | ✓ | ✓ | ✓ |
| Expected top token | " yen" 51% | " Spanish" 38% | " basketball" 83% | " Paris" 89% |
| Activation extraction | ✓ | ✓ | ✓ | ✓ |
| Feature extraction | ✓ | ✓ | ✓ | ✓ |
| Attribution graph | ✓ | ✓ | ✓ | ✓ |
| Graph navigation (hidden connections) | ✓ | ✓ | ✓ | ✓ |
| Intervention execution | ✓ | ✓ | ✓ | ✓ |
| Output comparison (both modes, KL, top-k) | ✓ | ✓ | ✓ | ✓ |
| Reproduction (max difference) | 0.0 | 0.0 | 0.0 | 0.0 |
| Persistence (reopen, results identical on re-read) | ✓ | ✓ | ✓ | ✓ |
| Report and export | ✓ | ✓ | ✓ | ✓ |

**Repeated runs:** the Tokyo prompt was run twice in fresh experiments.
- The output text, the top-10 next tokens, every active feature and value, and the set of graph
  nodes were identical.
- Edge weights differed by at most 3.8 × 10⁻⁶, which is floating-point noise from GPU kernels.

**Failure isolation:**
- An intervention on layer 999 failed with a plain message: "out of range for 6 tokens, 28
  layers, 163840 features".
- The next run on the same worker gave exactly the clean result.

## Interventions: what the strongest graph input does

The script suppressed the single feature with the largest positive edge into the target token.
This is a mechanical check, not a chosen hypothesis.

| Prompt | Feature suppressed | p(target) fixed | p(target) free | Controls beaten | Graph direction | Evidence |
|---|---|---|---|---|---|---|
| Tokyo → yen | L24:137304 at last token | 51% → 34% | 51% → 40% | 9 of 10 | agrees | 1 |
| Madrid → Spanish | L21:70583 at last token | 38% → 9% | 38% → 21% | 10 of 10 | agrees | **2** |
| Jordan → basketball | L23:90418 at " of" | 83% → 79% | 83% → 84% | 6 of 8 | **disagrees** | 1 |
| France → Paris | L24:16259 at " is" | 89% → 65% | 89% → 71% | 5 of 5 | agrees | 1 |

What this shows:
- **The graph's direction holds in 3 of 4 cases.**
- **The strongest single edge doesn't always mean a large effect.**
  - For basketball, suppressing the top input barely moved the output. With attention free, the
    output even rose slightly: the rest of the model compensates, which the linear graph
    estimate can't capture.
  - This is why ADR-003 treats edges as estimates and ADR-004 asks for interventions.
- **Short prompts limit the controls.** "The capital of France is" had only 5 matched controls,
  because there are few tokens to draw them from (ADR-004 Amendment 1). It still beat all 5, but
  level 2 needs 10.
- **Level 2 can be reached on prompts other than the PoC** (Madrid → Spanish, with one feature).

## Performance benchmarks

Wall time as the API sees it, model already loaded. Peak GPU is what the worker reports.

| Step | Tokyo | Madrid | Jordan | France | Peak GPU |
|---|---|---|---|---|---|
| Generate (8 tokens) | 2.0 s | 2.0 s | 2.0 s | 2.0 s | 3.4 GB |
| Capture activations (all layers, 4 components) | 1.0 s | 1.0 s | 1.0 s | 1.0 s | 3.4 GB |
| Extract features (top 64 per token, 28 layers) | 26 s | 33 s | 27 s | 26 s | 3.8 GB |
| Attribution graph (one target) | 36 s | 30 s | 29 s | 29 s | 3.8 GB |
| Graph neighbours (hidden connections) | < 0.5 s | < 0.5 s | < 0.5 s | < 0.5 s | — |
| Intervention (both modes, 10 controls, changed features) | 43 s | 55 s | 33 s | 30 s | 4.0 GB |
| Reproduce | 43 s | 47 s | 31 s | 28 s | 4.0 GB |
| Report + export | < 1 s | < 1 s | < 1 s | < 1 s | — |

Other timings:
- **First model load:** about 70 s (Qwen3 + lazy transcoders from disk). After that the model
  stays loaded.
- **A full investigation:** about 2½ minutes of GPU time per prompt, plus thinking time.
- **Earlier graph timings:** the 1–3 min graphs seen earlier were cold runs or graphs with
  several targets.

## Gemma 2 2B on a rented GPU (2026-12-26)

**Setup:** Gemma 2 2B with Gemma Scope per-layer transcoders (16k), float32, on a Google Cloud L4
(22 GB usable). The API ran on the local PC, connected through an SSH tunnel. Worker image `e14ff02`.
**Raw results:** [`level1_validation_gemma-2-2b.json`](../../experiments/results/level1_validation_gemma-2-2b.json),
[`dallas_austin_gemma-2-2b.json`](../../experiments/results/dallas_austin_gemma-2-2b.json)

### The same checks as above, on five prompts

Every step worked on every prompt, every reproduction matched exactly (difference 0.0), the repeated
run was identical (edge weights within 2 × 10⁻⁶), and the failure-isolation check passed.

| Prompt | Top token | Strongest graph input switched off, attention free | Controls beaten | Graph direction | Evidence |
|---|---|---|---|---|---|
| Dallas → Austin | " Austin" 41% | 41% → 35% | 10 of 10 | agrees | **2** |
| Tokyo → yen | " Japanese" 36% (" yen" 33%) | 36% → 38% | 10 of 10 | **disagrees** | 0 |
| Madrid → Spanish | " Spanish" 46% | 46% → 28% | 4 of 4 | agrees | 1 |
| Jordan → basketball | " basketball" 82% | 82% → 80% | 9 of 10 | agrees | 0 |
| France → Paris | " a" 21% (" Paris" 4%) | 21% → 22% | 8 of 8 | **disagrees** | 0 |

- The script's "expected top token" check failed on two prompts. Gemma continues with "Japanese yen",
  and with "a city of contrasts" for France. The expected words were chosen for Qwen3 0.6B.
- The graph's direction was wrong for two of the five strongest inputs, both with effects too small to
  count. Edges remain estimates (ADR-003).
- **Speed:** about 27 s of steps per prompt, against about 2½ minutes on the RTX 2060. First load, with
  the download, took 134 s.
- **GPU memory:** peak 14.3 GB. The fit check estimated 11.4 GB, which is too low.

### Dallas → Texas → Austin, compared with the published example

**Published source:** circuit-tracer's
[circuit tracing tutorial](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb),
"Two-hop reasoning". It names 18 features in five groups and sets each group to −2 times its normal
activation. **Script:** [`experiments/validate_dallas.py`](../../experiments/validate_dallas.py).

**Features and graph:** all 18 published features fire on the prompt, and all 18 are in the graph the
app shows. The connections between the groups are there too: capital → say a capital, state → Texas,
Texas → say Austin, say a capital → say Austin, and Texas, say a capital and say Austin → " Austin".

**Interventions**, with attention fixed as in the published run:

| Change | Published top answers | Ours |
|---|---|---|
| None | Austin 42%, not 6%, the 6% | Austin 41%, the 6%, not 6% |
| "Say a capital" −2× | Texas 45%, the 8% | Texas 43%, the 8% |
| "capital" −2× | Texas 28%, the 9% | Texas 27%, the 9% |
| "Texas" −2× | the 8%, Albany 7%, Harrisburg 6% | the 8%, Albany 7%, Harrisburg 7% |
| "state" −2× | Austin 36%, Texas 7% | Austin 38%, Texas 7% |
| "Texas" −2×, California 2× | Sacramento 37% | Sacramento 36% |
| "Texas" −2×, China 2× | Beijing 21% | Beijing 23% |

Every published top answer that can be compared is within 2 points. What was left of each other group
also agrees within 1 point, with one exception: with California added, 10% of "say Austin" remained,
against 0% published.

**What this supports:** the app reproduces this published example on Gemma 2 2B, by the same method and
with the same tools (circuit-tracer). It is a check of our software, not independent evidence for the
published explanation.

**Where the picture is less tidy:**
- **"capital" depends on fixed attention.** With attention free to react, switching off "capital"
  leaves " Austin" on top (29%, Texas 6%), and 86% of "say a capital" remains, not 23%. The other five
  interventions give the same top answers either way, apart from order where they are nearly tied.
- **"state" does little**, here and in the published run.
- One of the seven published China features (L18:7639) did not fire on our Shanghai prompt.
- The published run used bfloat16 and ours float32, which may explain differences of a point or two.

### Do the evidence thresholds hold? (ADR-004)

Each group, and each of the 18 features alone, was switched off (to zero) with up to 10 matched controls.

| Group switched off | " Austin" change | KL | Controls beaten | Evidence | Published role |
|---|---|---|---|---|---|
| Say a capital | −29 points | 0.38 | 10 of 10 | 2 | strong |
| Texas | −21 points | 0.29 | 10 of 10 | 2 | strong |
| capital | −9 points | 0.03 | none available | 1 | strong |
| Say Austin | −8 points | 0.03 | 10 of 10 | 2 | promotes Austin |
| state | −1 point | 0.003 | 8 of 10 | 0 | "largely ineffective" |

- **The thresholds sort the known effects correctly**, so they stay at 0.05 and 0.01.
- **Chance:** 7 of 163 controls for single features (4%) crossed a threshold. That is why level 2
  also needs the controls.
- **Single features usually look weak:** 11 of 18 were level 0 although their groups matter. Level 0
  for one feature does not mean its group has no role.
- **"capital" can't reach level 2**, because no other feature is as active at that layer.
- **A borderline case:** L7:691 reached level 2 with a change of only −1 point, through KL (0.012).
- This is one prompt and one model, so it is a check and not a calibration.

## Not covered here

- **Repeated-experiment reliability over days and many users** is not covered: this is one
  session on one machine.
- **Usability by someone other than the developer** (DG 1.6 question 3) needs a person to try it.
