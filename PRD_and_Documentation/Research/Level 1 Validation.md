# Level 1 Validation and Benchmarks (Phase 1.6)

**Date:** 2026-12-15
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

## Not covered here

- **Gemma 2 2B and the Dallas → Texas → Austin reference experiment** have not been run. They need
  a rented 16–24 GB GPU (ADR-001). Deferred on 2026-12-24; the steps are in
  [docs/gcp-gemma-runbook.md](../../docs/gcp-gemma-runbook.md).
- **Repeated-experiment reliability over days and many users** is not covered: this is one
  session on one machine.
- **Usability by someone other than the developer** (DG 1.6 question 3) needs a person to try it.
