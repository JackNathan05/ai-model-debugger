# Decision Gate 1.4: Early Intervention Evidence

**Date:** 2026-12-14
**Status:** Early evidence from the development model. Not a decision.
**Feeds:** Decision Gate 1.4 (intervention semantics and scientific validity)
**Raw data:** `experiments/results/intervention_Qwen_Qwen3-0.6B.json`
**Script:** `experiments/intervention_test.py`

> These results are from **Qwen3 0.6B**, the development model. They show that the intervention
> machinery works and reveal design questions. They are not scientific findings about any mechanism.

## Setup

- Prompt: `The capital of France is`. Token ids `[151645, 785, 6722, 315, 9625, 374]`, where circuit-tracer prepends a PAD token.
- Baseline: top token **" Paris", p = 0.887**
- An attribution graph traced from the " Paris" logit. Features were ranked by their **direct attribution** to that logit.
- Every intervention was run twice: `freeze_attention=True` (circuit-tracer's default) and `False`.
- RTX 2060, fp32, lazy transcoders: peak GPU memory 3.9 GB, load 20 s (warm disk cache).

## Results

| Intervention | freeze_attention | p(" Paris") | KL from baseline | New top token |
|---|---|---|---|---|
| Zero top-1 supporting feature (L24) | True | 0.887 → **0.652** | 0.185 | Paris |
| | False | 0.887 → **0.710** | 0.126 | Paris |
| Zero top-5 supporting features (L21–24, last position) | True | 0.887 → **0.112** | 1.755 | **" the"** |
| | False | 0.887 → **0.335** | 0.803 | Paris |
| Amplify top-1 feature ×3 | True | 0.887 → 0.909 | 0.093 | Paris |
| | False | 0.887 → 0.877 | 0.072 | Paris |

All five top supporting features sat at the final position, so "top-5" and "top-5 at the last position" picked the same features.

## What this shows

1. **Interventions on the real model work and have large, directional effects.** Zeroing five features cut p(" Paris") from 0.89 to 0.11 and flipped the top token. This meets the core Phase 1.4 acceptance criterion: the intervention changes the model, not just a visualization.
2. **`freeze_attention` changes the size of the effect a lot** (0.112 vs 0.335 for the same intervention). With attention frozen (circuit-tracer's default), attention patterns are held at their baseline values; LayerNorms and MLPs still run (corrected 2026-12-15 from the circuit-tracer source, see ADR-004). The graph also holds attention fixed, so this mode is closer to the graph's prediction. Unfrozen, attention can react too, and the model compensates more: the effect is smaller. **These are two different scientific questions.** The UI must always show which mode a result used, and comparing the two is itself informative: it shows how much the model compensates.
3. **Amplifying isn't symmetric with suppressing.** ×3 barely moved the output, and unfrozen it moved slightly *down*. A single feature's effect is not linear in its activation. This bears on DG 1.4 Q5 (out-of-distribution activation values).
4. **Tokenization changes the baseline.** The same prompt gives p(" Paris") = 0.887 with circuit-tracer's prepended PAD token but 0.657 without it. Every run in an experiment must use the same stored token ids (ADR-001, observation 6).
5. **Mode cost differs by ~50×.** Frozen runs took ~24 s and unfrozen runs ~0.3–0.8 s with lazy transcoders. The frozen mode does an extra cached pass that reads all transcoder weights from disk. Batch frozen-mode interventions, or keep encoders resident when memory allows.

## Questions for Decision Gate 1.4

- Should the default mode be frozen (matches the attribution graph) or unfrozen (the true model's behavior)? Proposal: **run both by default** and show them side by side. Unfrozen is cheap.
- What threshold (KL, probability change) counts as "an effect"? These numbers give a first sense of scale.
- How should amplification be bounded, so values don't go far outside the feature's observed range?
- Statistical validity needs repeats over many prompts, not one. Design a prompt-set harness before making any claims.

## Update 2026-12-15: ADR-004 checks on the GPU (Tokyo → yen)

Prompt "Fact: the currency of the country containing Tokyo is the", measured token " yen"
(baseline 51%). Each run used both attention modes and 10 matched controls (ADR-004
Amendment 1). Evidence is measured with attention free.

| Intervention | Attention fixed | Attention free | Controls beaten | Evidence |
|---|---|---|---|---|
| Suppress L17:109547 at "Tokyo" | 51% → 35% | 51% → 40% | 9 of 10 (one control moved " yen" by 0.17) | 1 |
| Suppress L16:139039 at "Tokyo" | 51% → 48% | 51% → 49% | n/a | 0 |
| Suppress 4 Japan features (L16–21) | 51% → 17% | 51% → 23% | 10 of 10 (largest control 0.14) | **2** |
| Suppress 6 Japan features (incl. L7, L9) | 51% → 12% | 51% → 18% | 6 of 6 (only 6 matched at layer 7) | 1 |
| Set currency feature L20:60979 to 500 (corpus max 39.6) | 51% → 15% | 51% → 3% | 10 of 10 | 1 (out of range; opposite to the graph) |
| Scale L17:109547 ×3 (above its corpus max) | 51% → 65% | 51% → 54% | 7 of 10 | 0 |
| Patch L17:109547 from an identical prompt | no change | no change (KL 0.000) | n/a | 0 |

- **Reproduce:** re-running the L17:109547 suppression matched exactly (max difference 0.0).
- **Timing:** a 1-feature job with both modes, changed features and 10 controls took 60–85 s
  on the RTX 2060. The frozen pass takes about 27–34 s and the free pass 2–10 s; capturing
  changed features costs more the earlier the intervened layer.
- **Controls:** at the same layer and token they were almost never available (a median of 9
  features are active per layer and token), which led to Amendment 1.
