# ADR-001: Reference Model and Execution Architecture

**Status:** Accepted (2026-12-14, Jack)
**Date:** 2026-12-14
**Decision gate:** DG 1.1: Model and Execution Architecture
**Owner:** Jack

---

## Problem

Decision Gate 1.1 requires answers to:

1. Which model architecture is the initial reference implementation?
2. Gemma 2 2B, or choose the model by availability and maturity of pretrained interpretability assets?
3. Which transformer components must be captured in the first release?
4. One GPU worker or a distributed execution environment?
5. Bring-your-own local model, or predefined models only?

**Required outcome:** a documented reference model, a supported execution configuration and an agreed activation extraction interface.

## Context

Full evidence: [DG-1.1 Assets and Hardware Findings](../Research/DG-1.1%20Assets%20and%20Hardware%20Findings.md).

- **Assets:** Gemma 2 2B has the most mature open interpretability ecosystem: Gemma Scope per-layer transcoders, two cross-layer transcoder sets, Gemma Scope SAEs, Neuronpedia labels, and circuit-tracer support on its default TransformerLens backend. Llama 3.2 1B (PLT + CLT) and Qwen3 0.6B/1.7B (PLT) are also supported on the same backend.
- **Hardware:** The dev PC has an RTX 2060 with 6 GB of GPU memory (about 5.3 GB free with the display running) and 16 GB of system RAM. It has no native bf16. Gemma 2 2B plus its transcoders is estimated at about 9 GB in fp16 before activations, so it does not fit in GPU memory.
- **Jetson Orin Nano:** about the same usable memory as the 2060, with less compute. It is not useful for attribution workloads.
- **Budget constraint (from the project owner):** rented cloud GPUs are acceptable but must be kept to a minimum.
- **Access:** Llama 3.2 1B and Gemma 2 2B are gated on Hugging Face and require license acceptance and a token. Qwen3 is not gated.

## Options Considered

### Option A: Gemma 2 2B for everything
- **Advantages:** One model. The best assets. Directly matches the published Dallas → Austin example.
- **Disadvantages:** Doesn't fit the dev GPU. Every development iteration would need CPU offload (slow) or a rented GPU (cost on every run). This directly conflicts with the budget constraint.

### Option B: A small model for everything, Gemma 2 2B never used
- **Advantages:** Everything runs locally for free.
- **Disadvantages:** Loses the best-documented reference for scientific validation (PRD Phase 1.6). The Dallas → Austin pathway is not established for smaller models.

### Option C: A small development model locally, plus Gemma 2 2B as the reference model, run on demand ✅
- **Advantages:** Day-to-day development is local and free. Scientific validation still uses the best-documented model. It enforces the PRD's architecture rule that the frontend must not couple to one model (§8.2), because two models are used from the start.
- **Disadvantages:** Two models to keep working. Reference runs need offload (slow) or occasional cloud rental.

### Worker topology: single local worker vs. distributed
- A single worker process is enough for Level 1. Making its address configurable means a rented cloud GPU uses the same code path. Multi-worker scheduling is unnecessary now.

## Decision

1. **Reference model:** Gemma 2 2B with Gemma Scope per-layer transcoders (cross-layer transcoders are optional later), using circuit-tracer on the TransformerLens backend. It's used for scientific validation (PoC demo, Phase 1.6), not day-to-day development.
2. **Development model:** **Qwen3 0.6B** with `mwhanna/qwen3-0.6b-transcoders-lowl0`, fp32, **lazy transcoder encoders and decoders** (required on 6 GB). Measured: full pipeline at 4.12 GB peak on the RTX 2060. Llama 3.2 1B (PLT + CLT) stays in the registry as an alternative to evaluate once Meta grants access.
3. **Execution topology:** **one GPU worker at a time**, reached by a configurable address. Supported worker locations:
   - Local PC (default, all development)
   - Rented cloud GPU, 16–24 GB (on demand, only for reference-model runs that can't run locally)
   - Jetson Orin Nano: **not supported for now** (revisit conditions below)
4. **Model sourcing:** **predefined models only** (a curated registry). Bring-your-own models are deferred until the model adapter work in Phase 3.1.
5. **Components captured in the first release:**
   - Residual stream at each layer (input to each block)
   - MLP inputs and outputs at each layer (the read/write points the transcoders need)
   - Attention block outputs at each layer
   - Final logits and token probabilities
   - Per-head attention patterns are **deferred** because of their memory cost

## Worker Contract (initial)

The backend talks to the worker only through this contract, so the worker's location doesn't matter to the rest of the system.

- **Capabilities report** (on connect): device name, total and free GPU memory, supported dtypes, loaded model, available transcoder sets, software versions (torch, transformers, circuit-tracer)
- **Fit check:** the backend asks the worker whether a model + transcoder set + dtype configuration fits before submitting a job. A configuration that doesn't fit gets an understandable error (PRD 1.1 acceptance criterion), not a crash
- **Jobs:** `generate`, `capture_activations`, `extract_features`, `attribute`, `intervene`. Each is asynchronous, returns a job ID, and reports status
- **Reproducibility metadata** returned with every result: model revision hash, transcoder revision, dtype, seed, generation settings, tokenization, software versions (PRD §10.3)
- **Revision pinning on load:** the worker loads exactly the registry commit, not `main`. The model config and weights get `revision=`, the tokenizer is loaded separately at the same revision (TransformerLens doesn't forward it), and transcoders use circuit-tracer's `repo@commit` syntax. Verified on GPU 2026-12-14: identical tokens and p(Paris) = 0.887.
- **Precision default on the RTX 2060:** fp16, or fp32 where fp16 proves numerically unstable (Turing has no native bf16)

## Consequences

- The frontend and the API must be model-agnostic from the first commit, because two models are in use. This is good: it's what PRD §8.2 asks for.
- Need a cheap, repeatable path to spin up a rented GPU worker, such as a Docker image with the worker baked in. Rented sessions should be short and batched.
- Reference runs (Dallas → Austin) should be batched into a few planned sessions, not run ad hoc.
- A Hugging Face token with accepted licenses is needed before any work with Llama 3.2 1B or Gemma 2 2B.
- The Dallas → Austin pathway must be established experimentally on Gemma 2 2B. Development-model results must not be presented as reproducing it (PRD §15).

## Revisit If

- The memory test shows the development model + transcoders doesn't fit or is impractically slow on the RTX 2060.
- ~~Gemma 2 2B with CPU offload turns out usable locally.~~ Tested 2026-12-14: it isn't (it crashes on load).
- The GPU is upgraded (≥12 GB of memory would likely allow Gemma 2 2B locally).
- Gemma 3 / Gemma Scope 2 support moves to circuit-tracer's stable backend. It would then be a strong candidate to replace Gemma 2 2B.
- A need appears for an always-on, low-power worker for small models. In that case, reconsider the Jetson.

## Pending Evidence

Raw results are in `experiments/results/`. Fit-check estimates come from `aimd.fitcheck`.

| Test | Result |
|---|---|
| Qwen3 0.6B + PLTs, fp32, everything in memory | ❌ **Out of memory**, as predicted (fit-check: 22.2 GB). The transcoders are 163,840 wide × 28 layers = 18.8 GB. The Windows driver spilled to 12.2 GB (via system RAM) before failing. |
| Qwen3 0.6B + PLTs, fp32, **lazy encoder + decoder** | ✅ **Full pipeline works on the RTX 2060.** Peak 4.12 GB (fit-check estimate 4.73 GB, so it's conservative). No spill to system RAM. Load 161 s (lazy loading reads from disk), attribution 33 s (11 tokens, 3,125 features, 10 logit targets), one intervention 60 s. |
| Llama 3.2 1B + PLTs on RTX 2060 | _pending: Meta has not yet granted Hugging Face access_ |
| Gemma 2 2B + Gemma Scope PLTs, fp16, lazy encoder, CPU offload, RTX 2060 | ❌ **Crashes while loading.** Native access violation in TransformerLens `fold_value_biases` (log: `experiments/results/gemma_run.log`), reproduced twice. The fp16 weights alone (~5.2 GB) exceed the 4.98 GB free. The fit-check predicted no fit (6.8 GB needed). Likely cause, unconfirmed: Windows sysmem fallback over-committing the GPU. **Conclusion: reference runs need a rented GPU.** |

### Observations from testing (2026-12-14)

1. **Small models have much larger transcoders.** The circuit-tracer transcoder sets for Qwen3 0.6B (18.8 GB) and Llama 3.2 1B (17.3 GB) are 8–10× wider than Gemma Scope's 16k set (7.9 GB). On a 6 GB card, lazy transcoder loading is **required**, not optional.
2. **Windows spills GPU memory into system RAM.** The NVIDIA driver's "sysmem fallback" let PyTorch allocate 12.2 GB on a 6 GB card before failing. A run can "succeed" while spilling and be very slow. The test script now records `spilled_to_system_ram`, and the worker must treat **dedicated** VRAM as the limit.
3. **Qwen3 0.6B does not answer the Dallas prompt.** Its top next token is " the" (16%), not " Austin". The development model is for **engineering only** (pipeline, UI, contracts) and must not be used to reproduce the Dallas → Austin result (PRD §15).
4. **The first intervention had no visible effect, and that's expected given how the test was designed.** The test zeroed the strongest feature, which sat at token position 3 with an unusually large activation (296). With `freeze_attention=True` (circuit-tracer's default), attention patterns are frozen, so a change at an earlier position barely reaches the last position. Later tests should intervene at the prediction position or set `freeze_attention=False`. Record this as an input to **Decision Gate 1.4** (intervention semantics).
   **Correction:** the first test also had a tokenization mismatch (see 6), so its intervention position was off by one. Treat that result as invalid.
6. **circuit-tracer tokenizes the same prompt differently depending on the call.** `attribute()` prepends a special token (BOS, or PAD for Qwen); `feature_intervention(str)` and `model(str)` don't. Graph positions are therefore shifted by one relative to interventions unless the same token ids are passed everywhere. **Worker rule:** tokenize once per experiment with `ensure_tokenized`, store the ids in `ReproMetadata.input_token_ids`, and pass those ids, never the raw string, to every job on that experiment.
7. **Lazy loading is slow but workable.** The 60 s intervention and 161 s load are dominated by disk reads. Keep the model loaded between jobs (one resident model per worker), and consider an SSD-resident transcoder cache.

## Amendment 1 (2026-12-15, Jack): Proof-of-concept model and demo prompt

**Change:** the proof of concept runs on the development model, **Qwen3 0.6B with its per-layer transcoders, on the local RTX 2060**. The Dallas → Austin prompt is replaced by a two-hop prompt this model answers correctly:

> *"Fact: the currency of the country containing Tokyo is the"* → **" yen"** (51%)

**Why:** Qwen3 0.6B doesn't answer the Dallas prompt (observation 3 above). Running Gemma 2 2B needs a rented GPU. Jack decided the proof of concept should not wait for that, and that a two-hop prompt with the same structure proves the workflow just as well: city → country (hidden step) → answer.

**What stays the same:** Gemma 2 2B stays the reference model for reproducing published results (Phase 1.6 scientific validation) and runs on a rented GPU when that work starts. Observation 3 still holds: don't claim the Dallas → Austin result on Qwen.

**Evidence:** [PoC Demo: Tokyo → yen](../Research/PoC%20Demo%20Tokyo%20to%20Yen.md).

## References

- PRD §5 Phase 1.1, Decision Gate 1.1; §8.2; §10.3; §15
- [DG-1.1 Assets and Hardware Findings](../Research/DG-1.1%20Assets%20and%20Hardware%20Findings.md)
- circuit-tracer: https://github.com/safety-research/circuit-tracer
