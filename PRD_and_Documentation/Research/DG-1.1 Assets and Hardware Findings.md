# Decision Gate 1.1: Interpretability Assets and Hardware Findings

**Date:** 2026-12-14
**Status:** Research done. Decision pending.
**Feeds:** Decision Gate 1.1 (reference model, execution configuration), PRD §15 (proof of concept)

---

## 1. Does Gemma 2 2B have mature interpretability assets?

**Yes. It has the most mature asset ecosystem of any small open model.**

| Asset | Gemma 2 2B | Source |
|---|---|---|
| Per-layer transcoders (PLT) | ✅ Gemma Scope transcoders (`mntss/gemma-scope-transcoders`) | circuit-tracer README |
| Cross-layer transcoders (CLT) | ✅ `mntss/clt-gemma-2-2b-426k`, `mntss/clt-gemma-2-2b-2.5M` | circuit-tracer README |
| SAEs | ✅ Gemma Scope (original release) | Google DeepMind |
| Feature labels / dashboards | ✅ Hosted on Neuronpedia | neuronpedia.org/gemma-2-2b |
| Attribution graphs | ✅ circuit-tracer, TransformerLens backend (the default, best-supported path) | circuit-tracer README |
| Interventions | ✅ Supported in circuit-tracer (see `demos/intervention_demo.ipynb`) and on Neuronpedia | circuit-tracer README |

### Alternatives circuit-tracer also supports

| Model | Transcoders | Backend | Notes |
|---|---|---|---|
| Llama 3.2 1B | PLT + CLT (`mntss/transcoder-Llama-3.2-1B`, `mntss/clt-llama-3.2-1b-524k`) | TransformerLens | Smaller; README says its demo needs a local GPU |
| Qwen3 0.6B / 1.7B / 4B / 8B / 14B | PLT only (`mwhanna/qwen3-*`) | TransformerLens | 0.6B and 1.7B are small enough for local development |
| Gemma 3 270M–27B (Gemma Scope 2, released Dec 2025) | PLT (`mwhanna/gemma-scope-2-transcoders-circuit-tracer`) | **nnsight only** | The README calls the nnsight backend experimental, slower and less memory-efficient |
| GPT-OSS 20B | CLT | — | Too large for this hardware |

**Library facts:** `pip install circuit-tracer` needs Python ≥3.10, torch ≥2.0, transformer-lens ≥2.16, transformers ≥4.56 and nnsight 0.8.x. It supports `--dtype` (fp32/fp16/bf16), `--offload` (cpu/disk/none) and `--device` (cuda/mps/cpu). The repository has moved to `decoderesearch/circuit-tracer`.

---

## 2. Will it fit on the available hardware?

### Hardware inventory
| Machine | GPU | GPU memory | Notes |
|---|---|---|---|
| Dev PC | RTX 2060 (Turing) | **6 GB** dedicated | 16 GB system RAM. No native bf16 support. |
| Jetson Orin Nano | Ampere iGPU (1024 CUDA cores) | **8 GB shared** with the OS (about 6 to 7 GB usable) | ARM64 and JetPack. Supports bf16. Memory bandwidth is roughly ⅓ of the 2060's. |

### Rough memory estimate for Gemma 2 2B with circuit-tracer
| Component | fp16/bf16 | fp32 |
|---|---|---|
| Model weights (2.6B params) | ~5.2 GB | ~10.4 GB |
| Gemma Scope PLTs (26 layers × 2304×16384 enc+dec ≈ 2.0B params) | ~3.9 GB | ~7.9 GB |
| **Subtotal, before activations, gradients and batch** | **~9 GB** | **~18 GB** |

The circuit-tracer README frames Gemma 2 2B as workable on a 15 GB Colab GPU, with offloading.
These are back-of-envelope estimates, not measurements.

### Verdict
- **Neither machine fits Gemma 2 2B with transcoders entirely in GPU memory.** CPU offload might make it run on the PC (16 GB RAM is tight), but expect it to be slow.
- **The Jetson would not make things easier on the PC for this workload.** It has about the same usable memory as the 2060, much less compute and bandwidth, and an ARM64/JetPack software stack to keep working. Attribution graphs need backward passes plus transcoders in memory, which is a different job from plain chat inference, where the Jetson does well.
- The Jetson's real advantages are bf16 support and being an always-on box that keeps the load off the PC. It could serve small models (Qwen3 0.6B/1.7B, Gemma 3 270M/1B) or plain generation later.

---

## 3. Recommendation

### Architecture: make the execution target pluggable from day one
The PRD already requires that "GPU-intensive operations must run in dedicated backend workers" (§1.1) and that GPU resources be managed separately from the frontend (§10.1). If workers register with the backend by address, then **"local PC", "Jetson on the LAN" and "rented cloud GPU" are the same code path** with different config. Supporting the Jetson costs almost nothing extra. It shouldn't drive the design, and it shouldn't be the reference target.

Suggested worker contract (to be finalized in the DG 1.1 ADR):
- The worker advertises: device, GPU memory, supported dtypes, loaded model, and available transcoder sets
- The backend refuses jobs that the worker reports it can't fit (PRD: "Unsupported configurations produce understandable errors")
- Start with one worker at a time (DG 1.1 Q4); keep a multi-worker setup for later

### Model strategy: split the development model from the reference model
| Role | Model | Runs on |
|---|---|---|
| **Development model** (fast iteration, CI, building the UI) | Qwen3 0.6B *or* Llama 3.2 1B, both on the TransformerLens backend | RTX 2060, fully local |
| **Reference model** (Dallas → Austin validation, PRD §15 / Phase 1.6) | Gemma 2 2B + Gemma Scope PLTs (CLTs later) | PC with CPU offload (slow, if it works at all) **or** a rented 16–24 GB cloud GPU, run on demand |
| **Optional extra worker** | Small models only | Jetson Orin Nano |

Why this split: Gemma 2 2B has the assets and published examples needed to validate scientifically. But building every feature against a model that barely fits would make day-to-day development painful. A 0.6B–1B model with the same backend and the same kind of transcoder lets the whole pipeline be built and tested locally. Because the frontend never couples to a specific model (PRD §8.2), switching to Gemma 2 2B for validation becomes a config change.

---

## 4. Open questions for the decision

1. Is renting a cloud GPU acceptable for reference runs (a few dollars per session)? Or must everything stay on hardware you own?
2. Which development model: **Llama 3.2 1B** (has both PLT and CLT, so it matches Gemma 2's options) or **Qwen3 0.6B** (smallest, PLT only)?
3. Should we run a quick measured test first (load the development model and its transcoders on the 2060 and generate one attribution graph) before writing the ADR?

---

## Sources
- circuit-tracer README: https://github.com/safety-research/circuit-tracer (now `decoderesearch/circuit-tracer`)
- Neuronpedia Gemma 2 2B graphs: https://neuronpedia.org/gemma-2-2b/graph
- Gemma Scope 2 announcement (Dec 19, 2025): https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior
- Gemma Scope docs: https://ai.google.dev/gemma/docs/gemma_scope
- Jetson Orin Nano Super launch (Gemma 2 2B FP4 benchmark): https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/
- Jetson 8 GB model-size guidance: https://perspectives.nvidia.com/jetson/embedded-platforms-on-device-memory-open-weight-llms/
