"""Fit-check: predict whether a load configuration fits on a worker before running it.

PRD 1.1 requires that unsupported configurations produce understandable errors. Running a
job and waiting for a CUDA out-of-memory crash is slow and unhelpful, so the backend asks
first. The estimate is conservative: weights are counted exactly from registry shapes, and
fixed allowances cover the CUDA context and per-job working memory.

The allowances below are initial values. Calibrate them against measured runs in
experiments/results/ (see ADR-001, Pending Evidence).
"""

from __future__ import annotations

from aimd.contracts import (
    FitCheckResponse,
    JobType,
    LoadConfig,
    MemoryBreakdown,
    OffloadMode,
    WorkerCapabilities,
)
from aimd.registry import DType, ModelSpec, Registry

GB = 1024**3

# Uncalibrated initial allowances (GB).
CUDA_CONTEXT_GB = 0.40
WORKSPACE_GB = {
    JobType.generate: 0.25,
    JobType.capture_activations: 0.50,
    JobType.extract_features: 0.50,
    # Measured: Qwen3 0.6B fp32, lazy encoder+decoder, batch 64, 11 tokens: torch reserved memory
    # rose 1.24 GB from after-load to the attribution peak (experiments/results/
    # Qwen_Qwen3-0.6B_float32_lazyenc_nooffload.json, 2026-12-15). Longer prompts need more.
    JobType.attribute: 1.25,
    JobType.intervene: 0.50,
    # One layer's full encoder is read to take the chosen rows (0.67 GB for Qwen3 0.6B in float32).
    # Measured 2026-12-24: 3.76 GB peak in all with 7 features.
    JobType.collect_firings: 1.25,
    JobType.alone: 1.0,
    JobType.interact: 0.75,
    JobType.heads: 1.0,
    JobType.words: 0.75,
    JobType.swaps: 0.5,
    JobType.elsewhere: 1.0,
    JobType.circuit: 0.0,  # reads a saved graph on the CPU
    JobType.suggest: 0.0,  # the same
}
SAFETY_MARGIN = 0.10  # keep 10% of free memory in reserve


def _gb(n_bytes: float) -> float:
    return round(n_bytes / GB, 3)


def workspace(model: ModelSpec, load: LoadConfig, job_type: JobType) -> float:
    """Working memory of a job. Computing the next word makes a second copy of the output matrix (words x width) for a moment, in every
    model. Measured 2026-12-30 on an L4: Llama 3.2 1B +0.98 GB, Qwen3 0.6B +0.57 GB above what stays loaded. On top come 0.25 GB for plain text
    and 0.5 GB with features. The allowances above were measured on Qwen3 0.6B and already hold its copy."""
    own = WORKSPACE_GB[job_type]
    return round(max(own, min(own, 0.5) + _gb(model.vocab_size * model.d_model * load.dtype.nbytes)), 3)


def estimate(registry: Registry, load: LoadConfig, job_type: JobType) -> MemoryBreakdown:
    model, tc = registry.resolve(load.model_id, load.transcoder_set_id)
    if job_type in (JobType.circuit, JobType.suggest):
        return MemoryBreakdown(cuda_context_gb=0, model_weights_gb=0, transcoder_resident_gb=0, workspace_gb=0)
    b = load.dtype.nbytes

    resident_tc_params = tc.small_params
    if not load.lazy_encoder:
        resident_tc_params += tc.params_per_matrix
    if not load.lazy_decoder:
        resident_tc_params += tc.params_per_matrix

    return MemoryBreakdown(
        cuda_context_gb=CUDA_CONTEXT_GB,
        model_weights_gb=_gb(model.n_params * b),
        transcoder_resident_gb=_gb(resident_tc_params * b),
        workspace_gb=workspace(model, load, job_type),
    )


def check(
    registry: Registry,
    load: LoadConfig,
    worker: WorkerCapabilities,
    job_type: JobType = JobType.attribute,
) -> FitCheckResponse:
    model, tc = registry.resolve(load.model_id, load.transcoder_set_id)
    breakdown = estimate(registry, load, job_type)
    warnings: list[str] = []
    if worker.loaded_config == load:
        # Already on the GPU: the job reuses it and only needs working memory.
        available = round((worker.free_memory_gb + worker.reusable_memory_gb) * (1 - SAFETY_MARGIN), 3)
        needed = breakdown.workspace_gb
        warnings.append("This setup is already loaded on the worker, so only working memory is needed.")
    else:
        # A different loaded setup is freed before this one loads, so the memory it holds is available.
        available = round((worker.free_memory_gb + worker.loaded_memory_gb) * (1 - SAFETY_MARGIN), 3)
        needed = breakdown.total_gb
    suggestions: list[str] = []

    if model.gated:
        warnings.append(f"{model.display_name} is gated: the worker needs a Hugging Face token with access.")
    if load.dtype is DType.bfloat16 and not worker.native_bf16:
        warnings.append(f"{worker.device_name} has no native bfloat16; it will be emulated and slow. Prefer float16.")
    if load.dtype is DType.float16 and model.native_dtype is not DType.float16:
        warnings.append(
            f"{model.display_name} was trained in {model.native_dtype.value}; float16 can overflow. "
            "Compare against a float32 baseline before trusting results."
        )
    if load.lazy_encoder or load.lazy_decoder:
        warnings.append("Lazy transcoder weights are read from disk on access: slower, but far less memory.")
    if load.offload is not OffloadMode.none:
        warnings.append("Offload only reduces memory during attribution; the model must still fit to load.")
    if tc.id not in worker.cached_assets:
        warnings.append(f"Transcoders are not cached on this worker; first run downloads ~{tc.download_gb} GB.")

    fits = needed <= available
    if not fits:
        trials: list[tuple[str, LoadConfig]] = []
        if load.dtype is DType.float32:
            trials.append(("use float16", load.model_copy(update={"dtype": DType.float16})))
        if not load.lazy_decoder:
            trials.append(("enable lazy_decoder", load.model_copy(update={"lazy_decoder": True})))
        if not load.lazy_encoder:
            trials.append(("enable lazy_encoder", load.model_copy(update={"lazy_encoder": True})))
        if load.dtype is DType.float32 and not load.lazy_encoder:
            trials.append((
                "use float16 and enable lazy_encoder + lazy_decoder",
                load.model_copy(update={"dtype": DType.float16, "lazy_encoder": True, "lazy_decoder": True}),
            ))
        for label, alt in trials:
            alt_needed = estimate(registry, alt, job_type).total_gb
            if alt_needed <= available:
                suggestions.append(f"{label} (estimated {alt_needed} GB)")
        if not suggestions:
            min_cfg = load.model_copy(update={"dtype": DType.float16, "lazy_encoder": True, "lazy_decoder": True})
            floor = estimate(registry, min_cfg, job_type).total_gb
            suggestions.append(
                f"Use a worker with at least {round(floor / (1 - SAFETY_MARGIN), 1)} GB free GPU memory "
                f"(e.g. a rented GPU)."
            )

    return FitCheckResponse(
        fits=fits,
        estimated_gb=needed,
        available_gb=available,
        headroom_gb=round(available - needed, 3),
        breakdown=breakdown,
        warnings=warnings,
        suggestions=suggestions,
    )
