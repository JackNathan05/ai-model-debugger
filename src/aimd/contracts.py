"""Worker contract (ADR-001).

The API backend talks to a GPU worker only through these messages, so a worker on the
local PC and one on a rented cloud GPU are interchangeable. Every result carries
ReproMetadata so an experiment can be reproduced exactly (PRD §10.3).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, model_validator

from aimd.registry import DType

# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


class SoftwareVersions(BaseModel):
    python: str
    torch: str
    cuda: str | None = None
    transformers: str | None = None
    transformer_lens: str | None = None
    circuit_tracer: str | None = None


class WorkerCapabilities(BaseModel):
    """Sent by a worker when it connects, and refreshed on request."""

    worker_id: str
    address: str
    device_name: str
    compute_capability: tuple[int, int] | None = None
    total_memory_gb: float = Field(ge=0)
    free_memory_gb: float = Field(ge=0)
    host_ram_gb: float = Field(ge=0)
    native_bf16: bool
    loaded_model_id: str | None = None
    loaded_transcoder_set_id: str | None = None
    loaded_config: "LoadConfig | None" = Field(default=None, description="Exact configuration on the GPU, if any")
    loaded_memory_gb: float = Field(
        default=0.0, ge=0,
        description="GPU memory held by the loaded model and transcoders (torch reserved). The worker frees it "
                    "before loading a different configuration, so the fit-check counts it as available.",
    )
    reusable_memory_gb: float = Field(
        default=0.0, ge=0,
        description="Reserved but unused memory (torch reserved minus allocated): free for the next job's "
                    "working memory when the same configuration is reused.",
    )
    cached_assets: list[str] = Field(default_factory=list, description="Registry ids already downloaded")
    software: SoftwareVersions


# ---------------------------------------------------------------------------
# Load configuration and fit-check
# ---------------------------------------------------------------------------


class OffloadMode(str, Enum):
    none = "none"
    cpu = "cpu"
    disk = "disk"


class LoadConfig(BaseModel):
    """What to put on the worker. Validated against the registry before any job runs."""

    model_id: str
    transcoder_set_id: str
    dtype: DType = DType.float32
    lazy_encoder: bool = False
    lazy_decoder: bool = True
    offload: OffloadMode = OffloadMode.none


class JobType(str, Enum):
    generate = "generate"
    capture_activations = "capture_activations"
    extract_features = "extract_features"
    attribute = "attribute"
    intervene = "intervene"


class MemoryBreakdown(BaseModel):
    cuda_context_gb: float
    model_weights_gb: float
    transcoder_resident_gb: float
    workspace_gb: float

    @property
    def total_gb(self) -> float:
        return round(
            self.cuda_context_gb + self.model_weights_gb + self.transcoder_resident_gb + self.workspace_gb, 3
        )


WorkerCapabilities.model_rebuild()


class FitCheckRequest(BaseModel):
    load: LoadConfig
    job_type: JobType = JobType.attribute


class FitCheckResponse(BaseModel):
    fits: bool
    estimated_gb: float
    available_gb: float
    headroom_gb: float
    breakdown: MemoryBreakdown
    warnings: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list, description="Changes that would make it fit")


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


class ActivationComponent(str, Enum):
    """Components captured in the first release (ADR-001 decision 5)."""

    resid_pre = "resid_pre"
    mlp_in = "mlp_in"
    mlp_out = "mlp_out"
    attn_out = "attn_out"
    logits = "logits"


class GenerationSettings(BaseModel):
    max_new_tokens: int = Field(default=16, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int = 0


class GenerateParams(BaseModel):
    kind: Literal["generate"] = "generate"
    prompt: str
    generation: GenerationSettings = GenerationSettings()


class CaptureActivationsParams(BaseModel):
    kind: Literal["capture_activations"] = "capture_activations"
    prompt: str
    components: list[ActivationComponent] = Field(default_factory=lambda: list(ActivationComponent))
    layers: list[int] | None = Field(default=None, description="None = all layers")


class ExtractFeaturesParams(BaseModel):
    kind: Literal["extract_features"] = "extract_features"
    prompt: str
    layers: list[int] | None = None
    top_k_per_position: int = Field(default=64, ge=1)


class AttributeParams(BaseModel):
    kind: Literal["attribute"] = "attribute"
    prompt: str
    target_tokens: list[str] | None = Field(default=None, description="None = auto-select salient logits")
    target_token_ids: list[int] | None = Field(
        default=None,
        description="Output token ids to explain (e.g. picked from the top next-token predictions). "
                    "Combined with target_tokens; both None = auto-select salient logits",
    )
    max_n_logits: int = Field(default=10, ge=1)
    desired_logit_prob: float = Field(default=0.95, gt=0.0, le=1.0)
    batch_size: int = Field(default=64, ge=1)
    max_feature_nodes: int | None = Field(default=4096, ge=1)


class FeatureIntervention(BaseModel):
    layer: int = Field(ge=0)
    position: int = Field(ge=0)
    feature: int = Field(ge=0)
    value: float


class InterveneParams(BaseModel):
    kind: Literal["intervene"] = "intervene"
    prompt: str
    interventions: list[FeatureIntervention] = Field(min_length=1)
    freeze_attention: bool = True
    constrained_layers: tuple[int, int] | None = None
    generation: GenerationSettings | None = Field(default=None, description="None = single forward pass")


JobParams = Annotated[
    Union[GenerateParams, CaptureActivationsParams, ExtractFeaturesParams, AttributeParams, InterveneParams],
    Field(discriminator="kind"),
]


class JobRequest(BaseModel):
    experiment_id: str
    load: LoadConfig
    params: JobParams
    input_token_ids: list[int] | None = Field(
        default=None,
        description=(
            "Canonical token ids for this experiment (ADR-001 observation 6). None on the first job: "
            "the worker tokenizes once with ensure_tokenized and returns the ids in ReproMetadata; "
            "the backend stores them on the experiment and sends them with every later job. "
            "When set, the worker MUST use these ids and ignore params.prompt for tokenization."
        ),
    )


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class ErrorCode(str, Enum):
    unsupported_model = "unsupported_model"
    incompatible_assets = "incompatible_assets"
    does_not_fit = "does_not_fit"
    out_of_memory = "out_of_memory"
    gated_model_no_access = "gated_model_no_access"
    invalid_request = "invalid_request"
    not_found = "not_found"
    worker_lost_job = "worker_lost_job"
    worker_unavailable = "worker_unavailable"
    labeler_unavailable = "labeler_unavailable"
    internal = "internal"


class JobError(BaseModel):
    code: ErrorCode
    message: str = Field(description="Plain-language explanation shown to the user")
    hint: str | None = Field(default=None, description="What the user can do about it")


class ReproMetadata(BaseModel):
    """Everything needed to reproduce a result (PRD §10.3)."""

    model_id: str
    model_revision: str
    transcoder_set_id: str
    transcoder_revision: str
    dtype: DType
    lazy_encoder: bool
    lazy_decoder: bool
    offload: OffloadMode
    seed: int | None = None
    generation: GenerationSettings | None = None
    input_token_ids: list[int]
    tokenizer_repo: str
    software: SoftwareVersions
    worker_id: str
    device_name: str


# ---------------------------------------------------------------------------
# Job results (returned by GET /jobs/{id}/result on the worker, relayed by the API)
# ---------------------------------------------------------------------------


class TokenProb(BaseModel):
    token: str
    token_id: int
    prob: float


class GenerateResult(BaseModel):
    kind: Literal["generate"] = "generate"
    input_tokens: list[str]
    output_text: str
    output_token_ids: list[int]
    next_token_top_k: list[TokenProb] = Field(description="Top-k next-token distribution at the last input position")


class CaptureActivationsResult(BaseModel):
    kind: Literal["capture_activations"] = "capture_activations"
    storage_ref: str = Field(description="Path/URI of the Parquet file written by aimd.activations.write")
    index: dict = Field(description="aimd.activations.index() of the stored capture")


class ActiveFeature(BaseModel):
    layer: int
    position: int
    feature: int
    activation: float


class ExtractFeaturesResult(BaseModel):
    kind: Literal["extract_features"] = "extract_features"
    input_tokens: list[str]
    features: list[ActiveFeature] = Field(description="Top-k active features per position, all requested layers")


class GraphNode(BaseModel):
    id: str = Field(description="Stable id, e.g. 'f:L24:P5:87001', 'e:L3:P2', 't:P0', 'l:3681' (logit: vocab id)")
    kind: Literal["feature", "error", "token", "logit"]
    layer: int | None = None
    position: int | None = None
    feature: int | None = None
    label: str | None = None
    activation: float | None = None


class GraphEdge(BaseModel):
    source: str
    target: str
    weight: float = Field(description="Estimated attribution (NOT a validated causal effect)")


class AttributeResult(BaseModel):
    kind: Literal["attribute"] = "attribute"
    input_tokens: list[str]
    logit_targets: list[TokenProb]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    n_active_features: int
    pruning: dict = Field(description="How the full graph was reduced to these nodes/edges")
    storage_ref: str | None = Field(default=None, description="Full unpruned graph file, if saved")
    reserve: dict | None = Field(
        default=None,
        description="Worker -> API only: bounded 'reserve' of edges hidden from the displayed graph "
                    "(see aimd.api.graph_routes). The API stores it separately and drops it from the result",
    )


class InterveneResult(BaseModel):
    kind: Literal["intervene"] = "intervene"
    freeze_attention: bool
    baseline_top_k: list[TokenProb]
    modified_top_k: list[TokenProb]
    kl_divergence: float
    generated_text: str | None = None
    # Echoed from the params so a saved result says what was changed (the UI lists past interventions).
    interventions: list[FeatureIntervention] = Field(default_factory=list)
    generation: GenerationSettings | None = None


JobResult = Annotated[
    Union[GenerateResult, CaptureActivationsResult, ExtractFeaturesResult, AttributeResult, InterveneResult],
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# Experiments (owned by the API backend; persisted by aimd.storage)
# ---------------------------------------------------------------------------


class ValidationStatus(str, Enum):
    """Outcome of testing an experiment's hypothesis (PRD §9.5)."""

    untested = "untested"
    supported = "supported"
    refuted = "refuted"
    inconclusive = "inconclusive"


class ExperimentCreate(BaseModel):
    title: str | None = None
    prompt: str = Field(min_length=1)
    load: LoadConfig
    hypothesis: str | None = None
    expected_result: str | None = None
    observed_result: str | None = None
    validation_status: ValidationStatus = ValidationStatus.untested


class Experiment(BaseModel):
    id: str
    title: str | None = None
    prompt: str
    load: LoadConfig
    input_token_ids: list[int] | None = None
    created_at: datetime
    notes: str | None = None
    hypothesis: str | None = None
    expected_result: str | None = None
    observed_result: str | None = None
    validation_status: ValidationStatus = ValidationStatus.untested


class ExperimentUpdate(BaseModel):
    """Partial update (PATCH). Only fields present in the body are changed; a field sent as
    null is cleared. ``validation_status`` cannot be null, and the body must not be empty."""

    model_config = {"extra": "forbid"}

    title: str | None = None
    notes: str | None = None
    hypothesis: str | None = None
    expected_result: str | None = None
    observed_result: str | None = None
    validation_status: ValidationStatus | None = None

    @model_validator(mode="after")
    def _check(self) -> "ExperimentUpdate":
        if not self.model_fields_set:
            raise ValueError("the update is empty: send at least one field to change")
        if "validation_status" in self.model_fields_set and self.validation_status is None:
            raise ValueError("validation_status cannot be null")
        return self

    def changes(self) -> dict:
        """The fields that were set, as ``{name: value}``."""
        return {name: getattr(self, name) for name in self.model_fields_set}


class JobInfo(BaseModel):
    job_id: str
    experiment_id: str
    job_type: JobType
    status: JobStatus
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: JobError | None = None
    result_ref: str | None = Field(default=None, description="Storage reference for the result payload")
    repro: ReproMetadata | None = None
