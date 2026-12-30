"""Worker contract (ADR-001).

The API backend talks to a GPU worker only through these messages, so a worker on the
local PC and one on a rented cloud GPU are interchangeable. Every result carries
ReproMetadata so an experiment can be reproduced exactly (PRD §10.3).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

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


# Format of a saved job result. Raise it when a saved field changes meaning or goes away; adding
# an optional field does not need it. Results saved before 2026-12-24 have no version (format 1).
RESULT_SCHEMA_VERSION = 1


class JobType(str, Enum):
    generate = "generate"
    capture_activations = "capture_activations"
    extract_features = "extract_features"
    attribute = "attribute"
    intervene = "intervene"
    collect_firings = "collect_firings"
    circuit = "circuit"
    suggest = "suggest"
    alone = "alone"
    words = "words"
    swaps = "swaps"
    interact = "interact"
    heads = "heads"
    elsewhere = "elsewhere"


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
    resid_mid = "resid_mid"  # after attention, before the MLP's normalization: what Llama's features read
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


InterventionOp = Literal["suppress", "scale", "set", "patch"]
InterventionMode = Literal["frozen", "free"]
ControlMatch = Literal["close", "loose", "word"]


class PatchSource(BaseModel):
    """Where a patched value comes from (ADR-004): the same feature at another token of this
    prompt (experiment_id None), or at a token of another experiment's prompt."""

    experiment_id: str | None = None
    position: int = Field(ge=0)
    token_ids: list[int] | None = Field(
        default=None, description="API -> worker only: the source experiment's canonical token ids")


class FeatureIntervention(BaseModel):
    """Set one transcoder feature at one layer and token to an absolute target value (ADR-004).

    ``value`` is the target for op "set" and for legacy interventions (op None). For "suppress",
    "scale" and "patch" the worker computes the target (0, scale x the clean activation, the
    source's clean activation) and reports it in ``AppliedIntervention.intervention.value``; old
    saved results have only layer/position/feature/value."""

    layer: int = Field(ge=0)
    position: int = Field(ge=0)
    feature: int = Field(ge=0)
    value: float = 0.0
    op: InterventionOp | None = None
    scale: float | None = Field(default=None, ge=0.0)
    source: PatchSource | None = None

    @model_validator(mode="after")
    def _check(self) -> "FeatureIntervention":
        if self.op == "patch" and self.source is None:
            raise ValueError("a patch intervention needs a source")
        if self.op == "scale" and self.scale is None:
            raise ValueError("a scale intervention needs a scale factor")
        return self


class FeatureSite(BaseModel):
    """One feature at one word."""

    layer: int = Field(ge=0)
    position: int = Field(ge=0)
    feature: int = Field(ge=0)


class InterveneParams(BaseModel):
    kind: Literal["intervene"] = "intervene"
    prompt: str
    interventions: list[FeatureIntervention] = Field(min_length=1, max_length=64)
    freeze_attention: bool = Field(default=True, description="Legacy single-mode flag; used when modes is None")
    modes: list[InterventionMode] | None = Field(
        default=None, description="Attention modes to run (ADR-004 default: both). None = legacy: one run "
                                  "with freeze_attention")
    constrained_layers: tuple[int, int] | None = None
    generation: GenerationSettings | None = Field(default=None, description="None = single forward pass")
    generation_modes: list[InterventionMode] = Field(
        default_factory=lambda: ["free"],
        description="Which modes also generate text (frozen generation is ~25 s per token on the dev GPU)")
    target_token_id: int | None = Field(
        default=None, description="Token whose probability change is measured; None = baseline top-1")
    controls: int = Field(default=0, ge=0, le=20, description="Matched random control runs (ADR-004 uses 10)")
    control_seed: int = 0
    capture_changes: bool = Field(default=True, description="Report the downstream features that changed most")
    reproduces_job_id: str | None = Field(default=None, description="Set by POST /api/jobs/{id}/reproduce")
    circuit_job_id: str | None = Field(
        default=None, description="The candidate circuit this tests (ADR-008): its features, all switched off")
    control_match: ControlMatch = Field(
        default="close", description="'word': at the tested word, up to 2 layers away (ADR-010 Amendment 4). 'close': same layer, any word (before it). "
                                     "'loose': whole circuits (ADR-008 decision 9). The API sets it for new runs")
    control_graph_job_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]+$",
        description="A graph of this prompt: the 10 features it rates highest for the target are not used as controls "
                    "(ADR-010 Amendment 2)")
    watch: list[FeatureSite] = Field(
        default_factory=list, max_length=20,
        description="Features whose activation is recorded in every run, the controls included (ADR-009)")


class FeatureRef(BaseModel):
    layer: int = Field(ge=0)
    feature: int = Field(ge=0)


class CircuitParams(BaseModel):
    """Find a candidate circuit in a saved attribution graph (ADR-008). Does not load the model."""

    kind: Literal["circuit"] = "circuit"
    prompt: str
    graph_job_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", description="The attribute job whose graph is searched")
    target_token_id: int | None = Field(default=None, description="None = the graph's most likely output token")
    size: int = Field(default=20, ge=1, le=64, description="Features in the circuit (one intervention job takes 64)")
    exclude_broad: bool = Field(default=False, description="Leave out features that fire on over 1% of all text")
    exclude: list[FeatureRef] = Field(
        default_factory=list, max_length=1000,
        description="Features to leave out at every word: those of the circuits already found, to get an alternative")
    broad: list[FeatureRef] | None = Field(
        default=None, description="API -> worker only: the feature set's broad features; None = not known")
    input_tokens: list[str] | None = Field(default=None, description="API -> worker only: the graph's tokens as text")


class ActiveFeature(BaseModel):
    layer: int
    position: int
    feature: int
    activation: float


class SuggestParams(BaseModel):
    """Read from a saved graph what experiments could test (ADR-009). Does not load the model or change anything."""

    kind: Literal["suggest"] = "suggest"
    prompt: str
    graph_job_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", description="The attribute job whose graph is read")
    target_token_id: int | None = Field(default=None, description="None = the graph's most likely output token")
    input_tokens: list[str] | None = Field(default=None, description="API -> worker only: the graph's tokens as text")
    circuit_job_id: str | None = Field(default=None, description="API -> worker only: the saved circuit to suggest a test of")
    circuit: list[FeatureRef] | None = Field(default=None, description="API -> worker only: that circuit's features")
    other_experiment_id: str | None = Field(
        default=None, description="API -> worker only: another prompt with the same output token")
    other_graph_job_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$",
                                           description="API -> worker only: that prompt's graph")
    swap_experiment_id: str | None = Field(
        default=None, description="API -> worker only: a prompt of the same shape whose circuit could be put in here")
    swap_circuit_job_id: str | None = Field(default=None, description="API -> worker only: that circuit")
    swap_graph_job_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$", description="API -> worker only: its graph")
    swap_circuit: list[ActiveFeature] | None = Field(default=None, description="API -> worker only: its features there")


class AloneParams(BaseModel):
    """Is a circuit enough? Every other active feature is switched off (ADR-016 decision 1)."""

    kind: Literal["alone"] = "alone"
    prompt: str
    features: list[FeatureSite] = Field(min_length=1, max_length=64)
    target_token_id: int | None = None
    modes: list[InterventionMode] = Field(default_factory=lambda: ["free", "frozen"])
    controls: int = Field(default=10, ge=0, le=20)
    control_seed: int = 0
    circuit_job_id: str | None = None


class InteractParams(BaseModel):
    """Do two groups of features do more, or less, together than apart? (ADR-016 decisions 2 and 3)"""

    kind: Literal["interact"] = "interact"
    prompt: str
    a: list[FeatureSite] = Field(min_length=1, max_length=32)
    b: list[FeatureSite] = Field(min_length=1, max_length=32)
    target_token_id: int | None = None
    modes: list[InterventionMode] = Field(default_factory=lambda: ["free", "frozen"])
    controls: int = Field(default=10, ge=0, le=20)
    control_seed: int = 0


class HeadsParams(BaseModel):
    """Which attention heads carry the connection from a feature to the answer? (ADR-016 decision 4)"""

    kind: Literal["heads"] = "heads"
    prompt: str
    feature: FeatureSite
    target_token_id: int | None = None
    top: int = Field(default=5, ge=1, le=10, description="How many of the strongest heads are also tested in the model")
    controls: int = Field(default=5, ge=0, le=20, description="Heads picked at random for comparison")
    control_seed: int = 0


class ElsewhereParams(BaseModel):
    """Both tests of a circuit, on its own prompt and on others of the same kind (ADR-016 decision 6). On another prompt the same features are used at every
    word at which they are active, and the answer is the model's most likely next word there."""

    kind: Literal["elsewhere"] = "elsewhere"
    prompt: str
    features: list[FeatureSite] = Field(min_length=1, max_length=64)
    target_token_id: int | None = None
    others: list[str] = Field(default_factory=list, max_length=10)
    controls: int = Field(default=10, ge=0, le=20)
    control_seed: int = 0
    circuit_job_id: str | None = None


class WordsParams(BaseModel):
    """Which words of the prompt does the answer depend on? (ADR-017 decision 1.) At each word, the features the graph finds most important there are
    switched off together. The words are split at spaces, so that models that cut text differently can be compared."""

    kind: Literal["words"] = "words"
    prompt: str
    graph_job_id: str
    target_token_id: int | None = None
    per_piece: int = Field(default=10, ge=1, le=64, description="Features switched off for each piece of a word")


class SwapGroup(BaseModel):
    prompt: str
    others: list[str] = Field(min_length=1, max_length=20, description="Versions of the prompt, or other prompts")


class SwapsParams(BaseModel):
    """How likely is the same answer when the text changes? (ADR-019.) One plain pass per text, nothing is switched off."""

    kind: Literal["swaps"] = "swaps"
    prompt: str
    groups: list[SwapGroup] = Field(min_length=1, max_length=10)
    target_token_id: int | None = Field(default=None, description="None: for each group the most likely next word of its first text")


class CollectFiringsParams(BaseModel):
    """Find every place chosen features fire on the dictionary's texts (ADR-007). It has no prompt:
    the API sends the texts' token ids, because the worker may be on a machine without them."""

    kind: Literal["collect_firings"] = "collect_firings"
    features: list[FeatureRef] = Field(min_length=1, max_length=64)
    contexts: list[list[int]] = Field(min_length=1, description="Token ids, all the same length; position 0 is "
                                                                "the prefix token, where features never count")
    batch_size: int = Field(default=16, ge=1, le=256)


JobParams = Annotated[
    Union[GenerateParams, CaptureActivationsParams, ExtractFeaturesParams, AttributeParams, InterveneParams,
          CollectFiringsParams, CircuitParams, SuggestParams, AloneParams, InteractParams, HeadsParams, ElsewhereParams, WordsParams, SwapsParams],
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
    search_unavailable = "search_unavailable"
    limit_reached = "limit_reached"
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


class ActivationChange(BaseModel):
    layer: int
    position: int
    feature: int
    before: float
    after: float


class AppliedIntervention(BaseModel):
    """One intervention as it was applied, with what it changed (PRD 9.4)."""

    intervention: FeatureIntervention
    original_activation: float
    location: str = Field(description="e.g. 'MLP output, layer 17, token 9'")
    reference_max: float | None = Field(default=None, description="API: the feature's corpus maximum")
    out_of_range: bool = Field(default=False, description="API: negative, or above reference_max")


class InterventionRun(BaseModel):
    mode: InterventionMode
    baseline_top_k: list[TokenProb]
    modified_top_k: list[TokenProb]
    kl_divergence: float
    target_prob_before: float
    target_prob_after: float
    delta_target_prob: float
    generated_text: str | None = None
    changed_features: list[ActivationChange] = Field(
        default_factory=list, description="Up to 20 non-intervened features whose activation changed most")
    watched: list[ActivationChange] = Field(default_factory=list, description="The features asked for in params.watch")
    seconds: float | None = None


class ControlRun(BaseModel):
    """The same relative change applied to random features matched to the targets (free mode)."""

    interventions: list[FeatureIntervention]
    original_activations: list[float]
    delta_target_prob: float
    kl_divergence: float
    watched: list[ActivationChange] = Field(default_factory=list, description="The same features as in the runs")


class ControlQuality(BaseModel):
    """How alike the controls of a whole circuit are to it (ADR-008 decision 9)."""

    within_half: float = Field(description="Share of control features with an activation within 50% of the one they replace")
    same_layer: float = Field(description="Share of control features in the same layer as the one they replace")
    total_activation: float = Field(description="Median over controls: summed activation, as a share of the circuit's")


class Evidence(BaseModel):
    """ADR-004 decision 7. Filled in by the API (it has the graphs and the dictionary)."""

    level: int = Field(ge=0, le=3)
    label: str
    reasons: list[str] = Field(default_factory=list)
    graph_direction: Literal["agrees", "disagrees", "not_in_graph", "no_graph"] = "no_graph"
    controls_beaten: int | None = None
    controls_run: int = 0
    thresholds: dict[str, float] = Field(default_factory=dict)


class Reproduction(BaseModel):
    of_job_id: str
    max_abs_diff: float
    matches: bool
    tolerance: float = 1e-4


class InterveneResult(BaseModel):
    kind: Literal["intervene"] = "intervene"
    # Legacy single-run fields: filled from the first run so old clients keep working.
    freeze_attention: bool
    baseline_top_k: list[TokenProb]
    modified_top_k: list[TokenProb]
    kl_divergence: float
    generated_text: str | None = None
    # Echoed from the params so a saved result says what was changed (the UI lists past interventions).
    interventions: list[FeatureIntervention] = Field(default_factory=list)
    generation: GenerationSettings | None = None
    # ADR-004 (absent on results saved before 2026-12-15).
    target_token: TokenProb | None = Field(default=None, description="Measured token, with its baseline prob")
    runs: list[InterventionRun] | None = None
    applied: list[AppliedIntervention] | None = None
    controls: list[ControlRun] | None = None
    controls_note: str | None = Field(default=None, description="Why fewer controls ran than asked, if so")
    controls_left_out: list[FeatureSite] | None = Field(
        default=None, description="Similar features not used as controls because the graph rates them highest; None = none were ruled out")
    control_match: ControlMatch = "close"
    control_quality: ControlQuality | None = Field(default=None, description="Only for control_match 'loose'")
    circuit_job_id: str | None = Field(default=None, description="The candidate circuit this tested")
    out_of_range: bool = False
    evidence: Evidence | None = None
    reproduction: Reproduction | None = None


class FeatureFirings(BaseModel):
    layer: int
    feature: int
    firings: list[tuple[int, int, float]] = Field(
        description="(context index, token position including the prefix token, activation)")


class CollectFiringsResult(BaseModel):
    kind: Literal["collect_firings"] = "collect_firings"
    n_contexts: int
    features: list[FeatureFirings]


class CircuitFeature(BaseModel):
    id: str
    layer: int
    position: int
    feature: int
    activation: float
    importance: float = Field(description="Throughput: share of the explained influence that passes through it")
    influence: float = Field(description="Share of everything that drives the output that passes through it")
    traceable: float = Field(description="Share of its own input that features trace back to the words")
    net: float = Field(description="Influence with signs kept: above 0 it raises the output, below 0 it lowers it")
    direct: float = Field(description="Edge weight straight to the output")
    times_typical: float | None = Field(default=None, description="Influence / median influence in this graph")
    broad: bool | None = Field(default=None, description="Fires on over 1% of all text; None = not known")


class CircuitGroup(BaseModel):
    """Circuit features at one word with similar connections. A single feature is a group of one."""

    position: int
    members: list[str] = Field(description="Feature ids, most important first")
    importance: float = Field(description="Share of the explained influence that passes through any member")


class CircuitPathway(BaseModel):
    nodes: list[str] = Field(description="Node ids from the input word to the output")
    weights: list[float] = Field(description="The weight of each connection along it")
    share: float = Field(description="Of the explained influence")
    sign: Literal[-1, 1] = Field(description="-1 = pushes the output down")
    n_features: int = Field(description="0 = straight from a word to the output, 1 = a short cut through one feature")
    in_circuit: bool


class CircuitResult(BaseModel):
    """A candidate circuit: an estimate from the graph, not evidence that it matters (ADR-008)."""

    kind: Literal["circuit"] = "circuit"
    graph_job_id: str
    input_tokens: list[str]
    target: TokenProb
    size: int
    exclude_broad: bool = False
    excluded: list[FeatureRef] = Field(default_factory=list)
    features: list[CircuitFeature] = Field(description="Most important first")
    groups: list[CircuitGroup]
    edges: list[GraphEdge] = Field(description="Among the circuit, the words and the output, strongest first")
    n_edges: int
    pathways: list[CircuitPathway] = Field(description="The strongest in the whole graph and inside the circuit")
    share_carried: float = Field(description="Of the explained influence, including what goes straight from a word")
    share_direct: float = Field(description="Of the explained influence: straight from a word to the output")
    share_unexplained: float = Field(description="Of everything that drives the output: passes through error nodes")
    replacement_score: float | None = None
    completeness_score: float | None = None
    n_graph_features: int
    n_broad: int | None = None
    method: str
    group_similarity: float


class SuggestedSite(FeatureSite):
    activation: float
    close_controls: int = Field(description="Other active features a control run could use instead (ADR-004)")
    fair_controls: int | None = Field(
        default=None, description="The same without the 10 features the graph rates highest; None = searched before Amendment 2")


class SuggestLink(FeatureSite):
    """A later feature B that a candidate A feeds."""

    activation: float
    weight: float = Field(description="Signed: positive means A pushes B up")
    input_share: float = Field(description="A's share of B's whole input")
    close_controls: int | None = Field(default=None, description="Of A: features at its word, in layers before B, that a control run could use")


class SuggestCandidate(SuggestedSite):
    rank: int = Field(description="1 = carries the most of the graph's influence on this output")
    share: float = Field(description="Of the explained influence: passes through this feature (as in ADR-008)")
    net: float
    direct: float = Field(description="The graph's edge straight to the output")
    direct_share: float = Field(description="Of its influence on the output: goes there directly")
    feeds: list[SuggestLink] = Field(description="Later features that carry most of its indirect influence")
    feeds_share: float = Field(description="Of its indirect influence: passes through ``feeds``")
    supplies: list[SuggestLink] = Field(description="Other candidates it supplies at least 5% of the input of")
    other_words: list[SuggestedSite] = Field(description="The same feature at other words")


class SuggestResult(BaseModel):
    """What a graph offers for testing: estimates used to order suggestions, never evidence (ADR-009)."""

    kind: Literal["suggest"] = "suggest"
    graph_job_id: str
    input_tokens: list[str]
    target: TokenProb
    is_top: bool = Field(description="Whether the target is the graph's most likely output")
    candidates: list[SuggestCandidate]
    n_graph_features: int
    circuit_job_id: str | None = None
    other_experiment_id: str | None = None
    other_matches: list[ActiveFeature] | None = Field(
        default=None, description="The circuit's features where they are active in the other prompt; None = not checked")
    swap_experiment_id: str | None = None
    swap_circuit_job_id: str | None = None
    swap_sets: list[list[ActiveFeature]] | None = Field(default=None, description=(
        "Random sets of that prompt's other active features, matched loosely to its circuit; None = its graph file is not here"))
    swap_quality: ControlQuality | None = None


class AloneRun(BaseModel):
    mode: InterventionMode
    prob_full: float = Field(description="Of the answer, in the unchanged model")
    prob_empty: float = Field(description="With every active feature switched off")
    prob_alone: float = Field(description="With every active feature switched off except the circuit")
    share: float | None = Field(description="Of the log-odds all features together give the answer, what the circuit keeps. None = they give too little to divide by")
    control_probs: list[float] = Field(default_factory=list)
    control_shares: list[float | None] = Field(default_factory=list)


class AloneResult(BaseModel):
    kind: Literal["alone"] = "alone"
    target: TokenProb
    features: list[FeatureSite]
    n_active: int = Field(description="Active features on this prompt, over all words and layers")
    runs: list[AloneRun]
    controls_note: str | None = None
    control_quality: ControlQuality | None = None
    circuit_job_id: str | None = None


class PromptTest(BaseModel):
    prompt: str
    target: TokenProb
    n_features: int = Field(description="Of the circuit's features, how many places they are active at here")
    moved: dict[str, float] = Field(default_factory=dict, description="Change of the answer with the circuit off, by attention mode")
    half: float = 0.0
    random_moved: list[float] = Field(default_factory=list)
    alone: AloneResult | None = None


class ElsewhereResult(BaseModel):
    kind: Literal["elsewhere"] = "elsewhere"
    target: TokenProb
    features: list[FeatureSite]
    prompts: list[PromptTest] = Field(description="The circuit's own prompt first")
    circuit_job_id: str | None = None


class InteractRun(BaseModel):
    mode: InterventionMode
    prob_before: float
    prob_a: float = Field(description="With A switched off")
    prob_b: float
    prob_both: float
    extra_log_odds: float = Field(description="Both off, beyond the sum of the two single effects")
    extra_points: float = Field(description="The same as a change of the answer's probability")


class InteractResult(BaseModel):
    kind: Literal["interact"] = "interact"
    target: TokenProb
    a: list[FeatureSite]
    b: list[FeatureSite]
    runs: list[InteractRun]
    controls: list[InteractRun] = Field(description="Similar groups, with attention free")
    controls_note: str | None = None
    control_quality: ControlQuality | None = None


class HeadShare(BaseModel):
    layer: int
    head: int
    amount: float = Field(description="Of the connection: the part that first goes through this head (an estimate with attention held fixed)")
    to_position: int = Field(description="The word it mostly carries it to")
    attention: float = Field(description="How much that word looks at the feature's word through this head")


class HeadHold(BaseModel):
    layer: int
    head: int
    random: bool = Field(description="Picked at random for comparison")
    moved_attention_held: float = Field(description="Change of the answer when the feature is off and this head looks where it normally looks")
    moved_output_held: float = Field(description="Change of the answer when the feature is off and this head passes on what it normally does")


class WordEffect(BaseModel):
    text: str
    positions: list[int]
    n_features: int
    moved: dict[str, float] = Field(description="Change of the answer's chance when they are switched off, by mode")
    features: list[FeatureSite] = Field(default_factory=list, description="Those switched off, most important first")


class WordsResult(BaseModel):
    kind: Literal["words"] = "words"
    target: TokenProb
    words: list[WordEffect]
    per_piece: int
    graph_job_id: str


class SwapProb(BaseModel):
    prompt: str
    prob: float


class SwapGroupResult(BaseModel):
    prompt: str
    target: TokenProb
    prob: float
    others: list[SwapProb]


class SwapsResult(BaseModel):
    kind: Literal["swaps"] = "swaps"
    groups: list[SwapGroupResult]


class HeadsResult(BaseModel):
    kind: Literal["heads"] = "heads"
    target: TokenProb
    feature: FeatureSite
    activation: float
    total: float = Field(description="The whole connection, as in the graph")
    straight: float = Field(description="The part that goes through no head")
    heads: list[HeadShare]
    n_heads: int
    rest: float = Field(description="The part of all heads that are not listed")
    moved: float = Field(description="Measured: change of the answer when the feature is switched off, attention free")
    holds: list[HeadHold]


JobResult = Annotated[
    Union[GenerateResult, CaptureActivationsResult, ExtractFeaturesResult, AttributeResult, InterveneResult,
          CollectFiringsResult, CircuitResult, SuggestResult, AloneResult, InteractResult, HeadsResult, ElsewhereResult, WordsResult, SwapsResult],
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
    project_id: str | None = Field(default=None, description="The project it goes into (ADR-012); None = not in a project")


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
    investigation_id: str | None = Field(default=None, description="The investigation that started it (ADR-011); None = a person did")
    project_id: str | None = None
    from_file: bool = Field(default=False, description="Came with an opened project file (ADR-012): it can be read, not changed")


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


# ---------------------------------------------------------------------------
# Planned experiments (ADR-009; owned by the API backend)
# ---------------------------------------------------------------------------

PlanTemplate = Literal["needed", "circuit", "contributes", "direct", "two_prompts", "unexpected", "amplify",
                       "together", "swap", "across"]
PlanStatus = Literal["suggested", "approved", "dismissed", "known"]


class PlanFeature(FeatureSite):
    word: str
    label: str | None = None
    label_status: str | None = Field(default=None, description="How far the label can be trusted (ADR-007)")
    broad: bool | None = Field(default=None, description="Fires on over 1% of all text; None = not known")


class PlanTest(BaseModel):
    """One intervention job, exactly as it will run."""

    name: str
    experiment_id: str
    params: InterveneParams
    target: TokenProb | None = Field(default=None, description="When it differs from the plan's: that prompt's own answer")


class PlanPrediction(BaseModel):
    direction: Literal["up", "down"]
    min_change: float = Field(gt=0, le=1, description="Of the probability, or of B's normal value for 'contributes'")
    beats_controls: bool = True
    text: str


class PlanChecks(BaseModel):
    close_controls: int | None = Field(description="Available controls, None for a whole circuit (loosely matched)")
    can_reach_level_2: bool
    broad: int | None = Field(description="How many of the switched-off features are broad; None = not known")
    in_range: bool | None = Field(description="Whether the values used occur on real text; None = not known")
    estimated_seconds: int
    notes: list[str] = Field(default_factory=list)


class PlanReason(BaseModel):
    """Why it was suggested: an estimate from the graph. It only orders the list and is never evidence."""

    share: float
    rank: int | None = None
    text: str


class PlanSpec(BaseModel):
    """What an experiment tests, fixed before it runs (ADR-009). Locked once approved."""

    graph_job_id: str
    suggest_job_id: str
    template: PlanTemplate
    template_version: int = 1  # 2: has a verdict (ADR-010). 3: Amendment 1. 4: Amendment 2. 5: Amendment 3. 6: Amendment 4. 7: Amendment 5
    hypothesis: str
    features: list[PlanFeature]
    tests: list[PlanTest] = Field(min_length=1, max_length=10)
    confirm: list[PlanTest] = Field(default_factory=list, description=(
        "The same changes at half strength, one for each of the first tests. Each runs only if its test passed (ADR-010). "
        "'swap' adds what is put in to compare with: random sets from the source prompt (before version 4, other circuits)"))
    source_experiment_id: str | None = Field(default=None, description="'swap': the prompt whose circuit is put in")
    min_controls: int = Field(default=10, ge=1, description="Similar features each test must be compared with ('across': fewer)")
    target: TokenProb
    baseline: TokenProb | None = Field(default=None, description="The graph's own answer, when the target is another token")
    absent: list[str] = Field(default_factory=list, description="'across': prompts whose graph does not contain the feature")
    watch: list[PlanFeature] = Field(default_factory=list)
    prediction: PlanPrediction
    if_not: str
    rival: str
    rival_ruled_out: str = Field(description="Whether this test can rule the rival explanation out")
    why_suggested: PlanReason
    model_check: Literal["checked", "runs", "not_checked"] | None = Field(default=None, description=(
        "What the check of ADR-014 had found for this model when the test was suggested. Anything but 'checked' caps the verdict; None = from before that check"))
    checks: PlanChecks


class ExperimentPlan(BaseModel):
    id: str
    experiment_id: str
    created_at: datetime
    status: PlanStatus
    spec: PlanSpec
    fingerprint: str = Field(description="Of the whole specification: approving names the version that was read")
    test_key: str = Field(description="The same for plans that would run the same test")
    approved_at: datetime | None = None
    job_ids: list[str] = Field(default_factory=list)
    confirm_job_ids: list[str] = Field(default_factory=list, description="By place in spec.confirm; '' = not started")

    @field_validator("confirm_job_ids", mode="before")
    @classmethod
    def _saved_before_verdicts(cls, v: object) -> object:
        return [] if v is None else v


# ---------------------------------------------------------------------------
# Investigations (ADR-011; owned by the API backend)
# ---------------------------------------------------------------------------


class InvestigationLimits(BaseModel):
    """Fixed when the setup is approved. Reaching one ends the work with a report."""

    model_config = {"extra": "forbid"}

    tests: int = Field(default=8, ge=1, le=30)
    jobs: int = Field(default=60, ge=5, le=200)
    minutes: int = Field(default=60, ge=1, le=600, description="Time the worker spends on its jobs")
    prompts: int = Field(default=10, ge=1, le=10)
    questions: int = Field(default=25, ge=3, le=60, description="Questions to Claude")


class Explanation(BaseModel):
    """One of the competing explanations (ADR-019 decision 2)."""

    model_config = {"extra": "forbid"}

    id: str = Field(default="", max_length=10)
    kind: Literal["feature", "route", "words", "attention", "habit"]
    words: list[int] = Field(default_factory=list, max_length=20, description="words: which words of the prompt, split at spaces, from 0")
    features: list[FeatureSite] = Field(default_factory=list, max_length=20, description="feature: every word it is used at. route: first and last. attention: one")
    text: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _fits(self) -> "Explanation":
        need = {"feature": (0, 1), "route": (0, 2), "attention": (0, 1), "words": (1, 0), "habit": (0, 0)}[self.kind]
        if len(self.features) < need[1] or len(self.words) < need[0] or (self.kind == "habit" and (self.words or self.features)):
            raise ValueError(f"an explanation of kind {self.kind} does not have the parts it needs")
        return self


class InvestigationSetup(BaseModel):
    """What is investigated. Locked once the user approves it."""

    model_config = {"extra": "forbid"}

    prompt: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=200, description="The output to explain, with its leading space if it has one")
    load: LoadConfig
    criterion: str = Field(min_length=1, max_length=1000, description="What would count as an answer, written before any test")
    limits: InvestigationLimits = InvestigationLimits()
    unattended: bool = Field(default=False, description="The user approved every test within the limits in advance (ADR-011 step 4)")
    fits_question: bool | None = Field(default=None, description="Whether finding what this answer depends on would answer the question, said by "
                                       "the user before any test (ADR-013). None: from before this was asked")
    other_prompts: list[str] = Field(default=[], max_length=10, description="unattended: prompts the user approved for a check on other prompts")
    compare: bool = Field(default=False, description="Test competing explanations against each other (ADR-019) instead of one idea after another")
    explanations: list[Explanation] = Field(default=[], max_length=3, description="compare: chosen before the start. Empty: chosen after the graph is built")


InvestigationStatus = Literal["running", "waiting", "paused", "stopped", "finished"]
Chooser = Literal["rule", "claude", "replay"]


class Investigation(BaseModel):
    id: str
    created_at: datetime
    question: str
    chooser: Chooser
    share_saved: bool = Field(default=False, description="Claude may also see prompts of earlier experiments")
    status: InvestigationStatus
    waiting: dict | None = Field(default=None, description="What the user is asked: {kind, step, ...}")
    message: str | None = Field(default=None, description="Why it is paused")
    hint: str | None = None
    setup: InvestigationSetup | None = None
    experiment_id: str | None = None
    conclusion: dict | None = None
    replay_of: str | None = None
    finished_at: datetime | None = None
    project_id: str | None = None
    from_file: bool = False


class InvestigationStep(BaseModel):
    """One line of the record. Steps are only ever added."""

    n: int
    created_at: datetime
    kind: str
    data: dict


# ---------------------------------------------------------------------------
# Projects and notes (ADR-012; owned by the API backend)
# ---------------------------------------------------------------------------


class FileOrigin(BaseModel):
    """The project file a project was opened from."""

    contents: str = Field(description="Checksum of the contents, the same number its report shows")
    exported_at: datetime
    opened_at: datetime


class ProjectCreate(BaseModel):
    model_config = {"extra": "forbid"}

    title: str = Field(min_length=1, max_length=200)
    question: str = Field(default="", max_length=2000)
    findings: str = Field(default="", max_length=20000, description="What the user concludes, in their own words")


class Project(ProjectCreate):
    id: str
    created_at: datetime
    findings_at: datetime | None = Field(default=None, description="When the findings were last changed")
    from_file: FileOrigin | None = None


class ProjectUpdate(BaseModel):
    """Only the fields present change."""

    model_config = {"extra": "forbid"}

    title: str | None = Field(default=None, min_length=1, max_length=200)
    question: str | None = Field(default=None, max_length=2000)
    findings: str | None = Field(default=None, max_length=20000)


NoteTarget = Literal["project", "investigation", "experiment", "graph", "feature", "circuit"]


class NoteCreate(BaseModel):
    model_config = {"extra": "forbid"}

    target: NoteTarget
    target_id: str = Field(min_length=1, max_length=300, description=(
        "The id of the project, investigation or experiment, the job id of the graph or circuit, or '<set>/<layer>/<feature>'"))
    project_id: str | None = Field(default=None, description="A note on a feature belongs to one project; for the others the app knows it")
    text: str = Field(min_length=1, max_length=20000)


class Note(NoteCreate):
    """Written by the user. Never evidence, and never sent to Claude."""

    id: str
    created_at: datetime
    updated_at: datetime
    from_file: bool = False
