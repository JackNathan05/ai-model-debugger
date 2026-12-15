// TypeScript mirrors of the Pydantic models in src/aimd/contracts.py and src/aimd/registry.py.
// Only the shapes the UI uses are mirrored. Datetimes arrive as ISO 8601 strings.

export type DType = "float32" | "float16" | "bfloat16";
export type ModelRole = "development" | "reference";
export type OffloadMode = "none" | "cpu" | "disk";

export type JobType = "generate" | "capture_activations" | "extract_features" | "attribute" | "intervene";
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export type ErrorCode =
  | "unsupported_model"
  | "incompatible_assets"
  | "does_not_fit"
  | "out_of_memory"
  | "gated_model_no_access"
  | "invalid_request"
  | "not_found"
  | "worker_lost_job"
  | "worker_unavailable"
  | "labeler_unavailable"
  | "internal";

// ---- Registry ------------------------------------------------------------

export interface ModelSpec {
  id: string;
  display_name: string;
  hf_repo: string;
  revision: string;
  architecture: string;
  backend: string;
  role: ModelRole;
  gated: boolean;
  n_params: number;
  n_layers: number;
  d_model: number;
  d_mlp: number;
  vocab_size: number;
  native_dtype: DType;
}

export interface TranscoderSetSpec {
  id: string;
  model_id: string;
  hf_repo: string;
  revision: string;
  circuit_tracer_ref: string;
  kind: string;
  n_layers: number;
  d_model: number;
  width: number;
  stored_dtype: DType;
  has_skip: boolean;
  download_gb: number;
  feature_input_hook: string;
  feature_output_hook: string;
}

export interface ModelsResponse {
  models: ModelSpec[];
  transcoder_sets: TranscoderSetSpec[];
}

// ---- Health / worker -----------------------------------------------------

export interface HealthResponse {
  status: "ok";
  worker: "ok" | "unavailable";
}

export interface SoftwareVersions {
  python: string;
  torch: string;
  cuda?: string | null;
  transformers?: string | null;
  transformer_lens?: string | null;
  circuit_tracer?: string | null;
}

// ---- Load configuration and fit-check ------------------------------------

export interface LoadConfig {
  model_id: string;
  transcoder_set_id: string;
  dtype: DType;
  lazy_encoder: boolean;
  lazy_decoder: boolean;
  offload: OffloadMode;
}

export interface FitCheckRequest {
  load: LoadConfig;
  job_type: JobType;
}

export interface MemoryBreakdown {
  cuda_context_gb: number;
  model_weights_gb: number;
  transcoder_resident_gb: number;
  workspace_gb: number;
}

export interface FitCheckResponse {
  fits: boolean;
  estimated_gb: number;
  available_gb: number;
  headroom_gb: number;
  breakdown: MemoryBreakdown;
  warnings: string[];
  suggestions: string[];
}

// ---- Jobs ----------------------------------------------------------------

export interface GenerationSettings {
  max_new_tokens: number;
  temperature: number;
  top_p: number;
  seed: number;
}

export interface GenerateParams {
  kind: "generate";
  prompt: string;
  generation: GenerationSettings;
}

/** Components the worker captures (contracts.ActivationComponent). */
export type ActivationComponent = "resid_pre" | "mlp_in" | "mlp_out" | "attn_out" | "logits";

export interface CaptureActivationsParams {
  kind: "capture_activations";
  prompt: string;
  components?: ActivationComponent[];
  layers?: number[] | null;
}

export interface ExtractFeaturesParams {
  kind: "extract_features";
  prompt: string;
  layers?: number[] | null;
  top_k_per_position?: number;
}

export interface AttributeParams {
  kind: "attribute";
  prompt: string;
  /** null = the worker picks the most likely next tokens (up to max_n_logits, desired_logit_prob). */
  target_tokens?: string[] | null;
  /** Output token ids to explain (picked from the top predictions); combined with target_tokens. */
  target_token_ids?: number[] | null;
  max_n_logits?: number;
  desired_logit_prob?: number;
  batch_size?: number;
  max_feature_nodes?: number | null;
}

/** Set one transcoder feature's activation at one token (contracts.FeatureIntervention). */
export interface FeatureIntervention {
  layer: number;
  position: number;
  feature: number;
  value: number;
}

export interface InterveneParams {
  kind: "intervene";
  prompt: string;
  interventions: FeatureIntervention[];
  /** Keep attention patterns as in the unmodified run (default true on the server). */
  freeze_attention?: boolean;
  /** Inclusive [start, end] layer range whose transcoder outputs are held fixed; null = none. */
  constrained_layers?: [number, number] | null;
  /** null = one forward pass (next-token probabilities only). */
  generation?: GenerationSettings | null;
}

export type JobParams = GenerateParams | CaptureActivationsParams | ExtractFeaturesParams | AttributeParams | InterveneParams;

export interface JobError {
  code: ErrorCode;
  message: string;
  hint?: string | null;
}

export interface ReproMetadata {
  model_id: string;
  model_revision: string;
  transcoder_set_id: string;
  transcoder_revision: string;
  dtype: DType;
  lazy_encoder: boolean;
  lazy_decoder: boolean;
  offload: OffloadMode;
  seed?: number | null;
  generation?: GenerationSettings | null;
  input_token_ids: number[];
  tokenizer_repo: string;
  software: SoftwareVersions;
  worker_id: string;
  device_name: string;
}

export interface JobInfo {
  job_id: string;
  experiment_id: string;
  job_type: JobType;
  status: JobStatus;
  progress: number;
  message?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: JobError | null;
  result_ref?: string | null;
  repro?: ReproMetadata | null;
}

export interface TokenProb {
  token: string;
  token_id: number;
  prob: number;
}

export interface GenerateResult {
  kind: "generate";
  input_tokens: string[];
  output_text: string;
  output_token_ids: number[];
  next_token_top_k: TokenProb[];
}

export interface CaptureActivationsResult {
  kind: "capture_activations";
  storage_ref: string;
  index: Record<string, unknown>;
}

/** One transcoder feature active at one token (contracts.ActiveFeature). */
export interface ActiveFeature {
  layer: number;
  position: number;
  feature: number;
  activation: number;
}

export interface ExtractFeaturesResult {
  kind: "extract_features";
  input_tokens: string[];
  features: ActiveFeature[];
}

export type GraphNodeKind = "feature" | "error" | "token" | "logit";

export interface GraphNode {
  /** Stable id: 'f:L24:P5:87001' (feature), 'e:L3:P2' (error), 't:P0' (token), 'l:<vocab id>' (logit). */
  id: string;
  kind: GraphNodeKind;
  layer?: number | null;
  position?: number | null;
  feature?: number | null;
  label?: string | null;
  activation?: number | null;
}

export interface GraphEdge {
  source: string;
  target: string;
  /** Estimated direct attribution. NOT a validated causal effect. */
  weight: number;
}

export interface AttributeResult {
  kind: "attribute";
  input_tokens: string[];
  logit_targets: TokenProb[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  n_active_features: number;
  /** How the full graph was reduced to these nodes and edges. */
  pruning: Record<string, unknown>;
  storage_ref?: string | null;
}

/** Results of job kinds the UI does not render yet are kept opaque. */
export interface OtherResult {
  kind: Exclude<JobType, "generate" | "capture_activations" | "extract_features" | "attribute" | "intervene">;
  [key: string]: unknown;
}

/** A real intervention on the model (a causal test), compared with the unmodified run. */
export interface InterveneResult {
  kind: "intervene";
  freeze_attention: boolean;
  baseline_top_k: TokenProb[];
  modified_top_k: TokenProb[];
  /** KL(baseline || modified) over the full next-token distribution, in nats. */
  kl_divergence: number;
  generated_text?: string | null;
  /** Echo of what was changed (absent in results saved before the echo was added). */
  interventions?: FeatureIntervention[];
  generation?: GenerationSettings | null;
}

export type JobResult =
  | GenerateResult
  | CaptureActivationsResult
  | ExtractFeaturesResult
  | AttributeResult
  | InterveneResult
  | OtherResult;

// ---- Activation inspector (GET /api/jobs/{id}/activations) ---------------

export interface ActivationQuery {
  component: ActivationComponent;
  layer?: number | null;
  positions?: number[] | null;
  /** Default on the server: true when layer is omitted, else false. */
  summary?: boolean | null;
}

export interface ActivationDim {
  dim: number;
  value: number;
}

export interface ActivationRow {
  layer: number;
  position: number;
  token: string;
  norm: number;
  mean: number;
  std: number;
  /** Top 16 dimensions by |value|. */
  top: ActivationDim[];
  /** Full vector; omitted when summary=true. */
  values?: number[];
}

export interface ActivationView {
  component: ActivationComponent;
  layers: number[];
  tokens: string[];
  rows: ActivationRow[];
}

// ---- Experiments ---------------------------------------------------------

export interface ExperimentCreate {
  title?: string | null;
  prompt: string;
  load: LoadConfig;
}

export interface Experiment {
  id: string;
  title?: string | null;
  prompt: string;
  load: LoadConfig;
  input_token_ids?: number[] | null;
  created_at: string;
  notes?: string | null;
  hypothesis?: string | null;
  expected_result?: string | null;
  observed_result?: string | null;
  validation_status?: ValidationStatus;
}

/** PRD 9.5: has the experiment's hypothesis held up? */
export type ValidationStatus = "untested" | "supported" | "refuted" | "inconclusive";

/** PATCH /api/experiments/{id}: send only the fields that change; null clears a text field. */
export interface ExperimentUpdate {
  title?: string | null;
  notes?: string | null;
  hypothesis?: string | null;
  expected_result?: string | null;
  observed_result?: string | null;
  validation_status?: ValidationStatus;
}

export interface ExperimentDetail {
  experiment: Experiment;
  jobs: JobInfo[];
}

export const TERMINAL_STATUSES: readonly JobStatus[] = ["succeeded", "failed", "cancelled"];

// ---- Feature dictionary (example texts and descriptions) -----------------

/** One corpus context where a feature fired strongly. tokens[position] is the token it fired on. */
export interface DictionaryExample {
  context: number;
  position: number;
  activation: number;
  tokens: string[];
}

/** A plain-language description of a feature. source "llm" means written by an external LLM (PRD 10.6). */
export interface FeatureLabel {
  layer: number;
  feature: number;
  label: string;
  explanation: string;
  confidence?: "low" | "medium" | "high";
  source?: string;
  model?: string;
  prompt_version?: string;
  created_at?: string;
}

export interface DictionaryFeature {
  layer: number;
  feature: number;
  max_activation: number;
  /** Fraction of corpus tokens it fires on. */
  frequency: number;
  examples: DictionaryExample[];
  label: FeatureLabel | null;
}
