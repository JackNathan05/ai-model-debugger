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

// Other JobParams variants (capture_activations, extract_features, attribute, intervene)
// are added when the UI grows panels for them.
export type JobParams = GenerateParams;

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

/** Results of job kinds the UI does not render yet are kept opaque. */
export interface OtherResult {
  kind: Exclude<JobType, "generate">;
  [key: string]: unknown;
}

export type JobResult = GenerateResult | OtherResult;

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
}

export interface ExperimentDetail {
  experiment: Experiment;
  jobs: JobInfo[];
}

export const TERMINAL_STATUSES: readonly JobStatus[] = ["succeeded", "failed", "cancelled"];
