// TypeScript mirrors of the Pydantic models in src/aimd/contracts.py and src/aimd/registry.py.
// Only the shapes the UI uses are mirrored. Datetimes arrive as ISO 8601 strings.

export type DType = "float32" | "float16" | "bfloat16";
export type ModelRole = "development" | "reference";
export type OffloadMode = "none" | "cpu" | "disk";

export type JobType = "generate" | "capture_activations" | "extract_features" | "attribute" | "intervene" | "circuit" | "suggest" | "alone" | "elsewhere" | "interact" | "heads";
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export type ErrorCode =
  | "unsupported_model"
  | "incompatible_assets"
  | "does_not_fit"
  | "out_of_memory"
  | "gated_model_no_access"
  | "invalid_request"
  | "not_found"
  | "worker_lost_job" | "limit_reached"
  | "worker_unavailable"
  | "labeler_unavailable"
  | "search_unavailable"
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
  /** The captured value its features read; null when the app does not capture it. */
  reads?: ActivationComponent | null;
  check?: ModelCheck;
  checked_on?: string | null;
  /** For a set trained here (ADR-015). */
  folder?: string | null;
  like?: string | null;
  problems?: string[];
}

/** What `aimd.dictionary.quality` measured for a feature set. Averages are over the layers. */
export interface FeatureQuality {
  date: string;
  words: number;
  average: { miss: number; kl: number; active: number; never: number; broad: number; steady: number | null; similar: number };
  all_replaced_kl?: number;
  replacement_score?: number;
  stable?: number | null;
  /** The layers trained twice, if not all of them. */
  stable_layers?: number[];
}

/** What the app's own check found for a model with this feature set (ADR-014). */
export type ModelCheck = "checked" | "runs" | "not_checked";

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
export type ActivationComponent = "resid_pre" | "resid_mid" | "mlp_in" | "mlp_out" | "attn_out" | "logits";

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

/** How an intervention chooses its target value (ADR-004 decision 2). */
export type InterventionOp = "suppress" | "scale" | "set" | "patch";
/** Attention mode of one run: "frozen" = attention patterns held at their original values; "free" = recomputed. */
export type AttentionMode = "frozen" | "free";

/**
 * Where a patched value comes from (contracts.PatchSource): the same feature at another token of this prompt
 * (experiment_id null) or at a token of another experiment's prompt.
 */
export interface PatchSource {
  experiment_id?: string | null;
  position: number;
  /** API -> worker only: the source experiment's canonical token ids (the API fills it in). */
  token_ids?: number[] | null;
}

/** Set one transcoder feature's activation at one token (contracts.FeatureIntervention). */
export interface FeatureIntervention {
  layer: number;
  position: number;
  feature: number;
  /** The absolute target actually applied (for "patch" the worker overwrites it with the source activation). */
  value: number;
  /** Absent on results saved before 2026-12-15. */
  op?: InterventionOp | null;
  /** Multiplier, for op "scale". */
  scale?: number | null;
  /** For op "patch". */
  source?: PatchSource | null;
}

export interface InterveneParams {
  kind: "intervene";
  prompt: string;
  interventions: FeatureIntervention[];
  /** Legacy single-mode flag; used only when modes is null. */
  freeze_attention?: boolean;
  /** Attention modes to run (ADR-004 default: both). null = legacy: one run with freeze_attention. */
  modes?: AttentionMode[] | null;
  /** Inclusive [start, end] layer range whose transcoder outputs are held fixed; null = none. */
  constrained_layers?: [number, number] | null;
  /** null = one forward pass (next-token probabilities only). */
  generation?: GenerationSettings | null;
  /** Which modes also generate text (frozen generation is very slow). Server default ["free"]. */
  generation_modes?: AttentionMode[];
  /** Token whose probability change is measured; null = the baseline's most likely token. */
  target_token_id?: number | null;
  /** Matched random control runs (ADR-004 uses 10). */
  controls?: number;
  control_seed?: number;
  /** Report the downstream features that changed most. */
  capture_changes?: boolean;
  /** Set by POST /api/jobs/{id}/reproduce. */
  reproduces_job_id?: string | null;
  /** The candidate circuit this tests: exactly its features, all suppressed (ADR-008). */
  circuit_job_id?: string | null;
}

/** Find a candidate circuit in a saved graph (contracts.CircuitParams). Does not use the GPU. */
export interface CircuitParams {
  kind: "circuit";
  prompt: string;
  graph_job_id: string;
  /** null = the graph's most likely output token. */
  target_token_id?: number | null;
  size?: number;
  exclude_broad?: boolean;
  /** Features to leave out at every word, to get an alternative circuit. */
  exclude?: { layer: number; feature: number }[];
}

type SiteRef = { layer: number; position: number; feature: number };
/** The stronger circuit tests (ADR-016, contracts.AloneParams and the three after it). */
export type AdvancedParams =
  | { kind: "alone"; prompt: string; features: SiteRef[]; circuit_job_id?: string | null }
  | { kind: "elsewhere"; prompt: string; features: SiteRef[]; others: string[]; circuit_job_id?: string | null }
  | { kind: "interact"; prompt: string; a: SiteRef[]; b: SiteRef[]; target_token_id?: number | null }
  | { kind: "heads"; prompt: string; feature: SiteRef; target_token_id?: number | null };

/** What such a test says, in the app's fixed words (GET /api/jobs/{id}/reading). */
export interface Reading {
  id: string;
  text: string;
  job_id?: string;
  prompts?: { prompt: string; needed: boolean; enough: boolean; text: string }[];
  /** Only for attention heads, added from the raw result. */
  total?: number;
  heads?: { layer: number; head: number; amount: number; to_position: number; held: number | null }[];
}

/** Read what a saved graph offers for testing (contracts.SuggestParams). Does not use the GPU and changes nothing. */
export interface SuggestParams {
  kind: "suggest";
  prompt: string;
  graph_job_id: string;
  target_token_id?: number | null;
}

export type JobParams = GenerateParams | CaptureActivationsParams | ExtractFeaturesParams | AttributeParams | InterveneParams | CircuitParams | SuggestParams | AdvancedParams;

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
  kind: Exclude<JobType, "generate" | "capture_activations" | "extract_features" | "attribute" | "intervene" | "circuit">;
  [key: string]: unknown;
}

/** A feature whose activation changed because of the intervention (contracts.ActivationChange). */
export interface ActivationChange {
  layer: number;
  position: number;
  feature: number;
  before: number;
  after: number;
}

/** One intervention as it was applied, with what it changed (PRD 9.4). */
export interface AppliedIntervention {
  intervention: FeatureIntervention;
  original_activation: number;
  /** e.g. "MLP output, layer 17, token 9". */
  location: string;
  /** The feature's maximum activation on the dictionary corpus (filled by the API), when known. */
  reference_max?: number | null;
  /** Negative, or above reference_max. */
  out_of_range?: boolean;
}

/** One run of the intervention in one attention mode (contracts.InterventionRun). */
export interface InterventionRun {
  mode: AttentionMode;
  baseline_top_k: TokenProb[];
  modified_top_k: TokenProb[];
  kl_divergence: number;
  target_prob_before: number;
  target_prob_after: number;
  delta_target_prob: number;
  generated_text?: string | null;
  /** Up to 20 non-intervened features whose activation changed most. */
  changed_features?: ActivationChange[];
  seconds?: number | null;
}

/** The same relative change applied to random features matched to the targets (attention free). */
export interface ControlRun {
  interventions: FeatureIntervention[];
  original_activations: number[];
  delta_target_prob: number;
  kl_divergence: number;
}

/** ADR-004 decision 7: how strong the evidence from one result is. Filled in by the API. */
export interface Evidence {
  level: number;
  label: string;
  reasons: string[];
  graph_direction?: "agrees" | "disagrees" | "not_in_graph" | "no_graph";
  controls_beaten?: number | null;
  controls_run?: number;
  thresholds?: Record<string, number>;
}

/** Outcome of re-running a saved intervention (POST /api/jobs/{id}/reproduce). */
export interface Reproduction {
  of_job_id: string;
  max_abs_diff: number;
  matches: boolean;
  tolerance?: number;
}

/** A real intervention on the model (a causal test), compared with the unmodified run. */
export interface InterveneResult {
  kind: "intervene";
  /** Legacy single-run fields: filled from the first run so old clients keep working. */
  freeze_attention: boolean;
  baseline_top_k: TokenProb[];
  modified_top_k: TokenProb[];
  /** KL(baseline || modified) over the full next-token distribution, in nats. */
  kl_divergence: number;
  generated_text?: string | null;
  /** Echo of what was changed (absent in results saved before the echo was added). */
  interventions?: FeatureIntervention[];
  generation?: GenerationSettings | null;
  // ADR-004 fields: absent on results saved before 2026-12-15.
  /** The measured token, with its baseline probability. */
  target_token?: TokenProb | null;
  runs?: InterventionRun[] | null;
  applied?: AppliedIntervention[] | null;
  controls?: ControlRun[] | null;
  /** Why fewer controls ran than asked, if so. */
  controls_note?: string | null;
  /** The circuit this tested, and how alike its random control sets are to it. */
  circuit_job_id?: string | null;
  control_quality?: { within_half: number; same_layer: number; total_activation: number } | null;
  out_of_range?: boolean;
  evidence?: Evidence | null;
  reproduction?: Reproduction | null;
}

export interface CircuitFeature {
  id: string;
  layer: number;
  position: number;
  feature: number;
  activation: number;
  /** Share of the explained influence that passes through it. */
  importance: number;
  influence: number;
  traceable: number;
  /** Above 0 it raises the output, below 0 it lowers it. */
  net: number;
  direct: number;
  times_typical?: number | null;
  /** Fires on over 1% of all text; null = not known. */
  broad?: boolean | null;
}

/** Circuit features at one word with similar connections. A single feature is a group of one. */
export interface CircuitGroup {
  position: number;
  members: string[];
  importance: number;
}

export interface CircuitPathway {
  /** From the input word to the output. */
  nodes: string[];
  /** Weight of each connection along it. */
  weights: number[];
  share: number;
  /** -1 = pushes the output down. */
  sign: number;
  n_features: number;
  in_circuit: boolean;
}

/** A candidate circuit (contracts.CircuitResult): an estimate from the graph, not evidence that it matters. */
export interface CircuitResult {
  kind: "circuit";
  graph_job_id: string;
  input_tokens: string[];
  target: TokenProb;
  size: number;
  exclude_broad: boolean;
  excluded: { layer: number; feature: number }[];
  features: CircuitFeature[];
  groups: CircuitGroup[];
  edges: GraphEdge[];
  n_edges: number;
  pathways: CircuitPathway[];
  share_carried: number;
  share_direct: number;
  share_unexplained: number;
  replacement_score?: number | null;
  completeness_score?: number | null;
  n_graph_features: number;
  n_broad?: number | null;
  method: string;
  group_similarity: number;
}

/** One saved circuit, as listed by GET /api/experiments/{id}/circuits. */
export interface CircuitSummary {
  job_id: string;
  experiment_id: string;
  prompt: string;
  created_at: string;
  /** Best evidence level a test of it reached; null = not tested. */
  evidence_level: number | null;
  graph_job_id: string;
  target: TokenProb;
  size: number;
  n_features: number;
  share_carried: number;
  exclude_broad: boolean;
  is_alternative: boolean;
  /** The newest reading of each stronger test; null = not run. */
  enough?: Reading | null;
  well_tested?: Reading | null;
}

/** A feature in the circuits of two or more prompts. */
export interface CircuitPattern {
  layer: number;
  feature: number;
  broad?: boolean | null;
  n_prompts: number;
  uses: { job_id: string; prompt: string; target: string; words: (string | null)[]; importance: number }[];
}

export interface CircuitList {
  circuits: CircuitSummary[];
  n_prompts: number;
  /** Only filled when circuits of all prompts were asked for. */
  patterns: CircuitPattern[];
}

// ---- Suggested experiments (ADR-009, GET /api/experiments/{id}/plans) -------

export type PlanTemplate = "needed" | "circuit" | "contributes" | "direct" | "two_prompts" | "unexpected" | "amplify" | "together" | "swap" | "across";

export interface PlanFeature {
  layer: number;
  position: number;
  feature: number;
  word: string;
  label?: string | null;
  /** How far the label can be trusted. */
  label_status?: string | null;
  broad?: boolean | null;
}

export interface PlanTest {
  name: string;
  experiment_id: string;
  params: InterveneParams;
}

/** What an experiment tests, fixed before it runs. Locked once approved. */
export interface PlanSpec {
  graph_job_id: string;
  suggest_job_id: string;
  template: PlanTemplate;
  hypothesis: string;
  features: PlanFeature[];
  tests: PlanTest[];
  /** The same changes at half strength. Each runs only if its first test passed. Empty before 2026-12-26.
   *  "swap" adds the circuits of other prompts, to compare with. */
  confirm?: PlanTest[];
  /** "swap": the prompt whose circuit is put in. Absent on experiments planned before ADR-010 Amendment 2. */
  source_experiment_id?: string | null;
  target: TokenProb;
  /** "across": prompts whose graph does not contain the feature. They count against the hypothesis. */
  absent?: string[];
  watch: PlanFeature[];
  prediction: { direction: "up" | "down"; min_change: number; beats_controls: boolean; text: string };
  if_not: string;
  rival: string;
  rival_ruled_out: string;
  /** An estimate from the graph: it orders the list and is never evidence. */
  why_suggested: { share: number; rank?: number | null; text: string };
  checks: {
    close_controls: number | null;
    can_reach_level_2: boolean;
    broad: number | null;
    in_range: boolean | null;
    estimated_seconds: number;
    notes: string[];
  };
}

export interface PlanOutcome {
  /** met null: this test could not check that part. */
  parts: { text: string; met: boolean | null; measured: string }[];
  all_met: boolean | null;
  evidence_level: number | null;
  evidence_label: string | null;
  /** Two features switched off together, against each alone. */
  interaction?: { label: string; text: string } | null;
}

export type VerdictId = "supported" | "partial" | "not_supported" | "inconclusive" | "invalid";

/** What the experiment means for its hypothesis (ADR-010): fixed rules, never a score. */
export interface PlanVerdict {
  id: VerdictId;
  label: string;
  reasons: string[];
  conclusion: string;
  checks: { key: string; name: string; status: "passed" | "failed" | "partly" | "warning" | "skipped" | "not_possible"; text: string }[];
  rival: string;
  against_graph: string | null;
}

export interface ExperimentPlan {
  id: string;
  experiment_id: string;
  created_at: string;
  /** known: the same test had already been run by hand. */
  status: "suggested" | "approved" | "dismissed" | "known";
  spec: PlanSpec;
  /** Approving names the version that was read. */
  fingerprint: string;
  test_key: string;
  approved_at: string | null;
  job_ids: string[];
  /** By place in spec.confirm; "" = not started. */
  confirm_job_ids?: string[];
  state: "suggested" | "dismissed" | "queued" | "running" | "done" | "failed";
  message: string | null;
  outcome: PlanOutcome | null;
  verdict?: PlanVerdict | null;
}

export interface InvestigationLimits {
  tests: number;
  jobs: number;
  minutes: number;
  prompts: number;
  questions: number;
}

export interface InvestigationSetup {
  prompt: string;
  answer: string;
  load: LoadConfig;
  /** Written before any test. */
  criterion: string;
  limits: InvestigationLimits;
  /** Every test within the limits was approved in advance. Missing in older ones. */
  unattended?: boolean;
  /** Whether this kind of finding would answer the question. Missing or null in older ones. */
  fits_question?: boolean | null;
  /** Only with unattended: prompts approved in advance for a check on other prompts. */
  other_prompts?: string[];
  /** Test competing explanations against each other (ADR-019). Missing in older ones. */
  compare?: boolean;
  explanations?: Explanation[];
}

export interface Explanation {
  id: string;
  kind: "feature" | "route" | "words" | "attention" | "habit";
  /** Words of the prompt, split at spaces, from 0. */
  words: number[];
  features: SiteRef[];
  text: string;
}

export interface RivalCandidate {
  explanation: Explanation;
  /** Versions of the prompt that will be read if this one is chosen. */
  swaps: string[];
  proposed: boolean;
}

export interface Rivals {
  explanations: Explanation[];
  tests: { id: string; kind: string; of: string; text: string; expects: Record<string, boolean | null>; prompts: string[]; result: { answer: boolean | null; measured: string } | null; as_noted: boolean; job_ids: string[] }[];
  verdict: { kind: string; label: string; text: string; favoured: string | null; rows: { id: string; right: string[]; wrong: string[]; unclear: string[] }[] };
  elsewhere: { prompt: string; holds: boolean; measured: string }[] | null;
}

/** One question the research agent works on (ADR-011). */
export interface Investigation {
  id: string;
  created_at: string;
  question: string;
  chooser: "rule" | "claude" | "replay";
  share_saved: boolean;
  status: "running" | "waiting" | "paused" | "stopped" | "finished";
  waiting: InvestigationWaiting | null;
  message: string | null;
  hint: string | null;
  setup: InvestigationSetup | null;
  experiment_id: string | null;
  /** Its words come from the verdicts, by a fixed rule. */
  conclusion: { kind: "repeated" | "found" | "lead" | "none" | "not_enough" | "favoured" | "favoured_here" | "undecided" | "contradict" | "none_of_these"; label: string; text: string; tests: number; single: number; luck: number; ended?: string | null } | null;
  replay_of: string | null;
  finished_at: string | null;
  project_id?: string | null;
  from_file?: boolean;
  /** Only for one from a project file: whether its tests were repeated on this installation. */
  repeated?: { state: "no" | "same" | "partly" | "different"; text: string; by: string | null } | null;
}

// Projects, notes and files (ADR-012)

export interface Project {
  id: string;
  title: string;
  question: string;
  /** The user's own words. */
  findings: string;
  created_at: string;
  findings_at: string | null;
  from_file: { contents: string; exported_at: string; opened_at: string } | null;
}

export interface ProjectCounts {
  investigations: number;
  experiments: number;
}

export type ProjectSummary = Project & { counts: ProjectCounts };

export interface ProjectList {
  projects: ProjectSummary[];
  /** What is in no project. */
  none: ProjectCounts;
}

export interface ProjectDetail {
  project: Project | null;
  investigations: Investigation[];
  experiments: Experiment[];
}

export type NoteTarget = "project" | "investigation" | "experiment" | "graph" | "feature" | "circuit";

export interface Note {
  id: string;
  target: NoteTarget;
  target_id: string;
  project_id: string | null;
  text: string;
  created_at: string;
  updated_at: string;
  from_file: boolean;
}

export interface Comparison {
  investigations: {
    id: string; question: string; created_at: string; status: Investigation["status"]; from_file: boolean; setup: InvestigationSetup | null; conclusion: Investigation["conclusion"];
    used: InvestigationLimits; tests: { id: string; hypothesis: string; verdict: string }[];
  }[];
  differs: ("prompt" | "answer" | "model" | "features" | "settings" | "limits" | "criterion")[];
  notes: string[];
  shared: { set: string; layer: number; feature: number; label: string | null; in: Record<string, { test: string; hypothesis: string; verdict: string; verdict_id: string | null; with_others: number }[]> }[];
  other_features: number;
}

export interface ProjectFileContents {
  blocked: string[];
  questions: string[];
  prompts: string[];
  added: string[];
  mentioned: string[];
  findings: boolean;
  notes: number;
  claude_texts: number;
  experiments: number;
  jobs: number;
  without_settings: number;
  captures: { files: number; bytes: number };
  left_out: string[];
}

export type StorageKind = "graphs" | "activations";

export interface StorageRow {
  project_id: string | null;
  title: string;
  results: number;
  graphs: number;
  activations: number;
  n_graphs: number;
  n_activations: number;
}

export interface StorageOverview {
  projects: StorageRow[];
  unknown: { bytes: number; files: number };
  free: number;
  after: Record<StorageKind, string>;
}

/** How this installation differs from the one that made the results. */
export interface ReplayCheck {
  rows: { what: string; then: string; now: string; same: boolean }[];
  note: string | null;
}

export interface InvestigationWaiting {
  kind: "setup" | "round" | "prompts" | "question" | "wrong_answer" | "explanations";
  candidates?: RivalCandidate[];
  step?: number;
  setup?: InvestigationSetup;
  note?: string;
  plans?: ExperimentPlan[];
  prompts?: string[];
  min?: number;
  max?: number;
  text?: string;
  expected?: string;
  expected_token_id?: number | null;
  top?: TokenProb[];
}

/** Only ever added. Which fields are filled depends on the kind. */
export interface InvestigationStep {
  n: number;
  created_at: string;
  kind: string;
  data: {
    by?: string; reason?: string; why?: string; text?: string; message?: string; label?: string; model?: string;
    actions?: { do: string }[]; options?: { id: string; text: string }[]; chosen?: string[];
    open_question?: string; if_true?: string; if_false?: string; purpose?: string; system?: string; prompt?: string;
    kind?: string; approve?: Record<string, string>; prompts?: string[] | null; skip?: boolean; auto?: boolean; answer?: string | string[]; explanation?: string[]; explanations?: unknown[]; tests?: unknown[]; id?: string; measured?: string;
  };
}

export interface InvestigationDetail extends Investigation {
  steps: InvestigationStep[];
  /** ref: T1, T2, ... */
  tests: (ExperimentPlan & { ref: string })[];
  used: InvestigationLimits;
  refs: Record<string, string>;
  worker_down: boolean;
  asking: boolean;
  elsewhere: boolean;
  experiments: { id: string; prompt: string }[];
  unknowns: string[];
  rivals?: Rivals | null;
  /** Finished work on the same model and prompt or feature. Never counted as evidence. */
  earlier?: { id: string; question: string; label: string; why: string }[];
  compared: { id: string; hypothesis: string; before: string; now: string; same: boolean | null; max_diff: number | null; numbers: boolean | null; rules_changed?: boolean }[] | null;
}

export interface InvestigationDecision {
  step: number;
  approve?: Record<string, string>;
  prompts?: string[];
  skip?: boolean;
  answer?: string;
  do?: "model" | "expected" | "stop";
  explanations?: Explanation[];
}

export interface PlanPrompt {
  experiment_id: string;
  prompt: string;
  answer: string;
  prob: number;
}

export interface PlanList {
  plans: ExperimentPlan[];
  tally: { approved: number; finished: number; all_met: number; about_output: number; level_2: number; verdicts?: Partial<Record<VerdictId, number>> };
  notes: string[];
  max_open: number;
}

export type JobResult =
  | GenerateResult
  | CaptureActivationsResult
  | ExtractFeaturesResult
  | AttributeResult
  | InterveneResult
  | CircuitResult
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
  project_id?: string | null;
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
  /** The investigation that started it (ADR-011); null = a person did. */
  investigation_id?: string | null;
  project_id?: string | null;
  /** Came with an opened project file, so it can be read but not changed (ADR-012). */
  from_file?: boolean;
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
  id?: string;
  /** Other descriptions the texts would also fit, from Claude (prompt v3 on). */
  other_readings?: string[];
  several_meanings?: boolean;
  /** source "human": the id of the description this one replaces, if any. */
  corrects?: string | null;
  review?: DescriptionReview | null;
  /** Latest test. Lists of labels carry only its status, reasons and accuracy. */
  check?: DescriptionCheck | null;
}

export type ReviewVerdict = "confirmed" | "rejected" | "cleared";

export interface DescriptionReview {
  verdict: ReviewVerdict;
  note?: string | null;
  created_at?: string;
}

export type CheckStatus = "supported" | "partly" | "not_supported" | "too_few";
export type CheckReason = "misses_strong" | "misses_medium" | "too_loose";
export type CheckGroup = "strong" | "medium" | "random" | "same_token";

/** A description tested on texts it was not written from (ADR-007). */
export interface DescriptionCheck {
  status: CheckStatus;
  reasons: CheckReason[];
  /** 0.5 is guessing, 1 is perfect. Null when there were too few texts. */
  balanced_accuracy: number | null;
  groups?: Partial<Record<CheckGroup, { picked: number; total: number }>>;
  /** Texts the description got wrong. Lists of labels carry neither this nor groups. */
  wrong?: (DictionaryExample & { kind: CheckGroup; picked: boolean })[];
  model?: string;
  created_at?: string;
}

/** Every firing of a feature on the corpus, summed up. Faint: under 10% of its maximum. */
export interface FiringsSummary {
  count: number;
  bands: { strong: number; medium: number; faint: number };
  tokens: { token: string; count: number; max_activation: number }[];
  distinct_tokens: number;
  medium_examples: DictionaryExample[];
}

export interface FiringsStatus {
  status: "none" | "queued" | "running" | "ready" | "failed";
  progress?: number;
  message?: string | null;
  error?: { message: string; hint?: string | null };
}

export interface FeatureSearchResult {
  /** How many features have a description, and so can be found. */
  described: number;
  /** score: similarity of meaning, 1 is identical. */
  hits: (DictionaryFeature & { score: number })[];
}

export interface RelatedFeature {
  layer: number;
  feature: number;
  /** How many of the `of` strongest examples it shares. */
  shared_examples: number;
  of: number;
  label: FeatureLabel | null;
}

export interface DictionaryFeature {
  layer: number;
  feature: number;
  max_activation: number;
  /** Fraction of corpus tokens it fires on. */
  frequency: number;
  /** "broad": fires on over 1% of tokens. "rare": fired under 5 times on the corpus. */
  flags?: ("broad" | "rare")[];
  examples: DictionaryExample[];
  /** The description to show first: a person's, else the newest. Rejected ones are left out. */
  label: FeatureLabel | null;
  /** All of them, newest first, rejected ones included. */
  descriptions?: FeatureLabel[];
  /** Null until its firings have been collected on the GPU. */
  firings?: FiringsSummary | null;
}

// ---- Versions of a model (ADR-018) ---------------------------------------

export interface WatchRow {
  id: string; created_at: string; name: string; model_id: string; reference: string; new: string;
  n: number; enough: boolean; uncertain: boolean; alarms: number; answers_changed: number;
}

export interface WatchAlarm {
  layer: number; feature: number; before: number; after: number;
  /** Prompts on which it fires in either version. */
  prompts: number;
  p: number;
  /** Average change, as a share of its usual strength. Null: it never fired before. */
  size: number | null;
  chosen: boolean;
  /** Prompts on which both the feature and the answer changed. */
  wrong: number;
  alarm: boolean;
}

export interface WatchMark { mark: "expected" | "not_important" | null; reason: string; at: string }

export interface WatchDetail extends Omit<WatchRow, "alarms" | "answers_changed"> {
  transcoder_set_id: string;
  fit: { before: number; after: number; worse: boolean };
  answers: { i: number; changed: boolean; before: { token: string; prob: number }; after: { token: string; prob: number }; wrong_before: boolean; wrong_after: boolean; moved: number }[];
  layers: { layer: number; miss_before: number; miss_after: number; active_before: number; active_after: number }[];
  tested: number;
  alarms: WatchAlarm[];
  others: WatchAlarm[];
  saved: { before: { prompt: string }[]; after: { prompt: string }[] };
  /** Every mark ever set, by "layer/feature". */
  marks: Record<string, WatchMark[]>;
}

// ---- Different models on the same prompts (ADR-017) ----------------------

export interface ModelComparisonRow { id: string; created_at: string; name: string; sets: string[] }

export interface ComparedPrompt {
  prob: number; score: number; carried: number;
  /** layer, position, feature */
  features: [number, number, number][];
  /** word, features switched off, change as a share of the answer's chance */
  words: [string, number, number][];
}

export interface ModelComparison extends ModelComparisonRow {
  /** Prompts compared further, by kind. */
  facts: Record<string, string[]>;
  answers: Record<string, Record<string, { answer: string; prob: number; expected: boolean }>>;
  models: Record<string, Record<string, ComparedPrompt>>;
  matches: Record<string, { a: string; b: string; asked: number; matched: number; share: number; matched_on_mixed_up_texts: number }>;
  labels: { kind: string; a: [string, number, number]; b: [string, number, number]; supported: [[number, number], [number, number]]; label: string }[];
  /** Share matched between two feature sets of one model. */
  ceiling: number | null;
}
