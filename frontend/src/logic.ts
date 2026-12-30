// Pure UI logic (no React, no fetch) so it can be unit-tested.

import type {
  DType,
  FitCheckResponse,
  JobInfo,
  JobType,
  LoadConfig,
  MemoryBreakdown,
  ModelSpec,
  TranscoderSetSpec,
} from "./types";

// ---- Registry helpers ----------------------------------------------------

/** Only transcoder sets trained for this model are compatible (registry.transcoders_for). */
export function transcodersFor(sets: readonly TranscoderSetSpec[], modelId: string): TranscoderSetSpec[] {
  return sets.filter((t) => t.model_id === modelId);
}

/** Default model: the first non-gated "development" model (qwen3-0.6b today), else any development model, else the first. */
export function defaultModelId(models: readonly ModelSpec[]): string {
  const dev = models.filter((m) => m.role === "development");
  return (dev.find((m) => !m.gated) ?? dev[0] ?? models[0])?.id ?? "";
}

/** Keep the current transcoder set if it is compatible with the model, otherwise pick the first compatible one. */
export function reconcileTranscoder(sets: readonly TranscoderSetSpec[], modelId: string, currentId: string): string {
  const compatible = transcodersFor(sets, modelId);
  if (compatible.some((t) => t.id === currentId)) return currentId;
  return compatible[0]?.id ?? "";
}

export function formatCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${Math.round(n / 1e6)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return String(n);
}

export function modelOptionLabel(m: ModelSpec): string {
  return `${m.display_name} (${formatCount(m.n_params)})${m.gated ? " - gated" : ""}`;
}

// ---- Load defaults -------------------------------------------------------

/** float32 + lazy encoder + lazy decoder is what works on the development GPU. */
export function defaultLoad(modelId: string, transcoderSetId: string): LoadConfig {
  return {
    model_id: modelId,
    transcoder_set_id: transcoderSetId,
    dtype: "float32",
    lazy_encoder: true,
    lazy_decoder: true,
    offload: "none",
  };
}

// ---- Fit-check -----------------------------------------------------------

export const gb = (x: number) => `${x.toFixed(2)} GB`;

/** One plain-language sentence summarising a fit-check. */
export function explainFit(fit: FitCheckResponse): string {
  if (fit.fits) {
    return `Fits: needs about ${gb(fit.estimated_gb)} of GPU memory and ${gb(fit.available_gb)} is available (${gb(fit.headroom_gb)} to spare).`;
  }
  return (
    `Does not fit: this setup needs about ${gb(fit.estimated_gb)} of GPU memory, ` +
    `but the worker only has ${gb(fit.available_gb)} available (short by ${gb(-fit.headroom_gb)}).`
  );
}

export interface RunGateInput {
  modelId: string;
  transcoderSetId: string;
  prompt: string;
  workerOk: boolean | null; // null = unknown yet
  fit: FitCheckResponse | null;
  fitPending: boolean;
  fitError: string | null;
  running: boolean;
}

/** Why the Run button is disabled, in plain language; null when the user may run. */
export function runBlockReason(s: RunGateInput): string | null {
  if (s.running) return "A run is already in progress.";
  if (!s.modelId) return "Choose a model first.";
  if (!s.transcoderSetId) return "This model has no compatible transcoder set in the registry, so it cannot be run yet.";
  if (!s.prompt.trim()) return "Type a prompt to run.";
  if (s.workerOk === false) return "The GPU worker is not reachable, so nothing can run right now. Start the worker and wait for the status dot to turn green.";
  if (s.fitError) return `The memory check could not be completed: ${s.fitError}`;
  if (s.fitPending || !s.fit) return "Checking whether this setup fits in GPU memory...";
  if (!s.fit.fits) {
    const tip = s.fit.suggestions[0] ? ` Try: ${s.fit.suggestions[0]}.` : "";
    return `${explainFit(s.fit)}${tip}`;
  }
  return null;
}

// Client-side port of aimd.fitcheck (used by the mock backend so its answers look real).
const GiB = 1024 ** 3;
const CUDA_CONTEXT_GB = 0.4;
const WORKSPACE_GB: Record<JobType, number> = {
  generate: 0.25,
  capture_activations: 0.5,
  extract_features: 0.5,
  attribute: 1.5,
  intervene: 0.5,
  circuit: 0,
  suggest: 0,
  alone: 1,
  elsewhere: 1,
  interact: 0.75,
  heads: 1,
};
export const SAFETY_MARGIN = 0.1;

/** Families the worker loads without a second copy (aimd.families). */
const LEAN = new Set(["qwen3", "llama"]);

const nbytes = (d: DType) => (d === "float32" ? 4 : 2);
const round3 = (x: number) => Math.round(x * 1000) / 1000;

export function estimateMemory(model: ModelSpec, tc: TranscoderSetSpec, load: LoadConfig, jobType: JobType): MemoryBreakdown {
  const b = nbytes(load.dtype);
  const perMatrix = tc.n_layers * tc.width * tc.d_model;
  let small = tc.width + tc.d_model + tc.width;
  if (tc.has_skip) small += tc.d_model * tc.d_model;
  let resident = tc.n_layers * small;
  if (!load.lazy_encoder) resident += perMatrix;
  if (!load.lazy_decoder) resident += perMatrix;
  return {
    cuda_context_gb: CUDA_CONTEXT_GB,
    model_weights_gb: round3((model.n_params * b) / GiB),
    transcoder_resident_gb: round3((resident * b) / GiB),
    // Outside the lean loader the largest table is in memory twice for a moment while loading.
    workspace_gb: Math.max(WORKSPACE_GB[jobType], LEAN.has(model.architecture) ? 0 : round3((model.vocab_size * model.d_model * b) / GiB)),
  };
}

export const breakdownTotal = (m: MemoryBreakdown) =>
  round3(m.cuda_context_gb + m.model_weights_gb + m.transcoder_resident_gb + m.workspace_gb);

// ---- Jobs and tokens -----------------------------------------------------

export function statusLabel(job: JobInfo): string {
  switch (job.status) {
    case "queued":
      return "Queued: waiting for the GPU worker";
    case "running":
      return `Running${job.progress > 0 ? ` (${Math.round(job.progress * 100)}%)` : ""}`;
    case "succeeded":
      return "Finished";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
  }
}

/** Make whitespace inside a token visible so tokens like " Paris" and "Paris" can be told apart. */
export function displayToken(tok: string): string {
  if (tok === "") return "∅";
  return tok.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "→");
}

/** Newest first, by created_at (ISO strings sort lexically only with equal offsets, so parse). */
export function sortNewestFirst<T extends { created_at: string }>(items: readonly T[]): T[] {
  return [...items].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
}

/** Latest succeeded generate job of an experiment, if any. */
export function latestGenerateJob(jobs: readonly JobInfo[]): JobInfo | undefined {
  return sortNewestFirst(jobs.filter((j) => j.job_type === "generate" && j.status === "succeeded"))[0];
}

// ---- Generation settings -------------------------------------------------

/** Mirrors GenerationSettings validation in contracts.py; returns a plain-language problem or null. */
export function generationProblem(g: { max_new_tokens: number; temperature: number; seed: number }): string | null {
  if (!Number.isInteger(g.max_new_tokens) || g.max_new_tokens < 1 || g.max_new_tokens > 2048) {
    return "Max new tokens must be a whole number between 1 and 2048.";
  }
  if (!Number.isFinite(g.temperature) || g.temperature < 0) return "Temperature must be 0 or higher.";
  if (!Number.isInteger(g.seed)) return "Seed must be a whole number.";
  return null;
}
