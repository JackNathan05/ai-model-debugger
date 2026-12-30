// Typed client for the backend API (docs/api-spec.md, "Backend API"). The UI talks only to /api/*.

import {
  type AttributeParams,
  type AttributeResult,
  type CircuitList,
  type ExperimentPlan,
  type PlanList,
  type PlanPrompt,
  type SuggestParams,
  type CircuitParams,
  type CircuitResult,
  TERMINAL_STATUSES,
  type ActivationQuery,
  type ActivationView,
  type DictionaryFeature,
  type ErrorCode,
  type Experiment,
  type ExperimentCreate,
  type ExperimentDetail,
  type ExperimentUpdate,
  type ExtractFeaturesParams,
  type ExtractFeaturesResult,
  type FeatureLabel,
  type FeatureSearchResult,
  type FiringsStatus,
  type RelatedFeature,
  type ReviewVerdict,
  type FitCheckRequest,
  type FitCheckResponse,
  type GenerateParams,
  type GenerateResult,
  type HealthResponse,
  type InterveneParams,
  type InterveneResult,
  type Investigation,
  type InvestigationDecision,
  type InvestigationDetail,
  type InvestigationSetup,
  type JobInfo,
  type JobParams,
  type JobResult,
  type ModelsResponse,
  type Comparison,
  type Note,
  type NoteTarget,
  type Project,
  type ProjectDetail,
  type ProjectFileContents,
  type ProjectList,
  type ReplayCheck,
  type StorageKind,
  type FeatureQuality,
  type StorageOverview,
  type ModelComparison,
  type ModelComparisonRow,
  type WatchDetail,
  type WatchMark,
  type WatchRow,
  AdvancedParams,
  Reading,
} from "./types";
import type { GraphNeighbours, GraphSummary } from "./graph";

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

/** Client-side codes for failures that never reached (or never came back from) the backend. */
export type ClientErrorCode = "network" | "http" | "aborted";

export class ApiError extends Error {
  readonly code: ErrorCode | ClientErrorCode;
  readonly hint: string | null;
  readonly status: number | null;

  constructor(code: ErrorCode | ClientErrorCode, message: string, hint: string | null = null, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.hint = hint;
    this.status = status;
  }
}

const UNREACHABLE_HINT =
  "Start the backend (FastAPI on port 8000), or run the UI without it using `npm run dev:mock`.";

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

/** Turn a non-2xx response into an ApiError, preferring the spec's {"error": {code, message, hint}} body. */
export async function errorFromResponse(res: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    const text = await res.text();
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (isRecord(body) && isRecord(body.error) && typeof body.error.message === "string") {
    const e = body.error;
    const code = (typeof e.code === "string" ? e.code : "internal") as ErrorCode;
    const hint = typeof e.hint === "string" ? e.hint : null;
    return new ApiError(code, e.message as string, hint, res.status);
  }
  // FastAPI's own request-validation errors: {"detail": [...] | "..."}
  if (isRecord(body) && "detail" in body) {
    const d = body.detail;
    const msg = Array.isArray(d)
      ? d
          .map((x) => (isRecord(x) ? `${Array.isArray(x.loc) ? x.loc.join(".") + ": " : ""}${String(x.msg ?? "")}` : String(x)))
          .join("; ")
      : String(d);
    return new ApiError("invalid_request", `The request was rejected: ${msg}`, null, res.status);
  }
  if (res.status >= 500 && body === null) {
    // The Vite proxy answers 5xx with an empty body when nothing listens on :8000.
    return new ApiError("network", "The backend API did not respond.", UNREACHABLE_HINT, res.status);
  }
  return new ApiError("http", `Unexpected response from the backend (HTTP ${res.status}).`, null, res.status);
}

/** Abort with this reason to also stop the job on the worker: `controller.abort(STOP_JOB)`. A plain abort (the user went to
 * another page) only stops waiting, and the job goes on. */
export const STOP_JOB = "stop the job";

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new ApiError("aborted", "Cancelled."));
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(new ApiError("aborted", "Cancelled."));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface PollOptions {
  intervalMs?: number;
  signal?: AbortSignal;
  onUpdate?: (job: JobInfo) => void;
}

export interface RunGenerateCallbacks {
  signal?: AbortSignal;
  intervalMs?: number;
  onExperiment?: (e: Experiment) => void;
  onJob?: (job: JobInfo) => void;
}

export interface RunGenerateOutcome {
  experiment: Experiment;
  job: JobInfo;
  result: GenerateResult;
}

/** Query string for GET /jobs/{id}/activations (without the leading "?"). */
export function activationQueryString(q: ActivationQuery): string {
  const p = new URLSearchParams();
  p.set("component", q.component);
  if (q.layer !== undefined && q.layer !== null) p.set("layer", String(q.layer));
  if (q.positions && q.positions.length > 0) p.set("positions", q.positions.join(","));
  if (q.summary !== undefined && q.summary !== null) p.set("summary", q.summary ? "true" : "false");
  return p.toString();
}

export function createApi(fetchImpl: FetchLike, base = "/api") {
  /** Sends the body as JSON, or a file as it is. */
  async function send(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
    let res: Response;
    const file = body instanceof Blob;
    try {
      res = await fetchImpl(base + path, {
        method,
        headers: body === undefined ? { Accept: "application/json" } : { Accept: "application/json", "Content-Type": file ? "application/zip" : "application/json" },
        body: body === undefined ? undefined : file ? body : JSON.stringify(body),
        signal,
      });
    } catch {
      if (signal?.aborted) throw new ApiError("aborted", "Cancelled.");
      throw new ApiError("network", "Could not reach the backend API.", UNREACHABLE_HINT);
    }
    if (!res.ok) throw await errorFromResponse(res);
    return res;
  }

  async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    const res = await send(method, path, body, signal);
    if (res.status === 204) return undefined as T;
    return (await res.json()) as T;
  }

  /** Sending a job is never cut off: without its answer we would not know which job to stop. */
  async function sent(job: Promise<JobInfo>, signal?: AbortSignal): Promise<JobInfo> {
    const info = await job;
    if (signal?.aborted) {
      stopIfAsked(info.job_id, signal);
      throw new ApiError("aborted", "Cancelled.");
    }
    return info;
  }

  function stopIfAsked(jobId: string, signal?: AbortSignal) {
    // If the worker cannot be reached now, there is nothing more to do: the job list shows what became of it.
    if (signal?.aborted && signal.reason === STOP_JOB) void api.cancelJob(jobId).catch(() => undefined);
  }

  const featurePath = (setId: string, layer: number, feature: number) => `/dictionary/${encodeURIComponent(setId)}/features/${layer}/${feature}`;

  const api = {
    health: (signal?: AbortSignal) => request<HealthResponse>("GET", "/health", undefined, signal),
    models: (signal?: AbortSignal) => request<ModelsResponse>("GET", "/models", undefined, signal),
    fitCheck: (req: FitCheckRequest, signal?: AbortSignal) => request<FitCheckResponse>("POST", "/fit-check", req, signal),

    listExperiments: (opts: { limit?: number; offset?: number } = {}, signal?: AbortSignal) => {
      const q = new URLSearchParams();
      if (opts.limit !== undefined) q.set("limit", String(opts.limit));
      if (opts.offset !== undefined) q.set("offset", String(opts.offset));
      const qs = q.toString();
      return request<Experiment[]>("GET", `/experiments${qs ? `?${qs}` : ""}`, undefined, signal);
    },
    createExperiment: (body: ExperimentCreate, signal?: AbortSignal) => request<Experiment>("POST", "/experiments", body, signal),
    getExperiment: (id: string, signal?: AbortSignal) =>
      request<ExperimentDetail>("GET", `/experiments/${encodeURIComponent(id)}`, undefined, signal),
    updateNotes: (id: string, notes: string | null, signal?: AbortSignal) =>
      request<Experiment>("PATCH", `/experiments/${encodeURIComponent(id)}`, { notes }, signal),
    updateExperiment: (id: string, update: ExperimentUpdate, signal?: AbortSignal) =>
      request<Experiment>("PATCH", `/experiments/${encodeURIComponent(id)}`, update, signal),
    deleteExperiment: (id: string, signal?: AbortSignal) =>
      request<void>("DELETE", `/experiments/${encodeURIComponent(id)}`, undefined, signal),
    /** Download addresses (plain links; the browser saves the file). */
    reportUrl: (id: string, format: "html" | "md") => `${base}/experiments/${encodeURIComponent(id)}/report?format=${format}`,
    exportUrl: (id: string) => `${base}/experiments/${encodeURIComponent(id)}/export`,

    submitJob: (experimentId: string, params: JobParams, signal?: AbortSignal) =>
      request<JobInfo>("POST", `/experiments/${encodeURIComponent(experimentId)}/jobs`, { params }, signal),
    getJob: (jobId: string, signal?: AbortSignal) => request<JobInfo>("GET", `/jobs/${encodeURIComponent(jobId)}`, undefined, signal),
    /** Cancels a waiting job at once and asks a running one to stop, which takes a moment. */
    cancelJob: (jobId: string, signal?: AbortSignal) =>
      request<JobInfo>("POST", `/jobs/${encodeURIComponent(jobId)}/cancel`, undefined, signal),
    getJobResult: (jobId: string, signal?: AbortSignal) =>
      request<JobResult>("GET", `/jobs/${encodeURIComponent(jobId)}/result`, undefined, signal),

    getDictionaryFeature: (setId: string, layer: number, feature: number, signal?: AbortSignal) =>
      request<DictionaryFeature>("GET", `/dictionary/${encodeURIComponent(setId)}/features/${layer}/${feature}`, undefined, signal),
    getFeatureLabels: (setId: string, signal?: AbortSignal) =>
      request<FeatureLabel[]>("GET", `/dictionary/${encodeURIComponent(setId)}/labels?limit=5000`, undefined, signal),
    searchFeatures: (setId: string, query: string, signal?: AbortSignal) =>
      request<FeatureSearchResult>("GET", `/dictionary/${encodeURIComponent(setId)}/search?q=${encodeURIComponent(query)}`, undefined, signal),
    /** Ask the backend to describe a feature with Claude. Sends its example texts to Anthropic. */
    labelFeature: (setId: string, layer: number, feature: number, signal?: AbortSignal) =>
      request<FeatureLabel>("POST", `/dictionary/${encodeURIComponent(setId)}/features/${layer}/${feature}/label`, undefined, signal),
    getRelatedFeatures: (setId: string, layer: number, feature: number, signal?: AbortSignal) =>
      request<RelatedFeature[]>("GET", `${featurePath(setId, layer, feature)}/related`, undefined, signal),
    getFiringsStatus: (setId: string, layer: number, feature: number, signal?: AbortSignal) =>
      request<FiringsStatus>("GET", `${featurePath(setId, layer, feature)}/firings`, undefined, signal),
    /** Find every firing of a feature on the reference texts (a GPU job), and wait until it is saved. */
    async collectFirings(
      setId: string, layer: number, feature: number,
      opts: { signal?: AbortSignal; intervalMs?: number; onUpdate?: (s: FiringsStatus) => void } = {},
    ): Promise<void> {
      const path = `${featurePath(setId, layer, feature)}/firings`;
      let s = await request<FiringsStatus>("POST", path, undefined, opts.signal);
      while (s.status === "queued" || s.status === "running") {
        opts.onUpdate?.(s);
        await sleep(opts.intervalMs ?? 1000, opts.signal);
        s = await request<FiringsStatus>("GET", path, undefined, opts.signal);
      }
      if (s.status !== "ready") {
        throw new ApiError("internal", s.error?.message ?? "Collecting this feature's firings did not finish.", s.error?.hint ?? "Start it again.");
      }
    },
    /** Save a description written by a person, optionally replacing another one. */
    writeDescription: (setId: string, layer: number, feature: number, body: { label: string; explanation: string; corrects?: string | null }) =>
      request<FeatureLabel>("POST", `${featurePath(setId, layer, feature)}/descriptions`, body),
    reviewDescription: (setId: string, layer: number, feature: number, labelId: string, verdict: ReviewVerdict) =>
      request<FeatureLabel>("POST", `${featurePath(setId, layer, feature)}/descriptions/${encodeURIComponent(labelId)}/review`, { verdict }),
    /** Ask Claude to predict from the description alone where the feature fires. Sends public corpus text. */
    testDescription: (setId: string, layer: number, feature: number, labelId: string) =>
      request<FeatureLabel>("POST", `${featurePath(setId, layer, feature)}/descriptions/${encodeURIComponent(labelId)}/test`),

    getActivations: (jobId: string, q: ActivationQuery, signal?: AbortSignal) =>
      request<ActivationView>("GET", `/jobs/${encodeURIComponent(jobId)}/activations?${activationQueryString(q)}`, undefined, signal),

    /** Submit a capture_activations job with the experiment's prompt (unchanged) and poll it to the end. */
    async runCapture(
      experimentId: string,
      prompt: string,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {},
    ): Promise<JobInfo> {
      const submitted = await sent(api.submitJob(experimentId, { kind: "capture_activations", prompt }), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return job;
    },

    /**
     * Submit an extract_features job (all layers) with the experiment's prompt, poll it, and fetch
     * the result. Returns the finished job and its features.
     */
    async runExtractFeatures(
      experimentId: string,
      prompt: string,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void; topK?: number } = {},
    ): Promise<{ job: JobInfo; result: ExtractFeaturesResult }> {
      const params: ExtractFeaturesParams = { kind: "extract_features", prompt, top_k_per_position: cb.topK ?? 64 };
      const submitted = await sent(api.submitJob(experimentId, params), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return { job, result: await api.getFeatures(job.job_id, cb.signal) };
    },

    /** Fetch a finished extract_features job's result, checking its kind. */
    async getFeatures(jobId: string, signal?: AbortSignal): Promise<ExtractFeaturesResult> {
      const result = await api.getJobResult(jobId, signal);
      if (result.kind !== "extract_features") {
        throw new ApiError("internal", `Expected an extract_features result but got "${result.kind}".`);
      }
      return result;
    },

    /**
     * Submit an attribute job with the experiment's prompt, poll it, and fetch the pruned graph.
     * The worker picks the output tokens to explain unless targetTokens is given.
     */
    async runAttribute(
      experimentId: string,
      prompt: string,
      cb: {
        signal?: AbortSignal;
        intervalMs?: number;
        onJob?: (job: JobInfo) => void;
        targetTokens?: string[] | null;
        /** Output token ids to explain (e.g. picked from the top next-token predictions). */
        targetTokenIds?: number[] | null;
      } = {},
    ): Promise<{ job: JobInfo; result: AttributeResult }> {
      const params: AttributeParams = { kind: "attribute", prompt, target_tokens: cb.targetTokens?.length ? cb.targetTokens : null };
      if (cb.targetTokenIds?.length) params.target_token_ids = cb.targetTokenIds;
      const submitted = await sent(api.submitJob(experimentId, params), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return { job, result: await api.getAttribution(job.job_id, cb.signal) };
    },

    /** An experiment's saved attribution graphs, newest first, with the output tokens each explains. */
    listGraphs: (experimentId: string, signal?: AbortSignal) =>
      request<GraphSummary[]>("GET", `/experiments/${encodeURIComponent(experimentId)}/graphs`, undefined, signal),

    /** A page of a graph node's connections that are not in the shown graph (pruned or capped away). */
    getGraphNeighbours: (
      jobId: string,
      q: { node: string; direction: "in" | "out"; limit?: number; offset?: number },
      signal?: AbortSignal,
    ) => {
      const p = new URLSearchParams({ node: q.node, direction: q.direction, limit: String(q.limit ?? 25), offset: String(q.offset ?? 0) });
      return request<GraphNeighbours>("GET", `/jobs/${encodeURIComponent(jobId)}/graph/neighbours?${p.toString()}`, undefined, signal);
    },

    /** Fetch a finished attribute job's graph, checking its kind. */
    async getAttribution(jobId: string, signal?: AbortSignal): Promise<AttributeResult> {
      const result = await api.getJobResult(jobId, signal);
      if (result.kind !== "attribute") {
        throw new ApiError("internal", `Expected an attribute result but got "${result.kind}".`);
      }
      return result as AttributeResult;
    },

    /** Saved circuits, newest first; allPrompts adds those of other experiments and the repeated features. */
    listCircuits: (experimentId: string, allPrompts = false, signal?: AbortSignal) =>
      request<CircuitList>("GET", `/experiments/${encodeURIComponent(experimentId)}/circuits${allPrompts ? "?all_prompts=true" : ""}`, undefined, signal),

    async getCircuit(jobId: string, signal?: AbortSignal): Promise<CircuitResult> {
      const result = await api.getJobResult(jobId, signal);
      if (result.kind !== "circuit") throw new ApiError("internal", `Expected a circuit result but got "${result.kind}".`);
      return result as CircuitResult;
    },

    /** Look for a circuit in a saved graph (runs on the worker's CPU, about 2 seconds). */
    async runCircuit(
      experimentId: string,
      params: Omit<CircuitParams, "kind">,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {},
    ): Promise<{ job: JobInfo; result: CircuitResult }> {
      const submitted = await sent(api.submitJob(experimentId, { ...params, kind: "circuit" }), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return { job, result: await api.getCircuit(job.job_id, cb.signal) };
    },

    /** Run a stronger circuit test (ADR-016) and fetch what it says. */
    async runAdvanced(experimentId: string, params: AdvancedParams, cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {}): Promise<Reading> {
      const submitted = await sent(api.submitJob(experimentId, params), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      const { reading } = await request<{ reading: Reading }>("GET", `/jobs/${encodeURIComponent(job.job_id)}/reading`, undefined, cb.signal);
      if (params.kind !== "heads") return reading;
      const raw = (await api.getJobResult(job.job_id, cb.signal)) as unknown as {
        total: number;
        heads: { layer: number; head: number; amount: number; to_position: number }[];
        holds: { layer: number; head: number; moved_output_held: number }[];
      };
      const held = (h: { layer: number; head: number }) => raw.holds.find((x) => x.layer === h.layer && x.head === h.head)?.moved_output_held ?? null;
      return { ...reading, total: raw.total, heads: raw.heads.map((h) => ({ ...h, held: held(h) })) };
    },

    /** The research agent (ADR-011). */
    listInvestigations: (signal?: AbortSignal) => request<{ investigations: Investigation[]; consent: string }>("GET", "/investigations", undefined, signal),
    getInvestigation: (id: string, signal?: AbortSignal) => request<InvestigationDetail>("GET", `/investigations/${encodeURIComponent(id)}`, undefined, signal),
    startInvestigation: (body: { question: string; project_id?: string | null; use_claude: boolean; consent: boolean; share_saved: boolean }) =>
      request<InvestigationDetail>("POST", "/investigations", body),
    /** Locks the setup and starts. */
    approveInvestigation: (id: string, setup: InvestigationSetup & { use_rule: boolean }) =>
      request<InvestigationDetail>("POST", `/investigations/${encodeURIComponent(id)}/setup`, setup),
    decideInvestigation: (id: string, body: InvestigationDecision) =>
      request<InvestigationDetail>("POST", `/investigations/${encodeURIComponent(id)}/decide`, body),
    continueInvestigation: (id: string) => request<InvestigationDetail>("POST", `/investigations/${encodeURIComponent(id)}/continue`),
    stopInvestigation: (id: string) => request<InvestigationDetail>("POST", `/investigations/${encodeURIComponent(id)}/stop`),
    replayInvestigation: (id: string) => request<InvestigationDetail>("POST", `/investigations/${encodeURIComponent(id)}/replay`),
    deleteInvestigation: (id: string) => request<void>("DELETE", `/investigations/${encodeURIComponent(id)}`),
    investigationReportUrl: (id: string, format: "html" | "md") => `${base}/investigations/${encodeURIComponent(id)}/report?format=${format}`,

    /** How this installation differs from the one that made the results, before repeating it. */
    replayCheck: (id: string) => request<ReplayCheck>("GET", `/investigations/${encodeURIComponent(id)}/replay-check`),
    setupFileUrl: (id: string) => `${base}/investigations/${encodeURIComponent(id)}/setup-file`,

    /** Projects, notes, comparing, files and storage (ADR-012). A null project means "not in a project". */
    listProjects: (signal?: AbortSignal) => request<ProjectList>("GET", "/projects", undefined, signal),
    getProject: (id: string | null, signal?: AbortSignal) => request<ProjectDetail>("GET", `/projects/${encodeURIComponent(id ?? "none")}`, undefined, signal),
    createProject: (body: { title: string; question?: string }) => request<Project>("POST", "/projects", body),
    updateProject: (id: string, change: { title?: string; question?: string; findings?: string }) => request<Project>("PATCH", `/projects/${encodeURIComponent(id)}`, change),
    deleteProject: (id: string, contents: boolean) => request<{ deleted: boolean }>("DELETE", `/projects/${encodeURIComponent(id)}${contents ? "?contents=true" : ""}`),
    moveToProject: (project_id: string | null, experiment_ids: string[], investigation_ids: string[]) =>
      request<{ moved: number }>("POST", "/projects/move", { project_id, experiment_ids, investigation_ids }),
    async listNotes(target: NoteTarget, targetId: string, projectId?: string | null, signal?: AbortSignal): Promise<Note[]> {
      const q = new URLSearchParams({ target, target_id: targetId });
      if (projectId) q.set("project_id", projectId);
      return (await request<{ notes: Note[] }>("GET", `/notes?${q.toString()}`, undefined, signal)).notes;
    },
    addNote: (body: { target: NoteTarget; target_id: string; project_id?: string | null; text: string }) => request<Note>("POST", "/notes", body),
    editNote: (id: string, text: string) => request<Note>("PATCH", `/notes/${encodeURIComponent(id)}`, { text }),
    deleteNote: (id: string) => request<void>("DELETE", `/notes/${encodeURIComponent(id)}`),
    compareInvestigations: (ids: string[], signal?: AbortSignal) => request<Comparison>("GET", `/compare?ids=${ids.map(encodeURIComponent).join(",")}`, undefined, signal),
    projectReportUrl: (id: string, format: "html" | "md") => `${base}/projects/${encodeURIComponent(id)}/report?format=${format}`,
    projectFileContents: (id: string) => request<ProjectFileContents>("GET", `/projects/${encodeURIComponent(id)}/file/contents`),
    async saveProjectFile(id: string, notes: boolean, captures: boolean): Promise<{ blob: Blob; name: string }> {
      const res = await send("GET", `/projects/${encodeURIComponent(id)}/file?notes=${notes}&captures=${captures}`);
      return { blob: await res.blob(), name: /filename="([^"]+)"/.exec(res.headers.get("content-disposition") ?? "")?.[1] ?? "project.aimd.zip" };
    },
    /** Opens a project file as a new project. A bad file is refused as a whole. */
    openProjectFile: (file: Blob) => request<{ project: Project; messages: string[] }>("POST", "/projects/open", file),
    /** Fills in the setup of a new investigation, which still waits for approval. */
    openSetupFile: (setup: unknown, projectId: string | null) =>
      request<{ id: string }>("POST", `/setup-file${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`, setup),
    featureQuality: () => request<Record<string, FeatureQuality>>("GET", "/feature-quality"),
    listModelComparisons: async () => (await request<{ comparisons: ModelComparisonRow[] }>("GET", "/comparisons")).comparisons,
    getModelComparison: (id: string) => request<ModelComparison>("GET", `/comparisons/${encodeURIComponent(id)}`),
    deleteModelComparison: (id: string) => request<void>("DELETE", `/comparisons/${encodeURIComponent(id)}`),
    listWatch: async () => (await request<{ comparisons: WatchRow[] }>("GET", "/watch")).comparisons,
    getWatch: (id: string) => request<WatchDetail>("GET", `/watch/${encodeURIComponent(id)}`),
    markWatch: (id: string, body: { layer: number; feature: number; mark: WatchMark["mark"]; reason: string }) => request<WatchDetail>("POST", `/watch/${encodeURIComponent(id)}/marks`, body),
    deleteWatch: (id: string) => request<void>("DELETE", `/watch/${encodeURIComponent(id)}`),
    storage: () => request<StorageOverview>("GET", "/storage"),
    deleteBigFiles: (project_id: string | null, kinds: StorageKind[]) => request<{ deleted: number; freed: number }>("POST", "/storage/delete-big", { project_id, kinds }),

    /** Suggested, approved, dismissed and already-run experiments (ADR-009). */
    listPlans: (experimentId: string, signal?: AbortSignal) =>
      request<PlanList>("GET", `/experiments/${encodeURIComponent(experimentId)}/plans`, undefined, signal),

    /** Read a saved graph and save what it suggests testing. Runs nothing on the model. */
    async suggestExperiments(
      experimentId: string,
      params: Omit<SuggestParams, "kind">,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {},
    ): Promise<PlanList> {
      const submitted = await sent(api.submitJob(experimentId, { ...params, kind: "suggest" }), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return request<PlanList>("POST", `/experiments/${encodeURIComponent(experimentId)}/plans`, { suggest_job_id: job.job_id }, cb.signal);
    },

    /** Lock this version of the plan and run it. One plan per call; there is no way to approve several. */
    approvePlan: (p: Pick<ExperimentPlan, "id" | "fingerprint">) =>
      request<ExperimentPlan>("POST", `/plans/${encodeURIComponent(p.id)}/approve`, { fingerprint: p.fingerprint }),
    editPlan: (id: string, change: { min_change?: number; control_seed?: number }) =>
      request<ExperimentPlan>("PATCH", `/plans/${encodeURIComponent(id)}`, change),
    dismissPlan: (id: string) => request<ExperimentPlan>("POST", `/plans/${encodeURIComponent(id)}/dismiss`),
    restorePlan: (id: string) => request<ExperimentPlan>("POST", `/plans/${encodeURIComponent(id)}/restore`),
    planReportUrl: (id: string, format: "html" | "md") => `${base}/plans/${encodeURIComponent(id)}/report?format=${format}`,
    /** Prompts a supported result can be checked on. */
    planPrompts: (id: string, signal?: AbortSignal) =>
      request<{ prompts: PlanPrompt[]; min: number; max: number }>("GET", `/plans/${encodeURIComponent(id)}/prompts`, undefined, signal),
    /** Suggests one test over all of these prompts. It runs only after approval. */
    checkAcross: (id: string, experiment_ids: string[]) =>
      request<PlanList>("POST", `/plans/${encodeURIComponent(id)}/across`, { experiment_ids }),
    varyPlan: (id: string, kind: "amplify" | "other_words") =>
      request<PlanList>("POST", `/plans/${encodeURIComponent(id)}/variants`, { kind }),

    /**
     * Submit an intervene job (the experiment's prompt, unchanged), poll it, and fetch the comparison of
     * the unmodified and the modified run.
     */
    async runIntervene(
      experimentId: string,
      params: Omit<InterveneParams, "kind">,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {},
    ): Promise<{ job: JobInfo; result: InterveneResult }> {
      const submitted = await sent(api.submitJob(experimentId, { ...params, kind: "intervene" }), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return { job, result: await api.getIntervention(job.job_id, cb.signal) };
    },

    /** Re-run a saved intervention with the same parameters (a new intervene job with reproduces_job_id). */
    reproduceJob: (jobId: string, signal?: AbortSignal) =>
      request<JobInfo>("POST", `/jobs/${encodeURIComponent(jobId)}/reproduce`, undefined, signal),

    /** Reproduce a saved intervention, poll the new job, and fetch its result (with result.reproduction). */
    async runReproduce(
      jobId: string,
      cb: { signal?: AbortSignal; intervalMs?: number; onJob?: (job: JobInfo) => void } = {},
    ): Promise<{ job: JobInfo; result: InterveneResult }> {
      const submitted = await sent(api.reproduceJob(jobId), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      return { job, result: await api.getIntervention(job.job_id, cb.signal) };
    },

    /** Fetch a finished intervene job's result, checking its kind. */
    async getIntervention(jobId: string, signal?: AbortSignal): Promise<InterveneResult> {
      const result = await api.getJobResult(jobId, signal);
      if (result.kind !== "intervene") {
        throw new ApiError("internal", `Expected an intervene result but got "${result.kind}".`);
      }
      return result as InterveneResult;
    },

    /** Poll GET /jobs/{id} until the job is succeeded, failed or cancelled. */
    async pollJob(jobId: string, opts: PollOptions = {}): Promise<JobInfo> {
      const interval = opts.intervalMs ?? 1000;
      try {
        for (;;) {
          const job = await api.getJob(jobId, opts.signal);
          opts.onUpdate?.(job);
          if (TERMINAL_STATUSES.includes(job.status)) return job;
          await sleep(interval, opts.signal);
        }
      } catch (e) {
        stopIfAsked(jobId, opts.signal);
        throw e;
      }
    },

    /**
     * The Prompt & Output flow: create an experiment, submit a generate job, poll it, fetch its result.
     * A failed or cancelled job is thrown as an ApiError carrying the job's own error.
     */
    async runGenerate(
      create: ExperimentCreate,
      generation: GenerateParams["generation"],
      cb: RunGenerateCallbacks = {},
    ): Promise<RunGenerateOutcome> {
      const experiment = await api.createExperiment(create, cb.signal);
      cb.onExperiment?.(experiment);
      const submitted = await sent(api.submitJob(experiment.id, { kind: "generate", prompt: create.prompt, generation }), cb.signal);
      cb.onJob?.(submitted);
      const job = await api.pollJob(submitted.job_id, { intervalMs: cb.intervalMs, signal: cb.signal, onUpdate: cb.onJob });
      if (job.status !== "succeeded") throw jobFailure(job);
      const result = await api.getJobResult(job.job_id, cb.signal);
      if (result.kind !== "generate") {
        throw new ApiError("internal", `Expected a generate result but got "${result.kind}".`);
      }
      return { experiment, job, result };
    },
  };
  return api;
}

export function jobFailure(job: JobInfo): ApiError {
  if (job.error) return new ApiError(job.error.code, job.error.message, job.error.hint ?? null);
  if (job.status === "cancelled") return new ApiError("aborted", "The job was cancelled.");
  return new ApiError("internal", `The job ended with status "${job.status}" and no error details.`);
}

export type Api = ReturnType<typeof createApi>;

export const MOCK_MODE = import.meta.env.VITE_MOCK === "1";

// The mock is imported lazily so production builds do not include it.
const mockedFetch: FetchLike = (input, init) => import("./mock").then((m) => m.mockFetch(input, init));

export const api: Api = createApi(MOCK_MODE ? mockedFetch : (input, init) => fetch(input, init));
