// In-browser fake of the backend API (docs/api-spec.md). Enabled with VITE_MOCK=1 (`npm run dev:mock`).
// Responses follow the shapes in src/aimd/contracts.py; fit-check uses the same formula as aimd.fitcheck.
//
// Mock behaviour worth knowing:
// - The fake worker is an 8 GB GPU with the qwen3 transcoders cached.
// - Gated models (Llama, Gemma) fail with gated_model_no_access: the fake worker has no Hugging Face token.
// - A prompt containing "#oom" fails with out_of_memory, "#fail" with an internal error.
// - Jobs stay queued ~0.6 s, then run for ~2.5 s with rising progress.
// - capture_activations jobs are supported; GET /api/jobs/{id}/activations returns deterministic fake
//   activations (64 dims per vector) with the same statistics the worker computes.
// - The seeded "Capital of France" experiment already has a capture and a feature extraction, so the
//   feature <-> activation links (Feature explorer "Where it reads from", inspector feature list) work at once.
// - A prompt containing "#retokenize" gives its extract_features job different input_token_ids than the
//   experiment, to show the "positions do not line up" warning instead of links.
// - attribute jobs return a small hand-made graph (tokens -> features -> outputs, some negative edges).
//   A prompt containing "#big" gives a synthetic 1,500-node / 25,000-edge graph ("#big=5000" for 5,000 nodes)
//   to check large graphs in the browser; "#noreserve" gives a graph without hidden connections (like old
//   graphs). Chosen output tokens (target_token_ids / target_tokens) replace the explained ones.
// - intervene jobs shift the next-token probabilities deterministically: setting a feature to 0 moves the
//   top token one way, scaling it up moves it the other (which way depends on the feature number).

import { summarizeVector } from "./activations";
import { mockCircuit } from "./circuitMock";
import { applyTargets, attachReserve, bigGraphFor, mockGraphSummary, mockNeighbours } from "./graphMock";
import { SAFETY_MARGIN, breakdownTotal, estimateMemory, transcodersFor } from "./logic";
import type {
  ActivationChange,
  AppliedIntervention,
  AttentionMode,
  Note,
  Project,
  ControlRun,
  Evidence,
  InterventionRun,
  Reproduction,
  AttributeParams,
  AttributeResult,
  CircuitList,
  CircuitPattern,
  CircuitResult,
  CircuitSummary,
  GraphEdge,
  GraphNode,
  DictionaryFeature,
  FeatureLabel,
  FiringsStatus,
  ExperimentUpdate,
  ActiveFeature,
  ExtractFeaturesResult,
  ActivationComponent,
  ActivationRow,
  ActivationView,
  ErrorCode,
  Experiment,
  ExperimentCreate,
  FitCheckRequest,
  FitCheckResponse,
  GenerateParams,
  GenerateResult,
  InterveneParams,
  InterveneResult,
  JobInfo,
  JobParams,
  JobResult,
  LoadConfig,
  ModelSpec,
  ModelsResponse,
  ReproMetadata,
  TokenProb,
  TranscoderSetSpec,
} from "./types";

export const MOCK_REGISTRY: ModelsResponse = {
  models: [
    {
      id: "qwen3-0.6b", display_name: "Qwen3 0.6B", hf_repo: "Qwen/Qwen3-0.6B",
      revision: "c1899de289a04d12100db370d81485cdf75e47ca", architecture: "qwen3", backend: "transformerlens",
      role: "development", gated: false, n_params: 751632384, n_layers: 28, d_model: 1024, d_mlp: 3072,
      vocab_size: 151936, native_dtype: "bfloat16",
    },
    {
      id: "llama-3.2-1b", display_name: "Llama 3.2 1B", hf_repo: "meta-llama/Llama-3.2-1B",
      revision: "4e20de362430cd3b72f300e6b0f18e50e7166e08", architecture: "llama", backend: "transformerlens",
      role: "development", gated: true, n_params: 1235814400, n_layers: 16, d_model: 2048, d_mlp: 8192,
      vocab_size: 128256, native_dtype: "bfloat16",
    },
    {
      id: "gemma-2-2b", display_name: "Gemma 2 2B", hf_repo: "google/gemma-2-2b",
      revision: "c5ebcd40d208330abc697524c919956e692655cf", architecture: "gemma2", backend: "transformerlens",
      role: "reference", gated: true, n_params: 3204165888, n_layers: 26, d_model: 2304, d_mlp: 9216,
      vocab_size: 256000, native_dtype: "float32",
    },
  ],
  transcoder_sets: [
    {
      id: "qwen3-0.6b-plt-lowl0", model_id: "qwen3-0.6b", hf_repo: "mwhanna/qwen3-0.6b-transcoders-lowl0",
      revision: "f28e5268fa1f3f685e028a8ba64a553e862dc7c3", circuit_tracer_ref: "mwhanna/qwen3-0.6b-transcoders-lowl0",
      kind: "per_layer", n_layers: 28, d_model: 1024, width: 163840, stored_dtype: "bfloat16", has_skip: false,
      download_gb: 18.8, feature_input_hook: "mlp.hook_in", feature_output_hook: "mlp.hook_out",
    },
    {
      id: "llama-3.2-1b-plt", model_id: "llama-3.2-1b", hf_repo: "mntss/transcoder-Llama-3.2-1B",
      revision: "c37a82c1ec4cea30d424850d159b17b720ce19e2", circuit_tracer_ref: "llama",
      kind: "per_layer", n_layers: 16, d_model: 2048, width: 131072, stored_dtype: "bfloat16", has_skip: true,
      download_gb: 17.32, feature_input_hook: "hook_resid_mid", feature_output_hook: "hook_mlp_out",
    },
    {
      id: "gemma-scope-plt-16k", model_id: "gemma-2-2b", hf_repo: "mwhanna/gemma-scope-transcoders",
      revision: "3412e19be8f72d47f8683cb92028a46513222b2b", circuit_tracer_ref: "gemma",
      kind: "per_layer", n_layers: 26, d_model: 2304, width: 16384, stored_dtype: "float32", has_skip: false,
      download_gb: 7.86, feature_input_hook: "ln2.hook_normalized", feature_output_hook: "hook_mlp_out",
    },
  ],
};

const WORKER = {
  worker_id: "mock-worker-1",
  device_name: "NVIDIA GeForce RTX 4060 (mock)",
  free_memory_gb: 7.2,
  native_bf16: true,
  cached_assets: ["qwen3-0.6b", "qwen3-0.6b-plt-lowl0"],
  software: { python: "3.11.9", torch: "2.5.1", cuda: "12.4", transformers: "4.46.3", transformer_lens: "2.15.0", circuit_tracer: "0.3.0" },
};

const QUEUED_MS = 600;
const RUN_MS = 2500;

// ---- helpers -------------------------------------------------------------

/** Feature descriptions written through the mock "Describe" endpoint. */
/** Every description written, oldest first, by feature key. */
const mockLabels = new Map<string, FeatureLabel[]>();
/** When collecting each feature's firings started. */
const mockFirings = new Map<string, number>();
const MOCK_COLLECT_MS = 400;

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function apiError(status: number, code: ErrorCode, message: string, hint: string | null = null): Response {
  return json(status, { error: { code, message, hint } });
}

function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

function resolve(load: LoadConfig): { model: ModelSpec; tc: TranscoderSetSpec } | Response {
  const model = MOCK_REGISTRY.models.find((m) => m.id === load.model_id);
  if (!model) {
    const known = MOCK_REGISTRY.models.map((m) => m.id).join(", ");
    return apiError(400, "unsupported_model", `Model '${load.model_id}' is not supported. Supported models: ${known}.`);
  }
  const tc = MOCK_REGISTRY.transcoder_sets.find((t) => t.id === load.transcoder_set_id);
  if (!tc || tc.model_id !== model.id) {
    const options = transcodersFor(MOCK_REGISTRY.transcoder_sets, model.id).map((t) => t.id).join(", ") || "none";
    return apiError(
      400,
      "incompatible_assets",
      `Transcoder set '${load.transcoder_set_id}' cannot be used with '${model.id}'. Compatible sets for '${model.id}': ${options}.`,
    );
  }
  return { model, tc };
}

export function mockFitCheck(req: FitCheckRequest): FitCheckResponse | Response {
  const r = resolve(req.load);
  if (r instanceof Response) return r;
  const { model, tc } = r;
  const load = req.load;
  const breakdown = estimateMemory(model, tc, load, req.job_type);
  const needed = breakdownTotal(breakdown);
  const available = Math.round(WORKER.free_memory_gb * (1 - SAFETY_MARGIN) * 1000) / 1000;
  const warnings: string[] = [];
  const suggestions: string[] = [];
  if (model.gated) warnings.push(`${model.display_name} is gated: the worker needs a Hugging Face token with access.`);
  if (load.dtype === "float16" && model.native_dtype !== "float16") {
    warnings.push(
      `${model.display_name} was trained in ${model.native_dtype}; float16 can overflow. Compare against a float32 baseline before trusting results.`,
    );
  }
  if (load.lazy_encoder || load.lazy_decoder) warnings.push("Lazy transcoder weights are read from disk on access: slower, but far less memory.");
  if (!WORKER.cached_assets.includes(tc.id)) warnings.push(`Transcoders are not cached on this worker; first run downloads ~${tc.download_gb} GB.`);

  const fits = needed <= available;
  if (!fits) {
    const trials: [string, LoadConfig][] = [];
    if (load.dtype === "float32") trials.push(["use float16", { ...load, dtype: "float16" }]);
    if (!load.lazy_decoder) trials.push(["enable lazy_decoder", { ...load, lazy_decoder: true }]);
    if (!load.lazy_encoder) trials.push(["enable lazy_encoder", { ...load, lazy_encoder: true }]);
    if (load.dtype === "float32" && !load.lazy_encoder) {
      trials.push(["use float16 and enable lazy_encoder + lazy_decoder", { ...load, dtype: "float16", lazy_encoder: true, lazy_decoder: true }]);
    }
    for (const [label, alt] of trials) {
      const altNeeded = breakdownTotal(estimateMemory(model, tc, alt, req.job_type));
      if (altNeeded <= available) suggestions.push(`${label} (estimated ${altNeeded} GB)`);
    }
    if (suggestions.length === 0) {
      const floor = breakdownTotal(estimateMemory(model, tc, { ...load, dtype: "float16", lazy_encoder: true, lazy_decoder: true }, req.job_type));
      suggestions.push(`Use a worker with at least ${(floor / (1 - SAFETY_MARGIN)).toFixed(1)} GB free GPU memory (e.g. a rented GPU).`);
    }
  }
  return {
    fits,
    estimated_gb: needed,
    available_gb: available,
    headroom_gb: Math.round((available - needed) * 1000) / 1000,
    breakdown,
    warnings,
    suggestions,
  };
}

/** Naive word-piece split that keeps leading spaces, like BPE tokenizers do. */
export function mockTokenize(prompt: string): string[] {
  return prompt.match(/\s*[A-Za-z]+|\s*\d|\s*[^\sA-Za-z\d]|\s+$/g) ?? [];
}

function tokenId(tok: string): number {
  let h = 2166136261;
  for (let i = 0; i < tok.length; i++) h = Math.imul(h ^ tok.charCodeAt(i), 16777619);
  return (h >>> 0) % 150000;
}

const CONTINUATIONS: [RegExp, string, string[]][] = [
  [/capital of france/i, " Paris. Paris is also the largest city in France.", [" Paris", " the", " a", " located", " Lyon"]],
  [/capital of texas|dallas/i, " Austin. The city is located in Travis County.", [" Austin", " Dallas", " Houston", " the", " San"]],
  [/opposite of/i, " small. Words with opposite meanings are called antonyms.", [" small", " little", " tiny", " short", " the"]],
];

/** Deterministic fake features: a few per token per layer, with one "Paris-like" feature late. */
function fakeFeatures(prompt: string, nLayers: number, tokenIds: number[]): { result: ExtractFeaturesResult; tokenIds: number[] } {
  const input = mockTokenize(prompt);
  const features: ActiveFeature[] = [];
  input.forEach((tok, position) => {
    const seed = tokenId(tok);
    for (let layer = 0; layer < nLayers; layer++) {
      for (let k = 0; k < 4; k++) {
        const feature = (seed * 31 + layer * 977 + k * 7919) % 163840;
        const activation = Number((((seed + layer * 13 + k * 5) % 97) / 10 + 0.1 * (layer + 1)).toFixed(3));
        features.push({ layer, position, feature, activation });
      }
      // One feature shared across tokens, strongest at the end, so token shading has something to show.
      if (layer === nLayers - 4) features.push({ layer, position, feature: 16259, activation: Number((2 + position * 1.5).toFixed(3)) });
    }
  });
  return { result: { kind: "extract_features", input_tokens: input, features }, tokenIds };
}

function fakeGenerate(params: GenerateParams): { result: GenerateResult; tokenIds: number[] } {
  const input = mockTokenize(params.prompt);
  const match = CONTINUATIONS.find(([re]) => re.test(params.prompt));
  const text = match?.[1] ?? " the model continues the text with a plausible sentence about the topic.";
  const candidates = match?.[2] ?? [" the", " a", " and", ",", " of"];
  const probsRaw = [0.62, 0.14, 0.07, 0.04, 0.025];
  const top: TokenProb[] = candidates.map((t, i) => ({ token: t, token_id: tokenId(t), prob: probsRaw[i] ?? 0.01 }));
  const outTokens = mockTokenize(text).slice(0, params.generation.max_new_tokens);
  return {
    result: {
      kind: "generate",
      input_tokens: input,
      output_text: outTokens.join(""),
      output_token_ids: outTokens.map(tokenId),
      next_token_top_k: top,
    },
    tokenIds: input.map(tokenId),
  };
}

// ---- fake intervention -----------------------------------------------------

/** A feature's fake activation at one token: the fake extraction's value, else a hash-based one (0 for some). */
function mockFeatureActivation(features: readonly ActiveFeature[], layer: number, position: number, feature: number): number {
  const hit = features.find((f) => f.layer === layer && f.position === position && f.feature === feature);
  if (hit) return hit.activation;
  const h = hash("act", layer, position, feature);
  return h % 4 === 0 ? 0 : Number(((h % 60) / 10 + 0.5).toFixed(3));
}

/** +1 if raising this feature raises the top token in the mock, -1 if it lowers it. L*:16259 is the "Paris" feature. */
function mockSupports(layer: number, feature: number): number {
  if (feature === 16259) return 1;
  return hash(layer, feature) % 2 === 0 ? 1 : -1;
}

function mockRun(
  mode: AttentionMode,
  baseline: TokenProb[],
  shift: number,
  targetId: number,
  changed: ActivationChange[],
  generated: string | null,
): InterventionRun {
  // Attention free lets the rest of the model make up for part of the change (ADR-004: 0.11 vs 0.34).
  const s = mode === "frozen" ? shift : shift * 0.6;
  const rest = 1 - baseline.reduce((a, t) => a + t.prob, 0);
  const raw = baseline.map((t, i) => (i === 0 ? t.prob * Math.exp(s) : t.prob * Math.exp(-s / 4)));
  const z = raw.reduce((a, b) => a + b, 0) + rest;
  const modified: TokenProb[] = baseline
    .map((t, i) => ({ ...t, prob: Number((raw[i]! / z).toFixed(4)) }))
    .sort((a, b) => b.prob - a.prob);
  const q = new Map(modified.map((t) => [t.token_id, t.prob]));
  let kl = baseline.reduce((a, t) => a + t.prob * Math.log(t.prob / Math.max(q.get(t.token_id) ?? 1e-9, 1e-9)), 0);
  kl += rest > 0 ? rest * Math.log(rest / (rest / z)) : 0;
  const before = baseline.find((t) => t.token_id === targetId)?.prob ?? 0;
  const after = q.get(targetId) ?? 0;
  return {
    mode,
    baseline_top_k: baseline,
    modified_top_k: modified,
    kl_divergence: Number(Math.max(kl, 0).toFixed(6)),
    target_prob_before: before,
    target_prob_after: after,
    delta_target_prob: Number((after - before).toFixed(6)),
    generated_text: generated,
    changed_features: changed.map((c) => ({ ...c, after: Number((c.before + (c.after - c.before) * (mode === "frozen" ? 1 : 0.7)).toFixed(3)) })),
    seconds: mode === "frozen" ? 24.6 : 0.7,
  };
}

/**
 * Deterministic fake intervention (ADR-004 shape): the baseline is the generate job's next-token list; each
 * mode multiplies the top token's probability by a factor that depends on how far each feature was moved from
 * its (fake) activation. Matched controls, evidence and out-of-range flags are filled in as the API would.
 */
function fakeIntervene(params: InterveneParams, nLayers: number, ids: number[], expId: string): MockJob["outcome"] {
  const n = ids.length;
  for (const iv of params.interventions) {
    if (iv.layer >= nLayers || iv.position >= n || iv.position < 0) {
      return {
        error: {
          code: "invalid_request",
          message: `Intervention at layer ${iv.layer}, position ${iv.position} is out of range for ${n} tokens and ${nLayers} layers.`,
          hint: "Pick token positions and a layer that exist in this prompt and model.",
        },
      };
    }
  }
  const feats = fakeFeatures(params.prompt, nLayers, ids).result.features;
  const applied: AppliedIntervention[] = [];
  for (const iv of params.interventions) {
    const orig = mockFeatureActivation(feats, iv.layer, iv.position, iv.feature);
    let value = iv.value;
    if (iv.op === "suppress") value = 0;
    else if (iv.op === "scale" && iv.scale != null) value = Number((orig * iv.scale).toFixed(6));
    else if (iv.op === "patch" && iv.source) {
      const srcPrompt = iv.source.experiment_id ? (experiments.get(iv.source.experiment_id)?.prompt ?? params.prompt) : params.prompt;
      const srcTokens = mockTokenize(srcPrompt);
      if (iv.source.position >= srcTokens.length) {
        return {
          error: {
            code: "invalid_request",
            message: `The patch source has no token ${iv.source.position} (its prompt has ${srcTokens.length} tokens).`,
            hint: "Pick a token position that exists in the source prompt.",
          },
        };
      }
      const srcFeats = srcPrompt === params.prompt ? feats : fakeFeatures(srcPrompt, nLayers, []).result.features;
      value = mockFeatureActivation(srcFeats, iv.layer, iv.source.position, iv.feature);
    }
    const ref = mockDictionaryFeature(iv.layer, iv.feature)?.max_activation ?? null;
    applied.push({
      intervention: { ...iv, value },
      original_activation: orig,
      location: `MLP output, layer ${iv.layer}, token ${iv.position}`,
      reference_max: ref,
      out_of_range: value < 0 || (ref !== null && value > ref),
    });
  }

  const base = fakeGenerate({ kind: "generate", prompt: params.prompt, generation: params.generation ?? { max_new_tokens: 16, temperature: 0, top_p: 1, seed: 0 } });
  const baseline = base.result.next_token_top_k;
  const targetId = params.target_token_id ?? baseline[0]!.token_id;
  const targetTok = baseline.find((t) => t.token_id === targetId) ?? baseline[0]!;
  let shift = 0;
  for (const a of applied) {
    const d = a.intervention.value - a.original_activation;
    shift += 0.6 * mockSupports(a.intervention.layer, a.intervention.feature) * Math.sign(d) * Math.log1p(Math.abs(d));
  }
  shift /= Math.max(1, Math.sqrt(applied.length));
  // A measured token other than the top one moves the opposite way, more weakly.
  const sign = targetTok.token_id === baseline[0]!.token_id ? 1 : -0.25;

  // Downstream features that changed (later layers, mostly at the last token).
  const minLayer = Math.min(...applied.map((a) => a.intervention.layer));
  const changed: ActivationChange[] =
    params.capture_changes === false || shift === 0
      ? []
      : feats
          .filter((f) => f.layer > minLayer && !applied.some((a) => a.intervention.layer === f.layer && a.intervention.feature === f.feature))
          .sort((a, b) => hash("chg", a.layer, a.position, a.feature) - hash("chg", b.layer, b.position, b.feature))
          .slice(0, 20)
          .map((f) => ({ ...f, before: f.activation, after: Number(Math.max(0, f.activation * (1 + shift * ((hash(f.feature) % 7) - 3) / 6)).toFixed(3)) }))
          .map(({ activation: _a, ...c }) => c)
          .sort((a, b) => Math.abs(b.after - b.before) - Math.abs(a.after - a.before));

  const legacy = !params.modes || params.modes.length === 0;
  const modes: AttentionMode[] = legacy ? [params.freeze_attention === false ? "free" : "frozen"] : params.modes!;
  const genModes = legacy ? modes : (params.generation_modes ?? ["free"]);
  const runs = modes.map((mode) => {
    let generated: string | null = null;
    if (params.generation && genModes.includes(mode)) {
      const s = mode === "frozen" ? shift : shift * 0.6;
      const words = mockTokenize(s > -0.8 ? base.result.output_text : `${baseline[1]!.token} is what the modified model says instead.`);
      generated = words.slice(0, params.generation.max_new_tokens).join("");
    }
    return mockRun(mode, baseline, shift * sign, targetTok.token_id, changed, generated);
  });
  const main = runs.find((r) => r.mode === "free") ?? runs[0]!;

  // Matched controls: the same relative change on random features active at the same layer and tokens.
  const nControls = params.controls ?? 0;
  const controls: ControlRun[] = [];
  let controlsNote: string | null = null;
  if (nControls > 0) {
    if (applied.every((a) => a.original_activation === 0)) {
      controlsNote = "No controls ran: the feature is not active at the chosen tokens, so there is nothing to match.";
    } else {
      const strong = applied[0]!.intervention.feature !== 16259 && hash("ctl", minLayer, applied[0]!.intervention.feature) % 3 === 0;
      for (let i = 0; i < nControls; i++) {
        const h = hash("ctl", i, params.control_seed ?? 0, applied[0]!.intervention.feature);
        const r = strong ? ((h % 140) / 100) : ((h % 90) / 100 - 0.3);
        controls.push({
          interventions: applied.map((a) => ({ ...a.intervention, feature: (a.intervention.feature * 7 + h) % 163840 })),
          original_activations: applied.map((a) => Number((a.original_activation * (0.5 + (h % 100) / 100)).toFixed(3))),
          delta_target_prob: Number((main.delta_target_prob * r).toFixed(6)),
          kl_divergence: Number((main.kl_divergence * Math.abs(r)).toFixed(6)),
        });
      }
    }
  }

  // Evidence (ADR-004 decision 7), as the API computes it.
  const outOfRange = applied.some((a) => a.out_of_range);
  const tok = JSON.stringify(targetTok.token);
  const pts = (x: number) => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(1)}`;
  const modeName = main.mode === "free" ? "attention free" : "attention fixed";
  const effect = Math.abs(main.delta_target_prob) >= 0.05 || main.kl_divergence >= 0.01;
  const reasons: string[] = [
    effect
      ? `With ${modeName}, p(${tok}) changed by ${pts(main.delta_target_prob)} points and KL is ${main.kl_divergence.toFixed(3)} (thresholds: 5 points or KL 0.01).`
      : `With ${modeName}, p(${tok}) changed by ${pts(main.delta_target_prob)} points and KL is ${main.kl_divergence.toFixed(4)}: below both thresholds (5 points, KL 0.01).`,
  ];
  const kind = params.circuit_job_id ? "random sets of features" : "comparisons";
  const beaten = controls.filter((c) => Math.abs(main.delta_target_prob) > Math.abs(c.delta_target_prob)).length;
  if (controls.length > 0) {
    reasons.push(
      beaten === controls.length
        ? `Larger than all ${controls.length} ${kind}.`
        : `Larger than only ${beaten} of ${controls.length} ${kind}, so a similar edit to other features here can do as much.`,
    );
  } else {
    reasons.push("No comparisons were run.");
  }
  const hasGraph = [...jobs.values()].some((j) => j.info.experiment_id === expId && j.params.kind === "attribute" && !("error" in j.outcome));
  const direction: Evidence["graph_direction"] = !hasGraph ? "no_graph" : hash("dir", minLayer) % 5 === 0 ? "not_in_graph" : "agrees";
  reasons.push(
    direction === "no_graph"
      ? "This prompt has no attribution graph, so the direction was not checked against it."
      : direction === "agrees"
        ? "The change is in the direction the attribution graph predicts."
        : "The feature is not in this prompt's attribution graph, so the direction could not be checked.",
  );
  let level = effect ? 1 : 0;
  if (effect && controls.length >= 10 && beaten === controls.length) level = 2;
  if (outOfRange && level > 1) {
    level = 1;
    reasons.push("A value is outside the feature's usual range, so the evidence counts as level 1 at most.");
  }
  const labels = ["No measurable effect on this prompt", "Changes the output on this prompt", params.circuit_job_id ? "Larger than 10 random sets of features, which are only loosely alike" : "Larger than all 10 comparisons on this prompt"];
  const evidence: Evidence = {
    level,
    label: labels[level]!,
    reasons,
    graph_direction: direction,
    controls_beaten: controls.length ? beaten : null,
    controls_run: controls.length,
    thresholds: { delta_target_prob: 0.05, kl_divergence: 0.01 },
  };

  const reproduction: Reproduction | null = params.reproduces_job_id
    ? params.prompt.includes("#nondeterministic")
      ? { of_job_id: params.reproduces_job_id, max_abs_diff: 0.0031, matches: false, tolerance: 1e-4 }
      : { of_job_id: params.reproduces_job_id, max_abs_diff: 0.00002, matches: true, tolerance: 1e-4 }
    : null;

  const first = runs[0]!;
  const result: InterveneResult = {
    kind: "intervene",
    freeze_attention: first.mode === "frozen",
    baseline_top_k: first.baseline_top_k,
    modified_top_k: first.modified_top_k,
    kl_divergence: first.kl_divergence,
    generated_text: runs.find((r) => r.generated_text != null)?.generated_text ?? null,
    interventions: params.interventions,
    generation: params.generation ?? null,
    target_token: targetTok,
    runs,
    applied,
    controls: nControls > 0 ? controls : null,
    controls_note: controlsNote,
    out_of_range: outOfRange,
    evidence,
    reproduction,
    circuit_job_id: params.circuit_job_id ?? null,
    control_quality: params.circuit_job_id ? { within_half: 0.9, same_layer: 1, total_activation: 0.85 } : null,
  };
  return { result, tokenIds: ids };
}

/** An old-style saved result (before ADR-004): one run, no evidence. */
function toLegacyResult(r: InterveneResult): InterveneResult {
  return {
    kind: "intervene",
    freeze_attention: r.freeze_attention,
    baseline_top_k: r.baseline_top_k,
    modified_top_k: r.modified_top_k,
    kl_divergence: r.kl_divergence,
    generated_text: r.generated_text ?? null,
    interventions: (r.interventions ?? []).map(({ layer, position, feature, value }) => ({ layer, position, feature, value })),
    generation: r.generation ?? null,
  };
}

// ---- fake attribution graph ------------------------------------------------

/**
 * Deterministic fake attribution graph: tokens feed early features at their own position, features feed
 * later ones (mostly toward the last position), late features feed the output tokens. A few edges are
 * negative and a few error nodes take part, so every part of the graph view has something to show.
 */
function fakeGraph(prompt: string, nLayers: number, ids: number[]): { result: AttributeResult; tokenIds: number[] } {
  const input = mockTokenize(prompt);
  const last = input.length - 1;
  let seed = tokenId(prompt) || 1;
  const rand = () => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return (seed % 10000) / 10000;
  };
  const match = CONTINUATIONS.find(([re]) => re.test(prompt));
  const candidates = (match?.[2] ?? [" the", " a", " and", ",", " of"]).slice(0, 4);
  const probs = [0.62, 0.14, 0.07, 0.04];
  const nodes: GraphNode[] = input.map((t, position) => ({ id: `t:P${position}`, kind: "token", position, label: t }));
  const logits: GraphNode[] = candidates.map((t) => ({ id: `l:${tokenId(t)}`, kind: "logit", position: last, label: t }));
  const edges: GraphEdge[] = [];
  const layers = [1, 3, 6, 10, 14, 18, 22, nLayers - 4, nLayers - 2].filter((l) => l < nLayers);
  const byLayer: GraphNode[][] = [];
  layers.forEach((layer, li) => {
    const row: GraphNode[] = [];
    const count = li < 3 ? Math.min(input.length, 6) : 4;
    for (let k = 0; k < count; k++) {
      const position = li < 3 ? Math.max(0, last - k) : k === 0 ? last : Math.max(0, last - 1 - Math.floor(rand() * 3));
      const feature = layer === nLayers - 4 && k === 0 ? 16259 : (tokenId(input[position]!) * 7 + layer * 977 + k * 131) % 163840;
      const id = `f:L${layer}:P${position}:${feature}`;
      if (row.some((n) => n.id === id)) continue;
      row.push({ id, kind: "feature", layer, position, feature, activation: Number((1 + rand() * 9).toFixed(3)) });
    }
    if (li % 3 === 1) row.push({ id: `e:L${layer}:P${last}`, kind: "error", layer, position: last });
    byLayer.push(row);
    nodes.push(...row);
  });
  const w = (scale: number) => Number(((rand() * 0.8 + 0.2) * scale * (rand() < 0.15 ? -1 : 1)).toFixed(4));
  for (const f of byLayer[0] ?? []) edges.push({ source: `t:P${f.position}`, target: f.id, weight: w(1) });
  for (let li = 1; li < byLayer.length; li++) {
    for (const f of byLayer[li]!) {
      if (f.kind === "error") continue;
      const prev = [...byLayer[li - 1]!, ...(byLayer[li - 2] ?? [])];
      for (const src of prev) if (rand() < 0.45) edges.push({ source: src.id, target: f.id, weight: w(0.9 - li * 0.05) });
      if (rand() < 0.3) edges.push({ source: `t:P${f.position}`, target: f.id, weight: w(0.3) });
    }
  }
  const top = byLayer[byLayer.length - 1] ?? [];
  const second = byLayer[byLayer.length - 2] ?? [];
  logits.forEach((l, i) => {
    for (const src of [...top, ...second]) if (i === 0 || rand() < 0.4) edges.push({ source: src.id, target: l.id, weight: w(i === 0 ? 1 : 0.4) });
  });
  nodes.push(...logits);
  return {
    result: {
      kind: "attribute",
      input_tokens: input,
      logit_targets: candidates.map((t, i) => ({ token: t, token_id: tokenId(t), prob: probs[i] ?? 0.01 })),
      nodes,
      edges,
      n_active_features: nodes.filter((n) => n.kind === "feature").length * 12,
      pruning: {
        method: "mock: hand-made graph",
        node_threshold: 0.8,
        edge_threshold: 0.98,
        replacement_score: 0.41,
        completeness_score: 0.85,
        n_feature_nodes_kept: nodes.filter((n) => n.kind === "feature").length,
        n_edges_kept: edges.length,
        edge_weight: "estimated direct attribution (not a validated causal effect)",
      },
    },
    tokenIds: ids,
  };
}

// ---- fake activations ----------------------------------------------------

const MOCK_DIM = 64;
const CAPTURE_COMPONENTS: ActivationComponent[] = ["resid_pre", "mlp_in", "mlp_out", "attn_out", "logits"];

function hash(...parts: (string | number)[]): number {
  return tokenId(parts.join("|")) + 1;
}

/** Small deterministic PRNG (mulberry32) returning standard-normal-ish samples. */
function gaussian(seed: number): () => number {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
}

/** A plausible-looking activation vector: residual norm grows with depth, BOS is an outlier. */
export function mockActivationVector(component: ActivationComponent, layer: number, position: number, token: string, nLayers: number): number[] {
  const rnd = gaussian(hash(component, layer, position, token));
  const depth = nLayers > 1 ? layer / (nLayers - 1) : 0;
  const scale =
    component === "resid_pre" ? 1 + 6 * depth
    : component === "mlp_in" ? 1
    : component === "mlp_out" ? 0.5 + 3 * depth * depth
    : component === "attn_out" ? 0.8 + Math.sin(depth * Math.PI) * 1.5
    : 4;
  const v = Array.from({ length: MOCK_DIM }, () => rnd() * scale);
  if (component === "resid_pre" && v.length > 7) {
    v[7] = (v[7] ?? 0) + (position === 0 ? 60 : 8) * (0.3 + depth); // a "massive activation" dimension
  }
  return v.map((x) => Math.round(x * 1e4) / 1e4);
}

export function mockActivationView(
  tokens: readonly string[],
  nLayers: number,
  q: { component: ActivationComponent; layer: number | null; positions: number[] | null; summary: boolean },
): ActivationView {
  const layers = q.component === "logits" ? [-1] : Array.from({ length: nLayers }, (_, i) => i);
  const rows: ActivationRow[] = [];
  for (const layer of q.layer !== null ? [q.layer] : layers) {
    for (let position = 0; position < tokens.length; position++) {
      if (q.positions && !q.positions.includes(position)) continue;
      const token = tokens[position] ?? "";
      const values = mockActivationVector(q.component, layer, position, token, nLayers);
      const row: ActivationRow = { layer, position, token, ...summarizeVector(values) };
      if (!q.summary) row.values = values;
      rows.push(row);
    }
  }
  return { component: q.component, layers, tokens: [...tokens], rows };
}

// Graph extras (graphMock.ts): "#big" prompts give a large synthetic graph, chosen output tokens replace
// the explained ones, and every graph but one from a "#noreserve" prompt gets hidden connections.
function mockAttributeExtras(outcome: { result: AttributeResult; tokenIds: number[] }, params: AttributeParams): MockJob["outcome"] {
  const big = bigGraphFor(params.prompt, outcome.result.input_tokens);
  const base = big ?? outcome.result;
  const r = applyTargets(base, params, tokenId);
  if ("error" in r) return { error: r.error };
  return { result: params.prompt.includes("#noreserve") ? r.result : attachReserve(r.result), tokenIds: outcome.tokenIds };
}

// ---- state ---------------------------------------------------------------

interface MockJob {
  info: JobInfo;
  submittedAt: number;
  params: JobParams;
  load: LoadConfig;
  outcome: { result: JobResult; tokenIds: number[] } | { error: { code: ErrorCode; message: string; hint: string | null } };
}

const experiments = new Map<string, Experiment>();
const jobs = new Map<string, MockJob>();

function repro(load: LoadConfig, model: ModelSpec, tc: TranscoderSetSpec, params: JobParams, ids: number[]): ReproMetadata {
  const generation = params.kind === "generate" ? params.generation : params.kind === "intervene" ? (params.generation ?? null) : null;
  return {
    model_id: model.id, model_revision: model.revision, transcoder_set_id: tc.id, transcoder_revision: tc.revision,
    dtype: load.dtype, lazy_encoder: load.lazy_encoder, lazy_decoder: load.lazy_decoder, offload: load.offload,
    seed: generation?.seed ?? null, generation, input_token_ids: ids, tokenizer_repo: model.hf_repo,
    software: WORKER.software, worker_id: WORKER.worker_id, device_name: WORKER.device_name,
  };
}

function submitJob(exp: Experiment, params: JobParams, now: number, finished = false): JobInfo {
  const r = resolve(exp.load) as { model: ModelSpec; tc: TranscoderSetSpec };
  let outcome: MockJob["outcome"];
  if (r.model.gated) {
    outcome = {
      error: {
        code: "gated_model_no_access",
        message: `${r.model.display_name} is a gated model and the worker has no Hugging Face access to it.`,
        hint: `Accept the license for ${r.model.hf_repo} on Hugging Face and set HF_TOKEN on the worker, or use Qwen3 0.6B.`,
      },
    };
  } else if (params.prompt.includes("#oom")) {
    outcome = {
      error: {
        code: "out_of_memory",
        message: "The GPU ran out of memory while running the model.",
        hint: "Use float16, enable lazy encoder/decoder, or shorten the prompt.",
      },
    };
  } else if (params.prompt.includes("#fail")) {
    outcome = { error: { code: "internal", message: "The worker hit an unexpected error (mock).", hint: null } };
  } else if (params.kind === "generate") {
    outcome = fakeGenerate(params);
  } else if (params.kind === "intervene") {
    outcome = fakeIntervene(params, r.model.n_layers, exp.input_token_ids ?? mockTokenize(params.prompt).map(tokenId), exp.id);
  } else if (params.kind === "attribute") {
    outcome = mockAttributeExtras(fakeGraph(params.prompt, r.model.n_layers, exp.input_token_ids ?? mockTokenize(params.prompt).map(tokenId)), params);
  } else if (params.kind === "circuit") {
    const from = jobs.get(params.graph_job_id);
    const graph = from && "result" in from.outcome && from.outcome.result.kind === "attribute" ? (from.outcome.result as AttributeResult) : null;
    const found = graph ? mockCircuit(graph, params, (l, f) => (mockDictionaryFeature(l, f)?.frequency ?? 0) >= 0.01) : "The graph was not found.";
    outcome = typeof found === "string"
      ? { error: { code: "invalid_request", message: found, hint: null } }
      : { result: found, tokenIds: exp.input_token_ids ?? [] };
  } else if (params.kind === "extract_features") {
    const ids = exp.input_token_ids ?? mockTokenize(params.prompt).map(tokenId);
    outcome = fakeFeatures(params.prompt, r.model.n_layers, params.prompt.includes("#retokenize") ? [1, ...ids] : ids);
  } else if (["alone", "elsewhere", "interact", "heads"].includes(params.kind)) {
    outcome = { error: { code: "invalid_request", message: "The demo without a backend cannot run this test.", hint: "Start the API and a worker, or the worker's dry run." } };
  } else {
    const input = mockTokenize(params.prompt);
    const nRows = input.length * (r.model.n_layers * 4 + 1);
    outcome = {
      result: {
        kind: "capture_activations",
        storage_ref: `data/activations/mock-${exp.id}.parquet`,
        index: { schema_version: "1", tokens: input, n_rows: nRows, components: CAPTURE_COMPONENTS },
      },
      tokenIds: exp.input_token_ids ?? input.map(tokenId),
    };
  }
  const info: JobInfo = {
    job_id: uid("job"),
    experiment_id: exp.id,
    job_type: params.kind,
    status: "queued",
    progress: 0,
    message: null,
    created_at: new Date(now).toISOString(),
  };
  const job: MockJob = { info, submittedAt: finished ? now - QUEUED_MS - RUN_MS - 1 : now, params, load: exp.load, outcome };
  jobs.set(info.job_id, job);
  return refresh(job, now);
}

function refresh(job: MockJob, now: number): JobInfo {
  const elapsed = now - job.submittedAt;
  const i = job.info;
  if (i.status === "cancelled") return { ...i };
  if (elapsed < QUEUED_MS) return { ...i };
  if (!i.started_at) i.started_at = new Date(job.submittedAt + QUEUED_MS).toISOString();
  if (elapsed < QUEUED_MS + RUN_MS) {
    i.status = "running";
    i.progress = Math.min(0.95, (elapsed - QUEUED_MS) / RUN_MS);
    i.message = i.progress < 0.4 ? "Loading model and transcoders" : "Generating";
    return { ...i };
  }
  if (i.status === "running" || i.status === "queued") {
    i.finished_at = new Date(job.submittedAt + QUEUED_MS + RUN_MS).toISOString();
    if ("error" in job.outcome) {
      i.status = "failed";
      i.error = job.outcome.error;
      i.message = null;
    } else {
      const r = resolve(job.load) as { model: ModelSpec; tc: TranscoderSetSpec };
      i.status = "succeeded";
      i.progress = 1;
      i.message = null;
      i.result_ref = `results/${i.job_id}.json`;
      i.repro = repro(job.load, r.model, r.tc, job.params, job.outcome.tokenIds);
      const exp = experiments.get(i.experiment_id);
      if (exp && !exp.input_token_ids) exp.input_token_ids = job.outcome.tokenIds;
    }
  }
  return { ...i };
}

function createExperiment(body: ExperimentCreate, now: number): Experiment {
  const exp: Experiment = {
    id: uid("exp"),
    title: body.title ?? null,
    prompt: body.prompt,
    load: body.load,
    input_token_ids: null,
    created_at: new Date(now).toISOString(),
    notes: null,
    hypothesis: null,
    expected_result: null,
    observed_result: null,
    validation_status: "untested",
  };
  experiments.set(exp.id, exp);
  return exp;
}

function addMockLabel(label: FeatureLabel): FeatureLabel {
  const key = `L${label.layer}:${label.feature}`;
  const list = mockLabels.get(key) ?? [];
  const saved = { id: `${key}-${list.length + 1}`, review: null, check: null, ...label };
  mockLabels.set(key, [...list, saved]);
  return saved;
}

/** The same order as the real store: a person's, then a confirmed one, then the newest; never a rejected one. */
function currentMockLabel(key: string): FeatureLabel | null {
  const usable = (mockLabels.get(key) ?? []).filter((l) => l.review?.verdict !== "rejected");
  return usable.filter((l) => l.source === "human").at(-1) ?? usable.filter((l) => l.review?.verdict === "confirmed").at(-1) ?? usable.at(-1) ?? null;
}

/** A few descriptions written up front, so Exploration Mode has feature names to show (labels say they are mock). */
function seedMockLabels(prompt: string, nLayers: number, at: number): void {
  const add = (layer: number, feature: number, label: string, explanation: string, confidence: FeatureLabel["confidence"]) =>
    addMockLabel({
      layer, feature, label, explanation, confidence, source: "llm", model: "mock", created_at: new Date(at).toISOString(),
    });
  add(nLayers - 4, 16259, "capital city of a country (mock)",
    "Fires on text naming a country's capital, most strongly on the word just before the city. Written by the mock backend; the real one asks Claude.", "medium");
  const strongest = new Map<string, ActiveFeature>();
  for (const f of fakeFeatures(prompt, nLayers, []).result.features) {
    const k = `L${f.layer}:${f.feature}`;
    if ((strongest.get(k)?.activation ?? -1) < f.activation) strongest.set(k, f);
  }
  const top = [...strongest.values()].sort((x, y) => y.activation - x.activation).slice(0, 4);
  top.forEach((f, i) =>
    add(f.layer, f.feature, `mock pattern ${i + 1}`, `A made-up description from the mock backend. It stands in for a Claude-written one.`, "low"),
  );
}

export function resetMock(): void {
  mockLabels.clear();
  mockFirings.clear();
  mockProjects.clear();
  mockNotes.clear();
  experiments.clear();
  jobs.clear();
  const base = Date.now();
  const load: LoadConfig = {
    model_id: "qwen3-0.6b", transcoder_set_id: "qwen3-0.6b-plt-lowl0", dtype: "float32",
    lazy_encoder: true, lazy_decoder: true, offload: "none",
  };
  const seeds: [string, string, number][] = [
    ["The opposite of \"large\" is", "Antonyms", 2 * 86400e3],
    ["Fact: the capital of the state containing Dallas is", "Two-hop: Dallas -> Texas -> Austin", 3600e3],
    ["The capital of France is", "Capital of France", 600e3],
  ];
  for (const [prompt, title, ago] of seeds) {
    const exp = createExperiment({ prompt, title, load }, base - ago);
    submitJob(exp, { kind: "generate", prompt, generation: { max_new_tokens: 16, temperature: 0, top_p: 1, seed: 0 } }, base - ago, true);
    if (title === "Capital of France") {
      refresh([...jobs.values()].at(-1)!, base); // records the experiment's input_token_ids
      submitJob(exp, { kind: "capture_activations", prompt }, base - ago + 1000, true);
      submitJob(exp, { kind: "extract_features", prompt, top_k_per_position: 64 }, base - ago + 2000, true);
      // An intervention saved before ADR-004 (one mode, no evidence) and one with the full result.
      const last = mockTokenize(prompt).length - 1;
      const legacy = submitJob(exp, { kind: "intervene", prompt, interventions: [{ layer: 24, position: last, feature: 16259, value: 0 }], freeze_attention: true }, base - ago + 3000, true);
      const lj = jobs.get(legacy.job_id)!;
      if ("result" in lj.outcome && lj.outcome.result.kind === "intervene") lj.outcome = { ...lj.outcome, result: toLegacyResult(lj.outcome.result) };
      submitJob(
        exp,
        {
          kind: "intervene", prompt, modes: ["frozen", "free"], controls: 10, control_seed: 0, capture_changes: true,
          interventions: [{ layer: 24, position: last, feature: 16259, value: 0, op: "suppress" }],
        },
        base - ago + 4000,
        true,
      );
    }
  }
  for (const j of jobs.values()) refresh(j, base);
  seedMockLabels("The capital of France is", 28, base);
}

// ---- router --------------------------------------------------------------

async function readBody<T>(init?: RequestInit): Promise<T | null> {
  if (typeof init?.body !== "string") return null;
  try {
    return JSON.parse(init.body) as T;
  } catch {
    return null;
  }
}

// ---- fake feature dictionary ---------------------------------------------
// Deterministic examples for every feature; labels are written only by POST .../label
// (the real backend calls Claude), so the "Describe" flow can be exercised offline.

const MOCK_SENTENCES = [
  "The city of Patras is the third largest in Greece.",
  "In the 1990s the company moved its offices to Berlin.",
  "See https://example.org/docs for the full list of options.",
  "The University of Toronto announced the results on Monday.",
];

export function mockDictionaryFeature(layer: number, feature: number): DictionaryFeature | null {
  if (feature % 7 === 3) return null; // some features never fire on the corpus
  const examples = MOCK_SENTENCES.map((text, i) => {
    const tokens = mockTokenize(text);
    const position = (feature + i * 3) % tokens.length;
    return { context: (feature * 31 + i) % 4000, position, activation: Math.round((12 - i * 2.5) * 10) / 10, tokens };
  });
  return {
    layer,
    feature,
    max_activation: examples[0]!.activation,
    frequency: feature % 11 === 0 ? 0.02 : ((feature % 50) + 1) / 100000,
    flags: feature % 11 === 0 ? ["broad"] : [],
    examples,
    label: currentMockLabel(`L${layer}:${feature}`),
    descriptions: [...(mockLabels.get(`L${layer}:${feature}`) ?? [])].reverse(),
    firings: mockFirings.has(`L${layer}:${feature}`)
      ? { count: 40, bands: { strong: 12, medium: 18, faint: 10 }, tokens: [{ token: " city", count: 9, max_activation: 12 }], distinct_tokens: 6, medium_examples: examples.slice(2) }
      : null,
  };
}

// ---- projects and notes (ADR-012), in memory -----------------------------

const mockProjects = new Map<string, Project>();
const mockNotes = new Map<string, Note>();
let mockItem = 0;

async function mockWorkspace(method: string, path: string, url: URL, init: RequestInit | undefined, now: number): Promise<Response | null> {
  const at = new Date(now).toISOString();
  const inside = (id: string | null) => [...experiments.values()].filter((e) => (e.project_id ?? null) === id);
  const counts = (id: string | null) => ({ investigations: 0, experiments: inside(id).length });
  let m: RegExpMatchArray | null;
  if (path === "/api/projects" && method === "GET") return json(200, { projects: [...mockProjects.values()].map((p) => ({ ...p, counts: counts(p.id) })), none: counts(null) });
  if (path === "/api/projects" && method === "POST") {
    const b = await readBody<{ title: string; question?: string }>(init);
    const p: Project = { id: `project-${++mockItem}`, title: b?.title ?? "", question: b?.question ?? "", findings: "", created_at: at, findings_at: null, from_file: null };
    mockProjects.set(p.id, p);
    return json(201, p);
  }
  if (path === "/api/projects/move" && method === "POST") {
    const b = await readBody<{ project_id: string | null; experiment_ids: string[] }>(init);
    for (const id of b?.experiment_ids ?? []) { const e = experiments.get(id); if (e) e.project_id = b!.project_id; }
    return json(200, { moved: b?.experiment_ids.length ?? 0 });
  }
  if (path === "/api/projects/open" || path === "/api/setup-file") return apiError(422, "invalid_request", "Files need the real backend (not available with mock data).");
  if ((m = path.match(/^\/api\/projects\/([^/]+)$/))) {
    const id = m[1] === "none" ? null : decodeURIComponent(m[1]!);
    const p = id === null ? null : mockProjects.get(id);
    if (p === undefined) return apiError(404, "not_found", "Project not found.");
    if (method === "PATCH" && p) {
      const b = await readBody<Partial<Project>>(init);
      Object.assign(p, b, b?.findings !== undefined ? { findings_at: at } : {});
      return json(200, p);
    }
    if (method === "DELETE" && p) {
      for (const e of inside(id)) e.project_id = null;
      mockProjects.delete(p.id);
      return json(200, { deleted: true, experiments_deleted: 0 });
    }
    return json(200, { project: p, investigations: [], experiments: inside(id).sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at)) });
  }
  if (path === "/api/notes" && method === "GET") {
    const q = url.searchParams;
    return json(200, { notes: [...mockNotes.values()].filter((n) => n.target === q.get("target") && n.target_id === q.get("target_id") && (n.target !== "feature" || n.project_id === q.get("project_id"))) });
  }
  if (path === "/api/notes" && method === "POST") {
    const b = await readBody<Pick<Note, "target" | "target_id" | "text"> & { project_id?: string | null }>(init);
    const n: Note = { id: `note-${++mockItem}`, created_at: at, updated_at: at, from_file: false, project_id: null, ...b! };
    mockNotes.set(n.id, n);
    return json(201, n);
  }
  if ((m = path.match(/^\/api\/notes\/([^/]+)$/))) {
    const n = mockNotes.get(m[1]!);
    if (!n) return apiError(404, "not_found", "Note not found.");
    if (method === "DELETE") { mockNotes.delete(n.id); return new Response(null, { status: 204 }); }
    Object.assign(n, await readBody<{ text: string }>(init), { updated_at: at });
    return json(200, n);
  }
  if (path === "/api/feature-quality") {
    return json(200, { "qwen3-0.6b-plt-lowl0": { date: "2026-12-30", words: 252000, average: { miss: 0.2, kl: 0.05, active: 30, never: 0.29, broad: 0.004, steady: 0.95, similar: 0.01 }, all_replaced_kl: 1.4, replacement_score: 0.45 } });
  }
  if (path === "/api/comparisons") return json(200, { comparisons: [] });
  if (path === "/api/watch") return json(200, { comparisons: [] });
  if (path === "/api/storage") {
    return json(200, { projects: [{ project_id: null, title: "Not in a project", results: 62e6, graphs: 1415e6, activations: 76e6, n_graphs: 34, n_activations: 5 }], unknown: { bytes: 0, files: 0 }, free: 1e11,
      after: { graphs: "Finding circuits needs the graph to be built again.", activations: "The activation view stops working until they are captured again." } });
  }
  return null;
}

export async function mockFetch(input: string, init?: RequestInit, opts: { latencyMs?: number } = {}): Promise<Response> {
  const latency = opts.latencyMs ?? 120;
  if (latency > 0) await new Promise((r) => setTimeout(r, latency));
  if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");

  const url = new URL(input, "http://mock.local");
  const method = (init?.method ?? "GET").toUpperCase();
  const path = url.pathname.replace(/\/+$/, "");
  const now = Date.now();
  let m: RegExpMatchArray | null;

  if (method === "GET" && path === "/api/health") return json(200, { status: "ok", worker: "ok" });
  if (method === "GET" && path === "/api/models") return json(200, MOCK_REGISTRY);
  if (method === "GET" && path === "/api/worker") {
    return json(200, {
      worker_id: WORKER.worker_id, address: "http://localhost:8001", device_name: WORKER.device_name,
      compute_capability: [8, 9], total_memory_gb: 8.0, free_memory_gb: WORKER.free_memory_gb, host_ram_gb: 32,
      native_bf16: WORKER.native_bf16, loaded_model_id: null, loaded_transcoder_set_id: null,
      cached_assets: WORKER.cached_assets, software: WORKER.software,
    });
  }
  if (method === "POST" && path === "/api/fit-check") {
    const body = await readBody<FitCheckRequest>(init);
    if (!body?.load) return json(422, { detail: [{ loc: ["body", "load"], msg: "Field required" }] });
    const r = mockFitCheck({ load: body.load, job_type: body.job_type ?? "attribute" });
    return r instanceof Response ? r : json(200, r);
  }
  if (method === "GET" && path === "/api/experiments") {
    const limit = Number(url.searchParams.get("limit") ?? 50);
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const all = [...experiments.values()].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
    return json(200, all.slice(offset, offset + limit));
  }
  if (method === "POST" && path === "/api/experiments") {
    const body = await readBody<ExperimentCreate>(init);
    if (!body?.prompt) return json(422, { detail: [{ loc: ["body", "prompt"], msg: "String should have at least 1 character" }] });
    const r = resolve(body.load);
    if (r instanceof Response) return r;
    const made = createExperiment(body, now);
    made.project_id = body.project_id ?? null;
    return json(201, made);
  }
  if ((m = path.match(/^\/api\/experiments\/([^/]+)$/))) {
    const exp = experiments.get(decodeURIComponent(m[1]!));
    if (!exp) return apiError(404, "invalid_request", "Experiment not found.");
    if (method === "GET") {
      const expJobs = [...jobs.values()].filter((j) => j.info.experiment_id === exp.id).map((j) => refresh(j, now));
      return json(200, { experiment: exp, jobs: expJobs });
    }
    if (method === "DELETE") {
      const busy = [...jobs.values()].some((j) => j.info.experiment_id === exp.id && ["queued", "running"].includes(refresh(j, now).status));
      if (busy) return apiError(409, "invalid_request", "This experiment has a job still running. Wait for it to finish or cancel it, then delete.");
      for (const [id, j] of jobs) if (j.info.experiment_id === exp.id) jobs.delete(id);
      experiments.delete(exp.id);
      return new Response(null, { status: 204 });
    }
    if (method === "PATCH") {
      const body = await readBody<ExperimentUpdate>(init);
      if (!body || Object.keys(body).length === 0) return apiError(422, "invalid_request", "Send at least one field to update.");
      if (body.validation_status === "supported" && exp.validation_status !== "supported") {
        const level2 = [...jobs.values()].some((j) => {
          if (j.info.experiment_id !== exp.id || j.params.kind !== "intervene" || refresh(j, now).status !== "succeeded") return false;
          return "result" in j.outcome && j.outcome.result.kind === "intervene" && (j.outcome.result.evidence?.level ?? 0) >= 2;
        });
        if (!level2) {
          return apiError(409, "invalid_request",
            "\"Supported\" needs at least one intervention in this experiment at evidence level 2. None has reached it yet.",
            "Run an intervention with comparisons, or record the status as Inconclusive.");
        }
      }
      Object.assign(exp, body);
      return json(200, exp);
    }
  }
  if (method === "POST" && (m = path.match(/^\/api\/experiments\/([^/]+)\/jobs$/))) {
    const exp = experiments.get(decodeURIComponent(m[1]!));
    if (!exp) return apiError(404, "invalid_request", "Experiment not found.");
    const body = await readBody<{ params: JobParams }>(init);
    if (!body?.params || !["generate", "capture_activations", "extract_features", "attribute", "intervene", "circuit"].includes(body.params.kind)) {
      return apiError(400, "invalid_request", (body?.params?.kind as string) === "suggest"
        ? "The mock backend does not suggest experiments. Run the API with a dry-run worker to try it."
        : "The mock backend does not implement this kind of job.");
    }
    if (body.params.kind === "intervene" && !(body.params.interventions?.length > 0)) {
      return json(422, { detail: [{ loc: ["body", "params", "intervene", "interventions"], msg: "List should have at least 1 item" }] });
    }
    if (body.params.kind === "intervene") {
      for (const iv of body.params.interventions) {
        const srcId = iv.source?.experiment_id;
        if (!srcId) continue;
        const src = experiments.get(srcId);
        if (!src) return apiError(404, "not_found", "The experiment to patch from no longer exists.");
        if (src.load.model_id !== exp.load.model_id || src.load.transcoder_set_id !== exp.load.transcoder_set_id) {
          return apiError(400, "invalid_request", "The experiment to patch from uses a different model or transcoder set, so its features are not the same.",
            "Patch from an experiment with the same model and transcoder set.");
        }
      }
    }
    if (body.params.prompt !== exp.prompt) {
      return apiError(
        400,
        "invalid_request",
        "The job's prompt is different from the experiment's prompt.",
        "Send the experiment's prompt unchanged, or create a new experiment for a new prompt.",
      );
    }
    return json(202, submitJob(exp, body.params, now));
  }
  if ((m = path.match(/^\/api\/dictionary\/([^/]+)\/features\/(\d+)\/(\d+)(\/.*)?$/))) {
    const layer = Number(m[2]);
    const feature = Number(m[3]);
    const d = mockDictionaryFeature(layer, feature);
    if (!d) return apiError(404, "not_found", `L${layer}:${feature} never fired on the dictionary corpus, so there are no examples.`);
    const key = `L${layer}:${feature}`;
    if (m[4] === "/related" && method === "GET") {
      return json(200, [{ layer, feature: feature + 1, shared_examples: 3, of: 10, label: currentMockLabel(`L${layer}:${feature + 1}`) }]);
    }
    if (m[4] === "/firings") {
      if (method === "POST" && !mockFirings.has(key)) mockFirings.set(key, now);
      const started = mockFirings.get(key);
      const status: FiringsStatus = started === undefined ? { status: "none" }
        : now - started < MOCK_COLLECT_MS ? { status: "running", progress: (now - started) / MOCK_COLLECT_MS, message: null } : { status: "ready" };
      return json(method === "POST" ? 202 : 200, status);
    }
    if (m[4] === "/descriptions" && method === "POST") {
      const body = await readBody<{ label: string; explanation: string; corrects?: string | null }>(init);
      if (!body?.label?.trim()) return json(422, { detail: [{ loc: ["body", "label"], msg: "the description is empty" }] });
      return json(201, addMockLabel({ layer, feature, label: body.label.trim(), explanation: body.explanation, corrects: body.corrects, source: "human", created_at: new Date(now).toISOString() }));
    }
    const act = m[4]?.match(/^\/descriptions\/([^/]+)\/(review|test)$/);
    if (act && method === "POST") {
      const label = mockLabels.get(key)?.find((l) => l.id === decodeURIComponent(act[1]!));
      if (!label) return apiError(404, "not_found", "No such description.");
      if (act[2] === "review") {
        const body = await readBody<{ verdict: "confirmed" | "rejected" | "cleared" }>(init);
        label.review = !body || body.verdict === "cleared" ? null : { verdict: body.verdict };
      } else {
        if (!mockFirings.has(key)) return apiError(409, "invalid_request", "This feature's firings have not been collected yet.");
        const wrong = d.examples.slice(1, 3).map((ex) => ({ ...ex, kind: "medium" as const, picked: false }));
        label.check = {
          status: "partly", reasons: ["misses_medium"], balanced_accuracy: 0.8, model: "mock", wrong,
          groups: { strong: { picked: 9, total: 10 }, medium: { picked: 3, total: 10 }, random: { picked: 0, total: 10 }, same_token: { picked: 0, total: 10 } },
        };
      }
      return json(200, label);
    }
    if (method === "POST" && m[4] === "/label") {
      const label: FeatureLabel = {
        layer,
        feature,
        label: `mock description of L${layer}:${feature}`,
        explanation: "Written by the mock backend; the real one asks Claude.",
        confidence: "low",
        source: "llm",
        model: "mock",
        created_at: new Date(now).toISOString(),
      };
      return json(200, addMockLabel(label));
    }
    if (method === "GET" && !m[4]) return json(200, d);
  }
  if (method === "GET" && (m = path.match(/^\/api\/dictionary\/([^/]+)\/search$/))) {
    // The real backend compares meanings; the mock only looks for shared words.
    const words = (url.searchParams.get("q") ?? "").toLowerCase().split(/\W+/).filter((w) => w.length > 2);
    const labels = [...mockLabels.keys()].map(currentMockLabel).filter((l) => l !== null);
    const hits = labels
      .filter((l) => words.some((w) => `${l.label} ${l.explanation}`.toLowerCase().includes(w)))
      .flatMap((l) => mockDictionaryFeature(l.layer, l.feature) ?? [])
      .map((d) => ({ ...d, score: 0.5 }));
    return json(200, { described: labels.length, hits });
  }
  if (method === "GET" && (m = path.match(/^\/api\/dictionary\/([^/]+)\/labels$/))) {
    return json(200, [...mockLabels.keys()].map(currentMockLabel).filter((l) => l !== null).map((l) => ({
      // Like the real list: a test's groups and texts are left out.
      ...l, check: l.check && { ...l.check, groups: undefined, wrong: undefined },
    })));
  }
  if (method === "GET" && (m = path.match(/^\/api\/jobs\/([^/]+)\/activations$/))) {
    const job = jobs.get(decodeURIComponent(m[1]!));
    if (!job) return apiError(404, "not_found", "Job not found.");
    const info = refresh(job, now);
    if (info.job_type !== "capture_activations") {
      return apiError(409, "invalid_request", `This is a ${info.job_type} job; only capture_activations jobs have activations to inspect.`);
    }
    if (info.status !== "succeeded" || "error" in job.outcome || job.outcome.result.kind !== "capture_activations") {
      return apiError(409, "invalid_request", `This capture job is ${info.status}, so there are no activations to inspect yet.`);
    }
    const component = (url.searchParams.get("component") ?? "resid_pre") as ActivationComponent;
    if (!CAPTURE_COMPONENTS.includes(component)) return apiError(400, "invalid_request", `Unknown component '${component}'.`);
    const nLayers = (resolve(job.load) as { model: ModelSpec }).model.n_layers;
    const tokens = (job.outcome.result.index.tokens as string[] | undefined) ?? [];
    const layerParam = url.searchParams.get("layer");
    const layer = layerParam === null || layerParam === "" ? null : Number(layerParam);
    const validLayers = component === "logits" ? [-1] : Array.from({ length: nLayers }, (_, i) => i);
    if (layer !== null && !validLayers.includes(layer)) {
      return apiError(400, "invalid_request", `Layer ${layerParam} was not captured for '${component}'.`);
    }
    const posParam = url.searchParams.get("positions");
    const positions = posParam ? posParam.split(",").map(Number) : null;
    if (positions?.some((p) => !Number.isInteger(p) || p < 0 || p >= tokens.length)) {
      return apiError(400, "invalid_request", `Position(s) out of range 0..${tokens.length - 1}.`);
    }
    const summaryParam = url.searchParams.get("summary");
    const summary = summaryParam === null ? layer === null : summaryParam === "true";
    return json(200, mockActivationView(tokens, nLayers, { component, layer, positions, summary }));
  }
  if (method === "GET" && (m = path.match(/^\/api\/jobs\/([^/]+)\/graph\/neighbours$/))) {
    const job = jobs.get(decodeURIComponent(m[1]!));
    if (!job) return apiError(404, "not_found", "Job not found.");
    if (job.params.kind !== "attribute" || "error" in job.outcome || job.outcome.result.kind !== "attribute") {
      return apiError(409, "invalid_request", "Only finished attribute jobs have a graph.");
    }
    const dir = url.searchParams.get("direction") === "out" ? "out" : "in";
    const page = mockNeighbours(job.info.job_id, job.outcome.result, url.searchParams.get("node") ?? "", dir,
      Number(url.searchParams.get("limit") ?? 25), Number(url.searchParams.get("offset") ?? 0));
    if (!page) {
      return apiError(404, "not_found", "This graph was built before hidden connections were saved with it, so only the connections on screen can be shown.",
        "Rebuild the graph to be able to load more connections from the full graph.");
    }
    return json(200, page);
  }
  if (method === "GET" && (m = path.match(/^\/api\/experiments\/([^/]+)\/graphs$/))) {
    const exp = experiments.get(decodeURIComponent(m[1]!));
    if (!exp) return apiError(404, "not_found", "Experiment not found.");
    const list = [...jobs.values()]
      .filter((j) => j.info.experiment_id === exp.id && j.params.kind === "attribute")
      .map((j) => ({ j, info: refresh(j, now) }))
      .filter(({ info }) => info.status === "succeeded")
      .sort((a, b) => Date.parse(b.info.created_at) - Date.parse(a.info.created_at))
      .map(({ j, info }) => mockGraphSummary(info, "result" in j.outcome && j.outcome.result.kind === "attribute" ? j.outcome.result : null));
    return json(200, list);
  }
  const workspace = await mockWorkspace(method, path, url, init, now);
  if (workspace) return workspace;
  if (method === "GET" && path === "/api/investigations") return json(200, { investigations: [], consent: "The mock sends nothing to Claude." });
  if (method === "GET" && /^\/api\/experiments\/[^/]+\/plans$/.test(path)) {
    return json(200, { plans: [], tally: { approved: 0, finished: 0, all_met: 0, about_output: 0, level_2: 0, verdicts: {} }, notes: [], max_open: 10 });
  }
  if (method === "GET" && (m = path.match(/^\/api\/experiments\/([^/]+)\/circuits$/))) {
    const id = decodeURIComponent(m[1]!);
    const exp = experiments.get(id);
    if (!exp) return apiError(404, "not_found", "Experiment not found.");
    const all = url.searchParams.get("all_prompts") === "true";
    const done = [...jobs.values()].filter((j) => refresh(j, now).status === "succeeded" && "result" in j.outcome);
    const result = (j: MockJob) => (j.outcome as { result: JobResult }).result;
    const found = done.filter((j) => {
      const e = experiments.get(j.info.experiment_id);
      return j.params.kind === "circuit" && (all ? e?.load.transcoder_set_id === exp.load.transcoder_set_id : e?.id === id);
    }).reverse();
    const circuits: CircuitSummary[] = found.map((j) => {
      const r = result(j) as CircuitResult;
      const levels = done.map(result).flatMap((t) => (t.kind === "intervene" && t.circuit_job_id === j.info.job_id && t.evidence ? [t.evidence.level] : []));
      return {
        job_id: j.info.job_id, experiment_id: j.info.experiment_id, prompt: j.params.prompt, created_at: j.info.created_at,
        evidence_level: levels.length ? Math.max(...levels) : null, graph_job_id: r.graph_job_id, target: r.target, size: r.size,
        n_features: r.features.length, share_carried: r.share_carried, exclude_broad: r.exclude_broad, is_alternative: r.excluded.length > 0,
      };
    });
    const uses = new Map<string, CircuitPattern>();
    for (const j of all ? found : []) {
      const r = result(j) as CircuitResult;
      for (const f of r.features) {
        const p = uses.get(`${f.layer}:${f.feature}`) ?? { layer: f.layer, feature: f.feature, broad: f.broad, n_prompts: 0, uses: [] };
        if (!p.uses.some((u) => u.prompt === j.params.prompt)) {
          p.uses.push({ job_id: j.info.job_id, prompt: j.params.prompt, target: r.target.token, words: [r.input_tokens[f.position] ?? null], importance: f.importance });
        }
        p.n_prompts = p.uses.length;
        uses.set(`${f.layer}:${f.feature}`, p);
      }
    }
    const list: CircuitList = { circuits, n_prompts: new Set(circuits.map((c) => c.prompt)).size, patterns: [...uses.values()].filter((p) => p.n_prompts > 1) };
    return json(200, list);
  }
  if (method === "POST" && (m = path.match(/^\/api\/jobs\/([^/]+)\/cancel$/))) {
    const job = jobs.get(decodeURIComponent(m[1]!));
    if (!job) return apiError(404, "not_found", "Job not found.");
    if (["queued", "running"].includes(refresh(job, now).status)) {
      Object.assign(job.info, { status: "cancelled", message: "stopped", finished_at: new Date(now).toISOString() });
    }
    return json(200, job.info);
  }
  if (method === "POST" && (m = path.match(/^\/api\/jobs\/([^/]+)\/reproduce$/))) {
    const job = jobs.get(decodeURIComponent(m[1]!));
    if (!job) return apiError(404, "not_found", "Job not found.");
    const info = refresh(job, now);
    if (job.params.kind !== "intervene" || info.status !== "succeeded") {
      return apiError(409, "invalid_request", "Only finished interventions can be reproduced.");
    }
    const exp = experiments.get(info.experiment_id);
    if (!exp) return apiError(404, "not_found", "Experiment not found.");
    return json(202, submitJob(exp, { ...job.params, reproduces_job_id: info.job_id }, now));
  }
  if (method === "GET" && (m = path.match(/^\/api\/jobs\/([^/]+)(\/result)?$/))) {
    const job = jobs.get(decodeURIComponent(m[1]!));
    if (!job) return apiError(404, "invalid_request", "Job not found.");
    const info = refresh(job, now);
    if (!m[2]) return json(200, info);
    if (info.status !== "succeeded" || "error" in job.outcome) {
      return apiError(409, "invalid_request", `The job has no result (status: ${info.status}).`);
    }
    return json(200, job.outcome.result);
  }
  return apiError(404, "invalid_request", `Mock backend has no route for ${method} ${path}.`);
}

// Seed the fake database (after every constant above is initialised).
resetMock();
