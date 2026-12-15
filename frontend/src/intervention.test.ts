import { describe, expect, it } from "vitest";
import { createApi, type FetchLike } from "./api";
import {
  baselineTextNote,
  buildInterventions,
  canScale,
  compareTopK,
  describeIntervention,
  explainKl,
  formatDelta,
  formatProb,
  inferMode,
  interventionGeneration,
  interventionJobs,
  interventionProblem,
  klSize,
  observedActivation,
  topTokenChanged,
  touchesFeature,
  type InterventionTarget,
} from "./intervention";
import {
  DEFAULT_SETTINGS,
  attentionModes,
  buildInterveneParams,
  cellText,
  compensation,
  controlsSummary,
  deltaText,
  describeChanges,
  describeCompensation,
  evidenceLabel,
  formatBeforeAfter,
  formatDiff,
  generationModes,
  groupInterventions,
  groupProblem,
  isLegacy,
  mainRun,
  makeStagedItem,
  maxEvidenceLevel,
  measuredToken,
  patchSourceExperiments,
  reproductionText,
  resultRuns,
  scaleNote,
  setValueWarning,
  settingsProblem,
  summarizeRun,
  supportedProblem,
} from "./lab";
import { mockFetch, resetMock } from "./mock";
import type { Experiment, InterveneResult, InterventionRun, JobInfo, LoadConfig, TokenProb } from "./types";

const target: InterventionTarget = { layer: 24, feature: 87, positions: [2, 4], activations: { 2: 1.5, 4: 3 } };

describe("observedActivation / canScale", () => {
  it("prefers the per-position value, then the single activation", () => {
    expect(observedActivation(target, 4)).toBe(3);
    expect(observedActivation(target, 0)).toBeNull();
    expect(observedActivation({ ...target, activation: 2 }, 0)).toBe(2);
  });
  it("needs a value at every chosen position", () => {
    expect(canScale(target, [2, 4])).toBe(true);
    expect(canScale(target, [2, 3])).toBe(false);
    expect(canScale(target, [])).toBe(false);
  });
});

describe("interventionProblem", () => {
  it("accepts a valid choice", () => {
    expect(interventionProblem(target, { positions: [2], mode: "suppress", amount: 0 }, 6)).toBeNull();
    expect(interventionProblem(target, { positions: [2, 4], mode: "scale", amount: 2 }, 6)).toBeNull();
    expect(interventionProblem(target, { positions: [0], mode: "set", amount: -1.5 }, 6)).toBeNull();
  });
  it("explains what is wrong in plain words", () => {
    expect(interventionProblem(target, { positions: [], mode: "suppress", amount: 0 }, 6)).toMatch(/at least one token/);
    expect(interventionProblem(target, { positions: [9], mode: "suppress", amount: 0 }, 6)).toMatch(/does not exist/);
    expect(interventionProblem(target, { positions: [2], mode: "set", amount: NaN }, 6)).toMatch(/new value/);
    expect(interventionProblem(target, { positions: [2], mode: "scale", amount: -1 }, 6)).toMatch(/0 or more/);
    expect(interventionProblem(target, { positions: [0], mode: "scale", amount: 2 }, 6)).toMatch(/Set to value/);
    expect(interventionProblem(target, { positions: [2], mode: "patch", amount: 0 }, 6)).toMatch(/copy the feature's value from/);
    expect(interventionProblem(target, { positions: [2], mode: "patch", amount: 0, source: { position: 9 } }, 6)).toMatch(/does not exist/);
    expect(interventionProblem(target, { positions: [2], mode: "patch", amount: 0, source: { position: 2 } }, 6)).toMatch(/onto itself/);
    // Another experiment's positions are checked by the API.
    expect(interventionProblem(target, { positions: [2], mode: "patch", amount: 0, source: { experiment_id: "b", position: 9 } }, 6)).toBeNull();
  });
});

describe("buildInterventions", () => {
  it("suppress sets 0 at each chosen position, sorted and de-duplicated", () => {
    expect(buildInterventions(target, { positions: [4, 2, 4], mode: "suppress", amount: 99 })).toEqual([
      { layer: 24, position: 2, feature: 87, value: 0, op: "suppress" },
      { layer: 24, position: 4, feature: 87, value: 0, op: "suppress" },
    ]);
  });
  it("scale multiplies the observed activation per position and sends the factor", () => {
    const ivs = buildInterventions(target, { positions: [2, 4], mode: "scale", amount: 2 });
    expect(ivs.map((i) => i.value)).toEqual([3, 6]);
    expect(ivs.every((i) => i.op === "scale" && i.scale === 2)).toBe(true);
  });
  it("set uses the exact value", () => {
    expect(buildInterventions(target, { positions: [0], mode: "set", amount: 5 })).toEqual([{ layer: 24, position: 0, feature: 87, value: 5, op: "set" }]);
  });
  it("patch sends the source and a 0 placeholder the worker overwrites", () => {
    expect(buildInterventions(target, { positions: [4], mode: "patch", amount: 0, source: { position: 2 } })).toEqual([
      { layer: 24, position: 4, feature: 87, value: 0, op: "patch", source: { experiment_id: null, position: 2 } },
    ]);
    const other = buildInterventions(target, { positions: [1], mode: "patch", amount: 0, source: { experiment_id: "exp_b", position: 7 } });
    expect(other[0]!.source).toEqual({ experiment_id: "exp_b", position: 7 });
  });
});

describe("generation", () => {
  it("is greedy and reuses the baseline seed", () => {
    expect(interventionGeneration(8)).toEqual({ max_new_tokens: 8, temperature: 0, top_p: 1, seed: 0 });
    expect(interventionGeneration(8, { max_new_tokens: 16, temperature: 0.7, top_p: 0.9, seed: 42 }).seed).toBe(42);
  });
  it("notes when the original text is not like for like", () => {
    const gen = interventionGeneration(16);
    expect(baselineTextNote({ ...gen }, gen)).toBeNull();
    expect(baselineTextNote(null, gen)).toMatch(/unknown/);
    expect(baselineTextNote({ ...gen, temperature: 0.8 }, gen)).toMatch(/sampled randomly/);
    expect(baselineTextNote({ ...gen, max_new_tokens: 32 }, gen)).toMatch(/up to 32 tokens/);
    expect(baselineTextNote(gen, null)).toBeNull();
  });
});

const tp = (token: string, token_id: number, prob: number): TokenProb => ({ token, token_id, prob });

describe("compareTopK", () => {
  const before = [tp(" Paris", 1, 0.6), tp(" the", 2, 0.2), tp(" a", 3, 0.1)];
  const after = [tp(" Lyon", 4, 0.4), tp(" Paris", 1, 0.3), tp(" the", 2, 0.2)];
  it("lines up tokens, keeps baseline order, appends new tokens", () => {
    const rows = compareTopK(before, after);
    expect(rows.map((r) => r.token)).toEqual([" Paris", " the", " a", " Lyon"]);
    expect(rows[0]).toMatchObject({ before: 0.6, after: 0.3, rankBefore: 1, rankAfter: 2 });
    expect(rows[0]!.delta).toBeCloseTo(-0.3);
    expect(rows[1]!.delta).toBeCloseTo(0);
    expect(rows[2]).toMatchObject({ after: null, delta: null, rankAfter: null });
    expect(rows[3]).toMatchObject({ before: null, after: 0.4, rankBefore: null, rankAfter: 1 });
  });
  it("detects a change of the most likely token", () => {
    expect(topTokenChanged({ baseline_top_k: before, modified_top_k: after })).toBe(true);
    expect(topTokenChanged({ baseline_top_k: before, modified_top_k: before })).toBe(false);
    expect(topTokenChanged({ baseline_top_k: [], modified_top_k: after })).toBe(false);
  });
});

describe("formatting", () => {
  it("formats probabilities and deltas", () => {
    expect(formatProb(0.623)).toBe("62%");
    expect(formatProb(0.0523)).toBe("5.2%");
    expect(formatProb(0.0004)).toBe("<0.1%");
    expect(formatProb(0)).toBe("0%");
    expect(formatProb(null)).toBe("-");
    expect(formatDelta(0.123)).toBe("▲ +12.3 pts");
    expect(formatDelta(-0.3)).toBe("▼ -30.0 pts");
    expect(formatDelta(0.0001)).toBe("no change");
    expect(formatDelta(null)).toBe("");
  });
  it("explains KL divergence in words", () => {
    expect(klSize(0)).toBe("none");
    expect(klSize(0.01)).toBe("small");
    expect(klSize(0.1)).toBe("moderate");
    expect(klSize(0.5)).toBe("large");
    expect(klSize(3)).toBe("very large");
    expect(klSize(NaN)).toBe("none");
    expect(explainKl(0.1)).toMatch(/shifted noticeably.*0\.100.*0 means identical/);
    expect(explainKl(0)).toMatch(/essentially unchanged/);
  });
});

describe("history", () => {
  const job = (id: string, type: JobInfo["job_type"], status: JobInfo["status"], created_at: string): JobInfo => ({
    job_id: id, experiment_id: "e", job_type: type, status, progress: 1, created_at,
  });
  it("lists succeeded intervene jobs, newest first", () => {
    const jobs = [
      job("a", "intervene", "succeeded", "2026-01-01T00:00:00Z"),
      job("b", "intervene", "failed", "2026-01-03T00:00:00Z"),
      job("c", "generate", "succeeded", "2026-01-04T00:00:00Z"),
      job("d", "intervene", "succeeded", "2026-01-02T00:00:00Z"),
    ];
    expect(interventionJobs(jobs).map((j) => j.job_id)).toEqual(["d", "a"]);
  });
  it("matches results by layer and feature", () => {
    const r = { interventions: [{ layer: 24, position: 2, feature: 87, value: 0 }] };
    expect(touchesFeature(r, 24, 87)).toBe(true);
    expect(touchesFeature(r, 24, 88)).toBe(false);
    expect(touchesFeature({}, 24, 87)).toBe(false);
  });
  it("describes past interventions", () => {
    const sup = buildInterventions(target, { positions: [2, 4], mode: "suppress", amount: 0 });
    const sc = buildInterventions(target, { positions: [2, 4], mode: "scale", amount: 2 });
    const set = buildInterventions(target, { positions: [4], mode: "set", amount: 7 });
    expect(describeIntervention(sup, target)).toBe("Suppressed (set to 0) at tokens 2, 4");
    expect(inferMode(sc, target)).toEqual({ mode: "scale", amount: 2 });
    expect(describeIntervention(sc, target)).toBe("Scaled ×2 at tokens 2, 4");
    expect(describeIntervention(set, target)).toBe("Set to 7 at token 4");
    // Old results have no op: without activations the raw values are all that is known.
    const old = sc.map(({ layer, position, feature, value }) => ({ layer, position, feature, value }));
    expect(describeIntervention(old)).toBe("Set to 3 / 6 at tokens 2, 4");
    expect(describeIntervention(sc)).toBe("Scaled ×2 at tokens 2, 4"); // new results say what was done
    const patch = buildInterventions(target, { positions: [4], mode: "patch", amount: 0, source: { position: 2 } });
    expect(describeIntervention(patch)).toBe("Patched from token 2 at token 4");
  });
});

describe("intervene against the mock backend", () => {
  const LOAD: LoadConfig = {
    model_id: "qwen3-0.6b", transcoder_set_id: "qwen3-0.6b-plt-lowl0", dtype: "float32",
    lazy_encoder: true, lazy_decoder: true, offload: "none",
  };
  it("runs, saves and re-opens an intervention", async () => {
    resetMock();
    const fast: FetchLike = (u, i) => mockFetch(u, i, { latencyMs: 0 });
    const api = createApi(fast);
    const prompt = "The capital of France is";
    const exp = await api.createExperiment({ prompt, load: LOAD });
    const interventions = buildInterventions(target, { positions: [2, 4], mode: "suppress", amount: 0 });
    const out = await api.runIntervene(
      exp.id,
      { prompt, interventions, freeze_attention: true, generation: interventionGeneration(4) },
      { intervalMs: 100 },
    );
    expect(out.job.job_type).toBe("intervene");
    expect(out.result.baseline_top_k[0]!.token).toBe(" Paris");
    expect(out.result.modified_top_k).toHaveLength(out.result.baseline_top_k.length);
    expect(out.result.kl_divergence).toBeGreaterThan(0);
    expect(out.result.interventions).toEqual(interventions);
    expect(out.result.generated_text).toBeTruthy();
    expect(out.job.repro?.generation?.max_new_tokens).toBe(4);

    const detail = await api.getExperiment(exp.id);
    const saved = interventionJobs(detail.jobs);
    expect(saved.map((j) => j.job_id)).toEqual([out.job.job_id]);
    const again = await api.getIntervention(saved[0]!.job_id);
    expect(touchesFeature(again, 24, 87)).toBe(true);

    await expect(
      api.runIntervene(exp.id, { prompt, interventions: [{ layer: 0, position: 99, feature: 1, value: 0 }] }, { intervalMs: 100 }),
    ).rejects.toMatchObject({ code: "invalid_request" });
  }, 15_000);
});

// ---- lab.ts (ADR-004) -------------------------------------------------------

describe("request defaults (ADR-004)", () => {
  const ivs = buildInterventions(target, { positions: [2], mode: "suppress", amount: 0 });
  it("runs both attention modes, 10 controls, captures changes, measures the chosen token", () => {
    const p = buildInterveneParams("p", ivs, { ...DEFAULT_SETTINGS, targetTokenId: 42 });
    expect(p).toMatchObject({
      prompt: "p", interventions: ivs, modes: ["frozen", "free"], freeze_attention: true, generation: null,
      generation_modes: ["free"], target_token_id: 42, controls: 10, control_seed: 0, capture_changes: true,
    });
  });
  it("maps the attention choice, controls and generation", () => {
    expect(attentionModes("free")).toEqual(["free"]);
    expect(attentionModes("frozen")).toEqual(["frozen"]);
    expect(generationModes(["frozen", "free"])).toEqual(["free"]);
    expect(generationModes(["frozen"])).toEqual(["frozen"]);
    const p = buildInterveneParams("p", ivs, { ...DEFAULT_SETTINGS, attention: "free", controls: false, generate: true, genTokens: 8 }, {
      max_new_tokens: 16, temperature: 0.7, top_p: 1, seed: 5,
    });
    expect(p).toMatchObject({ modes: ["free"], freeze_attention: false, controls: 0, generation: { max_new_tokens: 8, temperature: 0, seed: 5 } });
    expect(settingsProblem({ ...DEFAULT_SETTINGS, generate: true, genTokens: 0 }, 64)).toMatch(/1 to 64/);
    expect(settingsProblem({ ...DEFAULT_SETTINGS, generate: false, genTokens: NaN }, 64)).toBeNull();
  });
  it("offers only experiments with the same model and transcoder set as patch sources", () => {
    const load = (m: string, t: string): LoadConfig => ({ model_id: m, transcoder_set_id: t, dtype: "float32", lazy_encoder: true, lazy_decoder: true, offload: "none" });
    const e = (id: string, l: LoadConfig): Experiment => ({ id, prompt: id, load: l, created_at: "2026-01-01T00:00:00Z" });
    const a = e("a", load("m", "t"));
    const list = [a, e("b", load("m", "t")), e("c", load("m", "t2")), e("d", load("m2", "t"))];
    expect(patchSourceExperiments(list, a).map((x) => x.id)).toEqual(["b"]);
  });
});

describe("out-of-range checks", () => {
  it("warns for negative values and values above the corpus max", () => {
    expect(setValueWarning(-1, 10)).toMatch(/negative.*outside the range this feature reaches on real text/);
    expect(setValueWarning(12, 10)).toMatch(/above .*\(10\).*weaker evidence/);
    expect(setValueWarning(10, 10)).toBeNull();
    expect(setValueWarning(500, null)).toBeNull(); // unknown max: only negatives are flagged
    expect(setValueWarning(-0.5, null)).toMatch(/negative/);
    expect(setValueWarning(NaN, 10)).toBeNull();
  });
  it("says scaling a silent feature has no effect", () => {
    const t: InterventionTarget = { layer: 1, feature: 2, positions: [0, 1], activations: { 0: 0, 1: 2 } };
    expect(scaleNote(t, [0], 2)).toMatch(/token 0, so scaling will have no effect/);
    expect(scaleNote(t, [0, 1], 2)).toMatch(/no effect there/);
    expect(scaleNote(t, [1], 2)).toBeNull();
    expect(scaleNote(t, [1], 1)).toMatch(/unchanged/);
  });
});

const run = (mode: "frozen" | "free", before: number, after: number, kl = 0.2): InterventionRun => ({
  mode, baseline_top_k: [tp(" Paris", 1, before)], modified_top_k: [tp(" Paris", 1, after)], kl_divergence: kl,
  target_prob_before: before, target_prob_after: after, delta_target_prob: after - before,
});

const legacyResult: InterveneResult = {
  kind: "intervene", freeze_attention: false, kl_divergence: 0.3,
  baseline_top_k: [tp(" Paris", 1, 0.6), tp(" the", 2, 0.2)], modified_top_k: [tp(" the", 2, 0.4), tp(" Paris", 1, 0.3)],
  interventions: [{ layer: 24, position: 2, feature: 87, value: 0 }],
};

const fullResult: InterveneResult = {
  kind: "intervene", freeze_attention: true, kl_divergence: 1.2,
  baseline_top_k: [tp(" Paris", 1, 0.89)], modified_top_k: [tp(" Paris", 1, 0.11)],
  interventions: [
    { layer: 24, position: 4, feature: 87, value: 0, op: "suppress" },
    { layer: 20, position: 3, feature: 5, value: 4, op: "scale", scale: 2 },
  ],
  target_token: tp(" Paris", 1, 0.89),
  runs: [run("frozen", 0.89, 0.11, 1.2), run("free", 0.89, 0.34, 0.5)],
  applied: [],
  controls: Array.from({ length: 10 }, (_, i) => ({ interventions: [], original_activations: [], delta_target_prob: i === 0 ? -0.6 : -0.05, kl_divergence: 0.01 })),
  out_of_range: false,
  evidence: { level: 1, label: "", reasons: ["r"], controls_run: 10 },
};

describe("reading results", () => {
  it("turns an old result into one run in the mode it used", () => {
    expect(isLegacy(legacyResult)).toBe(true);
    const runs = resultRuns(legacyResult);
    expect(runs).toHaveLength(1);
    expect(runs[0]!.mode).toBe("free");
    expect(runs[0]!.target_prob_before).toBe(0.6);
    expect(runs[0]!.delta_target_prob).toBeCloseTo(-0.3);
    expect(measuredToken(legacyResult)?.token).toBe(" Paris");
    expect(compensation(legacyResult)).toBeNull();
    expect(controlsSummary(legacyResult)).toBeNull();
    expect(evidenceLabel(legacyResult)).toBeNull();
    // Measured token dropped out of the top list: unknown, shown as such.
    const gone = resultRuns({ ...legacyResult, modified_top_k: [tp(" the", 2, 0.9)] })[0]!;
    expect(formatBeforeAfter(gone)).toBe("60% → not in top");
  });
  it("reads both modes and the compensation gap", () => {
    expect(isLegacy(fullResult)).toBe(false);
    expect(mainRun(fullResult).mode).toBe("free");
    const c = compensation(fullResult)!;
    expect(c.gap).toBeCloseTo(0.23);
    expect(describeCompensation(fullResult)).toMatch(/23\.0 pts smaller with attention free/);
    const amplified = { ...fullResult, runs: [run("frozen", 0.5, 0.45), run("free", 0.5, 0.3)] };
    expect(describeCompensation(amplified)).toMatch(/larger with attention free/);
    expect(formatBeforeAfter(fullResult.runs![0]!)).toBe("89% → 11% (▼ -78.0 pts)");
  });
  it("summarises evidence and controls in words, without overclaiming", () => {
    expect(evidenceLabel(fullResult)).toBe("Changes the output on this prompt"); // empty label: fallback text
    expect(controlsSummary(fullResult)).toBe("The change is larger than 9 of 10 matched controls.");
    expect(controlsSummary({ ...fullResult, evidence: { ...fullResult.evidence!, controls_beaten: 10 } })).toBe(
      "The change is larger than all 10 matched controls.",
    );
    for (const text of [controlsSummary(fullResult), describeCompensation(fullResult), evidenceLabel(fullResult)]) {
      expect(text).not.toMatch(/prove|the cause/i);
    }
  });
  it("gates Supported on evidence level 2", () => {
    expect(maxEvidenceLevel([legacyResult])).toBeNull();
    expect(maxEvidenceLevel([legacyResult, fullResult])).toBe(1);
    expect(supportedProblem([fullResult])).toMatch(/evidence level 2/);
    expect(supportedProblem([fullResult, { ...fullResult, evidence: { level: 2, label: "x", reasons: [] } }])).toBeNull();
  });
  it("reports reproductions", () => {
    expect(reproductionText(fullResult)).toBeNull();
    expect(reproductionText({ ...fullResult, reproduction: { of_job_id: "j", max_abs_diff: 0.00002, matches: true } })).toBe(
      "Reproduced: matches (max difference 0.00002).",
    );
    expect(reproductionText({ ...fullResult, reproduction: { of_job_id: "j", max_abs_diff: 0.0031, matches: false, tolerance: 1e-4 } })).toMatch(
      /^Did not match: .*0\.0031/,
    );
    expect(formatDiff(0)).toBe("0");
    expect(formatDiff(3e-7)).toBe("3.0e-7");
  });
});

describe("combined groups and the compare table", () => {
  it("merges staged items, later changes winning, sorted by layer and token", () => {
    const a = makeStagedItem("a", buildInterventions(target, { positions: [2, 4], mode: "suppress", amount: 0 }));
    const other: InterventionTarget = { layer: 3, feature: 9, positions: [1], activations: { 1: 2 } };
    const b = makeStagedItem("b", buildInterventions(other, { positions: [1], mode: "scale", amount: 3 }));
    const c = makeStagedItem("c", buildInterventions(target, { positions: [4], mode: "set", amount: 1 }));
    expect(a.description).toBe("Suppressed (set to 0) at tokens 2, 4");
    const g = groupInterventions([a, b, c]);
    expect(g.replaced).toBe(1);
    expect(g.interventions.map((iv) => [iv.layer, iv.position, iv.op])).toEqual([[3, 1, "scale"], [24, 2, "suppress"], [24, 4, "set"]]);
    expect(groupProblem([])).toMatch(/Add to group/);
    expect(groupProblem([a, b])).toBeNull();
    const many = makeStagedItem("m", Array.from({ length: 65 }, (_, i) => ({ layer: 1, position: i, feature: 1, value: 0, op: "suppress" as const })));
    expect(groupProblem([many])).toMatch(/at most 64/);
  });
  it("describes changes per feature", () => {
    expect(describeChanges(fullResult.interventions!)).toBe("L24:87 suppressed (set to 0) at token 4; L20:5 scaled ×2 at token 3");
    expect(describeChanges([])).toMatch(/unknown/);
  });
  it("summarises a run for the history and the compare table", () => {
    const job = { job_id: "j1", created_at: "2026-12-15T00:00:00Z" };
    const s = summarizeRun(job, fullResult);
    expect(s).toMatchObject({ jobId: "j1", target: " Paris", level: 1, outOfRange: false, controls: { beaten: 9, run: 10 }, legacy: false });
    expect(deltaText(s)).toBe("fixed ▼ -78.0 pts, free ▼ -55.0 pts");
    expect(cellText(s.frozen)).toBe("89% → 11%");
    const old = summarizeRun(job, legacyResult);
    expect(old).toMatchObject({ legacy: true, level: null, frozen: null, controls: null });
    expect(cellText(old.frozen)).toBe("not run");
    expect(deltaText(old)).toBe("free ▼ -30.0 pts");
  });
});

describe("ADR-004 intervene against the mock backend", () => {
  const LOAD: LoadConfig = {
    model_id: "qwen3-0.6b", transcoder_set_id: "qwen3-0.6b-plt-lowl0", dtype: "float32",
    lazy_encoder: true, lazy_decoder: true, offload: "none",
  };
  it("returns both modes, applied values, controls and evidence; reproduces; gates Supported", async () => {
    resetMock();
    const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
    const prompt = "The capital of France is";
    const exp = await api.createExperiment({ prompt, load: LOAD });
    const paris: InterventionTarget = { layer: 24, feature: 16259, positions: [4], activations: { 4: 8 } };
    const ivs = buildInterventions(paris, { positions: [4], mode: "suppress", amount: 0 });
    const out = await api.runIntervene(exp.id, buildInterveneParams(prompt, ivs, DEFAULT_SETTINGS), { intervalMs: 100 });
    const r = out.result;
    expect(r.runs?.map((x) => x.mode)).toEqual(["frozen", "free"]);
    expect(r.applied?.[0]).toMatchObject({ original_activation: 8, location: "MLP output, layer 24, token 4", out_of_range: false });
    expect(r.controls).toHaveLength(10);
    expect(r.evidence?.level).toBeGreaterThanOrEqual(1);
    const c = compensation(r)!;
    expect(Math.abs(c.frozen)).toBeGreaterThan(Math.abs(c.free)); // the model compensates with attention free

    // Set above the corpus max: flagged, evidence capped at level 1.
    const high = buildInterventions(paris, { positions: [4], mode: "set", amount: 50 });
    const ood = await api.runIntervene(exp.id, buildInterveneParams(prompt, high, DEFAULT_SETTINGS), { intervalMs: 100 });
    expect(ood.result.out_of_range).toBe(true);
    expect(ood.result.evidence!.level).toBeLessThanOrEqual(1);

    const rep = await api.runReproduce(out.job.job_id, { intervalMs: 100 });
    expect(rep.result.reproduction).toMatchObject({ of_job_id: out.job.job_id, matches: true });
    expect(reproductionText(rep.result)).toMatch(/^Reproduced: matches/);

    // Supported needs level 2 somewhere in the experiment.
    const best = maxEvidenceLevel([r, ood.result, rep.result]);
    if (best !== null && best >= 2) {
      await expect(api.updateExperiment(exp.id, { validation_status: "supported" })).resolves.toMatchObject({ validation_status: "supported" });
    } else {
      await expect(api.updateExperiment(exp.id, { validation_status: "supported" })).rejects.toMatchObject({ status: 409 });
    }
    const fresh = await api.createExperiment({ prompt, load: LOAD });
    await expect(api.updateExperiment(fresh.id, { validation_status: "supported" })).rejects.toMatchObject({ status: 409 });
  }, 20_000);

  it("patches from another experiment and rejects a different model", async () => {
    resetMock();
    const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
    const prompt = "The capital of France is";
    const exp = await api.createExperiment({ prompt, load: LOAD });
    const src = await api.createExperiment({ prompt: "The capital of Texas is", load: LOAD });
    const t: InterventionTarget = { layer: 24, feature: 16259, positions: [4] };
    const ivs = buildInterventions(t, { positions: [4], mode: "patch", amount: 0, source: { experiment_id: src.id, position: 3 } });
    const out = await api.runIntervene(exp.id, buildInterveneParams(prompt, ivs, { ...DEFAULT_SETTINGS, controls: false }), { intervalMs: 100 });
    expect(out.result.applied?.[0]?.intervention.value).toBe(6.5); // the source's activation (2 + 3 × 1.5)
    const llama = await api.createExperiment({ prompt: "x", load: { ...LOAD, model_id: "llama-3.2-1b", transcoder_set_id: "llama-3.2-1b-plt" } });
    const wrong = buildInterventions(t, { positions: [4], mode: "patch", amount: 0, source: { experiment_id: llama.id, position: 0 } });
    await expect(api.runIntervene(exp.id, buildInterveneParams(prompt, wrong, DEFAULT_SETTINGS), { intervalMs: 100 })).rejects.toMatchObject({
      code: "invalid_request",
    });
    const bad = buildInterventions(t, { positions: [4], mode: "patch", amount: 0, source: { experiment_id: "missing", position: 0 } });
    await expect(api.runIntervene(exp.id, buildInterveneParams(prompt, bad, DEFAULT_SETTINGS), { intervalMs: 100 })).rejects.toMatchObject({
      code: "not_found",
    });
  }, 20_000);
});
