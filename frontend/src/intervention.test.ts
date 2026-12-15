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
import { mockFetch, resetMock } from "./mock";
import type { JobInfo, LoadConfig, TokenProb } from "./types";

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
  });
});

describe("buildInterventions", () => {
  it("suppress sets 0 at each chosen position, sorted and de-duplicated", () => {
    expect(buildInterventions(target, { positions: [4, 2, 4], mode: "suppress", amount: 99 })).toEqual([
      { layer: 24, position: 2, feature: 87, value: 0 },
      { layer: 24, position: 4, feature: 87, value: 0 },
    ]);
  });
  it("scale multiplies the observed activation per position", () => {
    expect(buildInterventions(target, { positions: [2, 4], mode: "scale", amount: 2 }).map((i) => i.value)).toEqual([3, 6]);
  });
  it("set uses the exact value", () => {
    expect(buildInterventions(target, { positions: [0], mode: "set", amount: 5 })).toEqual([{ layer: 24, position: 0, feature: 87, value: 5 }]);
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
    expect(describeIntervention(sc)).toBe("Set to 3 / 6 at tokens 2, 4"); // without activations: raw values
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
