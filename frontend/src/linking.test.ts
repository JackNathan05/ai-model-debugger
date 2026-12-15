import { describe, expect, it } from "vitest";
import { summarize } from "./features";
import { checkAlignment, featureSource, featuresAt, jobSide, sourcePositions } from "./linking";
import { mockFetch, resetMock } from "./mock";
import type { ActiveFeature, ActivationView, ExperimentDetail, ExtractFeaturesResult, JobInfo, ReproMetadata } from "./types";

const rows: ActiveFeature[] = [
  { layer: 24, position: 5, feature: 16259, activation: 9 },
  { layer: 24, position: 3, feature: 16259, activation: 2 },
  { layer: 24, position: 5, feature: 7, activation: 9 },
  { layer: 24, position: 5, feature: 3, activation: 1.5 },
  { layer: 2, position: 5, feature: 11, activation: 20 },
];

function job(id: string, exp: string, ids: number[] | null): JobInfo {
  return {
    job_id: id,
    experiment_id: exp,
    job_type: "capture_activations",
    status: "succeeded",
    progress: 1,
    created_at: "2026-01-01T00:00:00Z",
    repro: ids ? ({ input_token_ids: ids } as ReproMetadata) : null,
  };
}

describe("featureSource", () => {
  it("points the inspector at the MLP input of the feature's layer and token", () => {
    expect(featureSource(24, 5)).toEqual({ component: "mlp_in", layer: 24, position: 5 });
  });
});

describe("sourcePositions", () => {
  it("lists every position the feature fired at, in token order, with its token", () => {
    const f = summarize(rows).find((s) => s.key === "L24:16259")!;
    expect(sourcePositions(f, ["a", "b", "c", "d", "e", "f"])).toEqual([
      { position: 3, token: "d", activation: 2 },
      { position: 5, token: "f", activation: 9 },
    ]);
  });
  it("tolerates a position beyond the token list", () => {
    const f = summarize(rows).find((s) => s.key === "L24:16259")!;
    expect(sourcePositions(f, ["a"]).map((s) => s.token)).toEqual(["", ""]);
  });
});

describe("featuresAt", () => {
  it("returns only that layer and position, strongest first, ties by feature index", () => {
    expect(featuresAt(rows, 24, 5).map((f) => f.feature)).toEqual([7, 16259, 3]);
  });
  it("is empty where nothing fired", () => {
    expect(featuresAt(rows, 24, 0)).toEqual([]);
    expect(featuresAt([], 0, 0)).toEqual([]);
  });
});

describe("checkAlignment", () => {
  it("accepts the same experiment and the same token ids and tokens", () => {
    expect(checkAlignment(jobSide(job("c", "e1", [1, 2, 3]), ["a", "b", "c"]), jobSide(job("f", "e1", [1, 2, 3]), ["a", "b", "c"]))).toEqual({ ok: true });
  });
  it("rejects different experiments", () => {
    const a = checkAlignment(jobSide(job("c", "e1", [1])), jobSide(job("f", "e2", [1])));
    expect(a.ok).toBe(false);
  });
  it("rejects different input_token_ids", () => {
    const a = checkAlignment(jobSide(job("c", "e1", [1, 2, 3])), jobSide(job("f", "e1", [1, 2, 4])));
    expect(a).toMatchObject({ ok: false });
    if (!a.ok) expect(a.reason).toMatch(/input token ids/);
  });
  it("rejects different token lists even when ids are unknown", () => {
    const a = checkAlignment({ tokens: ["a", "b"] }, { tokens: ["a", "b", "c"] });
    expect(a.ok).toBe(false);
  });
  it("does not hold missing information against either side", () => {
    expect(checkAlignment(jobSide(null), jobSide(job("f", "e1", [1, 2])))).toEqual({ ok: true });
    expect(checkAlignment(jobSide(job("c", "e1", null), ["a"]), jobSide(job("f", "e1", [5]), null))).toEqual({ ok: true });
  });
});

describe("mock backend links features to activations", () => {
  async function get<T>(path: string): Promise<T> {
    const res = await mockFetch(path, { method: "GET" }, { latencyMs: 0 });
    expect(res.ok).toBe(true);
    return (await res.json()) as T;
  }

  it("seeds an experiment whose capture and extraction line up, with mlp_in at every feature's layer/position", async () => {
    resetMock();
    const list = await get<{ id: string; title: string }[]>("/api/experiments");
    const exp = list.find((e) => e.title === "Capital of France")!;
    const detail = await get<ExperimentDetail>(`/api/experiments/${exp.id}`);
    const capture = detail.jobs.find((j) => j.job_type === "capture_activations" && j.status === "succeeded")!;
    const extract = detail.jobs.find((j) => j.job_type === "extract_features" && j.status === "succeeded")!;
    expect(capture && extract).toBeTruthy();

    const result = await get<ExtractFeaturesResult>(`/api/jobs/${extract.job_id}/result`);
    const view = await get<ActivationView>(`/api/jobs/${capture.job_id}/activations?component=mlp_in&layer=24&summary=true`);
    expect(checkAlignment(jobSide(capture, view.tokens), jobSide(extract, result.input_tokens))).toEqual({ ok: true });

    const f = summarize(result.features).find((s) => s.key === "L24:16259")!;
    for (const s of sourcePositions(f, result.input_tokens)) {
      expect(view.rows.some((r) => r.layer === 24 && r.position === s.position && r.norm > 0)).toBe(true);
    }
  });
});
