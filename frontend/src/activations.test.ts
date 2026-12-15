import { describe, expect, it } from "vitest";
import {
  dimBarPercents,
  findRow,
  formatActivation,
  latestCaptureJob,
  layoutBars,
  rowsForPosition,
  summarizeVector,
} from "./activations";
import { activationQueryString, createApi, type FetchLike } from "./api";
import { mockActivationView, mockFetch, resetMock } from "./mock";
import type { ActivationView, JobInfo } from "./types";

describe("summarizeVector", () => {
  it("computes norm, mean, population std and top-k by |value|", () => {
    const s = summarizeVector([3, -4, 0, 1], 2);
    expect(s.norm).toBeCloseTo(Math.sqrt(26));
    expect(s.mean).toBeCloseTo(0);
    expect(s.std).toBeCloseTo(Math.sqrt((9 + 16 + 0 + 1) / 4));
    expect(s.top).toEqual([
      { dim: 1, value: -4 },
      { dim: 0, value: 3 },
    ]);
  });

  it("defaults to 16 dims and handles empty vectors", () => {
    expect(summarizeVector(Array.from({ length: 40 }, (_, i) => i)).top).toHaveLength(16);
    expect(summarizeVector([])).toEqual({ norm: 0, mean: 0, std: 0, top: [] });
  });
});

const VIEW: ActivationView = {
  component: "resid_pre",
  layers: [0, 1, 2],
  tokens: ["<bos>", "Hi"],
  rows: [2, 0, 1].flatMap((layer) =>
    [0, 1].map((position) => ({ layer, position, token: position ? "Hi" : "<bos>", norm: layer + position, mean: 0, std: 1, top: [] })),
  ),
};

describe("row selection", () => {
  it("returns one row per layer for a position, ordered by layer", () => {
    expect(rowsForPosition(VIEW, 1).map((r) => [r.layer, r.norm])).toEqual([
      [0, 1],
      [1, 2],
      [2, 3],
    ]);
    expect(findRow(VIEW, 2, 0)?.norm).toBe(2);
    expect(findRow(VIEW, 5, 0)).toBeUndefined();
  });
});

describe("layoutBars", () => {
  it("scales bars to the largest value inside the box", () => {
    const bars = layoutBars(
      [
        { key: 0, value: 1 },
        { key: 1, value: 4 },
      ],
      100,
      40,
      0,
    );
    expect(bars.map((b) => [b.key, b.x, b.width, b.height, b.y])).toEqual([
      [0, 0, 50, 10, 30],
      [1, 50, 50, 40, 0],
    ]);
  });

  it("handles empty and all-zero series", () => {
    expect(layoutBars([], 100, 40)).toEqual([]);
    expect(layoutBars([{ key: 0, value: 0 }], 100, 40)[0]!.height).toBe(0);
  });
});

describe("helpers", () => {
  it("dimBarPercents is relative to the largest magnitude", () => {
    expect(dimBarPercents([{ dim: 1, value: -2 }, { dim: 2, value: 1 }])).toEqual([100, 50]);
    expect(dimBarPercents([])).toEqual([]);
  });

  it("formatActivation keeps numbers short", () => {
    expect(formatActivation(0)).toBe("0");
    expect(formatActivation(12.34567)).toBe("12.346");
    expect(formatActivation(-0.123456)).toBe("-0.1235");
    expect(formatActivation(123456)).toBe("1.23e+5");
  });

  it("latestCaptureJob picks the newest succeeded capture job", () => {
    const j = (id: string, type: JobInfo["job_type"], status: JobInfo["status"], t: string): JobInfo => ({
      job_id: id, experiment_id: "e", job_type: type, status, progress: 1, created_at: t,
    });
    const jobs = [
      j("a", "capture_activations", "succeeded", "2026-12-14T10:00:00Z"),
      j("b", "capture_activations", "failed", "2026-12-14T12:00:00Z"),
      j("c", "generate", "succeeded", "2026-12-14T13:00:00Z"),
      j("d", "capture_activations", "succeeded", "2026-12-14T11:00:00Z"),
    ];
    expect(latestCaptureJob(jobs)?.job_id).toBe("d");
    expect(latestCaptureJob([])).toBeUndefined();
  });

  it("activationQueryString encodes only the given params", () => {
    expect(activationQueryString({ component: "mlp_out" })).toBe("component=mlp_out");
    expect(activationQueryString({ component: "attn_out", layer: 3, positions: [1, 2], summary: false })).toBe(
      "component=attn_out&layer=3&positions=1%2C2&summary=false",
    );
  });
});

describe("mock activations", () => {
  it("are deterministic and follow the requested filters", () => {
    const q = { component: "resid_pre" as const, layer: null, positions: null, summary: true };
    const a = mockActivationView(["A", " b"], 4, q);
    expect(a.layers).toEqual([0, 1, 2, 3]);
    expect(a.rows).toHaveLength(8);
    expect(a.rows[0]!.values).toBeUndefined();
    expect(mockActivationView(["A", " b"], 4, q)).toEqual(a);
    const one = mockActivationView(["A", " b"], 4, { ...q, layer: 2, positions: [1], summary: false });
    expect(one.rows).toHaveLength(1);
    expect(one.rows[0]!.values).toHaveLength(64);
    expect(one.rows[0]!.norm).toBeCloseTo(summarizeVector(one.rows[0]!.values!).norm);
  });

  it("capture then inspect, end to end against the mock backend", async () => {
    resetMock();
    const api = createApi(((u, i) => mockFetch(u, i, { latencyMs: 0 })) as FetchLike);
    const [exp] = await api.listExperiments();
    await expect(api.submitJob(exp!.id, { kind: "capture_activations", prompt: exp!.prompt + "x" })).rejects.toMatchObject({
      code: "invalid_request",
      status: 400,
    });
    const job = await api.runCapture(exp!.id, exp!.prompt, { intervalMs: 100 });
    expect(job.job_type).toBe("capture_activations");
    const view = await api.getActivations(job.job_id, { component: "mlp_out" });
    expect(view.layers).toHaveLength(28);
    expect(view.rows).toHaveLength(28 * view.tokens.length);
    expect(view.rows[0]!.top).toHaveLength(16);
    await expect(api.getActivations(job.job_id, { component: "mlp_out", layer: 99 })).rejects.toMatchObject({ status: 400 });
    const detail = await api.getExperiment(exp!.id);
    expect(latestCaptureJob(detail.jobs)?.job_id).toBe(job.job_id);
  }, 10_000);
});
