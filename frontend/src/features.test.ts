import { describe, expect, it } from "vitest";
import {
  EMPTY_FILTER,
  countByLayer,
  filterFeatures,
  latestFeaturesJob,
  layerRange,
  neuronpediaUrl,
  parseQuery,
  shade,
  sortFeatures,
  summarize,
  tokenPattern,
} from "./features";
import type { ActiveFeature, JobInfo } from "./types";

const rows: ActiveFeature[] = [
  { layer: 24, position: 5, feature: 16259, activation: 9 },
  { layer: 24, position: 3, feature: 16259, activation: 2 },
  { layer: 2, position: 0, feature: 7, activation: 4 },
  { layer: 2, position: 5, feature: 8, activation: 6 },
  { layer: 10, position: 1, feature: 16259, activation: 1 },
];

describe("summarize", () => {
  it("groups by (layer, feature) and aggregates over positions", () => {
    const s = summarize(rows);
    expect(s).toHaveLength(4);
    const f = s.find((x) => x.key === "L24:16259")!;
    expect(f.maxActivation).toBe(9);
    expect(f.totalActivation).toBe(11);
    expect([...f.byPosition.entries()]).toEqual([
      [5, 9],
      [3, 2],
    ]);
    // Same feature index on another layer is a different feature.
    expect(s.find((x) => x.key === "L10:16259")!.maxActivation).toBe(1);
  });
});

describe("parseQuery", () => {
  it("understands feature indexes, keys and layers", () => {
    expect(parseQuery("")).toBeNull();
    expect(parseQuery("16259")).toEqual({ feature: 16259 });
    expect(parseQuery("#16259")).toEqual({ feature: 16259 });
    expect(parseQuery("L24:16259")).toEqual({ layer: 24, feature: 16259 });
    expect(parseQuery("24/16259")).toEqual({ layer: 24, feature: 16259 });
    expect(parseQuery(" l24 ")).toEqual({ layer: 24 });
  });
  it("matches nothing for unparseable text", () => {
    const s = summarize(rows);
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "paris" })).toEqual([]);
  });
  it("matches text against feature descriptions, case-insensitively", () => {
    const s = summarize(rows);
    const d = new Map([["L24:16259", "Preposition after a place name"]]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "PLACE" }, d).map((x) => x.key)).toEqual(["L24:16259"]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "place", minLayer: 25 }, d)).toEqual([]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "paris" }, d)).toEqual([]);
  });
});

describe("filterFeatures", () => {
  const s = summarize(rows);
  it("filters by search, layer range and position", () => {
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "16259" }).map((x) => x.key).sort()).toEqual(["L10:16259", "L24:16259"]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, query: "L24:16259" }).map((x) => x.key)).toEqual(["L24:16259"]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, minLayer: 3, maxLayer: 20 }).map((x) => x.key)).toEqual(["L10:16259"]);
    expect(filterFeatures(s, { ...EMPTY_FILTER, position: 5 }).map((x) => x.key).sort()).toEqual(["L24:16259", "L2:8"]);
  });
});

describe("sortFeatures", () => {
  const s = summarize(rows);
  it("sorts by max, total, token count and layer", () => {
    expect(sortFeatures(s, "max").map((x) => x.key)).toEqual(["L24:16259", "L2:8", "L2:7", "L10:16259"]);
    expect(sortFeatures(s, "total")[0]!.key).toBe("L24:16259");
    expect(sortFeatures(s, "positions")[0]!.key).toBe("L24:16259");
    expect(sortFeatures(s, "layer").map((x) => x.layer)).toEqual([2, 2, 10, 24]);
  });
  it("uses the activation at the selected position", () => {
    const at5 = sortFeatures(filterFeatures(s, { ...EMPTY_FILTER, position: 5 }), "max", 5);
    expect(at5.map((x) => x.key)).toEqual(["L24:16259", "L2:8"]);
  });
  it("does not mutate its input", () => {
    const before = s.map((x) => x.key);
    sortFeatures(s, "layer");
    expect(s.map((x) => x.key)).toEqual(before);
  });
});

describe("helpers", () => {
  const s = summarize(rows);
  it("tokenPattern fills missing positions with 0", () => {
    expect(tokenPattern(s.find((x) => x.key === "L24:16259")!, 6)).toEqual([0, 0, 0, 2, 0, 9]);
  });
  it("shade is clamped and safe for zero max", () => {
    expect(shade(9, 9)).toBe(1);
    expect(shade(4.5, 9)).toBe(0.5);
    expect(shade(5, 0)).toBe(0);
    expect(shade(-1, 9)).toBe(0);
  });
  it("layerRange and countByLayer", () => {
    expect(layerRange(s)).toEqual([2, 24]);
    expect(layerRange([])).toBeNull();
    expect(countByLayer(s).get(2)).toBe(2);
  });
  it("neuronpediaUrl only for Gemma Scope", () => {
    expect(neuronpediaUrl("gemma-scope-plt-16k", 12, 345)).toBe("https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-transcoder-16k/345");
    expect(neuronpediaUrl("qwen3-0.6b-plt-lowl0", 12, 345)).toBeNull();
  });
  it("latestFeaturesJob picks the newest succeeded extraction", () => {
    const job = (id: string, type: JobInfo["job_type"], status: JobInfo["status"], t: string): JobInfo =>
      ({ job_id: id, experiment_id: "e", job_type: type, status, progress: 1, created_at: t }) as JobInfo;
    const jobs = [
      job("a", "extract_features", "succeeded", "2026-12-15T00:00:00Z"),
      job("b", "extract_features", "failed", "2026-12-15T02:00:00Z"),
      job("c", "extract_features", "succeeded", "2026-12-15T01:00:00Z"),
      job("d", "capture_activations", "succeeded", "2026-12-15T03:00:00Z"),
    ];
    expect(latestFeaturesJob(jobs)?.job_id).toBe("c");
  });
});

import { diffRecord } from "./components/ResearchRecord";

describe("diffRecord", () => {
  const base = { hypothesis: "h", expected_result: "", observed_result: "", notes: "", validation_status: "untested" as const };
  it("sends only changed fields, trims, and clears empty text as null", () => {
    expect(diffRecord(base, base)).toEqual({});
    expect(diffRecord(base, { ...base, hypothesis: "  h  " })).toEqual({});
    expect(diffRecord(base, { ...base, hypothesis: "" })).toEqual({ hypothesis: null });
    expect(diffRecord(base, { ...base, observed_result: "0.887 -> 0.652", validation_status: "supported" })).toEqual({
      observed_result: "0.887 -> 0.652",
      validation_status: "supported",
    });
  });
});
