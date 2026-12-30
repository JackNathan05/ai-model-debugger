import { describe, expect, it } from "vitest";
import { measured, QUALITY_ROWS } from "./quality";
import type { FeatureQuality, TranscoderSetSpec } from "./types";

const q: FeatureQuality = { date: "2026-12-30", words: 1, average: { miss: 0.123, kl: 0.0456, active: 27.6, never: 0.05, broad: 0.04, steady: null, similar: 0.0123 }, replacement_score: 0.5 };
const set = (id: string, model_id: string) => ({ id, model_id }) as TranscoderSetSpec;

describe("quality of feature sets", () => {
  it("shows the chosen model first and leaves out what was not measured", () => {
    const sets = [set("a", "m1"), set("b", "m2"), set("c", "m1")];
    expect(measured({ a: q, b: q }, sets, "m2").map((r) => r.set.id)).toEqual(["b", "a"]);
    expect(measured({ a: q, b: q }, sets, null).map((r) => r.set.id)).toEqual(["a", "b"]);
  });

  it("says so when something was not measured", () => {
    const text = Object.fromEntries(QUALITY_ROWS.map((r) => [r.key, r.show(q)]));
    expect(text).toMatchObject({ miss: "12.3%", kl: "0.046", all: "not measured", score: "50%", active: "28", steady: "not measured", similar: "1.2%", stable: "not measured" });
  });
});
