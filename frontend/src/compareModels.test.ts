import { describe, expect, it } from "vitest";
import { circuitFacts, featureRows, hasEffect, promptKinds } from "./compareModels";

describe("comparison of models", () => {
  it("lists prompts that only one model knows last, as not compared", () => {
    const rows = promptKinds({ facts: { capital: ["b"] }, answers: { m: { a: {}, b: {} } } } as never);
    expect(rows.map((r) => [r.prompt, r.compared])).toEqual([["b", true], ["a", false]]);
  });
  it("gives depth as a share of the layers", () => {
    expect(circuitFacts({ features: [[0, 1, 1], [9, 1, 2], [18, 1, 3]], carried: 0.512 }, 19)).toBe("3 features, middle at 50% of the depth, carries 51% of what the graph explains");
    expect(circuitFacts({ features: [], carried: 0 }, 19)).toBe("no circuit found");
  });
  it("puts the strongest statement first, then pairs with an effect on both sides", () => {
    const pair = (kind: string, label: string, a: number, b: number) => ({ kind, label, supported: [[a, 5], [b, 5]] });
    const rows = featureRows({ labels: [pair("none", "Fires alike", 0, 0), pair("one", "Fires alike", 5, 0), pair("both", "Fires alike", 1, 2), pair("same", "Same role on these prompts", 4, 4)] } as never);
    expect(rows.map((r) => r.kind)).toEqual(["same", "both", "one", "none"]);
    expect(rows.map(hasEffect)).toEqual([true, true, true, false]);
  });
});
