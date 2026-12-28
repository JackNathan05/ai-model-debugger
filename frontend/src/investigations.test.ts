import { describe, expect, it } from "vitest";
import { limitProblem, linkedParts, nowText, otherPromptsProblem, promptLines, stepText } from "./investigations";
import type { InvestigationDetail, InvestigationStep } from "./types";

const step = (kind: string, data: InvestigationStep["data"]): InvestigationStep => ({ n: 1, created_at: "2026-12-27T00:00:00Z", kind, data });

describe("investigations", () => {
  it("says who chose what and why", () => {
    expect(stepText(step("choice", { by: "claude", actions: [{ do: "test" }, { do: "test" }], reason: "It could prove the idea wrong." })))
      .toBe("Claude chose: propose tests (2). It could prove the idea wrong.");
    expect(stepText(step("starting", {}))).toBeNull();
  });

  it("fills in the value of every reference and never drops one", () => {
    expect(linkedParts("It is needed [T1, P1].", { T1: "Supported; it fell: -31 points", P1: '" Austin"' })).toEqual([
      { text: "It is needed " }, { text: "T1: Supported", ref: "T1" }, { text: 'P1: " Austin"', ref: "P1" }, { text: "." }]);
  });

  it("reads one prompt per line, without repeats or spaces at the end", () => {
    expect(promptLines("A is \n\n B is\nA is")).toEqual(["A is", " B is"]);
  });

  it("refuses limits the API would refuse", () => {
    const ok = { tests: 8, jobs: 60, minutes: 60, prompts: 10, questions: 25 };
    expect(limitProblem(ok)).toBeNull();
    expect(limitProblem({ ...ok, prompts: 11 })).toContain("Prompts");
    expect(limitProblem({ ...ok, tests: Number.NaN })).toContain("Tests");
  });

  it("says when the worker is gone instead of what it was doing", () => {
    const d = { worker_down: true, steps: [step("choice", { actions: [{ do: "graph" }] })] } as unknown as InvestigationDetail;
    expect(nowText(d)).toContain("does not answer");
    expect(nowText({ ...d, worker_down: false })).toContain("graph");
  });

  it("never says you approved what was approved in advance", () => {
    expect(stepText(step("decision", { kind: "round", auto: true, approve: { a: "f", b: "g" } }))).toBe("Approved in advance: 2 chosen, predictions locked.");
    expect(stepText(step("decision", { kind: "prompts", auto: true, prompts: ["a", "b"] }))).toBe("Uses the 2 other prompts you gave in the setup.");
  });

  it("takes no other prompts or enough of them", () => {
    const l = { tests: 8, jobs: 60, minutes: 60, prompts: 10, questions: 25 };
    const n = (k: number) => Array.from({ length: k }, (_, i) => `p${i}`);
    expect([0, 5, 9].map((k) => otherPromptsProblem(n(k), l))).toEqual([null, null, null]);
    expect(otherPromptsProblem(n(4), l)).toBe("Give 5 to 9 other prompts, or none.");
    expect(otherPromptsProblem(n(5), { ...l, prompts: 5 })).toMatch(/at least 6/);
  });
});
