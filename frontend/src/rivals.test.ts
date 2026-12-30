import { describe, expect, it } from "vitest";
import { stepText } from "./investigations";
import { EXPECT_WORDS, RESULT_WORDS, asChosen, chosenProblem } from "./rivals";
import type { RivalCandidate } from "./types";

const c = (id: string): RivalCandidate => ({ explanation: { id, kind: "words", words: [1], features: [], text: id }, swaps: [], proposed: false });

describe("competing explanations", () => {
  it("needs two or three", () => {
    expect(chosenProblem(1, 3)).toContain("at least 2");
    expect(chosenProblem(2, 3)).toBeNull();
    expect(chosenProblem(4, 3)).toBe("Choose at most 3.");
  });
  it("keeps the order in which they were offered", () => {
    expect(asChosen([c("C1"), c("C2"), c("C3")], ["C3", "C1"]).map((e) => e.id)).toEqual(["C1", "C3"]);
  });
  it("does not turn 'cannot say' into a no", () => {
    expect([RESULT_WORDS(null), RESULT_WORDS(false), EXPECT_WORDS(null)]).toEqual(["cannot say", "no", "-"]);
  });
  it("tells in the record that the predictions were locked", () => {
    const step = (kind: string, data: object) => stepText({ n: 1, created_at: "", kind, data } as never);
    expect(step("locked", { explanations: [1, 2], tests: [1, 2, 3] })).toBe("Locked: 2 explanations, and what each expects of 3 tests.");
    expect(step("trial", { id: "X1", answer: null, measured: "m" })).toBe("X1: cannot say. m");
  });
});
