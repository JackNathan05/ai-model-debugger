import { describe, expect, it } from "vitest";
import { changeText, markOf, watchSummary } from "./versions";
import type { WatchDetail } from "./types";

const base = { n: 20, enough: true, uncertain: false, alarms: [], tested: 900, answers: [] } as unknown as WatchDetail;

describe("comparison of versions", () => {
  it("says first when nothing can be concluded", () => {
    expect(watchSummary({ ...base, n: 5, enough: false })).toContain("no alarms: chance cannot be ruled out");
    expect(watchSummary({ ...base, uncertain: true, alarms: [{}] } as never)).toContain("uncertain");
    expect(watchSummary(base)).toBe("All 20 answers are the same. No feature changed clearly.");
  });
  it("keeps a mark in the history but does not count it after it was taken back", () => {
    const m = (mark: string | null) => ({ mark, reason: "r", at: "" });
    const a = { layer: 2, feature: 5 };
    expect(markOf({ marks: { "2/5": [m("expected")] } } as never, a)?.reason).toBe("r");
    expect(markOf({ marks: { "2/5": [m("expected"), m(null)] } } as never, a)).toBeNull();
  });
  it("words a change", () => {
    expect(changeText({ before: 10, after: 7, size: 0.3 })).toBe("Weaker by 30%");
    expect(changeText({ before: 0, after: 7, size: null })).toContain("New");
    expect(changeText({ before: 3, after: 0, size: 1 })).toContain("Gone");
  });
});
