import { describe, expect, it } from "vitest";
import { createApi } from "./api";
import { mockFetch } from "./mock";
import { groupPlans, minutes, metText, parseMinChange, tallyText } from "./plans";
import type { ExperimentPlan } from "./types";

const plan = (id: string, status: ExperimentPlan["status"], approved_at: string | null = null) => ({ id, status, approved_at }) as ExperimentPlan;

describe("suggested experiments", () => {
  it("groups by decision, newest approval first", () => {
    const g = groupPlans([plan("a", "approved", "2026-12-26T10:00:00Z"), plan("b", "suggested"), plan("c", "approved", "2026-12-26T11:00:00Z"), plan("d", "known"), plan("e", "dismissed")]);
    expect(g.approved.map((p) => p.id)).toEqual(["c", "a"]);
    expect([g.waiting, g.known, g.dismissed].map((x) => x.map((p) => p.id))).toEqual([["b"], ["d"], ["e"]]);
  });

  it("always counts the failures with the passes", () => {
    const tally = { approved: 9, finished: 8, all_met: 2, about_output: 6, level_2: 1 };
    expect(tallyText({ tally })).toBe("Every part of the prediction came true in 2 of 8 finished experiments. 1 of the 6 about the output reached evidence level 2. The more ideas you test, the more pass by chance.");
    expect(tallyText({ tally: { ...tally, finished: 0 } })).toBeNull();
  });

  it("says plainly when a part could not be checked", () => {
    expect([true, false, null].map(metText)).toEqual(["Came true", "Did not come true", "Could not be checked"]);
  });

  it("formats times and reads thresholds", () => {
    expect([30, 60, 210].map(minutes)).toEqual(["under a minute", "about 1 minute", "about 4 minutes"]);
    expect(["5", "0", "", "x", "96", "12.5"].map(parseMinChange)).toEqual([0.05, null, null, null, null, 0.125]);
  });

  it("sends the version that was read when approving", async () => {
    const calls: { url: string; body: unknown }[] = [];
    const api = createApi(async (url, init) => {
      calls.push({ url: String(url), body: JSON.parse(String(init?.body)) });
      return new Response("{}", { status: 202, headers: { "Content-Type": "application/json" } });
    });
    await api.approvePlan({ id: "p1", fingerprint: "abc" });
    expect(calls).toEqual([{ url: "/api/plans/p1/approve", body: { fingerprint: "abc" } }]);
  });

  it("the mock lists no suggestions", async () => {
    const api = createApi(mockFetch);
    const [exp] = await api.listExperiments();
    expect((await api.listPlans(exp!.id)).plans).toEqual([]);
  });
});
