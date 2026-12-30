import { describe, expect, it } from "vitest";
import { createApi } from "./api";
import { mockFetch } from "./mock";
import { canCheckAcross, groupPlans, minutes, metText, parseMinChange, planRuns, tallyText } from "./plans";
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
    const text = tallyText({ tally: { ...tally, verdicts: { not_supported: 6, supported: 2, invalid: 1 } } });
    expect(text).toMatch(/^Verdicts so far: 2 supported, 6 not supported, 1 invalid\. /);
    expect(text).toMatch(/1 in 23 random features/);
  });

  it("offers other prompts only for a supported test of one feature", () => {
    const p = (id: string, template: string) => ({ status: "approved", spec: { template }, verdict: { id } }) as unknown as ExperimentPlan;
    expect([p("supported", "needed"), p("partial", "needed"), p("supported", "contributes"), p("supported", "direct")].map(canCheckAcross)).toEqual([true, false, false, true]);
  });

  it("lists the second run only when it ran", () => {
    const p = { job_ids: ["a", "b"], confirm_job_ids: ["", "c"], spec: { tests: [{ name: "A" }, { name: "B" }], confirm: [{ name: "half A" }, { name: "half B" }] } } as unknown as ExperimentPlan;
    expect(planRuns(p)).toEqual([{ jobId: "a", name: "A" }, { jobId: "b", name: "B" }, { jobId: "c", name: "half B" }]);
    expect(planRuns({ ...p, confirm_job_ids: undefined })).toHaveLength(2);
  });

  it("says plainly when a part could not be checked", () => {
    expect([true, false, null].map((m) => metText(m))).toEqual(["Came true", "Did not come true", "Could not be checked"]);
    expect([true, false, null].map((m) => metText(m, true))).toEqual(["Yes", "No", "Open"]);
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
