import { beforeEach, describe, expect, it } from "vitest";
import { createApi } from "./api";
import { withLabel } from "./components/FeatureDictionary";
import { searchSummary } from "./components/FeatureSearch";
import { HUMAN_MARK, authorMark, groupRows, otherDescriptions, statusView } from "./descriptions";
import { mockFetch, resetMock } from "./mock";
import type { DescriptionCheck, FeatureLabel } from "./types";

const SET = "qwen3-0.6b-plt-lowl0";
const label = (over: Partial<FeatureLabel> = {}): FeatureLabel => ({ layer: 1, feature: 2, label: "x", explanation: "", source: "llm", id: "a", ...over });

describe("description status", () => {
  it("is untested until a test ran", () => {
    expect(statusView(null).text).toBe("Untested");
    expect(statusView(undefined).tone).toBe("none");
  });
  it("says what failed, and never calls a supported one true", () => {
    expect(statusView({ status: "partly", reasons: ["misses_medium"] }).detail).toMatch(/medium strength/);
    expect(statusView({ status: "partly", reasons: ["too_loose"] }).detail).toMatch(/stays silent/);
    expect(statusView({ status: "not_supported", reasons: ["misses_strong"] }).detail).toMatch(/could not be interpreted reliably.*fires strongly/);
    expect(statusView({ status: "supported", reasons: [] }).detail).toMatch(/does not prove/);
  });
  it("counts silent texts as right when they were left alone", () => {
    const check: DescriptionCheck = {
      status: "partly", reasons: [], balanced_accuracy: 0.8, wrong: [],
      groups: { strong: { picked: 9, total: 10 }, medium: { picked: 0, total: 0 }, random: { picked: 1, total: 10 } },
    };
    expect(groupRows(check)).toEqual([{ group: "strong", right: 9, total: 10 }, { group: "random", right: 9, total: 10 }]);
  });
});

describe("a test in its short form, as lists of labels carry it", () => {
  it("has no rows, and does not fail", () => {
    expect(groupRows({ status: "partly", reasons: [], balanced_accuracy: 0.8 })).toEqual([]);
  });
});

describe("who wrote it", () => {
  it("keeps the standard mark for a plain Claude description", () => {
    expect(authorMark(label())).toBeNull();
    expect(authorMark(label({ review: { verdict: "rejected" } }))).toBeNull();
    expect(authorMark(label({ review: { verdict: "confirmed" } }))).toMatch(/confirmed by a person/);
    expect(authorMark(label({ source: "human" }))).toBe(HUMAN_MARK);
  });
});

describe("lists of descriptions", () => {
  it("lists every other one, and drops a name when none is left", () => {
    const all = [label({ id: "b" }), label()];
    expect(otherDescriptions(all, all[0]!).map((d) => d.id)).toEqual(["a"]);
    expect(otherDescriptions(all, null)).toHaveLength(2);
    const named = withLabel(new Map(), "1:2", label());
    expect(withLabel(named, "1:2", null).size).toBe(0);
    expect(named.size).toBe(1);
  });
});

describe("the whole flow against the mock backend", () => {
  const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
  beforeEach(() => resetMock());

  it("collects, describes, tests, corrects and rejects", async () => {
    const at = [SET, 5, 4242] as const;
    expect((await api.getDictionaryFeature(...at)).firings).toBeNull();
    const seen: string[] = [];
    await api.collectFirings(...at, { intervalMs: 50, onUpdate: (s) => seen.push(s.status) });
    expect(seen).toContain("running");
    const claude = await api.labelFeature(...at);
    expect((await api.testDescription(...at, claude.id!)).check?.status).toBe("partly");

    const mine = await api.writeDescription(...at, { label: "mine", explanation: "", corrects: claude.id });
    let f = await api.getDictionaryFeature(...at);
    expect(f.label?.label).toBe("mine");
    expect(f.descriptions?.map((d) => d.id)).toEqual([mine.id, claude.id]);
    expect(f.firings?.count).toBe(40);

    for (const d of [mine, claude]) await api.reviewDescription(...at, d.id!, "rejected");
    f = await api.getDictionaryFeature(...at);
    expect(f.label).toBeNull();
    expect(f.descriptions).toHaveLength(2);
  });

  it("searches descriptions by words", async () => {
    const r = await api.searchFeatures(SET, "capital cities & towns");
    expect(r.hits.map((h) => h.feature)).toContain(16259);
    expect(r.hits[0]!.examples.length).toBeGreaterThan(0);
    expect(searchSummary("capital", r)).toMatch(/described features (is|are) close to "capital"/);
    const none = await api.searchFeatures(SET, "xylophone");
    expect(searchSummary("xylophone", none)).toMatch(/None of the .*can't be found/);
    expect(searchSummary("x", { described: 0, hits: [] })).toMatch(/nothing to search/);
  });

  it("explains a collection that failed", async () => {
    const failing = createApi(async () => new Response(JSON.stringify({ status: "failed", error: { message: "It does not match.", hint: "Check it." } }), { status: 202 }));
    await expect(failing.collectFirings(SET, 1, 2)).rejects.toMatchObject({ message: "It does not match.", hint: "Check it." });
  });
});
