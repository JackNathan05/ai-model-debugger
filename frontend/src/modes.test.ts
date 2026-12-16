import { describe, expect, it } from "vitest";
import { CATEGORIES, LABEL_MARK } from "./categories";
import { DEFAULT_VIEW } from "./graph";
import { mockFetch, resetMock } from "./mock";
import type { FeatureLabel } from "./types";
import {
  DEFAULT_MODE,
  EMPTY_WORKFLOW,
  EXPLORATION_MIN_WEIGHT,
  MODE_STORAGE_KEY,
  adaptViewToMode,
  firstSentence,
  graphViewFor,
  nextStep,
  readMode,
  strengthReference,
  strengthWord,
  workflowSteps,
  writeMode,
  type WorkflowState,
} from "./modes";

function memoryStorage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => void data.set(k, v),
  };
}

describe("mode persistence", () => {
  it("defaults to Exploration on a first visit", () => {
    expect(DEFAULT_MODE).toBe("exploration");
    expect(readMode(memoryStorage())).toBe("exploration");
    expect(readMode(null)).toBe("exploration");
  });

  it("remembers the chosen mode", () => {
    const s = memoryStorage();
    writeMode(s, "research");
    expect(s.data.get(MODE_STORAGE_KEY)).toBe("research");
    expect(readMode(s)).toBe("research");
    writeMode(s, "exploration");
    expect(readMode(s)).toBe("exploration");
  });

  it("ignores unknown values and storage that throws", () => {
    expect(readMode(memoryStorage({ [MODE_STORAGE_KEY]: "expert" }))).toBe("exploration");
    const broken = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(readMode(broken)).toBe("exploration");
    expect(() => writeMode(broken, "research")).not.toThrow();
  });
});

describe("strengthWord", () => {
  it("uses 50% and 20% of the reference as the boundaries", () => {
    expect(strengthWord(10, 10)).toBe("strong");
    expect(strengthWord(5, 10)).toBe("strong");
    expect(strengthWord(4.99, 10)).toBe("moderate");
    expect(strengthWord(2, 10)).toBe("moderate");
    expect(strengthWord(1.99, 10)).toBe("weak");
    expect(strengthWord(0.01, 10)).toBe("weak");
  });

  it("calls values above the reference strong", () => {
    expect(strengthWord(25, 10)).toBe("strong");
  });

  it("says nothing without a usable reference or for an inactive feature", () => {
    expect(strengthWord(3, null)).toBeNull();
    expect(strengthWord(3, undefined)).toBeNull();
    expect(strengthWord(3, 0)).toBeNull();
    expect(strengthWord(3, Number.NaN)).toBeNull();
    expect(strengthWord(0, 10)).toBeNull();
    expect(strengthWord(-1, 10)).toBeNull();
    expect(strengthWord(Number.POSITIVE_INFINITY, 10)).toBeNull();
  });
});

describe("strengthReference", () => {
  it("prefers the feature's corpus maximum", () => {
    expect(strengthReference(12, 8)).toEqual({ reference: 12, basis: "corpus" });
  });
  it("falls back to the strongest feature shown", () => {
    expect(strengthReference(null, 8)).toEqual({ reference: 8, basis: "shown" });
    expect(strengthReference(0, 8)).toEqual({ reference: 8, basis: "shown" });
  });
  it("is null when neither is known", () => {
    expect(strengthReference(null, 0)).toBeNull();
    expect(strengthReference(undefined, undefined)).toBeNull();
  });
});

describe("workflowSteps / nextStep", () => {
  const state = (patch: Partial<WorkflowState>): WorkflowState => ({ ...EMPTY_WORKFLOW, ...patch });
  const doneIds = (s: WorkflowState) => workflowSteps(s).filter((x) => x.done).map((x) => x.id);

  it("has the 8 PRD §4 steps in order, numbered 1 to 8", () => {
    const steps = workflowSteps(EMPTY_WORKFLOW);
    expect(steps.map((s) => s.id)).toEqual(["model", "prompt", "features", "graph", "feature", "intervene", "compare", "record"]);
    expect(steps.map((s) => s.n)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("points at choosing a model, then running a prompt", () => {
    expect(nextStep(workflowSteps(EMPTY_WORKFLOW))?.id).toBe("model");
    expect(nextStep(workflowSteps(state({ modelChosen: true })))?.id).toBe("prompt");
  });

  it("follows the experiment's state", () => {
    const base = state({ modelChosen: true, hasOutput: true });
    expect(nextStep(workflowSteps(base))?.id).toBe("features");
    expect(nextStep(workflowSteps({ ...base, featuresExtracted: true }))?.id).toBe("graph");
    expect(nextStep(workflowSteps({ ...base, featuresExtracted: true, graphBuilt: true }))?.id).toBe("feature");
    expect(nextStep(workflowSteps({ ...base, featuresExtracted: true, graphBuilt: true, featureInspected: true }))?.id).toBe("intervene");
    const intervened = { ...base, featuresExtracted: true, graphBuilt: true, interventions: 1 };
    expect(nextStep(workflowSteps(intervened))?.id).toBe("compare");
    expect(nextStep(workflowSteps({ ...intervened, interventions: 2 }))?.id).toBe("record");
    expect(nextStep(workflowSteps({ ...intervened, interventions: 2, hypothesis: true, observed: true }))).toBeNull();
  });

  it("counts an intervention as having picked a feature", () => {
    expect(doneIds(state({ interventions: 1 }))).toEqual(expect.arrayContaining(["feature", "intervene"]));
    expect(doneIds(state({ interventions: 0 }))).not.toContain("intervene");
    expect(doneIds(state({ interventions: null }))).not.toContain("intervene");
  });

  it("treats a written observation after one intervention as comparing", () => {
    expect(doneIds(state({ interventions: 1, observed: true }))).toContain("compare");
    expect(doneIds(state({ interventions: 0, observed: true }))).not.toContain("compare");
  });

  it("marks the record done with a hypothesis and an observation, or a status", () => {
    expect(doneIds(state({ hypothesis: true }))).not.toContain("record");
    expect(doneIds(state({ hypothesis: true, observed: true }))).toContain("record");
    expect(doneIds(state({ statusSet: true }))).toContain("record");
  });

  it("points at a step that was skipped before later ones", () => {
    const s = state({ modelChosen: true, hasOutput: true, featuresExtracted: true, interventions: 1 });
    expect(nextStep(workflowSteps(s))?.id).toBe("graph");
  });

  it("sends each step to a panel", () => {
    const targets = Object.fromEntries(workflowSteps(EMPTY_WORKFLOW).map((s) => [s.id, s.target]));
    expect(targets).toEqual({
      model: "panel-prompt",
      prompt: "panel-prompt",
      features: "panel-features",
      graph: "panel-graph",
      feature: "panel-features",
      intervene: "panel-features",
      compare: "panel-lab",
      record: "panel-record",
    });
  });
});

describe("graph starting view", () => {
  it("starts Exploration with a stricter edge threshold, Research as before", () => {
    expect(graphViewFor("research")).toEqual(DEFAULT_VIEW);
    expect(graphViewFor("exploration")).toEqual({ ...DEFAULT_VIEW, minWeight: EXPLORATION_MIN_WEIGHT });
    expect(EXPLORATION_MIN_WEIGHT).toBeGreaterThan(DEFAULT_VIEW.minWeight);
  });

  it("follows a mode switch only while the threshold is untouched", () => {
    const hidden = new Set(["n1"]);
    const v = { ...graphViewFor("research"), hidden };
    const switched = adaptViewToMode(v, "research", "exploration");
    expect(switched.minWeight).toBe(EXPLORATION_MIN_WEIGHT);
    expect(switched.hidden).toBe(hidden); // nothing else changes
    expect(adaptViewToMode(switched, "exploration", "research").minWeight).toBe(DEFAULT_VIEW.minWeight);
    const custom = { ...v, minWeight: 0.33 };
    expect(adaptViewToMode(custom, "research", "exploration")).toBe(custom);
    expect(adaptViewToMode(v, "research", "research")).toBe(v);
  });
});

describe("firstSentence", () => {
  it("keeps the first sentence of a description", () => {
    expect(firstSentence("Fires on capitals. Also on rivers.")).toBe("Fires on capitals.");
    expect(firstSentence("  No full stop here  ")).toBe("No full stop here");
    expect(firstSentence("Version 2.5 of it fires! Then more.")).toBe("Version 2.5 of it fires!");
    expect(firstSentence('Terms like "NZD." Then more.')).toBe('Terms like "NZD."');
  });
});

describe("category tags", () => {
  it("uses the report's exact category names (src/aimd/api/report.py)", () => {
    expect(Object.fromEntries(Object.entries(CATEGORIES).map(([k, v]) => [k, v.name]))).toEqual({
      measured: "Measured",
      extracted: "Extracted feature (transcoder)",
      estimated: "Estimated attribution",
      generated: "Generated description (Claude)",
      observed: "Observed through intervention",
    });
    expect(LABEL_MARK).toBe("Claude-written, not verified");
  });
});

describe("mock mode", () => {
  it("has a few feature names, so Exploration shows names first offline", async () => {
    resetMock();
    const res = await mockFetch("/api/dictionary/qwen3-0.6b-plt-lowl0/labels", undefined, { latencyMs: 0 });
    const labels = (await res.json()) as FeatureLabel[];
    expect(labels.length).toBeGreaterThanOrEqual(3);
    expect(labels.some((l) => l.layer === 24 && l.feature === 16259)).toBe(true);
    expect(labels.every((l) => /mock/i.test(`${l.label} ${l.explanation}`))).toBe(true);
  });
});

// ---- switching mode must not change what is fetched ----------------------------
// There is no DOM test library here, so this guards the rule statically: no effect that depends on the mode
// may call the API, and the mode is never passed to the API client. (Mode-dependent effects only change the
// graph's view or Cytoscape classes.)

// Source text of the components and App, read at build time by Vite (no Node APIs needed).
const SOURCES: Record<string, string> = {
  ...import.meta.glob<string>("./components/*.tsx", { query: "?raw", import: "default", eager: true }),
  ...import.meta.glob<string>("./App.tsx", { query: "?raw", import: "default", eager: true }),
};
const MODE_NAMES = ["mode", "exploration", "modeRef"];

/** Each useEffect(...) call's full text (naive bracket matching; the sources have no unbalanced brackets in strings). */
function effects(src: string): string[] {
  const out: string[] = [];
  let i = src.indexOf("useEffect(");
  while (i !== -1) {
    let depth = 0;
    let j = i + "useEffect".length;
    for (; j < src.length; j++) {
      const c = src[j];
      if (c === "(" || c === "{" || c === "[") depth++;
      else if (c === ")" || c === "}" || c === "]") {
        depth--;
        if (depth === 0) break;
      }
    }
    out.push(src.slice(i, j + 1));
    i = src.indexOf("useEffect(", j);
  }
  return out;
}

function deps(effect: string): string[] {
  const m = effect.match(/\[([^[\]]*)\]\s*,?\s*\)$/);
  return m ? m[1]!.split(",").map((d) => d.trim()).filter(Boolean) : [];
}

describe("mode switching makes no API calls", () => {
  const files = Object.keys(SOURCES);

  it("finds the effects it checks", () => {
    const all = files.flatMap((f) => effects(SOURCES[f]!));
    expect(all.length).toBeGreaterThan(20);
    expect(all.some((e) => deps(e).includes("mode"))).toBe(true); // the graph's view adaptation
  });

  for (const file of files) {
    it(`${file.split(/[\\/]/).pop()}: no mode-dependent effect calls the API`, () => {
      const src = SOURCES[file]!;
      for (const e of effects(src)) {
        const modeDep = deps(e).some((d) => MODE_NAMES.includes(d));
        if (modeDep) expect(e).not.toMatch(/\bapi\.|featureReferenceMax|loadSaved|loadContext|fetch\(/);
      }
      expect(src).not.toMatch(/api\.[A-Za-z]+\([^)]*\b(mode|exploration)\b/);
    });
  }
});
