import { beforeEach, describe, expect, it } from "vitest";
import { createApi } from "./api";
import {
  BOX, MAX_CIRCUIT_SIZE, alternativeExclusions, circuitDiagram, circuitStatus, circuitTestParams, compareCircuits, highlightFor,
  alonePromptProblem, otherPrompts, pathwayHighlight, percent, routes, sizeProblem,
} from "./circuits";
import { controlsSummary } from "./lab";
import { mockFetch, resetMock } from "./mock";
import type { CircuitFeature, CircuitResult } from "./types";

const feat = (layer: number, position: number, feature: number, importance = 0.1): CircuitFeature => ({
  id: `f:L${layer}:P${position}:${feature}`, layer, position, feature, importance, activation: 2, influence: 0.1, traceable: 1, net: 1, direct: 0,
});

const circuit = (over: Partial<CircuitResult> = {}): CircuitResult => {
  const features = over.features ?? [feat(1, 0, 11, 0.3), feat(2, 0, 12, 0.2), feat(5, 2, 13, 0.4)];
  const [a, b, c] = features.map((f) => f.id);
  return {
    kind: "circuit", graph_job_id: "g", input_tokens: ["A", " b", " c"], target: { token: " x", token_id: 7, prob: 0.8 }, size: 20,
    exclude_broad: false, excluded: [], features,
    groups: [{ position: 2, members: [c!], importance: 0.4 }, { position: 0, members: [a!, b!], importance: 0.35 }],
    edges: [
      { source: "t:P0", target: a!, weight: 1 }, { source: a!, target: b!, weight: 9 }, { source: a!, target: c!, weight: 2 },
      { source: b!, target: c!, weight: -5 }, { source: c!, target: "l:7", weight: 4 },
    ],
    n_edges: 5, pathways: [], share_carried: 0.17, share_direct: 0.06, share_unexplained: 0.6, n_graph_features: 9, method: "", group_similarity: 0.5,
    ...over,
  };
};

describe("circuit wording", () => {
  it("calls a circuit tested only at evidence level 2", () => {
    expect(circuitStatus(null)).toEqual({ text: "Candidate circuit, not tested", tested: false });
    expect(circuitStatus(1).tested).toBe(false);
    expect(circuitStatus(1).text).toContain("Candidate");
    expect(circuitStatus(2).text).toContain("Tested circuit");
  });
  it("formats shares and checks the size", () => {
    expect([percent(0.173), percent(0.0158), percent(0), percent(null)]).toEqual(["17%", "1.6%", "0%", "not known"]);
    expect(sizeProblem(20)).toBeNull();
    for (const bad of [0, 1.5, NaN, MAX_CIRCUIT_SIZE + 1]) expect(sizeProblem(bad)).not.toBeNull();
  });
});

describe("diagram", () => {
  it("merges the connections of a group and leaves out those inside it", () => {
    const d = circuitDiagram(circuit());
    expect(d.boxes.map((b) => b.id).sort()).toEqual(["g:f:L1:P0:11", "g:f:L5:P2:13", "l:7", "t:P0", "t:P2"]);
    expect(d.lines).toContainEqual({ source: "g:f:L1:P0:11", target: "g:f:L5:P2:13", weight: -3 });
    expect(d.nLines).toBe(3);
  });
  it("puts later layers higher and never overlaps boxes", () => {
    const features = [feat(1, 0, 1), feat(1, 0, 2), feat(1, 0, 3), feat(3, 0, 4), feat(3, 1, 5)];
    const d = circuitDiagram(circuit({ features, groups: features.map((f) => ({ position: f.position, members: [f.id], importance: 0.1 })), edges: [] }));
    const y = (id: string) => d.boxes.find((b) => b.id === id)!.y;
    expect(y("l:7")).toBeLessThan(y("g:f:L3:P0:4"));
    expect(y("g:f:L3:P0:4")).toBeLessThan(y("g:f:L1:P0:1"));
    expect(y("g:f:L1:P0:1")).toBeLessThan(y("t:P0"));
    d.boxes.forEach((a, i) => d.boxes.slice(i + 1).forEach((b) => {
      expect(Math.abs(a.x - b.x) >= BOX.width || Math.abs(a.y - b.y) >= BOX.height).toBe(true);
    }));
  });
});

describe("showing it in the graph", () => {
  it("sends the pruned-away parts along", () => {
    expect(highlightFor(circuit()).nodes).toHaveLength(3);
    const one = highlightFor(circuit(), ["f:L5:P2:13"]);
    expect(one.edges).toHaveLength(3);
    expect(one.jobId).toBe("g");
  });
  it("builds a pathway outside the circuit from its own weights", () => {
    const h = pathwayHighlight(circuit(), { nodes: ["t:P1", "f:L4:P1:99", "l:7"], weights: [0.5, -2] });
    expect(h.edges).toEqual([{ source: "t:P1", target: "f:L4:P1:99", weight: 0.5 }, { source: "f:L4:P1:99", target: "l:7", weight: -2 }]);
    expect(h.nodes).toMatchObject([{ layer: 4, position: 1, feature: 99 }]);
  });
});

it("compares by layer and feature number, not by word", () => {
  const other = circuit({ features: [feat(1, 1, 11, 0.5), feat(3, 0, 12)] });
  const d = compareCircuits(circuit(), other);
  expect(d.both).toEqual([{ layer: 1, feature: 11, a: 0.3, b: 0.5 }]);
  expect(d.onlyA.map((r) => r.feature)).toEqual([12, 13]);
  expect(d.onlyB.map((r) => [r.layer, r.feature])).toEqual([[3, 12]]);
});

it("an alternative leaves out this circuit and what it left out", () => {
  const c = circuit({ excluded: [{ layer: 9, feature: 9 }, { layer: 1, feature: 11 }] });
  expect(alternativeExclusions(c)).toHaveLength(4);
});

describe("with the mock backend", () => {
  beforeEach(() => resetMock());
  const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
  const load = { model_id: "qwen3-0.6b", transcoder_set_id: "qwen3-0.6b-plt-lowl0", dtype: "float32" as const, lazy_encoder: true, lazy_decoder: true, offload: "none" as const };

  it("finds, tests and lists a circuit, and finds an alternative", async () => {
    const prompt = "The capital of France is";
    const exp = await api.createExperiment({ prompt, load });
    const graph = await api.runAttribute(exp.id, prompt, { intervalMs: 50 });
    const found = await api.runCircuit(exp.id, { prompt, graph_job_id: graph.job.job_id, size: 12 }, { intervalMs: 50 });
    expect(found.result.features).toHaveLength(12);
    expect(found.result.share_carried).toBeGreaterThan(0);
    expect(found.result.share_carried).toBeLessThanOrEqual(1.0001);
    const test = await api.runIntervene(exp.id, circuitTestParams(prompt, found.job.job_id, found.result), { intervalMs: 50 });
    expect(test.result.controls).toHaveLength(10);
    expect(controlsSummary(test.result)).toMatch(/of 10 random sets of 12 other features/);
    const alt = await api.runCircuit(exp.id, { prompt, graph_job_id: graph.job.job_id, size: 12, exclude: alternativeExclusions(found.result) }, { intervalMs: 50 });
    expect(compareCircuits(found.result, alt.result).both).toEqual([]);
    const { circuits } = await api.listCircuits(exp.id);
    expect(circuits.map((c) => [c.job_id, c.is_alternative])).toEqual([[alt.job.job_id, true], [found.job.job_id, false]]);
    expect(circuits[1]!.evidence_level).toBe(test.result.evidence!.level);
  }, 30000);
});

describe("stronger tests (ADR-016)", () => {
  const f = (n: number) => `f:L1:P1:${n}`;
  const path = (nodes: string[], share: number, in_circuit = true) => ({ nodes, share, sign: 1, n_features: nodes.length - 2, in_circuit });
  const circuit = (groups: string[][], pathways: unknown[]) =>
    ({ groups: groups.map((members) => ({ members, position: 1, importance: 0.1 })), pathways }) as unknown as CircuitResult;

  it("keeps only routes that share no feature, also not through a group of similar ones", () => {
    const c = circuit([[f(1), f(2)], [f(3)], [f(4)]], [
      path(["t:P0", f(3), "l:0"], 0.02), path(["t:P0", f(1), "l:0"], 0.05), path(["t:P1", f(2), f(4), "l:0"], 0.04), path(["t:P1", f(9), "l:0"], 0.5, false),
    ]);
    expect(routes(c).map((r) => [r.share, r.groups])).toEqual([[0.05, [[f(1), f(2)]]], [0.02, [[f(3)]]]]);
  });

  it("reads one prompt per line and refuses the circuit's own", () => {
    expect(otherPrompts("a b \n\n c\n")).toEqual(["a b", " c"]);
    expect(alonePromptProblem(["a"], "b")).toBeNull();
    expect(alonePromptProblem(["a", "a"], "b")).not.toBeNull();
    expect(alonePromptProblem(["b "], "b")).not.toBeNull();
  });

  it("says well tested only when the whole test passed", () => {
    expect(circuitStatus(2, true).text).toBe("Well tested on these prompts");
    expect(circuitStatus(2).text).toContain("evidence level 2");
  });
});
