import { describe, expect, it } from "vitest";
import {
  graphScores,
  DEFAULT_VIEW,
  NO_EXTRA,
  addNeighbours,
  attributeJobs,
  describeTargets,
  formatProb,
  mergeGraph,
  placeNewNodes,
  targetParams,
  typedTargetProblem,
  edgeKey,
  expandEdges,
  exportGraph,
  graphLayers,
  latestAttributeJob,
  layoutGraph,
  neighbourhood,
  nodeEdges,
  nodeName,
  pathBetween,
  visibleGraph,
  type GraphView,
} from "./graph";
import type { AttributeResult, JobInfo } from "./types";

// t:P0 -> f1 (L0) -> f2 (L2) -> logit;  t:P1 -> f3 (L1) -> logit (weak, negative);  e:L1:P1 -> f2
const result: AttributeResult = {
  kind: "attribute",
  input_tokens: ["Hello", " world"],
  logit_targets: [{ token: "!", token_id: 0, prob: 0.5 }],
  nodes: [
    { id: "t:P0", kind: "token", position: 0, label: "Hello" },
    { id: "t:P1", kind: "token", position: 1, label: " world" },
    { id: "f:L0:P0:5", kind: "feature", layer: 0, position: 0, feature: 5, activation: 3 },
    { id: "f:L2:P1:7", kind: "feature", layer: 2, position: 1, feature: 7, activation: 1 },
    { id: "f:L1:P1:9", kind: "feature", layer: 1, position: 1, feature: 9, activation: 2 },
    { id: "e:L1:P1", kind: "error", layer: 1, position: 1 },
    { id: "l:0", kind: "logit", position: 1, label: "!" },
  ],
  edges: [
    { source: "t:P0", target: "f:L0:P0:5", weight: 1.0 },
    { source: "f:L0:P0:5", target: "f:L2:P1:7", weight: 0.8 },
    { source: "f:L2:P1:7", target: "l:0", weight: 0.6 },
    { source: "t:P1", target: "f:L1:P1:9", weight: 0.5 },
    { source: "f:L1:P1:9", target: "l:0", weight: -0.02 },
    { source: "e:L1:P1", target: "f:L2:P1:7", weight: 0.3 },
  ],
  n_active_features: 3,
  pruning: {},
};

const view = (over: Partial<GraphView> = {}): GraphView => ({ ...DEFAULT_VIEW, ...over });

describe("graph helpers", () => {
  it("finds the newest succeeded attribute job", () => {
    const job = (id: string, type: JobInfo["job_type"], status: JobInfo["status"], t: string) =>
      ({ job_id: id, experiment_id: "e", job_type: type, status, progress: 1, created_at: t }) as JobInfo;
    const jobs = [
      job("a", "attribute", "succeeded", "2026-12-15T10:00:00Z"),
      job("b", "attribute", "failed", "2026-12-15T12:00:00Z"),
      job("c", "attribute", "succeeded", "2026-12-15T11:00:00Z"),
      job("d", "extract_features", "succeeded", "2026-12-15T13:00:00Z"),
    ];
    expect(latestAttributeJob(jobs)?.job_id).toBe("c");
  });

  it("names nodes and finds the layer range", () => {
    expect(nodeName(result.nodes[2]!, result.input_tokens)).toBe("L0:5");
    expect(nodeName(result.nodes[5]!, result.input_tokens)).toBe("Error L1");
    expect(nodeName(result.nodes[0]!, result.input_tokens)).toBe('Token "Hello"');
    expect(nodeName(result.nodes[6]!, result.input_tokens)).toBe('Output "!"');
    expect(graphLayers(result.nodes)).toEqual({ min: 0, max: 2 });
  });

  it("lays tokens at the bottom, outputs at the top and layers in between", () => {
    const pos = layoutGraph(result);
    const y = (id: string) => pos.get(id)!.y;
    expect(y("t:P0")).toBeGreaterThan(y("f:L0:P0:5"));
    expect(y("f:L0:P0:5")).toBeGreaterThan(y("f:L1:P1:9"));
    expect(y("f:L2:P1:7")).toBeGreaterThan(y("l:0"));
    expect(pos.get("t:P1")!.x).toBeGreaterThan(pos.get("t:P0")!.x);
    // Two nodes in the same cell (L1, P1) don't overlap.
    expect(pos.get("f:L1:P1:9")!.x).not.toBe(pos.get("e:L1:P1")!.x);
    expect(pos.size).toBe(result.nodes.length);
  });

  it("drops weak edges and the nodes left without edges", () => {
    const v = visibleGraph(result, view({ minWeight: 0.05 }));
    expect(v.edges.has("f:L1:P1:9->l:0")).toBe(false); // 0.02 < 0.05
    expect(v.nodes.has("f:L1:P1:9")).toBe(true); // still has t:P1 -> f
    expect(v.nodes.has("t:P1")).toBe(true);
    const strict = visibleGraph(result, view({ minWeight: 0.7 }));
    expect([...strict.edges].sort()).toEqual(["f:L0:P0:5->f:L2:P1:7", "t:P0->f:L0:P0:5"]);
    expect(strict.nodes.has("f:L1:P1:9")).toBe(false);
    expect(strict.nodes.has("t:P1")).toBe(true); // tokens and outputs always stay
    expect(visibleGraph(result, view({ minWeight: 0.7, hideIsolated: false })).nodes.has("f:L1:P1:9")).toBe(true);
  });

  it("filters by layer, error nodes, hidden nodes and focus", () => {
    expect(visibleGraph(result, view({ layers: [1, 2] })).nodes.has("f:L0:P0:5")).toBe(false);
    expect(visibleGraph(result, view({ showErrors: false })).nodes.has("e:L1:P1")).toBe(false);
    const hid = visibleGraph(result, view({ hidden: new Set(["f:L2:P1:7"]) }));
    expect(hid.nodes.has("f:L2:P1:7")).toBe(false);
    expect(hid.edges.has("f:L2:P1:7->l:0")).toBe(false);
    const focus = visibleGraph(result, view({ focus: new Set(["t:P0", "f:L0:P0:5"]) }));
    expect([...focus.nodes].sort()).toEqual(["f:L0:P0:5", "t:P0"]);
  });

  it("reveals hidden edges when a node is expanded", () => {
    const keys = expandEdges(result.edges, "l:0", "up");
    expect(keys.sort()).toEqual(["f:L1:P1:9->l:0", "f:L2:P1:7->l:0"]);
    const v = visibleGraph(result, view({ minWeight: 0.05, revealed: new Set(keys) }));
    expect(v.edges.has("f:L1:P1:9->l:0")).toBe(true);
    expect(expandEdges(result.edges, "t:P0", "down")).toEqual(["t:P0->f:L0:P0:5"]);
  });

  it("lists a node's edges strongest first and its neighbourhood", () => {
    const { incoming, outgoing } = nodeEdges(result.edges, "f:L2:P1:7");
    expect(incoming.map((e) => e.source)).toEqual(["f:L0:P0:5", "e:L1:P1"]);
    expect(outgoing.map(edgeKey)).toEqual(["f:L2:P1:7->l:0"]);
    expect([...neighbourhood(result.edges, "f:L2:P1:7")].sort()).toEqual(["e:L1:P1", "f:L0:P0:5", "f:L2:P1:7", "l:0"]);
  });

  it("finds the nodes on paths between two nodes, in either order", () => {
    const p = pathBetween(result.edges, "l:0", "t:P0");
    expect([...p.nodes].sort()).toEqual(["f:L0:P0:5", "f:L2:P1:7", "l:0", "t:P0"]);
    expect(p.edges.has("e:L1:P1->f:L2:P1:7")).toBe(false);
    expect(pathBetween(result.edges, "t:P0", "t:P1").nodes.size).toBe(0);
  });

  it("exports the graph with its provenance", () => {
    const job = { job_id: "j", experiment_id: "e", job_type: "attribute", status: "succeeded", progress: 1, created_at: "x", repro: null } as JobInfo;
    const out = exportGraph(result, job, "Hello world");
    expect(out.format).toBe("aimd.attribution_graph");
    expect(out.prompt).toBe("Hello world");
    expect(out.graph).toBe(result);
    expect(String(out.edge_weight)).toContain("not a validated causal effect");
  });

  it("lists saved graphs newest first", () => {
    const job = (id: string, status: JobInfo["status"], t: string) =>
      ({ job_id: id, experiment_id: "e", job_type: "attribute", status, progress: 1, created_at: t }) as JobInfo;
    const jobs = [job("a", "succeeded", "2026-12-15T10:00:00Z"), job("b", "failed", "2026-12-15T12:00:00Z"), job("c", "succeeded", "2026-12-15T11:00:00Z")];
    expect(attributeJobs(jobs).map((j) => j.job_id)).toEqual(["c", "a"]);
  });

  it("describes targets and keeps tiny probabilities visible", () => {
    expect(formatProb(0.62)).toBe("62%");
    expect(formatProb(0.004)).toBe("0.4%");
    expect(formatProb(0.00001)).toBe("<0.1%");
    expect(describeTargets([{ token: " Austin", token_id: 1, prob: 0.1 }], "chosen")).toBe('chosen: " Austin"');
    expect(describeTargets(result.logit_targets, "auto")).toBe('most likely: "!"');
    expect(describeTargets(null, null)).toBe("not loaded yet");
  });

  it("splits picked and typed targets and checks typed ones", () => {
    expect(
      targetParams([
        { token: " Paris", token_id: 5 },
        { token: " Austin", token_id: null },
        { token: " Paris", token_id: 5 },
      ]),
    ).toEqual({ ids: [5], tokens: [" Austin"] });
    expect(typedTargetProblem("")).toMatch(/Type/);
    expect(typedTargetProblem(" New York")).toMatch(/more than one word/);
    expect(typedTargetProblem(" Austin")).toBeNull();
  });

  it("merges hidden neighbours without repeats and places them in their cell", () => {
    const page = {
      nodes: [
        { id: "f:L1:P1:42", kind: "feature" as const, layer: 1, position: 1, feature: 42, activation: 0.5 },
        { id: "f:L0:P0:5", kind: "feature" as const, layer: 0, position: 0, feature: 5, activation: 3 }, // already there
      ],
      edges: [
        { source: "f:L1:P1:42", target: "f:L2:P1:7", weight: 0.01 },
        { source: "t:P0", target: "f:L0:P0:5", weight: 1.0 }, // already there
        { source: "f:L1:P1:99", target: "f:L2:P1:7", weight: 0.01 }, // unknown source: skipped
      ],
    };
    const extra = addNeighbours(result, NO_EXTRA, page);
    expect(extra.nodes.map((n) => n.id)).toEqual(["f:L1:P1:42"]);
    expect(extra.edges.map(edgeKey)).toEqual(["f:L1:P1:42->f:L2:P1:7"]);
    expect(addNeighbours(mergeGraph(result, extra), extra, page)).toBe(extra);
    const merged = mergeGraph(result, extra);
    expect(merged.nodes.length).toBe(result.nodes.length + 1);
    expect(mergeGraph(result, NO_EXTRA)).toBe(result);

    const pos = layoutGraph(result);
    const added = placeNewNodes(result, result.nodes, extra.nodes).get("f:L1:P1:42")!;
    expect(added.y).toBe(pos.get("f:L1:P1:9")!.y); // same layer row
    const taken = [pos.get("f:L1:P1:9")!.x, pos.get("e:L1:P1")!.x];
    expect(taken).not.toContain(added.x); // beside the nodes already in the cell
    expect(Math.abs(added.x - pos.get("f:L1:P1:9")!.x)).toBeLessThan(100);
  });

  it("keeps the edge-strength scale of the graph as built", () => {
    const strong = { source: "t:P1", target: "f:L1:P1:9", weight: 50 };
    const merged = mergeGraph(result, { nodes: [], edges: [strong] });
    // Scaled to the original strongest edge (1.0), a 0.05 threshold still shows 0.3 edges.
    expect(visibleGraph(merged, view({ minWeight: 0.05 }), 1).edges.has("e:L1:P1->f:L2:P1:7")).toBe(true);
    expect(visibleGraph(merged, view({ minWeight: 0.05 })).edges.has("e:L1:P1->f:L2:P1:7")).toBe(false);
  });
});

describe("graphScores", () => {
  it("needs both scores, which older graphs lack", () => {
    expect(graphScores({ replacement_score: 0.41, completeness_score: 0.85 })).toEqual({ replacement: 0.41, completeness: 0.85 });
    expect(graphScores({})).toBeNull();
    expect(graphScores({ replacement_score: null, completeness_score: 0.8 })).toBeNull();
  });
});
