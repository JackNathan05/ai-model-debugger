// Performance of the graph logic on a large synthetic graph (PRD 1.3: "graphs with large numbers of
// nodes and connections"). Limits are generous (CI machines are slower than a desktop); the measured
// times are printed so regressions are visible.

import { describe, expect, it } from "vitest";
import {
  DEFAULT_VIEW,
  addNeighbours,
  edgeKey,
  expandEdges,
  layoutGraph,
  mergeGraph,
  NO_EXTRA,
  nodeEdges,
  pathBetween,
  placeNewNodes,
  visibleGraph,
} from "./graph";
import { syntheticGraph } from "./graphSynth";

function time<T>(label: string, fn: () => T, runs = 5): { value: T; ms: number } {
  let value = fn(); // warm up
  const t0 = performance.now();
  for (let i = 0; i < runs; i++) value = fn();
  const ms = (performance.now() - t0) / runs;
  console.log(`[perf] ${label}: ${ms.toFixed(2)} ms`);
  return { value, ms };
}

describe("graph logic on a 1,500-node / 25,000-edge graph", () => {
  const big = syntheticGraph({ nodes: 1500, edges: 25000 });

  it("generates the requested size", () => {
    expect(big.nodes.length).toBe(1500);
    expect(big.edges.length).toBe(25000);
    expect(new Set(big.edges.map(edgeKey)).size).toBe(25000);
    const ids = new Set(big.nodes.map((n) => n.id));
    expect(big.edges.every((e) => ids.has(e.source) && ids.has(e.target))).toBe(true);
  });

  it("lays out, filters, expands and finds paths quickly", () => {
    const layout = time("layoutGraph", () => layoutGraph(big));
    expect(layout.value.size).toBe(1500);
    expect(layout.ms).toBeLessThan(100);

    const vis = time("visibleGraph (default view)", () => visibleGraph(big, DEFAULT_VIEW));
    expect(vis.value.edges.size).toBeGreaterThan(0);
    expect(vis.ms).toBeLessThan(100);

    const all = time("visibleGraph (all edges)", () => visibleGraph(big, { ...DEFAULT_VIEW, minWeight: 0 }));
    expect(all.value.edges.size).toBe(25000);
    expect(all.ms).toBeLessThan(150);

    const hub = big.nodes.find((n) => n.kind === "logit")!.id;
    const exp = time("expandEdges", () => expandEdges(big.edges, hub, "up"));
    expect(exp.value.length).toBeGreaterThan(0);
    const revealed = new Set(exp.value);
    const after = time("visibleGraph after expanding", () => visibleGraph(big, { ...DEFAULT_VIEW, revealed }));
    expect(after.ms).toBeLessThan(150);
    expect(time("nodeEdges", () => nodeEdges(big.edges, hub)).ms).toBeLessThan(50);

    const token = big.nodes.find((n) => n.kind === "token")!.id;
    const path = time("pathBetween (all edges)", () => pathBetween(big.edges, token, hub));
    expect(path.value.nodes.size).toBeGreaterThan(1);
    expect(path.ms).toBeLessThan(250);
  });

  it("merges a page of hidden connections quickly", () => {
    const more = syntheticGraph({ nodes: 1500, edges: 25000, seed: 99 });
    const page = { nodes: more.nodes.slice(0, 200), edges: more.edges.slice(0, 2000) };
    const merged = time("addNeighbours + mergeGraph (200 nodes, 2,000 edges)", () => mergeGraph(big, addNeighbours(big, NO_EXTRA, page)));
    expect(merged.ms).toBeLessThan(150);
    const placed = time("placeNewNodes (200 nodes)", () => placeNewNodes(big, big.nodes, page.nodes));
    expect(placed.ms).toBeLessThan(50);
  });
});

describe("graph logic on a 5,000-node / 80,000-edge graph", () => {
  it("stays interactive", () => {
    const huge = syntheticGraph({ nodes: 5000, edges: 80000, seed: 3 });
    expect(time("layoutGraph 5k", () => layoutGraph(huge), 3).ms).toBeLessThan(300);
    expect(time("visibleGraph 5k/80k", () => visibleGraph(huge, DEFAULT_VIEW), 3).ms).toBeLessThan(400);
  });
});
