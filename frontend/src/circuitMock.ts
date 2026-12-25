// Circuits for the mock backend: the same definitions as src/aimd/worker/circuits.py on the mock's small graphs.
// The real engine also groups similar features by comparing connections; the mock groups none.

import type { AttributeResult, CircuitParams, CircuitResult, GraphEdge } from "./types";

export function mockCircuit(graph: AttributeResult, p: CircuitParams, isBroad: (layer: number, feature: number) => boolean): CircuitResult | string {
  const target = p.target_token_id == null
    ? [...graph.logit_targets].sort((a, b) => b.prob - a.prob)[0]!
    : graph.logit_targets.find((t) => t.token_id === p.target_token_id);
  if (!target) return "This graph does not explain that output token.";
  const out = `l:${target.token_id}`;
  const inputs = new Map<string, GraphEdge[]>();
  for (const e of graph.edges) inputs.set(e.target, [...(inputs.get(e.target) ?? []), e]);
  const shares = (id: string) => {
    const es = inputs.get(id) ?? [];
    const total = es.reduce((s, e) => s + Math.abs(e.weight), 0) || 1;
    return es.map((e) => ({ source: e.source, w: Math.abs(e.weight) / total, sign: Math.sign(e.weight), weight: e.weight }));
  };
  const layerOf = new Map(graph.nodes.map((n) => [n.id, n.kind === "logit" ? Infinity : n.kind === "token" ? -1 : (n.layer ?? 0)]));
  const downward = [...layerOf.keys()].sort((a, b) => layerOf.get(b)! - layerOf.get(a)!);

  /** Influence of every node on the output, optionally only through some features. */
  const influence = (keep: ReadonlySet<string> | null, signed = false) => {
    const inf = new Map<string, number>([[out, 1]]);
    for (const id of downward) {
      const v = inf.get(id);
      if (!v || (id !== out && keep && !keep.has(id))) continue;
      for (const s of shares(id)) inf.set(s.source, (inf.get(s.source) ?? 0) + v * s.w * (signed ? s.sign : 1));
    }
    return inf;
  };
  const trace = new Map<string, number>();
  for (const id of [...downward].reverse()) {
    trace.set(id, id.startsWith("t:") ? 1 : id.startsWith("e:") ? 0 : shares(id).reduce((s, x) => s + x.w * (trace.get(x.source) ?? 0), 0));
  }
  const inf = influence(null);
  const net = influence(null, true);
  const sum = (m: Map<string, number>, prefix: string) => [...m].reduce((s, [id, v]) => (id.startsWith(prefix) ? s + v : s), 0);
  const explained = sum(inf, "t:");
  if (explained <= 0) return "No feature in this graph connects the input words to that token, so there is no circuit to find.";

  const left = new Set((p.exclude ?? []).map((r) => `${r.layer}:${r.feature}`));
  const chosen = graph.nodes
    .filter((n) => n.kind === "feature" && !left.has(`${n.layer}:${n.feature}`) && !(p.exclude_broad && isBroad(n.layer!, n.feature!)))
    .map((n) => ({ n, importance: ((inf.get(n.id) ?? 0) * (trace.get(n.id) ?? 0)) / explained }))
    .filter((x) => x.importance > 0)
    .sort((a, b) => b.importance - a.importance)
    .slice(0, p.size ?? 20);
  if (chosen.length === 0) return "Every feature that carries influence was left out, so no circuit remains.";
  const members = new Set(chosen.map((x) => x.n.id));
  const weightTo = (id: string) => (inputs.get(out) ?? []).find((e) => e.source === id)?.weight ?? 0;

  const heap = [{ id: out, share: 1, sign: 1, nodes: [out], weights: [] as number[] }];
  const pathways: CircuitResult["pathways"] = [];
  for (let i = 0; i < 5000 && heap.length > 0 && pathways.length < 15; i++) {
    heap.sort((a, b) => b.share * (trace.get(b.id) ?? 0) - a.share * (trace.get(a.id) ?? 0));
    const top = heap.shift()!;
    if (top.id.startsWith("t:")) {
      const inner = top.nodes.slice(1, -1);
      pathways.push({ nodes: top.nodes, weights: top.weights, share: top.share / explained, sign: top.sign < 0 ? -1 : 1, n_features: inner.length, in_circuit: inner.length > 0 && inner.every((x) => members.has(x)) });
      continue;
    }
    for (const s of shares(top.id)) if (trace.get(s.source)) heap.push({ id: s.source, share: top.share * s.w, sign: top.sign * s.sign, nodes: [s.source, ...top.nodes], weights: [s.weight, ...top.weights] });
  }
  const edges = graph.edges.filter((e) => (members.has(e.target) || e.target === out) && (members.has(e.source) || e.source.startsWith("t:")));
  return {
    kind: "circuit", graph_job_id: p.graph_job_id, input_tokens: graph.input_tokens, target, size: p.size ?? 20,
    exclude_broad: !!p.exclude_broad, excluded: p.exclude ?? [],
    features: chosen.map(({ n, importance }) => ({
      id: n.id, layer: n.layer!, position: n.position!, feature: n.feature!, activation: n.activation ?? 0, importance,
      influence: inf.get(n.id)!, traceable: trace.get(n.id)!, net: net.get(n.id) ?? 0, direct: weightTo(n.id),
      times_typical: null, broad: isBroad(n.layer!, n.feature!),
    })),
    groups: chosen.map(({ n, importance }) => ({ position: n.position!, members: [n.id], importance })),
    edges, n_edges: edges.length, pathways: pathways.sort((a, b) => b.share - a.share),
    share_carried: sum(influence(members), "t:") / explained,
    share_direct: shares(out).reduce((s, x) => (x.source.startsWith("t:") ? s + x.w : s), 0) / explained,
    share_unexplained: sum(inf, "e:") / (explained + sum(inf, "e:")),
    replacement_score: (graph.pruning.replacement_score as number | undefined) ?? null,
    completeness_score: (graph.pruning.completeness_score as number | undefined) ?? null,
    n_graph_features: graph.nodes.filter((n) => n.kind === "feature").length,
    n_broad: chosen.filter(({ n }) => isBroad(n.layer!, n.feature!)).length,
    method: "mock", group_similarity: 0.5,
  };
}
