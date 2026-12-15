// Synthetic attribution graphs of any size, for performance tests and the mock backend's "#big" prompt.
// Shaped like the worker's output: tokens at the bottom, features and error nodes in layers, output
// tokens at the top, edges pointing upward (to a later layer or to an output), a few negative.

import type { AttributeResult, GraphEdge, GraphNode } from "./types";

export interface SynthOptions {
  nodes?: number;
  edges?: number;
  layers?: number;
  tokens?: number;
  logits?: number;
  seed?: number;
}

function rng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => {
    // mulberry32
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A deterministic graph with about `nodes` nodes and exactly `edges` distinct edges (if that many fit). */
export function syntheticGraph(opts: SynthOptions = {}): AttributeResult {
  const nLayers = opts.layers ?? 28;
  const nTokens = opts.tokens ?? 12;
  const nLogits = opts.logits ?? 5;
  const total = opts.nodes ?? 1500;
  const nEdges = opts.edges ?? 25000;
  const rand = rng(opts.seed ?? 7);
  const input = Array.from({ length: nTokens }, (_, i) => (i === 0 ? "<|bos|>" : ` w${i}`));
  const last = nTokens - 1;

  const tokens: GraphNode[] = input.map((label, position) => ({ id: `t:P${position}`, kind: "token", position, label }));
  const logits: GraphNode[] = Array.from({ length: nLogits }, (_, i) => ({ id: `l:${1000 + i}`, kind: "logit", position: last, label: ` out${i}` }));
  const nErr = Math.min(nLayers * Math.min(2, nTokens), Math.max(0, Math.floor((total - nTokens - nLogits) * 0.05)));
  const nFeat = Math.max(0, total - nTokens - nLogits - nErr);
  const middle: GraphNode[] = [];
  const seen = new Set<string>();
  for (let i = 0; middle.length < nFeat; i++) {
    const layer = Math.floor(rand() * nLayers);
    // Most features sit at the last token, as in real graphs.
    const position = rand() < 0.5 ? last : Math.floor(rand() * nTokens);
    const id = `f:L${layer}:P${position}:${i}`;
    if (seen.has(id)) continue;
    seen.add(id);
    middle.push({ id, kind: "feature", layer, position, feature: i, activation: Number((rand() * 20).toFixed(3)) });
  }
  for (let i = 0; i < nErr; i++) {
    // Unique (layer, position) pairs: the last token first, then the others.
    const layer = i % nLayers;
    const k = Math.floor(i / nLayers);
    const position = k === 0 ? last : (k - 1) % Math.max(1, last);
    middle.push({ id: `e:L${layer}:P${position}`, kind: "error", layer, position });
  }
  middle.sort((a, b) => (a.layer ?? 0) - (b.layer ?? 0));

  // Sources: tokens and middle nodes. Targets: middle nodes of a later layer, or logits.
  const sources = [...tokens, ...middle];
  const rank = (n: GraphNode) => (n.kind === "token" ? -1 : n.kind === "logit" ? nLayers : (n.layer ?? 0));
  const firstAbove: number[] = []; // index in `middle` of the first node with layer > L
  for (let L = -1; L <= nLayers; L++) {
    let i = 0;
    while (i < middle.length && (middle[i]!.layer ?? 0) <= L) i++;
    firstAbove[L + 1] = i;
  }
  const features = middle.filter((n) => n.kind === "feature");
  const edges: GraphEdge[] = [];
  const keys = new Set<string>();
  let tries = 0;
  while (edges.length < nEdges && tries < nEdges * 20) {
    tries++;
    const src = sources[Math.floor(rand() * sources.length)]!;
    if (src.kind === "error" && rand() < 0.5) continue;
    let tgt: GraphNode | undefined;
    const from = firstAbove[rank(src) + 1] ?? middle.length;
    if (rand() < 0.08 || from >= middle.length) {
      if (src.kind === "token" && features.length) continue;
      tgt = logits[Math.floor(rand() * logits.length)];
    } else {
      tgt = middle[from + Math.floor(rand() * (middle.length - from))];
      if (tgt?.kind === "error") continue; // error nodes have no inputs
    }
    if (!tgt) continue;
    const key = `${src.id}->${tgt.id}`;
    if (keys.has(key)) continue;
    keys.add(key);
    // Heavy-tailed weights: a few strong edges, many weak ones.
    const mag = Math.pow(rand(), 4) * 3 + 0.001;
    edges.push({ source: src.id, target: tgt.id, weight: Number((rand() < 0.2 ? -mag : mag).toFixed(5)) });
  }
  const nodes = [...tokens, ...middle, ...logits];
  return {
    kind: "attribute",
    input_tokens: input,
    logit_targets: logits.map((l, i) => ({ token: l.label ?? "", token_id: 1000 + i, prob: Number((0.5 / (i + 1)).toFixed(4)) })),
    nodes,
    edges,
    n_active_features: nFeat * 10,
    pruning: {
      method: `synthetic graph (${nodes.length} nodes, ${edges.length} edges)`,
      n_feature_nodes_kept: features.length,
      n_feature_nodes_after_prune: features.length,
      n_edges_kept: edges.length,
      n_edges_after_prune: edges.length,
      target_mode: "auto",
    },
  };
}
