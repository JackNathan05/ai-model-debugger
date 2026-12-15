// Mock-backend support for attribution graphs (used by mock.ts): chosen output tokens, the reserve of
// hidden connections behind GET /api/jobs/{id}/graph/neighbours, the saved-graph list, and large
// synthetic graphs for a prompt containing "#big" (1,500 nodes / 25,000 edges) or "#big=<nodes>".

import type { GraphNeighbours, GraphSummary } from "./graph";
import { edgeKey } from "./graph";
import { syntheticGraph } from "./graphSynth";
import type { AttributeParams, AttributeResult, GraphEdge, GraphNode, JobInfo } from "./types";

type MockError = { code: "invalid_request"; message: string; hint: string | null };

const reserves = new WeakMap<AttributeResult, { nodes: GraphNode[]; edges: GraphEdge[] }>();

/** A large synthetic graph if the prompt asks for one ("#big" or "#big=3000"), else null. */
export function bigGraphFor(prompt: string, inputTokens: string[]): AttributeResult | null {
  const m = prompt.match(/#big(?:=(\d+))?/);
  if (!m) return null;
  const nodes = Math.min(20000, Math.max(50, Number(m[1] ?? 1500)));
  const g = syntheticGraph({ nodes, edges: Math.round(nodes * 16.7), tokens: Math.max(2, inputTokens.length) });
  g.input_tokens = [...inputTokens];
  for (const n of g.nodes) if (n.kind === "token") n.label = inputTokens[n.position ?? 0] ?? n.label;
  return g;
}

/**
 * Replace the graph's output tokens with the chosen ones (same rules as the worker: ids, or typed
 * tokens of one word each). Returns an error for a typed token that is more than one word.
 */
export function applyTargets(
  result: AttributeResult,
  params: AttributeParams,
  tokenId: (tok: string) => number,
): { result: AttributeResult } | { error: MockError } {
  const picked = params.target_token_ids ?? [];
  const typed = params.target_tokens ?? [];
  if (picked.length === 0 && typed.length === 0) {
    result.pruning = { ...result.pruning, target_mode: "auto" };
    return { result };
  }
  const known = new Map(result.logit_targets.map((t) => [t.token_id, t.token]));
  const chosen: { token: string; id: number }[] = [];
  for (const id of picked) chosen.push({ token: known.get(id) ?? `<${id}>`, id });
  for (const tok of typed) {
    if (!tok || tok.trim().split(/\s+/).length !== 1) {
      return {
        error: {
          code: "invalid_request",
          message: `${JSON.stringify(tok)} is not a single token for this model. A graph explains one next token at a time.`,
          hint: "Pick one of the model's top predictions, or type a single token. Most words need a leading space, for example ' Austin'.",
        },
      };
    }
    chosen.push({ token: tok, id: tokenId(tok) });
  }
  const uniq = chosen.filter((c, i) => chosen.findIndex((d) => d.id === c.id) === i);
  const oldLogits = result.nodes.filter((n) => n.kind === "logit");
  const last = result.input_tokens.length - 1;
  const logits: GraphNode[] = uniq.map((c) => ({ id: `l:${c.id}`, kind: "logit", position: last, label: c.token }));
  // Re-point the edges of the old outputs at the new ones, round robin.
  const remap = new Map(oldLogits.map((n, i) => [n.id, logits[i % logits.length]!.id]));
  const seen = new Set<string>();
  const edges: GraphEdge[] = [];
  for (const e of result.edges) {
    const target = remap.get(e.target) ?? e.target;
    const ne = { ...e, target };
    if (seen.has(edgeKey(ne))) continue;
    seen.add(edgeKey(ne));
    edges.push(ne);
  }
  const probOf = new Map(result.logit_targets.map((t) => [t.token_id, t.prob]));
  return {
    result: {
      ...result,
      nodes: [...result.nodes.filter((n) => n.kind !== "logit"), ...logits],
      edges,
      logit_targets: uniq.map((c) => ({ token: c.token, token_id: c.id, prob: probOf.get(c.id) ?? 0.004 })),
      pruning: { ...result.pruning, target_mode: "chosen" },
    },
  };
}

/** Make up hidden connections for a graph, as the worker's reserve: weaker edges and a few new features. */
export function attachReserve(result: AttributeResult): AttributeResult {
  let seed = result.edges.length * 7919 + result.nodes.length;
  const rand = () => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return (seed % 10000) / 10000;
  };
  const feats = result.nodes.filter((n) => n.kind === "feature");
  const maxW = result.edges.reduce((m, e) => Math.max(m, Math.abs(e.weight)), 0) || 1;
  const have = new Set(result.edges.map(edgeKey));
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  const add = (e: GraphEdge) => {
    if (e.source === e.target || have.has(edgeKey(e))) return;
    have.add(edgeKey(e));
    edges.push(e);
  };
  const nNew = Math.min(400, Math.max(8, Math.round(feats.length * 0.6)));
  for (let i = 0; i < nNew && feats.length; i++) {
    const near = feats[Math.floor(rand() * feats.length)]!;
    const layer = Math.max(0, (near.layer ?? 0) - 1 - Math.floor(rand() * 2));
    const node: GraphNode = { id: `f:L${layer}:P${near.position}:${90000 + i}`, kind: "feature", layer, position: near.position, feature: 90000 + i, activation: Number((rand() * 3).toFixed(3)) };
    nodes.push(node);
    add({ source: node.id, target: near.id, weight: Number(((rand() - 0.3) * maxW * 0.08).toFixed(5)) });
    add({ source: `t:P${near.position ?? 0}`, target: node.id, weight: Number((rand() * maxW * 0.05).toFixed(5)) });
  }
  // Weak edges between nodes already shown.
  for (let i = 0; i < feats.length * 3; i++) {
    const a = feats[Math.floor(rand() * feats.length)]!;
    const b = feats[Math.floor(rand() * feats.length)]!;
    if ((a.layer ?? 0) < (b.layer ?? 0)) add({ source: a.id, target: b.id, weight: Number(((rand() - 0.4) * maxW * 0.04).toFixed(5)) });
  }
  reserves.set(result, { nodes, edges });
  result.pruning = { ...result.pruning, reserve_rule: "mock: made-up weaker connections", n_reserve_edges: edges.length, n_reserve_nodes: nodes.length };
  return result;
}

/** GET /api/jobs/{id}/graph/neighbours for the mock. null = the graph has no reserve (built "before"). */
export function mockNeighbours(
  jobId: string,
  result: AttributeResult,
  node: string,
  direction: "in" | "out",
  limit: number,
  offset: number,
): GraphNeighbours | null {
  const r = reserves.get(result);
  if (!r) return null;
  const byId = new Map([...result.nodes, ...r.nodes].map((n) => [n.id, n]));
  const all = r.edges
    .filter((e) => (direction === "in" ? e.target === node : e.source === node))
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  const page = all.slice(offset, offset + limit);
  const other = [...new Set(page.map((e) => (direction === "in" ? e.source : e.target)))];
  return {
    job_id: jobId,
    node,
    direction,
    total: all.length,
    offset,
    limit,
    edges: page,
    nodes: other.map((id) => byId.get(id)).filter((n): n is GraphNode => !!n),
  };
}

export function mockGraphSummary(info: JobInfo, result: AttributeResult | null): GraphSummary {
  const mode = result?.pruning.target_mode;
  return {
    job_id: info.job_id,
    created_at: info.created_at,
    finished_at: info.finished_at ?? null,
    targets: result ? result.logit_targets : null,
    target_mode: mode === "chosen" || mode === "auto" ? mode : result ? "auto" : null,
    n_nodes: result ? result.nodes.length : null,
    n_edges: result ? result.edges.length : null,
    has_reserve: result ? reserves.has(result) : null,
  };
}
