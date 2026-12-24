// Pure logic for the attribution graph view (PRD Phase 1.3). No React or Cytoscape here, so it can
// be unit-tested. Edges point from the upstream node (source) to the downstream node (target); their
// weight is circuit-tracer's estimated direct attribution, not a validated causal effect.

import { sortNewestFirst } from "./logic";
import type { AttributeResult, GraphEdge, GraphNode, JobInfo, TokenProb } from "./types";

export function latestAttributeJob(jobs: readonly JobInfo[]): JobInfo | undefined {
  return attributeJobs(jobs)[0];
}

/** How much of the model a graph explains (circuit-tracer's scores), or null for graphs saved before 2026-12-24. */
export function graphScores(pruning: Record<string, unknown>): { replacement: number; completeness: number } | null {
  const { replacement_score: r, completeness_score: c } = pruning;
  return typeof r === "number" && typeof c === "number" ? { replacement: r, completeness: c } : null;
}

/** An experiment's succeeded attribute jobs (its saved graphs), newest first. */
export function attributeJobs(jobs: readonly JobInfo[]): JobInfo[] {
  return sortNewestFirst(jobs.filter((j) => j.job_type === "attribute" && j.status === "succeeded"));
}

// ---- Saved graphs and output-token targets (GET /api/experiments/{id}/graphs) --------------------

/** One saved graph of an experiment, as listed by the API. Fields are null until its result is loaded. */
export interface GraphSummary {
  job_id: string;
  created_at: string;
  finished_at: string | null;
  targets: TokenProb[] | null;
  /** "auto" = the model's most likely next tokens; "chosen" = output tokens the user picked. */
  target_mode: "auto" | "chosen" | null;
  n_nodes: number | null;
  n_edges: number | null;
  /** Whether hidden connections were saved with the graph (graphs built before this have none). */
  has_reserve: boolean | null;
}

/** GET /api/jobs/{id}/graph/neighbours: a page of a node's connections that are not in the shown graph. */
export interface GraphNeighbours {
  job_id: string;
  node: string;
  direction: "in" | "out";
  total: number;
  offset: number;
  limit: number;
  edges: GraphEdge[];
  nodes: GraphNode[];
}

/** A probability as a short percentage; tiny ones (chosen targets can be unlikely) stay visible. */
export function formatProb(p: number): string {
  if (p > 0 && p < 0.001) return "<0.1%";
  if (p < 0.01) return `${(p * 100).toFixed(1)}%`;
  return `${Math.round(p * 100)}%`;
}

/** Plain text for what a graph explains, e.g. 'chosen: " Austin"'. */
export function describeTargets(targets: readonly TokenProb[] | null, mode: GraphSummary["target_mode"]): string {
  if (!targets) return mode === "chosen" ? "chosen tokens" : "not loaded yet";
  const list = targets.map((t) => JSON.stringify(t.token)).join(", ");
  return mode === "chosen" ? `chosen: ${list}` : `most likely: ${list}`;
}

/** A target the user picked: from the top predictions (with its id) or typed (string only). */
export interface TargetChoice {
  token: string;
  token_id: number | null;
}

/** Split chosen targets into the API's target_token_ids (picked) and target_tokens (typed). */
export function targetParams(choices: readonly TargetChoice[]): { ids: number[]; tokens: string[] } {
  const ids: number[] = [];
  const tokens: string[] = [];
  for (const c of choices) {
    if (c.token_id != null) {
      if (!ids.includes(c.token_id)) ids.push(c.token_id);
    } else if (!tokens.includes(c.token)) tokens.push(c.token);
  }
  return { ids, tokens };
}

/**
 * Check a typed output token before sending it. The worker makes the final check against the model's
 * tokenizer (a word must be exactly one token); this catches the obvious mistakes early.
 */
export function typedTargetProblem(raw: string): string | null {
  if (raw.length === 0) return "Type a token first.";
  if (raw.trim().length === 0) return "A token made only of spaces is unlikely to be what you mean.";
  if (/\S\s+\S/.test(raw)) return "That looks like more than one word. A graph explains one next token; type its first token.";
  return null;
}

export function edgeKey(e: Pick<GraphEdge, "source" | "target">): string {
  return `${e.source}->${e.target}`;
}

export function maxAbsWeight(edges: readonly GraphEdge[]): number {
  let m = 0;
  for (const e of edges) m = Math.max(m, Math.abs(e.weight));
  return m;
}

/** Layers spanned by feature and error nodes. */
export function graphLayers(nodes: readonly GraphNode[]): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (const n of nodes) {
    if ((n.kind === "feature" || n.kind === "error") && n.layer != null) {
      min = Math.min(min, n.layer);
      max = Math.max(max, n.layer);
    }
  }
  return Number.isFinite(min) ? { min, max } : { min: 0, max: 0 };
}

/** Short name for a node, as used in lists and the details panel. */
export function nodeName(n: GraphNode, tokens: readonly string[]): string {
  switch (n.kind) {
    case "feature":
      return `L${n.layer}:${n.feature}`;
    case "error":
      return `Error L${n.layer}`;
    case "token":
      return `Token ${JSON.stringify(n.label ?? tokens[n.position ?? 0] ?? "")}`;
    case "logit":
      return `Output ${JSON.stringify(n.label ?? "")}`;
  }
}

export interface Point {
  x: number;
  y: number;
}

export const LAYOUT = { rowHeight: 44, minColumnWidth: 130, nodeSpacing: 16, logitSpacing: 70 };

/**
 * Fixed layout: x follows the token position, y the layer (tokens at the bottom, outputs at the top).
 * Nodes sharing a layer and position are spread side by side within their column.
 */
function layoutRow(max: number) {
  return (n: GraphNode): number => {
    if (n.kind === "token") return -1;
    if (n.kind === "logit") return max + 1;
    return n.layer ?? 0;
  };
}

function layoutCells(nodes: readonly GraphNode[], row: (n: GraphNode) => number): Map<string, GraphNode[]> {
  const cells = new Map<string, GraphNode[]>();
  for (const n of nodes) {
    if (n.kind === "logit") continue;
    const k = `${row(n)}:${n.position ?? 0}`;
    const list = cells.get(k);
    if (list) list.push(n);
    else cells.set(k, [n]);
  }
  return cells;
}

function columnWidth(cells: Map<string, GraphNode[]>): number {
  let widest = 1;
  for (const list of cells.values()) widest = Math.max(widest, list.length);
  return Math.max(LAYOUT.minColumnWidth, widest * LAYOUT.nodeSpacing + 24);
}

export function layoutGraph(result: AttributeResult): Map<string, Point> {
  const { max } = graphLayers(result.nodes);
  const row = layoutRow(max);
  const cells = layoutCells(result.nodes, row);
  const col = columnWidth(cells);

  const pos = new Map<string, Point>();
  for (const list of cells.values()) {
    // Errors after features, then features by activation, so the layout is stable between renders.
    list.sort((a, b) => (a.kind === b.kind ? (b.activation ?? 0) - (a.activation ?? 0) : a.kind === "error" ? 1 : -1));
    list.forEach((n, i) => {
      pos.set(n.id, {
        x: (n.position ?? 0) * col + (i - (list.length - 1) / 2) * LAYOUT.nodeSpacing,
        y: -(row(n) + 1) * LAYOUT.rowHeight,
      });
    });
  }
  const logits = result.nodes.filter((n) => n.kind === "logit");
  const last = Math.max(0, result.input_tokens.length - 1);
  logits.forEach((n, i) => {
    pos.set(n.id, {
      x: last * col + (i - (logits.length - 1) / 2) * LAYOUT.logitSpacing,
      y: -(max + 2) * LAYOUT.rowHeight,
    });
  });
  return pos;
}

export interface GraphView {
  /** Minimum |weight| as a fraction (0 to 1) of the strongest edge. */
  minWeight: number;
  layers: [number, number] | null;
  showErrors: boolean;
  /** Hide feature and error nodes left with no visible edge. */
  hideIsolated: boolean;
  /** Nodes the user hid. */
  hidden: ReadonlySet<string>;
  /** Edges shown regardless of the weight threshold (from expanding a node). */
  revealed: ReadonlySet<string>;
  /** When set, only these nodes are shown (isolate a circuit). */
  focus: ReadonlySet<string> | null;
}

export const DEFAULT_VIEW: GraphView = {
  minWeight: 0.05,
  layers: null,
  showErrors: true,
  hideIsolated: true,
  hidden: new Set(),
  revealed: new Set(),
  focus: null,
};

export interface Visible {
  nodes: Set<string>;
  edges: Set<string>;
}

/** Which nodes and edges to draw for a view. Token and output nodes always stay (unless isolated away). */
export function visibleGraph(result: AttributeResult, view: GraphView, maxWeight?: number): Visible {
  // maxWeight: the strongest edge of the graph as built, so loading weaker hidden edges keeps the scale.
  const maxW = maxWeight ?? maxAbsWeight(result.edges);
  const threshold = view.minWeight * maxW;
  const candidate = new Set<string>();
  for (const n of result.nodes) {
    if (view.hidden.has(n.id)) continue;
    if (view.focus && !view.focus.has(n.id)) continue;
    if (n.kind === "feature" || n.kind === "error") {
      if (n.kind === "error" && !view.showErrors) continue;
      if (view.layers && n.layer != null && (n.layer < view.layers[0] || n.layer > view.layers[1])) continue;
    }
    candidate.add(n.id);
  }
  const edges = new Set<string>();
  const touched = new Set<string>();
  for (const e of result.edges) {
    if (!candidate.has(e.source) || !candidate.has(e.target)) continue;
    const key = edgeKey(e);
    if (Math.abs(e.weight) < threshold && !view.revealed.has(key)) continue;
    edges.add(key);
    touched.add(e.source);
    touched.add(e.target);
  }
  const kinds = new Map(result.nodes.map((n) => [n.id, n.kind] as const));
  const nodes = new Set<string>();
  for (const id of candidate) {
    const kind = kinds.get(id);
    const always = kind === "token" || kind === "logit";
    if (always || !view.hideIsolated || touched.has(id)) nodes.add(id);
  }
  return { nodes, edges };
}

/**
 * Positions for nodes loaded later from the full graph, without moving anything already drawn: each
 * goes in its layer and token cell of the original layout, beside the nodes already there (alternately
 * right and left).
 */
export function placeNewNodes(base: AttributeResult, existing: readonly GraphNode[], added: readonly GraphNode[]): Map<string, Point> {
  const { max } = graphLayers(base.nodes);
  const row = layoutRow(max);
  const col = columnWidth(layoutCells(base.nodes, row));
  const counts = new Map<string, number>();
  for (const n of existing) {
    const k = `${row(n)}:${n.position ?? 0}`;
    counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  const placed = new Map<string, number>();
  const pos = new Map<string, Point>();
  for (const n of added) {
    const r = row(n);
    const k = `${r}:${n.position ?? 0}`;
    const c = counts.get(k) ?? 0;
    const j = placed.get(k) ?? 0;
    placed.set(k, j + 1);
    const side = j % 2 === 0 ? 1 : -1;
    const offset = c === 0 && j === 0 ? 0 : ((c - 1) / 2 + 1 + Math.floor(j / 2)) * LAYOUT.nodeSpacing * side;
    pos.set(n.id, { x: (n.position ?? 0) * col + offset, y: -(r + 1) * LAYOUT.rowHeight });
  }
  return pos;
}

/** Hidden nodes and edges loaded from the full graph, merged into the graph as built (no repeats). */
export interface GraphExtra {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export const NO_EXTRA: GraphExtra = { nodes: [], edges: [] };

export function mergeGraph(base: AttributeResult, extra: GraphExtra): AttributeResult {
  if (extra.nodes.length === 0 && extra.edges.length === 0) return base;
  return { ...base, nodes: [...base.nodes, ...extra.nodes], edges: [...base.edges, ...extra.edges] };
}

/** Add a page of neighbours to the extra set, skipping nodes and edges already present. */
export function addNeighbours(graph: AttributeResult, extra: GraphExtra, page: Pick<GraphNeighbours, "nodes" | "edges">): GraphExtra {
  const haveNodes = new Set(graph.nodes.map((n) => n.id));
  const haveEdges = new Set(graph.edges.map(edgeKey));
  const nodes = page.nodes.filter((n) => !haveNodes.has(n.id) && haveNodes.add(n.id));
  const edges = page.edges.filter((e) => haveNodes.has(e.source) && haveNodes.has(e.target) && !haveEdges.has(edgeKey(e)) && haveEdges.add(edgeKey(e)));
  if (nodes.length === 0 && edges.length === 0) return extra;
  return { nodes: [...extra.nodes, ...nodes], edges: [...extra.edges, ...edges] };
}

/** A node's incoming (upstream) and outgoing (downstream) edges, strongest first. */
export function nodeEdges(edges: readonly GraphEdge[], id: string): { incoming: GraphEdge[]; outgoing: GraphEdge[] } {
  const byStrength = (a: GraphEdge, b: GraphEdge) => Math.abs(b.weight) - Math.abs(a.weight);
  return {
    incoming: edges.filter((e) => e.target === id).sort(byStrength),
    outgoing: edges.filter((e) => e.source === id).sort(byStrength),
  };
}

/** Keys of a node's direct upstream ("up") or downstream ("down") edges, to reveal on expansion. */
export function expandEdges(edges: readonly GraphEdge[], id: string, direction: "up" | "down"): string[] {
  return edges.filter((e) => (direction === "up" ? e.target === id : e.source === id)).map(edgeKey);
}

/** A node with its direct upstream and downstream neighbours: the circuit around it. */
export function neighbourhood(edges: readonly GraphEdge[], id: string): Set<string> {
  const out = new Set<string>([id]);
  for (const e of edges) {
    if (e.source === id) out.add(e.target);
    if (e.target === id) out.add(e.source);
  }
  return out;
}

function reachable(edges: readonly GraphEdge[], start: string, forward: boolean): Set<string> {
  const next = new Map<string, string[]>();
  for (const e of edges) {
    const [a, b] = forward ? [e.source, e.target] : [e.target, e.source];
    const list = next.get(a);
    if (list) list.push(b);
    else next.set(a, [b]);
  }
  const seen = new Set<string>([start]);
  const stack = [start];
  while (stack.length) {
    const cur = stack.pop()!;
    for (const b of next.get(cur) ?? []) {
      if (!seen.has(b)) {
        seen.add(b);
        stack.push(b);
      }
    }
  }
  return seen;
}

/**
 * Nodes and edges on any directed path between two nodes, in either direction (the upstream one
 * first). Empty if no path exists through the given edges.
 */
export function pathBetween(edges: readonly GraphEdge[], a: string, b: string): Visible {
  for (const [from, to] of [[a, b], [b, a]] as const) {
    const down = reachable(edges, from, true);
    if (!down.has(to)) continue;
    const up = reachable(edges, to, false);
    const nodes = new Set([...down].filter((n) => up.has(n)));
    const onPath = new Set<string>();
    for (const e of edges) if (nodes.has(e.source) && nodes.has(e.target)) onPath.add(edgeKey(e));
    return { nodes, edges: onPath };
  }
  return { nodes: new Set(), edges: new Set() };
}

/** Everything needed to understand an exported graph without the app (PRD 1.3: export and save). */
export function exportGraph(result: AttributeResult, job: JobInfo, prompt: string): Record<string, unknown> {
  const r = job.repro;
  return {
    format: "aimd.attribution_graph",
    format_version: 1,
    exported_at: new Date().toISOString(),
    experiment_id: job.experiment_id,
    job_id: job.job_id,
    prompt,
    model: r ? { id: r.model_id, revision: r.model_revision } : null,
    transcoder_set: r ? { id: r.transcoder_set_id, revision: r.transcoder_revision } : null,
    edge_weight: "estimated direct attribution (not a validated causal effect)",
    node_id_format: "f:L<layer>:P<position>:<feature> | e:L<layer>:P<position> | t:P<position> | l:<vocab id>",
    repro: r ?? null,
    graph: result,
  };
}
