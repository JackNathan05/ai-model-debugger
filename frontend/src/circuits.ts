// Pure logic for circuits (ADR-008): layout of the circuit diagram, the test request, and the comparison of
// two circuits. A circuit is a candidate, an estimate from the graph, until a test reaches evidence level 2.

import { featureKey } from "./features";
import { buildInterveneParams, DEFAULT_SETTINGS } from "./lab";
import type { CircuitFeature, CircuitGroup, CircuitPathway, CircuitResult, CircuitSummary, GraphEdge, GraphNode, InterveneParams } from "./types";

export const DEFAULT_CIRCUIT_SIZE = 20;
/** One intervention job switches off at most 64 features (contracts.InterveneParams). */
export const MAX_CIRCUIT_SIZE = 64;
export const TESTED_LEVEL = 2;
/** Connections drawn in the diagram, strongest first. */
export const MAX_DRAWN_EDGES = 40;

export function sizeProblem(size: number): string | null {
  return Number.isInteger(size) && size >= 1 && size <= MAX_CIRCUIT_SIZE ? null : `Use a whole number of features from 1 to ${MAX_CIRCUIT_SIZE}.`;
}

/** "Tested circuit" only at evidence level 2 (ADR-008 decision 1), "well tested" only after the whole test on several prompts (ADR-016 decision 6). */
export function circuitStatus(level: number | null | undefined, wellTested = false): { text: string; tested: boolean } {
  if (wellTested) return { text: "Well tested on these prompts", tested: true };
  if (level == null) return { text: "Candidate circuit, not tested", tested: false };
  if (level >= TESTED_LEVEL) return { text: `Tested circuit (evidence level ${level})`, tested: true };
  return { text: `Candidate circuit, test reached evidence level ${level}`, tested: false };
}

export function percent(x: number | null | undefined): string {
  if (x == null || !Number.isFinite(x)) return "not known";
  const p = x * 100;
  return `${p > 0 && p < 10 ? p.toFixed(1) : Math.round(p)}%`;
}

/** "820×": a feature's influence next to the median feature of the graph. */
export function formatTimes(x: number): string {
  return `${x >= 10 ? Math.round(x).toLocaleString("en-US") : x.toFixed(1)}×`;
}

export function featuresById(c: CircuitResult): Map<string, CircuitFeature> {
  return new Map(c.features.map((f) => [f.id, f]));
}

/** Features to leave out for an alternative: this circuit's, and those it already left out. */
export function alternativeExclusions(c: CircuitResult): { layer: number; feature: number }[] {
  const all = [...c.excluded, ...c.features].map(({ layer, feature }) => ({ layer, feature }));
  return [...new Map(all.map((r) => [featureKey(r.layer, r.feature), r])).values()];
}

/** The test of a whole circuit: every feature switched off at its word, 10 random sets as controls. */
export function circuitTestParams(prompt: string, circuitJobId: string, c: CircuitResult): Omit<InterveneParams, "kind"> {
  const off = c.features.map((f) => ({ layer: f.layer, position: f.position, feature: f.feature, value: 0, op: "suppress" as const }));
  return { ...buildInterveneParams(prompt, off, { ...DEFAULT_SETTINGS, targetTokenId: c.target.token_id }), circuit_job_id: circuitJobId };
}

/** One prompt per line; blank lines do not count. */
export function otherPrompts(text: string): string[] {
  return text.split("\n").map((x) => x.trimEnd()).filter((x) => x.trim() !== "");
}

export function alonePromptProblem(others: string[], own: string): string | null {
  if (others.length > 10) return "Use at most 10 other prompts.";
  return new Set([own, ...others].map((x) => x.trim())).size === others.length + 1 ? null : "Each prompt must be different, and none can be the circuit's own prompt.";
}

/** Pathways inside the circuit that share no feature, strongest first, with the group of similar features at each step. */
export function routes(c: CircuitResult): { nodes: string[]; share: number; groups: string[][] }[] {
  const used = new Set<string>();
  const groupOf = new Map(c.groups.flatMap((g) => g.members.map((m) => [m, g.members] as const)));
  return [...c.pathways].filter((p) => p.in_circuit && p.n_features > 0).sort((a, b) => b.share - a.share).flatMap((p) => {
    const features = p.nodes.filter((n) => n.startsWith("f:"));
    const members = features.flatMap((n) => groupOf.get(n) ?? [n]);
    if (members.some((m) => used.has(m))) return [];
    members.forEach((m) => used.add(m));
    return [{ nodes: p.nodes, share: p.share, groups: features.map((n) => groupOf.get(n) ?? [n]) }];
  });
}

// ---- diagram -------------------------------------------------------------------

export interface CircuitBox {
  id: string;
  kind: "word" | "group" | "output";
  x: number;
  y: number;
  /** For groups. */
  group?: CircuitGroup;
  position?: number;
}

export interface CircuitLine {
  source: string;
  target: string;
  /** Sum of the members' edge weights. */
  weight: number;
}

export interface CircuitDiagram {
  boxes: CircuitBox[];
  lines: CircuitLine[];
  /** All connections between boxes; only the strongest are drawn. */
  nLines: number;
  width: number;
  height: number;
}

export const BOX = { width: 132, height: 34, gapX: 16, gapY: 22 };

/** Words at the bottom, the output at the top, one box per group; higher boxes are in later layers. */
export function circuitDiagram(c: CircuitResult): CircuitDiagram {
  const byId = featuresById(c);
  const boxOf = new Map<string, string>();
  const groupId = (g: CircuitGroup) => `g:${g.members[0]}`;
  for (const g of c.groups) for (const m of g.members) boxOf.set(m, groupId(g));
  const box = (node: string) => boxOf.get(node) ?? node;

  const sums = new Map<string, CircuitLine>();
  for (const e of c.edges) {
    const line = { source: box(e.source), target: box(e.target), weight: e.weight };
    if (line.source === line.target) continue; // inside one box: listed when it is opened
    const key = `${line.source}>${line.target}`;
    const old = sums.get(key);
    if (old) old.weight += e.weight;
    else sums.set(key, line);
  }
  const all = [...sums.values()].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  const lines = all.slice(0, MAX_DRAWN_EDGES);

  // Columns: the words that have a circuit feature or a drawn connection.
  const words = new Set(c.groups.map((g) => g.position));
  for (const l of lines) if (l.source.startsWith("t:P")) words.add(Number(l.source.slice(3)));
  const columns = [...words].sort((a, b) => a - b);
  const layerOf = (g: CircuitGroup) => Math.max(...g.members.map((m) => byId.get(m)?.layer ?? 0));
  const layers = [...new Set(c.groups.map(layerOf))].sort((a, b) => a - b);

  // Boxes of one word and layer sit side by side, so a column is as wide as its fullest layer.
  const cell = (g: CircuitGroup) => `${g.position}:${layerOf(g)}`;
  const inCell = new Map<string, CircuitGroup[]>();
  for (const g of c.groups) inCell.set(cell(g), [...(inCell.get(cell(g)) ?? []), g]);
  const step = BOX.width + BOX.gapX;
  const left = new Map<number, { x: number; n: number }>();
  let x = 0;
  for (const p of columns) {
    const n = Math.max(1, ...[...inCell.values()].filter((gs) => gs[0]!.position === p).map((gs) => gs.length));
    left.set(p, { x, n });
    x += n * step;
  }
  const width = Math.max(step, x) - BOX.gapX;
  const rowY = (row: number) => (layers.length + 1 - row) * (BOX.height + BOX.gapY);
  const boxes: CircuitBox[] = columns.map((p) => {
    const col = left.get(p)!;
    return { id: `t:P${p}`, kind: "word", position: p, x: col.x + ((col.n - 1) * step) / 2, y: rowY(0) };
  });
  for (const gs of inCell.values()) {
    const col = left.get(gs[0]!.position)!;
    gs.forEach((g, i) => boxes.push({
      id: groupId(g), kind: "group", group: g, position: g.position,
      x: col.x + ((col.n - gs.length) / 2 + i) * step, y: rowY(1 + layers.indexOf(layerOf(g))),
    }));
  }
  // The prediction is made at the last word, where most features of a circuit sit.
  const last = left.get(columns[columns.length - 1] ?? 0) ?? { x: 0, n: 1 };
  boxes.push({ id: `l:${c.target.token_id}`, kind: "output", x: last.x + ((last.n - 1) * step) / 2, y: 0 });
  return { boxes, lines, nLines: all.length, width, height: rowY(0) + BOX.height };
}

// ---- showing a circuit in the attribution graph ----------------------------------

/** What the graph view must add (parts of a circuit can be missing from the pruned graph) and highlight. */
export interface GraphHighlight {
  jobId: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/** The whole circuit, or only some of its nodes with their connections inside the circuit. */
export function highlightFor(c: CircuitResult, only?: readonly string[]): GraphHighlight {
  const wanted = only ? new Set(only) : null;
  const edges = wanted ? c.edges.filter((e) => wanted.has(e.source) || wanted.has(e.target)) : c.edges;
  const ids = new Set([...edges.flatMap((e) => [e.source, e.target]), ...(only ?? c.features.map((f) => f.id))]);
  return {
    jobId: c.graph_job_id,
    edges,
    nodes: c.features.filter((f) => ids.has(f.id)).map((f) => ({ id: f.id, kind: "feature", layer: f.layer, position: f.position, feature: f.feature, activation: f.activation })),
  };
}

/** One pathway, whether or not it runs through the circuit. */
export function pathwayHighlight(c: CircuitResult, p: Pick<CircuitPathway, "nodes" | "weights">): GraphHighlight {
  const byId = featuresById(c);
  return {
    jobId: c.graph_job_id,
    edges: p.weights.map((weight, i) => ({ source: p.nodes[i]!, target: p.nodes[i + 1]!, weight })),
    nodes: p.nodes.map((id) => parseNode(id, byId.get(id)?.activation)).filter((n): n is GraphNode => n !== null),
  };
}

function parseNode(id: string, activation?: number): GraphNode | null {
  const m = id.match(/^f:L(\d+):P(\d+):(\d+)$/);
  return m ? { id, kind: "feature", layer: Number(m[1]), position: Number(m[2]), feature: Number(m[3]), activation: activation ?? null } : null;
}

// ---- comparison (ADR-008 decision 8) ----------------------------------------------

export interface ComparedFeature {
  layer: number;
  feature: number;
  /** Largest importance in each circuit; null where it is not part of it. */
  a: number | null;
  b: number | null;
}

/** Match two circuits by layer and feature number. Word positions are not compared: prompts differ. */
export function compareCircuits(a: CircuitResult, b: CircuitResult): { both: ComparedFeature[]; onlyA: ComparedFeature[]; onlyB: ComparedFeature[] } {
  const rows = new Map<string, ComparedFeature>();
  const add = (c: CircuitResult, side: "a" | "b") => {
    for (const f of c.features) {
      const key = featureKey(f.layer, f.feature);
      const row = rows.get(key) ?? { layer: f.layer, feature: f.feature, a: null, b: null };
      row[side] = Math.max(row[side] ?? 0, f.importance);
      rows.set(key, row);
    }
  };
  add(a, "a");
  add(b, "b");
  const list = [...rows.values()].sort((p, q) => p.layer - q.layer || p.feature - q.feature);
  return {
    both: list.filter((r) => r.a !== null && r.b !== null),
    onlyA: list.filter((r) => r.b === null),
    onlyB: list.filter((r) => r.a === null),
  };
}

/** e.g. '" Paris" · The capital of France is · 20 features' */
export function circuitName(c: CircuitSummary, withPrompt = false): string {
  const parts = [JSON.stringify(c.target.token), ...(withPrompt ? [c.prompt] : []), `${c.n_features} features`, `carries ${percent(c.share_carried)}`];
  if (c.is_alternative) parts.push("alternative");
  if (c.exclude_broad) parts.push("no broad features");
  if (c.evidence_level != null) parts.push(`tested: level ${c.evidence_level}`);
  return parts.join(" · ");
}
