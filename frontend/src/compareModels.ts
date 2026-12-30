import type { ComparedPrompt, ModelComparison } from "./types";

/** Every prompt, those that are compared further first. */
export function promptKinds(c: Pick<ModelComparison, "facts" | "answers">): { prompt: string; kind: string; compared: boolean }[] {
  const kinds = Object.entries(c.facts).flatMap(([kind, ps]) => ps.map((prompt) => ({ prompt, kind, compared: true })));
  const seen = new Set(kinds.map((k) => k.prompt));
  const all = Object.keys(Object.values(c.answers)[0] ?? {});
  return [...kinds, ...all.filter((p) => !seen.has(p)).map((prompt) => ({ prompt, kind: "not compared", compared: false }))];
}

/** Depth as a share of the model's layers, so that models of different depth can be read side by side. */
export function circuitFacts(r: Pick<ComparedPrompt, "features" | "carried">, nLayers: number | null): string {
  if (r.features.length === 0) return "no circuit found";
  const depth = r.features.map(([layer]) => layer).sort((a, b) => a - b);
  const mid = depth[Math.floor(depth.length / 2)]!;
  return `${r.features.length} features, middle at ${nLayers && nLayers > 1 ? `${Math.round((100 * mid) / (nLayers - 1))}% of the depth` : `layer ${mid}`}, carries ${Math.round(100 * r.carried)}% of what the graph explains`;
}

export const matchRows = (c: Pick<ModelComparison, "matches">) =>
  Object.entries(c.matches).map(([key, m]) => ({ key, a: m.a, b: m.b, asked: m.asked, matched: m.matched, share: m.share, luck: m.matched_on_mixed_up_texts }));

/** The strongest statement first. */
export const featureRows = (c: Pick<ModelComparison, "labels">) => [...c.labels].sort((x, y) => Number(y.label.startsWith("Same")) - Number(x.label.startsWith("Same")) || x.kind.localeCompare(y.kind));
