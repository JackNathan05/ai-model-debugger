// Pure logic for the Feature explorer (PRD Phase 1.2). No React here, so it is unit-tested directly.
import { sortNewestFirst } from "./logic";
import type { ActiveFeature, JobInfo } from "./types";

/** One transcoder feature (layer + index), aggregated over every token position where it fired. */
export interface FeatureSummary {
  /** Stable id, same shape the attribution graph uses without the position: "L24:16259". */
  key: string;
  layer: number;
  feature: number;
  /** Largest activation over all positions. */
  maxActivation: number;
  /** Sum of activations over all positions (a "how much overall" sort key). */
  totalActivation: number;
  /** position -> activation, only positions where it was in the worker's top-k. */
  byPosition: Map<number, number>;
}

export type FeatureSort = "max" | "total" | "layer" | "positions";

export interface FeatureFilter {
  /** A feature index ("16259"), a key ("L24:16259" / "24:16259"), a layer ("L24") or description text. */
  query: string;
  minLayer: number | null;
  maxLayer: number | null;
  /** Only features active at this token position. */
  position: number | null;
}

export const EMPTY_FILTER: FeatureFilter = { query: "", minLayer: null, maxLayer: null, position: null };

export function featureKey(layer: number, feature: number): string {
  return `L${layer}:${feature}`;
}

/** Group the worker's (layer, position, feature) rows into one summary per (layer, feature). */
export function summarize(features: readonly ActiveFeature[]): FeatureSummary[] {
  const map = new Map<string, FeatureSummary>();
  for (const f of features) {
    const key = featureKey(f.layer, f.feature);
    let s = map.get(key);
    if (!s) {
      s = { key, layer: f.layer, feature: f.feature, maxActivation: -Infinity, totalActivation: 0, byPosition: new Map() };
      map.set(key, s);
    }
    s.byPosition.set(f.position, f.activation);
    s.maxActivation = Math.max(s.maxActivation, f.activation);
    s.totalActivation += f.activation;
  }
  return [...map.values()];
}

/** Parse the search box. Returns what to match, or null for "anything". */
export function parseQuery(q: string): { layer?: number; feature?: number } | null {
  const t = q.trim().toUpperCase().replace(/\s+/g, "");
  if (!t) return null;
  let m = t.match(/^L?(\d+)[:/](\d+)$/);
  if (m) return { layer: Number(m[1]), feature: Number(m[2]) };
  m = t.match(/^L(\d+)$/);
  if (m) return { layer: Number(m[1]) };
  m = t.match(/^#?(\d+)$/);
  if (m) return { feature: Number(m[1]) };
  return { feature: NaN }; // unparseable: matches nothing
}

/**
 * Filter features. A query that is not a feature index, key or layer is matched (case-insensitively)
 * against `descriptions` (feature key -> description text), so "year" finds a feature labelled
 * "decade digit in years". Features without a description never match a text query.
 */
export function filterFeatures(
  items: readonly FeatureSummary[],
  f: FeatureFilter,
  descriptions?: ReadonlyMap<string, string>,
): FeatureSummary[] {
  const q = parseQuery(f.query);
  const text = q && Number.isNaN(q.feature) ? f.query.trim().toLowerCase() : null;
  return items.filter((s) => {
    if (f.minLayer !== null && s.layer < f.minLayer) return false;
    if (f.maxLayer !== null && s.layer > f.maxLayer) return false;
    if (f.position !== null && !s.byPosition.has(f.position)) return false;
    if (text !== null) return descriptions?.get(s.key)?.toLowerCase().includes(text) ?? false;
    if (q) {
      if (q.layer !== undefined && s.layer !== q.layer) return false;
      if (q.feature !== undefined && s.feature !== q.feature) return false;
    }
    return true;
  });
}

/** Sort a copy. Ties break by layer then feature index, so the order is stable and reproducible. */
export function sortFeatures(items: readonly FeatureSummary[], by: FeatureSort, position: number | null = null): FeatureSummary[] {
  const value = (s: FeatureSummary): number => {
    switch (by) {
      case "max":
        // With a position selected, "strength" means strength at that token.
        return position !== null ? (s.byPosition.get(position) ?? -Infinity) : s.maxActivation;
      case "total":
        return s.totalActivation;
      case "positions":
        return s.byPosition.size;
      case "layer":
        return -s.layer;
    }
  };
  return [...items].sort((a, b) => value(b) - value(a) || a.layer - b.layer || a.feature - b.feature);
}

/** Activation of one feature at every token position (0 where it was not in the top-k). */
export function tokenPattern(s: FeatureSummary, nTokens: number): number[] {
  return Array.from({ length: nTokens }, (_, i) => s.byPosition.get(i) ?? 0);
}

/** 0..1 shading for token chips; relative to this feature's own maximum. */
export function shade(value: number, max: number): number {
  if (!(max > 0) || !(value > 0)) return 0;
  return Math.min(1, value / max);
}

export function layerRange(items: readonly FeatureSummary[]): [number, number] | null {
  if (items.length === 0) return null;
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of items) {
    lo = Math.min(lo, s.layer);
    hi = Math.max(hi, s.layer);
  }
  return [lo, hi];
}

/** How many features are active per layer (for the small layer histogram). */
export function countByLayer(items: readonly FeatureSummary[]): Map<number, number> {
  const m = new Map<number, number>();
  for (const s of items) m.set(s.layer, (m.get(s.layer) ?? 0) + 1);
  return m;
}

export function latestFeaturesJob(jobs: readonly JobInfo[]): JobInfo | undefined {
  return sortNewestFirst(jobs.filter((j) => j.job_type === "extract_features" && j.status === "succeeded"))[0];
}

/**
 * Public feature dashboards, where one exists for the transcoder set. Only Gemma Scope has
 * Neuronpedia pages; other sets return null and the UI says no description is available.
 */
export function neuronpediaUrl(transcoderSetId: string, layer: number, feature: number): string | null {
  if (transcoderSetId === "gemma-scope-plt-16k") {
    return `https://www.neuronpedia.org/gemma-2-2b/${layer}-gemmascope-transcoder-16k/${feature}`;
  }
  return null;
}
