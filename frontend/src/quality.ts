// Reading the quality numbers of feature sets (ADR-015). No score and no ranking: a larger model is harder to copy.
import type { FeatureQuality, TranscoderSetSpec } from "./types";

type Row = { key: string; name: string; means: string; show: (q: FeatureQuality) => string };

const pct = (x: number | null | undefined, digits = 0) => (x == null ? "not measured" : `${(x * 100).toFixed(digits)}%`);
const num = (x: number | null | undefined, digits: number) => (x == null ? "not measured" : x.toFixed(digits));

export const QUALITY_ROWS: Row[] = [
  { key: "miss", name: "Missed by the features", means: "The share of what an MLP writes that the features do not rebuild. 0% is a perfect copy.", show: (q) => pct(q.average.miss, 1) },
  { key: "kl", name: "Change of the next word, one MLP replaced", means: "How far the chances of the next word move when the features stand in for one MLP (KL, average over the layers). 0 is no change.", show: (q) => num(q.average.kl, 3) },
  { key: "all", name: "Change of the next word, all MLPs replaced", means: "The same with every MLP replaced at once. Mistakes add up.", show: (q) => num(q.all_replaced_kl, 2) },
  { key: "score", name: "Replacement score of graphs", means: "The share of a graph that goes through features and not through what they miss, on 10 fixed prompts.", show: (q) => pct(q.replacement_score) },
  { key: "active", name: "Active features per word", means: "In each layer. Fewer are easier to read, more copy the model better.", show: (q) => num(q.average.active, 0) },
  { key: "never", name: "Never fire", means: "The share of features that did not fire once on these texts.", show: (q) => pct(q.average.never) },
  { key: "broad", name: "Fire very broadly", means: "The share that fires on more than 1% of all words. Such features often mean several things at once.", show: (q) => pct(q.average.broad) },
  { key: "steady", name: "Fire equally often in both halves", means: "Of the features that fired 20 times or more, the share whose counts in the two halves of the texts are within a factor of 2.", show: (q) => pct(q.average.steady) },
  { key: "similar", name: "Have a near twin", means: "The share with another feature in the same layer that reads and writes nearly the same. One idea may be split over them.", show: (q) => pct(q.average.similar, 1) },
  { key: "stable", name: "Came back in a second training", means: "The share of features with a match in a training from another random start. Only known for sets trained here.", show: (q) => (q.stable_layers ? `${pct(q.stable)} (${q.stable_layers.length} layers tested)` : pct(q.stable)) },
];

/** The measured sets, the chosen model's first. */
export function measured(quality: Record<string, FeatureQuality>, sets: TranscoderSetSpec[], modelId: string | null): { set: TranscoderSetSpec; q: FeatureQuality }[] {
  return sets.flatMap((set) => (quality[set.id] ? [{ set, q: quality[set.id]! }] : []))
    .sort((a, b) => Number(b.set.model_id === modelId) - Number(a.set.model_id === modelId) || a.set.model_id.localeCompare(b.set.model_id));
}
