import type { WatchAlarm, WatchDetail, WatchMark } from "./types";

export const featureKey = (a: { layer: number; feature: number }) => `${a.layer}/${a.feature}`;

/** The mark that counts now: the last one, unless it was taken back. */
export function markOf(w: Pick<WatchDetail, "marks">, a: { layer: number; feature: number }): WatchMark | null {
  const last = w.marks[featureKey(a)]?.at(-1);
  return last?.mark ? last : null;
}

export function changeText(a: Pick<WatchAlarm, "before" | "after" | "size">): string {
  if (a.before === 0) return "New: it did not fire before";
  if (a.after === 0) return "Gone: it does not fire any more";
  // `size` is the average change on each prompt compared with itself.
  return `${a.after >= a.before ? "Stronger" : "Weaker"} by ${Math.round((a.size ?? 0) * 100)}%`;
}

/** One sentence that says what may be concluded. */
export function watchSummary(w: Pick<WatchDetail, "n" | "enough" | "uncertain" | "alarms" | "tested" | "answers">): string {
  const changed = w.answers.filter((a) => a.changed).length;
  const first = changed === 0 ? `All ${w.n} answers are the same.` : `${changed} of ${w.n} answers changed.`;
  if (!w.enough) return `${first} With fewer than 20 prompts there are no alarms: chance cannot be ruled out.`;
  if (w.uncertain) return `${first} The features fit the new version clearly worse, so every change inside is uncertain.`;
  return `${first} ${w.alarms.length === 0 ? "No feature changed clearly." : `${w.alarms.length} of ${w.tested} features changed clearly. About 5% of such alarms are expected to be false.`}`;
}

export const questionAbout = (w: Pick<WatchDetail, "name" | "new">, a: { layer: number; feature: number }) =>
  `Does feature ${a.feature} in layer ${a.layer} matter for the answer? It changed in ${w.new} (watch list "${w.name}").`;
