import type { Explanation, RivalCandidate } from "./types";

export const KIND_WORDS: Record<Explanation["kind"], string> = { words: "Word", feature: "Feature", route: "Route", attention: "Attention", habit: "Habit" };

export const EXPECT_WORDS = (x: boolean | null) => (x === null ? "-" : x ? "yes" : "no");
export const RESULT_WORDS = (x: boolean | null) => (x === null ? "cannot say" : x ? "yes" : "no");

export function chosenProblem(n: number, most: number): string | null {
  return n < 2 ? "Choose at least 2: one explanation alone is not a comparison." : n > most ? `Choose at most ${most}.` : null;
}

/** The chosen ones, in the order in which they were offered. */
export const asChosen = (offered: RivalCandidate[], picked: string[]): Explanation[] =>
  offered.filter((c) => picked.includes(c.explanation.id)).map((c) => c.explanation);
