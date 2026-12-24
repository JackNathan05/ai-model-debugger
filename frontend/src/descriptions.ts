// What a feature description's test, author and history mean in words (ADR-007). Pure functions, so they can be tested.

import type { CheckGroup, CheckReason, DescriptionCheck, FeatureLabel } from "./types";

export type Tone = "good" | "warn" | "bad" | "none";

export interface StatusView {
  text: string;
  tone: Tone;
  /** One or two sentences: what was found, and what failed. */
  detail: string;
}

const REASON_TEXT: Record<CheckReason, string> = {
  misses_strong: "It misses many texts where the feature fires strongly.",
  misses_medium: "It misses many texts where the feature fires at medium strength.",
  too_loose: "It also fits many texts where the feature stays silent.",
};

/** The status of a description. "Supported" never means true: it predicts firing on the reference texts, no more. */
export function statusView(check: Pick<DescriptionCheck, "status" | "reasons"> | null | undefined): StatusView {
  const why = (check?.reasons ?? []).map((r) => REASON_TEXT[r]).join(" ");
  switch (check?.status) {
    case "supported":
      return { text: "Supported", tone: "good", detail: "It predicted where the feature fires on texts it was not written from. That does not prove what the feature does." };
    case "partly":
      return { text: "Partly supported", tone: "warn", detail: why };
    case "not_supported":
      return { text: "Not supported", tone: "bad", detail: `This feature could not be interpreted reliably with this description. ${why}`.trim() };
    case "too_few":
      return { text: "Too few texts to test", tone: "none", detail: "The test needs at least 5 texts where the feature fires strongly and 5 where it stays silent, none of them used to write the description." };
    default:
      return { text: "Untested", tone: "none", detail: "Nobody has checked this description against other texts." };
  }
}

export const GROUP_TEXT: Record<CheckGroup, string> = {
  strong: "Fires strongly",
  medium: "Fires at medium strength",
  random: "Silent, random token",
  same_token: "Silent, on a token it fires on elsewhere",
};

/** Whether the feature really fires on texts of this group (so picking them is right). */
export function firesIn(group: CheckGroup): boolean {
  return group === "strong" || group === "medium";
}

/** Rows for the test result table: how many the description got right in each group. */
export function groupRows(check: DescriptionCheck): { group: CheckGroup; right: number; total: number }[] {
  return (["strong", "medium", "random", "same_token"] as const).flatMap((group) => {
    const g = check.groups?.[group];
    return g && g.total > 0 ? [{ group, right: firesIn(group) ? g.picked : g.total - g.picked, total: g.total }] : [];
  });
}

export const HUMAN_MARK = "Written by a person, not verified";

/** Who stands behind a description. Null for a plain Claude one, which keeps the standard mark. */
export function authorMark(label: Pick<FeatureLabel, "source" | "review"> | null | undefined): string | null {
  if (label?.source === "human") return HUMAN_MARK;
  if (label?.review?.verdict === "confirmed") return "Claude-written, confirmed by a person";
  return null;
}

/** The other descriptions of a feature, for the "Other descriptions" list (current one left out). */
export function otherDescriptions(all: FeatureLabel[] | undefined, current: FeatureLabel | null): FeatureLabel[] {
  return (all ?? []).filter((d) => d.id !== current?.id);
}
