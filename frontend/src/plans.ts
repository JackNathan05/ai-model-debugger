// Pure logic for suggested experiments (ADR-009). The API writes the plans, checks them and compares results with the
// locked prediction; this file only decides how they are listed and worded.

import type { ExperimentPlan, PlanList, PlanSpec, PlanTemplate } from "./types";

export const TEMPLATE_NAMES: Record<PlanTemplate, string> = {
  needed: "Is it needed?",
  circuit: "Is the circuit needed?",
  contributes: "Does A affect B?",
  direct: "Direct or through others?",
  two_prompts: "Same answer, same route?",
  unexpected: "What supports this output?",
  amplify: "Does more of it help?",
};

export interface PlanGroups {
  waiting: ExperimentPlan[];
  /** Newest first. Never hidden, whatever the result. */
  approved: ExperimentPlan[];
  known: ExperimentPlan[];
  dismissed: ExperimentPlan[];
}

export function groupPlans(plans: readonly ExperimentPlan[]): PlanGroups {
  const of = (status: ExperimentPlan["status"]) => plans.filter((p) => p.status === status);
  return {
    waiting: of("suggested"),
    approved: of("approved").sort((a, b) => (b.approved_at ?? "").localeCompare(a.approved_at ?? "")),
    known: of("known"),
    dismissed: of("dismissed"),
  };
}

export const isActive = (p: ExperimentPlan) => p.state === "queued" || p.state === "running";

/** Failures are counted in the same sentence as passes, with the reason some passes mean little. */
export function tallyText({ tally: t }: Pick<PlanList, "tally">): string | null {
  if (t.finished === 0) return null;
  const met = `Every part of the prediction came true in ${t.all_met} of ${t.finished} finished ${t.finished === 1 ? "experiment" : "experiments"}.`;
  const level = t.about_output > 0 ? ` ${t.level_2} of the ${t.about_output} about the output reached evidence level 2.` : "";
  return `${met}${level} The more ideas you test, the more pass by chance.`;
}

export function minutes(seconds: number): string {
  if (seconds < 45) return "under a minute";
  const m = Math.round(seconds / 60);
  return `about ${m} ${m === 1 ? "minute" : "minutes"}`;
}

export function metText(met: boolean | null): string {
  return met === null ? "Could not be checked" : met ? "Came true" : "Did not come true";
}

/** "Raise it" and "other words" change a test that switches one feature off. */
export function canVary(spec: PlanSpec): boolean {
  return spec.template === "needed" || spec.template === "unexpected";
}

/** The threshold as typed: points of probability, or % of B's normal value. Null when it cannot be used. */
export function parseMinChange(text: string): number | null {
  const x = Number(text);
  return text.trim() !== "" && Number.isFinite(x) && x >= 1 && x <= 95 ? x / 100 : null;
}
