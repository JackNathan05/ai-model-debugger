// Research Mode and Exploration Mode (ADR-005 decision 5). Modes change presentation only: the same experiment,
// the same selection, the same API calls and the same numbers. This module holds the pure logic behind the
// two presentations: the remembered choice, the plain strength word, the "What next?" guide and the graph's
// starting view.

import { DEFAULT_VIEW, type GraphView } from "./graph";

export type UiMode = "exploration" | "research";

/** localStorage key of the remembered mode (per browser). */
export const MODE_STORAGE_KEY = "aimd.ui-mode";
/** A first visit starts in Exploration Mode (ADR-005). */
export const DEFAULT_MODE: UiMode = "exploration";

export const MODE_LABEL: Record<UiMode, string> = { exploration: "Exploration", research: "Research" };

type ModeStorage = Pick<Storage, "getItem" | "setItem">;

/** The browser's localStorage, or null where it is missing or blocked (private mode, tests). */
export function browserStorage(): ModeStorage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

/** The remembered mode; the default for a first visit or anything unreadable. */
export function readMode(storage: ModeStorage | null | undefined): UiMode {
  try {
    const v = storage?.getItem(MODE_STORAGE_KEY);
    return v === "research" || v === "exploration" ? v : DEFAULT_MODE;
  } catch {
    return DEFAULT_MODE;
  }
}

/** Remember the mode; a storage that refuses (quota, privacy settings) is ignored. */
export function writeMode(storage: ModeStorage | null | undefined, mode: UiMode): void {
  try {
    storage?.setItem(MODE_STORAGE_KEY, mode);
  } catch {
    // Not remembered: the switch still works for this visit.
  }
}

// ---- plain-language strength ------------------------------------------------

export type Strength = "strong" | "moderate" | "weak";

/** Share of the reference at or above which an activation is called strong. */
export const STRONG_AT = 0.5;
/** Share of the reference at or above which an activation is called moderate (below: weak). */
export const MODERATE_AT = 0.2;

/**
 * A plain word for how strongly a feature fires: its activation as a share of a reference activation.
 *   strong   >= 50% of the reference
 *   moderate >= 20%
 *   weak     below 20% (but above 0)
 * The reference is the feature's own maximum on the dictionary corpus when known (see strengthReference),
 * otherwise the strongest feature shown next to it. Values above the reference are "strong" (out-of-range
 * warnings are separate). Null when there is nothing to compare with, or the feature is not active.
 */
export function strengthWord(value: number, reference: number | null | undefined): Strength | null {
  if (!Number.isFinite(value) || value <= 0) return null;
  if (reference == null || !Number.isFinite(reference) || reference <= 0) return null;
  const share = value / reference;
  if (share >= STRONG_AT) return "strong";
  if (share >= MODERATE_AT) return "moderate";
  return "weak";
}

export type StrengthBasis = "corpus" | "shown";

/** Which reference a strength word uses: the feature's corpus maximum when known, else the strongest shown. */
export function strengthReference(
  corpusMax: number | null | undefined,
  strongestShown: number | null | undefined,
): { reference: number; basis: StrengthBasis } | null {
  if (corpusMax != null && Number.isFinite(corpusMax) && corpusMax > 0) return { reference: corpusMax, basis: "corpus" };
  if (strongestShown != null && Number.isFinite(strongestShown) && strongestShown > 0) return { reference: strongestShown, basis: "shown" };
  return null;
}

export const STRENGTH_BASIS_TEXT: Record<StrengthBasis, string> = {
  corpus: "compared with the strongest this feature fires on the dictionary's reference text",
  shown: "compared with the strongest feature in this list",
};

// ---- "What next?" guide ----------------------------------------------------------

/** What the open experiment has done so far; every field comes from data the UI already loaded. */
export interface WorkflowState {
  modelChosen: boolean;
  hasOutput: boolean;
  captured: boolean;
  featuresExtracted: boolean;
  graphBuilt: boolean;
  /** A feature was opened in the Feature explorer or the graph. */
  featureInspected: boolean;
  /** Saved interventions of the experiment (null while unknown). */
  interventions: number | null;
  hypothesis: boolean;
  observed: boolean;
  /** Validation status other than "untested". */
  statusSet: boolean;
}

export const EMPTY_WORKFLOW: WorkflowState = {
  modelChosen: false,
  hasOutput: false,
  captured: false,
  featuresExtracted: false,
  graphBuilt: false,
  featureInspected: false,
  interventions: null,
  hypothesis: false,
  observed: false,
  statusSet: false,
};

/** Where each step's work happens; the element ids the guide scrolls to. */
export type PanelId = "panel-prompt" | "panel-features" | "panel-graph" | "panel-lab" | "panel-record";

export type StepId = "model" | "prompt" | "features" | "graph" | "feature" | "intervene" | "compare" | "record";

export interface WorkflowStep {
  id: StepId;
  n: number;
  title: string;
  /** What to do, in plain words. */
  hint: string;
  target: PanelId;
  done: boolean;
}

/** The 8 steps of the PRD §4 workflow, each marked done from the experiment's actual state. */
export function workflowSteps(s: WorkflowState): WorkflowStep[] {
  const ivs = s.interventions ?? 0;
  const steps: Omit<WorkflowStep, "n">[] = [
    { id: "model", title: "Choose a model", hint: "Pick a model and its transcoder set.", target: "panel-prompt", done: s.modelChosen || s.hasOutput },
    { id: "prompt", title: "Run a prompt", hint: "Type a prompt and press Run to see what the model predicts.", target: "panel-prompt", done: s.hasOutput },
    {
      id: "features",
      title: "Look at features",
      hint: "Press \"Extract features\" to list the patterns the model uses on each token.",
      target: "panel-features",
      done: s.featuresExtracted,
    },
    {
      id: "graph",
      title: "Build the graph",
      hint: "Build the attribution graph to see which features seem to lead to the prediction.",
      target: "panel-graph",
      done: s.graphBuilt,
    },
    {
      id: "feature",
      title: "Pick a feature",
      hint: "Click a strong feature (in the list or the graph) and read what it seems to detect.",
      target: "panel-features",
      done: s.featureInspected || ivs > 0,
    },
    {
      id: "intervene",
      title: "Intervene",
      hint: "In the feature's Intervene section, Suppress it and run the model again: a real test, not an estimate.",
      target: "panel-features",
      done: ivs > 0,
    },
    {
      id: "compare",
      title: "Compare",
      hint: "Read the result's evidence level, then compare runs side by side in the Intervention laboratory.",
      target: "panel-lab",
      done: ivs > 0 && (ivs >= 2 || s.observed),
    },
    {
      id: "record",
      title: "Record",
      hint: "Write your hypothesis and what you observed in the research record, set its status and save.",
      target: "panel-record",
      done: (s.hypothesis && s.observed) || s.statusSet,
    },
  ];
  return steps.map((step, i) => ({ ...step, n: i + 1 }));
}

/** The step to do next: the first one not done yet; null when all are done. */
export function nextStep(steps: readonly WorkflowStep[]): WorkflowStep | null {
  return steps.find((s) => !s.done) ?? null;
}

// ---- attribution graph starting view -----------------------------------------

/**
 * Exploration starts with fewer nodes: only edges of at least 20% of the strongest (Research: 5%), so the most
 * important path stands out. Same graph, same data; the threshold slider shows the rest.
 */
export const EXPLORATION_MIN_WEIGHT = 0.2;

export function graphViewFor(mode: UiMode): GraphView {
  return mode === "exploration" ? { ...DEFAULT_VIEW, minWeight: EXPLORATION_MIN_WEIGHT } : DEFAULT_VIEW;
}

/** On a mode switch, move the edge threshold to the new mode's default only if the user had not changed it. */
export function adaptViewToMode(view: GraphView, from: UiMode, to: UiMode): GraphView {
  if (from === to) return view;
  const was = graphViewFor(from).minWeight;
  return view.minWeight === was ? { ...view, minWeight: graphViewFor(to).minWeight } : view;
}

/** The first sentence of a description, for the one-line explanation in Exploration. */
export function firstSentence(text: string): string {
  const t = text.trim();
  const m = t.match(/^.*?[.!?]["')\]\u201d]*(?=\s|$)/);
  return m ? m[0] : t;
}
