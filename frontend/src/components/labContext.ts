// Experiment-level state of the Intervention laboratory, shared by every place that can intervene (Feature
// explorer, graph node details), the laboratory panel and the research record. Provided by App per experiment.

import { createContext, useContext } from "react";
import type { StagedItem } from "../lab";
import type { Experiment, InterveneResult, JobInfo, TokenProb } from "../types";

export interface LabContextValue {
  experimentId: string;
  /** All experiments (for "Patch from another experiment"). */
  experiments: readonly Experiment[];
  /** The open experiment, when known (its load configuration decides which experiments can be patched from). */
  experiment: Experiment | null;
  /** The experiment's own next-token probabilities (the target-token choices). */
  baselineTopK: readonly TokenProb[];
  /** Staged interventions of the combined group, for this experiment. */
  staged: readonly StagedItem[];
  stage: (item: StagedItem) => void;
  unstage: (id: string) => void;
  clearStaged: () => void;
  /** Bumped whenever an intervention job of this experiment finishes, so history lists reload. */
  historyVersion: number;
  notifyRun: (job: JobInfo, result: InterveneResult) => void;
  /** Open a feature in the Feature explorer. */
  openFeature?: (layer: number, feature: number) => void;
}

export const LabContext = createContext<LabContextValue | null>(null);

/** The laboratory state, or null outside an experiment page. */
export function useLab(): LabContextValue | null {
  return useContext(LabContext);
}
