// The interface mode (ADR-005 decision 5), provided by App. Components read it to choose a presentation only:
// never to decide what to fetch or compute, so switching makes no API calls and loses no state.

import { createContext, useContext } from "react";
import { DEFAULT_MODE, type UiMode, type WorkflowState } from "../modes";

export interface ModeContextValue {
  mode: UiMode;
  setMode: (mode: UiMode) => void;
}

export const ModeContext = createContext<ModeContextValue>({ mode: DEFAULT_MODE, setMode: () => undefined });

export function useMode(): ModeContextValue {
  return useContext(ModeContext);
}

/** True in Exploration Mode. */
export function useExploration(): boolean {
  return useContext(ModeContext).mode === "exploration";
}

/**
 * Panels report what the open experiment has done (from data they loaded anyway), for the "What next?" guide.
 * Reports for another experiment than the open one replace the old state.
 */
export type ReportProgress = (experimentId: string, patch: Partial<WorkflowState>) => void;

export const ProgressContext = createContext<ReportProgress>(() => undefined);

export function useReportProgress(): ReportProgress {
  return useContext(ProgressContext);
}
