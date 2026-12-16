// Building blocks of the two presentations (ADR-005 decision 5): the header switch, "More options",
// collapsible tables, the plain strength word and the "What next?" guide.

import { useState, type ReactNode } from "react";
import {
  MODE_LABEL,
  STRENGTH_BASIS_TEXT,
  nextStep,
  strengthWord,
  type StrengthBasis,
  type UiMode,
  type WorkflowStep,
} from "../modes";
import { Help } from "./Help";
import { useExploration, useMode } from "./modeContext";

const MODES: UiMode[] = ["exploration", "research"];

/** The one switch in the header. */
export function ModeSwitch() {
  const { mode, setMode } = useMode();
  return (
    <div className="mode-switch" role="group" aria-label="Interface mode">
      {MODES.map((m) => (
        <button
          key={m}
          type="button"
          className={`mode-btn${mode === m ? " on" : ""}`}
          aria-pressed={mode === m}
          onClick={() => setMode(m)}
          title={m === "exploration" ? "Plain-language view with a step-by-step guide" : "Every control, number and identifier"}
        >
          {MODE_LABEL[m]}
        </button>
      ))}
      <Help term="modes" />
      <Help term="workflow" />
    </div>
  );
}

/**
 * Advanced controls: behind a collapsed "More options" in Exploration, shown in place in Research.
 * Only for stateless content (inputs whose state lives above): Exploration and Research render a different
 * wrapper, so stateful children would be re-created on a switch. Use Collapsible for those.
 */
export function MoreOptions({ children, summary = "More options", openInitially = false, className }: {
  children: ReactNode;
  summary?: string;
  /** Start open (e.g. an advanced choice is already selected). Read when Exploration mounts it. */
  openInitially?: boolean;
  className?: string;
}) {
  const exploration = useExploration();
  if (!exploration) return <>{children}</>;
  return (
    <details className={`more-options${className ? ` ${className}` : ""}`} open={openInitially || undefined}>
      <summary className="small">{summary}</summary>
      {children}
    </details>
  );
}

/**
 * Collapsed in Exploration, expanded (with no toggle) in Research. Always the same <details> element, so
 * children keep their state and nothing is re-fetched when the mode changes.
 */
export function Collapsible({ summary, children, className }: { summary: ReactNode; children: ReactNode; className?: string }) {
  const exploration = useExploration();
  const [open, setOpen] = useState(false);
  return (
    <details
      className={`collapsible${exploration ? "" : " forced-open"}${className ? ` ${className}` : ""}`}
      open={!exploration || open}
      onToggle={(e) => {
        if (exploration) setOpen(e.currentTarget.open);
      }}
    >
      <summary className="small">{summary}</summary>
      {children}
    </details>
  );
}

/** "strong / moderate / weak" next to a number (Exploration only); the rule is in modes.ts. */
export function StrengthWord({ value, reference, basis }: { value: number; reference: number | null | undefined; basis: StrengthBasis }) {
  const exploration = useExploration();
  const word = strengthWord(value, reference);
  if (!exploration || !word) return null;
  return (
    <span className={`strength strength-${word}`} title={`${word}: ${Math.round((value / (reference ?? 1)) * 100)}% of the reference, ${STRENGTH_BASIS_TEXT[basis]}`}>
      {word}
    </span>
  );
}

/** Scroll a panel into view (the guide's targets are element ids). */
export function scrollToPanel(id: string): void {
  const el = document.getElementById(id) ?? document.getElementById("panel-prompt");
  if (!el) return;
  const top = el.getBoundingClientRect().top;
  el.scrollIntoView({ behavior: "smooth", block: "start" });
  // Some embedded browsers ignore smooth scrolling; jump if nothing moved.
  window.setTimeout(() => {
    if (Math.abs(el.getBoundingClientRect().top - top) < 1 && Math.abs(top) > 80) el.scrollIntoView({ block: "start" });
  }, 400);
}

/** The "What next?" strip: the 8 workflow steps, done ones ticked, the next one highlighted. Exploration only. */
export function WhatNext({ steps }: { steps: readonly WorkflowStep[] }) {
  const next = nextStep(steps);
  return (
    <nav className="what-next" aria-label="What next? The 8 workflow steps">
      <div className="what-next-head">
        <strong className="small">What next?</strong>
        <span className="small what-next-hint">
          {next ? (
            <>
              Step {next.n}: {next.hint}
            </>
          ) : (
            "All 8 steps done. Try another feature, or download the report below."
          )}
        </span>
      </div>
      <ol className="what-next-steps">
        {steps.map((s) => (
          <li key={s.id}>
            <button
              type="button"
              className={`wn-step${s.done ? " done" : ""}${next?.id === s.id ? " next" : ""}`}
              onClick={() => scrollToPanel(s.target)}
              title={`${s.hint}${s.done ? " (done)" : ""}`}
              aria-current={next?.id === s.id ? "step" : undefined}
            >
              <span className="wn-n" aria-hidden="true">
                {s.done ? "✓" : s.n}
              </span>
              {s.title}
              {s.done && <span className="visually-hidden"> (done)</span>}
            </button>
          </li>
        ))}
      </ol>
    </nav>
  );
}
