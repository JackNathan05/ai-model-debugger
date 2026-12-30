// Pure logic for investigations (ADR-011). The API runs them, checks them and picks the words of the conclusion; this file
// only decides how they are listed and worded.

import { RESULT_WORDS } from "./rivals";
import type { Investigation, InvestigationDetail, InvestigationLimits, InvestigationStep } from "./types";

export const STATUS_WORDS: Record<Investigation["status"], string> = {
  running: "Running", waiting: "Waiting for you", paused: "Paused", stopped: "Stopped", finished: "Finished",
};

export const LIMIT_WORDS: Record<keyof InvestigationLimits, string> = {
  tests: "Tests", jobs: "Jobs", minutes: "Minutes of worker time", prompts: "Prompts", questions: "Questions to Claude",
};

export const isEnded = (i: Pick<Investigation, "status">) => i.status === "stopped" || i.status === "finished";

/** What it is busy with, in one line. */
export function nowText(d: InvestigationDetail): string {
  if (d.worker_down) return "The worker does not answer. It tries again for 10 minutes, then pauses.";
  if (d.elsewhere) return "Another copy of the app is running on the same data, and that one does the work.";
  if (d.asking) return d.setup ? "Waiting for Claude's answer..." : "Claude is turning your question into a setup...";
  const last = [...d.steps].reverse().find((s) => s.kind === "choice");
  const doing = last?.data.actions?.[0]?.do;
  const words: Record<string, string> = {
    prompt: "Running the prompt...", graph: "Building the attribution graph...", circuit: "Looking for a circuit...",
    suggest: "Looking for tests...", test: "Running the approved tests, one after another...",
    across: "Preparing a check on other prompts...", describe: "Describing a feature...", finish: "Writing the report...",
    not_enough: "Writing the report...", words: "Testing each word...", explain: "Looking for explanations that exclude each other...",
    trials: "Running the tests that tell the explanations apart...", reserve: "Running the test kept for contradicting results...", elsewhere: "Testing it on other prompts...",
  };
  return (doing && words[doing]) || "Working...";
}

const BY: Record<string, string> = { app: "The app", rule: "The simple rule", claude: "Claude", you: "You", replay: "Replay" };

const DO: Record<string, string> = {
  prompt: "run the prompt", graph: "build the graph", circuit: "look for a circuit", suggest: "look for tests", test: "propose tests",
  vary: "prepare a follow-up test", across: "check on other prompts", describe: "describe a feature", ask: "ask you a question",
  finish: "finish", not_enough: "finish: these tests cannot answer it", skip: "nothing possible here",
  words: "test each word", explain: "choose the explanations", trials: "run the tests that tell them apart", reserve: "run the test kept for contradicting results", elsewhere: "test it on other prompts",
};

/** One line of the record, or null for lines that only matter to the app itself. */
export function stepText(s: InvestigationStep): string | null {
  const d = s.data;
  switch (s.kind) {
    case "consent": return "You agreed to what is sent to Claude.";
    case "asked": return `Sent to Claude: ${{ setup: "your question", choice: "what to do next", explain: "which explanations can be tested", text: "the text of the report" }[d.purpose as string] ?? "public example texts of a feature"}.`;
    case "unusable": return `Claude's answer could not be used: ${d.why}.`;
    case "proposal": return "Claude proposed a setup.";
    case "setup": return "You approved the setup. It is locked.";
    case "choice": {
      const n = d.actions?.length ?? 0;
      return `${BY[d.by ?? "app"] ?? "The app"} chose: ${DO[d.actions?.[0]?.do ?? ""] ?? "go on"}${n > 1 ? ` (${n})` : ""}. ${d.reason ?? ""}`.trim();
    }
    case "done": return d.text ?? null;
    case "decision":
      if (d.kind === "explanations") return d.auto ? "The explanations were chosen in advance." : "You chose the explanations.";
      if (d.auto) return d.kind === "round" ? `Approved in advance: ${Object.keys(d.approve ?? {}).length} chosen, predictions locked.` : `Uses the ${d.prompts?.length ?? 0} other prompts you gave in the setup.`;
      if (d.kind === "round") return `You approved ${Object.keys(d.approve ?? {}).length} of the proposed tests.`;
      if (d.kind === "prompts") return d.skip ? "You skipped the check on other prompts." : `You approved ${d.prompts?.length ?? 0} prompts.`;
      if (d.kind === "question") return `You answered: ${d.answer}`;
      return "You decided how to go on.";
    case "advice": return `Claude suggested explanations: ${d.reason}`;
    case "locked": return `Locked: ${d.explanations?.length ?? 0} explanations, and what each expects of ${d.tests?.length ?? 0} tests.`;
    case "trial": return `${d.id}: ${RESULT_WORDS(d.answer as unknown as boolean | null)}. ${d.measured}`;
    case "skipped": return `A test was not run. ${d.why}`;
    case "retry": return `A run was lost, so it runs once more. ${d.why ?? ""}`.trim();
    case "paused": return `Paused: ${d.message}`;
    case "continued": return "You continued.";
    case "stopped": return "You stopped it.";
    case "described": return `Description: ${d.label}`;
    case "no_text": return `Claude's text was left out: ${d.why}`;
    case "out_of_time": return "The time limit was reached, so the running job was stopped.";
    case "finished": return "Finished.";
    default: return null;
  }
}

/** A sentence with its references replaced by the values the app knows. Tests can be linked to. */
export function linkedParts(sentence: string, refs: Record<string, string>): { text: string; ref?: string }[] {
  return sentence.split(/(\[[^[\]]+\])/).filter(Boolean).flatMap((part) => {
    if (!part.startsWith("[")) return [{ text: part }];
    return part.slice(1, -1).split(/\s*[,;]\s*/).map((r) => {
      const value = refs[r] ?? "";
      return { text: r.startsWith("T") ? `${r}: ${value.split(";")[0]}` : `${r}: ${value}`, ref: r };
    });
  });
}

/** One prompt per line. Spaces at the end would change the model's next word. */
export function promptLines(text: string): string[] {
  return [...new Set(text.split("\n").map((l) => l.trimEnd()).filter((l) => l.trim() !== ""))];
}

/** Other prompts given in advance: none, or enough for the check. */
export function otherPromptsProblem(prompts: string[], l: InvestigationLimits): string | null {
  const most = Math.min(9, l.prompts - 1);
  if (prompts.length === 0 || (prompts.length >= 5 && prompts.length <= most)) return null;
  return most < 5 ? "The limit of prompts must be at least 6 for a check on other prompts." : `Give 5 to ${most} other prompts, or none.`;
}

export function limitProblem(l: InvestigationLimits): string | null {
  const range: Record<keyof InvestigationLimits, [number, number]> = { tests: [1, 30], jobs: [5, 200], minutes: [1, 600], prompts: [1, 10], questions: [3, 60] };
  for (const k of Object.keys(range) as (keyof InvestigationLimits)[]) {
    const [lo, hi] = range[k];
    if (!Number.isInteger(l[k]) || l[k] < lo || l[k] > hi) return `${LIMIT_WORDS[k]} must be a whole number from ${lo} to ${hi}.`;
  }
  return null;
}
