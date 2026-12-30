// Pure logic for projects, notes, comparing, project files and storage (ADR-012).

import type { Comparison, Experiment, Investigation, ProjectDetail } from "./types";

const PROJECT_KEY = "aimd.project";

type Store = Pick<Storage, "getItem" | "setItem">;

/** The project that was open last; null = not in a project. */
export function readProject(s: Store | null): string | null {
  try {
    return s?.getItem(PROJECT_KEY) || null;
  } catch {
    return null;
  }
}

export function writeProject(s: Store | null, id: string | null): void {
  try {
    s?.setItem(PROJECT_KEY, id ?? "");
  } catch {
    // The browser refuses to remember it; nothing else depends on it.
  }
}

export interface Tree {
  investigations: { investigation: Investigation; experiments: Experiment[] }[];
  /** Started by a person, or left over from a deleted investigation. */
  experiments: Experiment[];
}

/** What a project holds, with the experiments of an investigation under it. A search keeps every item that matches, and an
 * investigation when one of its experiments does. */
export function projectTree(d: Pick<ProjectDetail, "investigations" | "experiments">, query = ""): Tree {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const has = (...texts: (string | null | undefined)[]) => {
    const all = texts.join(" ").toLowerCase();
    return words.every((w) => all.includes(w));
  };
  const hit = (e: Experiment) => has(e.title, e.prompt);
  const ids = new Set(d.investigations.map((i) => i.id));
  const investigations = d.investigations.flatMap((investigation) => {
    const own = d.experiments.filter((e) => e.investigation_id === investigation.id);
    if (has(investigation.question, investigation.conclusion?.label)) return [{ investigation, experiments: own }];
    const found = own.filter(hit);
    return found.length > 0 ? [{ investigation, experiments: found }] : [];
  });
  return { investigations, experiments: d.experiments.filter((e) => !(e.investigation_id && ids.has(e.investigation_id)) && hit(e)) };
}

export function sizeText(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(bytes >= 1e7 ? 0 : 1)} MB`;
  return bytes === 0 ? "0" : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** How far a repeated test is from the first one. */
export function differenceText(r: { max_diff: number | null; numbers: boolean | null }): string {
  if (r.max_diff === null) return "not compared";
  if (r.numbers) return "same numbers";
  const points = r.max_diff * 100;
  return `at most ${points < 0.01 ? "0.01" : points.toFixed(2)} percentage points`;
}

export const DIFFERS: Record<Comparison["differs"][number], string> = {
  prompt: "the prompt", answer: "the answer to explain", model: "the model", features: "the feature set", settings: "how the model was loaded",
  limits: "the limits", criterion: "what counts as an answer",
};

/** Whether these can be compared: 2 to 4 with an approved setup. Null = yes. */
export function compareProblem(picked: Pick<Investigation, "setup">[]): string | null {
  if (picked.length < 2 || picked.length > 4) return "Pick 2 to 4 investigations to compare.";
  return picked.some((i) => !i.setup) ? "One of these has no approved setup, so there is nothing to compare." : null;
}

/** What an opened file is, by its first bytes: a project file is a zip, a setup file is JSON. */
export function fileKind(start: Uint8Array): "project" | "setup" | null {
  if (start[0] === 0x50 && start[1] === 0x4b) return "project";
  const text = new TextDecoder().decode(start).replace(/^\uFEFF/, "").trimStart();
  return text.startsWith("{") ? "setup" : null;
}

/** Splits a note into text and web addresses. Only http and https become links. */
export function withLinks(text: string): { text: string; href: string | null }[] {
  return text.split(/(https?:\/\/[^\s<>"]*[^\s<>".,;:!?)\]])/).filter(Boolean).map((t) => ({ text: t, href: /^https?:\/\//.test(t) ? t : null }));
}
