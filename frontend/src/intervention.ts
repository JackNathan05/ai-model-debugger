// Pure logic for the Intervention laboratory (PRD Phase 1.4): building interventions from the user's
// choices, comparing the unmodified and modified next-token probabilities, and plain-language summaries.

import { sortNewestFirst } from "./logic";
import type { FeatureIntervention, GenerationSettings, InterveneResult, InterventionOp, JobInfo, PatchSource, TokenProb } from "./types";

/**
 * Suppress = set to 0; scale = multiplier x the observed activation; set = an exact value; patch = the same
 * feature's activation at another token (of this prompt or another experiment's).
 */
export type InterventionMode = InterventionOp;

/** The feature to intervene on, with where (and how strongly) it fired on this prompt. */
export interface InterventionTarget {
  layer: number;
  feature: number;
  /** Token positions where the feature is active (the default selection). */
  positions: number[];
  /** One activation used for every position when per-position values are missing (e.g. a graph node). */
  activation?: number | null;
  /** Observed activation per token position (needed for "scale"). */
  activations?: Record<number, number> | null;
}

export interface InterventionChoice {
  positions: number[];
  mode: InterventionMode;
  /** Multiplier for "scale", value for "set"; ignored for "suppress" and "patch". */
  amount: number;
  /** Where "patch" copies the value from. */
  source?: PatchSource | null;
}

export const MAX_GENERATE_TOKENS = 64;

/** The observed activation at a position: the per-position value, else the single target activation. */
export function observedActivation(target: InterventionTarget, position: number): number | null {
  const v = target.activations?.[position];
  if (v !== undefined && v !== null && Number.isFinite(v)) return v;
  if (target.activation !== undefined && target.activation !== null && Number.isFinite(target.activation)) return target.activation;
  return null;
}

/** Whether "scale" is possible: every chosen position needs an observed activation. */
export function canScale(target: InterventionTarget, positions: readonly number[]): boolean {
  return positions.length > 0 && positions.every((p) => observedActivation(target, p) !== null);
}

/** Why the choice cannot run, in plain words; null when it can. */
export function interventionProblem(target: InterventionTarget, choice: InterventionChoice, nTokens: number): string | null {
  if (choice.positions.length === 0) return "Pick at least one token to change the feature at.";
  const bad = choice.positions.find((p) => !Number.isInteger(p) || p < 0 || p >= nTokens);
  if (bad !== undefined) return `Token position ${bad} does not exist in this prompt (it has ${nTokens} tokens).`;
  if (choice.mode !== "suppress" && !Number.isFinite(choice.amount)) {
    return choice.mode === "scale" ? "Type a number for the multiplier." : "Type a number for the new value.";
  }
  if (choice.mode === "patch") {
    const src = choice.source;
    if (!src || !Number.isInteger(src.position) || src.position < 0) return "Pick the token to copy the feature's value from.";
    if (!src.experiment_id) {
      if (src.position >= nTokens) return `Token position ${src.position} does not exist in this prompt (it has ${nTokens} tokens).`;
      if (choice.positions.length === 1 && choice.positions[0] === src.position) {
        return "Copying a token's value onto itself changes nothing. Pick a different source token or tokens to change.";
      }
    }
  }
  if (choice.mode === "scale") {
    if (choice.amount < 0) return "Use a multiplier of 0 or more (0 is the same as suppressing).";
    if (!canScale(target, choice.positions)) {
      return "Scaling needs the feature's measured activation at every chosen token, and it is not known for some. Use 'Set to value' instead.";
    }
  }
  return null;
}

/** The interventions to send for a valid choice (positions sorted, one per position). */
export function buildInterventions(target: InterventionTarget, choice: InterventionChoice): FeatureIntervention[] {
  const positions = [...new Set(choice.positions)].sort((a, b) => a - b);
  return positions.map((position) => {
    const base = { layer: target.layer, position, feature: target.feature };
    switch (choice.mode) {
      case "set":
        return { ...base, value: round(choice.amount), op: "set" };
      case "scale":
        return { ...base, value: round((observedActivation(target, position) ?? 0) * choice.amount), op: "scale", scale: choice.amount };
      case "patch": {
        const src = choice.source!;
        // The worker overwrites the 0 placeholder with the source activation.
        return { ...base, value: 0, op: "patch", source: { experiment_id: src.experiment_id ?? null, position: src.position } };
      }
      default:
        return { ...base, value: 0, op: "suppress" };
    }
  });
}

const round = (x: number) => Math.round(x * 1e6) / 1e6;

/** Greedy generation settings for an intervention, reusing the baseline's length and seed when known. */
export function interventionGeneration(nTokens: number, baseline?: GenerationSettings | null): GenerationSettings {
  return { max_new_tokens: nTokens, temperature: 0, top_p: 1, seed: baseline?.seed ?? 0 };
}

/**
 * Why the experiment's own generated text is not a like-for-like baseline for an intervention run that
 * generated with `gen`; null when it is (both greedy, same length).
 */
export function baselineTextNote(baseline: GenerationSettings | null | undefined, gen: GenerationSettings | null | undefined): string | null {
  if (!gen) return null;
  if (!baseline) return "The settings of the original run are unknown, so the two texts may not be directly comparable.";
  const notes: string[] = [];
  if (baseline.temperature > 0) notes.push(`the original run sampled randomly (temperature ${baseline.temperature})`);
  if (baseline.max_new_tokens !== gen.max_new_tokens) {
    notes.push(`the original run generated up to ${baseline.max_new_tokens} tokens, this one up to ${gen.max_new_tokens}`);
  }
  if (notes.length === 0) return null;
  return `Not exactly like for like: ${notes.join("; ")}.`;
}

// ---- comparison ----------------------------------------------------------

export interface TokenChange {
  token: string;
  token_id: number;
  /** null = not in the baseline's top list (its probability there is small but unknown). */
  before: number | null;
  after: number | null;
  /** after - before, when both are known. */
  delta: number | null;
  rankBefore: number | null;
  rankAfter: number | null;
}

/** Union of both top-k lists, baseline order first, then tokens that only appear after the change. */
export function compareTopK(baseline: readonly TokenProb[], modified: readonly TokenProb[]): TokenChange[] {
  const after = new Map(modified.map((t, i) => [t.token_id, { prob: t.prob, rank: i + 1 }]));
  const rows: TokenChange[] = baseline.map((t, i) => {
    const a = after.get(t.token_id);
    return {
      token: t.token,
      token_id: t.token_id,
      before: t.prob,
      after: a?.prob ?? null,
      delta: a ? a.prob - t.prob : null,
      rankBefore: i + 1,
      rankAfter: a?.rank ?? null,
    };
  });
  const seen = new Set(baseline.map((t) => t.token_id));
  modified.forEach((t, i) => {
    if (!seen.has(t.token_id)) {
      rows.push({ token: t.token, token_id: t.token_id, before: null, after: t.prob, delta: null, rankBefore: null, rankAfter: i + 1 });
    }
  });
  return rows;
}

/** Did the single most likely next token change? */
export function topTokenChanged(result: Pick<InterveneResult, "baseline_top_k" | "modified_top_k">): boolean {
  const a = result.baseline_top_k[0];
  const b = result.modified_top_k[0];
  return !!a && !!b && a.token_id !== b.token_id;
}

/** Probability as a percentage with sensible precision. */
export function formatProb(p: number | null): string {
  if (p === null) return "-";
  const pct = p * 100;
  if (pct === 0) return "0%";
  if (pct < 0.1) return "<0.1%";
  return `${pct < 10 ? pct.toFixed(1) : pct.toFixed(0)}%`;
}

/** Change in percentage points, signed, with an arrow. */
export function formatDelta(delta: number | null): string {
  if (delta === null) return "";
  const pts = delta * 100;
  if (Math.abs(pts) < 0.05) return "no change";
  return `${pts > 0 ? "▲ +" : "▼ "}${pts.toFixed(1)} pts`;
}

export type ChangeSize = "none" | "small" | "moderate" | "large" | "very large";

/** Bucket a KL divergence (nats) into plain words. Thresholds are rough, for reading at a glance. */
export function klSize(kl: number): ChangeSize {
  if (!(kl > 0.001)) return "none";
  if (kl < 0.05) return "small";
  if (kl < 0.3) return "moderate";
  if (kl < 1) return "large";
  return "very large";
}

/** One sentence explaining a KL divergence to a non-expert. */
export function explainKl(kl: number): string {
  const size = klSize(kl);
  const n = kl < 0.001 ? kl.toExponential(1) : kl.toFixed(3);
  const lead: Record<ChangeSize, string> = {
    none: "The model's next-token predictions are essentially unchanged",
    small: "The model's next-token predictions shifted a little",
    moderate: "The model's next-token predictions shifted noticeably",
    large: "The model's next-token predictions changed a lot",
    "very large": "The model's next-token predictions changed drastically",
  };
  return `${lead[size]} (KL divergence ${n}; 0 means identical, larger means more different).`;
}

// ---- history -------------------------------------------------------------

/** Succeeded intervene jobs, newest first. */
export function interventionJobs(jobs: readonly JobInfo[]): JobInfo[] {
  return sortNewestFirst(jobs.filter((j) => j.job_type === "intervene" && j.status === "succeeded"));
}

/** Does a saved result change this feature? (Results saved before the echo existed never match.) */
export function touchesFeature(result: Pick<InterveneResult, "interventions">, layer: number, feature: number): boolean {
  return (result.interventions ?? []).some((iv) => iv.layer === layer && iv.feature === feature);
}

/** Infer how the values were chosen, for a short description of a past intervention. */
export function inferMode(ivs: readonly FeatureIntervention[], target?: InterventionTarget): { mode: InterventionMode; amount: number } {
  // Results saved since ADR-004 say what was done.
  const op = ivs[0]?.op;
  if (op && ivs.every((iv) => iv.op === op)) {
    if (op === "scale" && ivs.every((iv) => iv.scale === ivs[0]!.scale)) return { mode: "scale", amount: ivs[0]!.scale ?? 0 };
    if (op === "suppress" || op === "patch") return { mode: op, amount: 0 };
    if (op === "set") return { mode: "set", amount: ivs[0]!.value };
  }
  if (ivs.length > 0 && ivs.every((iv) => iv.value === 0)) return { mode: "suppress", amount: 0 };
  if (target && ivs.length > 0) {
    const ratios = ivs.map((iv) => {
      const a = observedActivation(target, iv.position);
      return a ? iv.value / a : NaN;
    });
    const r0 = ratios[0]!;
    // Multipliers people type are round (2, 0.5, 1.25); a single odd ratio is more likely a typed value.
    const round20 = Math.abs(r0 * 20 - Math.round(r0 * 20)) < 1e-3;
    if (Number.isFinite(r0) && round20 && ratios.every((r) => Math.abs(r - r0) < 1e-3 * Math.max(1, Math.abs(r0)))) {
      return { mode: "scale", amount: Math.round(r0 * 20) / 20 };
    }
  }
  const v0 = ivs[0]?.value ?? 0;
  return { mode: "set", amount: v0 };
}

/** e.g. "Suppressed (set to 0) at tokens 2, 4" / "Scaled ×2 at token 5" / "Set to 3.5 at token 1". */
export function describeIntervention(ivs: readonly FeatureIntervention[], target?: InterventionTarget): string {
  const positions = [...new Set(ivs.map((iv) => iv.position))].sort((a, b) => a - b);
  const where = `at token${positions.length === 1 ? "" : "s"} ${positions.join(", ")}`;
  const { mode, amount } = inferMode(ivs, target);
  if (mode === "suppress") return `Suppressed (set to 0) ${where}`;
  if (mode === "scale") return `Scaled ×${amount} ${where}`;
  if (mode === "patch") {
    const src = ivs[0]?.source;
    const from = src ? `token ${src.position}${src.experiment_id ? " of another experiment" : ""}` : "another token";
    return `Patched from ${from} ${where}`;
  }
  const values = [...new Set(ivs.map((iv) => iv.value))];
  return values.length === 1 ? `Set to ${values[0]} ${where}` : `Set to ${values.join(" / ")} ${where}`;
}
