// Pure logic for the Intervention laboratory (ADR-004): request defaults, out-of-range checks, reading
// results with one or two attention modes (and old results with neither), evidence, combined groups and
// the compare table. Kept free of React so it can be tested.

import { describeIntervention, formatDelta, formatProb, observedActivation, type InterventionTarget } from "./intervention";
import type {
  AttentionMode,
  Experiment,
  FeatureIntervention,
  GenerationSettings,
  InterveneParams,
  InterveneResult,
  InterventionRun,
  JobInfo,
  TokenProb,
} from "./types";

// ---- request ---------------------------------------------------------------

/** "both" is the ADR-004 default: the gap between the two modes shows how much the model compensates. */
export type AttentionChoice = "both" | "frozen" | "free";

export const ATTENTION_CHOICES: { id: AttentionChoice; label: string }[] = [
  { id: "both", label: "Both (recommended)" },
  { id: "frozen", label: "Attention fixed only" },
  { id: "free", label: "Attention free only" },
];

export const ATTENTION_LABEL: Record<AttentionMode, string> = { frozen: "Attention fixed", free: "Attention free" };

/** Matched controls for the evidence check (ADR-004 decision 7). */
export const DEFAULT_CONTROLS = 10;
/** The most interventions one job accepts (contracts.InterveneParams). */
export const MAX_INTERVENTIONS = 64;

/** Run options shared by a single intervention and a combined group. */
export interface RunSettings {
  attention: AttentionChoice;
  /** Run the matched controls (needed for evidence level 2). */
  controls: boolean;
  /** Token whose probability change is measured; null = the baseline's most likely token. */
  targetTokenId: number | null;
  generate: boolean;
  genTokens: number;
}

export const DEFAULT_SETTINGS: RunSettings = { attention: "both", controls: true, targetTokenId: null, generate: false, genTokens: 16 };

/** Why the settings cannot run; null when they can. */
export function settingsProblem(settings: RunSettings, maxGenerate: number): string | null {
  if (settings.generate && (!Number.isInteger(settings.genTokens) || settings.genTokens < 1 || settings.genTokens > maxGenerate)) {
    return `Number of tokens to generate must be a whole number from 1 to ${maxGenerate}.`;
  }
  return null;
}

export function attentionModes(choice: AttentionChoice): AttentionMode[] {
  return choice === "both" ? ["frozen", "free"] : [choice];
}

/** Text is generated with attention free (frozen generation is very slow), unless only the fixed mode runs. */
export function generationModes(modes: readonly AttentionMode[]): AttentionMode[] {
  return modes.includes("free") ? ["free"] : ["frozen"];
}

/** The intervene request for these interventions and settings (ADR-004 defaults). */
export function buildInterveneParams(
  prompt: string,
  interventions: FeatureIntervention[],
  settings: RunSettings,
  baselineGen?: GenerationSettings | null,
): Omit<InterveneParams, "kind"> {
  const modes = attentionModes(settings.attention);
  return {
    prompt,
    interventions,
    modes,
    // Legacy flag, kept consistent for older backends.
    freeze_attention: modes.includes("frozen"),
    generation: settings.generate
      ? { max_new_tokens: settings.genTokens, temperature: 0, top_p: 1, seed: baselineGen?.seed ?? 0 }
      : null,
    generation_modes: generationModes(modes),
    target_token_id: settings.targetTokenId,
    controls: settings.controls ? DEFAULT_CONTROLS : 0,
    control_seed: 0,
    capture_changes: true,
  };
}

/** Experiments a patch can copy from: same model and transcoder set (the API rejects others), not this one. */
export function patchSourceExperiments(experiments: readonly Experiment[], current: Pick<Experiment, "id" | "load">): Experiment[] {
  return experiments.filter(
    (e) => e.id !== current.id && e.load.model_id === current.load.model_id && e.load.transcoder_set_id === current.load.transcoder_set_id,
  );
}

// ---- out of range (ADR-004 decision 5) -----------------------------------

export const OUT_OF_RANGE_TEXT =
  "outside the range this feature reaches on real text; allowed, but results count as weaker evidence";

/** Warning for a typed target value: negative, or above the feature's corpus maximum (when known). */
export function setValueWarning(value: number, referenceMax: number | null | undefined): string | null {
  if (!Number.isFinite(value)) return null;
  if (value < 0) return `A negative value is ${OUT_OF_RANGE_TEXT}.`;
  if (referenceMax != null && Number.isFinite(referenceMax) && value > referenceMax) {
    return `${value} is above this feature's largest activation on the reference text (${round3(referenceMax)}): ${OUT_OF_RANGE_TEXT}.`;
  }
  return null;
}

/** Chosen positions where the feature's measured activation is exactly 0 (scaling there does nothing). */
export function silentPositions(target: InterventionTarget, positions: readonly number[]): number[] {
  return positions.filter((p) => observedActivation(target, p) === 0);
}

/** Note for "scale" at tokens where the feature does not fire; null when it fires at all of them. */
export function scaleNote(target: InterventionTarget, positions: readonly number[], multiplier: number): string | null {
  const silent = silentPositions(target, positions);
  if (silent.length > 0) {
    const all = silent.length === positions.length;
    return `The feature is not active at token${silent.length === 1 ? "" : "s"} ${silent.join(", ")}, so scaling ${all ? "will have no effect" : "has no effect there"}.`;
  }
  if (multiplier === 1) return "A multiplier of 1 leaves the feature unchanged.";
  return null;
}

const round3 = (x: number) => Math.round(x * 1000) / 1000;

// ---- reading results -------------------------------------------------------

/** Results saved before ADR-004 have a single run and no evidence. */
export function isLegacy(result: InterveneResult): boolean {
  return !result.runs || result.runs.length === 0;
}

/** The measured token: the recorded target, else the baseline's most likely token. */
export function measuredToken(result: InterveneResult): TokenProb | null {
  return result.target_token ?? result.baseline_top_k[0] ?? null;
}

/** The runs of a result; an old result becomes one run in the mode it used. */
export function resultRuns(result: InterveneResult): InterventionRun[] {
  if (result.runs && result.runs.length > 0) return result.runs;
  const t = measuredToken(result);
  const after = t ? result.modified_top_k.find((x) => x.token_id === t.token_id)?.prob : undefined;
  const before = t?.prob ?? NaN;
  const afterProb = after ?? NaN;
  return [
    {
      mode: result.freeze_attention ? "frozen" : "free",
      baseline_top_k: result.baseline_top_k,
      modified_top_k: result.modified_top_k,
      kl_divergence: result.kl_divergence,
      target_prob_before: before,
      target_prob_after: afterProb,
      delta_target_prob: afterProb - before,
      generated_text: result.generated_text ?? null,
      changed_features: [],
    },
  ];
}

export function runOf(result: InterveneResult, mode: AttentionMode): InterventionRun | null {
  return resultRuns(result).find((r) => r.mode === mode) ?? null;
}

/** The run evidence is judged on: attention free when it ran (ADR-004), else the first. */
export function mainRun(result: InterveneResult): InterventionRun {
  return runOf(result, "free") ?? resultRuns(result)[0]!;
}

/** "62% → 11% (▼ -51.0 pts)"; "-" when unknown. */
export function formatBeforeAfter(run: Pick<InterventionRun, "target_prob_before" | "target_prob_after" | "delta_target_prob"> | null): string {
  if (!run || !Number.isFinite(run.target_prob_before)) return "-";
  if (!Number.isFinite(run.target_prob_after)) return `${formatProb(run.target_prob_before)} → not in top`;
  return `${formatProb(run.target_prob_before)} → ${formatProb(run.target_prob_after)} (${formatDelta(run.delta_target_prob)})`;
}

/**
 * How much the rest of the model compensates: the measured token's change with attention fixed minus with
 * attention free. null unless both modes ran.
 */
export function compensation(result: InterveneResult): { frozen: number; free: number; gap: number } | null {
  const fz = runOf(result, "frozen");
  const fr = runOf(result, "free");
  if (!fz || !fr || isLegacy(result)) return null;
  if (!Number.isFinite(fz.delta_target_prob) || !Number.isFinite(fr.delta_target_prob)) return null;
  return { frozen: fz.delta_target_prob, free: fr.delta_target_prob, gap: Math.abs(fz.delta_target_prob) - Math.abs(fr.delta_target_prob) };
}

export function describeCompensation(result: InterveneResult): string | null {
  const c = compensation(result);
  if (!c) return null;
  const pts = Math.abs(c.gap * 100);
  if (pts < 0.5) return "About the same in both modes: the rest of the model hardly compensates.";
  return c.gap > 0
    ? `${pts.toFixed(1)} pts smaller with attention free: the rest of the model makes up for part of the change.`
    : `${pts.toFixed(1)} pts larger with attention free: the rest of the model adds to the change.`;
}

// ---- evidence (ADR-004 decision 7) -----------------------------------------

export const EVIDENCE_LABELS = [
  "No measurable effect on this prompt",
  "Changes the output on this prompt",
  "Specific effect on this prompt",
  "Robust across prompts",
] as const;

export const CAVEAT =
  "An effect shows this feature contributes to the output on this prompt. It does not show it is the only route, or that the model has a single mechanism.";

export function evidenceLevel(result: InterveneResult): number | null {
  return result.evidence ? result.evidence.level : null;
}

export function evidenceLabel(result: InterveneResult): string | null {
  const e = result.evidence;
  if (!e) return null;
  return e.label || EVIDENCE_LABELS[e.level] || `Level ${e.level}`;
}

/** Matched controls beaten and run; null when none ran. */
export function controlsBeaten(result: InterveneResult): { beaten: number; run: number } | null {
  const e = result.evidence;
  const n = e?.controls_run ?? result.controls?.length ?? 0;
  if (!n) return null;
  if (e?.controls_beaten != null) return { beaten: e.controls_beaten, run: n };
  const main = Math.abs(mainRun(result).delta_target_prob);
  const beaten = (result.controls ?? []).filter((c) => main > Math.abs(c.delta_target_prob)).length;
  return { beaten, run: n };
}

/** "The change is larger than 9 of 10 matched controls." */
export function controlsSummary(result: InterveneResult): string | null {
  const c = controlsBeaten(result);
  if (!c) return null;
  if (result.circuit_job_id) return `The change is larger than ${c.beaten} of ${c.run} random sets of ${result.interventions?.length ?? "as many"} other features.`;
  if (c.beaten === c.run) return `The change is larger than ${c.run > 1 ? `all ${c.run}` : "the"} matched control${c.run === 1 ? "" : "s"}.`;
  return `The change is larger than ${c.beaten} of ${c.run} matched control${c.run === 1 ? "" : "s"}.`;
}

/** Highest evidence level among results; null when none carries evidence. */
export function maxEvidenceLevel(results: readonly InterveneResult[]): number | null {
  let best: number | null = null;
  for (const r of results) {
    const l = evidenceLevel(r);
    if (l !== null && (best === null || l > best)) best = l;
  }
  return best;
}

export const SUPPORTED_RULE =
  "\"Supported\" needs at least one intervention in this experiment with a specific effect (evidence level 2: it changes the output, more than 10 matched controls, in the direction the graph predicts). Use \"Inconclusive\" or run the check with controls first.";

/** Why "Supported" is not allowed yet; null when it is. */
export function supportedProblem(results: readonly InterveneResult[]): string | null {
  const best = maxEvidenceLevel(results);
  return best !== null && best >= 2 ? null : SUPPORTED_RULE;
}

// ---- describing changes -----------------------------------------------------

export const featureName = (layer: number, feature: number) => `L${layer}:${feature}`;

/** Group interventions by feature, in first-seen order. */
export function byFeature(ivs: readonly FeatureIntervention[]): { layer: number; feature: number; ivs: FeatureIntervention[] }[] {
  const groups = new Map<string, { layer: number; feature: number; ivs: FeatureIntervention[] }>();
  for (const iv of ivs) {
    const k = featureName(iv.layer, iv.feature);
    const g = groups.get(k) ?? { layer: iv.layer, feature: iv.feature, ivs: [] };
    g.ivs.push(iv);
    groups.set(k, g);
  }
  return [...groups.values()];
}

/** e.g. "L24:16259 suppressed (set to 0) at tokens 2, 4; L20:5 scaled ×2 at token 3". */
export function describeChanges(ivs: readonly FeatureIntervention[]): string {
  if (ivs.length === 0) return "unknown change (saved before changes were recorded)";
  return byFeature(ivs)
    .map((g) => {
      const d = describeIntervention(g.ivs);
      return `${featureName(g.layer, g.feature)} ${d.charAt(0).toLowerCase()}${d.slice(1)}`;
    })
    .join("; ");
}

// ---- combined group ----------------------------------------------------------

/** One feature's configured change, staged to run together with others as one job. */
export interface StagedItem {
  id: string;
  layer: number;
  feature: number;
  interventions: FeatureIntervention[];
  description: string;
}

export function makeStagedItem(id: string, interventions: FeatureIntervention[]): StagedItem {
  const first = interventions[0]!;
  return { id, layer: first.layer, feature: first.feature, interventions, description: describeIntervention(interventions) };
}

/**
 * All staged interventions as one list, sorted by layer then token. When two items change the same feature at
 * the same token, the later one wins and `replaced` counts the dropped ones.
 */
export function groupInterventions(items: readonly StagedItem[]): { interventions: FeatureIntervention[]; replaced: number } {
  const byKey = new Map<string, FeatureIntervention>();
  let replaced = 0;
  for (const item of items) {
    for (const iv of item.interventions) {
      const k = `${iv.layer}:${iv.position}:${iv.feature}`;
      if (byKey.has(k)) replaced++;
      byKey.set(k, iv);
    }
  }
  const interventions = [...byKey.values()].sort((a, b) => a.layer - b.layer || a.position - b.position || a.feature - b.feature);
  return { interventions, replaced };
}

/** Why the group cannot run; null when it can. */
export function groupProblem(items: readonly StagedItem[]): string | null {
  if (items.length === 0) return "Add interventions to the group first (\"Add to group\" in a feature's Intervene section).";
  const n = groupInterventions(items).interventions.length;
  if (n > MAX_INTERVENTIONS) return `The group changes ${n} feature-token pairs; one run accepts at most ${MAX_INTERVENTIONS}.`;
  return null;
}

// ---- history and compare table ---------------------------------------------

export interface ModeCell {
  before: number;
  after: number;
  delta: number;
  kl: number;
}

export interface RunSummary {
  jobId: string;
  createdAt: string;
  changes: string;
  /** The measured token, as shown. */
  target: string | null;
  frozen: ModeCell | null;
  free: ModeCell | null;
  level: number | null;
  levelLabel: string | null;
  outOfRange: boolean;
  controls: { beaten: number; run: number } | null;
  /** The job this one re-ran, if it is a reproduction. */
  reproduces: string | null;
  legacy: boolean;
}

function cell(run: InterventionRun | null): ModeCell | null {
  if (!run) return null;
  return { before: run.target_prob_before, after: run.target_prob_after, delta: run.delta_target_prob, kl: run.kl_divergence };
}

export function summarizeRun(job: Pick<JobInfo, "job_id" | "created_at">, result: InterveneResult): RunSummary {
  const t = measuredToken(result);
  return {
    jobId: job.job_id,
    createdAt: job.created_at,
    changes: describeChanges(result.interventions ?? []),
    target: t ? t.token : null,
    frozen: cell(runOf(result, "frozen")),
    free: cell(runOf(result, "free")),
    level: evidenceLevel(result),
    levelLabel: evidenceLabel(result),
    outOfRange: result.out_of_range ?? (result.applied ?? []).some((a) => a.out_of_range),
    controls: controlsBeaten(result),
    reproduces: result.reproduction?.of_job_id ?? null,
    legacy: isLegacy(result),
  };
}

/** "fixed ▼ -51.0 pts, free ▼ -28.0 pts" for a one-line history entry. */
export function deltaText(s: Pick<RunSummary, "frozen" | "free">): string {
  const parts: string[] = [];
  for (const [name, c] of [["fixed", s.frozen], ["free", s.free]] as const) {
    if (!c) continue;
    parts.push(`${name} ${Number.isFinite(c.delta) ? formatDelta(c.delta) : "?"}`);
  }
  return parts.join(", ");
}

/** "62% → 11%" for a compare-table cell. */
export function cellText(c: ModeCell | null): string {
  if (!c) return "not run";
  if (!Number.isFinite(c.before)) return "-";
  const after = Number.isFinite(c.after) ? formatProb(c.after) : "not in top";
  return `${formatProb(c.before)} → ${after}`;
}

/** Outcome of a Reproduce run, in words. */
export function reproductionText(result: InterveneResult): string | null {
  const r = result.reproduction;
  if (!r) return null;
  const diff = formatDiff(r.max_abs_diff);
  return r.matches
    ? `Reproduced: matches (max difference ${diff}).`
    : `Did not match: probabilities differ by up to ${diff}, more than the allowed ${formatDiff(r.tolerance ?? 1e-4)}. Check that the model, transcoders and settings are the same.`;
}

export function formatDiff(x: number): string {
  if (x === 0) return "0";
  if (Math.abs(x) < 1e-5) return x.toExponential(1);
  if (Math.abs(x) < 1e-4) return x.toFixed(5);
  return String(Number(x.toPrecision(2)));
}
