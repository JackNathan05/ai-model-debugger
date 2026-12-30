// Pure logic linking extracted features to the activations they were computed from (PRD Phase 1.2:
// "Preserve the relationship between original activations and extracted features").
//
// A per-layer transcoder at layer L reads the MLP input at layer L (component `mlp_in`, hook
// ln2.hook_normalized) and writes to the MLP output at layer L. So feature (L, f) firing at token
// position p was computed from the `mlp_in` vector at (L, p) of the same forward pass.

import type { ActivationComponent, ActiveFeature, JobInfo } from "./types";
import type { FeatureSummary } from "./features";

/** The Activation inspector's current choice; shared so the Feature explorer can drive it. */
export interface InspectorSelection {
  component: ActivationComponent;
  layer: number | null;
  position: number | null;
}

/** Component a transcoder feature reads from (its encoder input), for most models. The registry says it per feature set (`reads`). */
export const FEATURE_INPUT_COMPONENT: ActivationComponent = "mlp_in";
/** The same in plain words. */
export function inputName(component: ActivationComponent): string {
  return component === "resid_mid" ? "residual stream after attention" : "MLP input";
}
/** Component a transcoder feature writes to (its decoder output). */
export const FEATURE_OUTPUT_COMPONENT: ActivationComponent = "mlp_out";

/** Where the inspector should go to show the vector a feature was computed from at one token. */
export function featureSource(layer: number, position: number, reads: ActivationComponent = FEATURE_INPUT_COMPONENT): InspectorSelection {
  return { component: reads, layer, position };
}

export interface SourcePosition {
  position: number;
  token: string;
  /** The feature's activation at this token. */
  activation: number;
}

/** Every position where the feature fired, in token order, with the token text. */
export function sourcePositions(feature: FeatureSummary, tokens: readonly string[]): SourcePosition[] {
  return [...feature.byPosition.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([position, activation]) => ({ position, token: tokens[position] ?? "", activation }));
}

/** Features active at one (layer, position), strongest first; ties by feature index. */
export function featuresAt(features: readonly ActiveFeature[], layer: number, position: number): ActiveFeature[] {
  return features
    .filter((f) => f.layer === layer && f.position === position)
    .sort((a, b) => b.activation - a.activation || a.feature - b.feature);
}

/** What each side knows about the tokens it was computed on. Missing pieces are simply not compared. */
export interface TokenSide {
  experimentId?: string | null;
  tokenIds?: readonly number[] | null;
  tokens?: readonly string[] | null;
}

export type Alignment = { ok: true } | { ok: false; reason: string };

function sameArray<T>(a: readonly T[], b: readonly T[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i]);
}

/**
 * Can positions in the capture and in the extraction be matched one-to-one? They must come from the same
 * experiment and the same token sequence (input_token_ids, else the token strings). Anything either side
 * does not know is not held against it.
 */
export function checkAlignment(capture: TokenSide, features: TokenSide): Alignment {
  if (capture.experimentId && features.experimentId && capture.experimentId !== features.experimentId) {
    return { ok: false, reason: "The activation capture and the feature extraction belong to different experiments." };
  }
  if (capture.tokenIds && features.tokenIds && capture.tokenIds.length > 0 && features.tokenIds.length > 0) {
    if (!sameArray(capture.tokenIds, features.tokenIds)) {
      return {
        ok: false,
        reason: `The activation capture (${capture.tokenIds.length} tokens) and the feature extraction (${features.tokenIds.length} tokens) used different input token ids, so their positions do not line up.`,
      };
    }
  }
  if (capture.tokens && features.tokens && !sameArray(capture.tokens, features.tokens)) {
    return {
      ok: false,
      reason: `The activation capture (${capture.tokens.length} tokens) and the feature extraction (${features.tokens.length} tokens) have different token lists, so their positions do not line up.`,
    };
  }
  return { ok: true };
}

/** TokenSide for a finished job (experiment id and the input_token_ids it recorded). */
export function jobSide(job: JobInfo | null | undefined, tokens?: readonly string[] | null): TokenSide {
  return { experimentId: job?.experiment_id ?? null, tokenIds: job?.repro?.input_token_ids ?? null, tokens: tokens ?? null };
}
