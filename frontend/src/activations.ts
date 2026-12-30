// Pure helpers for the activation inspector (no React, no fetch), so they can be unit-tested.

import { sortNewestFirst } from "./logic";
import type { ActivationComponent, ActivationDim, ActivationRow, ActivationView, JobInfo } from "./types";

export const TOP_DIMS = 16;

/** Components the inspector offers, in model order within a block. */
export const INSPECTOR_COMPONENTS: readonly { id: ActivationComponent; label: string }[] = [
  { id: "resid_pre", label: "Residual stream (block input)" },
  { id: "resid_mid", label: "Residual stream after attention" },
  { id: "mlp_in", label: "MLP input (normalized)" },
  { id: "mlp_out", label: "MLP output" },
  { id: "attn_out", label: "Attention output" },
];

export interface VectorSummary {
  norm: number;
  mean: number;
  std: number;
  top: ActivationDim[];
}

/** Same statistics the worker computes (aimd.activations.inspect): L2 norm, mean, population std, top-k by |value|. */
export function summarizeVector(values: readonly number[], topK: number = TOP_DIMS): VectorSummary {
  const n = values.length;
  if (n === 0) return { norm: 0, mean: 0, std: 0, top: [] };
  let sum = 0;
  let sq = 0;
  for (const v of values) {
    sum += v;
    sq += v * v;
  }
  const mean = sum / n;
  let varSum = 0;
  for (const v of values) varSum += (v - mean) ** 2;
  const top = values
    .map((value, dim) => ({ dim, value }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value) || a.dim - b.dim)
    .slice(0, topK);
  return { norm: Math.sqrt(sq), mean, std: Math.sqrt(varSum / n), top };
}

/** Rows for one token position, one per layer, ordered by layer. */
export function rowsForPosition(view: ActivationView, position: number): ActivationRow[] {
  return view.rows.filter((r) => r.position === position).sort((a, b) => a.layer - b.layer);
}

export function findRow(view: ActivationView, layer: number, position: number): ActivationRow | undefined {
  return view.rows.find((r) => r.layer === layer && r.position === position);
}

export interface Bar {
  key: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Vertical bar layout for non-negative values (e.g. norms per layer) in a width x height box.
 * Bars are scaled to the largest value; a zero or empty series gives zero-height bars.
 */
export function layoutBars(values: readonly { key: number; value: number }[], width: number, height: number, gap = 2): Bar[] {
  const n = values.length;
  if (n === 0) return [];
  const max = Math.max(...values.map((v) => Math.max(0, v.value)));
  const slot = width / n;
  const w = Math.max(1, slot - gap);
  return values.map((v, i) => {
    const h = max > 0 ? (Math.max(0, v.value) / max) * height : 0;
    return { key: v.key, x: i * slot + (slot - w) / 2, y: height - h, width: w, height: h };
  });
}

/** Width (0..100 %) of each top-dimension bar, relative to the largest |value|. */
export function dimBarPercents(top: readonly ActivationDim[]): number[] {
  const max = Math.max(0, ...top.map((d) => Math.abs(d.value)));
  return top.map((d) => (max > 0 ? (Math.abs(d.value) / max) * 100 : 0));
}

/** The newest succeeded capture_activations job, if any. */
export function latestCaptureJob(jobs: readonly JobInfo[]): JobInfo | undefined {
  return sortNewestFirst(jobs.filter((j) => j.job_type === "capture_activations" && j.status === "succeeded"))[0];
}

/** Compact number formatting for activation statistics. */
export function formatActivation(x: number): string {
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a >= 1000 || a < 0.001) return x.toExponential(2);
  return x.toFixed(a >= 100 ? 1 : a >= 1 ? 3 : 4);
}
