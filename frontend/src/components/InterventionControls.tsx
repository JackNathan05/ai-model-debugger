// Intervention laboratory (PRD Phase 1.4): change one feature's activation, re-run the model on the same
// prompt, and compare with the unmodified run. Reusable: the Feature explorer and the graph's node details
// can both mount it.

import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { formatActivation } from "../activations";
import {
  MAX_GENERATE_TOKENS,
  baselineTextNote,
  buildInterventions,
  canScale,
  compareTopK,
  describeIntervention,
  explainKl,
  formatDelta,
  formatProb,
  interventionGeneration,
  interventionJobs,
  interventionProblem,
  klSize,
  observedActivation,
  topTokenChanged,
  touchesFeature,
  type InterventionMode,
  type InterventionTarget,
} from "../intervention";
import { displayToken, explainFit, latestGenerateJob, statusLabel } from "../logic";
import type { FitCheckResponse, GenerationSettings, InterveneResult, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";

export type { InterventionTarget } from "../intervention";

export interface InterventionControlsProps {
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** The prompt's tokens, by position (from the extraction or the graph). */
  inputTokens: string[];
  /** The feature to change, where it is active and (for "scale") how strongly. */
  target: InterventionTarget;
  /** Called after a new intervention finishes. */
  onResult?: (job: JobInfo, result: InterveneResult) => void;
}

interface Saved {
  job: JobInfo;
  result: InterveneResult;
}

interface ExperimentContext {
  fit: FitCheckResponse | null;
  fitError: string | null;
  /** The experiment's own generated continuation and its settings (the generation baseline). */
  baselineText: string | null;
  baselineGen: GenerationSettings | null;
  saved: Saved[];
}

// Results never change once a job succeeded, so they are cached across mounts.
const resultCache = new Map<string, InterveneResult>();
const HISTORY_LIMIT = 30;

const MODES: { id: InterventionMode; label: string; help: string }[] = [
  { id: "suppress", label: "Suppress", help: "Set the feature to 0: as if it never fired." },
  { id: "scale", label: "Scale", help: "Multiply the feature's measured activation (2 = twice as strong, 0.5 = half)." },
  { id: "set", label: "Set to value", help: "Set the feature to an exact activation value at the chosen tokens." },
];

const msg = (e: unknown) => (e instanceof ApiError ? e.message : String(e));

async function loadContext(experimentId: string, signal: AbortSignal): Promise<ExperimentContext> {
  const { experiment, jobs } = await api.getExperiment(experimentId, signal);
  const ctx: ExperimentContext = { fit: null, fitError: null, baselineText: null, baselineGen: null, saved: [] };
  const gen = latestGenerateJob(jobs);
  const [fit, base, ...saved] = await Promise.allSettled([
    api.fitCheck({ load: experiment.load, job_type: "intervene" }, signal),
    gen ? api.getJobResult(gen.job_id, signal) : Promise.resolve(null),
    ...interventionJobs(jobs)
      .slice(0, HISTORY_LIMIT)
      .map(async (job): Promise<Saved> => {
        const cached = resultCache.get(job.job_id);
        const result = cached ?? (await api.getIntervention(job.job_id, signal));
        resultCache.set(job.job_id, result);
        return { job, result };
      }),
  ]);
  if (fit.status === "fulfilled") ctx.fit = fit.value;
  else ctx.fitError = msg(fit.reason);
  if (base.status === "fulfilled" && base.value?.kind === "generate") {
    ctx.baselineText = base.value.output_text;
    ctx.baselineGen = gen?.repro?.generation ?? null;
  }
  ctx.saved = saved.flatMap((s) => (s.status === "fulfilled" ? [s.value as Saved] : []));
  return ctx;
}

export function InterventionControls({ experimentId, prompt, inputTokens, target, onResult }: InterventionControlsProps) {
  const targetKey = `${target.layer}:${target.feature}`;
  const [positions, setPositions] = useState<number[]>(target.positions);
  const [mode, setMode] = useState<InterventionMode>("suppress");
  const [multiplier, setMultiplier] = useState("2");
  const [setValue, setSetValue] = useState("0");
  const [freeze, setFreeze] = useState(true);
  const [generate, setGenerate] = useState(false);
  const [genTokens, setGenTokens] = useState<string>("");

  const [ctx, setCtx] = useState<ExperimentContext | null>(null);
  const [ctxError, setCtxError] = useState<unknown>(null);
  const [running, setRunning] = useState(false);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [shownId, setShownId] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  // A different feature: start again from its active tokens.
  useEffect(() => {
    setPositions(target.positions);
    setShownId(null);
    setError(null);
    // target.positions is read only when the feature changes.
  }, [targetKey]);

  useEffect(() => () => abort.current?.abort(), []);

  useEffect(() => {
    const ctl = new AbortController();
    setCtx(null);
    setCtxError(null);
    loadContext(experimentId, ctl.signal)
      .then(setCtx)
      .catch((e) => {
        if (!ctl.signal.aborted) setCtxError(e);
      });
    return () => ctl.abort();
  }, [experimentId]);

  const history = useMemo(
    () => (ctx?.saved ?? []).filter((s) => touchesFeature(s.result, target.layer, target.feature)),
    [ctx, target.layer, target.feature],
  );
  const shown = history.find((s) => s.job.job_id === shownId) ?? null;

  const amount = mode === "scale" ? Number(multiplier) : mode === "set" ? Number(setValue) : 0;
  const choice = { positions, mode, amount };
  const nGen = genTokens === "" ? Math.min(ctx?.baselineGen?.max_new_tokens ?? 16, MAX_GENERATE_TOKENS) : Number(genTokens);
  const scalable = canScale(target, positions);

  let blockReason = interventionProblem(target, choice, inputTokens.length);
  if (!blockReason && generate && (!Number.isInteger(nGen) || nGen < 1 || nGen > MAX_GENERATE_TOKENS)) {
    blockReason = `Number of tokens to generate must be a whole number from 1 to ${MAX_GENERATE_TOKENS}.`;
  }
  if (!blockReason && ctx?.fit && !ctx.fit.fits) {
    const tip = ctx.fit.suggestions[0] ? ` Try: ${ctx.fit.suggestions[0]}.` : "";
    blockReason = `${explainFit(ctx.fit)}${tip}`;
  }

  function togglePosition(p: number) {
    setPositions((ps) => (ps.includes(p) ? ps.filter((x) => x !== p) : [...ps, p].sort((a, b) => a - b)));
  }

  async function run() {
    if (blockReason) return;
    const ctl = new AbortController();
    abort.current = ctl;
    setRunning(true);
    setError(null);
    setPendingJob(null);
    try {
      const out = await api.runIntervene(
        experimentId,
        {
          prompt,
          interventions: buildInterventions(target, choice),
          freeze_attention: freeze,
          generation: generate ? interventionGeneration(nGen, ctx?.baselineGen) : null,
        },
        { signal: ctl.signal, onJob: setPendingJob },
      );
      resultCache.set(out.job.job_id, out.result);
      setCtx((c) => (c ? { ...c, saved: [out, ...c.saved] } : c));
      setShownId(out.job.job_id);
      onResult?.(out.job, out.result);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      abort.current = null;
      setRunning(false);
      setPendingJob(null);
    }
  }

  const active = new Set(target.positions);

  return (
    <div className="intervene" aria-label={`Intervene on feature L${target.layer}:${target.feature}`}>
      <p className="small muted">
        Change this feature's activation and run the model again on the same prompt, to test what the feature actually does.
        This is a real experiment on the model, unlike the estimates in the attribution graph. <Help term="intervention" />
      </p>

      <div className="iv-field">
        <span className="small iv-label">Tokens to change</span>
        <div className="iv-positions" role="group" aria-label="Token positions to change">
          {inputTokens.map((tok, i) => (
            <button
              key={i}
              type="button"
              className={`iv-pos${positions.includes(i) ? " on" : ""}${active.has(i) ? " active" : ""}`}
              aria-pressed={positions.includes(i)}
              onClick={() => togglePosition(i)}
              disabled={running}
              title={`position ${i}: ${JSON.stringify(tok)}${
                observedActivation(target, i) !== null && active.has(i) ? `, activation ${formatActivation(observedActivation(target, i)!)}` : ""
              }`}
            >
              <span className="token-pos">{i}</span> {displayToken(tok)}
            </button>
          ))}
        </div>
        <span className="small muted">
          Underlined tokens are where the feature fires.{" "}
          <button type="button" className="link-btn" onClick={() => setPositions(target.positions)} disabled={running}>
            Reset to those
          </button>
          {" · "}
          <button type="button" className="link-btn" onClick={() => setPositions([])} disabled={running}>
            Clear
          </button>
        </span>
      </div>

      <fieldset className="iv-field iv-modes" disabled={running}>
        <legend className="small iv-label">Change</legend>
        {MODES.map((m) => (
          <label key={m.id} className="small iv-mode" title={m.help}>
            <input type="radio" name={`iv-mode-${targetKey}`} checked={mode === m.id} onChange={() => setMode(m.id)} />
            {m.label}
            {m.id === "scale" && mode === "scale" && (
              <>
                {" ×"}
                <input
                  type="number"
                  step="0.5"
                  min={0}
                  className="iv-num"
                  value={multiplier}
                  onChange={(e) => setMultiplier(e.target.value)}
                  aria-label="Multiplier"
                />
              </>
            )}
            {m.id === "set" && mode === "set" && (
              <input
                type="number"
                step="0.5"
                className="iv-num"
                value={setValue}
                onChange={(e) => setSetValue(e.target.value)}
                aria-label="New activation value"
              />
            )}
          </label>
        ))}
        <span className="small muted">{MODES.find((m) => m.id === mode)?.help}</span>
        {mode === "scale" && !scalable && positions.length > 0 && (
          <span className="small note">The measured activation is not known at every chosen token, so scaling is not possible there.</span>
        )}
      </fieldset>

      <div className="iv-field">
        <label className="small iv-check">
          <input type="checkbox" checked={freeze} onChange={(e) => setFreeze(e.target.checked)} disabled={running} />
          Keep attention fixed <Help term="freezeAttention" />
        </label>
        <label className="small iv-check">
          <input type="checkbox" checked={generate} onChange={(e) => setGenerate(e.target.checked)} disabled={running} />
          Also generate text
          {generate && (
            <>
              {": "}
              <input
                type="number"
                min={1}
                max={MAX_GENERATE_TOKENS}
                className="iv-num"
                value={genTokens === "" ? String(nGen) : genTokens}
                onChange={(e) => setGenTokens(e.target.value)}
                aria-label="Tokens to generate"
              />{" "}
              tokens (always the most likely token, so it is repeatable)
            </>
          )}
        </label>
      </div>

      <div className="run-row">
        <button type="button" className="btn btn-small" onClick={() => void run()} disabled={running || blockReason !== null}>
          {running ? "Running..." : "Run intervention"}
        </button>
        {running && (
          <button type="button" className="btn btn-secondary btn-small" onClick={() => abort.current?.abort()}>
            Stop waiting
          </button>
        )}
        {running && (
          <span className="progress small" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
            {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Intervention progress" />}
          </span>
        )}
      </div>
      {!running && blockReason && <p className="small muted">{blockReason}</p>}
      {!running && ctx?.fitError && <p className="small muted">Memory check unavailable ({ctx.fitError}); the run may still work.</p>}

      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {shown && (
        <InterventionComparison
          result={shown.result}
          baselineText={ctx?.baselineText ?? null}
          baselineGen={ctx?.baselineGen ?? null}
          description={describeIntervention(shown.result.interventions ?? [], target)}
        />
      )}

      {ctxError !== null && <ErrorBox error={ctxError} onDismiss={() => setCtxError(null)} />}
      {history.length > 0 && (
        <div className="iv-history">
          <span className="small iv-label">Previous interventions on this feature</span>
          <ul className="small">
            {history.map((s) => (
              <li key={s.job.job_id}>
                <button
                  type="button"
                  className={`link-btn${s.job.job_id === shownId ? " current" : ""}`}
                  onClick={() => setShownId(s.job.job_id === shownId ? null : s.job.job_id)}
                  aria-pressed={s.job.job_id === shownId}
                >
                  {describeIntervention(s.result.interventions ?? [], target)}
                </button>{" "}
                <span className="muted">
                  {s.result.freeze_attention ? "" : "attention free, "}
                  {klSize(s.result.kl_divergence) === "none" ? "no change" : `${klSize(s.result.kl_divergence)} change`}
                  {topTokenChanged(s.result) && (
                    <>
                      , top token {displayToken(s.result.baseline_top_k[0]!.token)} → {displayToken(s.result.modified_top_k[0]!.token)}
                    </>
                  )}
                  {" · "}
                  {new Date(s.job.created_at).toLocaleString()}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export interface InterventionComparisonProps {
  result: InterveneResult;
  /** The experiment's own generated continuation, if it has one (the text baseline). */
  baselineText?: string | null;
  baselineGen?: GenerationSettings | null;
  /** Short description of what was changed. */
  description?: string;
}

/** Unmodified vs modified next-token probabilities (and generated text), with plain-language summaries. */
export function InterventionComparison({ result, baselineText, baselineGen, description }: InterventionComparisonProps) {
  const rows = compareTopK(result.baseline_top_k, result.modified_top_k);
  const changed = topTokenChanged(result);
  const textNote = result.generated_text != null ? baselineTextNote(baselineGen, result.generation) : null;
  return (
    <div className="iv-result" aria-live="polite">
      <div className="iv-result-head">
        <strong className="small">Result</strong>
        <span className="badge badge-measured" title="Measured by actually running the modified model: a causal test, not an estimate">
          causal test
        </span>
      </div>
      {description && (
        <p className="small">
          {description}
          {result.freeze_attention ? ", attention kept fixed." : ", attention free to change."}
        </p>
      )}
      <p className="small">
        {explainKl(result.kl_divergence)} <Help term="klDivergence" />
      </p>
      {result.baseline_top_k[0] && result.modified_top_k[0] && (
        <p className="small">
          {changed ? (
            <>
              The most likely next token changed from <code>{displayToken(result.baseline_top_k[0].token)}</code> to{" "}
              <code>{displayToken(result.modified_top_k[0].token)}</code>.
            </>
          ) : (
            <>
              The most likely next token is still <code>{displayToken(result.baseline_top_k[0].token)}</code> (
              {formatProb(result.baseline_top_k[0].prob)} → {formatProb(result.modified_top_k[0].prob)}).
            </>
          )}
        </p>
      )}
      <table className="kv small iv-table">
        <thead>
          <tr>
            <th>Next token</th>
            <th title="Probability in the unmodified run">Before</th>
            <th title="Probability with the intervention">After</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.token_id}>
              <td className="mono">{displayToken(r.token)}</td>
              <td className="mono">{r.before === null ? "not in top" : formatProb(r.before)}</td>
              <td className="mono">{r.after === null ? "not in top" : formatProb(r.after)}</td>
              <td className={`mono ${r.delta === null ? "" : r.delta > 0.0005 ? "w-pos" : r.delta < -0.0005 ? "w-neg" : ""}`}>
                {r.delta !== null ? formatDelta(r.delta) : r.before === null ? "new" : "dropped out"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="small muted">"not in top" means outside the top list of that run, so its exact probability was not recorded.</p>
      {result.generated_text != null && (
        <>
          <span className="small iv-label">Generated text</span>
          <table className="kv small iv-table">
            <tbody>
              {baselineText != null && (
                <tr>
                  <td>Original</td>
                  <td className="iv-text">{baselineText}</td>
                </tr>
              )}
              <tr>
                <td>Modified</td>
                <td className="iv-text">{result.generated_text}</td>
              </tr>
            </tbody>
          </table>
          {baselineText == null && <p className="small muted">This experiment has no generated text of its own to compare with.</p>}
          {baselineText != null && textNote && <p className="small muted">{textNote}</p>}
        </>
      )}
    </div>
  );
}
