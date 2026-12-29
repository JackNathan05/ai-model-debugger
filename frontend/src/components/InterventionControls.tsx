// Intervention laboratory (PRD Phase 1.4, ADR-004): change one feature's activation, re-run the model on the
// same prompt, and compare with the unmodified run. Reusable: the Feature explorer and the graph's node details
// both mount it. "Add to group" stages the change for a combined run in the laboratory panel instead.

import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, STOP_JOB, api } from "../api";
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
  interventionJobs,
  interventionProblem,
  observedActivation,
  topTokenChanged,
  touchesFeature,
  type InterventionChoice,
  type InterventionMode,
  type InterventionTarget,
} from "../intervention";
import {
  ATTENTION_CHOICES,
  ATTENTION_LABEL,
  CAVEAT,
  DEFAULT_SETTINGS,
  OUT_OF_RANGE_TEXT,
  buildInterveneParams,
  controlsSummary,
  deltaText,
  describeCompensation,
  evidenceLabel,
  formatBeforeAfter,
  isLegacy,
  mainRun,
  makeStagedItem,
  measuredToken,
  patchSourceExperiments,
  reproductionText,
  resultRuns,
  scaleNote,
  setValueWarning,
  settingsProblem,
  summarizeRun,
  type AttentionChoice,
  type RunSettings,
} from "../lab";
import { displayToken, explainFit, latestGenerateJob, statusLabel } from "../logic";
import type { AttentionMode, FeatureIntervention, FitCheckResponse, GenerationSettings, InterveneResult, JobInfo, TokenProb } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { useLab } from "./labContext";
import { CategoryTag } from "./CategoryTag";
import { Collapsible, MoreOptions } from "./ModeControls";
import { useExploration } from "./modeContext";

export type { InterventionTarget } from "../intervention";

export interface InterventionControlsProps {
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** The prompt's tokens, by position (from the extraction or the graph). */
  inputTokens: string[];
  /** The feature to change, where it is active and (for "scale") how strongly. */
  target: InterventionTarget;
  /** Transcoder set, for the feature's usual range (out-of-range warning). */
  transcoderSetId?: string | null;
  /** Called after a new intervention finishes. */
  onResult?: (job: JobInfo, result: InterveneResult) => void;
}

export interface SavedIntervention {
  job: JobInfo;
  result: InterveneResult;
}

interface ExperimentContext {
  fit: FitCheckResponse | null;
  fitError: string | null;
  /** The experiment's own generated continuation and its settings (the generation baseline). */
  baselineText: string | null;
  baselineGen: GenerationSettings | null;
  /** The experiment's own next-token probabilities. */
  baselineTopK: TokenProb[];
  saved: SavedIntervention[];
}

// ---- shared loaders (cached: results never change once a job succeeded) ----

const resultCache = new Map<string, InterveneResult>();
const HISTORY_LIMIT = 30;

export async function loadInterventionResult(jobId: string, signal?: AbortSignal): Promise<InterveneResult> {
  const cached = resultCache.get(jobId);
  if (cached) return cached;
  const result = await api.getIntervention(jobId, signal);
  resultCache.set(jobId, result);
  return result;
}

export function rememberIntervention(jobId: string, result: InterveneResult): void {
  resultCache.set(jobId, result);
}

/** The newest succeeded intervention jobs of an experiment, with their results (failed fetches skipped). */
export async function loadSavedInterventions(jobs: readonly JobInfo[], signal?: AbortSignal, limit = HISTORY_LIMIT): Promise<SavedIntervention[]> {
  const settled = await Promise.allSettled(
    interventionJobs(jobs)
      .slice(0, limit)
      .map(async (job) => ({ job, result: await loadInterventionResult(job.job_id, signal) })),
  );
  return settled.flatMap((s) => (s.status === "fulfilled" ? [s.value] : []));
}

const dictMax = new Map<string, Promise<number | null>>();

/** The feature's maximum activation on the dictionary corpus; null when unknown. */
export function featureReferenceMax(setId: string, layer: number, feature: number): Promise<number | null> {
  const k = `${setId}/${layer}/${feature}`;
  let p = dictMax.get(k);
  if (!p) {
    p = api
      .getDictionaryFeature(setId, layer, feature)
      .then((d) => (Number.isFinite(d.max_activation) ? d.max_activation : null))
      .catch(() => {
        dictMax.delete(k);
        return null;
      });
    dictMax.set(k, p);
  }
  return p;
}

const tokenCache = new Map<string, Promise<string[] | null>>();

/** Another experiment's prompt tokens (from its generate result), or null when it has none. */
function experimentTokens(experimentId: string): Promise<string[] | null> {
  let p = tokenCache.get(experimentId);
  if (!p) {
    p = api
      .getExperiment(experimentId)
      .then(async ({ jobs }) => {
        const gen = latestGenerateJob(jobs);
        if (!gen) return null;
        const r = await api.getJobResult(gen.job_id);
        return r.kind === "generate" ? r.input_tokens : null;
      })
      .catch(() => {
        tokenCache.delete(experimentId);
        return null;
      });
    tokenCache.set(experimentId, p);
  }
  return p;
}

const OPS: { id: InterventionMode; label: string; help: string }[] = [
  { id: "suppress", label: "Suppress", help: "Set the feature to 0: as if it never fired." },
  { id: "scale", label: "Scale", help: "Multiply the feature's measured activation (2 = twice as strong, 0.5 = half)." },
  { id: "set", label: "Set to value", help: "Set the feature to an exact activation value at the chosen tokens." },
  {
    id: "patch",
    label: "Patch from…",
    help: "Copy this feature's activation from another token (of this prompt or of another experiment's prompt) onto the chosen tokens.",
  },
];

const msg = (e: unknown) => (e instanceof ApiError ? e.message : String(e));

async function loadContext(experimentId: string, signal: AbortSignal): Promise<ExperimentContext> {
  const { experiment, jobs } = await api.getExperiment(experimentId, signal);
  const ctx: ExperimentContext = { fit: null, fitError: null, baselineText: null, baselineGen: null, baselineTopK: [], saved: [] };
  const gen = latestGenerateJob(jobs);
  const [fit, base, saved] = await Promise.allSettled([
    api.fitCheck({ load: experiment.load, job_type: "intervene" }, signal),
    gen ? api.getJobResult(gen.job_id, signal) : Promise.resolve(null),
    loadSavedInterventions(jobs, signal),
  ]);
  if (fit.status === "fulfilled") ctx.fit = fit.value;
  else ctx.fitError = msg(fit.reason);
  if (base.status === "fulfilled" && base.value?.kind === "generate") {
    ctx.baselineText = base.value.output_text;
    ctx.baselineGen = gen?.repro?.generation ?? null;
    ctx.baselineTopK = base.value.next_token_top_k;
  }
  if (saved.status === "fulfilled") ctx.saved = saved.value;
  return ctx;
}

// ---- run settings (shared with the laboratory panel) -----------------------

/** Attention modes, matched controls, measured token and generated text. */
export function RunSettingsFields({
  settings,
  onChange,
  baselineTopK,
  disabled,
  idPrefix,
}: {
  settings: RunSettings;
  onChange: (s: RunSettings) => void;
  baselineTopK: readonly TokenProb[];
  disabled?: boolean;
  idPrefix: string;
}) {
  const exploration = useExploration();
  const set = (patch: Partial<RunSettings>) => onChange({ ...settings, ...patch });
  const targetId = settings.targetTokenId ?? baselineTopK[0]?.token_id ?? null;
  const targetIdx = baselineTopK.findIndex((t) => t.token_id === targetId);
  const target = targetIdx >= 0 ? baselineTopK[targetIdx] : undefined;
  const changed =
    settings.attention !== DEFAULT_SETTINGS.attention ||
    settings.controls !== DEFAULT_SETTINGS.controls ||
    settings.targetTokenId !== null ||
    settings.generate !== DEFAULT_SETTINGS.generate;
  return (
    <>
      {exploration && (
        <p className="small muted iv-settings-summary">
          Attention: {ATTENTION_CHOICES.find((c) => c.id === settings.attention)?.label ?? settings.attention}
          {" · "}
          {settings.controls ? "compared with 10 similar features" : "no comparisons (no evidence level 2)"}
          {" · "}
          {target ? (
            <>
              measuring <code>{displayToken(target.token)}</code>
              {targetIdx === 0 ? " (the most likely next token)" : ""}
            </>
          ) : (
            "measuring the most likely next token"
          )}
          {settings.generate && " · also generating text"}
        </p>
      )}
      <MoreOptions summary="More options: attention, comparisons, measured token, text" openInitially={changed}>
      <div className="iv-field">
        <span className="small iv-label">
          Attention <Help term="attentionModes" />
        </span>
        <div className="iv-mode small" role="radiogroup" aria-label="Attention mode">
          {ATTENTION_CHOICES.map((c) => (
            <label key={c.id} className="iv-mode">
              <input
                type="radio"
                name={`${idPrefix}-attn`}
                checked={settings.attention === c.id}
                onChange={() => set({ attention: c.id as AttentionChoice })}
                disabled={disabled}
              />
              {c.label}
            </label>
          ))}
        </div>
        {settings.attention === "both" && (
          <span className="small muted">Runs twice. The gap between the two shows how much the rest of the model compensates.</span>
        )}
      </div>

      <div className="iv-field">
        <label className="small iv-check">
          <input type="checkbox" checked={settings.controls} onChange={(e) => set({ controls: e.target.checked })} disabled={disabled} />
          Compare with 10 similar features at the same word <Help term="matchedControls" />
        </label>
        {baselineTopK.length > 0 && (
          <label className="small iv-check">
            Measure the change in
            <select
              value={targetId ?? ""}
              onChange={(e) => set({ targetTokenId: Number(e.target.value) })}
              disabled={disabled}
              aria-label="Token whose probability change is measured"
            >
              {baselineTopK.map((t, i) => (
                <option key={t.token_id} value={t.token_id}>
                  {displayToken(t.token)} ({formatProb(t.prob)}){i === 0 ? ", most likely" : ""}
                </option>
              ))}
            </select>
            <Help term="targetToken" />
          </label>
        )}
        <label className="small iv-check">
          <input type="checkbox" checked={settings.generate} onChange={(e) => set({ generate: e.target.checked })} disabled={disabled} />
          Also generate text
          {settings.generate && (
            <>
              {": "}
              <input
                type="number"
                min={1}
                max={MAX_GENERATE_TOKENS}
                className="iv-num"
                value={Number.isNaN(settings.genTokens) ? "" : settings.genTokens}
                onChange={(e) => set({ genTokens: e.target.valueAsNumber })}
                aria-label="Tokens to generate"
                disabled={disabled}
              />{" "}
              tokens
            </>
          )}
        </label>
        {settings.generate && (
          <span className="small muted">
            {settings.attention === "frozen"
              ? "Text is generated with attention fixed, which is very slow (about 25 s per token on the dev GPU). "
              : "Text is generated in the attention-free mode only, because generating with attention fixed is very slow. "}
            Always the most likely token, so it is repeatable. The change applies to the prompt tokens only, never to generated ones.
          </span>
        )}
      </div>
      </MoreOptions>
    </>
  );
}

// ---- patch source -----------------------------------------------------------

type PatchFrom = "prompt" | "experiment";

function PatchSourceFields({
  experimentId,
  target,
  inputTokens,
  from,
  setFrom,
  position,
  setPosition,
  sourceExp,
  setSourceExp,
  disabled,
}: {
  experimentId: string;
  target: InterventionTarget;
  inputTokens: string[];
  from: PatchFrom;
  setFrom: (f: PatchFrom) => void;
  position: string;
  setPosition: (p: string) => void;
  sourceExp: string;
  setSourceExp: (id: string) => void;
  disabled: boolean;
}) {
  const lab = useLab();
  const current = lab?.experiment ?? lab?.experiments.find((e) => e.id === experimentId) ?? null;
  const sources = useMemo(
    () => (current && lab ? patchSourceExperiments(lab.experiments, current) : []),
    [current, lab],
  );
  const [srcTokens, setSrcTokens] = useState<string[] | null>(null);
  const [loadingTokens, setLoadingTokens] = useState(false);

  useEffect(() => {
    setSrcTokens(null);
    if (from !== "experiment" || !sourceExp) return;
    let live = true;
    setLoadingTokens(true);
    void experimentTokens(sourceExp).then((t) => {
      if (!live) return;
      setSrcTokens(t);
      setLoadingTokens(false);
    });
    return () => {
      live = false;
    };
  }, [from, sourceExp]);

  const tokenSelect = (tokens: string[], withActivation: boolean) => (
    <select value={position} onChange={(e) => setPosition(e.target.value)} disabled={disabled} aria-label="Token to copy the value from">
      <option value="">choose a token…</option>
      {tokens.map((t, i) => {
        const a = withActivation ? observedActivation(target, i) : null;
        return (
          <option key={i} value={i}>
            {i} {displayToken(t)}
            {withActivation ? (a !== null && target.activations?.[i] !== undefined ? ` (activation ${formatActivation(a)})` : " (not active)") : ""}
          </option>
        );
      })}
    </select>
  );

  return (
    <div className="iv-patch small">
      <label className="iv-mode">
        <input type="radio" name={`patch-from-${target.layer}-${target.feature}`} checked={from === "prompt"} onChange={() => setFrom("prompt")} disabled={disabled} />
        Another token of this prompt:
        {from === "prompt" && tokenSelect(inputTokens, true)}
      </label>
      <label className="iv-mode">
        <input
          type="radio"
          name={`patch-from-${target.layer}-${target.feature}`}
          checked={from === "experiment"}
          onChange={() => setFrom("experiment")}
          disabled={disabled || sources.length === 0}
        />
        Another experiment
        {sources.length === 0 && <span className="muted"> (none with the same model and transcoder set)</span>}
      </label>
      {from === "experiment" && (
        <div className="iv-patch-exp">
          <select
            value={sourceExp}
            onChange={(e) => {
              setSourceExp(e.target.value);
              setPosition("");
            }}
            disabled={disabled}
            aria-label="Experiment to copy the value from"
          >
            <option value="">choose an experiment…</option>
            {sources.map((e) => (
              <option key={e.id} value={e.id}>
                {e.title || e.prompt.slice(0, 60)}
              </option>
            ))}
          </select>
          {sourceExp &&
            (loadingTokens ? (
              <span className="muted">Loading its tokens…</span>
            ) : srcTokens ? (
              tokenSelect(srcTokens, false)
            ) : (
              <>
                token position{" "}
                <input
                  type="number"
                  min={0}
                  step={1}
                  className="iv-num"
                  value={position}
                  onChange={(e) => setPosition(e.target.value)}
                  aria-label="Token position in the other experiment"
                  disabled={disabled}
                />
              </>
            ))}
        </div>
      )}
      <span className="muted">
        The feature gets the value it has at that token instead: "what if this token looked like that one, for this feature only?"
        The worker reads the value in the same run. <Help term="patch" />
      </span>
    </div>
  );
}

// ---- the controls -------------------------------------------------------------

export function InterventionControls({ experimentId, prompt, inputTokens, target, transcoderSetId, onResult }: InterventionControlsProps) {
  const lab = useLab();
  const targetKey = `${target.layer}:${target.feature}`;
  const [positions, setPositions] = useState<number[]>(target.positions);
  const [mode, setMode] = useState<InterventionMode>("suppress");
  const [multiplier, setMultiplier] = useState("2");
  const [setValue, setSetValue] = useState("0");
  const [patchFrom, setPatchFrom] = useState<PatchFrom>("prompt");
  const [patchPos, setPatchPos] = useState("");
  const [patchExp, setPatchExp] = useState("");
  const [settings, setSettings] = useState<RunSettings>(DEFAULT_SETTINGS);
  const [refMax, setRefMax] = useState<number | null>(null);

  const [ctx, setCtx] = useState<ExperimentContext | null>(null);
  const [ctxError, setCtxError] = useState<unknown>(null);
  const [running, setRunning] = useState(false);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [shownId, setShownId] = useState<string | null>(null);
  const [stagedNote, setStagedNote] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  // A different feature: start again from its active tokens.
  useEffect(() => {
    setPositions(target.positions);
    setShownId(null);
    setError(null);
    setStagedNote(null);
    // target.positions is read only when the feature changes.
  }, [targetKey]);

  useEffect(() => () => abort.current?.abort(), []);

  useEffect(() => {
    setRefMax(null);
    if (!transcoderSetId) return;
    let live = true;
    void featureReferenceMax(transcoderSetId, target.layer, target.feature).then((m) => {
      if (live) setRefMax(m);
    });
    return () => {
      live = false;
    };
  }, [transcoderSetId, target.layer, target.feature]);

  const historyVersion = lab?.historyVersion ?? 0;
  const loadedFor = useRef<string | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    // Reloads after other runs keep showing the old list meanwhile.
    if (loadedFor.current !== experimentId) {
      setCtx(null);
      setCtxError(null);
    }
    loadContext(experimentId, ctl.signal)
      .then((c) => {
        loadedFor.current = experimentId;
        setCtx(c);
        if (c.baselineGen) {
          const n = Math.min(c.baselineGen.max_new_tokens, MAX_GENERATE_TOKENS);
          setSettings((s) => (s.genTokens === DEFAULT_SETTINGS.genTokens ? { ...s, genTokens: n } : s));
        }
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setCtxError(e);
      });
    return () => ctl.abort();
  }, [experimentId, historyVersion]);

  const history = useMemo(
    () => (ctx?.saved ?? []).filter((s) => touchesFeature(s.result, target.layer, target.feature)),
    [ctx, target.layer, target.feature],
  );
  const shown = history.find((s) => s.job.job_id === shownId) ?? null;

  const amount = mode === "scale" ? Number(multiplier) : mode === "set" ? Number(setValue) : 0;
  const patchPosition = patchPos === "" ? NaN : Number(patchPos);
  const choice: InterventionChoice = {
    positions,
    mode,
    amount,
    source: mode === "patch" ? { experiment_id: patchFrom === "experiment" ? patchExp || null : null, position: patchPosition } : null,
  };
  const scalable = canScale(target, positions);

  let problem = interventionProblem(target, choice, inputTokens.length);
  if (!problem && mode === "patch" && patchFrom === "experiment" && !patchExp) problem = "Choose the experiment to copy the value from.";
  let blockReason = problem ?? settingsProblem(settings, MAX_GENERATE_TOKENS);
  if (!blockReason && ctx?.fit && !ctx.fit.fits) {
    const tip = ctx.fit.suggestions[0] ? ` Try: ${ctx.fit.suggestions[0]}.` : "";
    blockReason = `${explainFit(ctx.fit)}${tip}`;
  }
  const oodWarning = mode === "set" ? setValueWarning(amount, refMax) : null;
  const silentNote = mode === "scale" && scalable && Number.isFinite(amount) ? scaleNote(target, positions, amount) : null;

  function togglePosition(p: number) {
    setPositions((ps) => (ps.includes(p) ? ps.filter((x) => x !== p) : [...ps, p].sort((a, b) => a - b)));
  }

  function addToGroup() {
    if (problem || !lab) return;
    const ivs = buildInterventions(target, choice);
    lab.stage(makeStagedItem(`${targetKey}:${Date.now()}`, ivs));
    setStagedNote(`Added to the group: ${describeIntervention(ivs)}. Run the group in the Intervention laboratory below.`);
  }

  async function run() {
    if (blockReason) return;
    const ctl = new AbortController();
    abort.current = ctl;
    setRunning(true);
    setError(null);
    setPendingJob(null);
    setStagedNote(null);
    try {
      const params = buildInterveneParams(
        prompt,
        buildInterventions(target, choice),
        { ...settings, targetTokenId: settings.targetTokenId ?? lab?.baselineTopK[0]?.token_id ?? ctx?.baselineTopK[0]?.token_id ?? null },
        ctx?.baselineGen,
      );
      const out = await api.runIntervene(experimentId, params, { signal: ctl.signal, onJob: setPendingJob });
      rememberIntervention(out.job.job_id, out.result);
      setCtx((c) => (c ? { ...c, saved: [out, ...c.saved] } : c));
      setShownId(out.job.job_id);
      onResult?.(out.job, out.result);
      lab?.notifyRun(out.job, out.result);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      abort.current = null;
      setRunning(false);
      setPendingJob(null);
    }
  }

  const active = new Set(target.positions);

  const opRadio = (m: (typeof OPS)[number]) => (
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
  );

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
        {OPS.filter((m) => m.id === "suppress").map(opRadio)}
        <MoreOptions summary="More options: scale, set to a value, patch" openInitially={mode !== "suppress"}>
          {OPS.filter((m) => m.id !== "suppress").map(opRadio)}
        </MoreOptions>
        <span className="small muted">{OPS.find((m) => m.id === mode)?.help}</span>
        {mode === "set" && refMax !== null && (
          <span className="small muted">
            On the reference text this feature reaches up to {formatActivation(refMax)}. <Help term="outOfRange" />
          </span>
        )}
        {oodWarning && <span className="small note">{oodWarning}</span>}
        {mode === "scale" && !scalable && positions.length > 0 && (
          <span className="small note">The measured activation is not known at every chosen token, so scaling is not possible there.</span>
        )}
        {silentNote && <span className="small note">{silentNote}</span>}
        {mode === "patch" && (
          <PatchSourceFields
            experimentId={experimentId}
            target={target}
            inputTokens={inputTokens}
            from={patchFrom}
            setFrom={(f) => {
              setPatchFrom(f);
              setPatchPos("");
            }}
            position={patchPos}
            setPosition={setPatchPos}
            sourceExp={patchExp}
            setSourceExp={setPatchExp}
            disabled={running}
          />
        )}
      </fieldset>

      <RunSettingsFields
        settings={settings}
        onChange={setSettings}
        baselineTopK={lab?.baselineTopK.length ? lab.baselineTopK : (ctx?.baselineTopK ?? [])}
        disabled={running}
        idPrefix={`iv-${targetKey}`}
      />

      <div className="run-row">
        <button type="button" className="btn btn-small" onClick={() => void run()} disabled={running || blockReason !== null}>
          {running ? "Running..." : "Run intervention"}
        </button>
        {lab && (
          <button
            type="button"
            className="btn btn-secondary btn-small"
            onClick={addToGroup}
            disabled={running || problem !== null}
            title="Stage this change and run it together with others as one combined intervention"
          >
            Add to group{lab.staged.length > 0 ? ` (${lab.staged.length} staged)` : ""}
          </button>
        )}
        {running && (
          <button type="button" className="btn btn-secondary btn-small" onClick={() => abort.current?.abort(STOP_JOB)}>
            Stop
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
      {!running && settings.attention !== "free" && !blockReason && (
        <p className="small muted">With attention fixed, a run takes about 25 s on the dev GPU; attention free takes about 1 s.</p>
      )}
      {!running && ctx?.fitError && <p className="small muted">Memory check unavailable ({ctx.fitError}); the run may still work.</p>}
      {stagedNote && <p className="small">{stagedNote}</p>}

      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {shown && (
        <InterventionComparison
          jobId={shown.job.job_id}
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
            {history.map((s) => {
              const sum = summarizeRun(s.job, s.result);
              return (
                <li key={s.job.job_id}>
                  <button
                    type="button"
                    className={`link-btn${s.job.job_id === shownId ? " current" : ""}`}
                    onClick={() => setShownId(s.job.job_id === shownId ? null : s.job.job_id)}
                    aria-pressed={s.job.job_id === shownId}
                  >
                    {describeIntervention((s.result.interventions ?? []).filter((iv) => iv.layer === target.layer && iv.feature === target.feature), target)}
                  </button>{" "}
                  {(s.result.interventions ?? []).some((iv) => iv.layer !== target.layer || iv.feature !== target.feature) && (
                    <span className="muted">(with other features) </span>
                  )}
                  <EvidenceBadge result={s.result} />{" "}
                  <span className="muted">
                    {sum.legacy ? (
                      <>
                        {s.result.freeze_attention ? "" : "attention free, "}
                        {topTokenChanged(s.result) && (
                          <>
                            top token {displayToken(s.result.baseline_top_k[0]!.token)} → {displayToken(s.result.modified_top_k[0]!.token)},{" "}
                          </>
                        )}
                      </>
                    ) : (
                      <>{sum.target !== null && `${displayToken(sum.target)}: ${deltaText(sum)}, `}</>
                    )}
                    {new Date(s.job.created_at).toLocaleString()}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}

// ---- result display -------------------------------------------------------------

/** Evidence level as a coloured badge; nothing for results saved before evidence existed. */
export function EvidenceBadge({ result }: { result: InterveneResult }) {
  const label = evidenceLabel(result);
  if (label === null || !result.evidence) return null;
  return (
    <span className={`badge badge-ev badge-ev-${result.evidence.level}`} title={`Evidence level ${result.evidence.level}: ${label}`}>
      evidence {result.evidence.level}
    </span>
  );
}

export interface InterventionComparisonProps {
  result: InterveneResult;
  /** The saved job, for "Reproduce". */
  jobId?: string;
  /** The experiment's own generated continuation, if it has one (the text baseline). */
  baselineText?: string | null;
  baselineGen?: GenerationSettings | null;
  /** Short description of what was changed. */
  description?: string;
}

export function opText(iv: FeatureIntervention): string {
  switch (iv.op) {
    case "suppress":
      return "suppress";
    case "scale":
      return `scale ×${iv.scale ?? "?"}`;
    case "set":
      return `set to ${iv.value}`;
    case "patch":
      return iv.source ? `patch from token ${iv.source.position}${iv.source.experiment_id ? " of another experiment" : ""}` : "patch";
    default:
      return iv.value === 0 ? "set to 0" : `set to ${iv.value}`;
  }
}

/** Unmodified vs modified run(s), with evidence, controls and plain-language summaries. */
export function InterventionComparison({ result, jobId, baselineText, baselineGen, description }: InterventionComparisonProps) {
  const lab = useLab();
  const exploration = useExploration();
  const runs = resultRuns(result);
  const legacy = isLegacy(result);
  const main = mainRun(result);
  const [topMode, setTopMode] = useState<AttentionMode>(main.mode);
  const topRun = runs.find((r) => r.mode === topMode) ?? main;
  const rows = compareTopK(topRun.baseline_top_k, topRun.modified_top_k);
  const changed = topTokenChanged(topRun);
  const generated = runs.filter((r) => r.generated_text != null);
  const textNote = generated.length > 0 ? baselineTextNote(baselineGen, result.generation) : null;
  const token = measuredToken(result);
  const comp = describeCompensation(result);
  const controls = controlsSummary(result);
  const changes = main.changed_features ?? [];

  const [repro, setRepro] = useState<{ running: boolean; job: JobInfo | null; result: InterveneResult | null; error: unknown }>({
    running: false,
    job: null,
    result: null,
    error: null,
  });
  const reproAbort = useRef<AbortController | null>(null);
  useEffect(() => () => reproAbort.current?.abort(), []);

  async function reproduce() {
    if (!jobId) return;
    const ctl = new AbortController();
    reproAbort.current = ctl;
    setRepro({ running: true, job: null, result: null, error: null });
    try {
      const out = await api.runReproduce(jobId, { signal: ctl.signal, onJob: (job) => setRepro((r) => ({ ...r, job })) });
      rememberIntervention(out.job.job_id, out.result);
      setRepro({ running: false, job: out.job, result: out.result, error: null });
      lab?.notifyRun(out.job, out.result);
    } catch (e) {
      setRepro({ running: false, job: null, result: null, error: e instanceof ApiError && e.code === "aborted" ? null : e });
    } finally {
      reproAbort.current = null;
    }
  }

  const ownRepro = reproductionText(result);
  const newRepro = repro.result ? reproductionText(repro.result) : null;

  // Exploration: evidence and the plain summary first, the tables collapsed. Research: everything expanded, as
  // before. The parts are plain elements (no state of their own), so reordering them keeps nothing stale.
  if (exploration) {
    return (
      <div className="iv-result" aria-live="polite">
      <div className="iv-result-head">
        <strong className="small">Result</strong>
        <CategoryTag category="observed" />
        <EvidenceBadge result={result} />
        {result.out_of_range && (
          <span className="badge badge-ood" title={`At least one value is ${OUT_OF_RANGE_TEXT}`}>
            out of range
          </span>
        )}
      </div>
      {description && (
        <p className="small">
          {description}
          {legacy ? (result.freeze_attention ? ", attention kept fixed." : ", attention free to change.") : "."}
        </p>
      )}

      {result.evidence && (
        <div className={`iv-evidence iv-evidence-${result.evidence.level}`}>
          <p className="small">
            <strong>{evidenceLabel(result)}</strong> (evidence level {result.evidence.level} of 3) <Help term="evidence" />
          </p>
          {result.evidence.reasons.length > 0 && (
            <ul className="small">
              {result.evidence.reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {topRun.baseline_top_k[0] && topRun.modified_top_k[0] && (
        <p className="small">
          {changed ? (
            <>
              The most likely next token changed from <code>{displayToken(topRun.baseline_top_k[0].token)}</code> to{" "}
              <code>{displayToken(topRun.modified_top_k[0].token)}</code>.
            </>
          ) : (
            <>
              The most likely next token is still <code>{displayToken(topRun.baseline_top_k[0].token)}</code> (
              {formatProb(topRun.baseline_top_k[0].prob)} → {formatProb(topRun.modified_top_k[0].prob)}).
            </>
          )}
        </p>
      )}
      <p className="small">
        {legacy ? "" : `${ATTENTION_LABEL[topRun.mode]}: `}
        {explainKl(topRun.kl_divergence)} <Help term="klDivergence" />
      </p>
      {comp && (
        <p className="small">
          <strong>How much the rest of the model compensates:</strong> {comp} <Help term="attentionModes" />
        </p>
      )}
      {(controls || result.controls_note) && (
        <p className="small">
          {controls} {result.controls_note && <span className="muted">{result.controls_note}</span>} <Help term="matchedControls" />
        </p>
      )}

      {result.out_of_range && (
        <p className="small note">At least one changed value is {OUT_OF_RANGE_TEXT}. <Help term="outOfRange" /></p>
      )}
      {generated.length > 0 && (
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
              {generated.map((r) => (
                <tr key={r.mode}>
                  <td>{legacy ? "Modified" : `With the intervention (${ATTENTION_LABEL[r.mode].toLowerCase()})`}</td>
                  <td className="iv-text">{r.generated_text}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">The modified text was generated with the intervention applied; the model never produced it on its own.</p>
          {baselineText == null && <p className="small muted">This experiment has no generated text of its own to compare with.</p>}
          {baselineText != null && textNote && <p className="small muted">{textNote}</p>}
        </>
      )}

      <p className="small iv-caveat">{CAVEAT}</p>
      <Collapsible summary="Tables: probabilities per attention mode, KL, applied values, changed features">
      {!legacy && token && (
        <>
          <table className="kv small iv-table iv-modes-table">
            <thead>
              <tr>
                <th>
                  <code>{displayToken(token.token)}</code>
                </th>
                {runs.map((r) => (
                  <th key={r.mode}>{ATTENTION_LABEL[r.mode]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Probability before → after</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {formatBeforeAfter(r)}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Next-token change (KL)</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {r.kl_divergence < 0.001 ? r.kl_divergence.toExponential(1) : r.kl_divergence.toFixed(3)}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Most likely next token</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {displayToken(r.baseline_top_k[0]?.token ?? "?")} → {displayToken(r.modified_top_k[0]?.token ?? "?")}
                  </td>
                ))}
              </tr>
              {runs.some((r) => r.seconds != null) && (
                <tr>
                  <td>Time</td>
                  {runs.map((r) => (
                    <td key={r.mode} className="mono">
                      {r.seconds != null ? `${r.seconds.toFixed(1)} s` : "-"}
                    </td>
                  ))}
                </tr>
              )}
            </tbody>
          </table>
        </>
      )}

      {runs.length > 1 && (
        <div className="iv-mode small" role="group" aria-label="Which run's next tokens to list">
          Next tokens for:
          {runs.map((r) => (
            <button
              key={r.mode}
              type="button"
              className={`link-btn${r.mode === topRun.mode ? " current" : ""}`}
              aria-pressed={r.mode === topRun.mode}
              onClick={() => setTopMode(r.mode)}
            >
              {ATTENTION_LABEL[r.mode]}
            </button>
          ))}
        </div>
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

      {result.applied && result.applied.length > 0 && (
        <>
          <span className="small iv-label">What was changed</span>
          <table className="kv small iv-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Where</th>
                <th>Change</th>
                <th title="Activation measured in the unmodified run">Original</th>
                <th title="The value actually applied">New</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {result.applied.map((a, i) => (
                <tr key={i}>
                  <td className="mono">
                    L{a.intervention.layer}:{a.intervention.feature}
                  </td>
                  <td>{a.location}</td>
                  <td>{opText(a.intervention)}</td>
                  <td className="mono">{formatActivation(a.original_activation)}</td>
                  <td className="mono">{formatActivation(a.intervention.value)}</td>
                  <td>
                    {a.out_of_range && (
                      <span
                        className="badge badge-ood"
                        title={`${OUT_OF_RANGE_TEXT}${a.reference_max != null ? ` (largest on reference text: ${formatActivation(a.reference_max)})` : ""}`}
                      >
                        out of range
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {changes.length > 0 && (
        <details className="small">
          <summary>
            Features downstream that changed most ({ATTENTION_LABEL[main.mode].toLowerCase()}, {changes.length})
          </summary>
          <table className="kv small iv-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Token</th>
                <th>Before → after</th>
              </tr>
            </thead>
            <tbody>
              {changes.slice(0, 20).map((c) => (
                <tr key={`${c.layer}:${c.position}:${c.feature}`}>
                  <td className="mono">
                    {lab?.openFeature ? (
                      <button type="button" className="link-btn mono" onClick={() => lab.openFeature!(c.layer, c.feature)} title="Open in the Feature explorer">
                        L{c.layer}:{c.feature}
                      </button>
                    ) : (
                      `L${c.layer}:${c.feature}`
                    )}
                  </td>
                  <td className="mono">{c.position}</td>
                  <td className={`mono ${c.after > c.before ? "w-pos" : c.after < c.before ? "w-neg" : ""}`}>
                    {formatActivation(c.before)} → {formatActivation(c.after)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}

      </Collapsible>
      {ownRepro && <p className={`small ${result.reproduction?.matches ? "iv-repro-ok" : "note"}`}>{ownRepro}</p>}
      {jobId && (
        <div className="run-row">
          <button
            type="button"
            className="btn btn-secondary btn-small"
            onClick={() => void reproduce()}
            disabled={repro.running}
            title="Run the same intervention again and check the probabilities come out the same"
          >
            {repro.running ? "Reproducing..." : "Reproduce"}
          </button>
          <Help term="reproduce" />
          {repro.running && (
            <span className="progress small" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              {repro.job ? statusLabel(repro.job) : "Submitting..."}
              <button type="button" className="link-btn" onClick={() => reproAbort.current?.abort(STOP_JOB)}>
                Stop
              </button>
            </span>
          )}
          {newRepro && <span className={`small ${repro.result?.reproduction?.matches ? "iv-repro-ok" : "note"}`}>{newRepro}</span>}
        </div>
      )}
      {repro.error !== null && <ErrorBox error={repro.error} onDismiss={() => setRepro((r) => ({ ...r, error: null }))} />}
      </div>
    );
  }

  return (
    <div className="iv-result" aria-live="polite">
      <div className="iv-result-head">
        <strong className="small">Result</strong>
        <CategoryTag category="observed" />
        <EvidenceBadge result={result} />
        {result.out_of_range && (
          <span className="badge badge-ood" title={`At least one value is ${OUT_OF_RANGE_TEXT}`}>
            out of range
          </span>
        )}
      </div>
      {description && (
        <p className="small">
          {description}
          {legacy ? (result.freeze_attention ? ", attention kept fixed." : ", attention free to change.") : "."}
        </p>
      )}

      {result.evidence && (
        <div className={`iv-evidence iv-evidence-${result.evidence.level}`}>
          <p className="small">
            <strong>{evidenceLabel(result)}</strong> (evidence level {result.evidence.level} of 3) <Help term="evidence" />
          </p>
          {result.evidence.reasons.length > 0 && (
            <ul className="small">
              {result.evidence.reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {!legacy && token && (
        <>
          <table className="kv small iv-table iv-modes-table">
            <thead>
              <tr>
                <th>
                  <code>{displayToken(token.token)}</code>
                </th>
                {runs.map((r) => (
                  <th key={r.mode}>{ATTENTION_LABEL[r.mode]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Probability before → after</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {formatBeforeAfter(r)}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Next-token change (KL)</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {r.kl_divergence < 0.001 ? r.kl_divergence.toExponential(1) : r.kl_divergence.toFixed(3)}
                  </td>
                ))}
              </tr>
              <tr>
                <td>Most likely next token</td>
                {runs.map((r) => (
                  <td key={r.mode} className="mono">
                    {displayToken(r.baseline_top_k[0]?.token ?? "?")} → {displayToken(r.modified_top_k[0]?.token ?? "?")}
                  </td>
                ))}
              </tr>
              {runs.some((r) => r.seconds != null) && (
                <tr>
                  <td>Time</td>
                  {runs.map((r) => (
                    <td key={r.mode} className="mono">
                      {r.seconds != null ? `${r.seconds.toFixed(1)} s` : "-"}
                    </td>
                  ))}
                </tr>
              )}
            </tbody>
          </table>
          {comp && (
            <p className="small">
              <strong>How much the rest of the model compensates:</strong> {comp} <Help term="attentionModes" />
            </p>
          )}
        </>
      )}

      <p className="small">
        {legacy ? "" : `${ATTENTION_LABEL[topRun.mode]}: `}
        {explainKl(topRun.kl_divergence)} <Help term="klDivergence" />
      </p>
      {topRun.baseline_top_k[0] && topRun.modified_top_k[0] && (
        <p className="small">
          {changed ? (
            <>
              The most likely next token changed from <code>{displayToken(topRun.baseline_top_k[0].token)}</code> to{" "}
              <code>{displayToken(topRun.modified_top_k[0].token)}</code>.
            </>
          ) : (
            <>
              The most likely next token is still <code>{displayToken(topRun.baseline_top_k[0].token)}</code> (
              {formatProb(topRun.baseline_top_k[0].prob)} → {formatProb(topRun.modified_top_k[0].prob)}).
            </>
          )}
        </p>
      )}
      {runs.length > 1 && (
        <div className="iv-mode small" role="group" aria-label="Which run's next tokens to list">
          Next tokens for:
          {runs.map((r) => (
            <button
              key={r.mode}
              type="button"
              className={`link-btn${r.mode === topRun.mode ? " current" : ""}`}
              aria-pressed={r.mode === topRun.mode}
              onClick={() => setTopMode(r.mode)}
            >
              {ATTENTION_LABEL[r.mode]}
            </button>
          ))}
        </div>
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

      {result.applied && result.applied.length > 0 && (
        <>
          <span className="small iv-label">What was changed</span>
          <table className="kv small iv-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Where</th>
                <th>Change</th>
                <th title="Activation measured in the unmodified run">Original</th>
                <th title="The value actually applied">New</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {result.applied.map((a, i) => (
                <tr key={i}>
                  <td className="mono">
                    L{a.intervention.layer}:{a.intervention.feature}
                  </td>
                  <td>{a.location}</td>
                  <td>{opText(a.intervention)}</td>
                  <td className="mono">{formatActivation(a.original_activation)}</td>
                  <td className="mono">{formatActivation(a.intervention.value)}</td>
                  <td>
                    {a.out_of_range && (
                      <span
                        className="badge badge-ood"
                        title={`${OUT_OF_RANGE_TEXT}${a.reference_max != null ? ` (largest on reference text: ${formatActivation(a.reference_max)})` : ""}`}
                      >
                        out of range
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {changes.length > 0 && (
        <details className="small">
          <summary>
            Features downstream that changed most ({ATTENTION_LABEL[main.mode].toLowerCase()}, {changes.length})
          </summary>
          <table className="kv small iv-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Token</th>
                <th>Before → after</th>
              </tr>
            </thead>
            <tbody>
              {changes.slice(0, 20).map((c) => (
                <tr key={`${c.layer}:${c.position}:${c.feature}`}>
                  <td className="mono">
                    {lab?.openFeature ? (
                      <button type="button" className="link-btn mono" onClick={() => lab.openFeature!(c.layer, c.feature)} title="Open in the Feature explorer">
                        L{c.layer}:{c.feature}
                      </button>
                    ) : (
                      `L${c.layer}:${c.feature}`
                    )}
                  </td>
                  <td className="mono">{c.position}</td>
                  <td className={`mono ${c.after > c.before ? "w-pos" : c.after < c.before ? "w-neg" : ""}`}>
                    {formatActivation(c.before)} → {formatActivation(c.after)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}

      {(controls || result.controls_note) && (
        <p className="small">
          {controls} {result.controls_note && <span className="muted">{result.controls_note}</span>} <Help term="matchedControls" />
        </p>
      )}

      {generated.length > 0 && (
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
              {generated.map((r) => (
                <tr key={r.mode}>
                  <td>{legacy ? "Modified" : `With the intervention (${ATTENTION_LABEL[r.mode].toLowerCase()})`}</td>
                  <td className="iv-text">{r.generated_text}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">The modified text was generated with the intervention applied; the model never produced it on its own.</p>
          {baselineText == null && <p className="small muted">This experiment has no generated text of its own to compare with.</p>}
          {baselineText != null && textNote && <p className="small muted">{textNote}</p>}
        </>
      )}

      <p className="small iv-caveat">{CAVEAT}</p>
      {ownRepro && <p className={`small ${result.reproduction?.matches ? "iv-repro-ok" : "note"}`}>{ownRepro}</p>}
      {jobId && (
        <div className="run-row">
          <button
            type="button"
            className="btn btn-secondary btn-small"
            onClick={() => void reproduce()}
            disabled={repro.running}
            title="Run the same intervention again and check the probabilities come out the same"
          >
            {repro.running ? "Reproducing..." : "Reproduce"}
          </button>
          <Help term="reproduce" />
          {repro.running && (
            <span className="progress small" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              {repro.job ? statusLabel(repro.job) : "Submitting..."}
              <button type="button" className="link-btn" onClick={() => reproAbort.current?.abort(STOP_JOB)}>
                Stop
              </button>
            </span>
          )}
          {newRepro && <span className={`small ${repro.result?.reproduction?.matches ? "iv-repro-ok" : "note"}`}>{newRepro}</span>}
        </div>
      )}
      {repro.error !== null && <ErrorBox error={repro.error} onDismiss={() => setRepro((r) => ({ ...r, error: null }))} />}
    </div>
  );
}
