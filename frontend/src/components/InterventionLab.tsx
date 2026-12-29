// Intervention laboratory panel (PRD Phase 1.5 area 4, ADR-004): run several staged changes together as one
// combined intervention, list every intervention on this prompt, and compare selected runs in one table.

import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, STOP_JOB, api } from "../api";
import { MAX_GENERATE_TOKENS, formatDelta } from "../intervention";
import {
  DEFAULT_SETTINGS,
  buildInterveneParams,
  byFeature,
  cellText,
  deltaText,
  describeChanges,
  groupInterventions,
  groupProblem,
  settingsProblem,
  summarizeRun,
  type RunSettings,
  type RunSummary,
} from "../lab";
import { displayToken, explainFit, latestGenerateJob, statusLabel } from "../logic";
import type { FitCheckResponse, GenerationSettings, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import {
  EvidenceBadge,
  InterventionComparison,
  RunSettingsFields,
  loadSavedInterventions,
  opText,
  rememberIntervention,
  type SavedIntervention,
} from "./InterventionControls";
import { useLab } from "./labContext";
import { CategoryTag } from "./CategoryTag";
import { useReportProgress } from "./modeContext";

const HISTORY_LIMIT = 100;

export function InterventionLab({ experimentId, prompt }: { experimentId: string; prompt: string }) {
  const lab = useLab();
  const [saved, setSaved] = useState<SavedIntervention[] | null>(null);
  const [baselineGen, setBaselineGen] = useState<GenerationSettings | null>(null);
  const [baselineText, setBaselineText] = useState<string | null>(null);
  const [fit, setFit] = useState<FitCheckResponse | null>(null);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [openId, setOpenId] = useState<string | null>(null);

  const [settings, setSettings] = useState<RunSettings>(DEFAULT_SETTINGS);
  const [running, setRunning] = useState(false);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [runError, setRunError] = useState<unknown>(null);
  const [groupResultId, setGroupResultId] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  const historyVersion = lab?.historyVersion ?? 0;
  useEffect(() => {
    const ctl = new AbortController();
    api
      .getExperiment(experimentId, ctl.signal)
      .then(async ({ experiment, jobs }) => {
        const gen = latestGenerateJob(jobs);
        const [list, base, f] = await Promise.allSettled([
          loadSavedInterventions(jobs, ctl.signal, HISTORY_LIMIT),
          gen ? api.getJobResult(gen.job_id, ctl.signal) : Promise.resolve(null),
          api.fitCheck({ load: experiment.load, job_type: "intervene" }, ctl.signal),
        ]);
        if (ctl.signal.aborted) return;
        if (list.status === "fulfilled") setSaved(list.value);
        else setLoadError(list.reason);
        if (base.status === "fulfilled" && base.value?.kind === "generate") {
          setBaselineText(base.value.output_text);
          setBaselineGen(gen?.repro?.generation ?? null);
          const n = Math.min(gen?.repro?.generation?.max_new_tokens ?? 16, MAX_GENERATE_TOKENS);
          setSettings((s) => (s.genTokens === DEFAULT_SETTINGS.genTokens ? { ...s, genTokens: n } : s));
        }
        setFit(f.status === "fulfilled" ? f.value : null);
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setLoadError(e);
      });
    return () => ctl.abort();
  }, [experimentId, historyVersion]);

  // How many interventions this experiment has, for the "What next?" guide.
  const report = useReportProgress();
  useEffect(() => {
    if (saved) report(experimentId, { interventions: saved.length });
  }, [saved, experimentId, report]);

  const summaries = useMemo(() => new Map((saved ?? []).map((s) => [s.job.job_id, summarizeRun(s.job, s.result)])), [saved]);
  const staged = lab?.staged ?? [];
  const group = groupInterventions(staged);
  const nFeatures = byFeature(group.interventions).length;

  let block = groupProblem(staged) ?? settingsProblem(settings, MAX_GENERATE_TOKENS);
  if (!block && fit && !fit.fits) block = explainFit(fit);

  async function runGroup() {
    if (block) return;
    const ctl = new AbortController();
    abort.current = ctl;
    setRunning(true);
    setRunError(null);
    setPendingJob(null);
    try {
      const params = buildInterveneParams(
        prompt,
        group.interventions,
        { ...settings, targetTokenId: settings.targetTokenId ?? lab?.baselineTopK[0]?.token_id ?? null },
        baselineGen,
      );
      const out = await api.runIntervene(experimentId, params, { signal: ctl.signal, onJob: setPendingJob });
      rememberIntervention(out.job.job_id, out.result);
      setSaved((list) => [out, ...(list ?? []).filter((s) => s.job.job_id !== out.job.job_id)]);
      setGroupResultId(out.job.job_id);
      lab?.notifyRun(out.job, out.result);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setRunError(e);
    } finally {
      abort.current = null;
      setRunning(false);
      setPendingJob(null);
    }
  }

  function toggle(id: string) {
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });
  }

  const groupResult = saved?.find((s) => s.job.job_id === groupResultId) ?? null;
  const compareRows = (saved ?? []).filter((s) => selected.has(s.job.job_id)).map((s) => summaries.get(s.job.job_id)!);

  return (
    <section className="card iv-lab" aria-label="Intervention laboratory" id="panel-lab">
      <div className="card-head">
        <h3>
          Intervention laboratory <Help term="combined" />
        </h3>
        <CategoryTag category="observed" />
      </div>
      <p className="small muted">
        Change several features at once, and compare every intervention on this prompt side by side. To change one feature, use
        the Intervene section of a feature in the Feature explorer or the attribution graph.
      </p>

      <h4 className="iv-lab-h">Combined intervention</h4>
      {staged.length === 0 ? (
        <p className="small muted">
          Nothing staged. Use "Add to group" in a feature's Intervene section to collect changes here, then run them together as
          one job.
        </p>
      ) : (
        <>
          <table className="kv small iv-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Change</th>
                <th>Tokens</th>
                <th>Value</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {staged.map((item) => (
                <tr key={item.id}>
                  <td className="mono">
                    L{item.layer}:{item.feature}
                  </td>
                  <td>{item.interventions[0] ? opText(item.interventions[0]) : ""}</td>
                  <td className="mono">{item.interventions.map((iv) => iv.position).join(", ")}</td>
                  <td className="mono">
                    {item.interventions[0]?.op === "patch"
                      ? "copied"
                      : [...new Set(item.interventions.map((iv) => iv.value))].join(" / ")}
                  </td>
                  <td>
                    <button type="button" className="link-btn" onClick={() => lab?.unstage(item.id)} disabled={running}>
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {group.replaced > 0 && (
            <p className="small note">
              {group.replaced} staged change{group.replaced === 1 ? " repeats" : "s repeat"} a feature at the same token; the one added
              last is used.
            </p>
          )}
          <p className="small muted">
            {group.interventions.length} feature-token change{group.interventions.length === 1 ? "" : "s"}, applied together in layer order.{" "}
            <button type="button" className="link-btn" onClick={() => lab?.clearStaged()} disabled={running}>
              Clear the group
            </button>
          </p>
          <RunSettingsFields
            settings={settings}
            onChange={setSettings}
            baselineTopK={lab?.baselineTopK ?? []}
            disabled={running}
            idPrefix="iv-lab"
          />
          <div className="run-row">
            <button type="button" className="btn btn-small" onClick={() => void runGroup()} disabled={running || block !== null}>
              {running ? "Running..." : `Run the group (${nFeatures} feature${nFeatures === 1 ? "" : "s"})`}
            </button>
            {running && (
              <button type="button" className="btn btn-secondary btn-small" onClick={() => abort.current?.abort(STOP_JOB)}>
                Stop
              </button>
            )}
            {running && (
              <span className="progress small" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
                {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Combined intervention progress" />}
              </span>
            )}
          </div>
          {!running && block && <p className="small muted">{block}</p>}
        </>
      )}
      {runError !== null && <ErrorBox error={runError} onDismiss={() => setRunError(null)} />}
      {groupResult && (
        <InterventionComparison
          jobId={groupResult.job.job_id}
          result={groupResult.result}
          baselineText={baselineText}
          baselineGen={baselineGen}
          description={describeChanges(groupResult.result.interventions ?? [])}
        />
      )}

      <h4 className="iv-lab-h">All interventions on this prompt</h4>
      {loadError !== null && <ErrorBox error={loadError} onDismiss={() => setLoadError(null)} />}
      {saved === null && loadError === null && <p className="small muted">Loading…</p>}
      {saved !== null && saved.length === 0 && <p className="small muted">No interventions yet.</p>}
      {saved !== null && saved.length > 0 && (
        <>
          <p className="small muted">Newest first. Tick two or more to compare them in one table.</p>
          <ul className="iv-lab-history small">
            {saved.map((s) => {
              const sum = summaries.get(s.job.job_id)!;
              const open = openId === s.job.job_id;
              return (
                <li key={s.job.job_id}>
                  <div className="iv-lab-line">
                    <input
                      type="checkbox"
                      checked={selected.has(s.job.job_id)}
                      onChange={() => toggle(s.job.job_id)}
                      aria-label={`Compare: ${sum.changes}`}
                    />
                    <button type="button" className={`link-btn${open ? " current" : ""}`} onClick={() => setOpenId(open ? null : s.job.job_id)} aria-expanded={open}>
                      {sum.changes}
                    </button>
                    <span className="muted">{lineDetail(sum, s)}</span>
                    <EvidenceBadge result={s.result} />
                    {sum.outOfRange && <span className="badge badge-ood">out of range</span>}
                    {sum.reproduces && <span className="badge badge-repro">reproduction</span>}
                    <span className="muted">{new Date(s.job.created_at).toLocaleString()}</span>
                  </div>
                  {open && (
                    <InterventionComparison
                      jobId={s.job.job_id}
                      result={s.result}
                      baselineText={baselineText}
                      baselineGen={baselineGen}
                      description={describeChanges(s.result.interventions ?? [])}
                    />
                  )}
                </li>
              );
            })}
          </ul>
        </>
      )}

      {compareRows.length > 0 && <CompareTable rows={compareRows} onClear={() => setSelected(new Set())} />}
    </section>
  );
}

function lineDetail(sum: RunSummary, s: SavedIntervention): string {
  if (sum.target === null) return "";
  if (sum.legacy) {
    const c = sum.frozen ?? sum.free;
    const mode = s.result.freeze_attention ? "attention fixed" : "attention free";
    return c && Number.isFinite(c.delta) ? `${displayToken(sum.target)}: ${formatDelta(c.delta)} (${mode}, older result)` : "older result";
  }
  return `${displayToken(sum.target)}: ${deltaText(sum)}`;
}

function CompareTable({ rows, onClear }: { rows: RunSummary[]; onClear: () => void }) {
  return (
    <div className="iv-compare">
      <div className="iv-result-head">
        <strong className="small">Compare {rows.length} run{rows.length === 1 ? "" : "s"}</strong>
        <button type="button" className="link-btn" onClick={onClear}>
          Clear selection
        </button>
      </div>
      <div className="iv-compare-scroll">
        <table className="kv small iv-table iv-compare-table">
          <thead>
            <tr>
              <th>Changes made</th>
              <th>Measured token</th>
              <th title="Probability before → after, attention fixed">Attention fixed</th>
              <th title="Probability before → after, attention free">Attention free</th>
              <th title="KL divergence of the next-token predictions (attention free / fixed)">KL (free / fixed)</th>
              <th>Evidence</th>
              <th>Out of range</th>
              <th>Comparisons beaten</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.jobId}>
                <td>{r.changes}</td>
                <td className="mono">{r.target !== null ? displayToken(r.target) : "-"}</td>
                <td className="mono">
                  {cellText(r.frozen)}
                  {r.frozen && Number.isFinite(r.frozen.delta) && <div className={r.frozen.delta < 0 ? "w-neg" : "w-pos"}>{formatDelta(r.frozen.delta)}</div>}
                </td>
                <td className="mono">
                  {cellText(r.free)}
                  {r.free && Number.isFinite(r.free.delta) && <div className={r.free.delta < 0 ? "w-neg" : "w-pos"}>{formatDelta(r.free.delta)}</div>}
                </td>
                <td className="mono">
                  {r.free ? r.free.kl.toFixed(3) : "-"} / {r.frozen ? r.frozen.kl.toFixed(3) : "-"}
                </td>
                <td>{r.level !== null ? `${r.level}: ${r.levelLabel}` : "not assessed"}</td>
                <td>{r.outOfRange ? "yes" : "no"}</td>
                <td className="mono">{r.controls ? `${r.controls.beaten} of ${r.controls.run}` : "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted">
        Every run recomputes the same unmodified baseline from the experiment's token ids. Older results ran in one attention mode
        only and have no evidence level.
      </p>
    </div>
  );
}
