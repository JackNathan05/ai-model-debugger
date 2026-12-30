import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { percent } from "../circuits";
import { displayToken, statusLabel } from "../logic";
import { CHECK_WORDS, TEMPLATE_NAMES, VERDICT_BADGE, canCheckAcross, canVary, groupPlans, isActive, metText, minutes, parseMinChange, planRuns, tallyText } from "../plans";
import type { AttributeResult, ExperimentPlan, InterveneResult, JobInfo, PlanFeature, PlanList, PlanPrompt, PlanVerdict } from "../types";
import { CategoryTag } from "./CategoryTag";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { InterventionComparison } from "./InterventionControls";
import { useLab } from "./labContext";
import { Collapsible } from "./ModeControls";

interface Props {
  experimentId: string;
  prompt: string;
  /** The attribution graph on screen: suggestions are read from this one. */
  graph: { job: JobInfo; result: AttributeResult } | null;
  onOpenFeature: (layer: number, feature: number) => void;
}

const POLL_MS = 2000;

/** Suggested experiments (ADR-009). Suggesting changes nothing; each test runs only after its own approval. */
export function PlanPanel({ experimentId, prompt, graph, onOpenFeature }: Props) {
  const lab = useLab();
  const [targetId, setTargetId] = useState<number | null>(null);
  const [list, setList] = useState<PlanList | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [job, setJob] = useState<JobInfo | null>(null);
  /** plan: the card the error belongs to, null for the panel itself. */
  const [error, setError] = useState<{ plan: string | null; error: unknown } | null>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  const load = useCallback((signal?: AbortSignal) => api.listPlans(experimentId, signal).then(setList), [experimentId]);
  useEffect(() => {
    const ctl = new AbortController();
    load(ctl.signal).catch((e) => { if (!ctl.signal.aborted) setError({ plan: null, error: e }); });
    return () => ctl.abort();
  }, [load]);

  // Tell the rest of the page when a test finishes. Tests that were done when the page opened are not news.
  const notifyRef = useRef(lab?.notifyRun);
  notifyRef.current = lab?.notifyRun;
  const told = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (!list) return;
    const done = list.plans.filter((p) => p.status === "approved" && p.state === "done" && p.job_ids[0]).map((p) => p.job_ids[0]!);
    const fresh = told.current ? done.filter((id) => !told.current!.has(id)) : [];
    told.current = new Set(done);
    for (const id of fresh) {
      Promise.all([api.getJob(id), api.getJobResult(id)])
        .then(([info, result]) => { if (result.kind === "intervene") notifyRef.current?.(info, result as InterveneResult); })
        .catch(() => undefined); // the result is saved either way; only the live refresh is missed
    }
  }, [list]);

  // Follow running tests.
  const active = (list?.plans ?? []).some(isActive);
  useEffect(() => {
    if (!active) return;
    const ctl = new AbortController();
    const timer = setInterval(() => {
      load(ctl.signal).catch(() => undefined); // a missed check: the next one catches up
    }, POLL_MS);
    return () => { clearInterval(timer); ctl.abort(); };
  }, [active, load]);

  async function run(what: string, plan: string | null, work: (signal: AbortSignal) => Promise<void>) {
    const ctl = new AbortController();
    abort.current = ctl;
    setBusy(what);
    setError(null);
    try {
      await work(ctl.signal);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) {
        setError({ plan, error: e });
        load().catch(() => undefined); // show what is really saved, not what was on screen
      }
    } finally {
      if (abort.current === ctl) abort.current = null;
      setBusy(null);
      setJob(null);
    }
  }

  const targets = graph?.result.logit_targets ?? [];
  const target = targets.find((t) => t.token_id === targetId) ?? [...targets].sort((a, b) => b.prob - a.prob)[0] ?? null;
  const suggest = () => run("suggest", null, async (signal) => {
    const next = await api.suggestExperiments(experimentId, { prompt, graph_job_id: graph!.job.job_id, target_token_id: target?.token_id ?? null }, { signal, onJob: setJob });
    setList(next);
    setNotes(next.notes);
  });
  const act = (p: ExperimentPlan, what: string, call: () => Promise<unknown>) => run(`${p.id}:${what}`, p.id, async (signal) => {
    await call();
    await load(signal);
  });

  const groups = groupPlans(list?.plans ?? []);
  const tally = list && tallyText(list);
  const card = (p: ExperimentPlan) => (
    <PlanCard key={p.id} plan={p} busy={busy} error={error?.plan === p.id ? error.error : null} act={act} onOpenFeature={onOpenFeature}
      vary={(kind) => act(p, kind, async () => setNotes((await api.varyPlan(p.id, kind)).notes))} />
  );

  return (
    <section className="card plans" id="panel-plans" aria-label="Suggested experiments">
      <div className="card-head">
        <h3>Suggested experiments <Help term="suggestedExperiment" /></h3>
        <CategoryTag category="estimated" />
      </div>
      <p className="small muted">
        Reads the graph above and suggests tests of what it seems to show. Nothing runs until you approve a test, one at a time. Most
        suggestions about a single feature will probably fail, and that is a result too.
      </p>
      {!graph ? <p className="small muted">Build an attribution graph first.</p> : (
        <div className="row circuit-controls">
          <label className="field">
            <span>Output token</span>
            <select value={target?.token_id ?? ""} onChange={(e) => setTargetId(Number(e.target.value))} disabled={busy !== null}>
              {targets.map((t) => <option key={t.token_id} value={t.token_id}>{displayToken(t.token)} ({percent(t.prob)})</option>)}
            </select>
          </label>
          <button type="button" className="btn" onClick={() => void suggest()} disabled={busy !== null}>
            {busy === "suggest" ? "Looking..." : "Suggest experiments"}
          </button>
        </div>
      )}
      {graph && <p className="small muted">Find a circuit first if you also want a test of a whole circuit.</p>}
      {busy === "suggest" && job && <p className="small muted">{statusLabel(job)}</p>}
      {error && !list?.plans.some((p) => p.id === error.plan) && <ErrorBox error={error.error} />}
      {notes.map((n) => <p key={n} className="small muted">{n}</p>)}

      {groups.waiting.length > 0 && <h4>Waiting for your decision ({groups.waiting.length})</h4>}
      {groups.waiting.map(card)}
      {groups.approved.length > 0 && <h4>Approved ({groups.approved.length})</h4>}
      {tally && <p className="small">{tally}</p>}
      {groups.approved.map(card)}
      {groups.known.length > 0 && (
        <>
          <h4>Already tested ({groups.known.length})</h4>
          <p className="small muted">You ran these tests before the prediction was written, so they do not count in the numbers above.</p>
          {groups.known.map(card)}
        </>
      )}
      {groups.dismissed.length > 0 && (
        <details>
          <summary className="small">Dismissed ({groups.dismissed.length})</summary>
          {groups.dismissed.map(card)}
        </details>
      )}
    </section>
  );
}

interface CardProps {
  plan: ExperimentPlan;
  busy: string | null;
  error: unknown;
  act: (p: ExperimentPlan, what: string, call: () => Promise<unknown>) => Promise<void>;
  vary: (kind: "amplify" | "other_words") => Promise<void>;
  onOpenFeature: (layer: number, feature: number) => void;
}

function FeatureName({ f, onOpen }: { f: PlanFeature; onOpen: (layer: number, feature: number) => void }) {
  return (
    <>
      <button type="button" className="link-btn" onClick={() => onOpen(f.layer, f.feature)}>L{f.layer}:{f.feature}</button> on{" "}
      <span className="mono">{displayToken(f.word)}</span>
      {f.label && <>: {f.label} <span className="muted">({f.label_status})</span></>}
      {f.broad && <> <span className="badge" title="Fires on over 1% of all text">broad</span></>}
    </>
  );
}

/** Stops the tests of a plan that are waiting or running. Those that already finished keep their results. */
const stopPlan = (p: ExperimentPlan) =>
  Promise.all([...p.job_ids, ...(p.confirm_job_ids ?? [])].filter(Boolean).map((id) => api.cancelJob(id)));

function PlanCard({ plan: p, busy, error, act, vary, onOpenFeature }: CardProps) {
  const { spec } = p;
  const waiting = p.status === "suggested";
  const doing = (what: string) => busy === `${p.id}:${what}`;
  const approve = () => act(p, "approve", () => api.approvePlan(p));
  const level = p.outcome?.evidence_level;
  const many = spec.template === "across";
  const compared = spec.template === "swap" ? Math.max((spec.confirm?.length ?? 1) - 1, 0) : 0;
  // Before ADR-010 Amendment 2, a swap was compared with the circuits of other prompts.
  const rivals = spec.source_experiment_id
    ? `${compared} random ${compared === 1 ? "set" : "sets"} of features from the same source prompt`
    : `the circuits of ${compared} other ${compared === 1 ? "prompt" : "prompts"}`;
  return (
    <article className="plan" aria-label={spec.hypothesis}>
      <p>
        <span className="badge">{TEMPLATE_NAMES[spec.template]}</span>{" "}
        <strong>{spec.hypothesis}</strong>
      </p>
      <p className="small"><strong>Prediction:</strong> {spec.prediction.text}{p.approved_at && <span className="muted"> Locked {new Date(p.approved_at).toLocaleString()}.</span>}</p>
      <p className="small"><strong>Other explanation:</strong> {spec.rival}{!p.verdict && <span className="muted"> Can this test exclude it? {spec.rival_ruled_out}</span>}</p>
      {waiting && spec.checks.notes.map((n) => <p key={n} className="small note">{n}</p>)}
      {p.verdict && <VerdictView verdict={p.verdict} />}

      {p.outcome && (
        <>
          <table className="iv-table small">
            <thead><tr><th>Predicted</th><th>Measured</th><th>Result</th></tr></thead>
            <tbody>
              {p.outcome.parts.map((x) => (
                <tr key={x.text}>
                  <td>{x.text}</td>
                  <td className="mono">{x.measured}</td>
                  <td><span className={`badge ${x.met === null ? "" : x.met ? "badge-ev-2" : "badge-ood"}`}>{metText(x.met, many)}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
          {p.outcome.interaction && <p className="small"><strong>{p.outcome.interaction.label}.</strong> {p.outcome.interaction.text}</p>}
          {(!many || level != null) && (
            <p className="small">
              <span className={`badge badge-ev badge-ev-${level ?? 0}`}>Evidence level {level ?? "not known"}</span> {!many && p.outcome.evidence_label}
              {spec.template === "contributes" && <span className="muted"> (about the output, not about B)</span>}
            </p>
          )}
        </>
      )}
      {isActive(p) && <p className="small muted">{p.state === "queued" ? "Waiting for its turn..." : "Running..."} This takes {minutes(spec.checks.estimated_seconds)}, plus loading the model if it is not loaded.{p.message && ` ${p.message}`}</p>}
      {isActive(p) && (
        <button type="button" className="btn btn-secondary btn-small" onClick={() => void act(p, "stop", () => stopPlan(p))} disabled={busy !== null}>
          {doing("stop") ? "Stopping..." : "Stop"}
        </button>
      )}
      {p.state === "failed" && <p className="small note">It did not finish: {p.message}</p>}

      <div className="graph-node-actions">
        {waiting && (
          <>
            <button type="button" className="btn btn-small" onClick={() => void approve()} disabled={busy !== null}>
              {doing("approve") ? "Starting..." : `Approve and run (${minutes(spec.checks.estimated_seconds)})`}
            </button>
            <button type="button" className="btn btn-secondary btn-small" onClick={() => void act(p, "dismiss", () => api.dismissPlan(p.id))} disabled={busy !== null}>Dismiss</button>
          </>
        )}
        {p.state === "failed" && p.status === "approved" && (
          <button type="button" className="btn btn-small" onClick={() => void approve()} disabled={busy !== null}>Run it again</button>
        )}
        {p.status === "dismissed" && (
          <button type="button" className="btn btn-secondary btn-small" onClick={() => void act(p, "restore", () => api.restorePlan(p.id))} disabled={busy !== null}>Put back</button>
        )}
        {p.outcome && <a className="link-btn small" href={api.planReportUrl(p.id, "html")} download>Report</a>}
        {canVary(spec) && p.status !== "dismissed" && (
          <>
            <button type="button" className="link-btn small" onClick={() => void vary("amplify")} disabled={busy !== null}>Suggest raising it</button>
            <button type="button" className="link-btn small" onClick={() => void vary("other_words")} disabled={busy !== null}>Suggest its other words</button>
          </>
        )}
      </div>

      {error !== null && <ErrorBox error={error} />}
      {canCheckAcross(p) && <AcrossPicker plan={p} busy={busy !== null} submit={(ids) => act(p, "across", () => api.checkAcross(p.id, ids))} />}

      <details className="small">
        <summary>Details{waiting ? " and settings" : ""}</summary>
        <dl className="graph-kv">
          <dt>Why suggested</dt><dd>{spec.why_suggested.text} This is an estimate, not evidence.</dd>
          <dt>If the prediction fails</dt><dd>{spec.if_not}</dd>
          <dt>What runs</dt>
          <dd><ol>{spec.tests.map((t) => <li key={t.name}>{t.name}{t.params.controls ? `, with ${t.params.controls} comparisons (seed ${t.params.control_seed ?? 0})` : ""}</li>)}
            {(spec.confirm ?? []).length > 0 && <li>{many ? "For each prompt that passes, the same at half strength" : `${spec.confirm![0]!.name}, only if the first test passes`}</li>}
            {compared > 0 && <li>Compare: put in {rivals} instead, one at a time, only if the first test passes</li>}</ol></dd>
          <dt>{spec.features.length === 1 ? (spec.watch.length ? "Feature A" : "Feature") : "Features"}</dt>
          <dd><ul>{spec.features.map((f) => <li key={`${f.layer}:${f.position}:${f.feature}`}><FeatureName f={f} onOpen={onOpenFeature} /></li>)}</ul></dd>
          {spec.watch.length > 0 && <><dt>Feature B</dt><dd>{spec.watch.map((f) => <FeatureName key={f.feature} f={f} onOpen={onOpenFeature} />)}</dd></>}
          <dt>Similar features to compare with</dt><dd>{spec.template === "swap" ? (compared > 0 ? `none; ${rivals} instead` : "none") : many ? "found for each prompt when it runs" : spec.checks.close_controls ?? "random sets, loosely matched"}</dd>
          <dt>Values occur on real text</dt><dd>{spec.template === "swap" ? "they are the values on the other prompt" : spec.checks.in_range == null ? "not known" : spec.checks.in_range ? "yes" : "no, so the evidence is limited to level 1"}</dd>
        </dl>
        {waiting && <PlanSettings key={p.fingerprint} plan={p} disabled={busy !== null} save={(change) => act(p, "edit", () => api.editPlan(p.id, change))} />}
      </details>
      {p.outcome && (
        <Collapsible summary="Full result">
          <FullResult runs={planRuns(p)} />
        </Collapsible>
      )}
    </article>
  );
}

function VerdictView({ verdict: v }: { verdict: PlanVerdict }) {
  return (
    <>
      <p className="small">
        <span className={`badge badge-ev ${VERDICT_BADGE[v.id]}`}>{v.label}</span> <Help term="verdict" /> {v.conclusion}
      </p>
      {v.against_graph && <p className="small note">{v.against_graph}</p>}
      <ul className="small">{v.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
      <p className="small"><strong>What this says about the other explanation:</strong> {v.rival}</p>
      {v.checks.length > 0 && (
        <details className="small">
          <summary>Checks</summary>
          <table className="iv-table small">
            <tbody>{v.checks.map((c) => <tr key={c.key}><td>{c.name}</td><td>{CHECK_WORDS[c.status]}</td><td>{c.text}</td></tr>)}</tbody>
          </table>
        </details>
      )}
    </>
  );
}

/** Pick other prompts for a supported result. Which of them contain the feature is not shown, so the choice stays fair. */
function AcrossPicker({ plan: p, busy, submit }: { plan: ExperimentPlan; busy: boolean; submit: (ids: string[]) => Promise<void> }) {
  const [open, setOpen] = useState(false);
  const [list, setList] = useState<{ prompts: PlanPrompt[]; min: number; max: number } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [picked, setPicked] = useState<string[]>([]);
  useEffect(() => {
    if (!open) return;
    const ctl = new AbortController();
    setError(null);
    api.planPrompts(p.id, ctl.signal).then(setList).catch((e) => { if (!ctl.signal.aborted) setError(e); });
    return () => ctl.abort();
  }, [open, p.id]);
  if (!open) return <button type="button" className="link-btn small" onClick={() => setOpen(true)} disabled={busy}>Check on other prompts</button>;
  if (error !== null) return <ErrorBox error={error} />;
  if (!list) return <p className="small muted">Loading...</p>;
  if (list.prompts.length < list.min) {
    return <p className="small muted">This needs at least {list.min} other prompts with a graph on this model. There {list.prompts.length === 1 ? "is 1" : `are ${list.prompts.length}`}.</p>;
  }
  const ok = picked.length >= list.min && picked.length <= list.max;
  return (
    <fieldset className="small">
      <legend>Pick {list.min} to {list.max} prompts that ask the same kind of question</legend>
      <p className="muted">Choose them for the question, not for the result you expect. A prompt whose graph lacks the feature counts against the hypothesis.</p>
      {list.prompts.map((x) => (
        <label key={x.experiment_id} style={{ display: "block" }}>
          <input type="checkbox" checked={picked.includes(x.experiment_id)} disabled={busy}
            onChange={(e) => setPicked(e.target.checked ? [...picked, x.experiment_id] : picked.filter((i) => i !== x.experiment_id))} />{" "}
          {x.prompt} <span className="muted">({displayToken(x.answer)}, {percent(x.prob)})</span>
        </label>
      ))}
      <button type="button" className="btn btn-small" disabled={busy || !ok} onClick={() => void submit(picked).then(() => setOpen(false))}>Add this check ({picked.length} picked)</button>{" "}
      <button type="button" className="link-btn small" onClick={() => setOpen(false)}>Cancel</button>
    </fieldset>
  );
}

function PlanSettings({ plan: p, disabled, save }: { plan: ExperimentPlan; disabled: boolean; save: (c: { min_change: number; control_seed: number }) => Promise<void> }) {
  const seed0 = p.spec.tests[0]!.params.control_seed ?? 0;
  const [change, setChange] = useState(String(Number((p.spec.prediction.min_change * 100).toFixed(1))));
  const [seed, setSeed] = useState(String(seed0));
  const min = parseMinChange(change);
  const seedOk = /^\d{1,9}$/.test(seed);
  const same = min === p.spec.prediction.min_change && Number(seed) === seed0;
  return (
    <div className="row circuit-controls">
      <label className="field">
        <span>{p.spec.template === "contributes" ? "Smallest change of B (%)" : "Smallest change (points)"}</span>
        <input type="number" min={1} max={95} value={change} onChange={(e) => setChange(e.target.value)} disabled={disabled} />
      </label>
      <label className="field">
        <span>Seed for picking comparisons</span>
        <input type="number" min={0} value={seed} onChange={(e) => setSeed(e.target.value)} disabled={disabled} />
      </label>
      <button type="button" className="btn btn-secondary btn-small" disabled={disabled || min === null || !seedOk || same}
        onClick={() => void save({ min_change: min!, control_seed: Number(seed) })}>Save settings</button>
      <Help term="lockedPrediction" />
    </div>
  );
}

function FullResult({ runs }: { runs: { jobId: string; name: string }[] }) {
  const [results, setResults] = useState<InterveneResult[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const key = runs.map((r) => r.jobId).join(",");
  useEffect(() => {
    const ctl = new AbortController();
    Promise.all(key.split(",").map((id) => api.getJobResult(id, ctl.signal)))
      .then((r) => setResults(r as InterveneResult[]))
      .catch((e) => { if (!ctl.signal.aborted) setError(e); });
    return () => ctl.abort();
  }, [key]);
  if (error !== null) return <ErrorBox error={error} />;
  if (!results) return <p className="small muted">Loading...</p>;
  return <>{results.map((r, i) => <div key={runs[i]!.jobId}><h4>{runs[i]!.name}</h4><InterventionComparison result={r} jobId={runs[i]!.jobId} /></div>)}</>;
}
