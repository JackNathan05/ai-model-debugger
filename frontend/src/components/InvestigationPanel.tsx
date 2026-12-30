import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { LIMIT_WORDS, STATUS_WORDS, isEnded, limitProblem, linkedParts, nowText, otherPromptsProblem, promptLines, stepText } from "../investigations";
import { defaultLoad, defaultModelId, displayToken, reconcileTranscoder, transcodersFor } from "../logic";
import { TEMPLATE_NAMES, VERDICT_BADGE, minutes } from "../plans";
import { ModelCheckNote } from "./ModelCheckNote";
import type { ExperimentPlan, Investigation, InvestigationDecision, InvestigationDetail, InvestigationLimits, InvestigationSetup, ModelsResponse, ReplayCheck } from "../types";
import { differenceText } from "../workspace";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { Notes } from "./Notes";
import { ExplanationChoice, RivalsView } from "./RivalsView";

const POLL_MS = 1500;
const LIMITS: InvestigationLimits = { tests: 8, jobs: 60, minutes: 60, prompts: 10, questions: 25 };

interface Props {
  registry: ModelsResponse | null;
  /** New ones go into this project, and only its investigations are listed. null = in no project. */
  projectId: string | null;
  openId: string | null;
  /** A question another page suggests. It still has to be started here. */
  asked?: string;
  onOpen: (id: string | null) => void;
  onOpenExperiment: (id: string) => void;
  /** It made a new experiment, so the list beside it is out of date. */
  onNewExperiment: () => void;
}

/** The research agent (ADR-011): a question, an approved setup, tests approved round by round, and a report. */
export function InvestigationPanel({ registry, projectId, openId, asked = "", onOpen, onOpenExperiment, onNewExperiment }: Props) {
  const [list, setList] = useState<Investigation[] | null>(null);
  const [consent, setConsent] = useState("");
  const [detail, setDetail] = useState<InvestigationDetail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  const reload = useCallback(() => {
    api.listInvestigations().then((r) => { setList(r.investigations.filter((i) => (i.project_id ?? null) === projectId)); setConsent(r.consent); }).catch(setError);
  }, [projectId]);
  useEffect(reload, [reload]);

  // Follow the open one. It only changes by itself while it runs.
  const live = detail?.status === "running";
  useEffect(() => {
    setDetail((d) => (d?.id === openId ? d : null));
    if (!openId) return;
    const ctl = new AbortController();
    const read = () => api.getInvestigation(openId, ctl.signal)
      .then((d) => { if (!ctl.signal.aborted) setDetail(d); })
      .catch((e) => { if (!ctl.signal.aborted) setError(e); });
    void read();
    const t = live ? setInterval(() => void read(), POLL_MS) : null;
    return () => { ctl.abort(); if (t) clearInterval(t); };
  }, [openId, live]);

  const made = detail?.experiments.length ?? 0;
  const status = detail?.status;
  useEffect(() => { if (made > 0 || status) onNewExperiment(); }, [made, status, onNewExperiment]);

  async function act(call: () => Promise<InvestigationDetail>) {
    setBusy(true);
    setError(null);
    try {
      const d = await call();
      setDetail(d);
      onOpen(d.id);
      reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  function open(id: string | null) {
    onOpen(id);
    setDetail(null);
    setError(null);
    reload();
  }

  return (
    <>
      <h2 className="panel-title">Investigations</h2>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {openId === null ? (
        <>
          <StartForm asked={asked} consent={consent} busy={busy} start={(b) => act(() => api.startInvestigation({ ...b, project_id: projectId }))} />
          {list && list.length > 0 && (
            <section className="card">
              <h3>Earlier investigations</h3>
              <ul className="exp-list">
                {list.map((i) => (
                  <li key={i.id}>
                    <button type="button" className="exp-item" onClick={() => open(i.id)}>
                      <span className="exp-title">{i.question}</span>
                      <span className="exp-meta">{STATUS_WORDS[i.status]}{i.conclusion && ` · ${i.conclusion.label}`} · {new Date(i.created_at).toLocaleString()}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </>
      ) : (
        <>
          <button type="button" className="link-btn investigation-back" onClick={() => open(null)}>Back to all investigations</button>
          {!detail && error === null && <p className="muted">Loading...</p>}
          {detail && (
            <Detail key={detail.id} d={detail} busy={busy} act={act} registry={registry} onOpenExperiment={onOpenExperiment}
              remove={async () => {
                if (!window.confirm("Delete this investigation, its steps and the texts sent to Claude? Its experiments stay. This cannot be undone.")) return;
                try { await api.deleteInvestigation(detail.id); open(null); } catch (e) { setError(e); }
              }} />
          )}
        </>
      )}
    </>
  );
}

function StartForm({ consent, busy, start, asked }: {
  asked: string; consent: string; busy: boolean;
  start: (b: { question: string; use_claude: boolean; consent: boolean; share_saved: boolean }) => Promise<void>;
}) {
  const [question, setQuestion] = useState(asked);
  const [claude, setClaude] = useState(false);
  const [agreed, setAgreed] = useState(false);
  const [share, setShare] = useState(false);
  const block = question.trim().length < 3 ? "Type a question first." : claude && !agreed ? "Agree to what is sent to Claude, or choose without Claude." : null;
  return (
    <section className="card form">
      <label className="field">
        <span>What do you want to find out?</span>
        <textarea rows={2} value={question} onChange={(e) => setQuestion(e.target.value)} disabled={busy}
          placeholder="e.g. How does the model get from Dallas to Austin?" />
      </label>
      <p className="small muted">What to expect: the app sometimes finds an answer. Its main use is testing ideas and ruling them out. In the final test on three small models, with the app's ranking, 19 of 40 new questions ended with a feature the answer depends on, on that prompt. Only 3 of 14 checks on other prompts held.</p>
      <fieldset className="investigation-choice">
        <legend className="small"><strong>Who chooses the tests?</strong></legend>
        <label><input type="radio" name="chooser" checked={!claude} onChange={() => setClaude(false)} disabled={busy} /> The app's ranking. Nothing is sent anywhere. You fill in the prompt yourself.</label>
        <label><input type="radio" name="chooser" checked={claude} onChange={() => setClaude(true)} disabled={busy} /> Claude. It also proposes the prompt and explains the result. In a check with 8 questions it did not find more answers than the app's ranking.</label>
      </fieldset>
      {claude && (
        <div className="small investigation-choice">
          <p className="note">{consent}</p>
          <label><input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} disabled={busy} /> I agree to send this for this investigation.</label>
          <label><input type="checkbox" checked={share} onChange={(e) => setShare(e.target.checked)} disabled={busy} /> Claude may also see prompts of my other experiments (some suggested tests compare with them).</label>
        </div>
      )}
      <div className="row">
        <button type="button" className="btn btn-primary" disabled={busy || block !== null} onClick={() => {
          // Each investigation asks again (ADR-011 decision 10).
          void start({ question: question.trim(), use_claude: claude, consent: claude && agreed, share_saved: claude && share });
        }}>{busy ? "Starting..." : "Start"}</button>
        {block && <span className="block-reason small">{block}</span>}
      </div>
    </section>
  );
}

interface DetailProps {
  d: InvestigationDetail;
  busy: boolean;
  act: (call: () => Promise<InvestigationDetail>) => Promise<void>;
  registry: ModelsResponse | null;
  onOpenExperiment: (id: string) => void;
  remove: () => Promise<void>;
}

function Detail({ d, busy, act, registry, onOpenExperiment, remove }: DetailProps) {
  const ended = isEnded(d);
  const w = d.waiting;
  const decide = (body: Omit<InvestigationDecision, "step">) => act(() => api.decideInvestigation(d.id, { step: w!.step!, ...body }));
  const text = d.steps.find((s) => s.kind === "text")?.data;
  const [check, setCheck] = useState<ReplayCheck | null>(null);
  const [checking, setChecking] = useState(false);
  return (
    <>
      <section className="card">
        <div className="card-head">
          <h3>{d.question}</h3>
          <span className={`badge ${d.status === "running" ? "badge-ev-2" : d.status === "waiting" || d.status === "paused" ? "badge-ev-1" : "badge-ev-0"}`}>{STATUS_WORDS[d.status]}</span>
          {d.from_file && <span className="badge badge-estimate">From a file</span>}
          {!ended && <button type="button" className="btn btn-danger btn-small" disabled={busy} onClick={() => void act(() => api.stopInvestigation(d.id))}>Stop</button>}
        </div>
        {d.repeated && <p className="small"><strong>{d.repeated.text}.</strong>{d.repeated.state === "no" && " These results come from an opened project file. Repeat the tests to check them on your own GPU."}</p>}
        {d.status === "running" && <p className="progress" aria-live="polite"><span className="spinner" aria-hidden="true" /> {nowText(d)}</p>}
        {d.status === "paused" && (
          <>
            <p className="note">{d.message} {d.hint}</p>
            <button type="button" className="btn btn-small" disabled={busy} onClick={() => void act(() => api.continueInvestigation(d.id))}>Continue</button>
          </>
        )}
        {d.setup && (
          <p className="small muted">
            {(Object.keys(LIMIT_WORDS) as (keyof InvestigationLimits)[]).filter((k) => k !== "questions" || d.chooser === "claude")
              .map((k) => `${LIMIT_WORDS[k]}: ${d.used[k]} of ${d.setup!.limits[k]}`).join(" · ")}
          </p>
        )}
      </section>

      {d.conclusion && (
        <section className="card">
          <h3>{d.conclusion.label}</h3>
          <p>{d.conclusion.text}</p>
          {d.conclusion.ended && <p className="small muted">Why it ended: {d.conclusion.ended}</p>}
          <p className="small">
            {d.conclusion.tests} {d.conclusion.tests === 1 ? "test was" : "tests were"} finished.
            {d.conclusion.single > 0 && ` With ${d.conclusion.single} single-feature ${d.conclusion.single === 1 ? "test" : "tests"}, the chance that at least one passes its first run by luck is about ${d.conclusion.luck}%.`}
          </p>
          {text && (
            <div className="investigation-text">
              <p className="small"><span className="badge badge-estimate">Written by Claude, not measured</span></p>
              {[...(text.answer as string[]), ...(text.explanation as string[] ?? [])].map((s, i) => (
                <p key={i}>{linkedParts(s, d.refs).map((x, j) => x.ref
                  ? x.ref.startsWith("T") ? <a key={j} className="investigation-ref" href={`#inv-${x.ref}`}>{x.text}</a> : <span key={j} className="investigation-ref">{x.text}</span>
                  : <span key={j}>{x.text}</span>)}</p>
              ))}
            </div>
          )}
          {d.unknowns.length > 0 && <><h4>What we do not know</h4><ul className="small">{d.unknowns.map((u) => <li key={u}>{u}</li>)}</ul></>}
          {d.compared && (
            <>
              <h4>Compared with the first run</h4>
              <table className="iv-table small">
                <thead><tr><th>Test in the first run</th><th>Then</th><th>Now</th><th>Same verdict</th><th>Largest difference</th></tr></thead>
                <tbody>{d.compared.map((c) => <tr key={c.id}><td title={c.hypothesis}>{c.id}</td><td>{c.before}</td><td>{c.now}</td><td>{c.same === null ? "not repeated" : `${c.same ? "yes" : "no"}${c.rules_changed && c.before !== c.now ? ": the app's rules changed in between" : ""}`}</td><td>{differenceText(c)}</td></tr>)}</tbody>
              </table>
            </>
          )}
          <div className="graph-node-actions">
            <a className="btn btn-small btn-secondary" href={api.investigationReportUrl(d.id, "html")} download>Report</a>
            <a className="link-btn small" href={api.investigationReportUrl(d.id, "md")} download>Report as Markdown</a>
            {d.steps.some((s) => s.kind === "result" || s.kind === "trial") && (
              <button type="button" className="link-btn small" disabled={busy || checking} title="The same setup and tests, without Claude. You approve each round again."
                onClick={() => { setChecking(true); api.replayCheck(d.id).then(setCheck).catch((e) => setCheck({ rows: [], note: String(e instanceof Error ? e.message : e) })).finally(() => setChecking(false)); }}>
                {checking ? "Checking..." : "Repeat the same tests..."}</button>
            )}
            {d.setup && <a className="link-btn small" href={api.setupFileUrl(d.id)} download title="Only the question and the setup, without results. Someone else can open it and run it.">Save the setup as a file</a>}
            <button type="button" className="link-btn small" disabled={busy} onClick={() => void remove()}>Delete</button>
          </div>
          {check && <BeforeRepeat check={check} busy={busy} cancel={() => setCheck(null)} go={() => act(() => api.replayInvestigation(d.id))} />}
        </section>
      )}

      {(w?.kind === "setup" || (d.status === "paused" && !d.setup)) && registry && (
        <SetupForm key={d.id} d={d} registry={registry} busy={busy} approve={(s, use_rule) => act(() => api.approveInvestigation(d.id, { ...s, use_rule }))} />
      )}
      {w?.kind === "round" && <Round key={w.step} d={d} busy={busy} approve={(approve) => decide({ approve })} />}
      {w?.kind === "explanations" && <ExplanationChoice key={w.step} d={d} busy={busy} choose={(explanations) => decide({ explanations })} />}
      {w?.kind === "prompts" && <Prompts key={w.step} d={d} busy={busy} decide={decide} />}
      {w?.kind === "question" && <Question key={w.step} text={w.text ?? ""} busy={busy} answer={(answer) => decide({ answer })} />}
      {w?.kind === "wrong_answer" && (
        <section className="card">
          <h3>The model gives another answer</h3>
          <p>You expected <span className="mono">{displayToken(w.expected ?? "")}</span>. The model's most likely next words are:</p>
          <ul>{w.top?.map((t) => <li key={t.token_id}><span className="mono">{displayToken(t.token)}</span> {(t.prob * 100).toFixed(1)}%</li>)}</ul>
          <div className="graph-node-actions">
            <button type="button" className="btn btn-small" disabled={busy} onClick={() => void decide({ do: "model" })}>Explain what the model said</button>
            {w.expected_token_id != null && <button type="button" className="btn btn-small" disabled={busy} onClick={() => void decide({ do: "expected" })}>Explain the expected answer</button>}
            <button type="button" className="btn btn-secondary btn-small" disabled={busy} onClick={() => void decide({ do: "stop" })}>End here</button>
          </div>
        </section>
      )}

      {d.setup && (
        <details className="card small">
          <summary>Setup (locked)</summary>
          <dl className="graph-kv">
            <dt>Prompt</dt><dd className="mono">{d.setup.prompt}</dd>
            <dt>Answer to explain</dt><dd className="mono">{displayToken(d.setup.answer)}</dd>
            <dt>What counts as an answer</dt><dd>{d.setup.criterion}</dd>
            {typeof d.setup.fits_question === "boolean" && <><dt>Answers the question?</dt><dd>{d.setup.fits_question ? "Yes, you said before the first test" : "No, you said"}</dd></>}
            <dt>Approval of tests</dt><dd>{d.setup.unattended ? "All in advance, within the limits" : "Round by round"}</dd>
            {(d.setup.other_prompts?.length ?? 0) > 0 && <><dt>Other prompts</dt><dd className="mono">{d.setup.other_prompts!.join(" / ")}</dd></>}
            <dt>Model</dt><dd>{d.setup.load.model_id}, {d.setup.load.transcoder_set_id}</dd>
          </dl>
        </details>
      )}
      {d.rivals && <RivalsView r={d.rivals} />}
      {(d.earlier?.length ?? 0) > 0 && (
        <section className="card">
          <h3>Seen before</h3>
          <p className="small muted">Earlier work on the same model. It is listed for you and does not count as evidence here.</p>
          <ul className="small">{d.earlier!.map((x) => <li key={x.id}>{x.question}: {x.label} ({x.why})</li>)}</ul>
        </section>
      )}
      {d.tests.length > 0 && (
        <section className="card plans">
          <h3>Tests ({d.tests.length})</h3>
          {[...d.tests].map((t) => <TestCard key={t.ref} name={t.ref} plan={t} />)}
        </section>
      )}
      {d.experiments.length > 0 && (
        <p className="small">Everything it runs is an ordinary experiment:{" "}
          {d.experiments.map((e, i) => <span key={e.id}>{i > 0 && ", "}<button type="button" className="link-btn" onClick={() => onOpenExperiment(e.id)}>{e.prompt}</button></span>)}
        </p>
      )}
      <Notes target="investigation" targetId={d.id} />
      <Record d={d} />
    </>
  );
}

/** What is different here, shown before anything is repeated (ADR-012). */
function BeforeRepeat({ check, busy, cancel, go }: { check: ReplayCheck; busy: boolean; cancel: () => void; go: () => Promise<void> }) {
  const other = check.rows.filter((r) => !r.same);
  return (
    <div className="file-contents">
      <h4>Before you repeat it</h4>
      {check.note && <p className="note small">{check.note}</p>}
      {check.rows.length > 0 && (other.length === 0 ? <p className="small">{check.note ? "The model version is the same as the first time." : "Same GPU, model version and software as the first time."}</p> : (
        <>
          <p className="small">These differ from the first time, so small differences in the numbers are possible:</p>
          <div className="table-scroll"><table className="iv-table small">
            <thead><tr><th /><th>First time</th><th>Here</th></tr></thead>
            <tbody>{other.map((r) => <tr key={r.what}><td>{r.what}</td><td className="mono">{r.then}</td><td className="mono">{r.now}</td></tr>)}</tbody>
          </table></div>
        </>
      ))}
      <p className="small muted">It runs the same setup and tests, without Claude. You approve each round again. A test that does not exist here is named, and nothing else is run instead.</p>
      <div className="run-row">
        <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void go()}>Repeat</button>
        <button type="button" className="btn btn-secondary" disabled={busy} onClick={cancel}>Cancel</button>
      </div>
    </div>
  );
}

function TestCard({ name, plan: p }: { name?: string; plan: ExperimentPlan }) {
  return (
    <article className="plan" id={name && `inv-${name}`} aria-label={p.spec.hypothesis}>
      <p>{name && <strong>{name} </strong>}<span className="badge">{TEMPLATE_NAMES[p.spec.template]}</span> <strong>{p.spec.hypothesis}</strong></p>
      <p className="small"><strong>Prediction:</strong> {p.spec.prediction.text}</p>
      <p className="small"><strong>Other explanation:</strong> {p.spec.rival}</p>
      {p.spec.features.length <= 2 && p.spec.features.map((f) => (
        <p key={`${f.layer}:${f.position}:${f.feature}`} className="small muted">L{f.layer}:{f.feature} on {displayToken(f.word)}: {f.label ? `${f.label} (${f.label_status})` : "no description"}</p>
      ))}
      {p.status === "suggested" && p.spec.checks.notes.map((n) => <p key={n} className="small note">{n}</p>)}
      {p.state === "queued" || p.state === "running" ? <p className="small muted">Running...</p> : null}
      {p.verdict && <p className="small"><span className={`badge badge-ev ${VERDICT_BADGE[p.verdict.id]}`}>{p.verdict.label}</span> {p.verdict.reasons[0]}</p>}
      {p.outcome && <ul className="small">{p.outcome.parts.map((x) => <li key={x.text}>{x.text}: <span className="mono">{x.measured}</span></li>)}</ul>}
      {p.message && <p className="small note">{p.message}</p>}
    </article>
  );
}

function SetupForm({ d, registry, busy, approve }: {
  d: InvestigationDetail; registry: ModelsResponse; busy: boolean; approve: (s: InvestigationSetup, useRule: boolean) => Promise<void>;
}) {
  const given = d.waiting?.setup;
  const [s, setS] = useState<InvestigationSetup>(() => {
    const model = defaultModelId(registry.models);
    return given ?? { prompt: "", answer: "", criterion: "", load: defaultLoad(model, reconcileTranscoder(registry.transcoder_sets, model, "")), limits: LIMITS };
  });
  const set = (change: Partial<InvestigationSetup>) => setS((x) => ({ ...x, ...change }));
  const [others, setOthers] = useState((given?.other_prompts ?? []).join("\n"));
  const failed = d.chooser === "claude" && !given;
  const lines = s.unattended || s.compare ? promptLines(others).filter((l) => l !== s.prompt.trimEnd()) : [];
  const final = { ...s, unattended: !!s.unattended, other_prompts: lines };
  const setSpec = registry.transcoder_sets.find((t) => t.id === s.load.transcoder_set_id);
  const block = !s.prompt.trim() || !s.answer.trim() || !s.criterion.trim() ? "Fill in the prompt, the answer and what counts as an answer." : limitProblem(s.limits) ?? otherPromptsProblem(lines, s.limits)
    ?? (typeof s.fits_question === "boolean" ? null : "Say whether this answers your question.");
  return (
    <section className="card form">
      <h3>{given ? (d.chooser === "claude" ? "Claude's proposal" : "Setup from a file") : "Setup"}</h3>
      <p className="small muted">Change what you like. After you approve it, nobody can change it, so the result cannot bend the question.</p>
      {d.waiting?.note && <p className="note small">{d.waiting.note}</p>}
      <label className="field"><span>Prompt, ending right before the answer</span>
        <textarea rows={2} spellCheck={false} value={s.prompt} onChange={(e) => set({ prompt: e.target.value, fits_question: null })} disabled={busy} placeholder="The capital of the state containing Dallas is" /></label>
      <div className="row">
        <label className="field"><span>Answer to explain (most words start with a space)</span>
          <input type="text" value={s.answer} onChange={(e) => set({ answer: e.target.value, fits_question: null })} disabled={busy} placeholder=" Austin" /></label>
        <label className="field"><span>Model</span>
          <select value={s.load.model_id} disabled={busy} onChange={(e) => set({ load: { ...s.load, model_id: e.target.value, transcoder_set_id: reconcileTranscoder(registry.transcoder_sets, e.target.value, "") } })}>
            {registry.models.map((m) => <option key={m.id} value={m.id}>{m.display_name}</option>)}
          </select></label>
        <label className="field"><span>Transcoder set <Help term="transcoder" /></span>
          <select value={s.load.transcoder_set_id} disabled={busy} onChange={(e) => set({ load: { ...s.load, transcoder_set_id: e.target.value } })}>
            {transcodersFor(registry.transcoder_sets, s.load.model_id).map((t) => <option key={t.id} value={t.id}>{t.id}</option>)}
          </select></label>
      </div>
      {setSpec && <ModelCheckNote set={setSpec} />}
      <label className="field"><span>What would count as an answer to your question?</span>
        <textarea rows={2} value={s.criterion} onChange={(e) => set({ criterion: e.target.value })} disabled={busy} placeholder="A feature about Texas that the answer needs" /></label>
      <div className="row">
        {(Object.keys(LIMIT_WORDS) as (keyof InvestigationLimits)[]).filter((k) => k !== "questions" || d.chooser === "claude").map((k) => (
          <label key={k} className="field narrow"><span>{LIMIT_WORDS[k]}, at most</span>
            <input type="number" min={1} value={Number.isNaN(s.limits[k]) ? "" : s.limits[k]} disabled={busy}
              onChange={(e) => set({ limits: { ...s.limits, [k]: e.target.valueAsNumber } })} /></label>
        ))}
      </div>
      <fieldset className="investigation-choice">
        <legend className="small"><strong>What kind of investigation?</strong></legend>
        <label><input type="radio" name="compare" checked={!s.compare} onChange={() => set({ compare: false })} disabled={busy} /> One idea after another: is this feature needed? The quick one.</label>
        <label><input type="radio" name="compare" checked={!!s.compare} onChange={() => set({ compare: true, limits: { ...s.limits, tests: Math.max(20, s.limits.tests || 0) } })} disabled={busy} /> Is it this, or that? Two or three explanations compete, and only tests on which they disagree are run.</label>
      </fieldset>
      <fieldset className="investigation-choice">
        <legend className="small"><strong>Who approves the tests?</strong></legend>
        <label><input type="radio" name="approval" checked={!s.unattended} onChange={() => set({ unattended: false })} disabled={busy} /> {s.compare ? "I choose the explanations. Their tests then run without asking." : "I do, up to 4 at a time. I see every prediction before it is tested."}</label>
        <label><input type="radio" name="approval" checked={!!s.unattended} onChange={() => set({ unattended: true })} disabled={busy} /> I approve all tests now, within the limits above. It runs without asking, and I see the predictions afterwards. Each is still locked before its test. Stop works at any time.</label>
      </fieldset>
      {(s.unattended || s.compare) && (
        <label className="field"><span>Other prompts of the same kind, 5 to 9, one per line (optional)</span>
          <textarea rows={5} spellCheck={false} value={others} onChange={(e) => setOthers(e.target.value)} disabled={busy} placeholder={"The capital of the state containing Miami is\nThe capital of the state containing Chicago is"} />
          <span className="small muted">Used to check whether a supported result holds elsewhere{s.compare && ", and to replace words by others that fit. Prompts of the same form, with one word changed, work best"}. Without them, it stops and asks you at that point. It also asks you if the model does not give the answer above.</span></label>
      )}
      <fieldset className="investigation-choice">
        <legend className="small"><strong>Does this answer your question?</strong></legend>
        <p className="small">You asked: <em>{d.question}</em></p>
        <p className="small">The app {s.compare ? "tests which word, feature or route of the prompt" : "looks for features that"} the answer <code>{s.answer || "..."}</code> depends on, for the prompt <code>{s.prompt || "..."}</code>. It cannot test anything else.</p>
        <label><input type="radio" name="fits" checked={s.fits_question === true} onChange={() => set({ fits_question: true })} disabled={busy} /> Yes, that would answer my question.</label>
        <label><input type="radio" name="fits" checked={s.fits_question === false} onChange={() => set({ fits_question: false })} disabled={busy} /> No. Then nothing is run, and it ends with "Not enough information". You can also change the prompt.</label>
      </fieldset>
      <div className="row">
        <button type="button" className="btn btn-primary" disabled={busy || block !== null} onClick={() => void approve(final, d.status === "paused")}>
          {s.fits_question === false ? "End it without tests" : d.status === "paused" ? "Approve, and go on without Claude" : "Approve and start"}</button>
        {!failed && d.chooser === "claude" && <button type="button" className="link-btn small" disabled={busy || block !== null} onClick={() => void approve(final, true)}>Approve, but choose tests without Claude</button>}
        {block && <span className="block-reason small">{block}</span>}
      </div>
    </section>
  );
}

/** Up to 4 tests, all predictions in view, one click (ADR-011). */
function Round({ d, busy, approve }: { d: InvestigationDetail; busy: boolean; approve: (a: Record<string, string>) => Promise<void> }) {
  const plans = d.waiting?.plans ?? [];
  const [left, setLeft] = useState<string[]>([]);
  const chosen = plans.filter((p) => !left.includes(p.id));
  const why = d.steps.find((s) => s.n === d.waiting?.step)?.data;
  const seconds = chosen.reduce((n, p) => n + p.spec.checks.estimated_seconds, 0);
  return (
    <section className="card plans">
      <h3>Proposed tests ({plans.length})</h3>
      <p>{why?.reason}</p>
      {why?.open_question && <p className="small muted">Open question: {why.open_question} If it comes true: {why.if_true} If not: {why.if_false}</p>}
      {plans.map((p) => (
        <div key={p.id} className="investigation-pick">
          <label className="small"><input type="checkbox" checked={!left.includes(p.id)} disabled={busy}
            onChange={(e) => setLeft(e.target.checked ? left.filter((x) => x !== p.id) : [...left, p.id])} /> Run this test ({minutes(p.spec.checks.estimated_seconds)})</label>
          <TestCard plan={p} />
        </div>
      ))}
      <div className="graph-node-actions">
        <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void approve(Object.fromEntries(chosen.map((p) => [p.id, p.fingerprint])))}>
          {chosen.length === 0 ? "Run none of these" : `Approve ${chosen.length} and run (${minutes(seconds)})`}</button>
        <span className="small muted">The predictions are locked before anything runs. A test you leave out is not proposed again.</span>
      </div>
    </section>
  );
}

function Prompts({ d, busy, decide }: { d: InvestigationDetail; busy: boolean; decide: (b: { prompts?: string[]; skip?: boolean }) => Promise<void> }) {
  const w = d.waiting!;
  const [text, setText] = useState((w.prompts ?? []).join("\n"));
  const n = promptLines(text).length;
  return (
    <section className="card form">
      <h3>Does it hold on other prompts?</h3>
      <p className="small">A test was supported. Give {w.min} to {w.max} other prompts of the same kind, one per line, each ending right before its answer. Choose them for the question, not for the result you expect.{(w.prompts?.length ?? 0) > 0 && " These are proposals: check and change them."}</p>
      <textarea rows={7} spellCheck={false} value={text} onChange={(e) => setText(e.target.value)} disabled={busy} aria-label="Other prompts, one per line" placeholder={"The capital of the state containing Miami is\nThe capital of the state containing Chicago is"} />
      <div className="graph-node-actions">
        <button type="button" className="btn btn-primary" disabled={busy || n < (w.min ?? 5) || n > (w.max ?? 9)} onClick={() => void decide({ prompts: promptLines(text) })}>Use these {n} prompts</button>
        <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => void decide({ skip: true })}>Skip this check</button>
        <span className="small muted">Builds a graph for each prompt. The check itself is proposed to you before it runs.</span>
      </div>
    </section>
  );
}

function Question({ text, busy, answer }: { text: string; busy: boolean; answer: (a: string) => Promise<void> }) {
  const [a, setA] = useState("");
  return (
    <section className="card form">
      <h3>Claude asks</h3>
      <p>{text}</p>
      <textarea rows={2} value={a} onChange={(e) => setA(e.target.value)} disabled={busy} aria-label="Your answer" />
      <div><button type="button" className="btn btn-primary" disabled={busy || !a.trim()} onClick={() => void answer(a)}>Answer</button></div>
    </section>
  );
}

/** Every step, with the exact text of every message to Claude. */
function Record({ d }: { d: InvestigationDetail }) {
  return (
    <details className="card small">
      <summary>Every step ({d.steps.length})</summary>
      <ol className="investigation-steps">
        {d.steps.map((s) => {
          const text = stepText(s);
          if (!text) return null;
          return (
            <li key={s.n} value={s.n}>
              {text}{s.data.model && <span className="muted"> ({s.data.model})</span>}
              {s.kind === "asked" && <details><summary>The exact text</summary><pre>{[s.data.system, s.data.prompt].filter(Boolean).join("\n\n")}</pre></details>}
              {s.kind === "choice" && (s.data.options?.length ?? 0) > 1 && <details><summary>What it could choose from</summary><ul>{s.data.options!.map((o) => <li key={o.id}>{s.data.chosen?.includes(o.id) ? <strong>{o.id}</strong> : o.id}: {o.text}</li>)}</ul></details>}
            </li>
          );
        })}
      </ol>
    </details>
  );
}
