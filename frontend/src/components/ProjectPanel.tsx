import { useEffect, useState } from "react";
import { MOCK_MODE, api } from "../api";
import { STATUS_WORDS } from "../investigations";
import type { Project, ProjectDetail, ProjectFileContents, ProjectSummary } from "../types";
import { compareProblem, plural, projectTree, sizeText } from "../workspace";
import { ComparePanel } from "./ComparePanel";
import { ErrorBox } from "./ErrorBox";
import { Notes } from "./Notes";

interface Props {
  detail: ProjectDetail;
  projects: ProjectSummary[];
  /** Said once, after a project file was opened. */
  messages: string[];
  onChanged: () => void;
  /** The project is gone. */
  onDeleted: () => void;
  onOpenInvestigation: (id: string) => void;
  onOpenExperiment: (id: string) => void;
}

const date = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** One project, or what is in none (ADR-012). */
export function ProjectPanel({ detail, projects, messages, onChanged, onDeleted, onOpenInvestigation, onOpenExperiment }: Props) {
  const p = detail.project;
  const [picked, setPicked] = useState<string[]>([]);
  const [comparing, setComparing] = useState<string[] | null>(null);
  const [to, setTo] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const tree = projectTree(detail);
  const pick = (id: string) => setPicked((x) => (x.includes(id) ? x.filter((y) => y !== id) : [...x, id]));
  const invs = detail.investigations.filter((i) => picked.includes(i.id));
  const exps = tree.experiments.filter((e) => picked.includes(e.id));
  const cannotCompare = compareProblem(invs);
  const fixed = [...invs, ...exps].some((x) => x.from_file);

  async function act(call: () => Promise<unknown>, after: () => void = onChanged) {
    setBusy(true);
    setError(null);
    try {
      await call();
      after();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  if (comparing) return <ComparePanel ids={comparing} onClose={() => setComparing(null)} onOpen={onOpenInvestigation} />;
  return (
    <>
      <h2 className="panel-title">{p ? p.title : "Not in a project"}</h2>
      {messages.map((m) => <p key={m} className="note small">{m}</p>)}
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {p?.from_file && (
        <p className="note small">
          Opened from a project file on {date(p.from_file.opened_at)} (saved on {date(p.from_file.exported_at)}). You can read it, not change it. The checksum shows that the
          file is undamaged, not that its results are true. Repeat its investigations to check them.
        </p>
      )}
      {p ? <About key={p.id} p={p} busy={busy} save={(c) => act(() => api.updateProject(p.id, c))} /> : (
        <p className="small muted">Pick what belongs together below, and move it into a project. New work goes into the project that is open.</p>
      )}

      <section className="card">
        <h3>In {p ? "this project" : "no project"}</h3>
        {detail.investigations.length + detail.experiments.length === 0 && <p className="small muted">Nothing yet.</p>}
        {tree.investigations.length > 0 && <h4>Investigations ({tree.investigations.length})</h4>}
        <ul className="pick-list">
          {tree.investigations.map(({ investigation: i, experiments }) => (
            <li key={i.id}>
              <input type="checkbox" checked={picked.includes(i.id)} onChange={() => pick(i.id)} aria-label={`Pick ${i.question}`} />
              <span>
                <button type="button" className="link-btn pick-title" onClick={() => onOpenInvestigation(i.id)}>{i.question}</button><br />
                <span className="small muted">{i.conclusion?.label ?? STATUS_WORDS[i.status]} · {plural(experiments.length, "experiment")} · {date(i.created_at)}{i.repeated && ` · ${i.repeated.text}`}</span>
              </span>
            </li>
          ))}
        </ul>
        {tree.experiments.length > 0 && <h4>{tree.investigations.length > 0 ? "Other experiments" : "Experiments"} ({tree.experiments.length})</h4>}
        <ul className="pick-list">
          {tree.experiments.map((e) => (
            <li key={e.id}>
              <input type="checkbox" checked={picked.includes(e.id)} onChange={() => pick(e.id)} aria-label={`Pick ${e.title || e.prompt}`} />
              <span><button type="button" className="link-btn pick-title" onClick={() => onOpenExperiment(e.id)}>{e.title || e.prompt}</button><br />
                <span className="small muted">{e.title ? `${e.prompt} · ` : ""}{date(e.created_at)}</span></span>
            </li>
          ))}
        </ul>
        {picked.length > 0 && (
          <div className="run-row">
            <strong className="small">{invs.length + exps.length} picked</strong>
            <select value={to} onChange={(e) => setTo(e.target.value)} aria-label="Move to" disabled={busy || fixed}>
              <option value="">Move to...</option>
              {p && <option value="none">Not in a project</option>}
              {projects.filter((x) => x.id !== p?.id && !x.from_file).map((x) => <option key={x.id} value={x.id}>{x.title}</option>)}
            </select>
            <button type="button" className="btn btn-small" disabled={busy || !to || fixed} onClick={() => void act(
              () => api.moveToProject(to === "none" ? null : to, exps.map((e) => e.id), invs.map((i) => i.id)), () => { setPicked([]); setTo(""); onChanged(); })}>Move</button>
            <button type="button" className="btn btn-small" disabled={cannotCompare !== null || exps.length > 0} title={cannotCompare ?? undefined} onClick={() => setComparing(invs.map((i) => i.id))}>Compare</button>
            <span className="small muted">{fixed ? "What came with a project file stays in it." : exps.length > 0 && invs.length > 0 ? "Only investigations can be compared." : cannotCompare && invs.length > 0 ? cannotCompare : ""}</span>
          </div>
        )}
        {tree.investigations.length > 0 && <p className="small muted">The experiments of an investigation move with it. Pick 2 to 4 investigations to compare them.</p>}
      </section>

      {p && <Notes target="project" targetId={p.id} />}
      {p && <Share key={`share-${p.id}`} p={p} />}
      {p && (
        <div className="exp-actions">
          <span className="spacer" />
          {p.from_file && (
            <button type="button" className="btn btn-danger" disabled={busy} onClick={() => {
              if (window.confirm(`Delete "${p.title}" and everything that came with its file?\n\nWhat you ran here yourself stays, in no project. This cannot be undone, but you can open the file again.`)) void act(() => api.deleteProject(p.id, true), onDeleted);
            }}>Delete with its contents</button>
          )}
          <button type="button" className="btn btn-danger" disabled={busy} onClick={() => {
            if (window.confirm(`Delete the project "${p.title}"?\n\nIts question, findings and notes on the project and its features are deleted. Its investigations and experiments stay, in no project. This cannot be undone.`)) void act(() => api.deleteProject(p.id, false), onDeleted);
          }}>Delete project</button>
        </div>
      )}
    </>
  );
}

function About({ p, busy, save }: { p: Project; busy: boolean; save: (c: { title?: string; question?: string; findings?: string }) => Promise<void> }) {
  const [title, setTitle] = useState(p.title);
  const [question, setQuestion] = useState(p.question);
  const [findings, setFindings] = useState(p.findings);
  const changes = { ...(title.trim() !== p.title && { title }), ...(question !== p.question && { question }), ...(findings !== p.findings && { findings }) };
  const dirty = Object.keys(changes).length > 0;
  const locked = p.from_file !== null;
  return (
    <section className="card form">
      <label className="field"><span>Title</span><input type="text" value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} disabled={busy} /></label>
      <label className="field"><span>Question</span>
        <textarea rows={2} value={question} onChange={(e) => setQuestion(e.target.value)} readOnly={locked} disabled={busy} placeholder="What do you want to find out in this project?" /></label>
      <label className="field"><span>{locked ? "Findings, written by the maker of the file" : "Your findings"}</span>
        <textarea rows={4} value={findings} onChange={(e) => setFindings(e.target.value)} readOnly={locked} disabled={busy} placeholder="In your own words. The report marks this as written by you, not by the app." /></label>
      <div className="run-row">
        <button type="button" className="btn btn-secondary" disabled={busy || !dirty || !title.trim()} onClick={() => void save(changes)}>Save</button>
        {dirty ? <span className="small muted">Not saved yet.</span> : p.findings_at && <span className="small muted">Findings of {date(p.findings_at)}.</span>}
      </div>
    </section>
  );
}

/** The report, and the project file after showing what is in it. */
function Share({ p }: { p: Project }) {
  const [c, setC] = useState<ProjectFileContents | null>(null);
  const [notes, setNotes] = useState(true);
  const [captures, setCaptures] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState<string | null>(null);
  useEffect(() => { setSaved(null); }, [notes, captures]);

  async function run(call: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setSaved(null);
    try { await call(); } catch (e) { setError(e); } finally { setBusy(false); }
  }
  const off = MOCK_MODE ? " is-disabled" : "";
  return (
    <section className="card">
      <h3>Report and sharing</h3>
      <p className="small">The report always lists every investigation, also those without an answer. For a PDF, print the web page from your browser.</p>
      <div className="exp-actions no-line">
        <a className={`btn btn-secondary${off}`} href={MOCK_MODE ? undefined : api.projectReportUrl(p.id, "html")} download>Download report</a>
        <a className={`link-btn${off}`} href={MOCK_MODE ? undefined : api.projectReportUrl(p.id, "md")} download>Markdown</a>
        <button type="button" className="btn btn-secondary" disabled={busy || MOCK_MODE} onClick={() => void run(async () => setC(await api.projectFileContents(p.id)))}>Save as project file...</button>
        <span className="small muted">One file that someone else can open, read and repeat. It only leaves this computer if you send it.</span>
      </div>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {c && (
        <div className="file-contents">
          <h4>What will be in the file</h4>
          {c.blocked.map((b) => <p key={b} className="note small">{b}</p>)}
          <ul className="small">
            <li>{plural(c.experiments, "experiment")} with {plural(c.jobs, "job")} and all results</li>
            {c.questions.length > 0 && <li>Your questions: {c.questions.map((q) => `"${q}"`).join(", ")}</li>}
            {c.findings && <li>Your findings</li>}
            <li>Texts written by Claude: {c.claude_texts}</li>
            <li><details><summary>{plural(c.prompts.length, "prompt")}</summary><ul>{c.prompts.map((x) => <li key={x} className="mono">{x}</li>)}</ul></details></li>
            {c.added.length > 0 && <li><strong>Added from outside this project, because a test uses it:</strong> {c.added.map((x) => `"${x}"`).join(", ")}</li>}
            {c.mentioned.length > 0 && <li><strong>Prompts of other experiments that a text in this project mentions:</strong> {c.mentioned.map((x) => `"${x}"`).join(", ")}</li>}
            {c.without_settings > 0 && <li>{plural(c.without_settings, "older job")} without the settings it was started with, because the app did not save those yet</li>}
          </ul>
          <p className="small muted">Left out: {c.left_out.join("; ")}.</p>
          <p className="small"><label><input type="checkbox" checked={notes} onChange={(e) => setNotes(e.target.checked)} disabled={busy} /> Include notes ({c.notes})</label></p>
          {c.captures.files > 0 && <p className="small"><label><input type="checkbox" checked={captures} onChange={(e) => setCaptures(e.target.checked)} disabled={busy} /> Include activation captures ({sizeText(c.captures.bytes)})</label></p>}
          <div className="run-row">
            <button type="button" className="btn btn-primary" disabled={busy || c.blocked.length > 0} onClick={() => void run(async () => {
              const f = await api.saveProjectFile(p.id, notes, captures);
              const a = document.createElement("a");
              a.href = URL.createObjectURL(f.blob);
              a.download = f.name;
              a.click();
              setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
              setSaved(`${f.name}, ${sizeText(f.blob.size)}`);
            })}>{busy ? "Saving..." : "Save the file"}</button>
            <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => setC(null)}>Cancel</button>
            {saved && <span className="small" role="status">Saved: {saved}</span>}
          </div>
        </div>
      )}
    </section>
  );
}
