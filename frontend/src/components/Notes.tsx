import { useEffect, useState } from "react";
import { api } from "../api";
import { withLinks } from "../workspace";
import type { Note, NoteTarget } from "../types";
import { ErrorBox } from "./ErrorBox";
import { useLab } from "./labContext";

interface Props {
  target: NoteTarget;
  targetId: string;
  /** Only for a note on a feature, which belongs to one project. */
  projectId?: string | null;
  /** Folded away until opened, where space is short. */
  compact?: boolean;
}

const WHAT: Record<NoteTarget, string> = {
  project: "this project", investigation: "this investigation", experiment: "this experiment", graph: "this graph", feature: "this feature", circuit: "this circuit",
};

const date = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** The user's own notes (ADR-012). They change no verdict, and are never sent to Claude. */
export function Notes({ target, targetId, projectId = null, compact }: Props) {
  const [notes, setNotes] = useState<Note[] | null>(null);
  const [text, setText] = useState("");
  const [editing, setEditing] = useState<{ id: string; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const ctl = new AbortController();
    setNotes(null);
    setText("");
    setEditing(null);
    setError(null);
    api.listNotes(target, targetId, projectId, ctl.signal).then((n) => { if (!ctl.signal.aborted) setNotes(n); }).catch((e) => { if (!ctl.signal.aborted) setError(e); });
    return () => ctl.abort();
  }, [target, targetId, projectId]);

  async function change(call: () => Promise<unknown>, after?: () => void) {
    setBusy(true);
    setError(null);
    try {
      await call();
      after?.();
      setNotes(await api.listNotes(target, targetId, projectId));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  const body = (
    <>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {notes?.map((n) => (
        <div key={n.id} className="user-note">
          {editing?.id === n.id ? (
            <>
              <textarea rows={3} value={editing.text} onChange={(e) => setEditing({ id: n.id, text: e.target.value })} disabled={busy} aria-label="Change this note" />
              <button type="button" className="btn btn-small" disabled={busy || !editing.text.trim()} onClick={() => void change(() => api.editNote(n.id, editing.text), () => setEditing(null))}>Save</button>{" "}
              <button type="button" className="link-btn" onClick={() => setEditing(null)}>Cancel</button>
            </>
          ) : (
            <>
              <p>{withLinks(n.text).map((t, i) => t.href ? <a key={i} href={t.href} target="_blank" rel="noopener noreferrer">{t.text}</a> : t.text)}</p>
              <span className="small muted">
                {n.from_file ? "From the opened project file" : "Your note"}, {date(n.updated_at)}{n.updated_at !== n.created_at && " (changed)"}
                {!n.from_file && (
                  <>
                    {" "}<button type="button" className="link-btn" disabled={busy} onClick={() => setEditing({ id: n.id, text: n.text })}>Change</button>{" "}
                    <button type="button" className="link-btn" disabled={busy} onClick={() => { if (window.confirm("Delete this note? This cannot be undone.")) void change(() => api.deleteNote(n.id)); }}>Delete</button>
                  </>
                )}
              </span>
            </>
          )}
        </div>
      ))}
      <textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} disabled={busy} aria-label={`New note on ${WHAT[target]}`} placeholder={`A note on ${WHAT[target]}${target === "project" ? ", such as a link to a paper" : ""}`} />
      <div className="run-row">
        <button type="button" className="btn btn-small" disabled={busy || !text.trim()} onClick={() => void change(() => api.addNote({ target, target_id: targetId, project_id: projectId, text }), () => setText(""))}>Add note</button>
        <span className="small muted">Never counted as evidence, and never sent to Claude.</span>
      </div>
    </>
  );
  const count = notes?.length ? ` (${notes.length})` : "";
  return compact ? (
    <details className="user-notes"><summary className="small">Your notes{count}</summary>{body}</details>
  ) : (
    <section className="card user-notes"><h3>Notes{count}</h3>{body}</section>
  );
}

/** Notes on a feature, in the project of the open experiment, so an idea from one project does not turn up as a fact in another. */
export function FeatureNotes({ setId, layer, feature }: { setId: string | null; layer: number; feature: number }) {
  const lab = useLab();
  if (!setId || !lab?.experiment) return null;
  const project = lab.experiment.project_id ?? null;
  if (!project) return <p className="small muted">Notes on a feature belong to a project. Move this experiment into one to write them.</p>;
  return <Notes compact target="feature" targetId={`${setId}/${layer}/${feature}`} projectId={project} />;
}
