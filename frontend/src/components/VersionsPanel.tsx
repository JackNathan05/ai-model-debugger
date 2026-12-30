import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { changeText, featureKey, markOf, questionAbout, watchSummary } from "../versions";
import type { WatchAlarm, WatchDetail, WatchRow } from "../types";
import { ErrorBox } from "./ErrorBox";

const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

/** Saved comparisons of two versions of a model on a watch list (ADR-018). */
export function VersionsPanel({ onInvestigate }: { onInvestigate: (question: string) => void }) {
  const [rows, setRows] = useState<WatchRow[] | null>(null);
  const [open, setOpen] = useState<WatchDetail | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => { api.listWatch().then(setRows).catch(setError); }, []);
  useEffect(load, [load]);
  return (
    <>
      <h2 className="panel-title">Versions of a model</h2>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {open ? (
        <Comparison w={open} onBack={() => { setOpen(null); load(); }} onChange={setOpen} onError={setError} onInvestigate={onInvestigate} />
      ) : (
        <section className="card">
          <p className="small">Did a new version of a model change inside, and not only in its answers? A command reads your watch list with both versions; the result appears here. Everything stays on this computer.</p>
          <pre className="small code-block">python -m aimd.watch my_list.json qwen3-0.6b-plt-lowl0 --new path/to/new_version</pre>
          {!rows && error === null && <p className="muted">Loading...</p>}
          {rows?.length === 0 && <p className="muted">No comparison yet.</p>}
          {!!rows?.length && (
            <div className="table-scroll"><table className="iv-table">
              <thead><tr><th>Watch list</th><th>New version</th><th>Prompts</th><th>Answers changed</th><th>Alarms</th><th>Date</th></tr></thead>
              <tbody>{rows.map((r) => (
                <tr key={r.id}>
                  <td><button type="button" className="link-btn" onClick={() => void api.getWatch(r.id).then(setOpen, setError)}>{r.name}</button></td>
                  <td>{r.new}</td><td>{r.n}</td><td>{r.answers_changed}</td>
                  <td>{!r.enough ? "too few prompts" : r.uncertain ? `${r.alarms}, uncertain` : r.alarms}</td><td>{new Date(r.created_at).toLocaleDateString()}</td>
                </tr>))}</tbody>
            </table></div>
          )}
        </section>
      )}
    </>
  );
}

function Comparison({ w, onBack, onChange, onError, onInvestigate }: { w: WatchDetail; onBack: () => void; onChange: (w: WatchDetail) => void; onError: (e: unknown) => void; onInvestigate: (q: string) => void }) {
  const [marking, setMarking] = useState<{ key: string; mark: "expected" | "not_important" } | null>(null);
  const [reason, setReason] = useState("");
  const [sure, setSure] = useState(false);
  const mark = async (a: WatchAlarm, value: "expected" | "not_important" | null, why = "") => {
    try {
      onChange(await api.markWatch(w.id, { layer: a.layer, feature: a.feature, mark: value, reason: why }));
      setMarking(null);
      setReason("");
    } catch (e) { onError(e); }
  };
  const open = w.alarms.filter((a) => !markOf(w, a)), marked = w.alarms.filter((a) => markOf(w, a));
  const row = (a: WatchAlarm, alarm: boolean) => {
    const m = alarm ? markOf(w, a) : null, key = featureKey(a);
    return (
      <tr key={key}>
        <td>Layer {a.layer}, feature {a.feature}{a.chosen && <> <span className="badge">chosen</span></>}</td>
        <td>{changeText(a)}</td><td>{a.prompts}</td>
        <td>{a.wrong > 0 ? `on ${a.wrong} ${a.wrong === 1 ? "prompt" : "prompts"}` : "no"}</td>
        {alarm && <td>
          {m ? <span className="small">{m.mark === "expected" ? "Expected" : "Not important"}: {m.reason} <button type="button" className="link-btn" onClick={() => void mark(a, null)}>Take back</button></span>
            : marking?.key === key ? (
              <form className="row" onSubmit={(e) => { e.preventDefault(); void mark(a, marking.mark, reason); }}>
                <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why?" aria-label="Why" maxLength={1000} autoFocus />
                <button type="submit" className="btn" disabled={!reason.trim()}>Save</button>
                <button type="button" className="link-btn" onClick={() => setMarking(null)}>Cancel</button>
              </form>
            ) : (
              <span className="row small">
                <button type="button" className="link-btn" onClick={() => onInvestigate(questionAbout(w, a))}>Investigate this</button>
                <button type="button" className="link-btn" onClick={() => setMarking({ key, mark: "expected" })}>Expected</button>
                <button type="button" className="link-btn" onClick={() => setMarking({ key, mark: "not_important" })}>Not important</button>
              </span>
            )}
        </td>}
      </tr>
    );
  };
  const head = (alarm: boolean) => <thead><tr><th>Feature</th><th>Change</th><th>Prompts it fires on</th><th title="Both happened on the same prompt. Whether one causes the other needs a test.">Same prompt as a changed answer</th>{alarm && <th></th>}</tr></thead>;
  return (
    <>
      <button type="button" className="link-btn investigation-back" onClick={onBack}>Back to the list</button>
      <section className="card">
        <h3>{w.name}</h3>
        <p className="small muted">Before: {w.reference}<br />After: {w.new}</p>
        <p><strong>{watchSummary(w)}</strong></p>
        <p className="small">The features miss {pct(w.fit.before)} of what the model's MLPs do before, and {pct(w.fit.after)} after. {w.fit.worse && "That is more than 1.2 times as much: they were made for the old version and may name the wrong changes."}</p>
      </section>
      {open.length > 0 && <section className="card"><h3>{w.uncertain ? "Changes (uncertain)" : "Alarms"}</h3><div className="table-scroll"><table className="iv-table small">{head(true)}<tbody>{open.map((a) => row(a, true))}</tbody></table></div>
        <p className="small muted">"Same prompt as a changed answer" is not a cause. "Investigate this" tests the feature in the old version, the one this app can load.</p></section>}
      {marked.length > 0 && <details className="card"><summary>{marked.length} marked by you</summary><table className="iv-table small">{head(true)}<tbody>{marked.map((a) => row(a, true))}</tbody></table></details>}
      <section className="card">
        <h3>Answers</h3>
        <div className="table-scroll"><table className="iv-table small">
          <thead><tr><th>Prompt</th><th>Before</th><th>After</th></tr></thead>
          <tbody>{[...w.answers].sort((a, b) => Number(b.changed) - Number(a.changed)).map((a) => (
            <tr key={a.i}><td className="mono">{w.saved.before[a.i]!.prompt}</td>
              <td className="mono">{a.before.token} ({pct(a.before.prob)}){a.wrong_before && " wrong"}</td>
              <td className="mono">{a.changed ? <strong>{a.after.token}</strong> : a.after.token} ({pct(a.after.prob)}){a.wrong_after && " wrong"}</td></tr>))}</tbody>
        </table></div>
      </section>
      <details className="card"><summary>Layer by layer</summary>
        <table className="iv-table small"><thead><tr><th>Layer</th><th>Missed before</th><th>Missed after</th><th>Active per word before</th><th>After</th></tr></thead>
          <tbody>{w.layers.map((l) => <tr key={l.layer}><td>{l.layer}</td><td>{pct(l.miss_before)}</td><td>{pct(l.miss_after)}</td><td>{l.active_before.toFixed(0)}</td><td>{l.active_after.toFixed(0)}</td></tr>)}</tbody></table>
      </details>
      {w.others.length > 0 && <details className="card"><summary>{w.others.length} smaller or irregular differences</summary><p className="small muted">These may be chance.</p>
        <table className="iv-table small">{head(false)}<tbody>{w.others.slice(0, 100).map((a) => row(a, false))}</tbody></table></details>}
      {sure ? <p className="row"><span>Delete this comparison and its history for good?</span><button type="button" className="btn" onClick={() => void api.deleteWatch(w.id).then(onBack, onError)}>Delete</button><button type="button" className="link-btn" onClick={() => setSure(false)}>Keep</button></p>
        : <button type="button" className="link-btn" onClick={() => setSure(true)}>Delete this comparison</button>}
    </>
  );
}
