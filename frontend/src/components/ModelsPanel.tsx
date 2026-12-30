import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { circuitFacts, featureRows, hasEffect, isSame, matchRows, promptKinds } from "../compareModels";
import { displayToken } from "../logic";
import type { ModelComparison, ModelComparisonRow, ModelSpec, TranscoderSetSpec } from "../types";
import { ErrorBox } from "./ErrorBox";

const pct = (x: number) => `${Math.round(100 * x)}%`;

/** Saved comparisons of different models on the same prompts (ADR-017). */
export function ModelsPanel({ models, sets }: { models: ModelSpec[]; sets: TranscoderSetSpec[] }) {
  const [rows, setRows] = useState<ModelComparisonRow[] | null>(null);
  const [c, setC] = useState<ModelComparison | null>(null);
  const [prompt, setPrompt] = useState<string | null>(null);
  const [sure, setSure] = useState(false);
  const [all, setAll] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => { api.listModelComparisons().then(setRows).catch(setError); }, []);
  useEffect(load, [load]);
  const name = (set: string) => { const id = sets.find((s) => s.id === set)?.model_id; return models.find((m) => m.id === id)?.display_name ?? set; };
  const back = () => { setC(null); setPrompt(null); setSure(false); setAll(false); load(); };
  const pairs = c ? featureRows(c) : [];
  const shown = all ? pairs : pairs.filter(hasEffect);
  return (
    <>
      <h2 className="panel-title">Compare models</h2>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {!c && (
        <section className="card">
          <p className="small">Do different models reach the same answer in the same way? A command reads your prompts with each model; the result appears here.</p>
          <pre className="small code-block">python -m aimd.compare experiments/facts.json work_folder</pre>
          {!rows && error === null && <p className="muted">Loading...</p>}
          {rows?.length === 0 && <p className="muted">No comparison yet.</p>}
          <ul>{rows?.map((r) => <li key={r.id}><button type="button" className="link-btn" onClick={() => void api.getModelComparison(r.id).then((x) => { setC(x); setPrompt(Object.values(x.facts).flat()[0] ?? null); }, setError)}>{r.name}</button> <span className="muted small">{r.sets.map(name).join(", ")}, {new Date(r.created_at).toLocaleDateString()}</span></li>)}</ul>
        </section>
      )}
      {c && (
        <>
          <button type="button" className="link-btn investigation-back" onClick={back}>Back to the list</button>
          <section className="card">
            <h3>{c.name}: the answers</h3>
            <p className="small">Only prompts that at least two models answer as expected are compared further. Pick one to see it below.</p>
            <div className="table-scroll"><table className="iv-table small">
              <thead><tr><th>Prompt</th>{c.sets.map((s) => <th key={s}>{name(s)}</th>)}</tr></thead>
              <tbody>{promptKinds(c).map(({ prompt: p, kind, compared }) => (
                <tr key={p} aria-selected={p === prompt}>
                  <td>{compared ? <button type="button" className="link-btn mono" onClick={() => setPrompt(p)}>{p}</button> : <span className="mono muted">{p}</span>} <span className="muted">({kind})</span></td>
                  {c.sets.map((s) => { const a = c.answers[s]![p]!; return <td key={s} className="mono">{a.answer.trim() || displayToken(a.answer)} ({pct(a.prob)}){!a.expected && <span className="muted"> not expected</span>}</td>; })}
                </tr>))}</tbody>
            </table></div>
          </section>
          {prompt && (
            <section className="card">
              <h3>Words and circuits: <span className="mono">{prompt}</span></h3>
              <p className="small">How much of the answer's chance is lost or won when everything the graph finds at a word is switched off. Measured, with attention free to change.</p>
              <div className="table-scroll"><table className="iv-table small">
                <thead><tr><th>Model</th><th>Words</th><th>Circuit</th></tr></thead>
                <tbody>{c.sets.map((s) => { const r = c.models[s]?.[prompt]; return (
                  <tr key={s}><td>{name(s)}</td>
                    <td>{r ? r.words.map(([w, n, moved], i) => <span key={i} className="compare-word" title={`${n} features`}><span className="mono">{w}</span> {n === 0 ? "-" : `${moved > 0 ? "+" : ""}${pct(moved)}`}</span>) : "not compared: it does not give the expected answer"}</td>
                    <td>{r && circuitFacts(r, sets.find((x) => x.id === s)?.n_layers ?? null)}</td></tr>); })}</tbody>
              </table></div>
            </section>
          )}
          <section className="card">
            <h3>Features with a partner in the other model</h3>
            <p className="small">Two features are partners if each is the other's best match when both models read the same texts. "No match found" does not mean that the other model lacks it.
              {c.ceiling !== null && <> For comparison: between two feature sets of <em>one</em> model, {pct(c.ceiling)} were matched. Expect about that much between different models, not more.</>}</p>
            <table className="iv-table small"><thead><tr><th>Features in the circuits of</th><th>matched in</th><th>Share</th><th>On mixed-up texts</th></tr></thead>
              <tbody>{matchRows(c).map((m) => <tr key={m.key}><td>{name(m.a)}</td><td>{name(m.b)}</td><td>{m.matched} of {m.asked} ({pct(m.share)})</td><td>{pct(m.luck)}</td></tr>)}</tbody></table>
            <h4>Partners in circuits of the same kind of prompt</h4>
            {c.labels.length === 0 && <p className="muted small">None.</p>}
            {c.labels.length > 0 && <p className="small"><strong>{pairs.filter(isSame).length} of {pairs.length} pairs have the same role on these prompts.</strong> For that, switching off each of the two must clearly change the answer on at least 4 of 5 prompts. In {pairs.filter((l) => !hasEffect(l)).length} pairs neither did on any prompt; often because the feature does not fire there.</p>}
            {shown.length > 0 && <div className="table-scroll"><table className="iv-table small"><thead><tr><th>Kind</th><th>Feature</th><th>Its partner</th><th>Switching it off changes the answer</th><th>What can be said</th></tr></thead>
              <tbody>{shown.map((l, i) => <tr key={i}><td>{l.kind}</td><td>{name(l.a[0])}: layer {l.a[1]}, {l.a[2]}</td><td>{name(l.b[0])}: layer {l.b[1]}, {l.b[2]}</td>
                <td>{l.supported[0][0]} of {l.supported[0][1]} prompts; partner {l.supported[1][0]} of {l.supported[1][1]}</td><td><strong>{l.label}</strong></td></tr>)}</tbody></table></div>}
            {pairs.some((l) => !hasEffect(l)) && <button type="button" className="link-btn" onClick={() => setAll(!all)}>{all ? "Show only pairs with an effect" : `Show all ${pairs.length} pairs`}</button>}
            <p className="small muted">"Same role on these prompts" is the most this app says. It never calls two features equivalent.</p>
          </section>
          {sure ? <p className="row"><span>Delete this comparison for good?</span><button type="button" className="btn" onClick={() => void api.deleteModelComparison(c.id).then(back, setError)}>Delete</button><button type="button" className="link-btn" onClick={() => setSure(false)}>Keep</button></p>
            : <button type="button" className="link-btn" onClick={() => setSure(true)}>Delete this comparison</button>}
        </>
      )}
    </>
  );
}
