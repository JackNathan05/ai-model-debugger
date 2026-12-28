import { useEffect, useState } from "react";
import { api } from "../api";
import { LIMIT_WORDS } from "../investigations";
import { displayToken } from "../logic";
import { VERDICT_BADGE } from "../plans";
import type { Comparison, InvestigationLimits, VerdictId } from "../types";
import { DIFFERS } from "../workspace";
import { ErrorBox } from "./ErrorBox";

/** 2 to 4 investigations next to each other, from saved verdicts only (ADR-012). Nothing is added up. */
export function ComparePanel({ ids, onClose, onOpen }: { ids: string[]; onClose: () => void; onOpen: (id: string) => void }) {
  const [c, setC] = useState<Comparison | null>(null);
  const [error, setError] = useState<unknown>(null);
  const key = ids.join(",");
  useEffect(() => {
    const ctl = new AbortController();
    setC(null);
    api.compareInvestigations(key.split(","), ctl.signal).then((r) => { if (!ctl.signal.aborted) setC(r); }).catch((e) => { if (!ctl.signal.aborted) setError(e); });
    return () => ctl.abort();
  }, [key]);

  const rows: [string, keyof typeof DIFFERS | null, (i: Comparison["investigations"][number]) => React.ReactNode][] = [
    ["Result", null, (i) => <><strong>{i.conclusion?.label ?? "Not ended"}</strong><br /><span className="small">{i.conclusion?.text}</span></>],
    ["Prompt", "prompt", (i) => <span className="mono">{i.setup?.prompt}</span>],
    ["Answer to explain", "answer", (i) => <span className="mono">{displayToken(i.setup?.answer ?? "")}</span>],
    ["What counts as an answer", "criterion", (i) => i.setup?.criterion],
    ["Model", "model", (i) => i.setup?.load.model_id],
    ["Feature set", "features", (i) => i.setup?.load.transcoder_set_id],
    ["Used, of its limits", "limits", (i) => i.setup && (["tests", "jobs", "minutes", "prompts"] as (keyof InvestigationLimits)[]).map((k) => `${LIMIT_WORDS[k]}: ${i.used[k]} of ${i.setup!.limits[k]}`).join(", ")],
    ["Tests", null, (i) => i.tests.length === 0 ? "None" : <ul className="small">{i.tests.map((t) => <li key={t.id}><strong>{t.id}</strong> {t.hypothesis}: {t.verdict}</li>)}</ul>],
  ];
  return (
    <>
      <button type="button" className="link-btn investigation-back" onClick={onClose}>Back to the project</button>
      <h2 className="panel-title">Compare investigations</h2>
      {error !== null && <ErrorBox error={error} />}
      {!c && error === null && <p className="muted">Loading...</p>}
      {c && (
        <>
          <section className="card">
            {c.notes.map((n) => <p key={n} className="small note compare-note">{n}</p>)}
            <p className="small">{c.differs.length === 0 ? "They have the same setup." : `Their setups differ in ${c.differs.map((d) => DIFFERS[d]).join(", ")}.`}</p>
            <div className="table-scroll">
              <table className="iv-table compare-table">
                <thead><tr><th />{c.investigations.map((i) => <th key={i.id}><button type="button" className="link-btn" onClick={() => onOpen(i.id)}>{i.question}</button><br /><span className="small muted">{new Date(i.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}{i.from_file && ", from a file"}</span></th>)}</tr></thead>
                <tbody>{rows.map(([name, k, of]) => (
                  <tr key={name} className={k && c.differs.includes(k) ? "differs" : undefined}><th scope="row">{name}{k && c.differs.includes(k) && <span className="small"> (differs)</span>}</th>{c.investigations.map((i) => <td key={i.id}>{of(i)}</td>)}</tr>
                ))}</tbody>
              </table>
            </div>
          </section>
          <section className="card">
            <h3>Features tested in more than one</h3>
            {c.shared.length === 0 ? <p className="small muted">None.</p> : (
              <div className="table-scroll">
                <table className="iv-table compare-table">
                  <thead><tr><th>Feature</th>{c.investigations.map((i) => <th key={i.id}>{i.question}<br /><span className="small muted">{new Date(i.created_at).toLocaleTimeString(undefined, { timeStyle: "short" })}</span></th>)}</tr></thead>
                  <tbody>{c.shared.map((f) => (
                    <tr key={`${f.set}/${f.layer}/${f.feature}`}>
                      <th scope="row"><span className="mono">L{f.layer}:{f.feature}</span><br /><span className="small muted">{f.label ?? "no description"}</span></th>
                      {c.investigations.map((i) => <td key={i.id}>{(f.in[i.id] ?? []).map((t) => (
                        <p key={t.test} className="small" title={t.hypothesis}>{t.test}: <span className={t.verdict_id ? `badge badge-ev ${VERDICT_BADGE[t.verdict_id as VerdictId]}` : undefined}>{t.verdict}</span>{t.with_others > 0 && ` with ${t.with_others} other features`}</p>
                      ))}{!f.in[i.id] && <span className="small muted">not tested</span>}</td>)}
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            )}
            <p className="small muted">{c.other_features} other {c.other_features === 1 ? "feature was" : "features were"} tested in only one of them.</p>
          </section>
        </>
      )}
    </>
  );
}
