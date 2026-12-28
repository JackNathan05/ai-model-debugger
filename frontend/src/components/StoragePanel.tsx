import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { StorageKind, StorageOverview, StorageRow } from "../types";
import { plural, sizeText } from "../workspace";
import { ErrorBox } from "./ErrorBox";

const KINDS: Record<StorageKind, string> = { graphs: "Full graphs", activations: "Activation captures" };

/** What takes up space, and deleting the files that can be made again (ADR-012). Nothing is ever deleted by itself. */
export function StoragePanel() {
  const [s, setS] = useState<StorageOverview | null>(null);
  const [asking, setAsking] = useState<{ row: StorageRow; kinds: StorageKind[] } | null>(null);
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const reload = useCallback(() => { api.storage().then(setS).catch(setError); }, []);
  useEffect(reload, [reload]);

  async function remove() {
    if (!asking) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.deleteBigFiles(asking.row.project_id, asking.kinds);
      setDone(`${plural(r.deleted, "file")} deleted, ${sizeText(r.freed)} freed.`);
      setAsking(null);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
      reload();
    }
  }

  const all = (k: "results" | StorageKind) => sizeText(s?.projects.reduce((n, r) => n + r[k], 0) ?? 0);
  return (
    <>
      <h2 className="panel-title">Storage</h2>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {done && <p className="small" role="status">{done}</p>}
      {!s && error === null && <p className="muted">Measuring...</p>}
      {s && (
        <section className="card">
          <p className="small">The app never deletes anything by itself. Results are small and always stay. The big files can be made again on the GPU.</p>
          <div className="table-scroll">
            <table className="iv-table">
              <thead><tr><th>Project</th><th>Results</th><th>Full graphs</th><th>Activation captures</th><th /></tr></thead>
              <tbody>
                {s.projects.map((r) => (
                  <tr key={r.project_id ?? ""}>
                    <td>{r.title}</td><td>{sizeText(r.results)}</td>
                    <td>{sizeText(r.graphs)}{r.n_graphs > 0 && <span className="muted small"> ({plural(r.n_graphs, "file")})</span>}</td>
                    <td>{sizeText(r.activations)}{r.n_activations > 0 && <span className="muted small"> ({plural(r.n_activations, "file")})</span>}</td>
                    <td>{r.graphs + r.activations > 0 && (
                      <button type="button" className="link-btn" disabled={busy} onClick={() => { setDone(null); setAsking({ row: r, kinds: (["graphs", "activations"] as const).filter((k) => r[k] > 0) }); }}>Delete the big files...</button>
                    )}</td>
                  </tr>
                ))}
                <tr><td><strong>All</strong></td><td>{all("results")}</td><td>{all("graphs")}</td><td>{all("activations")}</td><td /></tr>
              </tbody>
            </table>
          </div>
          <p className="small muted">
            Free on this disk: {sizeText(s.free)}.
            {s.unknown.files > 0 && ` ${plural(s.unknown.files, "file")} (${sizeText(s.unknown.bytes)}) ${s.unknown.files === 1 ? "belongs" : "belong"} to no saved experiment, and the app leaves ${s.unknown.files === 1 ? "it" : "them"} alone.`}
            {" "}Files on a rented machine are not counted here. They are deleted with the machine.
          </p>
        </section>
      )}
      {asking && s && (
        <section className="card" role="alertdialog" aria-label="Delete the big files">
          <h3>Delete the big files of "{asking.row.title}"?</h3>
          {(Object.keys(KINDS) as StorageKind[]).filter((k) => asking.row[k] > 0).map((k) => (
            <p key={k}>
              <label><input type="checkbox" checked={asking.kinds.includes(k)} disabled={busy}
                onChange={(e) => setAsking({ ...asking, kinds: e.target.checked ? [...asking.kinds, k] : asking.kinds.filter((x) => x !== k) })} /> {KINDS[k]}, {sizeText(asking.row[k])}</label>
              <br /><span className="small muted">Afterwards: {s.after[k]}</span>
            </p>
          ))}
          <p className="small">All results, notes and reports stay as they are. Deleting cannot be undone.</p>
          <div className="run-row">
            <button type="button" className="btn btn-danger" disabled={busy || asking.kinds.length === 0} onClick={() => void remove()}>{busy ? "Deleting..." : `Delete ${sizeText(asking.kinds.reduce((n, k) => n + asking.row[k], 0))}`}</button>
            <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => setAsking(null)}>Cancel</button>
          </div>
        </section>
      )}
    </>
  );
}
