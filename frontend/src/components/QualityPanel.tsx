import { useEffect, useState } from "react";
import { api } from "../api";
import { measured, QUALITY_ROWS } from "../quality";
import type { FeatureQuality, ModelSpec, TranscoderSetSpec } from "../types";
import { ErrorBox } from "./ErrorBox";
import { CHECK_LABEL } from "./ModelCheckNote";

/** How good each feature set is, measured in the same way (ADR-015). */
export function QualityPanel({ models, sets, modelId }: { models: ModelSpec[]; sets: TranscoderSetSpec[]; modelId: string | null }) {
  const [quality, setQuality] = useState<Record<string, FeatureQuality> | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => { api.featureQuality().then(setQuality).catch(setError); }, []);
  const shown = quality ? measured(quality, sets, modelId) : [];
  const missing = quality ? sets.filter((s) => !quality[s.id]) : [];
  const name = (id: string) => models.find((m) => m.id === id)?.display_name ?? id;
  return (
    <>
      <h2 className="panel-title">Feature sets</h2>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {!quality && error === null && <p className="muted">Loading...</p>}
      {quality && (
        <section className="card">
          <p className="small">
            Features are a copy of what the model's MLPs do, and no copy is perfect. These numbers show how good each one is, all measured on the same texts.{" "}
            <strong>Compare only sets for the same model.</strong> A larger model is harder to copy, so there is no score and no ranking.
          </p>
          {shown.length === 0 && <p className="muted">No set was measured yet. The command is <code>python -m aimd.dictionary.quality</code> with the name of a set.</p>}
          {shown.length > 0 && (
            <div className="table-scroll">
              <table className="iv-table">
                <thead><tr><th>What was measured</th>{shown.map(({ set }) => <th key={set.id}>{name(set.model_id)}<br /><span className="muted small">{set.id}{set.folder ? " (trained here)" : ""}</span></th>)}</tr></thead>
                <tbody>
                  <tr><td>Check of the app on it</td>{shown.map(({ set }) => <td key={set.id}>{CHECK_LABEL[set.check ?? "not_checked"]}</td>)}</tr>
                  {QUALITY_ROWS.map((r) => (
                    <tr key={r.key}><td>{r.name}<br /><span className="muted small">{r.means}</span></td>{shown.map(({ set, q }) => <td key={set.id}>{r.show(q)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {shown.filter(({ set }) => set.problems?.length).map(({ set }) => (
            <p key={set.id} className="note small"><strong>{set.id} is not good enough to be used like a published set:</strong> {set.problems!.join("; ")}.</p>
          ))}
          {missing.length > 0 && <p className="small muted">Not measured: {missing.map((s) => s.id).join(", ")}.</p>}
          <p className="small muted">What these numbers cannot show: whether a feature means one thing only. A low score in the description test, or firing very broadly, is the only hint.</p>
        </section>
      )}
    </>
  );
}
