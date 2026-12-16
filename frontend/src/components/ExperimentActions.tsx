import { useState } from "react";
import { api, MOCK_MODE } from "../api";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";

interface Props {
  experimentId: string;
  title: string;
  /** True while a run is in progress: deleting is blocked. */
  disabled?: boolean;
  onDeleted: () => void;
}

/** Report download, raw export and delete for the open experiment (ADR-005). */
export function ExperimentActions({ experimentId, title, disabled, onDeleted }: Props) {
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function remove() {
    const name = title.trim() || "this experiment";
    if (!window.confirm(`Delete "${name}"?\n\nIts output, graphs, interventions and research record are removed from this computer. This cannot be undone. Download the report or the export first if you want to keep a copy.`)) return;
    setDeleting(true);
    setError(null);
    try {
      await api.deleteExperiment(experimentId);
      onDeleted();
    } catch (e) {
      setError(e);
    } finally {
      setDeleting(false);
    }
  }

  const noFiles = MOCK_MODE ? "Downloads need the real backend (not available with mock data)." : undefined;
  return (
    <div className="exp-actions" aria-label="Experiment actions">
      <span className="exp-actions-label">
        This experiment <Help term="experiment-report" />
      </span>
      <a className={`btn btn-secondary${noFiles ? " is-disabled" : ""}`} href={noFiles ? undefined : api.reportUrl(experimentId, "html")} download title={noFiles ?? "A single web page with the prompt, output, features, graphs, interventions and research record. Prints cleanly to PDF."}>
        Download report
      </a>
      <a className={`link-btn${noFiles ? " is-disabled" : ""}`} href={noFiles ? undefined : api.reportUrl(experimentId, "md")} download title={noFiles ?? "The same report as Markdown"}>
        Markdown
      </a>
      <a className={`link-btn${noFiles ? " is-disabled" : ""}`} href={noFiles ? undefined : api.exportUrl(experimentId)} download title={noFiles ?? "A zip of every saved result (JSON) plus the report"}>
        Export all data (.zip)
      </a>
      <span className="spacer" />
      <button type="button" className="btn btn-danger" onClick={() => void remove()} disabled={disabled || deleting}>
        {deleting ? "Deleting..." : "Delete experiment"}
      </button>
      {error !== null && <div className="exp-actions-error"><ErrorBox error={error} onDismiss={() => setError(null)} /></div>}
    </div>
  );
}
