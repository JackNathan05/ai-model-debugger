import type { Experiment, ModelSpec } from "../types";

interface Props {
  experiments: Experiment[] | null;
  models: ModelSpec[];
  loading: boolean;
  error: string | null;
  selectedId: string | null;
  /** True while a run is in progress: opening another experiment is blocked. */
  disabled?: boolean;
  onSelect: (id: string) => void;
  onNew: () => void;
  /** Opens the research agent (ADR-011). */
  onInvestigate: () => void;
  investigating: boolean;
  onRefresh: () => void;
}

function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function Sidebar({ experiments, models, loading, error, selectedId, disabled, onSelect, onNew, onInvestigate, investigating, onRefresh }: Props) {
  const name = (id: string) => models.find((m) => m.id === id)?.display_name ?? id;
  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <h2>Experiments</h2>
        <button type="button" className="link-btn" onClick={onRefresh} disabled={loading} title="Reload the list">
          {loading ? "Loading..." : "Refresh"}
        </button>
      </div>
      <button type="button" className="btn btn-secondary new-btn" onClick={onNew} disabled={disabled}>
        + New experiment
      </button>
      <button type="button" className="btn btn-secondary new-btn" onClick={onInvestigate} disabled={disabled} aria-current={investigating ? "page" : undefined}>
        Investigations
      </button>
      {error && <p className="muted small">Could not load experiments: {error}</p>}
      {experiments && experiments.length === 0 && <p className="muted small">No experiments yet. Run a prompt to create one.</p>}
      <ul className="exp-list">
        {experiments?.map((e) => (
          <li key={e.id}>
            <button
              type="button"
              className={`exp-item${e.id === selectedId && !investigating ? " selected" : ""}`}
              onClick={() => onSelect(e.id)}
              disabled={disabled}
              aria-current={e.id === selectedId ? "true" : undefined}
            >
              <span className="exp-title">{e.title || e.prompt}</span>
              <span className="exp-meta">
                {name(e.load.model_id)} &middot; {when(e.created_at)}{e.investigation_id && " · by the agent"}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
