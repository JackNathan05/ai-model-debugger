import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { formatActivation } from "../activations";
import {
  EMPTY_FILTER,
  countByLayer,
  filterFeatures,
  layerRange,
  neuronpediaUrl,
  shade,
  sortFeatures,
  summarize,
  tokenPattern,
  type FeatureFilter,
  type FeatureSort,
  type FeatureSummary,
} from "../features";
import { displayToken, statusLabel } from "../logic";
import type { ExtractFeaturesResult, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";

interface Props {
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** A succeeded extract_features job for this experiment, if any. */
  initialJob?: JobInfo | null;
  /** Transcoder set used by the experiment (for metadata links), from the latest run. */
  transcoderSetId?: string | null;
}

const PAGE = 50;

const SORTS: { id: FeatureSort; label: string }[] = [
  { id: "max", label: "Strongest activation" },
  { id: "total", label: "Total activation (all tokens)" },
  { id: "positions", label: "Number of tokens" },
  { id: "layer", label: "Layer (early first)" },
];

export function FeatureExplorer({ experimentId, prompt, initialJob, transcoderSetId }: Props) {
  const [job, setJob] = useState<JobInfo | null>(initialJob ?? null);
  const [result, setResult] = useState<ExtractFeaturesResult | null>(null);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const [filter, setFilter] = useState<FeatureFilter>(EMPTY_FILTER);
  const [sort, setSort] = useState<FeatureSort>("max");
  const [shown, setShown] = useState(PAGE);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  // Re-open a saved extraction.
  useEffect(() => {
    if (!job || result) return;
    const ctl = new AbortController();
    setLoading(true);
    api
      .getFeatures(job.job_id, ctl.signal)
      .then(setResult)
      .catch((e) => {
        if (!ctl.signal.aborted) setError(e);
      })
      .finally(() => {
        if (!ctl.signal.aborted) setLoading(false);
      });
    return () => ctl.abort();
  }, [job, result]);

  async function extract() {
    const ctl = new AbortController();
    abort.current = ctl;
    setRunning(true);
    setError(null);
    setPendingJob(null);
    try {
      const out = await api.runExtractFeatures(experimentId, prompt, { signal: ctl.signal, onJob: setPendingJob });
      setResult(out.result);
      setJob(out.job);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      abort.current = null;
      setRunning(false);
      setPendingJob(null);
    }
  }

  const all = useMemo(() => (result ? summarize(result.features) : []), [result]);
  const range = useMemo(() => layerRange(all), [all]);
  const visible = useMemo(
    () => sortFeatures(filterFeatures(all, filter), sort, filter.position),
    [all, filter, sort],
  );
  const perLayer = useMemo(() => countByLayer(visible), [visible]);
  const selected = all.find((s) => s.key === selectedKey) ?? null;
  const tokens = result?.input_tokens ?? [];
  const maxShown = visible[0] ? Math.max(...visible.slice(0, shown).map((s) => valueFor(s, sort, filter.position))) : 0;

  function update(patch: Partial<FeatureFilter>) {
    setFilter((f) => ({ ...f, ...patch }));
    setShown(PAGE);
  }

  return (
    <div className="card features">
      <div className="card-head">
        <h3>
          Feature explorer <Help term="features" />
        </h3>
        <span className="badge badge-measured" title="Transcoder feature activations computed from this forward pass">
          measured
        </span>
      </div>

      {!result && !loading && (
        <div className="run-row">
          <button type="button" className="btn btn-secondary" onClick={() => void extract()} disabled={running}>
            {running ? "Extracting..." : "Extract features"}
          </button>
          {running && (
            <button type="button" className="btn btn-secondary" onClick={() => abort.current?.abort()}>
              Stop waiting
            </button>
          )}
          {!running && (
            <span className="muted small">
              Runs the transcoders on every layer and lists the features that fire on each token (top 64 per token per layer).
            </span>
          )}
          {running && (
            <span className="progress small" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
              {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Extraction progress" />}
            </span>
          )}
        </div>
      )}
      {loading && (
        <span className="progress small">
          <span className="spinner" aria-hidden="true" /> Loading features...
        </span>
      )}

      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {result && (
        <>
          <div>
            <p className="small muted inspector-label">Token (click to show only features active there; click again for all)</p>
            <ol className="tokens">
              {tokens.map((tok, i) => {
                const level = selected ? shade(selected.byPosition.get(i) ?? 0, selected.maxActivation) : 0;
                return (
                  <li key={i}>
                    <button
                      type="button"
                      className={`token token-btn${i === filter.position ? " selected" : ""}`}
                      style={level > 0 ? { background: `rgba(234, 88, 12, ${0.15 + 0.6 * level})` } : undefined}
                      onClick={() => update({ position: filter.position === i ? null : i })}
                      aria-pressed={i === filter.position}
                      title={
                        selected
                          ? `position ${i}: ${selected.key} = ${formatActivation(selected.byPosition.get(i) ?? 0)}`
                          : `position ${i}: ${JSON.stringify(tok)}`
                      }
                    >
                      <span className="token-pos">{i}</span>
                      <span className="token-text">{displayToken(tok)}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
            {selected && (
              <p className="small muted">
                Shading shows where <code>{selected.key}</code> fires (darker = stronger).
              </p>
            )}
          </div>

          <div className="row feature-controls">
            <label className="field narrow">
              <span>Search</span>
              <input
                type="search"
                placeholder="16259, L24:16259 or L24"
                value={filter.query}
                onChange={(e) => update({ query: e.target.value })}
              />
            </label>
            {range && (
              <>
                <label className="field narrow">
                  <span>From layer</span>
                  <input
                    type="number"
                    min={range[0]}
                    max={range[1]}
                    placeholder={String(range[0])}
                    value={filter.minLayer ?? ""}
                    onChange={(e) => update({ minLayer: e.target.value === "" ? null : Number(e.target.value) })}
                  />
                </label>
                <label className="field narrow">
                  <span>To layer</span>
                  <input
                    type="number"
                    min={range[0]}
                    max={range[1]}
                    placeholder={String(range[1])}
                    value={filter.maxLayer ?? ""}
                    onChange={(e) => update({ maxLayer: e.target.value === "" ? null : Number(e.target.value) })}
                  />
                </label>
              </>
            )}
            <label className="field narrow">
              <span>Sort by</span>
              <select value={sort} onChange={(e) => setSort(e.target.value as FeatureSort)}>
                {SORTS.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <p className="small muted">
            {visible.length.toLocaleString()} of {all.length.toLocaleString()} features
            {filter.position !== null && <> active at position {filter.position}</>}
            {perLayer.size > 0 && <> across {perLayer.size} layers</>}.
          </p>

          <div className="feature-layout">
            <table className="feature-table small">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Layer</th>
                  <th>Tokens</th>
                  <th>{sort === "total" ? "Total" : filter.position !== null ? `At pos ${filter.position}` : "Max"}</th>
                </tr>
              </thead>
              <tbody>
                {visible.slice(0, shown).map((s) => {
                  const v = valueFor(s, sort, filter.position);
                  return (
                    <tr
                      key={s.key}
                      className={s.key === selectedKey ? "selected" : undefined}
                      onClick={() => setSelectedKey(s.key === selectedKey ? null : s.key)}
                    >
                      <td className="mono">{s.key}</td>
                      <td>{s.layer}</td>
                      <td>{s.byPosition.size}</td>
                      <td>
                        <span className="feature-value">
                          <span className="topk-bar">
                            <span style={{ width: `${maxShown > 0 ? Math.max(0, (v / maxShown) * 100) : 0}%` }} />
                          </span>
                          <span className="mono">{formatActivation(v)}</span>
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {selected ? (
              <FeatureDetails feature={selected} tokens={tokens} transcoderSetId={transcoderSetId ?? null} />
            ) : (
              <p className="muted small feature-details-empty">Click a feature to see its details.</p>
            )}
          </div>
          {visible.length > shown && (
            <button type="button" className="btn btn-secondary" onClick={() => setShown((n) => n + PAGE)}>
              Show {Math.min(PAGE, visible.length - shown)} more
            </button>
          )}
        </>
      )}
    </div>
  );
}

function valueFor(s: FeatureSummary, sort: FeatureSort, position: number | null): number {
  if (sort === "total") return s.totalActivation;
  if (position !== null) return s.byPosition.get(position) ?? 0;
  return s.maxActivation;
}

function FeatureDetails({
  feature,
  tokens,
  transcoderSetId,
}: {
  feature: FeatureSummary;
  tokens: string[];
  transcoderSetId: string | null;
}) {
  const pattern = tokenPattern(feature, tokens.length);
  const link = transcoderSetId ? neuronpediaUrl(transcoderSetId, feature.layer, feature.feature) : null;
  return (
    <aside className="feature-details" aria-label={`Details for feature ${feature.key}`}>
      <h4 className="mono">{feature.key}</h4>
      <table className="kv small">
        <tbody>
          <tr><td>Feature index</td><td className="mono">{feature.feature}</td></tr>
          <tr><td>Location</td><td>Layer {feature.layer} MLP (per-layer transcoder)</td></tr>
          <tr><td>Strongest activation</td><td className="mono">{formatActivation(feature.maxActivation)}</td></tr>
          <tr><td>Active on</td><td>{feature.byPosition.size} of {tokens.length} tokens</td></tr>
          <tr><td>Source</td><td className="mono">{transcoderSetId ?? "unknown"}</td></tr>
        </tbody>
      </table>

      <h5>Activation on each token</h5>
      <ul className="topk dims">
        {pattern.map((v, i) => (
          <li key={i}>
            <span className="topk-token mono">
              {i} {displayToken(tokens[i] ?? "")}
            </span>
            <span className="topk-bar">
              <span style={{ width: `${shade(v, feature.maxActivation) * 100}%` }} />
            </span>
            <span className="topk-prob mono">{v > 0 ? formatActivation(v) : "-"}</span>
          </li>
        ))}
      </ul>
      <p className="small muted">"-" means not among the 64 strongest features at that token.</p>

      <h5>
        Description <Help term="featureDescription" />
      </h5>
      {link ? (
        <p className="small">
          <a href={link} target="_blank" rel="noreferrer">
            Open on Neuronpedia
          </a>{" "}
          for its description and example texts.
        </p>
      ) : (
        <p className="small muted">No description or example texts are available for this transcoder set yet.</p>
      )}
      <p className="small muted">Upstream and downstream features come with the attribution graph (Phase 1.3).</p>
    </aside>
  );
}
