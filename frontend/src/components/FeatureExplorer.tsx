import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, STOP_JOB, api } from "../api";
import { findRow, formatActivation } from "../activations";
import {
  EMPTY_FILTER,
  countByLayer,
  featureKey,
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
import { checkAlignment, inputName, jobSide, sourcePositions } from "../linking";
import { displayToken, statusLabel } from "../logic";
import type { ActivationComponent, ActivationView, ExtractFeaturesResult, FeatureLabel, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { FeatureDictionary, withLabel } from "./FeatureDictionary";
import { FeatureSearch } from "./FeatureSearch";
import { Help } from "./Help";
import { InterventionControls, featureReferenceMax } from "./InterventionControls";
import { CategoryTag, LabelMark } from "./CategoryTag";
import { MoreOptions, StrengthWord } from "./ModeControls";
import { useExploration } from "./modeContext";
import { firstSentence, strengthReference } from "../modes";

interface Props {
  /** The captured value the features read. */
  reads: ActivationComponent;
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** A succeeded extract_features job for this experiment, if any. */
  initialJob?: JobInfo | null;
  /** Transcoder set used by the experiment (for metadata links), from the latest run. */
  transcoderSetId?: string | null;
  /** Selected feature key, owned by the parent so the Activation inspector can select one. */
  selectedKey: string | null;
  onSelectKey: (key: string | null) => void;
  /** Called once an extraction is loaded (re-opened or freshly run). */
  onResult?: (job: JobInfo, result: ExtractFeaturesResult) => void;
  /** The experiment's succeeded capture job, if any: the activations the features were computed from. */
  captureJob?: JobInfo | null;
  /** Point the Activation inspector at the MLP input a feature reads (layer, position). */
  onShowSource?: (layer: number, position: number) => void;
  /** Start (or point to) an activation capture. */
  onRequestCapture?: () => void;
  /** Show this feature in the attribution graph (its upstream and downstream connections). */
  onShowInGraph?: (layer: number, feature: number) => void;
}

const PAGE = 50;
/** Exploration lists the top features only, ten at a time. */
const EXPLORE_PAGE = 10;

const SORTS: { id: FeatureSort; label: string }[] = [
  { id: "max", label: "Strongest activation" },
  { id: "total", label: "Total activation (all tokens)" },
  { id: "positions", label: "Number of tokens" },
  { id: "layer", label: "Layer (early first)" },
];

export function FeatureExplorer({
  reads,
  experimentId,
  prompt,
  initialJob,
  transcoderSetId,
  selectedKey,
  onSelectKey,
  onResult,
  captureJob,
  onShowSource,
  onRequestCapture,
  onShowInGraph,
}: Props) {
  const [job, setJob] = useState<JobInfo | null>(initialJob ?? null);
  const [result, setResult] = useState<ExtractFeaturesResult | null>(null);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const [filter, setFilter] = useState<FeatureFilter>(EMPTY_FILTER);
  const [sort, setSort] = useState<FeatureSort>("max");
  const [shown, setShown] = useState(PAGE);
  const [exploreShown, setExploreShown] = useState(EXPLORE_PAGE);
  const exploration = useExploration();
  // Descriptions written so far for this transcoder set, by feature key (for search and the table).
  const [labels, setLabels] = useState<Map<string, FeatureLabel>>(new Map());
  const setSelectedKey = onSelectKey;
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

  useEffect(() => {
    if (job && result) onResult?.(job, result);
    // Report each loaded extraction once; onResult identity is irrelevant.
  }, [job, result]);

  useEffect(() => {
    setLabels(new Map());
    if (!transcoderSetId) return;
    const ctl = new AbortController();
    api
      .getFeatureLabels(transcoderSetId, ctl.signal)
      .then((ls) => setLabels(new Map(ls.map((l) => [featureKey(l.layer, l.feature), l]))))
      .catch(() => {
        // No dictionary for this set yet: search by description simply finds nothing.
      });
    return () => ctl.abort();
  }, [transcoderSetId]);

  function changeLabel(layer: number, feature: number, l: FeatureLabel | null) {
    setLabels((m) => withLabel(m, featureKey(layer, feature), l));
  }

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
  const descriptions = useMemo(
    () => new Map([...labels].map(([k, l]) => [k, `${l.label} ${l.explanation}`])),
    [labels],
  );
  const visible = useMemo(
    () => sortFeatures(filterFeatures(all, filter, descriptions), sort, filter.position),
    [all, filter, sort, descriptions],
  );
  const activeKeys = useMemo(() => (result ? new Set(all.map((s) => s.key)) : null), [all, result]);
  const perLayer = useMemo(() => countByLayer(visible), [visible]);
  const selected = all.find((s) => s.key === selectedKey) ?? null;
  const tokens = result?.input_tokens ?? [];
  const maxShown = visible[0] ? Math.max(...visible.slice(0, shown).map((s) => valueFor(s, sort, filter.position))) : 0;
  // Exploration: the top features, plus the selected one if it is further down.
  const selectedIdx = selectedKey ? visible.findIndex((s) => s.key === selectedKey) : -1;
  const rowCount = exploration ? Math.max(exploreShown, selectedIdx + 1) : shown;
  // Strength words compare with the strongest feature in the list (corpus maxima are not loaded for every row).
  const strongest = visible.reduce((m, s) => Math.max(m, valueFor(s, sort, filter.position)), 0);

  // A feature selected from elsewhere (the Activation inspector) may be filtered out or beyond the page:
  // clear the filter / extend the page once so its row is visible next to its details.
  const revealed = useRef<string | null>(null);
  useEffect(() => {
    if (!selectedKey) {
      revealed.current = null;
      return;
    }
    if (revealed.current === selectedKey || !all.some((s) => s.key === selectedKey)) return;
    const idx = visible.findIndex((s) => s.key === selectedKey);
    if (idx === -1) {
      setFilter(EMPTY_FILTER); // runs again with the unfiltered list
      return;
    }
    if (idx >= shown) setShown(Math.ceil((idx + 1) / PAGE) * PAGE);
    revealed.current = selectedKey;
  }, [selectedKey, all, visible, shown]);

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
        <CategoryTag category="extracted" />
      </div>

      {!result && !loading && (
        <div className="run-row">
          <button type="button" className="btn btn-secondary" onClick={() => void extract()} disabled={running}>
            {running ? "Extracting..." : "Extract features"}
          </button>
          {running && (
            <button type="button" className="btn btn-secondary" onClick={() => abort.current?.abort(STOP_JOB)}>
              Stop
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

      {transcoderSetId && <FeatureSearch setId={transcoderSetId} active={activeKeys} onSelect={setSelectedKey} />}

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

          <MoreOptions summary="More options: search, layer filter, sorting" openInitially={filter.query !== "" || filter.minLayer !== null || filter.maxLayer !== null || sort !== "max"}>
          <div className="row feature-controls">
            <label className="field narrow">
              <span>Search</span>
              <input
                type="search"
                placeholder="16259, L24:16259, L24 or words"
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
          </MoreOptions>

          <p className="small muted">
            {visible.length.toLocaleString()} of {all.length.toLocaleString()} features
            {filter.position !== null && <> active at position {filter.position}</>}
            {perLayer.size > 0 && <> across {perLayer.size} layers</>}.
          </p>

          <div className="feature-layout">
            <table className="feature-table small">
              <thead>
                {exploration ? (
                  <tr>
                    <th>
                      Feature <span className="muted">(names: <LabelMark />)</span>
                    </th>
                    <th>
                      Strength <Help term="strength" />
                    </th>
                  </tr>
                ) : (
                  <tr>
                    <th>Feature</th>
                    <th title="Claude-written, not verified">
                      Description <span className="muted">(Claude-written, not verified)</span>
                    </th>
                    <th>Layer</th>
                    <th>Tokens</th>
                    <th>{sort === "total" ? "Total" : filter.position !== null ? `At pos ${filter.position}` : "Max"}</th>
                  </tr>
                )}
              </thead>
              <tbody>
                {visible.slice(0, rowCount).map((s) => {
                  const v = valueFor(s, sort, filter.position);
                  const label = labels.get(s.key);
                  const value = (
                    <span className="feature-value">
                      <span className="topk-bar">
                        <span style={{ width: `${maxShown > 0 ? Math.max(0, (v / maxShown) * 100) : 0}%` }} />
                      </span>
                      <span className="mono">{formatActivation(v)}</span>
                      <StrengthWord value={v} reference={strongest} basis="shown" />
                    </span>
                  );
                  return (
                    <tr
                      key={s.key}
                      className={s.key === selectedKey ? "selected" : undefined}
                      onClick={() => setSelectedKey(s.key === selectedKey ? null : s.key)}
                    >
                      {exploration ? (
                        <>
                          <td className="feature-name">
                            {label ? (
                              <>
                                <strong>{label.label}</strong> <span className="mono muted feature-id">{s.key}</span>
                                {label.explanation && <div className="muted feature-expl">{firstSentence(label.explanation)}</div>}
                              </>
                            ) : (
                              <>
                                <span className="mono">{s.key}</span>{" "}
                                <span className="muted">no description yet (layer {s.layer}, on {s.byPosition.size} token{s.byPosition.size === 1 ? "" : "s"})</span>
                              </>
                            )}
                          </td>
                          <td>{value}</td>
                        </>
                      ) : (
                        <>
                          <td className="mono">{s.key}</td>
                          <td className="feature-desc" title={label?.explanation}>
                            {label?.label ?? ""}
                          </td>
                          <td>{s.layer}</td>
                          <td>{s.byPosition.size}</td>
                          <td>{value}</td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {selected ? (
              <FeatureDetails
                reads={reads}
                experimentId={experimentId}
                prompt={prompt}
                feature={selected}
                tokens={tokens}
                transcoderSetId={transcoderSetId ?? null}
                featuresJob={job}
                captureJob={captureJob ?? null}
                onShowSource={onShowSource}
                onRequestCapture={onRequestCapture}
                onShowInGraph={onShowInGraph}
                onLabel={changeLabel}
                label={labels.get(selected.key) ?? null}
              />
            ) : (
              <p className="muted small feature-details-empty">Click a feature to see its details.</p>
            )}
          </div>
          {exploration
            ? visible.length > rowCount && (
                <button type="button" className="btn btn-secondary" onClick={() => setExploreShown(rowCount + EXPLORE_PAGE)}>
                  Show {Math.min(EXPLORE_PAGE, visible.length - rowCount)} more
                </button>
              )
            : visible.length > shown && (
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
  reads,
  experimentId,
  prompt,
  feature,
  tokens,
  transcoderSetId,
  featuresJob,
  captureJob,
  onShowSource,
  onRequestCapture,
  onShowInGraph,
  onLabel,
  label,
}: {
  reads: ActivationComponent;
  label: FeatureLabel | null;
  experimentId: string;
  prompt: string;
  feature: FeatureSummary;
  tokens: string[];
  transcoderSetId: string | null;
  featuresJob: JobInfo | null;
  captureJob: JobInfo | null;
  onShowSource?: (layer: number, position: number) => void;
  onRequestCapture?: () => void;
  onShowInGraph?: (layer: number, feature: number) => void;
  onLabel?: (layer: number, feature: number, label: FeatureLabel | null) => void;
}) {
  const pattern = tokenPattern(feature, tokens.length);
  const link = transcoderSetId ? neuronpediaUrl(transcoderSetId, feature.layer, feature.feature) : null;
  const sources = sourcePositions(feature, tokens);

  // The MLP input (what the transcoder encoder reads) at this feature's layer, all positions, summary only.
  const [mlpIn, setMlpIn] = useState<ActivationView | null>(null);
  const [mlpInError, setMlpInError] = useState<unknown>(null);
  const captureId = captureJob?.job_id ?? null;
  useEffect(() => {
    setMlpIn(null);
    setMlpInError(null);
    if (!captureId) return;
    const ctl = new AbortController();
    api
      .getActivations(captureId, { component: reads, layer: feature.layer, summary: true }, ctl.signal)
      .then(setMlpIn)
      .catch((e) => {
        if (!ctl.signal.aborted) setMlpInError(e);
      });
    return () => ctl.abort();
  }, [captureId, feature.layer, reads]);

  // The feature's maximum on the dictionary corpus, for the strength word. The same cached request the
  // Intervene section makes for its out-of-range check, so no extra API call.
  const [corpusMax, setCorpusMax] = useState<number | null>(null);
  useEffect(() => {
    setCorpusMax(null);
    if (!transcoderSetId) return;
    let live = true;
    void featureReferenceMax(transcoderSetId, feature.layer, feature.feature).then((m) => {
      if (live) setCorpusMax(m);
    });
    return () => {
      live = false;
    };
  }, [transcoderSetId, feature.layer, feature.feature]);
  const exploration = useExploration();
  const ref = strengthReference(corpusMax, null);

  const alignment = checkAlignment(jobSide(captureJob, mlpIn?.tokens), jobSide(featuresJob, tokens));
  return (
    <aside className="feature-details" aria-label={`Details for feature ${feature.key}`}>
      {exploration ? (
        <>
          <h4>
            {label ? label.label : "Feature without a description yet"} <span className="mono muted feature-id">{feature.key}</span>
          </h4>
          {label && (
            <p className="small">
              {label.explanation && <>{label.explanation} </>}
              {label.source !== "human" && <CategoryTag category="generated" compact />} <LabelMark label={label} />
            </p>
          )}
          <p className="small">
            Strongest here: <span className="mono">{formatActivation(feature.maxActivation)}</span>
            {ref && <> <StrengthWord value={feature.maxActivation} reference={ref.reference} basis={ref.basis} /></>} <CategoryTag category="extracted" compact />
            <br />
            <span className="muted">
              Layer {feature.layer}, active on {feature.byPosition.size} of {tokens.length} tokens.
              {!label && " Describe it with Claude below to get a name."}
            </span>
          </p>
        </>
      ) : (
        <h4 className="mono">{feature.key}</h4>
      )}
      <MoreOptions summary="All details">
      <table className="kv small">
        <tbody>
          <tr><td>Feature index</td><td className="mono">{feature.feature}</td></tr>
          <tr><td>Location</td><td>Layer {feature.layer} MLP (per-layer transcoder)</td></tr>
          <tr><td>Strongest activation</td><td className="mono">{formatActivation(feature.maxActivation)}</td></tr>
          <tr><td>Active on</td><td>{feature.byPosition.size} of {tokens.length} tokens</td></tr>
          <tr><td>Source</td><td className="mono">{transcoderSetId ?? "unknown"}</td></tr>
        </tbody>
      </table>
      </MoreOptions>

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

      {onShowInGraph && (
        <>
          <h5>Connections</h5>
          <p className="small muted">Which features and tokens feed this feature, and what it feeds, come from the attribution graph.</p>
          <button type="button" className="btn btn-secondary btn-small" onClick={() => onShowInGraph(feature.layer, feature.feature)}>
            Show in attribution graph
          </button>
        </>
      )}

      <h5>Intervene</h5>
      <InterventionControls
        key={feature.key}
        experimentId={experimentId}
        prompt={prompt}
        inputTokens={tokens}
        transcoderSetId={transcoderSetId}
        target={{
          layer: feature.layer,
          feature: feature.feature,
          positions: [...feature.byPosition.keys()].sort((a, b) => a - b),
          activations: Object.fromEntries(feature.byPosition),
        }}
      />

      <MoreOptions summary={`Where it reads from (${inputName(reads)})`}>
      <h5>Where it reads from</h5>
      <p className="small muted">
        A layer-{feature.layer} transcoder reads the layer-{feature.layer} {inputName(reads)} (<code>{reads}</code>{reads === "mlp_in" ? ", the normalized input to the MLP" : ""}) and writes to the layer-{feature.layer} MLP output. Feature activation = transcoder encoder applied to this
        value at the same token.
      </p>
      {!alignment.ok ? (
        <p className="note small">{alignment.reason} The feature is not linked to the captured activations.</p>
      ) : (
        <>
          {!captureJob && (
            <p className="small">
              <button type="button" className="btn btn-secondary" onClick={onRequestCapture}>
                Capture activations first
              </button>{" "}
              <span className="muted">to see the {inputName(reads)} each activation was computed from.</span>
            </p>
          )}
          {mlpInError !== null && <ErrorBox error={mlpInError} onDismiss={() => setMlpInError(null)} />}
          <table className="kv small source-table">
            <thead>
              <tr>
                <th>Token</th>
                <th title="Transcoder feature activation at this token">Feature act.</th>
                <th title={`L2 norm of the layer-${feature.layer} ${inputName(reads)} at this token (measured)`}>{reads === "mlp_in" ? "MLP input norm" : "Input norm"}</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {sources.map((s) => {
                const row = mlpIn ? findRow(mlpIn, feature.layer, s.position) : undefined;
                return (
                  <tr key={s.position}>
                    <td className="mono">
                      {s.position} {displayToken(s.token)}
                    </td>
                    <td className="mono">{formatActivation(s.activation)}</td>
                    <td className="mono">{row ? formatActivation(row.norm) : captureJob && !mlpInError ? "..." : "-"}</td>
                    <td>
                      {captureJob && (
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => onShowSource?.(feature.layer, s.position)}
                          title={`Show the layer-${feature.layer} ${inputName(reads)} at position ${s.position} in the Activation inspector`}
                        >
                          Show in Activation inspector
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </>
      )}
      </MoreOptions>

      <FeatureDictionary
        setId={transcoderSetId}
        layer={feature.layer}
        feature={feature.feature}
        neuronpediaLink={link}
        onLabel={onLabel}
      />
      <p className="small muted">Upstream and downstream features come with the attribution graph (Phase 1.3).</p>
    </aside>
  );
}
