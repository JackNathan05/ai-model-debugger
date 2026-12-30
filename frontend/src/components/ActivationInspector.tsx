import { useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { ApiError, STOP_JOB, api } from "../api";
import {
  INSPECTOR_COMPONENTS,
  dimBarPercents,
  findRow,
  formatActivation,
  layoutBars,
  rowsForPosition,
} from "../activations";
import { featureKey } from "../features";
import { FEATURE_OUTPUT_COMPONENT, checkAlignment, featuresAt, inputName, jobSide, type InspectorSelection } from "../linking";
import { displayToken, statusLabel } from "../logic";
import type { ActivationComponent, ActivationView, ExtractFeaturesResult, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { CategoryTag } from "./CategoryTag";

interface Props {
  /** The captured value the features read. */
  reads: ActivationComponent;
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** The succeeded capture job for this experiment, if any (owned by the parent so the Feature explorer can see it). */
  captureJob: JobInfo | null;
  onCaptured: (job: JobInfo) => void;
  /** Incremented by the Feature explorer's "Capture activations first" button; starts a capture. */
  captureRequest?: number;
  /** Component / layer / position, owned by the parent so the Feature explorer can point the inspector somewhere. */
  selection: InspectorSelection;
  onSelectionChange: Dispatch<SetStateAction<InspectorSelection>>;
  /** The loaded feature extraction for the same experiment, if any. */
  extraction?: { job: JobInfo; result: ExtractFeaturesResult } | null;
  /** Select a feature (key "L24:16259") in the Feature explorer. */
  onSelectFeature?: (key: string) => void;
}

const FEATURES_SHOWN = 10;

const CHART_W = 640;
const CHART_H = 140;
const AXIS_H = 16;

export function ActivationInspector({
  reads,
  experimentId,
  prompt,
  captureJob,
  onCaptured,
  captureRequest = 0,
  selection,
  onSelectionChange,
  extraction,
  onSelectFeature,
}: Props) {
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const { component, layer, position } = selection;
  const setComponent = (c: ActivationComponent) => onSelectionChange((s) => ({ ...s, component: c }));
  const setPosition = (p: number) => onSelectionChange((s) => ({ ...s, position: p }));
  const setLayer = (l: number) => onSelectionChange((s) => ({ ...s, layer: l }));
  const [view, setView] = useState<ActivationView | null>(null);
  const [viewLoading, setViewLoading] = useState(false);
  const [showAllFeatures, setShowAllFeatures] = useState(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  // The Feature explorer asked for a capture ("Capture activations first").
  const handledRequest = useRef(captureRequest);
  useEffect(() => {
    if (captureRequest === handledRequest.current) return;
    handledRequest.current = captureRequest;
    if (!captureJob && !abort.current) void capture();
  }, [captureRequest]);

  // Load the per-layer summary (all layers, all positions, no raw vectors) for the chosen component.
  useEffect(() => {
    if (!captureJob) return;
    const ctl = new AbortController();
    setViewLoading(true);
    setError(null);
    api
      .getActivations(captureJob.job_id, { component, summary: true }, ctl.signal)
      .then((v) => {
        setView(v);
        onSelectionChange((s) => ({
          ...s,
          position: s.position !== null && s.position < v.tokens.length ? s.position : v.tokens.length - 1,
          layer: s.layer !== null && v.layers.includes(s.layer) ? s.layer : (v.layers[v.layers.length - 1] ?? null),
        }));
      })
      .catch((e) => {
        if (!ctl.signal.aborted) {
          setView(null);
          setError(e);
        }
      })
      .finally(() => {
        if (!ctl.signal.aborted) setViewLoading(false);
      });
    return () => ctl.abort();
  }, [captureJob, component]);

  async function capture() {
    const ctl = new AbortController();
    abort.current = ctl;
    setCapturing(true);
    setError(null);
    setPendingJob(null);
    try {
      const job = await api.runCapture(experimentId, prompt, { signal: ctl.signal, onJob: setPendingJob });
      onCaptured(job);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      abort.current = null;
      setCapturing(false);
      setPendingJob(null);
    }
  }

  const perLayer = view && position !== null ? rowsForPosition(view, position) : [];
  const bars = layoutBars(perLayer.map((r) => ({ key: r.layer, value: r.norm })), CHART_W, CHART_H);
  const selected = view && layer !== null && position !== null ? findRow(view, layer, position) : undefined;
  const dimPercents = selected ? dimBarPercents(selected.top) : [];
  const labelEvery = Math.max(1, Math.ceil(bars.length / 14));

  // Reverse link: features extracted at the selected layer/position (same forward pass, same token positions).
  const alignment = useMemo(
    () => (extraction && view ? checkAlignment(jobSide(captureJob, view.tokens), jobSide(extraction.job, extraction.result.input_tokens)) : null),
    [extraction, view, captureJob],
  );
  const activeHere = useMemo(
    () => (extraction && layer !== null && position !== null && layer >= 0 ? featuresAt(extraction.result.features, layer, position) : []),
    [extraction, layer, position],
  );

  return (
    <div className="card inspector">
      <div className="card-head">
        <h3>
          Activation inspector <Help term="activations" />
        </h3>
        <CategoryTag category="measured" />
      </div>

      {!captureJob && (
        <div className="run-row">
          <button type="button" className="btn btn-secondary" onClick={() => void capture()} disabled={capturing}>
            {capturing ? "Capturing..." : "Capture activations"}
          </button>
          {capturing && (
            <button type="button" className="btn btn-secondary" onClick={() => abort.current?.abort(STOP_JOB)}>
              Stop
            </button>
          )}
          {!capturing && (
            <span className="muted small">
              Runs one forward pass on this prompt and records the internal activations at every layer.
            </span>
          )}
          {capturing && (
            <span className="progress small" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
              {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Capture progress" />}
            </span>
          )}
        </div>
      )}

      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {captureJob && (
        <>
          <div className="row">
            <label className="field narrow inspector-component">
              <span>Component</span>
              <select value={component} onChange={(e) => setComponent(e.target.value as ActivationComponent)}>
                {INSPECTOR_COMPONENTS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </label>
            {viewLoading && (
              <span className="progress small">
                <span className="spinner" aria-hidden="true" /> Loading activations...
              </span>
            )}
          </div>

          {view && position !== null && (
            <>
              <div>
                <p className="small muted inspector-label">Token (click to choose a position)</p>
                <ol className="tokens">
                  {view.tokens.map((tok, i) => (
                    <li key={i}>
                      <button
                        type="button"
                        className={`token token-btn${i === position ? " selected" : ""}`}
                        onClick={() => setPosition(i)}
                        aria-pressed={i === position}
                        title={`position ${i}: ${JSON.stringify(tok)}`}
                      >
                        <span className="token-pos">{i}</span>
                        <span className="token-text">{displayToken(tok)}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              </div>

              <div>
                <p className="small muted inspector-label">
                  Activation size (L2 norm) of <code>{displayToken(view.tokens[position] ?? "")}</code> at each layer. Click a bar
                  to inspect that layer.
                </p>
                <svg
                  className="layer-chart"
                  viewBox={`0 0 ${CHART_W} ${CHART_H + AXIS_H}`}
                  role="img"
                  aria-label={`Activation norm by layer for position ${position}`}
                >
                  {bars.map((b, i) => {
                    const row = perLayer[i];
                    return (
                      <g key={b.key} className={`layer-bar${b.key === layer ? " selected" : ""}`} onClick={() => setLayer(b.key)}>
                        <rect x={b.x - 1} y={0} width={b.width + 2} height={CHART_H} className="layer-hit" />
                        <rect x={b.x} y={b.y} width={b.width} height={Math.max(b.height, 0.5)} />
                        <title>{`layer ${b.key}: norm ${row ? formatActivation(row.norm) : "?"}`}</title>
                        {(i % labelEvery === 0 || b.key === layer) && (
                          <text x={b.x + b.width / 2} y={CHART_H + 12} textAnchor="middle">
                            {b.key}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              </div>

              {selected && (
                <div className="inspector-detail">
                  <div className="inspector-stats">
                    <h4>
                      Layer {selected.layer}, position {selected.position} (<code>{displayToken(selected.token)}</code>)
                    </h4>
                    <table className="kv small">
                      <tbody>
                        <tr><td>Norm (L2)</td><td className="mono">{formatActivation(selected.norm)}</td></tr>
                        <tr><td>Mean</td><td className="mono">{formatActivation(selected.mean)}</td></tr>
                        <tr><td>Std</td><td className="mono">{formatActivation(selected.std)}</td></tr>
                      </tbody>
                    </table>
                  </div>
                  <div className="inspector-dims">
                    <h4>Top {selected.top.length} dimensions by |value|</h4>
                    <ul className="topk dims">
                      {selected.top.map((d, i) => (
                        <li key={d.dim}>
                          <span className="topk-token mono">dim {d.dim}</span>
                          <span className="topk-bar">
                            <span className={d.value < 0 ? "neg" : undefined} style={{ width: `${dimPercents[i] ?? 0}%` }} />
                          </span>
                          <span className="topk-prob mono">{formatActivation(d.value)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}

              {selected && extraction && selected.layer >= 0 && (
                <div className="inspector-features">
                  <h4>
                    Transcoder features at layer {selected.layer}, position {selected.position}
                  </h4>
                  {alignment && !alignment.ok ? (
                    <p className="note small">{alignment.reason} Features are not linked to these activations.</p>
                  ) : (
                    <>
                      <p className="small muted">
                        {component === reads
                          ? `These features were computed from this vector: feature activation = the layer's transcoder encoder applied to this ${inputName(reads)}.`
                          : component === FEATURE_OUTPUT_COMPONENT
                            ? `These features were computed from this layer's ${inputName(reads)} at this token; the transcoder's decoder writes them toward this MLP output.`
                            : `These features read this layer's ${inputName(reads)} at this token (switch the component to that to see the vector).`}{" "}
                        Click one to open it in the Feature explorer.
                      </p>
                      {activeHere.length === 0 ? (
                        <p className="small muted">No extracted feature is active here (only the strongest 64 per token per layer are kept).</p>
                      ) : (
                        <ul className="linked-features small">
                          {(showAllFeatures ? activeHere : activeHere.slice(0, FEATURES_SHOWN)).map((f) => {
                            const key = featureKey(f.layer, f.feature);
                            return (
                              <li key={key}>
                                <button
                                  type="button"
                                  className="link-btn mono"
                                  onClick={() => onSelectFeature?.(key)}
                                  title={`Select ${key} in the Feature explorer`}
                                >
                                  {key}
                                </button>
                                <span className="mono">{formatActivation(f.activation)}</span>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                      {activeHere.length > FEATURES_SHOWN && (
                        <button type="button" className="link-btn" onClick={() => setShowAllFeatures((v) => !v)}>
                          {showAllFeatures ? "Show fewer" : `Show all ${activeHere.length}`}
                        </button>
                      )}
                    </>
                  )}
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
