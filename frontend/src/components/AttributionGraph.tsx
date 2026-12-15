import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { formatActivation } from "../activations";
import { featureKey, neuronpediaUrl } from "../features";
import {
  DEFAULT_VIEW,
  edgeKey,
  expandEdges,
  exportGraph,
  graphLayers,
  layoutGraph,
  maxAbsWeight,
  neighbourhood,
  nodeEdges,
  nodeName,
  pathBetween,
  visibleGraph,
  type GraphView,
  type Visible,
} from "../graph";
import { displayToken, statusLabel } from "../logic";
import type { AttributeResult, FeatureLabel, GraphEdge, GraphNode, JobInfo } from "../types";
import { ErrorBox } from "./ErrorBox";
import { FeatureDictionary } from "./FeatureDictionary";
import { Help } from "./Help";

interface Props {
  experimentId: string;
  /** The experiment's prompt, sent unchanged (the API rejects a different prompt). */
  prompt: string;
  /** A succeeded attribute job for this experiment, if any. */
  initialJob?: JobInfo | null;
  transcoderSetId: string | null;
  /** Select the strongest node of this feature (from the Feature explorer). The nonce re-triggers it. */
  focusFeature?: { layer: number; feature: number; nonce: number } | null;
  /** Open a feature in the Feature explorer. */
  onOpenFeature?: (layer: number, feature: number) => void;
}

type Selection = { type: "node"; id: string } | { type: "edge"; id: string } | null;

const COLORS = { feature: "#ea580c", error: "#9aa3b2", token: "#1d2330", logit: "#1f8a4c", positive: "#2563eb", negative: "#c23a3a" };

const STYLE: cytoscape.StylesheetJson = [
  { selector: "node", style: { width: 11, height: 11, "background-color": COLORS.feature, label: "", "font-size": 10 } },
  { selector: 'node[kind = "error"]', style: { shape: "diamond", "background-color": COLORS.error, width: 10, height: 10 } },
  {
    selector: 'node[kind = "token"], node[kind = "logit"]',
    style: {
      shape: "round-rectangle",
      "background-color": COLORS.token,
      label: "data(text)",
      color: "#fff",
      "font-size": 11,
      "font-family": "ui-monospace, Consolas, monospace",
      "text-valign": "center",
      "text-halign": "center",
      width: "label",
      height: 18,
      padding: "4px",
    },
  },
  { selector: 'node[kind = "logit"]', style: { "background-color": COLORS.logit } },
  {
    selector: "edge",
    style: {
      width: "mapData(mag, 0, 1, 0.4, 5)",
      "line-color": COLORS.positive,
      "target-arrow-color": COLORS.positive,
      "target-arrow-shape": "triangle",
      "arrow-scale": 0.6,
      "curve-style": "straight",
      opacity: 0.4,
    },
  },
  { selector: "edge[sign < 0]", style: { "line-color": COLORS.negative, "target-arrow-color": COLORS.negative } },
  { selector: ".hidden", style: { display: "none" } },
  { selector: ".dim", style: { opacity: 0.07 } },
  { selector: "edge.lit", style: { opacity: 0.95, "z-index": 10 } },
  {
    selector: "node.lit",
    style: {
      label: "data(name)",
      "text-valign": "top",
      "text-margin-y": -3,
      color: "#1d2330",
      "text-background-color": "#ffffff",
      "text-background-opacity": 0.85,
      "text-background-padding": "2px",
    },
  },
  { selector: 'node.lit[kind = "token"], node.lit[kind = "logit"]', style: { label: "data(text)", color: "#fff", "text-valign": "center", "text-margin-y": 0, "text-background-opacity": 0 } },
  { selector: "node.chosen", style: { "border-width": 3, "border-color": "#111827", "z-index": 20 } },
  { selector: "node.pathend", style: { "border-width": 3, "border-color": "#9a6a00" } },
];

function formatWeight(w: number): string {
  return `${w >= 0 ? "+" : ""}${formatActivation(w)}`;
}

function percent(x: number): string {
  return `${Math.round(x * 100)}%`;
}

export function AttributionGraph({ experimentId, prompt, initialJob, transcoderSetId, focusFeature, onOpenFeature }: Props) {
  const [job, setJob] = useState<JobInfo | null>(initialJob ?? null);
  const [result, setResult] = useState<AttributeResult | null>(null);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<GraphView>(DEFAULT_VIEW);
  const [selection, setSelection] = useState<Selection>(null);
  const [pathStart, setPathStart] = useState<string | null>(null);
  const [path, setPath] = useState<Visible | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [labels, setLabels] = useState<Map<string, FeatureLabel>>(new Map());
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  // Re-open the experiment's last graph.
  useEffect(() => {
    if (!initialJob) return;
    const ctl = new AbortController();
    setLoading(true);
    api
      .getAttribution(initialJob.job_id, ctl.signal)
      .then((r) => setResult(r))
      .catch((e) => {
        if (!ctl.signal.aborted) setError(e);
      })
      .finally(() => {
        if (!ctl.signal.aborted) setLoading(false);
      });
    return () => ctl.abort();
  }, [initialJob]);

  // Descriptions written so far, to name features in the graph. A missing dictionary is not an error here.
  useEffect(() => {
    if (!transcoderSetId) return;
    const ctl = new AbortController();
    api
      .getFeatureLabels(transcoderSetId, ctl.signal)
      .then((list) => setLabels(new Map(list.map((l) => [featureKey(l.layer, l.feature), l]))))
      .catch(() => undefined);
    return () => ctl.abort();
  }, [transcoderSetId]);

  const nodesById = useMemo(() => new Map((result?.nodes ?? []).map((n) => [n.id, n])), [result]);
  const edgesById = useMemo(() => new Map((result?.edges ?? []).map((e) => [edgeKey(e), e])), [result]);
  const maxW = useMemo(() => maxAbsWeight(result?.edges ?? []), [result]);
  const layers = useMemo(() => graphLayers(result?.nodes ?? []), [result]);
  const visible = useMemo(() => (result ? visibleGraph(result, view) : null), [result, view]);

  const describe = (n: GraphNode): string | null => {
    if (n.kind !== "feature" || n.layer == null || n.feature == null) return null;
    return labels.get(featureKey(n.layer, n.feature))?.label ?? null;
  };
  const describeRef = useRef(describe);
  describeRef.current = describe;

  // Build the Cytoscape graph whenever a new result arrives.
  useEffect(() => {
    if (!result || !containerRef.current) return;
    const pos = layoutGraph(result);
    const max = maxAbsWeight(result.edges) || 1;
    const lastProb = new Map(result.logit_targets.map((t) => [t.token, t.prob]));
    const elements: ElementDefinition[] = [
      ...result.nodes.map((n) => {
        const text =
          n.kind === "token"
            ? displayToken(n.label ?? result.input_tokens[n.position ?? 0] ?? "")
            : n.kind === "logit"
              ? `${displayToken(n.label ?? "")} ${percent(lastProb.get(n.label ?? "") ?? 0)}`
              : "";
        const desc = describeRef.current(n);
        return {
          group: "nodes" as const,
          data: { id: n.id, kind: n.kind, text, name: desc ? `${nodeName(n, result.input_tokens)} · ${desc}` : nodeName(n, result.input_tokens) },
          position: { ...pos.get(n.id)! },
        };
      }),
      ...result.edges.map((e) => ({
        group: "edges" as const,
        data: { id: edgeKey(e), source: e.source, target: e.target, mag: Math.abs(e.weight) / max, sign: Math.sign(e.weight) },
      })),
    ];
    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: STYLE,
      layout: { name: "preset" },
      boxSelectionEnabled: false,
      selectionType: "single",
      wheelSensitivity: 0.3,
      minZoom: 0.05,
      maxZoom: 4,
    });
    cy.on("tap", "node", (ev) => setSelection({ type: "node", id: ev.target.id() }));
    cy.on("tap", "edge", (ev) => setSelection({ type: "edge", id: ev.target.id() }));
    cy.on("tap", (ev) => {
      if (ev.target === cy) setSelection(null);
    });
    cy.on("mouseover", "node", (ev) => setHover(ev.target.id()));
    cy.on("mouseout", "node", () => setHover(null));
    cyRef.current = cy;
    cy.fit(undefined, 20);
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [result]);

  // Keep descriptions in node names current as labels arrive.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !result) return;
    cy.batch(() => {
      for (const n of result.nodes) {
        if (n.kind !== "feature") continue;
        const desc = describe(n);
        cy.getElementById(n.id).data("name", desc ? `${nodeName(n, result.input_tokens)} · ${desc}` : nodeName(n, result.input_tokens));
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labels, result]);

  // Visibility, selection and path highlighting.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !visible) return;
    const lit = new Set<string>();
    if (selection?.type === "node") {
      lit.add(selection.id);
      for (const e of cy.getElementById(selection.id).connectedEdges()) {
        if (visible.edges.has(e.id())) {
          lit.add(e.id());
          lit.add(e.source().id());
          lit.add(e.target().id());
        }
      }
    } else if (selection?.type === "edge") {
      const e = edgesById.get(selection.id);
      if (e) [selection.id, e.source, e.target].forEach((x) => lit.add(x));
    }
    cy.batch(() => {
      cy.elements().forEach((el) => {
        const id = el.id();
        const shown = el.isNode() ? visible.nodes.has(id) : visible.edges.has(id);
        el.toggleClass("hidden", !shown);
        const onPath = path ? path.nodes.has(id) || path.edges.has(id) : true;
        el.toggleClass("dim", !onPath || (lit.size > 0 && !lit.has(id) && !path));
        el.toggleClass("lit", lit.has(id) || (path !== null && onPath && el.isNode()));
        el.toggleClass("chosen", selection?.type === "node" && selection.id === id);
        el.toggleClass("pathend", pathStart === id);
      });
    });
  }, [visible, selection, path, pathStart, edgesById]);

  // Select a feature asked for by the Feature explorer.
  useEffect(() => {
    if (!focusFeature || !result) return;
    const matches = result.nodes
      .filter((n) => n.kind === "feature" && n.layer === focusFeature.layer && n.feature === focusFeature.feature)
      .sort((a, b) => (b.activation ?? 0) - (a.activation ?? 0));
    const target = matches[0];
    if (!target) return;
    setView((v) => (v.hidden.has(target.id) || (v.focus && !v.focus.has(target.id)) ? { ...v, hidden: new Set(), focus: null } : v));
    setSelection({ type: "node", id: target.id });
    const cy = cyRef.current;
    if (cy) cy.animate({ center: { eles: cy.getElementById(target.id) }, zoom: Math.max(cy.zoom(), 1.2) }, { duration: 300 });
  }, [focusFeature, result]);

  async function build() {
    abort.current?.abort();
    const ctl = new AbortController();
    abort.current = ctl;
    setRunning(true);
    setError(null);
    setPendingJob(null);
    try {
      const out = await api.runAttribute(experimentId, prompt, { signal: ctl.signal, onJob: setPendingJob, intervalMs: 1500 });
      setJob(out.job);
      setView(DEFAULT_VIEW);
      setSelection(null);
      setPath(null);
      setPathStart(null);
      setResult(out.result);
    } catch (e) {
      if (!ctl.signal.aborted) setError(e);
    } finally {
      if (abort.current === ctl) setRunning(false);
    }
  }

  function resetView() {
    setView(DEFAULT_VIEW);
    setSelection(null);
    setPath(null);
    setPathStart(null);
    const cy = cyRef.current;
    if (cy && result) {
      const pos = layoutGraph(result);
      cy.batch(() => {
        cy.nodes().forEach((n) => {
          n.position({ ...pos.get(n.id())! });
        });
      });
      cy.fit(undefined, 20);
    }
  }

  function exportJson() {
    if (!result || !job) return;
    const blob = new Blob([JSON.stringify(exportGraph(result, job, prompt), null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `attribution-graph-${job.job_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function choosePathEnd(id: string) {
    if (!result) return;
    if (!pathStart || pathStart === id) {
      setPathStart(id);
      setPath(null);
      return;
    }
    // Paths through what is on screen, so the highlight matches the drawing.
    const shownEdges = result.edges.filter((e) => visible?.edges.has(edgeKey(e)));
    setPath(pathBetween(shownEdges, pathStart, id));
    setPathStart(null);
  }

  const patch = (p: Partial<GraphView>) => setView((v) => ({ ...v, ...p }));
  const selectedNode = selection?.type === "node" ? nodesById.get(selection.id) ?? null : null;
  const selectedEdge = selection?.type === "edge" ? edgesById.get(selection.id) ?? null : null;
  const hovered = hover ? nodesById.get(hover) : null;
  const pruning = result?.pruning ?? {};
  const num = (k: string) => (typeof pruning[k] === "number" ? (pruning[k] as number).toLocaleString() : "?");

  return (
    <div className="card graph-card">
      <div className="card-head">
        <h3>
          Attribution graph <Help term="attribution" />
        </h3>
        <span className="badge badge-estimate" title="Edge weights are estimates from the transcoder replacement model">
          estimate
        </span>
      </div>

      {!result && !loading && (
        <div className="run-row">
          <button type="button" className="btn btn-secondary" onClick={() => void build()} disabled={running}>
            {running ? "Building..." : "Build attribution graph"}
          </button>
          {running && (
            <button type="button" className="btn btn-secondary" onClick={() => abort.current?.abort()}>
              Stop waiting
            </button>
          )}
          {!running && (
            <span className="muted small">
              Traces which features led to the model's most likely next tokens. About 1 to 2 minutes on the RTX 2060.
            </span>
          )}
          {running && (
            <span className="progress small" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
              {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Graph progress" />}
            </span>
          )}
        </div>
      )}
      {loading && (
        <span className="progress small">
          <span className="spinner" aria-hidden="true" /> Loading graph...
        </span>
      )}
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {result && visible && (
        <>
          <p className="small graph-note">
            Arrows point from cause to effect: tokens at the bottom, outputs at the top, layers in between.
            Edge weights are <strong>estimated</strong> attributions, not tested causal effects; test them with an intervention.
          </p>
          <p className="small muted">
            Explaining:{" "}
            {result.logit_targets.map((t, i) => (
              <span key={i} className="graph-target">
                <code>{displayToken(t.token)}</code> {percent(t.prob)}
              </span>
            ))}
          </p>

          <div className="row graph-controls">
            <label className="field narrow" title="Hide edges weaker than this share of the strongest edge">
              <span>Min. edge strength: {percent(view.minWeight)}</span>
              <input type="range" min={0} max={0.5} step={0.01} value={view.minWeight} onChange={(e) => patch({ minWeight: Number(e.target.value) })} />
            </label>
            <label className="field narrow">
              <span>Layers from</span>
              <input
                type="number"
                min={layers.min}
                max={layers.max}
                value={view.layers?.[0] ?? layers.min}
                onChange={(e) => patch({ layers: [Number(e.target.value), view.layers?.[1] ?? layers.max] })}
              />
            </label>
            <label className="field narrow">
              <span>to</span>
              <input
                type="number"
                min={layers.min}
                max={layers.max}
                value={view.layers?.[1] ?? layers.max}
                onChange={(e) => patch({ layers: [view.layers?.[0] ?? layers.min, Number(e.target.value)] })}
              />
            </label>
            <label className="check">
              <input type="checkbox" checked={view.showErrors} onChange={(e) => patch({ showErrors: e.target.checked })} /> Error nodes{" "}
              <Help term="errorNodes" />
            </label>
            <label className="check">
              <input type="checkbox" checked={view.hideIsolated} onChange={(e) => patch({ hideIsolated: e.target.checked })} /> Hide unconnected
            </label>
          </div>
          <div className="row graph-actions">
            <button type="button" className="btn btn-small" onClick={() => cyRef.current?.fit(cyRef.current.elements(":visible"), 20)}>
              Fit to screen
            </button>
            <button type="button" className="btn btn-small" onClick={resetView}>
              Reset
            </button>
            {view.focus && (
              <button type="button" className="btn btn-small" onClick={() => patch({ focus: null })}>
                Show whole graph
              </button>
            )}
            {view.hidden.size > 0 && (
              <button type="button" className="btn btn-small" onClick={() => patch({ hidden: new Set() })}>
                Unhide {view.hidden.size} node{view.hidden.size === 1 ? "" : "s"}
              </button>
            )}
            {(path || pathStart) && (
              <button
                type="button"
                className="btn btn-small"
                onClick={() => {
                  setPath(null);
                  setPathStart(null);
                }}
              >
                Clear path
              </button>
            )}
            <button type="button" className="btn btn-small" onClick={exportJson}>
              Export JSON
            </button>
            <button type="button" className="btn btn-small" onClick={() => void build()} disabled={running}>
              {running ? "Building..." : "Rebuild"}
            </button>
            <span className="muted small graph-count">
              Showing {visible.nodes.size} of {result.nodes.length} nodes, {visible.edges.size} of {result.edges.length} edges
            </span>
          </div>
          {pathStart && <p className="small graph-hint">Path: now pick the other end (select a node, then "Path to here").</p>}
          {path && path.nodes.size === 0 && <p className="small graph-hint">No path between those nodes through the edges on screen.</p>}

          <div className="feature-layout graph-layout">
            <div>
              <div ref={containerRef} className="graph-canvas" role="img" aria-label="Attribution graph" />
              <p className="small muted graph-hover">
                {hovered ? (
                  <>
                    <strong>{nodeName(hovered, result.input_tokens)}</strong>
                    {describe(hovered) ? ` · ${describe(hovered)}` : ""}
                    {hovered.position != null && ` · token ${hovered.position} ${JSON.stringify(result.input_tokens[hovered.position] ?? "")}`}
                    {hovered.activation != null && ` · activation ${formatActivation(hovered.activation)}`}
                  </>
                ) : (
                  "Scroll to zoom, drag the background to pan, drag a node to move it, click a node or edge for details."
                )}
              </p>
              <div className="graph-legend small muted">
                <span><i className="dot" style={{ background: COLORS.feature }} /> feature</span>
                <span><i className="dot diamond" style={{ background: COLORS.error }} /> error (unexplained)</span>
                <span><i className="dot square" style={{ background: COLORS.token }} /> input token</span>
                <span><i className="dot square" style={{ background: COLORS.logit }} /> output token</span>
                <span><i className="line" style={{ background: COLORS.positive }} /> pushes up</span>
                <span><i className="line" style={{ background: COLORS.negative }} /> pushes down</span>
              </div>
              <p className="small muted">
                The worker kept {num("n_feature_nodes_kept")} of {num("n_feature_nodes_after_prune")} influential features (from{" "}
                {result.n_active_features.toLocaleString()} active) and {num("n_edges_kept")} of {num("n_edges_after_prune")} edges after pruning.
              </p>
            </div>

            <aside className="feature-details">
              {!selectedNode && !selectedEdge && (
                <div className="feature-details-empty small muted">
                  Click a node to see what it is, its strongest inputs and outputs, and to expand, isolate or hide it. Click an edge to see its weight.
                </div>
              )}
              {selectedNode && (
                <NodeDetails
                  node={selectedNode}
                  result={result}
                  visible={visible}
                  maxW={maxW}
                  description={describe(selectedNode)}
                  transcoderSetId={transcoderSetId}
                  nodesById={nodesById}
                  pathStart={pathStart}
                  onSelect={(id) => setSelection({ type: "node", id })}
                  onExpand={(dir) => patch({ revealed: new Set([...view.revealed, ...expandEdges(result.edges, selectedNode.id, dir)]) })}
                  onIsolate={() => patch({ focus: neighbourhood(result.edges, selectedNode.id), hidden: new Set() })}
                  onHide={() => {
                    patch({ hidden: new Set([...view.hidden, selectedNode.id]) });
                    setSelection(null);
                  }}
                  onPath={() => choosePathEnd(selectedNode.id)}
                  onOpenFeature={onOpenFeature}
                  onLabel={(l) => setLabels((m) => new Map(m).set(featureKey(l.layer, l.feature), l))}
                />
              )}
              {selectedEdge && (
                <div>
                  <h4>Connection</h4>
                  <p className="small">
                    <button type="button" className="link-btn" onClick={() => setSelection({ type: "node", id: selectedEdge.source })}>
                      {nodeName(nodesById.get(selectedEdge.source)!, result.input_tokens)}
                    </button>{" "}
                    →{" "}
                    <button type="button" className="link-btn" onClick={() => setSelection({ type: "node", id: selectedEdge.target })}>
                      {nodeName(nodesById.get(selectedEdge.target)!, result.input_tokens)}
                    </button>
                  </p>
                  <p className="small">
                    Weight <strong>{formatWeight(selectedEdge.weight)}</strong> ({percent(Math.abs(selectedEdge.weight) / (maxW || 1))} of the strongest
                    edge). {selectedEdge.weight >= 0 ? "Pushes the target up." : "Pushes the target down."}
                  </p>
                  <p className="small muted">
                    Estimated direct attribution from the transcoder replacement model, not a tested causal effect.
                  </p>
                </div>
              )}
            </aside>
          </div>
        </>
      )}
    </div>
  );
}

const KIND_TEXT: Record<GraphNode["kind"], string> = {
  feature: "A transcoder feature active at this token.",
  error: "What the transcoder at this layer and token fails to reconstruct: computation no feature explains.",
  token: "An input token. Its embedding is where everything starts.",
  logit: "A candidate next token the graph explains.",
};

function NodeDetails(props: {
  node: GraphNode;
  result: AttributeResult;
  visible: Visible;
  maxW: number;
  description: string | null;
  transcoderSetId: string | null;
  nodesById: Map<string, GraphNode>;
  pathStart: string | null;
  onSelect: (id: string) => void;
  onExpand: (direction: "up" | "down") => void;
  onIsolate: () => void;
  onHide: () => void;
  onPath: () => void;
  onOpenFeature?: (layer: number, feature: number) => void;
  onLabel: (label: FeatureLabel) => void;
}) {
  const { node, result, visible, maxW, nodesById } = props;
  const { incoming, outgoing } = nodeEdges(result.edges, node.id);
  const tokens = result.input_tokens;
  const hiddenIn = incoming.filter((e) => !visible.edges.has(edgeKey(e))).length;
  const hiddenOut = outgoing.filter((e) => !visible.edges.has(edgeKey(e))).length;
  const isFeature = node.kind === "feature" && node.layer != null && node.feature != null;

  const list = (edges: GraphEdge[], other: (e: GraphEdge) => string) => (
    <ul className="graph-edges small">
      {edges.slice(0, 8).map((e) => {
        const id = other(e);
        const n = nodesById.get(id);
        return (
          <li key={edgeKey(e)} className={visible.edges.has(edgeKey(e)) ? "" : "muted"}>
            <button type="button" className="link-btn" onClick={() => props.onSelect(id)}>
              {n ? nodeName(n, tokens) : id}
            </button>
            {n?.position != null && n.kind !== "token" && <span className="muted"> @{n.position}</span>}
            <span className={e.weight >= 0 ? "w-pos" : "w-neg"}> {formatWeight(e.weight)}</span>
            <span className="muted"> ({Math.round((Math.abs(e.weight) / (maxW || 1)) * 100)}%)</span>
          </li>
        );
      })}
      {edges.length === 0 && <li className="muted">none</li>}
      {edges.length > 8 && <li className="muted">and {edges.length - 8} more</li>}
    </ul>
  );

  return (
    <div>
      <h4>{nodeName(node, tokens)}</h4>
      <p className="small muted">{KIND_TEXT[node.kind]}</p>
      <dl className="graph-kv small">
        {node.layer != null && (
          <>
            <dt>Layer</dt>
            <dd>{node.layer}</dd>
          </>
        )}
        {node.position != null && (
          <>
            <dt>Token</dt>
            <dd>
              {node.position} <code>{displayToken(tokens[node.position] ?? "")}</code>
            </dd>
          </>
        )}
        {node.activation != null && (
          <>
            <dt>Activation</dt>
            <dd>{formatActivation(node.activation)}</dd>
          </>
        )}
        {node.kind === "logit" && (
          <>
            <dt>Probability</dt>
            <dd>{percent(result.logit_targets.find((t) => t.token === node.label)?.prob ?? 0)}</dd>
          </>
        )}
      </dl>
      <div className="graph-node-actions">
        <button type="button" className="btn btn-small" onClick={() => props.onExpand("up")} disabled={hiddenIn === 0} title="Show this node's weaker incoming edges too">
          Expand inputs{hiddenIn ? ` (+${hiddenIn})` : ""}
        </button>
        <button type="button" className="btn btn-small" onClick={() => props.onExpand("down")} disabled={hiddenOut === 0} title="Show this node's weaker outgoing edges too">
          Expand outputs{hiddenOut ? ` (+${hiddenOut})` : ""}
        </button>
        <button type="button" className="btn btn-small" onClick={props.onIsolate} title="Show only this node and its direct inputs and outputs">
          Isolate circuit
        </button>
        <button type="button" className="btn btn-small" onClick={props.onPath}>
          {props.pathStart && props.pathStart !== node.id ? "Path to here" : "Start path here"}
        </button>
        {node.kind !== "token" && node.kind !== "logit" && (
          <button type="button" className="btn btn-small" onClick={props.onHide}>
            Hide
          </button>
        )}
        {isFeature && props.onOpenFeature && (
          <button type="button" className="btn btn-small" onClick={() => props.onOpenFeature!(node.layer!, node.feature!)}>
            Open in Feature explorer
          </button>
        )}
      </div>
      <h5>Strongest inputs</h5>
      {list(incoming, (e) => e.source)}
      <h5>Strongest outputs</h5>
      {list(outgoing, (e) => e.target)}
      {isFeature && (
        <FeatureDictionary
          key={node.id}
          setId={props.transcoderSetId}
          layer={node.layer!}
          feature={node.feature!}
          neuronpediaLink={props.transcoderSetId ? neuronpediaUrl(props.transcoderSetId, node.layer!, node.feature!) : null}
          onLabel={props.onLabel}
        />
      )}
    </div>
  );
}
