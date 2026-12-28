import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, STOP_JOB, api } from "../api";
import { formatActivation } from "../activations";
import { featureKey, neuronpediaUrl } from "../features";
import {
  graphScores,
  NO_EXTRA,
  addNeighbours,
  describeTargets,
  edgeKey,
  expandEdges,
  exportGraph,
  formatProb,
  graphLayers,
  layoutGraph,
  maxAbsWeight,
  mergeGraph,
  neighbourhood,
  nodeEdges,
  nodeName,
  pathBetween,
  placeNewNodes,
  targetParams,
  typedTargetProblem,
  visibleGraph,
  type GraphExtra,
  type GraphSummary,
  type GraphView,
  type TargetChoice,
  type Visible,
} from "../graph";
import type { GraphHighlight } from "../circuits";
import { displayToken, latestGenerateJob, statusLabel } from "../logic";
import type { AttributeResult, FeatureLabel, GraphEdge, GraphNode, JobInfo, TokenProb } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Notes } from "./Notes";
import { FeatureDictionary, withLabel } from "./FeatureDictionary";
import { Help } from "./Help";
import { InterventionControls } from "./InterventionControls";
import { CategoryTag, LabelMark } from "./CategoryTag";
import { MoreOptions, StrengthWord } from "./ModeControls";
import { useMode, useReportProgress } from "./modeContext";
import { adaptViewToMode, graphViewFor } from "../modes";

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
  /** Told which graph is on screen (built or opened). */
  onGraphShown?: (job: JobInfo, result: AttributeResult) => void;
  /** Show and highlight these nodes and edges, opening their graph if needed. The nonce re-triggers it. */
  highlight?: (GraphHighlight & { nonce: number }) | null;
}

type Selection = { type: "node"; id: string } | { type: "edge"; id: string } | null;

const COLORS = { feature: "#ea580c", error: "#9aa3b2", token: "#1d2330", logit: "#1f8a4c", positive: "#2563eb", negative: "#c23a3a" };

export const GRAPH_STYLE: cytoscape.StylesheetJson = [
  // min-zoomed-font-size: Cytoscape skips labels smaller than this many screen pixels (unreadable, and slow to draw).
  { selector: "node", style: { width: 11, height: 11, "background-color": COLORS.feature, label: "", "font-size": 10, "min-zoomed-font-size": 6 } },
  { selector: 'node[kind = "error"]', style: { shape: "diamond", "background-color": COLORS.error, width: 10, height: 10 } },
  // Exploration Mode: a short name on every feature node (the Claude-written label when there is one).
  {
    selector: 'node.named[kind = "feature"]',
    style: {
      label: "data(short)",
      "text-valign": "top",
      "text-margin-y": -2,
      "font-size": 9,
      "min-zoomed-font-size": 8,
      color: "#646d7e",
      "text-background-color": "#ffffff",
      "text-background-opacity": 0.7,
      "text-background-padding": "1px",
    },
  },
  // Described features: larger and darker, so the names read first when zoomed out.
  { selector: 'node.named[kind = "feature"][?described]', style: { "font-size": 12, "min-zoomed-font-size": 4, color: "#1d2330", "font-weight": 600 } },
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
  // Loaded later from the full graph (hidden by pruning or the display caps).
  { selector: "node.extra", style: { "border-width": 1.5, "border-style": "dashed", "border-color": "#1d2330" } },
  { selector: "edge.extra", style: { "line-style": "dashed" } },
];

/** Above this many elements, drawing switches to settings for large graphs (see cyOptions). */
export const LARGE_GRAPH_ELEMENTS = 4000;
/** Hidden connections loaded per click of "Load more". */
const MORE_PAGE = 25;

function webglAvailable(): boolean {
  try {
    return !!document.createElement("canvas").getContext("webgl2");
  } catch {
    return false;
  }
}

/** Cytoscape options. Large graphs skip edges and use a cached texture while panning or zooming. */
export function cyOptions(nElements: number, webgl: boolean): Partial<cytoscape.CytoscapeOptions> {
  const large = nElements > LARGE_GRAPH_ELEMENTS;
  return {
    hideEdgesOnViewport: large,
    textureOnViewport: large && !webgl,
    pixelRatio: large ? 1 : "auto",
    motionBlur: false,
    ...(webgl ? { webgl: true } : {}),
  } as Partial<cytoscape.CytoscapeOptions>;
}

// Class flags kept per element, so only elements whose state changes are touched (cheap on big graphs).
const F_HIDDEN = 1;
const F_DIM = 2;
const F_LIT = 4;
const F_CHOSEN = 8;
const F_PATHEND = 16;
const FLAG_CLASSES: [number, string][] = [
  [F_HIDDEN, "hidden"],
  [F_DIM, "dim"],
  [F_LIT, "lit"],
  [F_CHOSEN, "chosen"],
  [F_PATHEND, "pathend"],
];

function formatWeight(w: number): string {
  return `${w >= 0 ? "+" : ""}${formatActivation(w)}`;
}

function percent(x: number): string {
  return `${Math.round(x * 100)}%`;
}

function shortTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

interface MoreState {
  loaded: number;
  total: number | null;
  loading: boolean;
  error: string | null;
}

/** A node's short on-graph name: its description (shortened) or its ID. */
function shortName(n: GraphNode, desc: string | null, tokens: readonly string[]): string {
  if (!desc) return nodeName(n, tokens);
  return desc.length > 26 ? `${desc.slice(0, 25)}…` : desc;
}

export function AttributionGraph({ experimentId, prompt, initialJob, transcoderSetId, focusFeature, onOpenFeature, onGraphShown, highlight }: Props) {
  const { mode } = useMode();
  const exploration = mode === "exploration";
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const [job, setJob] = useState<JobInfo | null>(initialJob ?? null);
  /** The graph as built by the worker. */
  const [result, setResult] = useState<AttributeResult | null>(null);
  /** Hidden nodes and edges loaded since from the full graph ("Load more"). */
  const [extra, setExtra] = useState<GraphExtra>(NO_EXTRA);
  const [more, setMore] = useState<Map<string, MoreState>>(new Map());
  const [graphs, setGraphs] = useState<GraphSummary[]>([]);
  const [topK, setTopK] = useState<TokenProb[] | null>(null);
  const [targetMode, setTargetMode] = useState<"auto" | "chosen">("auto");
  const [chosen, setChosen] = useState<TargetChoice[]>([]);
  /** WebGL drawing: null = automatic (on for large graphs when the browser supports it). */
  const [webglChoice, setWebgl] = useState<boolean | null>(null);
  const [pendingJob, setPendingJob] = useState<JobInfo | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<GraphView>(() => graphViewFor(mode));
  const [selection, setSelection] = useState<Selection>(null);
  const [pathStart, setPathStart] = useState<string | null>(null);
  const [path, setPath] = useState<Visible | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [labels, setLabels] = useState<Map<string, FeatureLabel>>(new Map());
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);
  const flagsRef = useRef<Map<string, number>>(new Map());
  const abort = useRef<AbortController | null>(null);
  const loadCtl = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      abort.current?.abort();
      loadCtl.current?.abort();
    },
    [],
  );

  function showGraph(j: JobInfo, r: AttributeResult) {
    setJob(j);
    setResult(r);
    setExtra(NO_EXTRA);
    setMore(new Map());
    setView(graphViewFor(modeRef.current));
    setSelection(null);
    setPath(null);
    setPathStart(null);
    onGraphShown?.(j, r);
  }

  /** Load a saved graph of this experiment. */
  function openGraph(jobId: string, known?: JobInfo) {
    loadCtl.current?.abort();
    const ctl = new AbortController();
    loadCtl.current = ctl;
    setLoading(true);
    setError(null);
    Promise.all([known ? Promise.resolve(known) : api.getJob(jobId, ctl.signal), api.getAttribution(jobId, ctl.signal)])
      .then(([j, r]) => {
        showGraph(j, r);
        // Its result is stored now, so the list can say what it explains.
        setGraphs((gs) =>
          gs.map((g) =>
            g.job_id === j.job_id && g.targets === null
              ? { ...g, targets: r.logit_targets, target_mode: r.pruning.target_mode === "chosen" ? "chosen" : "auto" }
              : g,
          ),
        );
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setError(e);
      })
      .finally(() => {
        if (!ctl.signal.aborted) setLoading(false);
      });
  }

  // Re-open the experiment's last graph.
  useEffect(() => {
    if (initialJob) openGraph(initialJob.job_id, initialJob);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialJob]);

  // The experiment's saved graphs, and the model's top next-token predictions to pick targets from.
  useEffect(() => {
    const ctl = new AbortController();
    api
      .listGraphs(experimentId, ctl.signal)
      .then(setGraphs)
      .catch(() => undefined); // an older API without the list: only the latest graph is offered
    api
      .getExperiment(experimentId, ctl.signal)
      .then(async (d) => {
        const gen = latestGenerateJob(d.jobs);
        if (!gen) return;
        const r = await api.getJobResult(gen.job_id, ctl.signal);
        if (r.kind === "generate") setTopK(r.next_token_top_k);
      })
      .catch(() => undefined); // without predictions the user can still type a token
    return () => ctl.abort();
  }, [experimentId]);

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

  /** The graph on screen: as built, plus what was loaded from the full graph. */
  const graph = useMemo(() => (result ? mergeGraph(result, extra) : null), [result, extra]);
  const extraIds = useMemo(() => new Set([...extra.nodes.map((n) => n.id), ...extra.edges.map(edgeKey)]), [extra]);
  const nodesById = useMemo(() => new Map((graph?.nodes ?? []).map((n) => [n.id, n])), [graph]);
  const edgesById = useMemo(() => new Map((graph?.edges ?? []).map((e) => [edgeKey(e), e])), [graph]);
  // Weights are scaled to the strongest edge of the graph as built, so loading more keeps the scale.
  const maxW = useMemo(() => maxAbsWeight(result?.edges ?? []), [result]);
  const layers = useMemo(() => graphLayers(result?.nodes ?? []), [result]);
  const visible = useMemo(() => (graph ? visibleGraph(graph, view, maxW) : null), [graph, view, maxW]);
  const large = (result?.nodes.length ?? 0) + (result?.edges.length ?? 0) > LARGE_GRAPH_ELEMENTS;
  const canWebgl = useMemo(() => webglAvailable(), []);
  const webgl = canWebgl && (webglChoice ?? large);
  const maxFeatureAct = useMemo(() => (graph?.nodes ?? []).reduce((m, n) => (n.kind === "feature" ? Math.max(m, n.activation ?? 0) : m), 0), [graph]);
  const visibleRef = useRef(visible);
  visibleRef.current = visible;

  const describe = (n: GraphNode): string | null => {
    if (n.kind !== "feature" || n.layer == null || n.feature == null) return null;
    return labels.get(featureKey(n.layer, n.feature))?.label ?? null;
  };
  const describeRef = useRef(describe);
  describeRef.current = describe;

  // Show a circuit (or part of it). Pieces the pruned graph left out are added, as "Load more" does.
  const shownNonce = useRef(0);
  const openedNonce = useRef(0);
  useEffect(() => {
    if (!highlight || highlight.nonce === shownNonce.current) return;
    if (job?.job_id !== highlight.jobId || !result) {
      if (openedNonce.current !== highlight.nonce) openGraph(highlight.jobId); // once: a failure is shown, not retried
      openedNonce.current = highlight.nonce;
      return;
    }
    shownNonce.current = highlight.nonce;
    const keys = highlight.edges.map(edgeKey);
    const ids = new Set([...highlight.nodes.map((n) => n.id), ...highlight.edges.flatMap((e) => [e.source, e.target])]);
    setExtra((x) => addNeighbours(mergeGraph(result, x), x, highlight));
    setView((v) => ({
      ...v, layers: null, focus: null, hideIsolated: highlight.edges.length > 0 && v.hideIsolated,
      hidden: new Set([...v.hidden].filter((id) => !ids.has(id))), revealed: new Set([...v.revealed, ...keys]),
    }));
    setSelection(null);
    setPathStart(null);
    setPath({ nodes: ids, edges: new Set(keys) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [highlight, job, result]);

  /** Cytoscape elements; those not visible start hidden, so a big graph is not styled twice on load. */
  function elementsFor(r: AttributeResult, nodes: readonly GraphNode[], edges: readonly GraphEdge[], pos: Map<string, { x: number; y: number }>, max: number, cls = ""): ElementDefinition[] {
    const vis = visibleRef.current;
    const flags = flagsRef.current;
    const classes = (id: string, shown: boolean) => {
      if (!vis || shown) return cls;
      flags.set(id, F_HIDDEN);
      return cls ? `${cls} hidden` : "hidden";
    };
    const prob = new Map(r.logit_targets.map((t) => [t.token, t.prob]));
    const out: ElementDefinition[] = [];
    for (const n of nodes) {
      const text =
        n.kind === "token"
          ? displayToken(n.label ?? r.input_tokens[n.position ?? 0] ?? "")
          : n.kind === "logit"
            ? `${displayToken(n.label ?? "")} ${formatProb(prob.get(n.label ?? "") ?? 0)}`
            : "";
      const desc = describeRef.current(n);
      const name = desc ? `${nodeName(n, r.input_tokens)} · ${desc}` : nodeName(n, r.input_tokens);
      const short = shortName(n, desc, r.input_tokens);
      out.push({ group: "nodes", data: { id: n.id, kind: n.kind, text, name, short, described: !!desc }, position: { ...(pos.get(n.id) ?? { x: 0, y: 0 }) }, classes: classes(n.id, !!vis?.nodes.has(n.id)) });
    }
    for (const e of edges) {
      out.push({
        group: "edges",
        data: { id: edgeKey(e), source: e.source, target: e.target, mag: Math.min(1, Math.abs(e.weight) / max), sign: Math.sign(e.weight) },
        classes: classes(edgeKey(e), !!vis?.edges.has(edgeKey(e))),
      });
    }
    return out;
  }

  // Build the Cytoscape graph whenever a new result arrives (or the drawing mode changes).
  useEffect(() => {
    if (!result || !containerRef.current) return;
    const t0 = performance.now();
    const pos = layoutGraph(result);
    const max = maxAbsWeight(result.edges) || 1;
    flagsRef.current = new Map();
    const elements = elementsFor(result, result.nodes, result.edges, pos, max);
    // Redrawn (e.g. WebGL switched): keep what was loaded from the full graph.
    if (extra.edges.length || extra.nodes.length) {
      elements.push(...elementsFor(result, extra.nodes, extra.edges, placeNewNodes(result, result.nodes, extra.nodes), max, "extra"));
    }
    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: GRAPH_STYLE,
      layout: { name: "preset" },
      boxSelectionEnabled: false,
      selectionType: "single",
      wheelSensitivity: 0.3,
      minZoom: 0.05,
      maxZoom: 4,
      ...cyOptions(elements.length, webgl),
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
    if (import.meta.env.DEV) console.debug(`[graph] built ${elements.length} elements in ${(performance.now() - t0).toFixed(0)} ms (webgl ${webgl})`);
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, webgl]);

  // Add what "Load more" fetched, next to the nodes already drawn, without moving anything.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !result || !graph) return;
    const newNodes = extra.nodes.filter((n) => cy.getElementById(n.id).empty());
    const newEdges = extra.edges.filter((e) => cy.getElementById(edgeKey(e)).empty());
    if (newNodes.length === 0 && newEdges.length === 0) return;
    const drawn = graph.nodes.filter((n) => !newNodes.includes(n));
    const pos = placeNewNodes(result, drawn, newNodes);
    cy.batch(() => {
      cy.add(elementsFor(result, newNodes, newEdges, pos, maxAbsWeight(result.edges) || 1, "extra"));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [extra]);

  // Keep descriptions in node names current as labels arrive.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy || !graph) return;
    cy.batch(() => {
      for (const n of graph.nodes) {
        if (n.kind !== "feature") continue;
        const desc = describe(n);
        const name = desc ? `${nodeName(n, graph.input_tokens)} · ${desc}` : nodeName(n, graph.input_tokens);
        const el = cy.getElementById(n.id);
        if (el.nonempty() && el.data("name") !== name) el.data({ name, short: shortName(n, desc, graph.input_tokens), described: !!desc });
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labels, graph]);

  // Visibility, selection and path highlighting. Only elements whose classes change are touched.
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
    const flags = flagsRef.current;
    cy.batch(() => {
      cy.elements().forEach((el) => {
        const id = el.id();
        const isNode = el.isNode();
        const shown = isNode ? visible.nodes.has(id) : visible.edges.has(id);
        const onPath = path ? path.nodes.has(id) || path.edges.has(id) : true;
        let f = 0;
        if (!shown) f |= F_HIDDEN;
        if (!onPath || (lit.size > 0 && !lit.has(id) && !path)) f |= F_DIM;
        if (lit.has(id) || (path !== null && onPath && isNode)) f |= F_LIT;
        if (selection?.type === "node" && selection.id === id) f |= F_CHOSEN;
        if (pathStart === id) f |= F_PATHEND;
        const before = flags.get(id) ?? 0;
        if (f === before) return;
        flags.set(id, f);
        for (const [bit, cls] of FLAG_CLASSES) if ((f & bit) !== (before & bit)) el.toggleClass(cls, (f & bit) !== 0);
      });
    });
  }, [visible, selection, path, pathStart, edgesById, extra]);

  // A mode switch: move the edge threshold to the new mode's default unless the user changed it. View only:
  // nothing is fetched or rebuilt, and selection, hidden nodes and loaded connections stay.
  const lastMode = useRef(mode);
  useEffect(() => {
    const from = lastMode.current;
    lastMode.current = mode;
    if (from !== mode) setView((v) => adaptViewToMode(v, from, mode));
  }, [mode]);

  // Names on feature nodes in Exploration (cheap: one class per feature node).
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.batch(() => {
      cy.nodes('[kind = "feature"]').toggleClass("named", exploration);
    });
  }, [exploration, result, webgl, extra]);

  // Progress for the "What next?" guide.
  const report = useReportProgress();
  useEffect(() => {
    if (result) report(experimentId, { graphBuilt: true });
  }, [result, experimentId, report]);
  useEffect(() => {
    if (selection?.type === "node" && nodesById.get(selection.id)?.kind === "feature") report(experimentId, { featureInspected: true });
  }, [selection, nodesById, experimentId, report]);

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
    const t = targetMode === "chosen" ? targetParams(chosen) : { ids: [], tokens: [] };
    try {
      const out = await api.runAttribute(experimentId, prompt, {
        signal: ctl.signal,
        onJob: setPendingJob,
        intervalMs: 1500,
        targetTokenIds: t.ids,
        targetTokens: t.tokens,
      });
      showGraph(out.job, out.result);
      api
        .listGraphs(experimentId, ctl.signal)
        .then(setGraphs)
        .catch(() => undefined);
    } catch (e) {
      if (!ctl.signal.aborted) setError(e);
    } finally {
      if (abort.current === ctl) setRunning(false);
    }
  }

  /** Fetch the next page of a node's hidden connections and draw them. */
  async function loadMore(id: string, direction: "in" | "out") {
    if (!job || !graph) return;
    const key = `${direction}:${id}`;
    const cur = more.get(key) ?? { loaded: 0, total: null, loading: false, error: null };
    if (cur.loading) return;
    const set = (s: MoreState) => setMore((m) => new Map(m).set(key, s));
    set({ ...cur, loading: true, error: null });
    try {
      const page = await api.getGraphNeighbours(job.job_id, { node: id, direction, limit: MORE_PAGE, offset: cur.loaded });
      setExtra((x) => addNeighbours(mergeGraph(result!, x), x, page));
      setView((v) => ({ ...v, revealed: new Set([...v.revealed, ...page.edges.map(edgeKey)]) }));
      set({ loaded: cur.loaded + page.edges.length, total: page.total, loading: false, error: null });
    } catch (e) {
      const msg = e instanceof ApiError ? `${e.message}${e.hint ? ` ${e.hint}` : ""}` : String(e);
      set({ ...cur, loading: false, error: msg });
    }
  }

  function resetView() {
    setView(graphViewFor(modeRef.current));
    setSelection(null);
    setPath(null);
    setPathStart(null);
    const cy = cyRef.current;
    if (cy && result && graph) {
      const pos = layoutGraph(result);
      const extraPos = placeNewNodes(result, result.nodes, extra.nodes);
      cy.batch(() => {
        cy.nodes().forEach((n) => {
          const p = pos.get(n.id()) ?? extraPos.get(n.id());
          if (p) n.position({ ...p });
        });
      });
      cy.fit(undefined, 20);
    }
  }

  function exportJson() {
    if (!graph || !job) return;
    const blob = new Blob([JSON.stringify(exportGraph(graph, job, prompt), null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `attribution-graph-${job.job_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function choosePathEnd(id: string) {
    if (!graph) return;
    if (!pathStart || pathStart === id) {
      setPathStart(id);
      setPath(null);
      return;
    }
    // Paths through what is on screen, so the highlight matches the drawing.
    const shownEdges = graph.edges.filter((e) => visible?.edges.has(edgeKey(e)));
    setPath(pathBetween(shownEdges, pathStart, id));
    setPathStart(null);
  }

  const patch = (p: Partial<GraphView>) => setView((v) => ({ ...v, ...p }));
  const selectedNode = selection?.type === "node" ? nodesById.get(selection.id) ?? null : null;
  const selectedEdge = selection?.type === "edge" ? edgesById.get(selection.id) ?? null : null;
  const hovered = hover ? nodesById.get(hover) : null;
  const pruning = result?.pruning ?? {};
  const num = (k: string) => (typeof pruning[k] === "number" ? (pruning[k] as number).toLocaleString() : "?");
  const scores = graphScores(pruning);
  const hasReserve = typeof pruning.n_reserve_edges === "number";
  const chosenMissing = targetMode === "chosen" && chosen.length === 0;
  const savedJobs = graphs.length > 0 ? graphs : job ? [{ job_id: job.job_id, created_at: job.created_at } as GraphSummary] : [];

  const picker = (
    <TargetPicker
      mode={targetMode}
      onMode={setTargetMode}
      topK={topK}
      chosen={chosen}
      onChosen={setChosen}
      disabled={running}
    />
  );
  const buildButtons = (label: string) => (
    <div className="run-row">
      <button type="button" className="btn btn-secondary" onClick={() => void build()} disabled={running || chosenMissing}>
        {running ? "Building..." : label}
      </button>
      {running && (
        <button type="button" className="btn btn-secondary" onClick={() => abort.current?.abort(STOP_JOB)}>
          Stop
        </button>
      )}
      {!running && chosenMissing && <span className="muted small">Pick or type at least one output token.</span>}
      {!running && !chosenMissing && <span className="muted small">About 1 to 2 minutes on the RTX 2060.</span>}
      {running && (
        <span className="progress small" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          {pendingJob ? `${statusLabel(pendingJob)}${pendingJob.message ? ` - ${pendingJob.message}` : ""}` : "Submitting..."}
          {pendingJob?.status === "running" && <progress max={1} value={pendingJob.progress} aria-label="Graph progress" />}
        </span>
      )}
    </div>
  );

  return (
    <div className="card graph-card">
      <div className="card-head">
        <h3>
          Attribution graph <Help term="attribution" />
        </h3>
        <CategoryTag category="estimated" />
      </div>

      {!result && !loading && (
        <>
          <p className="small muted">Traces which features led the model to an output token. Choose what to explain, then build the graph.</p>
          {picker}
          {buildButtons("Build attribution graph")}
        </>
      )}
      {loading && (
        <span className="progress small">
          <span className="spinner" aria-hidden="true" /> Loading graph...
        </span>
      )}
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

      {result && graph && visible && (
        <>
          <p className="small graph-note">
            Arrows point from cause to effect: tokens at the bottom, outputs at the top, layers in between.
            Edge weights are <strong>estimated</strong> attributions, not tested causal effects; test them with an intervention.
          </p>
          <div className="row graph-saved">
            {savedJobs.length > 1 && (
              <label className="field">
                <span>Saved graphs for this prompt ({savedJobs.length})</span>
                <select
                  value={job?.job_id ?? ""}
                  onChange={(e) => {
                    if (e.target.value) openGraph(e.target.value);
                  }}
                  disabled={loading || running}
                >
                  {savedJobs.map((g) => (
                    <option key={g.job_id} value={g.job_id}>
                      {shortTime(g.created_at)} · {describeTargets(g.targets ?? null, g.target_mode ?? null)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <p className="small muted graph-explaining">
              {pruning.target_mode === "chosen" ? "Explaining the chosen output tokens: " : "Explaining the most likely next tokens: "}
              {result.logit_targets.map((t, i) => (
                <span key={i} className="graph-target">
                  <code>{displayToken(t.token)}</code> {formatProb(t.prob)}
                </span>
              ))}
            </p>
            <p className="small graph-explaining">
              {scores ? (
                <>
                  Features explain <strong>{percent(scores.replacement)}</strong> of what drives these outputs. The other{" "}
                  {percent(1 - scores.replacement)} goes through error nodes: parts of the model no feature describes.
                  {!exploration && (
                    <span className="muted">
                      {" "}Replacement score {scores.replacement.toFixed(2)}, completeness score {scores.completeness.toFixed(2)}.
                    </span>
                  )}
                </>
              ) : (
                <span className="muted">How much of the model this graph explains was not measured. Build it again to see.</span>
              )}{" "}
              <Help term="graphScores" />
            </p>
          </div>
          {job && <Notes compact target="graph" targetId={job.job_id} />}
          <details className="graph-build">
            <summary className="small">Build another graph for other output tokens</summary>
            {picker}
            {buildButtons("Build graph")}
          </details>

          <MoreOptions summary="More options: edge threshold, layers, error nodes, export" openInitially={view.layers !== null || !view.showErrors}>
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
            {(large || webgl) && canWebgl && (
              <label className="check" title="Draw with the graphics card. Faster for big graphs; experimental in Cytoscape.">
                <input type="checkbox" checked={webgl} onChange={(e) => setWebgl(e.target.checked)} /> Fast drawing (WebGL){large && webglChoice === null ? " (on for big graphs)" : ""}
              </label>
            )}
          </div>
          {exploration && (
            <div className="row graph-actions">
              <button type="button" className="btn btn-small" onClick={exportJson}>
                Export JSON
              </button>
            </div>
          )}
          </MoreOptions>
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
            {!exploration && (
              <button type="button" className="btn btn-small" onClick={exportJson}>
                Export JSON
              </button>
            )}
            <span className="muted small graph-count">
              Showing {visible.nodes.size.toLocaleString()} of {graph.nodes.length.toLocaleString()} nodes, {visible.edges.size.toLocaleString()} of{" "}
              {graph.edges.length.toLocaleString()} edges
              {extra.edges.length > 0 && ` (${extra.edges.length.toLocaleString()} loaded from the full graph)`}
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
                    <strong>{nodeName(hovered, graph.input_tokens)}</strong>
                    {describe(hovered) ? ` · ${describe(hovered)}` : ""}
                    {hovered.position != null && ` · token ${hovered.position} ${JSON.stringify(graph.input_tokens[hovered.position] ?? "")}`}
                    {hovered.activation != null && ` · activation ${formatActivation(hovered.activation)}`}
                    {extraIds.has(hovered.id) && " · loaded from the full graph"}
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
                {extra.edges.length > 0 && <span>dashed: loaded from the full graph</span>}
                {exploration && labels.size > 0 && (
                  <span>
                    names on nodes: <LabelMark />
                  </span>
                )}
              </div>
              <p className="small muted">
                The worker kept {num("n_feature_nodes_kept")} of {num("n_feature_nodes_after_prune")} features left after pruning (from{" "}
                {result.n_active_features.toLocaleString()} active), and the {num("n_edges_kept")} strongest of {num("n_edges_after_prune")} edges
                between them.{" "}
                {hasReserve
                  ? `${num("n_reserve_edges")} more connections were saved; expand a node to load them.`
                  : "This graph was built before hidden connections were saved; rebuild it to load connections beyond these."}
              </p>
            </div>

            <aside className="feature-details">
              {!selectedNode && !selectedEdge && !exploration && (
                <div className="feature-details-empty small muted">
                  Click a node to see what it is, its strongest inputs and outputs, and to expand, isolate or hide it. Click an edge to see its weight.
                </div>
              )}
              {!selectedNode && !selectedEdge && exploration && (
                <div className="graph-explain small">
                  <h4>How to read this graph</h4>
                  <ul>
                    <li>Your prompt's tokens are at the bottom; the predictions it explains (green) are at the top.</li>
                    <li>Orange dots are features: patterns the model uses. Their names are Claude's guesses from example texts.</li>
                    <li>Arrows go from cause to effect. Blue pushes the next one up, red pushes it down; thicker is stronger.</li>
                    <li>
                      Only the strongest connections are drawn (at least {percent(view.minWeight)} of the strongest), so the main path stands
                      out. Lower the threshold in "More options" to see more.
                    </li>
                    <li>The weights are estimates, not proof. Click a feature, then use Intervene to test it for real.</li>
                  </ul>
                </div>
              )}
              {selectedNode && (
                <NodeDetails
                  experimentId={experimentId}
                  prompt={prompt}
                  node={selectedNode}
                  result={graph}
                  visible={visible}
                  maxW={maxW}
                  description={describe(selectedNode)}
                  label={selectedNode.layer != null && selectedNode.feature != null ? (labels.get(featureKey(selectedNode.layer, selectedNode.feature)) ?? null) : null}
                  maxActivation={maxFeatureAct}
                  transcoderSetId={transcoderSetId}
                  nodesById={nodesById}
                  pathStart={pathStart}
                  hasReserve={hasReserve}
                  moreIn={more.get(`in:${selectedNode.id}`) ?? null}
                  moreOut={more.get(`out:${selectedNode.id}`) ?? null}
                  extraIds={extraIds}
                  onSelect={(id) => setSelection({ type: "node", id })}
                  onExpand={(dir) => patch({ revealed: new Set([...view.revealed, ...expandEdges(graph.edges, selectedNode.id, dir)]) })}
                  onLoadMore={(dir) => void loadMore(selectedNode.id, dir)}
                  onIsolate={() => patch({ focus: neighbourhood(graph.edges, selectedNode.id), hidden: new Set() })}
                  onHide={() => {
                    patch({ hidden: new Set([...view.hidden, selectedNode.id]) });
                    setSelection(null);
                  }}
                  onPath={() => choosePathEnd(selectedNode.id)}
                  onOpenFeature={onOpenFeature}
                  onLabel={(layer, feature, l) => setLabels((m) => withLabel(m, featureKey(layer, feature), l))}
                />
              )}
              {selectedEdge && (
                <div>
                  <h4>Connection</h4>
                  <p className="small">
                    <button type="button" className="link-btn" onClick={() => setSelection({ type: "node", id: selectedEdge.source })}>
                      {nodeName(nodesById.get(selectedEdge.source)!, graph.input_tokens)}
                    </button>{" "}
                    →{" "}
                    <button type="button" className="link-btn" onClick={() => setSelection({ type: "node", id: selectedEdge.target })}>
                      {nodeName(nodesById.get(selectedEdge.target)!, graph.input_tokens)}
                    </button>
                  </p>
                  <p className="small">
                    Weight <strong>{formatWeight(selectedEdge.weight)}</strong> ({percent(Math.abs(selectedEdge.weight) / (maxW || 1))} of the strongest
                    edge). {selectedEdge.weight >= 0 ? "Pushes the target up." : "Pushes the target down."}
                  </p>
                  {extraIds.has(edgeKey(selectedEdge)) && <p className="small muted">Loaded from the full graph: pruning or the display limit had left it out.</p>}
                  <p className="small muted">
                    Estimated direct attribution from the transcoder replacement model, not a tested causal effect.{" "}
                    <CategoryTag category="estimated" compact />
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

/** Choose what the graph explains: the most likely next tokens, or specific output tokens. */
function TargetPicker(props: {
  mode: "auto" | "chosen";
  onMode: (m: "auto" | "chosen") => void;
  topK: TokenProb[] | null;
  chosen: TargetChoice[];
  onChosen: (c: TargetChoice[]) => void;
  disabled: boolean;
}) {
  const { mode, topK, chosen, onChosen, disabled } = props;
  const [typed, setTyped] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const isPicked = (t: TokenProb) => chosen.some((c) => c.token_id === t.token_id);
  const toggle = (t: TokenProb) =>
    onChosen(isPicked(t) ? chosen.filter((c) => c.token_id !== t.token_id) : [...chosen, { token: t.token, token_id: t.token_id }]);
  const addTyped = () => {
    const p = typedTargetProblem(typed);
    setProblem(p);
    if (p) return;
    const known = topK?.find((t) => t.token === typed);
    if (known) {
      if (!isPicked(known)) onChosen([...chosen, { token: known.token, token_id: known.token_id }]);
    } else if (!chosen.some((c) => c.token_id == null && c.token === typed)) {
      onChosen([...chosen, { token: typed, token_id: null }]);
    }
    setTyped("");
  };
  const typedChoices = chosen.filter((c) => c.token_id == null || !topK?.some((t) => t.token_id === c.token_id));
  return (
    <fieldset className="graph-picker" disabled={disabled}>
      <legend className="small">What should the graph explain?</legend>
      <label className="check">
        <input type="radio" name="graph-target-mode" checked={mode === "auto"} onChange={() => props.onMode("auto")} /> The most likely next tokens
        (automatic)
      </label>
      <label className="check">
        <input type="radio" name="graph-target-mode" checked={mode === "chosen"} onChange={() => props.onMode("chosen")} /> Specific output tokens
      </label>
      {mode === "chosen" && (
        <div className="graph-picker-body">
          {topK && topK.length > 0 ? (
            <div className="graph-picker-options small">
              <span className="muted">The model's top predictions:</span>
              {topK.map((t) => (
                <label key={t.token_id} className="check graph-chip">
                  <input type="checkbox" checked={isPicked(t)} onChange={() => toggle(t)} />
                  <code>{displayToken(t.token)}</code> <span className="muted">{formatProb(t.prob)}</span>
                </label>
              ))}
            </div>
          ) : (
            <p className="small muted">The model's top predictions are not available for this experiment; type a token instead.</p>
          )}
          <div className="row graph-picker-typed">
            <label className="field narrow">
              <span>Or type an output token</span>
              <input
                type="text"
                value={typed}
                placeholder="e.g. ␣Austin"
                onChange={(e) => {
                  setTyped(e.target.value);
                  setProblem(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    addTyped();
                  }
                }}
              />
            </label>
            <button type="button" className="btn btn-small" onClick={addTyped}>
              Add
            </button>
          </div>
          <p className="small muted">
            Type exactly one token, usually with its leading space (" Austin", not "Austin"). The worker checks it against the model's tokenizer.
          </p>
          {problem && <p className="small graph-hint">{problem}</p>}
          {typedChoices.length > 0 && (
            <div className="graph-picker-options small">
              <span className="muted">Typed:</span>
              {typedChoices.map((c) => (
                <span key={`${c.token_id}:${c.token}`} className="graph-chip">
                  <code>{displayToken(c.token)}</code>{" "}
                  <button type="button" className="link-btn" aria-label={`Remove ${c.token}`} onClick={() => onChosen(chosen.filter((x) => x !== c))}>
                    remove
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </fieldset>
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
  label: FeatureLabel | null;
  maxActivation: number;
  transcoderSetId: string | null;
  nodesById: Map<string, GraphNode>;
  pathStart: string | null;
  hasReserve: boolean;
  moreIn: MoreState | null;
  moreOut: MoreState | null;
  extraIds: ReadonlySet<string>;
  onSelect: (id: string) => void;
  onExpand: (direction: "up" | "down") => void;
  onLoadMore: (direction: "in" | "out") => void;
  onIsolate: () => void;
  onHide: () => void;
  onPath: () => void;
  onOpenFeature?: (layer: number, feature: number) => void;
  onLabel: (layer: number, feature: number, label: FeatureLabel | null) => void;
  experimentId: string;
  prompt: string;
}) {
  const { node, result, visible, maxW, nodesById } = props;
  const { incoming, outgoing } = nodeEdges(result.edges, node.id);
  const tokens = result.input_tokens;
  const hiddenIn = incoming.filter((e) => !visible.edges.has(edgeKey(e))).length;
  const hiddenOut = outgoing.filter((e) => !visible.edges.has(edgeKey(e))).length;
  const isFeature = node.kind === "feature" && node.layer != null && node.feature != null;
  const exploration = useMode().mode === "exploration";

  const pathButtons = (
    <>
      <button type="button" className="btn btn-small" onClick={props.onPath}>
        {props.pathStart && props.pathStart !== node.id ? "Path to here" : "Start path here"}
      </button>
      {node.kind !== "token" && node.kind !== "logit" && (
        <button type="button" className="btn btn-small" onClick={props.onHide}>
          Hide
        </button>
      )}
    </>
  );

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
      {exploration && props.description ? (
        <h4>
          {props.description} <span className="mono muted feature-id">{nodeName(node, tokens)}</span>
        </h4>
      ) : (
        <h4>{nodeName(node, tokens)}</h4>
      )}
      {props.description && (
        <p className="small">
          {props.label?.source !== "human" && <CategoryTag category="generated" compact />} <LabelMark label={props.label} />
        </p>
      )}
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
            <dd>
              {formatActivation(node.activation)}{" "}
              {node.kind === "feature" && <StrengthWord value={node.activation} reference={props.maxActivation} basis="shown" />}
            </dd>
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
        {!exploration && pathButtons}
        {isFeature && props.onOpenFeature && (
          <button type="button" className="btn btn-small" onClick={() => props.onOpenFeature!(node.layer!, node.feature!)}>
            Open in Feature explorer
          </button>
        )}
      </div>
      <MoreOptions summary="More options: path finder, hide, load hidden connections">
        {exploration && <div className="graph-node-actions">{pathButtons}</div>}
        <MoreButtons node={node} hasReserve={props.hasReserve} moreIn={props.moreIn} moreOut={props.moreOut} onLoadMore={props.onLoadMore} />
      </MoreOptions>
      {props.extraIds.has(node.id) && <p className="small muted">Loaded from the full graph: pruning or the display limit had left it out.</p>}
      <h5>Strongest inputs</h5>
      {list(incoming, (e) => e.source)}
      <h5>Strongest outputs</h5>
      {list(outgoing, (e) => e.target)}
      {isFeature && (
        <>
          <h5>Intervene</h5>
          <p className="small muted">Test this connection for real: change the feature at its token and re-run the model.</p>
          <InterventionControls
            key={node.id}
            experimentId={props.experimentId}
            prompt={props.prompt}
            inputTokens={tokens}
            transcoderSetId={props.transcoderSetId}
            target={{ layer: node.layer!, feature: node.feature!, positions: node.position != null ? [node.position] : [], activation: node.activation ?? null }}
          />
        </>
      )}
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

/** "Load more" from the full graph: connections pruning or the display limits left out. */
function MoreButtons(props: {
  node: GraphNode;
  hasReserve: boolean;
  moreIn: MoreState | null;
  moreOut: MoreState | null;
  onLoadMore: (direction: "in" | "out") => void;
}) {
  const { node, hasReserve } = props;
  // Tokens and error nodes have no inputs in an attribution graph; outputs have no outgoing edges.
  const dirs: ("in" | "out")[] = node.kind === "token" || node.kind === "error" ? ["out"] : node.kind === "logit" ? ["in"] : ["in", "out"];
  return (
    <div className="graph-more">
      <div className="graph-node-actions">
        {dirs.map((dir) => {
          const st = dir === "in" ? props.moreIn : props.moreOut;
          const what = dir === "in" ? "inputs" : "outputs";
          const left = st?.total != null ? st.total - st.loaded : null;
          const text = st?.loading
            ? "Loading..."
            : left === 0
              ? st?.loaded
                ? `All ${st.loaded} hidden ${what} loaded`
                : `No hidden ${what}`
              : left != null
                ? `Load ${Math.min(MORE_PAGE, left)} more ${what} (${left} left)`
                : `Load hidden ${what} from the full graph`;
          return (
            <button
              key={dir}
              type="button"
              className="btn btn-small"
              disabled={!hasReserve || !!st?.loading || left === 0}
              onClick={() => props.onLoadMore(dir)}
              title={`Fetch this node's strongest ${what} that pruning or the display limit left out`}
            >
              {text}
            </button>
          );
        })}
      </div>
      {dirs.map((dir) => {
        const st = dir === "in" ? props.moreIn : props.moreOut;
        return st?.error ? (
          <p key={dir} className="small graph-hint">
            {st.error}
          </p>
        ) : null;
      })}
      {!hasReserve && (
        <p className="small muted">This graph was built before hidden connections were saved with it. Rebuild the graph to load more connections.</p>
      )}
    </div>
  );
}
