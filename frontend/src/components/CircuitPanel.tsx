import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError, api } from "../api";
import {
  BOX, DEFAULT_CIRCUIT_SIZE, MAX_CIRCUIT_SIZE, alternativeExclusions, circuitDiagram, circuitName, circuitStatus, circuitTestParams,
  compareCircuits, featuresById, formatTimes, highlightFor, pathwayHighlight, percent, sizeProblem, type ComparedFeature, type GraphHighlight,
} from "../circuits";
import { featureKey } from "../features";
import { displayToken, statusLabel } from "../logic";
import type { AttributeResult, CircuitList, CircuitResult, FeatureLabel, InterveneResult, JobInfo } from "../types";
import { CategoryTag, LabelMark } from "./CategoryTag";
import { CircuitTests } from "./CircuitTests";
import { ErrorBox } from "./ErrorBox";
import { Notes } from "./Notes";
import { Help } from "./Help";
import { InterventionComparison, rememberIntervention } from "./InterventionControls";
import { useLab } from "./labContext";
import { Collapsible } from "./ModeControls";

interface Props {
  experimentId: string;
  prompt: string;
  /** The attribution graph on screen: circuits are searched in this one. */
  graph: { job: JobInfo; result: AttributeResult } | null;
  transcoderSetId: string | null;
  onShowInGraph: (h: GraphHighlight) => void;
  onOpenFeature: (layer: number, feature: number) => void;
}

type Open = { id: string; result: CircuitResult };

/** Candidate circuits of an attribution graph (ADR-008): find, look inside, test, find alternatives, compare. */
export function CircuitPanel({ experimentId, prompt, graph, transcoderSetId, onShowInGraph, onOpenFeature }: Props) {
  const lab = useLab();
  const [targetId, setTargetId] = useState<number | null>(null);
  const [size, setSize] = useState(String(DEFAULT_CIRCUIT_SIZE));
  const [excludeBroad, setExcludeBroad] = useState(false);
  const [saved, setSaved] = useState<CircuitList | null>(null);
  const [version, setVersion] = useState(0);
  const [open, setOpen] = useState<Open | null>(null);
  const [test, setTest] = useState<{ jobId: string; circuitId: string; result: InterveneResult } | null>(null);
  const [busy, setBusy] = useState<"find" | "test" | "open" | null>(null);
  const [job, setJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [labels, setLabels] = useState<Map<string, FeatureLabel>>(new Map());
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  // Saved circuits; a finished intervention can change whether one counts as tested.
  const history = lab?.historyVersion ?? 0;
  useEffect(() => {
    const ctl = new AbortController();
    api.listCircuits(experimentId, false, ctl.signal).then(setSaved).catch((e) => {
      if (!ctl.signal.aborted) setError(e);
    });
    return () => ctl.abort();
  }, [experimentId, version, history]);

  useEffect(() => {
    if (!transcoderSetId) return;
    const ctl = new AbortController();
    api.getFeatureLabels(transcoderSetId, ctl.signal)
      .then((list) => setLabels(new Map(list.map((l) => [featureKey(l.layer, l.feature), l]))))
      .catch(() => undefined); // no descriptions yet: numbers are shown
    return () => ctl.abort();
  }, [transcoderSetId]);

  // Another graph may explain other tokens.
  const targets = graph?.result.logit_targets ?? [];
  const target = targets.find((t) => t.token_id === targetId) ?? [...targets].sort((a, b) => b.prob - a.prob)[0] ?? null;
  const badSize = sizeProblem(Number(size));

  async function run(kind: "find" | "test" | "open", work: (signal: AbortSignal) => Promise<void>) {
    const ctl = new AbortController();
    abort.current = ctl;
    setBusy(kind);
    setError(null);
    setJob(null);
    try {
      await work(ctl.signal);
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      if (abort.current === ctl) abort.current = null;
      setBusy(null);
      setJob(null);
    }
  }

  const find = (alternativeTo?: CircuitResult) =>
    run("find", async (signal) => {
      const from = alternativeTo
        ? { graph_job_id: alternativeTo.graph_job_id, target_token_id: alternativeTo.target.token_id, size: alternativeTo.size, exclude_broad: alternativeTo.exclude_broad, exclude: alternativeExclusions(alternativeTo) }
        : { graph_job_id: graph!.job.job_id, target_token_id: target?.token_id ?? null, size: Number(size), exclude_broad: excludeBroad };
      const found = await api.runCircuit(experimentId, { prompt, ...from }, { signal, onJob: setJob });
      setOpen({ id: found.job.job_id, result: found.result });
      setVersion((v) => v + 1);
    });

  const openSaved = (id: string) =>
    run("open", async (signal) => setOpen({ id, result: await api.getCircuit(id, signal) }));

  const testCircuit = (c: Open) =>
    run("test", async (signal) => {
      const out = await api.runIntervene(experimentId, circuitTestParams(prompt, c.id, c.result), { signal, onJob: setJob });
      rememberIntervention(out.job.job_id, out.result);
      setTest({ jobId: out.job.job_id, circuitId: c.id, result: out.result });
      lab?.notifyRun(out.job, out.result); // reloads the list above, with the new evidence level
    });

  const ranked = [...(saved?.circuits ?? [])].sort((a, b) => b.share_carried - a.share_carried);
  const summary = saved?.circuits.find((c) => c.job_id === open?.id) ?? null;

  return (
    <section className="card circuit" id="panel-circuit" aria-label="Circuits">
      <div className="card-head">
        <h3>Circuits <Help term="circuit" /></h3>
        <CategoryTag category="estimated" />
      </div>
      <p className="small muted">
        Finds a small set of features that carries much of the influence on one output token in the graph above. The result is a
        candidate, not proof of how the model works, and other sets can carry influence too.
      </p>
      {!graph ? (
        <p className="small muted">Build an attribution graph first.</p>
      ) : (
        <div className="row circuit-controls">
          <label className="field">
            <span>Output token</span>
            <select value={target?.token_id ?? ""} onChange={(e) => setTargetId(Number(e.target.value))} disabled={busy !== null}>
              {targets.map((t) => (
                <option key={t.token_id} value={t.token_id}>{displayToken(t.token)} ({percent(t.prob)})</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Features</span>
            <input type="number" min={1} max={MAX_CIRCUIT_SIZE} value={size} onChange={(e) => setSize(e.target.value)} disabled={busy !== null} />
          </label>
          <label className="iv-check small">
            <input type="checkbox" checked={excludeBroad} onChange={(e) => setExcludeBroad(e.target.checked)} disabled={busy !== null} />
            Leave out broad features <Help term="broadFeature" />
          </label>
          <button type="button" className="btn" onClick={() => void find()} disabled={busy !== null || badSize !== null}>
            {busy === "find" ? "Looking..." : "Find circuit"}
          </button>
        </div>
      )}
      {badSize && <p className="small note">{badSize}</p>}
      {busy !== null && job && <p className="small muted">{statusLabel(job)}</p>}
      {error !== null && <ErrorBox error={error} />}
      {saved && saved.circuits.length > 0 && (
        <label className="field circuit-saved">
          <span>Saved circuits of this prompt, largest share first</span>
          <select value={summary?.job_id ?? ""} onChange={(e) => e.target.value && void openSaved(e.target.value)} disabled={busy !== null}>
            <option value="">Choose a saved circuit...</option>
            {ranked.map((c) => <option key={c.job_id} value={c.job_id}>{circuitName(c)}</option>)}
          </select>
        </label>
      )}
      {open && (
        <CircuitView
          key={open.id}
          circuit={open.result}
          level={summary?.evidence_level ?? null}
          wellTested={summary?.well_tested?.id === "well_tested"}
          tests={(nodeText) => (
            <CircuitTests experimentId={experimentId} prompt={prompt} id={open.id} circuit={open.result} summary={summary} nodeText={nodeText} onSaved={() => setVersion((v) => v + 1)} />
          )}
          labels={labels}
          onShowInGraph={onShowInGraph}
          onOpenFeature={onOpenFeature}
          actions={
            <div className="graph-node-actions">
              <button type="button" className="btn btn-small" onClick={() => void testCircuit(open)} disabled={busy !== null}>
                {busy === "test" ? "Testing..." : "Test this circuit"}
              </button>
              <Help term="circuitTest" />
              <button type="button" className="btn btn-secondary btn-small" onClick={() => void find(open.result)} disabled={busy !== null}>
                Find an alternative
              </button>
              <button type="button" className="btn btn-secondary btn-small" onClick={() => onShowInGraph(highlightFor(open.result))}>
                Show in graph
              </button>
            </div>
          }
        />
      )}
      {open && test?.circuitId === open.id && (
        <div className="circuit-test">
          <h4>Test: all {open.result.features.length} features switched off <CategoryTag category="observed" compact /></h4>
          <ControlQualityNote result={test.result} />
          <InterventionComparison result={test.result} jobId={test.jobId} />
        </div>
      )}
      {open && <Notes compact target="circuit" targetId={open.id} />}
      {open && <CompareCircuits experimentId={experimentId} open={open} version={version} labels={labels} onOpenFeature={onOpenFeature} />}
    </section>
  );
}

function ControlQualityNote({ result }: { result: InterveneResult }) {
  const q = result.control_quality;
  if (!q) return null;
  return (
    <p className="small muted">
      The random sets it is compared with: {percent(q.within_half)} of their features fire within 50% as strongly as the one they
      stand in for, {percent(q.same_layer)} are in the same layer, and a typical set adds up to {percent(q.total_activation)} of the
      circuit's total activation.
    </p>
  );
}

function featureText(labels: Map<string, FeatureLabel>, layer: number, feature: number): string {
  return labels.get(featureKey(layer, feature))?.label ?? `L${layer}:${feature}`;
}

interface ViewProps {
  circuit: CircuitResult;
  level: number | null;
  wellTested: boolean;
  tests: (nodeText: (id: string) => string) => ReactNode;
  labels: Map<string, FeatureLabel>;
  onShowInGraph: (h: GraphHighlight) => void;
  onOpenFeature: (layer: number, feature: number) => void;
  actions: ReactNode;
}

function CircuitView({ circuit: c, level, wellTested, tests, labels, onShowInGraph, onOpenFeature, actions }: ViewProps) {
  const byId = useMemo(() => featuresById(c), [c]);
  const status = circuitStatus(level, wellTested);
  const word = (p: number) => displayToken(c.input_tokens[p] ?? `token ${p}`);
  const target = displayToken(c.target.token);
  const nodeText = (id: string): string => {
    const f = id.match(/^f:L(\d+):P(\d+):(\d+)$/);
    if (f) return featureText(labels, Number(f[1]), Number(f[3]));
    return id.startsWith("t:P") ? word(Number(id.slice(3))) : target;
  };
  const effect = (up: boolean) => <span className={up ? "w-pos" : "w-neg"}>{up ? "raises" : "lowers"} {target}</span>;
  return (
    <div className="circuit-view">
      <p>
        <span className={`badge ${status.tested ? "badge-ev-2" : "badge-ev-1"}`}>{status.text}</span>{" "}
        for {target}{c.excluded.length > 0 && ", an alternative that uses no feature of the circuit it was started from"}
      </p>
      <dl className="graph-kv small">
        <dt>Carries <Help term="circuitShare" /></dt>
        <dd>
          <strong>{percent(c.share_carried)}</strong> of the influence features can explain, including{" "}
          {percent(c.share_direct)} that goes straight from the words to the output through no feature.
        </dd>
        <dt>Features cannot explain</dt>
        <dd>{percent(c.share_unexplained)} of everything that drives the output</dd>
        <dt>Replacement score <Help term="graphScores" /></dt>
        <dd>{percent(c.replacement_score)} for the whole graph</dd>
        <dt>Broad features <Help term="broadFeature" /></dt>
        <dd>{c.exclude_broad ? "left out" : c.n_broad == null ? "not known" : `${c.n_broad} of ${c.features.length}`}</dd>
      </dl>
      {actions}
      {tests(nodeText)}
      <Diagram circuit={c} nodeText={nodeText} onPick={(members) => onShowInGraph(highlightFor(c, members))} />
      <h4>Features</h4>
      <p className="small muted">
        The percentage is the share of the explained influence that passes through a feature or box. Paths pass through several, so
        these do not add up.
      </p>
      <ul className="circuit-groups small">
        {c.groups.map((g) => {
          const row = (id: string) => {
            const f = byId.get(id)!;
            const label = labels.get(featureKey(f.layer, f.feature));
            return (
              <>
                <button type="button" className="link-btn" onClick={() => onOpenFeature(f.layer, f.feature)}>{featureText(labels, f.layer, f.feature)}</button>
                {label && <> <span className="mono muted">L{f.layer}:{f.feature}</span> <LabelMark label={label} /></>}
                {" "}on <span className="mono">{word(f.position)}</span>: {percent(f.importance)}, {effect(f.net >= 0)}
                {f.times_typical != null && <span className="muted">, {formatTimes(f.times_typical)} the influence of a typical feature here</span>}
                {f.broad && <> <span className="badge" title="Fires on over 1% of all text">broad</span></>}{" "}
                <button type="button" className="link-btn" onClick={() => onShowInGraph(highlightFor(c, [id]))}>show in graph</button>
              </>
            );
          };
          if (g.members.length === 1) return <li key={g.members[0]}>{row(g.members[0]!)}</li>;
          return (
            <li key={g.members[0]}>
              <details>
                <summary>{g.members.length} features with similar connections on <span className="mono">{word(g.position)}</span>: {percent(g.importance)} together</summary>
                <ul>{g.members.map((m) => <li key={m}>{row(m)}</li>)}</ul>
              </details>
            </li>
          );
        })}
      </ul>
      <Collapsible summary={`Strongest pathways (${c.pathways.length})`}>
        <h4>Strongest pathways</h4>
        <table className="iv-table small">
          <thead><tr><th>Path</th><th>Share</th><th>Effect</th><th>Through</th></tr></thead>
          <tbody>
            {c.pathways.map((p) => (
              <tr key={p.nodes.join(">")}>
                <td><button type="button" className="link-btn circuit-path" onClick={() => onShowInGraph(pathwayHighlight(c, p))}>{p.nodes.map(nodeText).join(" → ")}</button></td>
                <td className="mono">{percent(p.share)}</td>
                <td>{effect(p.sign > 0)}</td>
                <td>{p.n_features === 0 ? "no feature (direct)" : `${p.n_features === 1 ? "one feature (shortcut)" : `${p.n_features} features`}, ${p.in_circuit ? "in this circuit" : "not all in this circuit"}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Collapsible>
    </div>
  );
}

function Diagram({ circuit, nodeText, onPick }: { circuit: CircuitResult; nodeText: (id: string) => string; onPick: (members: string[]) => void }) {
  const d = useMemo(() => circuitDiagram(circuit), [circuit]);
  const at = new Map(d.boxes.map((b) => [b.id, b]));
  const max = Math.max(1e-9, ...d.lines.map((l) => Math.abs(l.weight)));
  const clip = (s: string) => (s.length > 20 ? `${s.slice(0, 19)}…` : s);
  return (
    <>
      <div className="circuit-diagram" ref={(el) => { if (el && !el.dataset.placed) { el.scrollLeft = el.scrollWidth; el.dataset.placed = "1"; } }}>
        <svg width={d.width + 4} height={d.height + 4} viewBox={`-2 -2 ${d.width + 4} ${d.height + 4}`} role="group" aria-label="Diagram of the circuit, words at the bottom, the output at the top">
          {d.lines.map((l) => {
            const a = at.get(l.source);
            const b = at.get(l.target);
            if (!a || !b) return null;
            const [x1, y1, x2, y2] = [a.x + BOX.width / 2, a.y, b.x + BOX.width / 2, b.y + BOX.height];
            const mid = (y1 + y2) / 2;
            return (
              <path key={`${l.source}>${l.target}`} d={`M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`}
                className={l.weight < 0 ? "circuit-line neg" : "circuit-line"} strokeWidth={1 + (4 * Math.abs(l.weight)) / max}>
                <title>{l.weight < 0 ? "lowers" : "raises"}, weight {l.weight.toFixed(3)} (estimate)</title>
              </path>
            );
          })}
          {d.boxes.map((b) => {
            const members = b.group?.members;
            const text = !members ? nodeText(b.id) : members.length === 1 ? nodeText(members[0]!) : `${members.length} similar features`;
            const pick = () => members && onPick(members);
            return (
              <g key={b.id} className={`circuit-box ${b.kind}`} transform={`translate(${b.x},${b.y})`} onClick={pick}
                {...(members ? { role: "button", tabIndex: 0, onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter") pick(); } } : {})}>
                <title>{members ? `${members.map(nodeText).join(", ")}. Click to show in the attribution graph.` : text}</title>
                <rect width={BOX.width} height={BOX.height} rx={6} />
                <text x={BOX.width / 2} y={members ? 14 : 21}>{clip(text)}</text>
                {members && <text x={BOX.width / 2} y={27} className="sub">{percent(b.group!.importance)}</text>}
              </g>
            );
          })}
        </svg>
      </div>
      <p className="small muted">
        Blue connections raise, red ones lower. {d.nLines > d.lines.length ? `The ${d.lines.length} strongest of ${d.nLines} connections are drawn. ` : ""}
        Click a box to see it in the attribution graph.
      </p>
    </>
  );
}

/** This circuit next to another one (any prompt, output or alternative), and features repeated across prompts. */
function CompareCircuits({ experimentId, open, version, labels, onOpenFeature }: {
  experimentId: string; open: Open; version: number; labels: Map<string, FeatureLabel>; onOpenFeature: (layer: number, feature: number) => void;
}) {
  const [all, setAll] = useState<CircuitList | null>(null);
  const [other, setOther] = useState<Open | null>(null);
  const [error, setError] = useState<unknown>(null);
  const ctl = useRef<AbortController | null>(null);
  useEffect(() => {
    const c = new AbortController();
    api.listCircuits(experimentId, true, c.signal).then(setAll).catch((e) => {
      if (!c.signal.aborted) setError(e);
    });
    return () => c.abort();
  }, [experimentId, version]);
  useEffect(() => () => ctl.current?.abort(), []);

  function choose(id: string) {
    ctl.current?.abort();
    const c = new AbortController();
    ctl.current = c;
    setError(null);
    if (!id) return setOther(null);
    api.getCircuit(id, c.signal).then((result) => setOther({ id, result })).catch((e) => {
      if (!c.signal.aborted) setError(e);
    });
  }

  const others = (all?.circuits ?? []).filter((c) => c.job_id !== open.id);
  const diff = other && other.id !== open.id ? compareCircuits(open.result, other.result) : null;
  const name = (layer: number, feature: number) => (
    <button type="button" className="link-btn" onClick={() => onOpenFeature(layer, feature)}>{featureText(labels, layer, feature)}</button>
  );
  const list = (title: string, rows: ComparedFeature[]) => (
    <div>
      <strong>{title} ({rows.length})</strong>
      <ul>
        {rows.map((r) => (
          <li key={featureKey(r.layer, r.feature)}>
            Layer {r.layer}: {name(r.layer, r.feature)} {[r.a, r.b].filter((x) => x !== null).map(percent).join(" / ")}
          </li>
        ))}
      </ul>
    </div>
  );
  return (
    <Collapsible summary="Compare with other circuits">
      <h4>Compare with other circuits</h4>
      {error !== null && <ErrorBox error={error} />}
      {others.length === 0 ? (
        <p className="small muted">No other circuit is saved yet. Find one for another output token or prompt, or find an alternative.</p>
      ) : (
        <label className="field circuit-saved">
          <span>Other circuit (same model and feature set)</span>
          <select value={other?.id ?? ""} onChange={(e) => choose(e.target.value)}>
            <option value="">Choose a circuit...</option>
            {others.map((c) => <option key={c.job_id} value={c.job_id}>{circuitName(c, true)}</option>)}
          </select>
        </label>
      )}
      {diff && <div className="circuit-compare small">{list("In both", diff.both)}{list("Only in this one", diff.onlyA)}{list("Only in the other", diff.onlyB)}</div>}
      {all && all.patterns.length > 0 && (
        <>
          <h4>Repeated in circuits of different prompts</h4>
          <p className="small muted">
            The same feature in the circuits of at least 2 of {all.n_prompts} prompts. Broad features repeat easily, so they say less.
          </p>
          <ul className="small">
            {all.patterns.slice(0, 20).map((p) => (
              <li key={featureKey(p.layer, p.feature)}>
                Layer {p.layer}: {name(p.layer, p.feature)}{p.broad && <> <span className="badge">broad</span></>} in {p.n_prompts} prompts:{" "}
                {p.uses.map((u) => `${displayToken(u.target)} (on ${[...new Set(u.words)].map((w) => displayToken(w ?? "?")).join(", ")})`).join("; ")}
              </li>
            ))}
          </ul>
          {all.patterns.length > 20 && <p className="small muted">The first 20 of {all.patterns.length} are listed.</p>}
        </>
      )}
    </Collapsible>
  );
}
