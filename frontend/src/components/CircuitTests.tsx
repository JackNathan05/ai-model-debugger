import { useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { alonePromptProblem, otherPrompts, routes } from "../circuits";
import { displayToken, statusLabel } from "../logic";
import type { AdvancedParams, CircuitFeature, CircuitResult, CircuitSummary, JobInfo, Reading } from "../types";
import { CategoryTag } from "./CategoryTag";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { Collapsible } from "./ModeControls";

interface Props {
  experimentId: string;
  prompt: string;
  id: string;
  circuit: CircuitResult;
  summary: CircuitSummary | null;
  nodeText: (id: string) => string;
  onSaved: () => void;
}

type Kind = AdvancedParams["kind"];

const site = (f: CircuitFeature) => ({ layer: f.layer, position: f.position, feature: f.feature });

/** The stronger tests of a circuit (ADR-016). The app's fixed wording comes from the server, the same as in reports. */
export function CircuitTests({ experimentId, prompt, id, circuit: c, summary, nodeText, onSaved }: Props) {
  const [busy, setBusy] = useState<Kind | null>(null);
  const [job, setJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [said, setSaid] = useState<Partial<Record<Kind, Reading>>>({});
  const [others, setOthers] = useState("");
  const [a, setA] = useState(0);
  const [b, setB] = useState(1);
  const [head, setHead] = useState(c.features[0]?.id ?? "");
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  const byId = new Map(c.features.map((f) => [f.id, f]));
  const members = (i: number) => (c.groups[i]?.members ?? []).flatMap((m) => { const f = byId.get(m); return f ? [site(f)] : []; });
  const groupText = (i: number) => {
    const g = c.groups[i]!;
    return g.members.length === 1 ? nodeText(g.members[0]!) : `${g.members.length} similar features (${nodeText(g.members[0]!)}, ...)`;
  };
  const list = otherPrompts(others);
  const badPrompts = alonePromptProblem(list, prompt);
  const all = { features: c.features.map(site), circuit_job_id: id };
  const enough = said.alone ?? summary?.enough ?? null;
  const well = said.elsewhere ?? summary?.well_tested ?? null;

  async function run(params: AdvancedParams) {
    const ctl = new AbortController();
    abort.current = ctl;
    setBusy(params.kind);
    setError(null);
    try {
      const reading = await api.runAdvanced(experimentId, params, { signal: ctl.signal, onJob: setJob });
      setSaid((s) => ({ ...s, [params.kind]: reading }));
      if (params.kind === "alone" || params.kind === "elsewhere") onSaved();
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      setBusy(null);
      setJob(null);
    }
  }

  const button = (kind: Kind, text: string, params: () => AdvancedParams, off = false) => (
    <button type="button" className="btn btn-small" disabled={busy !== null || off} onClick={() => void run(params())}>{busy === kind ? "Testing..." : text}</button>
  );
  const answer = (r: Reading | null | undefined) => r && <p role="status">{r.text}</p>;

  return (
    <Collapsible summary="Stronger tests">
      <h4>Stronger tests <CategoryTag category="observed" compact /></h4>
      <p className="small muted">These run in the real model. None of them can show that a circuit is complete.</p>
      {busy && job && <p className="small muted">{statusLabel(job)}</p>}
      {error !== null && <ErrorBox error={error} />}

      <h5>Is it enough alone? <Help term="enoughTest" /></h5>
      <p className="small muted">Probably not: in our check on Qwen3 0.6B none of 18 circuits was. It took 500 to 1,000 features to bring an answer back.</p>
      {button("alone", "Switch everything else off", () => ({ kind: "alone", prompt, ...all }))}
      {answer(enough)}

      <h5>Does it hold on other prompts? <Help term="wellTested" /></h5>
      <label className="field">
        <span>Other prompts of the same kind, one per line (5 are needed for "well tested")</span>
        <textarea rows={5} value={others} onChange={(e) => setOthers(e.target.value)} disabled={busy !== null} />
      </label>
      {list.length > 0 && badPrompts && <p className="small note">{badPrompts}</p>}
      {button("elsewhere", "Test on all prompts", () => ({ kind: "elsewhere", prompt, others: list, ...all }), badPrompts !== null)}
      {answer(well)}
      {well?.prompts && (
        <table className="iv-table small">
          <thead><tr><th>Prompt</th><th>Needed</th><th>Enough alone</th><th>Measured</th></tr></thead>
          <tbody>{well.prompts.map((p) => <tr key={p.prompt}><td>{p.prompt}</td><td>{p.needed ? "yes" : "no"}</td><td>{p.enough ? "yes" : "no"}</td><td>{p.text}</td></tr>)}</tbody>
        </table>
      )}

      {c.groups.length > 1 && (
        <>
          <h5>Do two parts work together? <Help term="interaction" /></h5>
          <div className="row">
            {([["A", a, setA], ["B", b, setB]] as const).map(([name, value, set]) => (
              <label className="field" key={name}>
                <span>{name}</span>
                <select value={value} onChange={(e) => set(Number(e.target.value))} disabled={busy !== null}>
                  {c.groups.map((g, i) => <option key={g.members[0]} value={i}>{groupText(i)}</option>)}
                </select>
              </label>
            ))}
            {button("interact", "Test A and B", () => ({ kind: "interact", prompt, a: members(a), b: members(b), target_token_id: c.target.token_id }), a === b)}
          </div>
          {answer(said.interact)}
        </>
      )}

      <h5>Which attention heads carry a feature to {displayToken(c.target.token)}? <Help term="headShares" /></h5>
      <div className="row">
        <label className="field">
          <span>Feature</span>
          <select value={head} onChange={(e) => setHead(e.target.value)} disabled={busy !== null}>
            {c.features.map((f) => <option key={f.id} value={f.id}>{nodeText(f.id)} on {displayToken(c.input_tokens[f.position] ?? "")}</option>)}
          </select>
        </label>
        {button("heads", "Find the heads", () => ({ kind: "heads", prompt, feature: site(byId.get(head)!), target_token_id: c.target.token_id }), !byId.has(head))}
      </div>
      {answer(said.heads)}
      {said.heads?.heads && (
        <>
          <table className="iv-table small">
            <thead><tr><th>Layer, head</th><th>Share of the connection (estimate)</th><th>Carries it to</th><th>Effect with this head kept normal (measured)</th></tr></thead>
            <tbody>
              {said.heads.heads.slice(0, 5).map((h) => (
                <tr key={`${h.layer}.${h.head}`}>
                  <td className="mono">{h.layer}, {h.head}</td>
                  <td className="mono">{h.amount.toFixed(3)} of {said.heads!.total!.toFixed(3)}</td>
                  <td className="mono">{displayToken(c.input_tokens[h.to_position] ?? "")}</td>
                  <td className="mono">{h.held == null ? "not tested" : `${(h.held * 100).toFixed(1)} points`}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">The shares are exact only while attention stays fixed. Why a head looks at a word is not explained.</p>
        </>
      )}
      <Routes circuit={c} nodeText={nodeText} />
    </Collapsible>
  );
}

/** The circuit opened in steps: separate routes, the groups on each, their features. */
function Routes({ circuit: c, nodeText }: { circuit: CircuitResult; nodeText: (id: string) => string }) {
  const found = routes(c);
  if (!found.length) return null;
  return (
    <>
      <h5>Separate routes <CategoryTag category="estimated" compact /></h5>
      <p className="small muted">
        Routes that share no feature, strongest first. Together they carry {(found.reduce((s, r) => s + r.share, 0) * 100).toFixed(1)}% of the explained influence.
        The rest goes other ways.
      </p>
      <ul className="small">
        {found.map((r) => (
          <li key={r.nodes.join(">")}>
            <details>
              <summary>{nodeText(r.nodes[0]!)} → {r.groups.length} {r.groups.length === 1 ? "step" : "steps"} → {nodeText(r.nodes[r.nodes.length - 1]!)}: {(r.share * 100).toFixed(1)}%</summary>
              <ul>{r.groups.map((g) => (
                <li key={g.join()}>{g.length === 1 ? nodeText(g[0]!) : <details><summary>{g.length} similar features</summary><ul>{g.map((m) => <li key={m}>{nodeText(m)}</li>)}</ul></details>}</li>
              ))}</ul>
            </details>
          </li>
        ))}
      </ul>
    </>
  );
}
