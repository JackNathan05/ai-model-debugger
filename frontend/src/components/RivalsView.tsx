import { useState } from "react";
import { EXPECT_WORDS, KIND_WORDS, RESULT_WORDS, asChosen, chosenProblem } from "../rivals";
import type { Explanation, InvestigationDetail, Rivals, RivalCandidate } from "../types";

/** Which explanations compete (ADR-019). Chosen before any test, from what the app can test on this prompt. */
export function ExplanationChoice({ d, busy, choose }: { d: InvestigationDetail; busy: boolean; choose: (e: Explanation[]) => Promise<void> }) {
  const w = d.waiting!;
  const offered: RivalCandidate[] = w.candidates ?? [];
  const [picked, setPicked] = useState<string[]>(() => offered.filter((c) => c.proposed).map((c) => c.explanation.id));
  const block = chosenProblem(picked.length, w.max ?? 3);
  return (
    <section className="card form">
      <h3>Which explanations compete?</h3>
      <p className="small">Choose 2 or 3. Each claims that the answer depends on its own part and not on the parts the others name. "None of these" is always possible.
        The app then locks what each expects, and runs only tests on which they disagree.</p>
      {w.note && <p className="note small">Claude suggests the marked ones: {w.note}</p>}
      <ul className="rival-choice">
        {offered.map(({ explanation: e, swaps }) => (
          <li key={e.id}>
            <label><input type="checkbox" checked={picked.includes(e.id)} disabled={busy}
              onChange={(x) => setPicked(x.target.checked ? [...picked, e.id] : picked.filter((i) => i !== e.id))} />{" "}
              <span className="badge">{KIND_WORDS[e.kind]}</span> {e.text}</label>
            {swaps.length > 0 && picked.includes(e.id) && <p className="small muted">Also reads: {swaps.map((s) => <span key={s} className="mono rival-swap">{s}</span>)}</p>}
          </li>
        ))}
      </ul>
      <div className="row">
        <button type="button" className="btn btn-primary" disabled={busy || block !== null} onClick={() => void choose(asChosen(offered, picked))}>Lock these {picked.length} and test</button>
        {block && <span className="block-reason small">{block}</span>}
      </div>
    </section>
  );
}

/** Every test with what each explanation expected and what came out. */
export function RivalsView({ r }: { r: Rivals }) {
  const rows = r.verdict.rows;
  const wrong = new Set(rows.flatMap((x) => x.wrong));
  const tests = [...r.tests].sort((a, b) => Number(wrong.has(b.id)) - Number(wrong.has(a.id)));
  return (
    <section className="card">
      <h3>Explanations</h3>
      <ul className="small">
        {r.explanations.map((e) => {
          const x = rows.find((i) => i.id === e.id)!;
          return <li key={e.id}><strong>{e.id}</strong> {e.text}. <span className="muted">{x.wrong.length} wrong, {x.right.length} right{x.unclear.length > 0 && `, ${x.unclear.length} without a clear result`}</span>
            {r.verdict.favoured === e.id && <> <span className="badge badge-ev-2">Favoured</span></>}</li>;
        })}
      </ul>
      <div className="table-scroll"><table className="iv-table small">
        <thead><tr><th>Test</th>{r.explanations.map((e) => <th key={e.id} title={e.text}>{e.id} expects</th>)}<th>Result</th><th>Measured</th></tr></thead>
        <tbody>
          {tests.map((t) => (
            <tr key={t.id}>
              <td>{t.id}: {t.text}</td>
              {r.explanations.map((e) => {
                const want = t.expects[e.id] ?? null, said = t.result?.answer ?? null;
                const bad = want !== null && said !== null && want !== said;
                return <td key={e.id} className={bad ? "rival-wrong" : undefined}>{EXPECT_WORDS(want)}{bad && " (wrong)"}</td>;
              })}
              <td><strong>{t.result ? RESULT_WORDS(t.result.answer) : "not run yet"}</strong></td>
              <td>{t.result?.measured}{!t.as_noted && " (noted differently during the run)"}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      <p className="small muted">What each expects was locked before the first of these tests. "-": it says nothing about this test. Wrong predictions come first.</p>
      {r.elsewhere && (
        <>
          <h4>On other prompts</h4>
          <ul className="small">{r.elsewhere.map((x) => <li key={x.prompt}>{x.holds ? "Holds" : "Does not hold"}: <span className="mono">{x.prompt}</span> ({x.measured})</li>)}</ul>
        </>
      )}
    </section>
  );
}
