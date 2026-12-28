import { useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api";
import { formatActivation } from "../activations";
import { displayToken } from "../logic";
import { GROUP_TEXT, firesIn, groupRows, otherDescriptions, statusView } from "../descriptions";
import type { DescriptionCheck, DictionaryExample, DictionaryFeature, FeatureLabel, FiringsStatus, FiringsSummary, RelatedFeature, ReviewVerdict } from "../types";
import { ErrorBox } from "./ErrorBox";
import { FeatureNotes } from "./Notes";
import { Help } from "./Help";
import { CategoryTag, LabelMark } from "./CategoryTag";

/** Tokens of left/right context shown around the token a feature fired on. */
const BEFORE = 20;
const AFTER = 4;

/** Why a description of this feature deserves extra doubt (ADR-002, ADR-006). */
export const FLAG_TEXT = {
  broad: "This feature fires on more than 1% of all text, so it may mean several things. One description is unlikely to cover it.",
  rare: "This feature fired fewer than 5 times on the example texts, too few to support a reliable description.",
} as const;

/** A map of feature names with one changed, or removed when no usable description is left. */
export function withLabel(labels: Map<string, FeatureLabel>, key: string, label: FeatureLabel | null): Map<string, FeatureLabel> {
  const next = new Map(labels);
  if (label) next.set(key, label);
  else next.delete(key);
  return next;
}

type Busy = "collecting" | "describing" | "testing" | "saving";

/**
 * Descriptions, their tests, and example texts for one feature, from the feature dictionary built on a
 * public corpus (PRD 1.2, 2.1; ADR-007). Claude writes and tests descriptions only on request, and the
 * panel says so (PRD 10.6). A person can confirm, correct or reject any of them; nothing is overwritten.
 */
export function FeatureDictionary({
  setId,
  layer,
  feature,
  neuronpediaLink,
  onLabel,
}: {
  setId: string | null;
  layer: number;
  feature: number;
  neuronpediaLink: string | null;
  /** The feature's name changed; null when every description was rejected. */
  onLabel?: (layer: number, feature: number, label: FeatureLabel | null) => void;
}) {
  const [data, setData] = useState<DictionaryFeature | null>(null);
  const [missing, setMissing] = useState<ApiError | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState<Busy | null>(null);
  const [progress, setProgress] = useState<FiringsStatus | null>(null);
  const [actionError, setActionError] = useState<unknown>(null);
  /** Collecting failed while describing: offer to go on with the strongest texts only. */
  const [offerTop, setOfferTop] = useState(false);
  const [editing, setEditing] = useState<FeatureLabel | "new" | null>(null);
  const [related, setRelated] = useState<RelatedFeature[] | null>(null);
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setData(null);
    setMissing(null);
    setError(null);
    setActionError(null);
    setOfferTop(false);
    setBusy(null);
    setProgress(null);
    setEditing(null);
    setRelated(null);
    if (!setId) return;
    const c = new AbortController();
    ctl.current = c;
    setLoading(true);
    api
      .getDictionaryFeature(setId, layer, feature, c.signal)
      .then(setData)
      .catch((e) => {
        if (c.signal.aborted) return;
        if (e instanceof ApiError && e.code === "not_found") setMissing(e);
        else setError(e);
      })
      .finally(() => {
        if (!c.signal.aborted) setLoading(false);
      });
    return () => c.abort();
  }, [setId, layer, feature]);

  /** Run one action, then reload the feature. Results that arrive after another feature was opened are ignored. */
  async function act(kind: Busy, run: (set: string, signal: AbortSignal) => Promise<unknown>) {
    const c = ctl.current;
    if (!setId || !c) return;
    setBusy(kind);
    setActionError(null);
    setOfferTop(false);
    try {
      await run(setId, c.signal);
    } catch (e) {
      if (!c.signal.aborted) setActionError(e);
    }
    try {
      const d = await api.getDictionaryFeature(setId, layer, feature);
      onLabel?.(layer, feature, d.label);
      if (!c.signal.aborted) setData(d);
    } catch (e) {
      if (!c.signal.aborted) setActionError(e);
    }
    if (!c.signal.aborted) {
      setBusy(null);
      setProgress(null);
    }
  }

  async function collect(set: string, signal: AbortSignal) {
    if (data?.firings) return;
    setBusy("collecting");
    await api.collectFirings(set, layer, feature, { signal, onUpdate: setProgress });
  }

  const describe = (topOnly: boolean) =>
    act("describing", async (set, signal) => {
      if (!topOnly) {
        try {
          await collect(set, signal);
        } catch (e) {
          setOfferTop(!signal.aborted);
          throw e;
        }
        setBusy("describing");
      }
      await api.labelFeature(set, layer, feature);
    });

  const test = (label: FeatureLabel) =>
    act("testing", async (set, signal) => {
      await collect(set, signal);
      setBusy("testing");
      await api.testDescription(set, layer, feature, label.id!);
    });

  const review = (label: FeatureLabel, verdict: ReviewVerdict) =>
    act("saving", (set) => api.reviewDescription(set, layer, feature, label.id!, verdict));

  const save = (text: string, explanation: string) =>
    act("saving", async (set) => {
      await api.writeDescription(set, layer, feature, {
        label: text, explanation, corrects: editing && editing !== "new" ? editing.id : null,
      });
      setEditing(null);
    });

  function loadRelated(open: boolean) {
    const c = ctl.current;
    if (!open || related || !setId || !c) return;
    api
      .getRelatedFeatures(setId, layer, feature, c.signal)
      .then(setRelated)
      .catch((e) => {
        if (!c.signal.aborted) setActionError(e);
      });
  }

  const label = data?.label ?? null;
  const others = otherDescriptions(data?.descriptions, label);
  const card = (d: FeatureLabel) => (
    <DescriptionCard key={d.id} label={d} busy={busy !== null} onTest={() => void test(d)} onReview={(v) => void review(d, v)} onCorrect={() => setEditing(d)} />
  );
  return (
    <>
      <h5>
        Description <Help term="featureDescription" />
      </h5>
      {loading && <p className="small muted">Loading…</p>}
      {data?.flags?.map((f) => (
        <p key={f} className="note small" role="note">
          {FLAG_TEXT[f]}
        </p>
      ))}
      {label && card(label)}
      {data && !label && <p className="small muted">{others.length > 0 ? "Every description of this feature was rejected." : "Not described yet."}</p>}
      {editing && (
        <DescriptionForm key={`form-${editing === "new" ? "new" : editing.id}`} from={editing === "new" ? null : editing} busy={busy !== null} onSave={(t, e) => void save(t, e)} onCancel={() => setEditing(null)} />
      )}
      {busy && <p className="small" role="status">{busyText(busy, progress)}</p>}
      {actionError !== null && <ErrorBox error={actionError} onDismiss={() => setActionError(null)} />}
      {offerTop && (
        <p className="small">
          <button type="button" className="btn btn-small" onClick={() => void describe(true)}>
            Describe from the 10 strongest texts only
          </button>{" "}
          <span className="muted">Less evidence, but it needs no GPU.</span>
        </p>
      )}
      {data && (
        <p className="small">
          <button type="button" className="btn btn-small" onClick={() => void describe(false)} disabled={busy !== null}>
            {label || others.length > 0 ? "Describe again" : "Describe with Claude"}
          </button>{" "}
          <button type="button" className="btn btn-small" onClick={() => setEditing("new")} disabled={busy !== null}>
            Write my own
          </button>
          <br />
          <span className="muted">
            Describing and testing send public corpus text to Anthropic.
            {!data.firings && " The first time, the GPU finds every place this feature fires, which takes about a minute."}
          </span>
        </p>
      )}
      {others.length > 0 && (
        <details className="dict-more" open={others.some((d) => d.review?.verdict !== "rejected")}>
          <summary className="small">Other descriptions ({others.length})</summary>
          <p className="small muted">They may disagree with the one above. Compare their tests; none is removed or merged.</p>
          {others.map(card)}
        </details>
      )}
      {neuronpediaLink && (
        <p className="small">
          <a href={neuronpediaLink} target="_blank" rel="noreferrer">
            Open on Neuronpedia
          </a>{" "}
          for its public dashboard.
        </p>
      )}

      <FeatureNotes setId={setId} layer={layer} feature={feature} />

      <h5>Example texts</h5>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {missing && (
        <p className="small muted">
          {missing.message}
          {missing.hint && <> {missing.hint}</>}
        </p>
      )}
      {!setId && <p className="small muted">Unknown transcoder set, so there are no example texts.</p>}
      {data && (
        <>
          <p className="small muted">
            Strongest contexts in the dictionary corpus. Fires on {formatFrequency(data.frequency)} of corpus tokens; strongest
            activation {formatActivation(data.max_activation)}. The highlighted token is where it fired.
          </p>
          <Examples items={data.examples} />
          {data.firings && <Firings firings={data.firings} />}
          <details className="dict-more" onToggle={(e) => loadRelated(e.currentTarget.open)}>
            <summary className="small">Related features</summary>
            {related === null ? (
              <p className="small muted">Loading…</p>
            ) : related.length === 0 ? (
              <p className="small muted">No other feature shares at least 2 of its strongest examples.</p>
            ) : (
              <>
                <p className="small muted">They fire strongest on some of the same tokens. That is an overlap, not a causal link.</p>
                <ul className="dict-examples small">
                  {related.map((r) => (
                    <li key={`${r.layer}:${r.feature}`}>
                      <span className="mono">L{r.layer}:{r.feature}</span> {r.label?.label ?? <span className="muted">not described yet</span>}{" "}
                      <span className="muted">(shares {r.shared_examples} of {r.of})</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </details>
        </>
      )}
    </>
  );
}

function busyText(busy: Busy, progress: FiringsStatus | null): string {
  if (busy === "describing") return "Claude is writing a description…";
  if (busy === "testing") return "Claude is predicting where it fires, from the description alone…";
  if (busy === "saving") return "Saving…";
  if (progress?.status === "queued") return "Waiting for the GPU to finish another job…";
  const pct = progress?.progress ? ` (${Math.round(progress.progress * 100)}%)` : "";
  return `Finding every place this feature fires${pct}…`;
}

function DescriptionCard({ label, busy, onTest, onReview, onCorrect }: {
  label: FeatureLabel;
  busy: boolean;
  onTest: () => void;
  onReview: (v: ReviewVerdict) => void;
  onCorrect: () => void;
}) {
  const date = label.created_at ? label.created_at.slice(0, 10) : null;
  const human = label.source === "human";
  const verdict = label.review?.verdict ?? null;
  const status = statusView(label.check);
  return (
    <div className={`dict-label${verdict === "rejected" ? " dict-rejected" : ""}`}>
      <p>
        <strong>{label.label}</strong> {!human && <CategoryTag category="generated" compact />} <LabelMark label={label} />
        {verdict === "rejected" && <span className="label-mark"> Rejected</span>}
      </p>
      {label.explanation && <p className="small">{label.explanation}</p>}
      {label.several_meanings && <p className="note small">Claude saw two or more unrelated patterns in its texts, so it may mean several things.</p>}
      {(label.other_readings?.length ?? 0) > 0 && <p className="small muted">Would also fit: {label.other_readings!.join("; ")}.</p>}
      <p className="small">
        <span className={`check-status check-${status.tone}`}>{status.text}</span>{" "}
        {label.check?.balanced_accuracy != null && <span title="0.50 is guessing, 1.00 is perfect">score {label.check.balanced_accuracy.toFixed(2)} (0.50 is guessing)</span>}{" "}
        <Help term="descriptionTest" />
        <br />
        <span className="muted">{status.detail}</span>
      </p>
      {label.check && label.check.balanced_accuracy != null && <CheckDetails check={label.check} />}
      <p className="small muted">
        {human ? "Written by a person" : "Suggested by an external LLM"}
        {label.model && <> ({label.model})</>}
        {label.confidence && <>; Claude&apos;s own guess: {label.confidence} confidence</>}
        {date && <>; {date}</>}.
      </p>
      {label.id && (
        <p className="small dict-actions">
          <button type="button" className="btn btn-small" onClick={onTest} disabled={busy}>
            {label.check ? "Test again" : "Test"}
          </button>
          {!human && (
            <button type="button" className="btn btn-small" onClick={() => onReview(verdict === "confirmed" ? "cleared" : "confirmed")} disabled={busy} aria-pressed={verdict === "confirmed"}>
              {verdict === "confirmed" ? "Undo confirm" : "Confirm"}
            </button>
          )}
          <button type="button" className="btn btn-small" onClick={onCorrect} disabled={busy}>
            Correct
          </button>
          <button type="button" className="btn btn-small" onClick={() => onReview(verdict === "rejected" ? "cleared" : "rejected")} disabled={busy} aria-pressed={verdict === "rejected"}>
            {verdict === "rejected" ? "Undo reject" : "Reject"}
          </button>
        </p>
      )}
    </div>
  );
}

function CheckDetails({ check }: { check: DescriptionCheck }) {
  const wrong = check.wrong ?? [];
  return (
    <details className="dict-more">
      <summary className="small">Test result: {wrong.length} {wrong.length === 1 ? "text" : "texts"} wrong</summary>
      <table className="small">
        <thead>
          <tr>
            <th>Unseen texts</th>
            <th>Right</th>
          </tr>
        </thead>
        <tbody>
          {groupRows(check).map((r) => (
            <tr key={r.group}>
              <td>{GROUP_TEXT[r.group]}</td>
              <td className="mono">
                {r.right} of {r.total}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {([true, false] as const).map((fires) => {
        const texts = wrong.filter((w) => firesIn(w.kind) === fires);
        return texts.length === 0 ? null : (
          <div key={String(fires)}>
            <p className="small">{fires ? "It fires here, but the description did not predict it:" : "The description predicted firing, but it stays silent:"}</p>
            <Examples items={texts} />
          </div>
        );
      })}
    </details>
  );
}

function Firings({ firings }: { firings: FiringsSummary }) {
  const { strong, medium, faint } = firings.bands;
  return (
    <details className="dict-more">
      <summary className="small">All {firings.count.toLocaleString()} firings</summary>
      <p className="small">
        {strong.toLocaleString()} strong (at least 40% of its maximum), {medium.toLocaleString()} medium (10% to 40%), {faint.toLocaleString()} faint.{" "}
        <span className="muted">Faint firings are often unrelated to what the feature means.</span>
      </p>
      <p className="small">
        Tokens it fires on most, faint firings left out:{" "}
        {firings.tokens.map((t, i) => (
          <span key={i}>
            {i > 0 && ", "}
            <span className="mono">{displayToken(t.token)}</span> <span className="muted">×{t.count}</span>
          </span>
        ))}
        {firings.distinct_tokens > firings.tokens.length && <span className="muted"> and {(firings.distinct_tokens - firings.tokens.length).toLocaleString()} more</span>}
      </p>
      {firings.medium_examples.length > 0 && (
        <>
          <p className="small">Some medium firings:</p>
          <Examples items={firings.medium_examples} />
        </>
      )}
    </details>
  );
}

function DescriptionForm({ from, busy, onSave, onCancel }: {
  from: FeatureLabel | null;
  busy: boolean;
  onSave: (label: string, explanation: string) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState(from?.label ?? "");
  const [explanation, setExplanation] = useState(from?.explanation ?? "");
  return (
    <form
      className="dict-form small"
      onSubmit={(e) => {
        e.preventDefault();
        onSave(text, explanation);
      }}
    >
      <label>
        {from ? "Corrected description" : "Your description"}
        <input value={text} onChange={(e) => setText(e.target.value)} maxLength={200} autoFocus />
      </label>
      <label>
        When it fires, and when it does not (used by the test)
        <textarea value={explanation} onChange={(e) => setExplanation(e.target.value)} maxLength={2000} rows={3} />
      </label>
      <button type="submit" className="btn btn-small" disabled={busy || !text.trim()}>
        Save
      </button>{" "}
      <button type="button" className="btn btn-small" onClick={onCancel}>
        Cancel
      </button>
    </form>
  );
}

function Examples({ items }: { items: DictionaryExample[] }) {
  return (
    <ol className="dict-examples small">
      {items.map((ex, i) => (
        <li key={i}>
          <ExampleText ex={ex} />
          <span className="mono muted"> {formatActivation(ex.activation)}</span>
        </li>
      ))}
    </ol>
  );
}

export function ExampleText({ ex }: { ex: DictionaryExample }) {
  const lo = Math.max(0, ex.position - BEFORE);
  const hi = Math.min(ex.tokens.length, ex.position + 1 + AFTER);
  return (
    <span className="dict-text">
      {lo > 0 && "…"}
      {flat(ex.tokens.slice(lo, ex.position))}
      <mark className="dict-hit">{displayToken(ex.tokens[ex.position] ?? "")}</mark>
      {flat(ex.tokens.slice(ex.position + 1, hi))}
      {hi < ex.tokens.length && "…"}
    </span>
  );
}

/** Corpus text on one line: newlines shown as ↵. */
function flat(tokens: string[]): string {
  return tokens.join("").replace(/\r?\n/g, "↵");
}

export function formatFrequency(f: number): string {
  if (f <= 0) return "0%";
  const pct = f * 100;
  return pct >= 0.1 ? `${pct.toFixed(1)}%` : `1 in ${Math.round(1 / f).toLocaleString()}`;
}
