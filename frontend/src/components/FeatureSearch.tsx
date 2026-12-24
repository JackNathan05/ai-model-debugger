import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { statusView } from "../descriptions";
import { featureKey } from "../features";
import type { FeatureSearchResult } from "../types";
import { CategoryTag, LabelMark } from "./CategoryTag";
import { ErrorBox } from "./ErrorBox";
import { ExampleText, formatFrequency } from "./FeatureDictionary";
import { Help } from "./Help";

/**
 * Find described features by meaning (PRD 2.1, ADR-007 decision 8). Covers the whole dictionary, not only
 * this prompt's features. Runs on the API's machine; nothing is sent elsewhere.
 */
export function FeatureSearch({ setId, active, onSelect }: {
  setId: string;
  /** Keys of the features found on the current prompt, or null before they are extracted. */
  active: ReadonlySet<string> | null;
  onSelect: (key: string) => void;
}) {
  const [text, setText] = useState("");
  const [found, setFound] = useState<{ query: string; result: FeatureSearchResult } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const ctl = useRef<AbortController | null>(null);

  useEffect(() => {
    setFound(null);
    setError(null);
    setBusy(false);
    return () => ctl.current?.abort();
  }, [setId]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const query = text.trim();
    if (!query) return;
    ctl.current?.abort();
    const c = new AbortController();
    ctl.current = c;
    setBusy(true);
    setError(null);
    try {
      const result = await api.searchFeatures(setId, query, c.signal);
      if (!c.signal.aborted) setFound({ query, result });
    } catch (err) {
      if (!c.signal.aborted) {
        setFound(null);
        setError(err);
      }
    }
    if (!c.signal.aborted) setBusy(false);
  }

  return (
    <details className="dict-more feature-search">
      <summary>Find features by meaning</summary>
      <form className="run-row" role="search" onSubmit={(e) => void submit(e)}>
        <input type="search" value={text} onChange={(e) => setText(e.target.value)} maxLength={200} placeholder="e.g. geographic locations" aria-label="What to look for" />
        <button type="submit" className="btn btn-secondary" disabled={busy || !text.trim()}>
          {busy ? "Searching..." : "Search"}
        </button>
        <Help term="meaningSearch" />
      </form>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
      {found && (
        <div aria-live="polite">
          <p className="small muted">{searchSummary(found.query, found.result)}</p>
          {found.result.hits.map((h) => {
            const key = featureKey(h.layer, h.feature);
            const here = active?.has(key) ?? false;
            return (
              <div key={key} className="dict-label">
                <p>
                  {here ? (
                    <button type="button" className="link-btn" onClick={() => onSelect(key)}>
                      {h.label?.label}
                    </button>
                  ) : (
                    <strong>{h.label?.label}</strong>
                  )}{" "}
                  <span className="mono muted feature-id">{key}</span> {h.label?.source !== "human" && <CategoryTag category="generated" compact />}{" "}
                  <LabelMark label={h.label} />
                </p>
                <p className="small">
                  <span className={`check-status check-${statusView(h.label?.check).tone}`}>{statusView(h.label?.check).text}</span>{" "}
                  <span className="muted">
                    match {h.score.toFixed(2)}; fires on {formatFrequency(h.frequency)} of corpus tokens
                    {active && !here && "; not among this prompt's strongest features"}
                  </span>
                </p>
                <ul className="dict-examples small">
                  {h.examples.map((ex, i) => (
                    <li key={i}>
                      <ExampleText ex={ex} />
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      )}
    </details>
  );
}

/** What was found, and out of how many: a missing feature may only be missing a description. */
export function searchSummary(query: string, r: FeatureSearchResult): string {
  if (r.described === 0) return "No feature has a description yet, so there is nothing to search. Describe some features first.";
  const pool = `the ${r.described.toLocaleString()} described feature${r.described === 1 ? "" : "s"}`;
  if (r.hits.length === 0) return `None of ${pool} is close to "${query}". Features without a description can't be found.`;
  return `${r.hits.length} of ${pool} ${r.hits.length === 1 ? "is" : "are"} close to "${query}", best match first.`;
}
