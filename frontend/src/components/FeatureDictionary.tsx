import { useEffect, useState } from "react";
import { ApiError, api } from "../api";
import { formatActivation } from "../activations";
import { displayToken } from "../logic";
import type { DictionaryExample, DictionaryFeature, FeatureLabel } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { CategoryTag, LabelMark } from "./CategoryTag";

/** Tokens of left/right context shown around the token a feature fired on. */
const BEFORE = 20;
const AFTER = 4;

/**
 * Description and example texts for one feature, from the feature dictionary built on a public
 * corpus (PRD 1.2). Descriptions are written by an external LLM on request and say so (PRD 10.6).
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
  onLabel?: (label: FeatureLabel) => void;
}) {
  const [data, setData] = useState<DictionaryFeature | null>(null);
  const [missing, setMissing] = useState<ApiError | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [labeling, setLabeling] = useState(false);
  const [labelError, setLabelError] = useState<unknown>(null);

  useEffect(() => {
    setData(null);
    setMissing(null);
    setError(null);
    setLabelError(null);
    if (!setId) return;
    const ctl = new AbortController();
    setLoading(true);
    api
      .getDictionaryFeature(setId, layer, feature, ctl.signal)
      .then(setData)
      .catch((e) => {
        if (ctl.signal.aborted) return;
        if (e instanceof ApiError && e.code === "not_found") setMissing(e);
        else setError(e);
      })
      .finally(() => {
        if (!ctl.signal.aborted) setLoading(false);
      });
    return () => ctl.abort();
  }, [setId, layer, feature]);

  async function describe() {
    if (!setId) return;
    setLabeling(true);
    setLabelError(null);
    try {
      const label = await api.labelFeature(setId, layer, feature);
      setData((d) => (d ? { ...d, label } : d));
      onLabel?.(label);
    } catch (e) {
      setLabelError(e);
    } finally {
      setLabeling(false);
    }
  }

  const label = data?.label ?? null;
  return (
    <>
      <h5>
        Description <Help term="featureDescription" />
      </h5>
      {loading && <p className="small muted">Loading…</p>}
      {label && <LabelView label={label} />}
      {data && (
        <p className="small">
          <button type="button" className="btn btn-secondary" onClick={describe} disabled={labeling}>
            {labeling ? "Describing…" : label ? "Describe again" : "Describe with Claude"}
          </button>{" "}
          <span className="muted">Sends the example texts below (public corpus text) to Anthropic.</span>
        </p>
      )}
      {labelError !== null && <ErrorBox error={labelError} onDismiss={() => setLabelError(null)} />}
      {neuronpediaLink && (
        <p className="small">
          <a href={neuronpediaLink} target="_blank" rel="noreferrer">
            Open on Neuronpedia
          </a>{" "}
          for its public dashboard.
        </p>
      )}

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
          <ol className="dict-examples small">
            {data.examples.map((ex, i) => (
              <li key={i}>
                <ExampleText ex={ex} />
                <span className="mono muted"> {formatActivation(ex.activation)}</span>
              </li>
            ))}
          </ol>
        </>
      )}
    </>
  );
}

function LabelView({ label }: { label: FeatureLabel }) {
  const date = label.created_at ? label.created_at.slice(0, 10) : null;
  return (
    <div className="dict-label">
      <p>
        <strong>{label.label}</strong> <CategoryTag category="generated" compact /> <LabelMark />
      </p>
      {label.explanation && <p className="small">{label.explanation}</p>}
      <p className="small muted">
        {label.source === "llm" ? "Suggested by an external LLM" : "Description"}
        {label.model && <> ({label.model})</>}
        {label.confidence && <>, {label.confidence} confidence</>}
        {date && <>, {date}</>}. Check it against the examples.
      </p>
    </div>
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
