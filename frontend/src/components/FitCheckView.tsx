import { explainFit, gb } from "../logic";
import type { FitCheckResponse } from "../types";
import { Help } from "./Help";

interface Props {
  fit: FitCheckResponse | null;
  pending: boolean;
  error: string | null;
}

export function FitCheckView({ fit, pending, error }: Props) {
  return (
    <section className={`fit ${fit ? (fit.fits ? "fit-ok" : "fit-bad") : ""}`} aria-live="polite">
      <div className="fit-head">
        <strong>
          Memory fit-check <Help term="fitCheck" />
        </strong>
        <span className="badge badge-estimate" title="Computed from registry shapes and fixed allowances, not measured">
          estimate
        </span>
        {pending && <span className="muted small">checking...</span>}
      </div>
      {error && <p className="muted">Fit-check unavailable: {error}</p>}
      {fit && (
        <>
          <p>{explainFit(fit)}</p>
          <div className="meter" aria-hidden="true">
            <div
              className="meter-fill"
              style={{ width: `${Math.min(100, (fit.estimated_gb / Math.max(fit.available_gb, 0.001)) * 100)}%` }}
            />
          </div>
          <div className="fit-numbers small">
            <span>Estimated: {gb(fit.estimated_gb)}</span>
            <span>Available: {gb(fit.available_gb)}</span>
          </div>
          <details className="small">
            <summary>Breakdown</summary>
            <table className="kv">
              <tbody>
                <tr><td>CUDA context</td><td>{gb(fit.breakdown.cuda_context_gb)}</td></tr>
                <tr><td>Model weights</td><td>{gb(fit.breakdown.model_weights_gb)}</td></tr>
                <tr><td>Resident transcoder weights</td><td>{gb(fit.breakdown.transcoder_resident_gb)}</td></tr>
                <tr><td>Working memory</td><td>{gb(fit.breakdown.workspace_gb)}</td></tr>
              </tbody>
            </table>
          </details>
          {fit.warnings.length > 0 && (
            <ul className="warnings small">
              {fit.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
          {fit.suggestions.length > 0 && (
            <div className="small">
              <strong>To make it fit:</strong>
              <ul>
                {fit.suggestions.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </section>
  );
}
