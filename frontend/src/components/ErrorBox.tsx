import { ApiError } from "../api";

const TITLES: Record<string, string> = {
  unsupported_model: "Model not supported",
  incompatible_assets: "Model and transcoders do not match",
  does_not_fit: "Does not fit in GPU memory",
  out_of_memory: "GPU ran out of memory",
  gated_model_no_access: "No access to gated model",
  invalid_request: "Request rejected",
  limit_reached: "Job limit reached",
  worker_unavailable: "GPU worker unavailable",
  search_unavailable: "Search is not set up",
  internal: "Something went wrong",
  network: "Backend not reachable",
  http: "Unexpected response",
  aborted: "Cancelled",
};

export function ErrorBox({ error, onDismiss }: { error: unknown; onDismiss?: () => void }) {
  const e = error instanceof ApiError ? error : new ApiError("internal", error instanceof Error ? error.message : String(error));
  return (
    <div className="error-box" role="alert">
      <div className="error-head">
        <strong>{TITLES[e.code] ?? "Error"}</strong>
        <code className="error-code">{e.code}</code>
        {onDismiss && (
          <button type="button" className="link-btn" onClick={onDismiss} aria-label="Dismiss error">
            Dismiss
          </button>
        )}
      </div>
      <p>{e.message}</p>
      {e.hint && <p className="error-hint">What you can do: {e.hint}</p>}
    </div>
  );
}
