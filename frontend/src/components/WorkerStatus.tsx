import type { HealthResponse } from "../types";

export function WorkerStatus({ health, error }: { health: HealthResponse | null; error: string | null }) {
  let cls = "pending";
  let label = "Checking backend...";
  if (error) {
    cls = "down";
    label = "Backend unreachable";
  } else if (health) {
    cls = health.worker === "ok" ? "ok" : "down";
    label = health.worker === "ok" ? "GPU worker online" : "GPU worker unavailable";
  }
  return (
    <span className={`status status-${cls}`} title={error ?? label} role="status">
      <span className="dot" aria-hidden="true" />
      {label}
    </span>
  );
}
