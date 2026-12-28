import { useEffect, useState } from "react";
import { api } from "../api";
import { supportedProblem } from "../lab";
import type { Experiment, ExperimentUpdate, ValidationStatus } from "../types";
import { ErrorBox } from "./ErrorBox";
import { Help } from "./Help";
import { loadSavedInterventions } from "./InterventionControls";
import { useLab } from "./labContext";
import { useReportProgress } from "./modeContext";

const STATUSES: { id: ValidationStatus; label: string }[] = [
  { id: "untested", label: "Untested" },
  { id: "supported", label: "Supported" },
  { id: "refuted", label: "Refuted" },
  { id: "inconclusive", label: "Inconclusive" },
];

type Fields = Required<Pick<ExperimentUpdate, "hypothesis" | "expected_result" | "observed_result" | "notes">> & {
  validation_status: ValidationStatus;
};

function fromExperiment(e: Experiment): Fields {
  return {
    hypothesis: e.hypothesis ?? "",
    expected_result: e.expected_result ?? "",
    observed_result: e.observed_result ?? "",
    notes: e.notes ?? "",
    validation_status: e.validation_status ?? "untested",
  };
}

/** Only the fields that changed; empty text is sent as null (clears it). */
export function diffRecord(saved: Fields, edited: Fields): ExperimentUpdate {
  const out: ExperimentUpdate = {};
  for (const k of ["hypothesis", "expected_result", "observed_result", "notes"] as const) {
    const a = (saved[k] ?? "").trim();
    const b = (edited[k] ?? "").trim();
    if (a !== b) out[k] = b === "" ? null : b;
  }
  if (saved.validation_status !== edited.validation_status) out.validation_status = edited.validation_status;
  return out;
}

export function ResearchRecord({ experimentId }: { experimentId: string }) {
  const [saved, setSaved] = useState<Fields | null>(null);
  const [edited, setEdited] = useState<Fields | null>(null);
  const [locked, setLocked] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<Date | null>(null);
  const [error, setError] = useState<unknown>(null);
  // Why "Supported" is not allowed yet (ADR-004: it needs an intervention at evidence level 2); null = allowed.
  const [supportedRule, setSupportedRule] = useState<string | null>(null);
  const historyVersion = useLab()?.historyVersion ?? 0;
  const report = useReportProgress();

  // The saved record, for the "What next?" guide.
  useEffect(() => {
    if (!saved) return;
    report(experimentId, {
      hypothesis: (saved.hypothesis ?? "").trim() !== "",
      observed: (saved.observed_result ?? "").trim() !== "",
      statusSet: saved.validation_status !== "untested",
    });
  }, [saved, experimentId, report]);

  useEffect(() => {
    const ctl = new AbortController();
    api
      .getExperiment(experimentId, ctl.signal)
      .then(({ experiment }) => {
        const f = fromExperiment(experiment);
        setSaved(f);
        setEdited(f);
        setLocked(experiment.from_file ?? false);
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setError(e);
      });
    return () => ctl.abort();
  }, [experimentId]);

  // The evidence so far, refreshed when an intervention finishes. The API enforces the rule too.
  useEffect(() => {
    const ctl = new AbortController();
    api
      .getExperiment(experimentId, ctl.signal)
      .then(({ jobs }) => loadSavedInterventions(jobs, ctl.signal, 200))
      .then((saved) => {
        if (!ctl.signal.aborted) setSupportedRule(supportedProblem(saved.map((s) => s.result)));
      })
      .catch(() => {
        // Unknown evidence: say nothing here; the API still checks on save.
      });
    return () => ctl.abort();
  }, [experimentId, historyVersion]);

  if (!saved || !edited) {
    return error !== null ? <ErrorBox error={error} onDismiss={() => setError(null)} /> : null;
  }
  const changes = diffRecord(saved, edited);
  const dirty = Object.keys(changes).length > 0;

  async function save() {
    if (!dirty) return;
    setSaving(true);
    setError(null);
    try {
      const exp = await api.updateExperiment(experimentId, changes);
      const f = fromExperiment(exp);
      setSaved(f);
      setEdited(f);
      setSavedAt(new Date());
    } catch (e) {
      setError(e);
    } finally {
      setSaving(false);
    }
  }

  const set = (patch: Partial<Fields>) => setEdited((f) => (f ? { ...f, ...patch } : f));
  const area = (key: "hypothesis" | "expected_result" | "observed_result" | "notes", label: string, placeholder: string) => (
    <label className="field">
      <span>{label}</span>
      <textarea rows={2} value={edited[key] ?? ""} placeholder={placeholder} onChange={(e) => set({ [key]: e.target.value })} />
    </label>
  );

  return (
    <fieldset className="card record" id="panel-record" disabled={locked}>
      <div className="card-head">
        <h3>
          Research record <Help term="researchRecord" />
        </h3>
        <span className={`badge status-${edited.validation_status}`}>{edited.validation_status}</span>
      </div>
      {area("hypothesis", "Hypothesis", "e.g. Feature L24:16259 carries 'capital of France' and drives ' Paris'")}
      {area("expected_result", "Expected result", "e.g. Zeroing it lowers p(Paris) substantially")}
      {area("observed_result", "Observed result", "e.g. p(Paris) 0.887 -> 0.652")}
      <div className="row">
        <label className="field narrow">
          <span>Validation status</span>
          <select value={edited.validation_status} onChange={(e) => set({ validation_status: e.target.value as ValidationStatus })}>
            {STATUSES.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      {edited.validation_status === "supported" && supportedRule && (
        <p className="small note">
          {supportedRule} <Help term="evidence" />
        </p>
      )}
      {/* Notes have a date and their own place now (ADR-012). One written before that stays readable here. */}
      {saved.notes && area("notes", "Notes from before notes had dates", "")}
      <div className="run-row">
        <button type="button" className="btn btn-secondary" onClick={() => void save()} disabled={!dirty || saving}>
          {saving ? "Saving..." : "Save record"}
        </button>
        {dirty && !saving && (
          <button type="button" className="link-btn" onClick={() => setEdited(saved)}>
            Discard changes
          </button>
        )}
        {!dirty && savedAt && <span className="muted small">Saved {savedAt.toLocaleTimeString()}</span>}
      </div>
      {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}
    </fieldset>
  );
}
