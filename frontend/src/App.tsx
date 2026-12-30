import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, MOCK_MODE, STOP_JOB, api, jobFailure } from "./api";
import { latestCaptureJob } from "./activations";
import { InterventionLab } from "./components/InterventionLab";
import { InvestigationPanel } from "./components/InvestigationPanel";
import { LabContext, type LabContextValue } from "./components/labContext";
import { LinkedAnalysis } from "./components/LinkedAnalysis";
import { ResearchRecord } from "./components/ResearchRecord";
import { ExperimentActions } from "./components/ExperimentActions";
import { latestFeaturesJob } from "./features";
import { latestAttributeJob } from "./graph";
import type { StagedItem } from "./lab";
import { ErrorBox } from "./components/ErrorBox";
import { FitCheckView } from "./components/FitCheckView";
import { ModelCheckNote } from "./components/ModelCheckNote";
import { Help } from "./components/Help";
import { OutputView } from "./components/OutputView";
import { Notes } from "./components/Notes";
import { ProjectPanel } from "./components/ProjectPanel";
import { Sidebar, type View } from "./components/Sidebar";
import { QualityPanel } from "./components/QualityPanel";
import { VersionsPanel } from "./components/VersionsPanel";
import { ModelsPanel } from "./components/ModelsPanel";
import { StoragePanel } from "./components/StoragePanel";
import { WorkerStatus } from "./components/WorkerStatus";
import { ModeContext, ProgressContext, type ModeContextValue, type ReportProgress } from "./components/modeContext";
import { ModeSwitch, WhatNext } from "./components/ModeControls";
import { EMPTY_WORKFLOW, browserStorage, readMode, workflowSteps, writeMode, type UiMode, type WorkflowState } from "./modes";
import { fileKind, readProject, writeProject } from "./workspace";
import {
  defaultLoad,
  defaultModelId,
  formatCount,
  generationProblem,
  latestGenerateJob,
  modelOptionLabel,
  reconcileTranscoder,
  runBlockReason,
  sortNewestFirst,
  statusLabel,
  transcodersFor,
} from "./logic";
import type {
  DType,
  Experiment,
  FitCheckResponse,
  GenerateResult,
  GenerationSettings,
  HealthResponse,
  JobInfo,
  LoadConfig,
  ModelsResponse,
  ProjectDetail,
  ProjectList,
  ReproMetadata,
} from "./types";

const DEFAULT_GENERATION: GenerationSettings = { max_new_tokens: 16, temperature: 0, top_p: 1, seed: 0 };
const HEALTH_INTERVAL_MS = 5000;
const FIT_DEBOUNCE_MS = 350;

type Phase = "idle" | "submitting" | "polling" | "fetching";

interface Output {
  experimentId: string;
  prompt: string;
  /** Newest succeeded capture_activations job of this experiment, if any. */
  captureJob?: JobInfo | null;
  /** Newest succeeded extract_features job of this experiment, if any. */
  featuresJob?: JobInfo | null;
  /** Newest succeeded attribute job of this experiment, if any. */
  attributeJob?: JobInfo | null;
  result: GenerateResult;
  repro: ReproMetadata | null | undefined;
}

const msg = (e: unknown) => (e instanceof ApiError ? e.message + (e.hint ? ` ${e.hint}` : "") : String(e));

export default function App() {
  // ---- backend state ----
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [registry, setRegistry] = useState<ModelsResponse | null>(null);
  const [registryError, setRegistryError] = useState<unknown>(null);
  const [experiments, setExperiments] = useState<Experiment[] | null>(null);
  // ---- the open project (ADR-012): new work goes into it ----
  const [projects, setProjects] = useState<ProjectList | null>(null);
  const [projectId, setProjectIdState] = useState<string | null>(() => readProject(browserStorage()));
  const [projectDetail, setProjectDetail] = useState<ProjectDetail | null>(null);
  const [fileMessages, setFileMessages] = useState<string[]>([]);
  const [fileError, setFileError] = useState<unknown>(null);
  const [openingFile, setOpeningFile] = useState(false);
  const wantedProject = useRef(projectId);
  const [expLoading, setExpLoading] = useState(false);
  const [expError, setExpError] = useState<string | null>(null);

  // ---- form state ----
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [load, setLoad] = useState<LoadConfig>(defaultLoad("", ""));
  const [title, setTitle] = useState("");
  const [prompt, setPrompt] = useState("The capital of France is");
  const [gen, setGen] = useState<GenerationSettings>(DEFAULT_GENERATION);

  // ---- fit-check ----
  const [fit, setFit] = useState<FitCheckResponse | null>(null);
  const [fitPending, setFitPending] = useState(false);
  const [fitError, setFitError] = useState<string | null>(null);

  // ---- run ----
  const [phase, setPhase] = useState<Phase>("idle");
  const [job, setJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [output, setOutput] = useState<Output | null>(null);
  const [opening, setOpening] = useState(false);
  const [view, setView] = useState<View>("experiment");
  const [investigationId, setInvestigationId] = useState<string | null>(null);
  const [asked, setAsked] = useState(""); // a question that another page suggests
  const runAbort = useRef<AbortController | null>(null);

  // ---- intervention laboratory (per experiment) ----
  const [staged, setStaged] = useState<{ experimentId: string | null; items: StagedItem[] }>({ experimentId: null, items: [] });
  const [historyVersion, setHistoryVersion] = useState(0);
  const [openFeatureReq, setOpenFeatureReq] = useState<{ layer: number; feature: number; nonce: number } | null>(null);

  // ---- interface mode (ADR-005): presentation only, remembered per browser ----
  const [mode, setModeState] = useState<UiMode>(() => readMode(browserStorage()));
  const modeValue = useMemo<ModeContextValue>(
    () => ({
      mode,
      setMode: (m) => {
        setModeState(m);
        writeMode(browserStorage(), m);
      },
    }),
    [mode],
  );
  // What the open experiment has done, reported by the panels from data they load anyway ("What next?").
  const [progress, setProgress] = useState<{ experimentId: string | null; state: Partial<WorkflowState> }>({ experimentId: null, state: {} });
  const reportProgress = useCallback<ReportProgress>(
    (experimentId, patch) =>
      setProgress((p) => {
        const base = p.experimentId === experimentId ? p.state : {};
        if (Object.entries(patch).every(([k, v]) => base[k as keyof WorkflowState] === v)) return p.experimentId === experimentId ? p : { experimentId, state: base };
        return { experimentId, state: { ...base, ...patch } };
      }),
    [],
  );

  // Health: poll so the status dot follows the worker.
  useEffect(() => {
    const ctl = new AbortController();
    const tick = () =>
      api
        .health(ctl.signal)
        .then((h) => {
          setHealth(h);
          setHealthError(null);
        })
        .catch((e) => {
          if (!ctl.signal.aborted) {
            setHealth(null);
            setHealthError(msg(e));
          }
        });
    void tick();
    const t = setInterval(tick, HEALTH_INTERVAL_MS);
    return () => {
      ctl.abort();
      clearInterval(t);
    };
  }, []);

  const loadRegistry = useCallback(() => {
    setRegistryError(null);
    api
      .models()
      .then((r) => {
        setRegistry(r);
        setLoad((l) => {
          const modelId = l.model_id && r.models.some((m) => m.id === l.model_id) ? l.model_id : defaultModelId(r.models);
          return { ...l, model_id: modelId, transcoder_set_id: reconcileTranscoder(r.transcoder_sets, modelId, l.transcoder_set_id) };
        });
      })
      .catch(setRegistryError);
  }, []);

  const setProject = useCallback((id: string | null) => {
    if (wantedProject.current === id) return;
    wantedProject.current = id;
    writeProject(browserStorage(), id);
    setProjectIdState(id);
    setProjectDetail(null);
    setFileMessages([]);
    setInvestigationId(null);
  }, []);

  const refreshExperiments = useCallback(() => {
    setExpLoading(true);
    const id = wantedProject.current;
    const missing = (e: unknown) => {
      if (id === null || !(e instanceof ApiError && e.status === 404)) throw e;
      setProject(null); // the remembered project was deleted
      return null;
    };
    Promise.all([api.listExperiments({ limit: 500 }), api.listProjects(), api.getProject(id).catch(missing)])
      .then(([list, all, detail]) => {
        setExperiments(sortNewestFirst(list));
        setProjects(all);
        if (detail && wantedProject.current === id) setProjectDetail(detail);
        setExpError(null);
      })
      .catch((e) => setExpError(msg(e)))
      .finally(() => setExpLoading(false));
  }, [setProject]);

  useEffect(loadRegistry, [loadRegistry]);
  useEffect(refreshExperiments, [refreshExperiments, projectId]);

  const workerOk = health ? health.worker === "ok" : healthError ? false : null;

  // Live fit-check, debounced; re-run when the worker comes back.
  useEffect(() => {
    if (!load.model_id || !load.transcoder_set_id) {
      setFit(null);
      return;
    }
    const ctl = new AbortController();
    setFitPending(true);
    const t = setTimeout(() => {
      api
        .fitCheck({ load, job_type: "generate" }, ctl.signal)
        .then((f) => {
          setFit(f);
          setFitError(null);
        })
        .catch((e) => {
          if (ctl.signal.aborted) return;
          setFit(null);
          setFitError(msg(e));
        })
        .finally(() => {
          if (!ctl.signal.aborted) setFitPending(false);
        });
    }, FIT_DEBOUNCE_MS);
    return () => {
      clearTimeout(t);
      ctl.abort();
    };
  }, [load, workerOk]);

  // A different experiment starts with an empty group.
  const openExpId = output?.experimentId ?? null;
  useEffect(() => {
    setStaged({ experimentId: openExpId, items: [] });
    setOpenFeatureReq(null);
  }, [openExpId]);

  const labValue = useMemo<LabContextValue | null>(() => {
    if (!output) return null;
    const id = output.experimentId;
    return {
      experimentId: id,
      experiments: experiments ?? [],
      experiment: experiments?.find((e) => e.id === id) ?? null,
      baselineTopK: output.result.next_token_top_k,
      staged: staged.experimentId === id ? staged.items : [],
      stage: (item) =>
        setStaged((s) => ({ experimentId: id, items: [...(s.experimentId === id ? s.items : []), item] })),
      unstage: (itemId) => setStaged((s) => ({ ...s, items: s.items.filter((x) => x.id !== itemId) })),
      clearStaged: () => setStaged({ experimentId: id, items: [] }),
      historyVersion,
      notifyRun: () => setHistoryVersion((v) => v + 1),
      openFeature: (layer, feature) => setOpenFeatureReq((r) => ({ layer, feature, nonce: (r?.nonce ?? 0) + 1 })),
    };
  }, [output, experiments, staged, historyVersion]);

  const steps = useMemo(() => {
    const own = output && progress.experimentId === output.experimentId ? progress.state : {};
    return workflowSteps({
      ...EMPTY_WORKFLOW,
      ...own,
      modelChosen: load.model_id !== "",
      hasOutput: output !== null,
      captured: own.captured ?? !!output?.captureJob,
      featuresExtracted: own.featuresExtracted ?? !!output?.featuresJob,
      graphBuilt: own.graphBuilt ?? !!output?.attributeJob,
    });
  }, [output, progress, load.model_id]);

  const models = registry?.models ?? [];
  const model = models.find((m) => m.id === load.model_id);
  const compatibleSets = useMemo(
    () => transcodersFor(registry?.transcoder_sets ?? [], load.model_id),
    [registry, load.model_id],
  );
  const tcSet = compatibleSets.find((t) => t.id === load.transcoder_set_id);

  const running = phase !== "idle";
  const block =
    runBlockReason({
      modelId: load.model_id,
      transcoderSetId: load.transcoder_set_id,
      prompt,
      workerOk,
      fit,
      fitPending,
      fitError,
      running,
    }) ?? generationProblem(gen);

  function setModel(modelId: string) {
    setLoad((l) => ({
      ...l,
      model_id: modelId,
      transcoder_set_id: reconcileTranscoder(registry?.transcoder_sets ?? [], modelId, l.transcoder_set_id),
    }));
  }

  async function run() {
    if (block) return;
    const ctl = new AbortController();
    runAbort.current = ctl;
    setError(null);
    setOutput(null);
    setJob(null);
    setPhase("submitting");
    const submittedPrompt = prompt;
    try {
      const out = await api.runGenerate(
        { title: title.trim() || null, prompt: submittedPrompt, load, project_id: projectId },
        gen,
        {
          signal: ctl.signal,
          onExperiment: (e) => {
            setSelectedId(e.id);
            setExperiments((list) => sortNewestFirst([e, ...(list ?? []).filter((x) => x.id !== e.id)]));
            refreshExperiments();
          },
          onJob: (j) => {
            setJob(j);
            setPhase(j.status === "succeeded" ? "fetching" : "polling");
          },
        },
      );
      setOutput({ experimentId: out.experiment.id, prompt: submittedPrompt, result: out.result, repro: out.job.repro });
    } catch (e) {
      if (!(e instanceof ApiError && e.code === "aborted")) setError(e);
    } finally {
      runAbort.current = null;
      setPhase("idle");
    }
  }

  function stop() {
    runAbort.current?.abort(STOP_JOB);
  }

  async function openExperiment(id: string) {
    if (running) return;
    setView("experiment");
    setSelectedId(id);
    setOpening(true);
    setError(null);
    setOutput(null);
    setJob(null);
    try {
      const { experiment, jobs } = await api.getExperiment(id);
      if ((experiment.project_id ?? null) !== wantedProject.current) setProject(experiment.project_id ?? null);
      setTitle(experiment.title ?? "");
      setPrompt(experiment.prompt);
      setLoad(experiment.load);
      const done = latestGenerateJob(jobs);
      if (done) {
        if (done.repro?.generation) setGen(done.repro.generation);
        const result = await api.getJobResult(done.job_id);
        if (result.kind === "generate") {
          setOutput({ experimentId: experiment.id, prompt: experiment.prompt, result, repro: done.repro, captureJob: latestCaptureJob(jobs) ?? null, featuresJob: latestFeaturesJob(jobs) ?? null, attributeJob: latestAttributeJob(jobs) ?? null });
        }
        setJob(done);
      } else {
        const last = sortNewestFirst(jobs)[0];
        if (last) {
          setJob(last);
          if (last.status === "failed" || last.status === "cancelled") setError(jobFailure(last));
        }
      }
    } catch (e) {
      setError(e);
    } finally {
      setOpening(false);
    }
  }

  function newExperiment() {
    if (running) return;
    setView("experiment");
    setSelectedId(null);
    setTitle("");
    setOutput(null);
    setJob(null);
    setError(null);
  }

  function openProject(id: string | null, messages: string[] = []) {
    setProject(id);
    setFileMessages(messages);
    setView("project");
    refreshExperiments();
  }

  function openInvestigation(id: string) {
    setInvestigationId(id);
    setView("investigations");
  }

  /** A project file becomes a new project; a setup file becomes an investigation that waits for approval. */
  async function openFile(file: File) {
    setFileError(null);
    setOpeningFile(true);
    try {
      const kind = fileKind(new Uint8Array(await file.slice(0, 200).arrayBuffer()));
      if (kind === "project") {
        const r = await api.openProjectFile(file);
        openProject(r.project.id, r.messages);
      } else if (kind === "setup" && file.size < 1_000_000) {
        let setup: unknown;
        try {
          setup = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
        } catch {
          throw new ApiError("invalid_request", "This setup file cannot be read.");
        }
        const { id } = await api.openSetupFile(setup, projectId);
        refreshExperiments();
        openInvestigation(id);
      } else {
        throw new ApiError("invalid_request", "This is not a project file or a setup file of this app.", "Project files end in .aimd.zip, setup files in .aimd.json.");
      }
    } catch (e) {
      setFileError(e);
    } finally {
      setOpeningFile(false);
    }
  }

  const fromFile = experiments?.find((e) => e.id === output?.experimentId)?.from_file ?? false;

  return (
    <ModeContext.Provider value={modeValue}>
    <ProgressContext.Provider value={reportProgress}>
    <div className={`app mode-${mode}`}>
      <header className="topbar">
        <h1>AI Model Debugger</h1>
        {MOCK_MODE && <span className="badge badge-mock" title="Responses are fake; no backend is used">mock data</span>}
        <span className="spacer" />
        <ModeSwitch />
        <WorkerStatus health={health} error={healthError} />
      </header>

      <div className="layout">
        <Sidebar
          projects={projects}
          projectId={projectId}
          detail={projectDetail}
          models={models}
          loading={expLoading}
          error={expError}
          selectedId={selectedId}
          view={view}
          investigationId={investigationId}
          disabled={running || openingFile}
          onProject={(id) => openProject(id)}
          onNewProject={(name) => { setFileError(null); api.createProject({ title: name }).then((p) => openProject(p.id)).catch(setFileError); }}
          onOpenFile={(f) => void openFile(f)}
          onView={(v) => { if (v === "investigations") { setInvestigationId(null); setAsked(""); } setView(v); refreshExperiments(); }}
          onSelect={(id) => void openExperiment(id)}
          onSelectInvestigation={openInvestigation}
          onNew={newExperiment}
          onRefresh={refreshExperiments}
        />

        {view !== "experiment" && (
          <main className="main">
            {openingFile && <p className="progress" aria-live="polite"><span className="spinner" aria-hidden="true" /> Checking the file...</p>}
            {fileError !== null && <ErrorBox error={fileError} onDismiss={() => setFileError(null)} />}
            {view === "storage" && <StoragePanel />}
            {view === "quality" && <QualityPanel models={models} sets={registry?.transcoder_sets ?? []} modelId={load.model_id} />}
            {view === "models" && <ModelsPanel models={models} sets={registry?.transcoder_sets ?? []} />}
            {view === "versions" && <VersionsPanel onInvestigate={(q) => { setAsked(q); setInvestigationId(null); setView("investigations"); }} />}
            {view === "project" && projectDetail && (
              <ProjectPanel key={projectId ?? "none"} detail={projectDetail} projects={projects?.projects ?? []} messages={fileMessages} onChanged={refreshExperiments}
                onDeleted={() => openProject(null)} onOpenInvestigation={openInvestigation} onOpenExperiment={(id) => void openExperiment(id)} />
            )}
            {view === "investigations" && <InvestigationPanel key={projectId ?? "none"} registry={registry} projectId={projectId} asked={asked} openId={investigationId} onOpen={setInvestigationId} onNewExperiment={refreshExperiments} onOpenExperiment={(id) => { refreshExperiments(); void openExperiment(id); }} />}
          </main>
        )}
        <main className="main" hidden={view !== "experiment"}>
          {openingFile && <p className="progress" aria-live="polite"><span className="spinner" aria-hidden="true" /> Checking the file...</p>}
          {fileError !== null && <ErrorBox error={fileError} onDismiss={() => setFileError(null)} />}
          {projectDetail?.project && <p className="small muted">Project: {projectDetail.project.title}</p>}
          {mode === "exploration" && <WhatNext steps={steps} />}
          <h2 className="panel-title">Prompt &amp; Output</h2>

          {registryError !== null && (
            <div>
              <ErrorBox error={registryError} />
              <button type="button" className="btn btn-secondary" onClick={loadRegistry}>
                Retry loading models
              </button>
            </div>
          )}

          <section className="card form" id="panel-prompt">
            <div className="row">
              <label className="field">
                <span>Model</span>
                <select value={load.model_id} onChange={(e) => setModel(e.target.value)} disabled={!registry || running}>
                  {!registry && <option value="">Loading models...</option>}
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {modelOptionLabel(m)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>
                  Transcoder set <Help term="transcoder" />
                </span>
                <select
                  value={load.transcoder_set_id}
                  onChange={(e) => setLoad((l) => ({ ...l, transcoder_set_id: e.target.value }))}
                  disabled={!registry || running || compatibleSets.length === 0}
                >
                  {compatibleSets.length === 0 && <option value="">No compatible transcoder set</option>}
                  {compatibleSets.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.id}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {model && (
              <p className="model-info small muted">
                {model.architecture} &middot; {formatCount(model.n_params)} parameters &middot; {model.n_layers} layers &middot; d_model{" "}
                {model.d_model} &middot; trained in {model.native_dtype} &middot; role: {model.role}
                {tcSet && (
                  <>
                    {" "}| transcoders: {tcSet.kind}, {formatCount(tcSet.width)} features/layer, ~{tcSet.download_gb} GB download
                  </>
                )}
              </p>
            )}
            {tcSet && <ModelCheckNote set={tcSet} />}
            {model?.gated && (
              <p className="note small">
                Gated model <Help term="gated" />: the worker needs a Hugging Face token that has accepted the license for{" "}
                <code>{model.hf_repo}</code>.
              </p>
            )}

            <details className="advanced">
              <summary>Advanced load options</summary>
              <div className="row">
                <label className="field">
                  <span>
                    Precision (dtype) <Help term="dtype" />
                  </span>
                  <select
                    value={load.dtype}
                    onChange={(e) => setLoad((l) => ({ ...l, dtype: e.target.value as DType }))}
                    disabled={running}
                  >
                    <option value="float32">float32 (default)</option>
                    <option value="float16">float16</option>
                  </select>
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={load.lazy_encoder}
                    onChange={(e) => setLoad((l) => ({ ...l, lazy_encoder: e.target.checked }))}
                    disabled={running}
                  />
                  Lazy encoder <Help term="lazy" />
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={load.lazy_decoder}
                    onChange={(e) => setLoad((l) => ({ ...l, lazy_decoder: e.target.checked }))}
                    disabled={running}
                  />
                  Lazy decoder <Help term="lazy" />
                </label>
              </div>
            </details>

            <FitCheckView fit={fit} pending={fitPending} error={fitError} />

            <label className="field">
              <span>Title (optional)</span>
              <input type="text" value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Capital of France" disabled={running} />
            </label>

            <label className="field">
              <span>Prompt</span>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={4}
                spellCheck={false}
                disabled={running}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void run();
                }}
              />
            </label>

            <div className="row">
              <label className="field narrow">
                <span>
                  Max new tokens <Help term="maxNewTokens" />
                </span>
                <input
                  type="number"
                  min={1}
                  max={2048}
                  step={1}
                  value={Number.isNaN(gen.max_new_tokens) ? "" : gen.max_new_tokens}
                  onChange={(e) => setGen((g) => ({ ...g, max_new_tokens: e.target.valueAsNumber }))}
                  disabled={running}
                />
              </label>
              <label className="field narrow">
                <span>
                  Temperature <Help term="temperature" />
                </span>
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={Number.isNaN(gen.temperature) ? "" : gen.temperature}
                  onChange={(e) => setGen((g) => ({ ...g, temperature: e.target.valueAsNumber }))}
                  disabled={running}
                />
              </label>
              <label className="field narrow">
                <span>
                  Seed <Help term="seed" />
                </span>
                <input
                  type="number"
                  step={1}
                  value={Number.isNaN(gen.seed) ? "" : gen.seed}
                  onChange={(e) => setGen((g) => ({ ...g, seed: e.target.valueAsNumber }))}
                  disabled={running}
                />
              </label>
            </div>

            <div className="run-row">
              <button type="button" className="btn btn-primary" onClick={() => void run()} disabled={block !== null}>
                {running ? "Running..." : "Run"}
              </button>
              {running && (
                <button type="button" className="btn btn-secondary" onClick={stop} title="Stop this job, also when it is already running.">
                  Stop
                </button>
              )}
              {block && !running && <span className="block-reason small">{block}</span>}
              {!block && !running && <span className="muted small">Ctrl+Enter to run. Each run is saved as a new experiment.</span>}
            </div>

            {(running || opening) && (
              <div className="progress" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>
                  {opening
                    ? "Opening experiment..."
                    : phase === "submitting"
                      ? "Creating experiment and submitting job..."
                      : phase === "fetching"
                        ? "Fetching result..."
                        : job
                          ? `${statusLabel(job)}${job.message ? ` - ${job.message}` : ""}`
                          : "Waiting..."}
                </span>
                {job && job.status === "running" && (
                  <progress max={1} value={job.progress} aria-label="Job progress" />
                )}
              </div>
            )}
          </section>

          {error !== null && <ErrorBox error={error} onDismiss={() => setError(null)} />}

          {output && fromFile && <p className="note small">This experiment came with an opened project file. You can read everything, but not change it or run more on it. To try it yourself, press Run: that makes a new experiment of your own.</p>}
          {output && <OutputView prompt={output.prompt} result={output.result} repro={output.repro} />}
          {output && labValue && (
            <LabContext.Provider value={labValue}>
              <LinkedAnalysis
                key={output.experimentId}
                experimentId={output.experimentId}
                prompt={output.prompt}
                captureJob={output.captureJob}
                featuresJob={output.featuresJob}
                attributeJob={output.attributeJob}
                transcoderSetId={output.repro?.transcoder_set_id ?? null}
                reads={registry?.transcoder_sets.find((t) => t.id === output.repro?.transcoder_set_id)?.reads ?? undefined}
                openFeature={openFeatureReq}
              />
              <InterventionLab key={`lab-${output.experimentId}`} experimentId={output.experimentId} prompt={output.prompt} />
              <ResearchRecord key={`record-${output.experimentId}`} experimentId={output.experimentId} />
              <Notes key={`notes-${output.experimentId}`} target="experiment" targetId={output.experimentId} />
              <ExperimentActions
                key={`actions-${output.experimentId}`}
                experimentId={output.experimentId}
                title={title || output.prompt}
                disabled={running}
                onDeleted={() => {
                  newExperiment();
                  refreshExperiments();
                }}
              />
            </LabContext.Provider>
          )}
          {!output && !running && !opening && error === null && (
            <p className="muted empty">Run a prompt to see the model's output, its tokens and its next-token probabilities.</p>
          )}
        </main>
      </div>
    </div>
    </ProgressContext.Provider>
    </ModeContext.Provider>
  );
}
