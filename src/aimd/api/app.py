"""Backend API (docs/api-spec.md, "Backend API").

The API owns experiments. It validates configurations against the registry, builds
JobRequests for the worker (tokenize once: token ids returned by the first job are stored on
the experiment and sent with every later job), persists job state and caches results.

It depends only on the Protocols in aimd.ports, never on aimd.storage or aimd.worker.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, TypeAdapter, ValidationError

from aimd.api.errors import (
    ApiError,
    install_error_handlers,
    not_found,
    registry_error,
    worker_unavailable,
)
from aimd.contracts import (
    ActivationComponent,
    AloneParams,
    CircuitParams,
    CollectFiringsParams,
    ElsewhereParams,
    ErrorCode,
    Experiment,
    ExperimentCreate,
    ExperimentUpdate,
    FitCheckRequest,
    FitCheckResponse,
    InterveneParams,
    JobError,
    JobInfo,
    JobParams,
    JobRequest,
    JobResult,
    JobStatus,
    JobType,
    RESULT_SCHEMA_VERSION,
    SuggestParams,
    WorkerCapabilities,
)
from aimd.fitcheck import check as fit_check
from aimd.ports import (
    ExperimentStore,
    InvestigationStore,
    NotFoundError,
    PlanStore,
    WorkerClient,
    WorkerRequestError,
    WorkerUnavailableError,
    WorkspaceStore,
)
from aimd.api.agent import Agent
from aimd.api.agent_routes import install_agent_routes
from aimd.api.circuit_routes import CircuitSupport, install_circuit_routes
from aimd.api.dictionary_routes import Checker, Labeler, install_dictionary_routes
from aimd.dictionary.search import DescriptionSearch
from aimd.api.experiment_routes import SETTINGS_SUFFIX, install_experiment_routes
from aimd.api.graph_routes import install_graph_routes, split_graph_reserve
from aimd.api.intervention_routes import InterventionSupport, install_intervention_routes
from aimd.api.plan_routes import PlanSupport, install_plan_routes
from aimd.api.readings import reading
from aimd.api.ui import install_ui
from aimd.api.watch_routes import install_watch_routes
from aimd.api.workspace_routes import install_workspace_routes, notes_of
from aimd.registry import ModelSpec, Registry, RegistryError, TranscoderSetSpec, load_registry

CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
MAX_JOBS = 200  # per experiment, over its whole life; AIMD_MAX_JOBS_PER_EXPERIMENT changes it
FINISHED = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}

_job_result_adapter: TypeAdapter = TypeAdapter(JobResult)


# ---------------------------------------------------------------------------
# Request / response bodies specific to the API
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    worker: str


class ModelsResponse(BaseModel):
    models: list[ModelSpec]
    transcoder_sets: list[TranscoderSetSpec]


class ExperimentDetail(BaseModel):
    experiment: Experiment
    jobs: list[JobInfo]


class JobSubmit(BaseModel):
    params: JobParams


def _bad_query(message: str) -> ApiError:
    return ApiError(400, ErrorCode.invalid_request, message,
                    "Check the component, layer and positions against the capture's index.")


def _parse_activation_query(component: str, layer: str | None, positions: str | None) -> tuple[
        ActivationComponent, int | None, list[int] | None]:
    try:
        comp = ActivationComponent(component)
    except ValueError:
        raise _bad_query(f"Unknown component {component!r}. Use one of: "
                         f"{', '.join(c.value for c in ActivationComponent)}.") from None
    lyr: int | None = None
    if layer is not None and layer.strip():
        try:
            lyr = int(layer)
        except ValueError:
            raise _bad_query(f"layer must be an integer, got {layer!r}.") from None
    pos: list[int] | None = None
    if positions is not None and positions.strip():
        try:
            pos = [int(p) for p in positions.split(",") if p.strip()]
        except ValueError:
            raise _bad_query(f"positions must be comma-separated integers, got {positions!r}.") from None
    return comp, lyr, pos


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    store: ExperimentStore,
    worker: WorkerClient,
    registry: Registry | None = None,
    dictionary_root: Path | None = None,
    labeler: Labeler | None = None,
    ui_dir: Path | None = None,
    data_dir: Path | None = None,
    checker: Checker | None = None,
    search: DescriptionSearch | None = None,
    max_jobs: int | None = None,
    claude: Callable[[], object] | None = None,
) -> FastAPI:
    """``ui_dir``: the built UI (default frontend/dist in the repository; see aimd.api.ui).
    ``data_dir``: the data folder, the only place experiment deletion removes worker files from
    (default: the parent of the store's results directory, when it has one).
    ``claude``: makes the client the research agent asks (default: aimd.dictionary.label.make_client).
    ``max_jobs``: the most jobs one experiment can start (default: AIMD_MAX_JOBS_PER_EXPERIMENT, else 200)."""
    if max_jobs is None:
        max_jobs = int(os.environ.get("AIMD_MAX_JOBS_PER_EXPERIMENT") or MAX_JOBS)
    submitting = threading.Lock()  # jobs are counted, then added
    reg = registry if registry is not None else load_registry()
    if data_dir is None and getattr(store, "results_dir", None) is not None:
        data_dir = Path(store.results_dir).parent

    app = FastAPI(
        title="AI Model Debugger API",
        version="0.8.0",
        description=(
            "Backend API for the AI Model Debugger. Attribution edge weights are estimates, "
            "not validated causal effects (PRD §10.5)."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_error_handlers(app)
    app.state.store = store
    app.state.worker = worker
    app.state.registry = reg
    features = install_dictionary_routes(app, reg, dictionary_root, labeler, worker, checker, search)
    install_graph_routes(app, store)
    interventions = InterventionSupport(store, reg, dictionary_root, lambda job_id: _load_result(job_id))
    circuits = CircuitSupport(store, lambda job_id: _load_result(job_id), interventions._dictionary)
    install_circuit_routes(app, store, circuits)

    # -- helpers -----------------------------------------------------------------------

    def _get_experiment(experiment_id: str) -> Experiment:
        try:
            return store.get_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None

    def _own(experiment: Experiment) -> None:
        if experiment.from_file:
            raise ApiError(409, ErrorCode.invalid_request, "This experiment came with a project file, so it can be read but not changed.",
                           "Repeat its investigation, or start a new experiment with the same prompt.")

    def _get_job(job_id: str) -> JobInfo:
        try:
            return store.get_job(job_id)
        except NotFoundError:
            raise not_found("job", job_id) from None

    def _capabilities() -> WorkerCapabilities:
        try:
            return worker.capabilities()
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None

    def _resolve(model_id: str, transcoder_set_id: str) -> None:
        try:
            reg.resolve(model_id, transcoder_set_id)
        except RegistryError as exc:
            raise registry_error(reg, exc, model_id) from None

    def _remember_token_ids(job: JobInfo) -> None:
        """Tokenize once: keep the first job's token ids on the experiment."""
        if job.status is not JobStatus.succeeded or job.repro is None or not job.repro.input_token_ids:
            return
        try:
            experiment = store.get_experiment(job.experiment_id)
        except NotFoundError:
            return
        if experiment.input_token_ids is None:
            store.set_input_token_ids(job.experiment_id, list(job.repro.input_token_ids))

    def _merge(stored: JobInfo, fresh: JobInfo) -> JobInfo:
        """Take the worker's view, but keep what only the API knows."""
        update: dict = {}
        if fresh.result_ref is None and stored.result_ref is not None:
            update["result_ref"] = stored.result_ref
        if fresh.experiment_id != stored.experiment_id:
            update["experiment_id"] = stored.experiment_id
        return fresh.model_copy(update=update) if update else fresh

    def _mark_forgotten(job: JobInfo) -> JobInfo:
        now = datetime.now(timezone.utc)
        return job.model_copy(
            update={
                "status": JobStatus.failed,
                "finished_at": now,
                "message": "The worker no longer has a record of this job.",
                "error": JobError(
                    code=ErrorCode.worker_lost_job,
                    message=(
                        "The worker no longer has a record of this job. It may have been restarted without "
                        "its saved jobs, or be another worker."
                    ),
                    hint="Run the job again from the experiment page.",
                ),
            }
        )

    def _refresh(job: JobInfo) -> JobInfo:
        if job.status in FINISHED:
            return job
        try:
            fresh = worker.status(job.job_id)
        except NotFoundError:
            updated = _mark_forgotten(job)
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None
        else:
            updated = _merge(job, fresh)
        store.save_job(updated)
        _remember_token_ids(updated)
        return updated

    def _refresh_and_keep(job: JobInfo) -> JobInfo:
        """Update a job, and save its result the moment it is seen to have finished: until then the only copy is on
        the worker, which may be a rented machine that is deleted after the run."""
        fresh = _refresh(job)
        if job.status in FINISHED or fresh.status is not JobStatus.succeeded:
            return fresh
        try:
            _load_result(fresh.job_id)
        except ApiError:
            return fresh  # asking for the result gives the reason
        return _get_job(fresh.job_id)

    # -- endpoints ---------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        try:
            worker.capabilities()
            worker_state = "ok"
        except Exception:  # any failure to reach the worker counts as unavailable here
            worker_state = "unavailable"
        return HealthResponse(status="ok", worker=worker_state)

    @app.get("/api/models", response_model=ModelsResponse)
    def models() -> ModelsResponse:
        return ModelsResponse(models=reg.models, transcoder_sets=reg.transcoder_sets)

    @app.get("/api/feature-quality")
    def feature_quality() -> dict[str, dict]:
        """What was measured about each feature set (ADR-015), without the single layers. Only for the exact weights in use."""
        out = {}
        for t in reg.transcoder_sets:
            q = reg.quality.get(t.id)
            if q and q["transcoder_revision"] == t.revision:
                out[t.id] = {k: v for k, v in q.items() if k != "layers"} | {"words": q["layers"][0]["words"]}
        return out

    @app.get("/api/worker", response_model=WorkerCapabilities)
    def worker_capabilities() -> WorkerCapabilities:
        return _capabilities()

    @app.post("/api/fit-check", response_model=FitCheckResponse)
    def fit_check_endpoint(request: FitCheckRequest) -> FitCheckResponse:
        _resolve(request.load.model_id, request.load.transcoder_set_id)
        caps = _capabilities()
        return fit_check(reg, request.load, caps, request.job_type)

    @app.post("/api/experiments", response_model=Experiment, status_code=201)
    def create_experiment(data: ExperimentCreate) -> Experiment:
        _resolve(data.load.model_id, data.load.transcoder_set_id)
        if not data.prompt.strip():
            raise ApiError(
                422,
                ErrorCode.invalid_request,
                "The prompt is empty.",
                "Type the text you want the model to process.",
            )
        try:
            return store.create_experiment(data)
        except NotFoundError:
            raise not_found("project", data.project_id or "") from None

    @app.get("/api/experiments", response_model=list[Experiment])
    def list_experiments(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> list[Experiment]:
        return store.list_experiments(limit=limit, offset=offset)

    @app.get("/api/experiments/{experiment_id}", response_model=ExperimentDetail)
    def get_experiment(experiment_id: str) -> ExperimentDetail:
        experiment = _get_experiment(experiment_id)
        jobs = []
        for job in store.list_jobs(experiment_id):
            # Jobs that finished while nobody was watching would otherwise still say queued/running.
            if job.status not in FINISHED:
                try:
                    job = _refresh_and_keep(job)
                except ApiError:
                    pass  # worker unreachable: show the last known status
            jobs.append(job)
        return ExperimentDetail(experiment=experiment, jobs=jobs)

    @app.patch("/api/experiments/{experiment_id}", response_model=Experiment)
    def update_experiment(experiment_id: str, body: ExperimentUpdate) -> Experiment:
        _own(_get_experiment(experiment_id))
        interventions.check_record_update(_get_experiment(experiment_id), body)
        try:
            return store.update_experiment(experiment_id, body)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None

    @app.post("/api/experiments/{experiment_id}/jobs", response_model=JobInfo, status_code=202)
    def submit_job(experiment_id: str, body: JobSubmit) -> JobInfo:
        experiment = _get_experiment(experiment_id)
        if isinstance(body.params, CollectFiringsParams):
            raise ApiError(400, ErrorCode.invalid_request,
                           "Collecting a feature's firings is not part of an experiment.",
                           "Use POST /api/dictionary/{set}/features/{layer}/{feature}/firings.")
        if body.params.prompt != experiment.prompt:
            raise ApiError(
                400,
                ErrorCode.invalid_request,
                "The job's prompt is different from the experiment's prompt. Every job in an "
                "experiment must use the same prompt so results can be compared token by token.",
                "Send the experiment's prompt unchanged, or create a new experiment for a new prompt.",
            )
        return _submit(experiment, body.params)

    def _check_room(experiment_id: str, more: int = 1) -> None:
        """Stops a runaway loop: whatever starts jobs, one experiment cannot start more than ``max_jobs`` of them."""
        used = len(store.list_jobs(experiment_id))
        if used + more > max_jobs:
            raise ApiError(
                409, ErrorCode.limit_reached,
                f"This experiment has started {used} jobs. {more} more would pass its limit of {max_jobs}.",
                "Continue in a new experiment, or restart the API with a higher AIMD_MAX_JOBS_PER_EXPERIMENT.")

    def _submit(experiment: Experiment, params) -> JobInfo:
        # Re-check in case the registry changed since the experiment was created.
        _resolve(experiment.load.model_id, experiment.load.transcoder_set_id)
        _own(experiment)
        if isinstance(params, InterveneParams):
            params = circuits.prepare_test(experiment, interventions.prepare(experiment, params))
        elif isinstance(params, CircuitParams):
            params = circuits.prepare(experiment, params)
        elif isinstance(params, (AloneParams, ElsewhereParams)):
            params = circuits.prepare_alone(experiment, params)
        elif isinstance(params, SuggestParams):
            if plans is None:
                raise ApiError(400, ErrorCode.invalid_request, "This installation cannot store planned experiments.")
            params = plans.prepare(experiment, params)
        request = JobRequest(
            experiment_id=experiment.id,
            load=experiment.load,
            params=params,
            input_token_ids=experiment.input_token_ids,
        )
        with submitting:
            _check_room(experiment.id)
            try:
                info = worker.submit(request)
            except WorkerUnavailableError as exc:
                raise worker_unavailable(str(exc) or None) from None
            except WorkerRequestError as exc:
                raise ApiError(exc.status_code, exc.error.code, exc.error.message, exc.error.hint) from None
            if info.experiment_id != experiment.id:
                info = info.model_copy(update={"experiment_id": experiment.id})
            store.save_job(info)
            if isinstance(params, InterveneParams):
                interventions.remember(info.job_id, params)
            else:
                store.save_result(f"{info.job_id}{SETTINGS_SUFFIX}", params.model_dump(mode="json"))
        _remember_token_ids(info)
        return info

    plans: PlanSupport | None = None
    if isinstance(store, PlanStore):
        plans = PlanSupport(store, lambda job_id: _load_result(job_id), interventions._dictionary,
                            interventions.params_of, _refresh, _submit, _check_room,
                            lambda set_id: next((t.check.value for t in reg.transcoder_sets if t.id == set_id), None))
        install_plan_routes(app, plans)
    install_intervention_routes(app, store, interventions, _submit)
    projects = isinstance(store, WorkspaceStore)
    saved_data = install_experiment_routes(app, store, reg, _refresh, data_dir, interventions.root, lambda job_id: _load_result(job_id),
                                           plans.listing if plans else None, lambda exp: notes_of(store, exp) if projects else [])

    @app.get("/api/jobs/{job_id}", response_model=JobInfo)
    def get_job(job_id: str) -> JobInfo:
        return _refresh_and_keep(_get_job(job_id))

    @app.get("/api/jobs/{job_id}/reading")
    def get_reading(job_id: str) -> dict:
        """What a stronger circuit test says, in the app's fixed words (ADR-016). ``reading`` is None for any other job."""
        return {"job_id": job_id, "reading": reading(_load_result(job_id))}

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobInfo)
    def cancel_job(job_id: str) -> JobInfo:
        """Cancel a waiting job, or ask a running one to stop. The answer can still say "running": the job is
        cancelled at its next check, and keeps its result if it finishes first (ADR-005 Amendment 1)."""
        job = _refresh(_get_job(job_id))
        if job.status in FINISHED:
            return job
        try:
            fresh = worker.cancel(job_id)
        except NotFoundError:
            updated = _mark_forgotten(job)
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None
        except WorkerRequestError as exc:
            if exc.status_code == 409:
                raise ApiError(409, ErrorCode.invalid_request,
                               "This worker is an older version that cannot stop a running job.",
                               "Wait for the job to finish, then update the worker.") from None
            raise
        else:
            updated = _merge(job, fresh)
        store.save_job(updated)
        return updated

    agent: Agent | None = None
    if plans is not None and isinstance(store, InvestigationStore):
        agent = Agent(store, plans, submit=_submit, refresh=_refresh, load_result=lambda job_id: _load_result(job_id), cancel=cancel_job,
                      ping=_capabilities, fits=lambda load: fit_check(reg, load, _capabilities(), JobType.attribute), registry=reg,
                      features=features, make_client=claude, lock_file=data_dir / "agent.lock" if data_dir else None)
        app.state.agent = agent
        install_agent_routes(app, agent)
        if projects:
            install_workspace_routes(app, agent, saved_data, data_dir)

    install_watch_routes(app, data_dir)

    @app.get("/api/jobs/{job_id}/result")
    def get_result(job_id: str) -> dict:
        return _load_result(job_id)

    def _load_result(job_id: str) -> dict:
        """The saved result, else fetched from the worker and saved. Intervene results are
        enriched once (aimd.api.intervention_routes) and saved with the enrichment."""
        job = _get_job(job_id)
        try:
            payload = store.get_result(job_id)
        except NotFoundError:
            pass
        else:
            if interventions.needs_enrichment(payload):
                payload = interventions.enrich(job, payload)
                store.save_result(job_id, payload)
            return payload

        job = _refresh(job)
        if job.status is not JobStatus.succeeded:
            if job.status in FINISHED:
                message = f"This job {job.status.value} and has no result."
                if job.error is not None:
                    message = f"{message} {job.error.message}"
                hint = job.error.hint if job.error and job.error.hint else "Run the job again."
            else:
                message = f"This job is still {job.status.value}; its result is not ready yet."
                hint = "Wait until the job's status is 'succeeded', then ask for the result again."
            raise ApiError(409, ErrorCode.invalid_request, message, hint)

        try:
            raw = worker.result(job_id)
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None
        except NotFoundError:
            raise ApiError(
                404,
                ErrorCode.worker_lost_job,
                "The job finished, but the worker no longer has its result (it may have restarted) "
                "and no copy was saved.",
                "Run the job again.",
            ) from None

        try:
            result = _job_result_adapter.validate_python(raw)
        except ValidationError:
            raise ApiError(
                502,
                ErrorCode.internal,
                "The worker returned a result in an unexpected format, so it was not saved.",
                "Check that the worker and API are the same version, then run the job again.",
            ) from None
        payload = result.model_dump(mode="json")
        payload = split_graph_reserve(store, job_id, payload)  # attribute: hidden edges stored apart
        payload = interventions.enrich(job, payload)  # intervene: evidence, out-of-range, reproduction
        payload = {"schema_version": RESULT_SCHEMA_VERSION, **payload}
        result_ref = store.save_result(job_id, payload)
        store.save_job(job.model_copy(update={"result_ref": result_ref}))
        return payload

    @app.get("/api/jobs/{job_id}/activations")
    def get_activations(
        job_id: str,
        component: str = Query("resid_pre"),
        layer: str | None = Query(None),
        positions: str | None = Query(None),
        summary: bool | None = Query(None, description="Default: true when layer is omitted, else false"),
    ) -> dict:
        """Proxy to the worker, which holds the Parquet capture (it may be on another machine)."""
        job = _get_job(job_id)
        if job.job_type is not JobType.capture_activations:
            raise ApiError(
                409,
                ErrorCode.invalid_request,
                f"This is a {job.job_type.value} job; only capture_activations jobs have activations to inspect.",
                "Run a capture_activations job on this experiment, then inspect it.",
            )
        comp, lyr, pos = _parse_activation_query(component, layer, positions)
        job = _refresh(job)
        if job.status is not JobStatus.succeeded:
            message = f"This capture job is {job.status.value}, so there are no activations to inspect yet."
            if job.error is not None:
                message = f"{message} {job.error.message}"
            raise ApiError(409, ErrorCode.invalid_request, message,
                           "Wait until the job's status is 'succeeded'." if job.status not in FINISHED
                           else "Run the capture again.")
        want_summary = summary if summary is not None else lyr is None
        try:
            return worker.activations(job_id, comp.value, layer=lyr, positions=pos, summary=want_summary)
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None
        except NotFoundError:
            raise ApiError(
                404,
                ErrorCode.worker_lost_job,
                "The worker no longer has this capture (it may have restarted or the file was deleted).",
                "Run the capture again.",
            ) from None
        except WorkerRequestError as exc:
            status = exc.status_code if 400 <= exc.status_code < 600 else 502
            raise ApiError(status, exc.error.code, exc.error.message, exc.error.hint) from None

    install_ui(app, ui_dir)  # last: the UI never shadows an API route
    if agent is not None:
        agent.start()  # goes on with what was running before a restart
    return app
