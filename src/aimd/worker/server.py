"""FastAPI app implementing the Worker API (docs/api-spec.md)."""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from aimd import fitcheck
from aimd.contracts import (
    ActivationComponent,
    ErrorCode,
    FitCheckRequest,
    FitCheckResponse,
    JobError,
    JobInfo,
    JobRequest,
    JobStatus,
    JobType,
    WorkerCapabilities,
)
from aimd.worker import JobFailure, Runtime, resolve_load
from aimd.worker.service import JobManager, JobNotFound, JobStateError, QueueFull


def dry_run_enabled() -> bool:
    return os.environ.get("WORKER_DRY_RUN", "").strip().lower() in {"1", "true", "yes", "on"}


def default_runtime(dry_run: bool | None = None) -> Runtime:
    if dry_run if dry_run is not None else dry_run_enabled():
        from aimd.worker.fake_runtime import FakeRuntime

        return FakeRuntime()
    from aimd.worker.runtime import TorchRuntime

    return TorchRuntime()


def _error(status: int, code: ErrorCode, message: str, hint: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": JobError(code=code, message=message, hint=hint).model_dump(mode="json")})


class BadQuery(ValueError):
    """A query parameter could not be parsed; answered with 400 invalid_request."""


def parse_component(value: str) -> ActivationComponent:
    try:
        return ActivationComponent(value)
    except ValueError:
        raise BadQuery(f"Unknown component {value!r}. Use one of: "
                       f"{', '.join(c.value for c in ActivationComponent)}.") from None


def parse_layer(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError:
        raise BadQuery(f"layer must be an integer, got {value!r}.") from None


def parse_positions(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    try:
        return [int(p) for p in value.split(",") if p.strip() != ""]
    except ValueError:
        raise BadQuery(f"positions must be comma-separated integers, got {value!r}.") from None


_SAFE_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _capture_file_on_disk(runtime: Runtime, job_id: str) -> Path | None:
    """The capture Parquet for job_id in the runtime's data dir, if it exists (ids are validated)."""
    data_dir = getattr(runtime, "data_dir", None)
    if data_dir is None or not _SAFE_JOB_ID.match(job_id):
        return None
    path = Path(data_dir) / "activations" / f"{job_id}.parquet"
    return path if path.is_file() else None


def create_app(runtime: Runtime | None = None, manager: JobManager | None = None, job_folder: Path | None = None) -> FastAPI:
    """``job_folder``: where waiting jobs and finished results are kept; None = only in memory."""
    runtime = runtime or default_runtime()
    manager = manager or JobManager(runtime, folder=job_folder)

    app = FastAPI(title="AI Model Debugger GPU worker", version="0.8.0")
    app.state.runtime = runtime
    app.state.manager = manager

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return _error(422, ErrorCode.invalid_request, "The request body is not valid.", str(exc.errors())[:2000])

    @app.exception_handler(JobFailure)
    async def _job_failure(_: Request, exc: JobFailure):
        return JSONResponse(status_code=400, content={"error": exc.error.model_dump(mode="json")})

    @app.exception_handler(JobNotFound)
    async def _not_found(_: Request, exc: JobNotFound):
        return _error(404, ErrorCode.not_found, f"Job {exc.args[0]!r} not found on this worker.",
                      "The worker keeps its newest finished jobs. This one may be older, or belong to another worker.")

    @app.exception_handler(QueueFull)
    async def _full(_: Request, exc: QueueFull):
        return _error(429, ErrorCode.limit_reached, str(exc), "Wait for some of them to finish, or cancel them.")

    @app.exception_handler(JobStateError)
    async def _state(_: Request, exc: JobStateError):
        if exc.info.status is JobStatus.failed and exc.info.error is not None:
            return JSONResponse(status_code=409, content={"error": exc.info.error.model_dump(mode="json")})
        return _error(409, ErrorCode.invalid_request, str(exc))

    @app.exception_handler(BadQuery)
    async def _bad_query(_: Request, exc: BadQuery):
        return _error(400, ErrorCode.invalid_request, str(exc),
                      "Check the component, layer and positions against the capture's index.")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/capabilities", response_model=WorkerCapabilities)
    def capabilities() -> WorkerCapabilities:
        return runtime.capabilities()

    @app.post("/fit-check", response_model=FitCheckResponse)
    def fit_check(req: FitCheckRequest) -> FitCheckResponse:
        resolve_load(runtime.registry, req.load)
        return fitcheck.check(runtime.registry, req.load, runtime.capabilities(), req.job_type)

    @app.post("/jobs", response_model=JobInfo, status_code=202)
    def submit(req: JobRequest) -> JobInfo:
        resolve_load(runtime.registry, req.load)  # fail fast on unknown / incompatible assets
        return manager.submit(req)

    @app.get("/jobs/{job_id}", response_model=JobInfo)
    def status(job_id: str) -> JobInfo:
        return manager.get(job_id)

    @app.get("/jobs/{job_id}/result")
    def result(job_id: str) -> dict:
        return manager.result(job_id)

    @app.post("/jobs/{job_id}/cancel", response_model=JobInfo)
    def cancel(job_id: str) -> JobInfo:
        return manager.cancel(job_id)

    @app.get("/jobs/{job_id}/activations")
    def activations(
        job_id: str,
        component: str = Query("resid_pre"),
        layer: str | None = Query(None),
        positions: str | None = Query(None),
        summary: bool | None = Query(None, description="Default: true when layer is omitted, else false"),
    ) -> dict:
        from aimd import activations as act  # pyarrow; imported lazily like the runtimes

        try:
            info = manager.get(job_id)
        except JobNotFound:
            # Capture files are on disk, named by job id, and outlive the job record: serve the file directly.
            path = _capture_file_on_disk(runtime, job_id)
            if path is None:
                raise
            storage_ref = path.as_posix()
        else:
            if info.job_type is not JobType.capture_activations:
                return _error(409, ErrorCode.invalid_request,
                              f"Job {job_id!r} is a {info.job_type.value} job, not a capture_activations job.",
                              "Run a capture_activations job first, then inspect its activations.")
            storage_ref = manager.result(job_id)["storage_ref"]  # 409 if not succeeded
        comp = parse_component(component)
        lyr = parse_layer(layer)
        pos = parse_positions(positions)
        want_summary = summary if summary is not None else lyr is None
        try:
            return act.inspect(storage_ref, comp, lyr, pos, summary=want_summary)
        except act.InspectError as e:
            raise BadQuery(str(e)) from None
        except FileNotFoundError:
            return _error(404, ErrorCode.not_found, "The activation file for this job is missing on the worker.",
                          "It may have been deleted; run the capture again.")

    return app
