"""FastAPI app implementing the Worker API (docs/api-spec.md)."""

from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from aimd import fitcheck
from aimd.contracts import (
    ErrorCode,
    FitCheckRequest,
    FitCheckResponse,
    JobError,
    JobInfo,
    JobRequest,
    JobStatus,
    WorkerCapabilities,
)
from aimd.worker import JobFailure, Runtime, resolve_load
from aimd.worker.service import JobManager, JobNotFound, JobStateError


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


def create_app(runtime: Runtime | None = None, manager: JobManager | None = None) -> FastAPI:
    runtime = runtime or default_runtime()
    manager = manager or JobManager(runtime)

    app = FastAPI(title="AI Model Debugger GPU worker", version="0.1.0")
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
        return _error(404, ErrorCode.invalid_request, f"Job {exc.args[0]!r} not found on this worker.",
                      "Jobs live in worker memory and are lost when the worker restarts.")

    @app.exception_handler(JobStateError)
    async def _state(_: Request, exc: JobStateError):
        if exc.info.status is JobStatus.failed and exc.info.error is not None:
            return JSONResponse(status_code=409, content={"error": exc.info.error.model_dump(mode="json")})
        return _error(409, ErrorCode.invalid_request, str(exc))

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

    return app
