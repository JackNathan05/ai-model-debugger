"""GPU worker service (ADR-001, docs/api-spec.md "Worker API").

Layout:
- runtime.TorchRuntime   real runtime: circuit-tracer ReplacementModel on the TransformerLens backend
- fake_runtime.FakeRuntime  no torch; deterministic well-formed results (WORKER_DRY_RUN=1, tests)
- service.JobManager     job table (kept on disk) + one background thread, jobs run one at a time
- server.create_app      FastAPI app implementing the Worker API
- client.HttpWorkerClient  aimd.ports.WorkerClient over HTTP

This module must stay importable without torch.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from aimd.contracts import (
    ErrorCode,
    JobError,
    JobRequest,
    LoadConfig,
    ReproMetadata,
    WorkerCapabilities,
)
from aimd.registry import ModelSpec, Registry, RegistryError, TranscoderSetSpec

ProgressFn = Callable[[float, str | None], None]  # a ``Progress`` when the job can be stopped


class JobFailure(Exception):
    """Raised by a runtime to fail a job with a user-facing JobError."""

    def __init__(self, code: ErrorCode, message: str, hint: str | None = None):
        super().__init__(message)
        self.error = JobError(code=code, message=message, hint=hint)


class JobStopped(Exception):
    """The user asked to stop the running job. Raised from ``Progress``, between two steps of the work."""


class Progress:
    """Reports how far a job is. Every report, and every ``check()``, is a place where the job can be stopped."""

    def __init__(self, update: Callable[[float, str | None], None], stopped: Callable[[], bool] = lambda: False):
        self._update, self._stopped = update, stopped

    def check(self) -> None:
        if self._stopped():
            raise JobStopped

    def __call__(self, progress: float, message: str | None = None) -> None:
        if progress < 1.0:  # finished work is kept
            self.check()
        self._update(progress, message)


class RunOutcome:
    """What a runtime returns for a succeeded job."""

    def __init__(self, result, repro: ReproMetadata, message: str | None = None):
        self.result = result  # one of the contracts.*Result models
        self.repro = repro
        self.message = message


@runtime_checkable
class Runtime(Protocol):
    registry: Registry

    def capabilities(self) -> WorkerCapabilities: ...

    def run(self, job_id: str, request: JobRequest, progress: ProgressFn) -> RunOutcome: ...


def resolve_load(registry: Registry, load: LoadConfig) -> tuple[ModelSpec, TranscoderSetSpec]:
    """Resolve a LoadConfig against the registry, mapping errors to JobFailure."""
    try:
        model = registry.model(load.model_id)
    except RegistryError as e:
        raise JobFailure(ErrorCode.unsupported_model, str(e),
                         "Pick one of the models listed by GET /api/models.") from e
    try:
        return registry.resolve(model.id, load.transcoder_set_id)
    except RegistryError as e:
        raise JobFailure(ErrorCode.incompatible_assets, str(e),
                         "Pick a transcoder set trained for this model.") from e


__all__ = ["JobFailure", "JobStopped", "Progress", "RunOutcome", "Runtime", "ProgressFn", "resolve_load"]
