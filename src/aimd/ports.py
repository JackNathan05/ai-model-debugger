"""Interfaces between the API backend and its collaborators.

The API depends only on these Protocols, so storage and the worker client can be built in
parallel and swapped later (SQLite -> PostgreSQL, local worker -> rented GPU).

Implementations:
- ExperimentStore -> aimd.storage.SqlExperimentStore   (built by the storage workstream)
- WorkerClient    -> aimd.worker.client.HttpWorkerClient (built by the worker workstream)
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from aimd.contracts import (
    Experiment,
    ExperimentCreate,
    FitCheckRequest,
    FitCheckResponse,
    JobInfo,
    JobRequest,
    WorkerCapabilities,
)


class NotFoundError(KeyError):
    """Raised by implementations when an id does not exist."""


class WorkerUnavailableError(RuntimeError):
    """Raised by WorkerClient when the worker cannot be reached."""


@runtime_checkable
class ExperimentStore(Protocol):
    def create_experiment(self, data: ExperimentCreate) -> Experiment: ...
    def get_experiment(self, experiment_id: str) -> Experiment: ...  # raises NotFoundError
    def list_experiments(self, limit: int = 50, offset: int = 0) -> list[Experiment]: ...  # newest first
    def set_input_token_ids(self, experiment_id: str, token_ids: list[int]) -> Experiment: ...
    def update_notes(self, experiment_id: str, notes: str | None) -> Experiment: ...

    def save_job(self, job: JobInfo) -> JobInfo: ...  # insert or update by job_id
    def get_job(self, job_id: str) -> JobInfo: ...  # raises NotFoundError
    def list_jobs(self, experiment_id: str) -> list[JobInfo]: ...  # oldest first

    def save_result(self, job_id: str, result: dict) -> str: ...  # returns a result_ref
    def get_result(self, job_id: str) -> dict: ...  # raises NotFoundError


@runtime_checkable
class WorkerClient(Protocol):
    def capabilities(self) -> WorkerCapabilities: ...
    def fit_check(self, request: FitCheckRequest) -> FitCheckResponse: ...
    def submit(self, request: JobRequest) -> JobInfo: ...
    def status(self, job_id: str) -> JobInfo: ...  # raises NotFoundError
    def result(self, job_id: str) -> dict: ...  # JSON of a contracts.JobResult; raises NotFoundError
    def cancel(self, job_id: str) -> JobInfo: ...
