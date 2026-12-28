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
    ExperimentPlan,
    ExperimentUpdate,
    Investigation,
    InvestigationStep,
    FitCheckRequest,
    FitCheckResponse,
    JobError,
    JobInfo,
    JobRequest,
    Note,
    PlanSpec,
    Project,
    WorkerCapabilities,
)


class NotFoundError(KeyError):
    """Raised by implementations when an id does not exist."""


class WorkerUnavailableError(RuntimeError):
    """Raised by WorkerClient when the worker cannot be reached."""


class WorkerRequestError(RuntimeError):
    """Raised by WorkerClient when the worker answers with an error (4xx/5xx other than 404).

    `.status_code` is the worker's HTTP status and `.error` its JobError, so the API can relay it.
    """

    def __init__(self, status_code: int, error: JobError):
        super().__init__(f"{status_code} {error.code.value}: {error.message}")
        self.status_code = status_code
        self.error = error


@runtime_checkable
class ExperimentStore(Protocol):
    def create_experiment(self, data: ExperimentCreate, investigation_id: str | None = None) -> Experiment: ...
    def get_experiment(self, experiment_id: str) -> Experiment: ...  # raises NotFoundError
    def list_experiments(self, limit: int = 50, offset: int = 0) -> list[Experiment]: ...  # newest first
    def set_input_token_ids(self, experiment_id: str, token_ids: list[int]) -> Experiment: ...
    def update_experiment(self, experiment_id: str, update: ExperimentUpdate) -> Experiment: ...
    # Only the fields set on `update` change; raises NotFoundError.
    def update_notes(self, experiment_id: str, notes: str | None) -> Experiment: ...
    # Shorthand for update_experiment(experiment_id, ExperimentUpdate(notes=notes)).
    def delete_experiment(self, experiment_id: str) -> list[str]: ...
    # Removes the experiment, its jobs and the results stored under its job ids (including side
    # files such as "<job_id>.graph-reserve"); returns the deleted job ids; raises NotFoundError.

    def save_job(self, job: JobInfo) -> JobInfo: ...  # insert or update by job_id
    def get_job(self, job_id: str) -> JobInfo: ...  # raises NotFoundError
    def list_jobs(self, experiment_id: str) -> list[JobInfo]: ...  # oldest first

    def save_result(self, job_id: str, result: dict) -> str: ...  # returns a result_ref
    def get_result(self, job_id: str) -> dict: ...  # raises NotFoundError


class PlanConflict(RuntimeError):
    """The plan is not in the state the change needs, or it was changed since it was read."""


@runtime_checkable
class PlanStore(Protocol):
    """Planned experiments (ADR-009). An approved specification can never be changed."""

    def save_plans(self, experiment_id: str, plans: list[ExperimentPlan], replace_suggested: bool = False) -> list[ExperimentPlan]: ...
    # Adds them in one step; with replace_suggested, suggestions nobody decided on are removed first.
    def get_plan(self, plan_id: str) -> ExperimentPlan: ...  # raises NotFoundError
    def list_plans(self, experiment_id: str) -> list[ExperimentPlan]: ...  # oldest first
    def edit_plan(self, plan_id: str, spec: PlanSpec, fingerprint: str, test_key: str) -> ExperimentPlan: ...
    # Only while suggested; raises PlanConflict.
    def move_plan(self, plan_id: str, frm: str, to: str, fingerprint: str | None = None) -> ExperimentPlan: ...
    # Atomic change of status; raises PlanConflict when it is not ``frm`` or the fingerprint differs. Approving
    # stamps approved_at; going back to suggested (nothing could be started) clears it.
    def set_plan_jobs(self, plan_id: str, job_ids: list[str], confirm_job_ids: list[str] | None = None) -> ExperimentPlan: ...


@runtime_checkable
class InvestigationStore(Protocol):
    """Investigations and their record (ADR-011). Steps can only be added."""

    def create_investigation(self, inv: Investigation) -> Investigation: ...
    def get_investigation(self, investigation_id: str) -> Investigation: ...  # raises NotFoundError
    def list_investigations(self, statuses: list[str] | None = None) -> list[Investigation]: ...  # newest first
    def update_investigation(self, investigation_id: str, **changes) -> Investigation: ...
    def delete_investigation(self, investigation_id: str) -> None: ...  # its experiments stay
    def add_step(self, investigation_id: str, kind: str, data: dict) -> InvestigationStep: ...
    def list_steps(self, investigation_id: str) -> list[InvestigationStep]: ...
    def investigation_experiments(self, investigation_id: str) -> list[Experiment]: ...  # oldest first


@runtime_checkable
class WorkspaceStore(Protocol):
    """Projects and notes (ADR-012). An item is in one project or in none (project_id None)."""

    def create_project(self, project: Project) -> Project: ...
    def get_project(self, project_id: str) -> Project: ...  # raises NotFoundError
    def list_projects(self) -> list[Project]: ...  # newest first
    def project_counts(self) -> dict[str | None, dict[str, int]]: ...
    def update_project(self, project_id: str, **changes) -> Project: ...
    def delete_project(self, project_id: str) -> None: ...  # what is in it stays
    def project_experiments(self, project_id: str | None) -> list[Experiment]: ...  # oldest first
    def project_investigations(self, project_id: str | None) -> list[Investigation]: ...  # oldest first
    def move_to_project(self, project_id: str | None, experiment_ids: list[str], investigation_ids: list[str]) -> None: ...
    # All or nothing; raises NotFoundError, or ValueError with the reason why something cannot be moved.
    def add_note(self, note: Note) -> Note: ...
    def get_note(self, note_id: str) -> Note: ...
    def update_note(self, note_id: str, text: str) -> Note: ...
    def delete_note(self, note_id: str) -> None: ...
    def list_notes(self, target: str | None = None, target_id: str | None = None, project_id: str | None = None) -> list[Note]: ...
    def add_all(self, project: Project, investigations: list[tuple[Investigation, list[InvestigationStep]]], experiments: list[Experiment],
                jobs: list[JobInfo], plans: list[ExperimentPlan], notes: list[Note], results: dict[str, dict]) -> None: ...
    # An opened project file, everything or nothing.


@runtime_checkable
class WorkerClient(Protocol):
    def capabilities(self) -> WorkerCapabilities: ...
    def fit_check(self, request: FitCheckRequest) -> FitCheckResponse: ...
    def submit(self, request: JobRequest) -> JobInfo: ...
    def status(self, job_id: str) -> JobInfo: ...  # raises NotFoundError
    def result(self, job_id: str) -> dict: ...  # JSON of a contracts.JobResult; raises NotFoundError
    def cancel(self, job_id: str) -> JobInfo: ...
    def activations(
        self,
        job_id: str,
        component: str,
        layer: int | None = None,
        positions: list[int] | None = None,
        summary: bool = True,
    ) -> dict: ...  # GET /jobs/{id}/activations JSON; raises NotFoundError / WorkerRequestError
