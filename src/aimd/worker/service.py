"""Job manager: in-memory job table, one background thread, jobs run one at a time."""

from __future__ import annotations

import logging
import queue
import threading
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from aimd.contracts import ErrorCode, JobError, JobInfo, JobRequest, JobStatus, JobType
from aimd.worker import JobFailure, Runtime

log = logging.getLogger("aimd.worker")

TERMINAL = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobNotFound(KeyError):
    pass


class JobStateError(RuntimeError):
    """The job exists but is not in a state that allows the operation."""

    def __init__(self, info: JobInfo, message: str):
        super().__init__(message)
        self.info = info


@dataclass
class _Job:
    info: JobInfo
    request: JobRequest
    result: dict | None = None


class JobManager:
    def __init__(self, runtime: Runtime, start: bool = True):
        self.runtime = runtime
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._queue: "queue.Queue[str | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="aimd-worker-jobs", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        if self._thread and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout)

    # ------------------------------------------------------------------ public API
    def submit(self, request: JobRequest) -> JobInfo:
        job_id = uuid.uuid4().hex
        info = JobInfo(
            job_id=job_id,
            experiment_id=request.experiment_id,
            job_type=JobType(request.params.kind),
            status=JobStatus.queued,
            created_at=_now(),
        )
        with self._lock:
            self._jobs[job_id] = _Job(info=info, request=request)
        self._queue.put(job_id)
        return info.model_copy(deep=True)

    def get(self, job_id: str) -> JobInfo:
        with self._lock:
            return self._job(job_id).info.model_copy(deep=True)

    def result(self, job_id: str) -> dict:
        with self._lock:
            job = self._job(job_id)
            if job.info.status is not JobStatus.succeeded or job.result is None:
                raise JobStateError(job.info.model_copy(deep=True), f"Job is {job.info.status.value}, not succeeded.")
            return job.result

    def cancel(self, job_id: str) -> JobInfo:
        with self._lock:
            job = self._job(job_id)
            st = job.info.status
            if st is JobStatus.queued:
                job.info.status = JobStatus.cancelled
                job.info.finished_at = _now()
                job.info.message = "cancelled before it started"
            elif st is JobStatus.running:
                raise JobStateError(job.info.model_copy(deep=True),
                                    "The job is already running and cannot be cancelled.")
            return job.info.model_copy(deep=True)

    def list(self) -> list[JobInfo]:
        with self._lock:
            return [j.info.model_copy(deep=True) for j in self._jobs.values()]

    # ------------------------------------------------------------------ internals
    def _job(self, job_id: str) -> _Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFound(job_id) from None

    def _progress(self, job_id: str):
        def update(progress: float, message: str | None = None) -> None:
            with self._lock:
                info = self._jobs[job_id].info
                info.progress = max(0.0, min(1.0, float(progress)))
                if message is not None:
                    info.message = message
        return update

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.info.status is not JobStatus.queued:
                    continue  # cancelled while queued
                job.info.status = JobStatus.running
                job.info.started_at = _now()
                request = job.request
            try:
                outcome = self.runtime.run(job_id, request, self._progress(job_id))
                payload = outcome.result.model_dump(mode="json")
                with self._lock:
                    job.result = payload
                    job.info.status = JobStatus.succeeded
                    job.info.progress = 1.0
                    job.info.repro = outcome.repro
                    job.info.message = outcome.message
                    job.info.finished_at = _now()
            except JobFailure as e:
                self._fail(job, e.error)
            except Exception as e:  # never let one job kill the worker thread
                log.error("job %s crashed:\n%s", job_id, traceback.format_exc())
                self._fail(job, JobError(code=ErrorCode.internal, message=f"{type(e).__name__}: {e}",
                                         hint="See the worker log for the full traceback."))

    def _fail(self, job: _Job, error: JobError) -> None:
        with self._lock:
            job.info.status = JobStatus.failed
            job.info.error = error
            job.info.message = error.message
            job.info.finished_at = _now()
