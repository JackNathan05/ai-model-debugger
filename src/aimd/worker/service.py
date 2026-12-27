"""Job manager: a job table and one background thread; jobs run one at a time.

With a ``folder``, waiting jobs and finished results are also kept on disk, so they survive a restart of the worker
(ADR-005 Amendment 1). Without one, everything lives in memory."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from aimd.contracts import ErrorCode, JobError, JobInfo, JobRequest, JobStatus, JobType
from aimd.worker import JobFailure, JobStopped, Progress, Runtime

log = logging.getLogger("aimd.worker")

TERMINAL = {JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled}
MAX_WAITING = 100  # more waiting jobs than this are refused: nobody queues that many on purpose
KEEP_FINISHED = 200  # finished jobs kept with their results; the API normally saves a result within seconds
_JOB_FILE = re.compile(r"^[0-9a-f]{32}\.json$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobNotFound(KeyError):
    pass


class QueueFull(RuntimeError):
    pass


class JobStateError(RuntimeError):
    """The job exists but is not in a state that allows the operation."""

    def __init__(self, info: JobInfo, message: str):
        super().__init__(message)
        self.info = info


@dataclass
class _Job:
    info: JobInfo
    request: JobRequest | None = None  # dropped once the job is finished
    result: dict | None = None
    stop: threading.Event = field(default_factory=threading.Event)


class JobFolder:
    """One worker's jobs on disk: ``<id>.json`` (status, and the request until it is finished) and ``<id>.result.json``.

    Only one worker can use a folder. A second one would run the same waiting jobs again."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock_file = open(self.path / "lock", "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_file.close()
            raise

    def close(self) -> None:
        self._lock_file.close()  # also releases the lock

    def _write(self, name: str, data: dict) -> None:
        tmp = self.path / f"{name}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path / name)  # a crash leaves the old file or the new one, never half of one

    def save(self, job: _Job) -> None:
        self._write(f"{job.info.job_id}.json", {
            "info": job.info.model_dump(mode="json"), "request": job.request.model_dump(mode="json") if job.request else None})

    def save_result(self, job_id: str, result: dict) -> None:
        self._write(f"{job_id}.result.json", result)

    def result(self, job_id: str) -> dict | None:
        try:
            return json.loads((self.path / f"{job_id}.result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def remove(self, job_id: str) -> None:
        for name in (f"{job_id}.json", f"{job_id}.result.json"):
            (self.path / name).unlink(missing_ok=True)

    def load(self) -> list[_Job]:
        jobs = []
        for f in self.path.iterdir():
            if not _JOB_FILE.match(f.name):
                continue
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
                info = JobInfo.model_validate(raw["info"])
            except (OSError, ValueError, KeyError, TypeError):
                log.warning("skipped an unreadable job file: %s", f.name)
                continue
            job = _Job(info=info)
            if info.status not in TERMINAL:
                try:
                    job.request = JobRequest.model_validate(raw["request"])
                except ValueError:
                    _end(info, JobStatus.failed, "This waiting job was saved by a different version of the worker and cannot be read.",
                         ErrorCode.worker_lost_job)
            jobs.append(job)
        return sorted(jobs, key=lambda j: j.info.created_at)


def _end(info: JobInfo, status: JobStatus, message: str | None, code: ErrorCode | None = None, hint: str | None = "Run the job again.") -> None:
    info.status, info.message, info.finished_at = status, message, _now()
    if code is not None:
        info.error = JobError(code=code, message=message, hint=hint)


class JobManager:
    def __init__(self, runtime: Runtime, start: bool = True, folder: Path | None = None):
        self.runtime = runtime
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.RLock()
        self._queue: "queue.Queue[str | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._folder: JobFolder | None = None
        if folder is not None:
            try:
                self._folder = JobFolder(folder)
            except OSError as e:
                log.warning("jobs will not survive a restart: %s cannot be used (%s). Is another worker running?", folder, e)
        if self._folder:
            self._restore()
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
        if self._folder:
            self._folder.close()

    def _restore(self) -> None:
        """Continue after a restart: waiting jobs run, in the order they were sent. The one that was running is not run
        again by itself, because it may be what stopped the worker."""
        waiting = 0
        for job in self._folder.load():
            self._jobs[job.info.job_id] = job
            if job.info.status is JobStatus.running:
                _end(job.info, JobStatus.failed, "The worker stopped while this job was running, so it did not finish.",
                     ErrorCode.worker_lost_job)
            if job.info.status is JobStatus.queued:
                self._queue.put(job.info.job_id)
                waiting += 1
            elif job.request is not None or job.info.error is not None:
                job.request = None
                self._save(job)
        self._prune()
        if self._jobs:
            log.info("restored %d jobs, %d of them waiting", len(self._jobs), waiting)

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
            if sum(j.info.status is JobStatus.queued for j in self._jobs.values()) >= MAX_WAITING:
                raise QueueFull(f"There are already {MAX_WAITING} jobs waiting.")
            job = self._jobs[job_id] = _Job(info=info, request=request)
            self._save(job)
            self._queue.put(job_id)
            return info.model_copy(deep=True)

    def get(self, job_id: str) -> JobInfo:
        with self._lock:
            return self._job(job_id).info.model_copy(deep=True)

    def result(self, job_id: str) -> dict:
        with self._lock:
            job = self._job(job_id)
            if job.info.status is not JobStatus.succeeded:
                raise JobStateError(job.info.model_copy(deep=True), f"Job is {job.info.status.value}, not succeeded.")
            if job.result is not None:
                return job.result
        result = self._folder.result(job_id) if self._folder else None
        if result is None:
            raise JobNotFound(job_id)
        return result

    def cancel(self, job_id: str) -> JobInfo:
        """A waiting job is cancelled at once. A running one is asked to stop and becomes ``cancelled`` at its next
        check, usually within a second or two; if it finishes first, it keeps its result."""
        with self._lock:
            job = self._job(job_id)
            if job.info.status is JobStatus.queued:
                self._finish(job, JobStatus.cancelled, "cancelled before it started")
            elif job.info.status is JobStatus.running:
                job.stop.set()
                job.info.message = "stopping"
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

    def _save(self, job: _Job) -> None:
        """A full disk must not stop jobs from running, so a failed write is only logged."""
        if self._folder:
            try:
                self._folder.save(job)
            except OSError as e:
                log.warning("job %s could not be saved: %s", job.info.job_id, e)

    def _prune(self) -> None:
        done = [j for j in self._jobs.values() if j.info.status in TERMINAL]
        for job in sorted(done, key=lambda j: j.info.finished_at or j.info.created_at)[:max(len(done) - KEEP_FINISHED, 0)]:
            del self._jobs[job.info.job_id]
            if self._folder:
                try:
                    self._folder.remove(job.info.job_id)
                except OSError as e:
                    log.warning("job %s could not be removed: %s", job.info.job_id, e)

    def _finish(self, job: _Job, status: JobStatus, message: str | None, error: JobError | None = None) -> None:
        with self._lock:
            _end(job.info, status, message)
            job.info.error = error
            job.request = None
            self._save(job)
            self._prune()

    def _progress(self, job: _Job) -> Progress:
        def update(progress: float, message: str | None = None) -> None:
            with self._lock:
                job.info.progress = max(0.0, min(1.0, float(progress)))
                if message is not None and not job.stop.is_set():
                    job.info.message = message
        return Progress(update, job.stop.is_set)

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
                self._save(job)
            try:
                outcome = self.runtime.run(job_id, request, self._progress(job))
                payload = outcome.result.model_dump(mode="json")
                with self._lock:
                    job.result = payload
                    if self._folder:
                        try:
                            self._folder.save_result(job_id, payload)
                            job.result = None  # read from disk when asked for
                        except OSError as e:
                            log.warning("the result of job %s could not be saved: %s", job_id, e)
                    job.info.progress = 1.0
                    job.info.repro = outcome.repro
                    self._finish(job, JobStatus.succeeded, outcome.message)
            except JobStopped:
                self._finish(job, JobStatus.cancelled, "stopped while it was running")
            except JobFailure as e:
                self._finish(job, JobStatus.failed, e.error.message, e.error)
            except Exception as e:  # never let one job kill the worker thread
                log.error("job %s crashed:\n%s", job_id, traceback.format_exc())
                error = JobError(code=ErrorCode.internal, message=f"{type(e).__name__}: {e}",
                                 hint="See the worker log for the full traceback.")
                self._finish(job, JobStatus.failed, error.message, error)
