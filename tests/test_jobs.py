"""Stopping a running job, a queue that survives a worker restart, and the limits on how many jobs can be started
(ADR-005 Amendment 1). Pretend model, no GPU."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app as create_api
from aimd.contracts import ErrorCode, GenerateParams, JobRequest, JobStatus
from aimd.ports import WorkerRequestError
from aimd.worker import JobStopped, Progress, service
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.server import create_app
from aimd.worker.service import TERMINAL, JobManager, JobStateError, QueueFull

from test_api import _assert_error, _create, _submit
from test_api import client, registry, store, worker  # noqa: F401  (fixtures)
from test_worker import QWEN, AppTransport

ASK = JobRequest(experiment_id="e1", load=QWEN, params=GenerateParams(prompt="The capital of France is"))


def until(check, seconds: float = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (got := check()):
            return got
        time.sleep(0.01)
    raise AssertionError("it did not happen in time")


def ended(m: JobManager, job_id: str):
    return until(lambda: (i := m.get(job_id)).status in TERMINAL and i)


def running(m: JobManager, job_id: str):
    return until(lambda: m.get(job_id).status is JobStatus.running)


@pytest.fixture
def make(tmp_path):
    """Workers that share one folder, one after the other: a restart."""
    made = []

    def start(delay_s: float = 0.0, **kw) -> JobManager:
        m = JobManager(FakeRuntime(data_dir=tmp_path, delay_s=delay_s), folder=tmp_path / "worker_jobs", **kw)
        made.append(m)
        return m

    yield start
    for m in made:
        m.stop(0.1)


# -- stopping --------------------------------------------------------------------------------------
def test_a_running_job_stops_and_the_next_one_runs(make):
    m = make(delay_s=30)
    first = m.submit(ASK).job_id
    running(m, first)
    asked = time.monotonic()
    assert m.cancel(first).message == "stopping"
    info = ended(m, first)
    assert time.monotonic() - asked < 2
    assert info.status is JobStatus.cancelled and info.error is None and info.finished_at
    with pytest.raises(JobStateError):
        m.result(first)
    m.runtime.delay_s = 0
    assert ended(m, m.submit(ASK).job_id).status is JobStatus.succeeded
    assert m.runtime.load_count == 1  # the model stayed loaded


def test_a_job_that_finishes_before_the_stop_keeps_its_result(tmp_path):
    go = threading.Event()

    class Late(FakeRuntime):
        def run(self, job_id, request, progress):
            out = super().run(job_id, request, progress)
            go.wait(5)
            progress(1.0, "done")
            return out

    m = JobManager(Late(data_dir=tmp_path))
    job = m.submit(ASK).job_id
    running(m, job)
    m.cancel(job)
    go.set()
    assert ended(m, job).status is JobStatus.succeeded and m.result(job)["kind"] == "generate"
    m.stop()


def test_every_progress_report_is_a_place_to_stop():
    seen, stop = [], threading.Event()
    p = Progress(lambda f, msg: seen.append(f), stop.is_set)
    p(0.2, "running")
    stop.set()
    with pytest.raises(JobStopped):
        p(0.3)
    with pytest.raises(JobStopped):
        p.check()
    p(1.0)  # finished work is kept
    assert seen == [0.2, 1.0]


def test_the_model_is_checked_between_its_modules_and_nothing_stays_attached():
    torch = pytest.importorskip("torch")
    pytest.importorskip("circuit_tracer")
    from circuit_tracer.attribution.context_transformerlens import AttributionContext

    from aimd.worker.runtime import stoppable

    batch, calls, stop = AttributionContext.compute_batch, [], threading.Event()

    class Count(torch.nn.Module):
        def forward(self, x):
            calls.append(1)
            if len(calls) == 3:
                stop.set()
            return x

    model = torch.nn.Sequential(*[Count() for _ in range(10)])
    with pytest.raises(JobStopped), stoppable(Progress(lambda *_: None, stop.is_set)):
        assert AttributionContext.compute_batch is not batch
        model(torch.zeros(1))
    assert len(calls) == 3
    model(torch.zeros(1))  # the stop is still set, but the check is gone
    assert len(calls) == 13 and AttributionContext.compute_batch is batch
    with pytest.raises(JobStopped), stoppable(Progress(lambda *_: None, stop.is_set)):
        AttributionContext.compute_batch(None)  # stopped before any of the real work


# -- surviving a restart ---------------------------------------------------------------------------
def test_waiting_jobs_run_after_a_restart_in_order(make):
    before = make(start=False)
    ids = [before.submit(ASK).job_id for _ in range(3)]
    before.cancel(ids[1])
    before.stop()

    after = make()
    assert [ended(after, i).status.value for i in ids] == ["succeeded", "cancelled", "succeeded"]
    assert after.get(ids[0]).started_at <= after.get(ids[2]).started_at
    assert after.result(ids[0])["kind"] == "generate"


def test_finished_results_survive_a_restart(make):
    before = make()
    job = before.submit(ASK).job_id
    info, result = ended(before, job), before.result(job)
    before.stop()
    after = make()
    assert after.get(job) == info and after.result(job) == result


def test_the_job_that_was_running_is_reported_and_not_repeated(make, tmp_path):
    before = make(delay_s=30)
    first, second = before.submit(ASK).job_id, before.submit(ASK).job_id
    running(before, first)
    before._folder.close()  # the worker is gone, without a chance to tidy up

    after = make()
    info = after.get(first)
    assert info.status is JobStatus.failed and info.error.code is ErrorCode.worker_lost_job
    assert "while this job was running" in info.error.message and info.error.hint
    assert ended(after, second).status is JobStatus.succeeded
    after.stop()
    assert make().get(first).error == info.error  # still so after one more restart


def test_a_finished_job_does_not_keep_its_request(make, tmp_path):
    m = make()
    job = m.submit(ASK).job_id
    ended(m, job)
    assert json.loads((tmp_path / "worker_jobs" / f"{job}.json").read_text("utf-8"))["request"] is None


def test_damaged_files_are_skipped_and_an_unreadable_request_is_a_plain_failure(make, tmp_path):
    before = make(start=False)
    broken, old, good = (before.submit(ASK).job_id for _ in range(3))
    before.stop()
    folder = tmp_path / "worker_jobs"
    (folder / f"{broken}.json").write_text("{half", "utf-8")
    raw = json.loads((folder / f"{old}.json").read_text("utf-8"))
    raw["request"]["params"]["kind"] = "from_another_version"
    (folder / f"{old}.json").write_text(json.dumps(raw), "utf-8")
    after = make()
    assert ended(after, good).status is JobStatus.succeeded
    assert after.get(old).error.code is ErrorCode.worker_lost_job
    assert {i.job_id for i in after.list()} == {old, good}


def test_two_workers_never_share_a_folder(make):
    first = make(start=False)
    waiting = first.submit(ASK).job_id
    second = make()
    assert second.list() == []  # it did not take over the first one's waiting job
    assert ended(second, second.submit(ASK).job_id).status is JobStatus.succeeded  # and works from memory
    assert first.get(waiting).status is JobStatus.queued


def test_a_full_disk_does_not_stop_jobs(make, monkeypatch):
    m = make()

    def full(*_):
        raise OSError("no space left")

    monkeypatch.setattr(m._folder, "_write", full)
    job = m.submit(ASK).job_id
    assert ended(m, job).status is JobStatus.succeeded and m.result(job)["kind"] == "generate"


def test_only_the_newest_finished_jobs_are_kept(make, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "KEEP_FINISHED", 2)
    m = make()
    ids = [m.submit(ASK).job_id for _ in range(4)]
    until(lambda: {i.job_id for i in m.list()} == set(ids[2:]))
    assert len(list((tmp_path / "worker_jobs").glob("*.json"))) == 4  # two jobs, each with its result


# -- limits ----------------------------------------------------------------------------------------
def test_the_worker_refuses_an_endless_queue(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "MAX_WAITING", 2)
    rt = FakeRuntime(data_dir=tmp_path)
    m = JobManager(rt, start=False)
    http = HttpWorkerClient("http://worker", transport=AppTransport(create_app(rt, m)))
    http.submit(ASK), http.submit(ASK)
    with pytest.raises(QueueFull):
        m.submit(ASK)
    with pytest.raises(WorkerRequestError) as e:
        http.submit(ASK)
    assert e.value.status_code == 429 and e.value.error.code is ErrorCode.limit_reached


def test_one_experiment_cannot_start_more_jobs_than_its_limit(store, worker, registry, monkeypatch):  # noqa: F811
    api = TestClient(create_api(store, worker, registry, max_jobs=2))
    one, other = _create(api), _create(api)
    _submit(api, one["id"]), _submit(api, one["id"])
    body = {"params": {"kind": "generate", "prompt": one["prompt"]}}
    err = _assert_error(api.post(f"/api/experiments/{one['id']}/jobs", json=body), 409, ErrorCode.limit_reached)
    assert "limit of 2" in err["message"] and "AIMD_MAX_JOBS_PER_EXPERIMENT" in err["hint"]
    assert len(worker.submitted) == 2
    _submit(api, other["id"])  # another experiment has its own limit
    # Existing jobs can still be read.
    assert api.get(f"/api/experiments/{one['id']}").status_code == 200

    monkeypatch.setenv("AIMD_MAX_JOBS_PER_EXPERIMENT", "3")
    raised = TestClient(create_api(store, worker, registry))
    _submit(raised, one["id"])
    _assert_error(raised.post(f"/api/experiments/{one['id']}/jobs", json=body), 409, ErrorCode.limit_reached)


def test_jobs_sent_at_the_same_moment_cannot_pass_the_limit(store, worker, registry):  # noqa: F811
    api = TestClient(create_api(store, worker, registry, max_jobs=5))
    exp = _create(api)
    body = {"params": {"kind": "generate", "prompt": exp["prompt"]}}
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(api.post(f"/api/experiments/{exp['id']}/jobs", json=body).status_code))
               for _ in range(12)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert codes.count(409) == 7 and len(worker.submitted) == 5


def test_the_api_stops_a_running_job(store, registry, tmp_path):  # noqa: F811
    rt = FakeRuntime(data_dir=tmp_path, delay_s=30)
    app = create_app(rt)
    api = TestClient(create_api(store, HttpWorkerClient("http://worker", transport=AppTransport(app)), registry))
    exp = _create(api, load=QWEN.model_dump(mode="json"))
    job = _submit(api, exp["id"])["job_id"]
    until(lambda: api.get(f"/api/jobs/{job}").json()["status"] == "running")
    assert api.post(f"/api/jobs/{job}/cancel").status_code == 200
    until(lambda: api.get(f"/api/jobs/{job}").json()["status"] == "cancelled")
    app.state.manager.stop()


def test_deleting_an_experiment_also_deletes_the_workers_copy_of_its_jobs(store, registry, tmp_path):  # noqa: F811
    app = create_app(FakeRuntime(data_dir=tmp_path), job_folder=tmp_path / "worker_jobs")
    api = TestClient(create_api(store, HttpWorkerClient("http://worker", transport=AppTransport(app)), registry, data_dir=tmp_path))
    exp, other = (_create(api, load=QWEN.model_dump(mode="json")) for _ in range(2))
    mine, theirs = _submit(api, exp["id"])["job_id"], _submit(api, other["id"])["job_id"]
    for j in (mine, theirs):
        until(lambda: api.get(f"/api/jobs/{j}").json()["status"] == "succeeded")
    names = lambda: {p.name.split(".")[0] for p in (tmp_path / "worker_jobs").glob("*.json")}  # noqa: E731
    assert names() == {mine, theirs}
    assert api.delete(f"/api/experiments/{exp['id']}").status_code == 200
    assert names() == {theirs}
    app.state.manager.stop()
