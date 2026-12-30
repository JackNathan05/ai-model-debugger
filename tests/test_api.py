"""Tests for the backend API (aimd.api) using in-memory fakes for storage and the worker."""

from __future__ import annotations

import itertools
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app
from aimd.contracts import (
    ErrorCode,
    Experiment,
    ExperimentCreate,
    ExperimentUpdate,
    FitCheckRequest,
    FitCheckResponse,
    JobError,
    JobInfo,
    JobRequest,
    JobStatus,
    JobType,
    ReproMetadata,
    SoftwareVersions,
    WorkerCapabilities,
)
from aimd.ports import (
    ExperimentStore,
    NotFoundError,
    WorkerClient,
    WorkerRequestError,
    WorkerUnavailableError,
)
from aimd.registry import Registry, load_registry

PROMPT = "The capital of France is"
TOKEN_IDS = [791, 6864, 315, 9822, 374]
LOAD = {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0"}


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class MemoryStore:
    def __init__(self) -> None:
        self.experiments: dict[str, Experiment] = {}
        self.jobs: dict[str, JobInfo] = {}
        self.results: dict[str, dict] = {}
        self.save_result_calls = 0
        self._ids = itertools.count(1)
        self._clock = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def create_experiment(self, data: ExperimentCreate) -> Experiment:
        n = next(self._ids)
        exp = Experiment(
            id=f"exp-{n}",
            title=data.title,
            prompt=data.prompt,
            load=data.load,
            created_at=self._clock + timedelta(seconds=n),
            hypothesis=data.hypothesis,
            expected_result=data.expected_result,
            observed_result=data.observed_result,
            validation_status=data.validation_status,
        )
        self.experiments[exp.id] = exp
        return exp

    def get_experiment(self, experiment_id: str) -> Experiment:
        try:
            return self.experiments[experiment_id]
        except KeyError:
            raise NotFoundError(experiment_id) from None

    def list_experiments(self, limit: int = 50, offset: int = 0) -> list[Experiment]:
        ordered = sorted(self.experiments.values(), key=lambda e: e.created_at, reverse=True)
        return ordered[offset : offset + limit]

    def set_input_token_ids(self, experiment_id: str, token_ids: list[int]) -> Experiment:
        exp = self.get_experiment(experiment_id).model_copy(update={"input_token_ids": token_ids})
        self.experiments[experiment_id] = exp
        return exp

    def update_experiment(self, experiment_id: str, update: ExperimentUpdate) -> Experiment:
        exp = self.get_experiment(experiment_id).model_copy(update=update.changes())
        self.experiments[experiment_id] = exp
        return exp

    def update_notes(self, experiment_id: str, notes: str | None) -> Experiment:
        return self.update_experiment(experiment_id, ExperimentUpdate(notes=notes))

    def delete_experiment(self, experiment_id: str) -> list[str]:
        self.get_experiment(experiment_id)
        job_ids = [j for j, info in self.jobs.items() if info.experiment_id == experiment_id]
        for j in job_ids:
            del self.jobs[j]
            for key in [k for k in self.results if k == j or k.startswith(f"{j}.")]:
                del self.results[key]
        del self.experiments[experiment_id]
        return job_ids

    def save_job(self, job: JobInfo) -> JobInfo:
        self.jobs[job.job_id] = job
        return job

    def get_job(self, job_id: str) -> JobInfo:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise NotFoundError(job_id) from None

    def list_jobs(self, experiment_id: str) -> list[JobInfo]:
        return sorted((j for j in self.jobs.values() if j.experiment_id == experiment_id), key=lambda j: j.created_at)

    def save_result(self, job_id: str, result: dict) -> str:
        self.save_result_calls += 1
        self.results[job_id] = result
        return f"mem://results/{job_id}"

    def get_result(self, job_id: str) -> dict:
        try:
            return self.results[job_id]
        except KeyError:
            raise NotFoundError(job_id) from None


def _caps(free_gb: float = 5.3) -> WorkerCapabilities:
    return WorkerCapabilities(
        worker_id="fake",
        address="localhost:8001",
        device_name="Fake GPU",
        total_memory_gb=6.0,
        free_memory_gb=free_gb,
        host_ram_gb=16.0,
        native_bf16=False,
        software=SoftwareVersions(python="3.11", torch="fake"),
    )


def _repro(load, token_ids: list[int]) -> ReproMetadata:
    return ReproMetadata(
        model_id=load.model_id,
        model_revision="main",
        transcoder_set_id=load.transcoder_set_id,
        transcoder_revision="main",
        dtype=load.dtype,
        lazy_encoder=load.lazy_encoder,
        lazy_decoder=load.lazy_decoder,
        offload=load.offload,
        seed=0,
        input_token_ids=token_ids,
        tokenizer_repo="Qwen/Qwen3-0.6B",
        software=SoftwareVersions(python="3.11", torch="fake"),
        worker_id="fake",
        device_name="Fake GPU",
    )


def _generate_result() -> dict:
    return {
        "kind": "generate",
        "input_tokens": ["The", " capital", " of", " France", " is"],
        "output_text": " Paris",
        "output_token_ids": [12366],
        "next_token_top_k": [{"token": " Paris", "token_id": 12366, "prob": 0.9}],
    }


class FakeWorker:
    """Scripted worker. Jobs stay queued until `finish` / `fail` is called."""

    def __init__(self) -> None:
        self.available = True
        self.submitted: list[JobRequest] = []
        self.jobs: dict[str, JobInfo] = {}
        self.results: dict[str, dict] = {}
        self.result_calls = 0
        self.status_calls = 0
        self.free_gb = 5.3
        self.activation_calls: list[dict] = []
        self._ids = itertools.count(1)

    def _check(self) -> None:
        if not self.available:
            raise WorkerUnavailableError("connection refused")

    def capabilities(self) -> WorkerCapabilities:
        self._check()
        return _caps(self.free_gb)

    def fit_check(self, request: FitCheckRequest) -> FitCheckResponse:  # pragma: no cover - API computes locally
        raise AssertionError("the API must compute fit-checks locally")

    def submit(self, request: JobRequest) -> JobInfo:
        self._check()
        self.submitted.append(request)
        job = JobInfo(
            job_id=f"job-{next(self._ids)}",
            experiment_id=request.experiment_id,
            job_type=JobType(request.params.kind),
            status=JobStatus.queued,
            created_at=datetime.now(timezone.utc),
        )
        self.jobs[job.job_id] = job
        self._requests = getattr(self, "_requests", {})
        self._requests[job.job_id] = request
        return job

    def status(self, job_id: str) -> JobInfo:
        self._check()
        self.status_calls += 1
        if job_id not in self.jobs:
            raise NotFoundError(job_id)
        return self.jobs[job_id]

    def result(self, job_id: str) -> dict:
        self._check()
        self.result_calls += 1
        if job_id not in self.results:
            raise NotFoundError(job_id)
        return self.results[job_id]

    def cancel(self, job_id: str) -> JobInfo:
        self._check()
        info = self.jobs[job_id]
        if info.status is JobStatus.running:
            raise WorkerRequestError(409, JobError(code=ErrorCode.invalid_request, message="already running"))
        if info.status is JobStatus.queued:
            info = info.model_copy(update={"status": JobStatus.cancelled, "message": "cancelled before it started"})
            self.jobs[job_id] = info
        return info

    def activations(self, job_id: str, component: str, layer: int | None = None,
                    positions: list[int] | None = None, summary: bool = True) -> dict:
        self._check()
        self.activation_calls.append(
            {"job_id": job_id, "component": component, "layer": layer, "positions": positions, "summary": summary})
        if job_id not in self.results:
            raise NotFoundError(job_id)
        if layer is not None and layer > 1:
            raise WorkerRequestError(400, JobError(code=ErrorCode.invalid_request,
                                                   message=f"Layer {layer} was not captured.", hint="pick 0 or 1"))
        rows = [{"layer": lyr, "position": 0, "token": "The", "norm": 1.0, "mean": 0.0, "std": 0.5,
                 "top": [{"dim": 3, "value": -0.9}]} for lyr in ([layer] if layer is not None else [0, 1])]
        if not summary:
            for r in rows:
                r["values"] = [0.1, -0.9]
        return {"component": component, "layers": [0, 1], "tokens": ["The"], "rows": rows}

    # -- scripting ---------------------------------------------------------------------

    def run(self, job_id: str) -> None:
        self.jobs[job_id] = self.jobs[job_id].model_copy(update={"status": JobStatus.running, "progress": 0.5})

    def finish(self, job_id: str, result: dict | None = None) -> None:
        req = self._requests[job_id]
        token_ids = req.input_token_ids if req.input_token_ids is not None else TOKEN_IDS
        self.jobs[job_id] = self.jobs[job_id].model_copy(
            update={
                "status": JobStatus.succeeded,
                "progress": 1.0,
                "finished_at": datetime.now(timezone.utc),
                "repro": _repro(req.load, token_ids),
            }
        )
        self.results[job_id] = result if result is not None else _generate_result()

    def fail(self, job_id: str) -> None:
        self.jobs[job_id] = self.jobs[job_id].model_copy(
            update={
                "status": JobStatus.failed,
                "finished_at": datetime.now(timezone.utc),
                "error": JobError(code=ErrorCode.does_not_fit, message="Too big for this GPU.", hint="use float16"),
            }
        )

    def forget_all(self) -> None:
        self.jobs.clear()
        self.results.clear()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def worker() -> FakeWorker:
    return FakeWorker()


@pytest.fixture
def client(store, worker, registry) -> TestClient:
    return TestClient(create_app(store, worker, registry))


def _create(client: TestClient, **overrides) -> dict:
    body = {"title": "t", "prompt": PROMPT, "load": dict(LOAD)}
    body.update(overrides)
    r = client.post("/api/experiments", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def _submit(client: TestClient, exp_id: str, kind: str = "generate", prompt: str = PROMPT) -> dict:
    r = client.post(f"/api/experiments/{exp_id}/jobs", json={"params": {"kind": kind, "prompt": prompt}})
    assert r.status_code == 202, r.text
    return r.json()


def _assert_error(r, status: int, code: ErrorCode) -> dict:
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["code"] == code.value
    assert err["message"]
    return err


# ---------------------------------------------------------------------------
# Fakes satisfy the ports
# ---------------------------------------------------------------------------


def test_fakes_satisfy_protocols(store, worker):
    assert isinstance(store, ExperimentStore)
    assert isinstance(worker, WorkerClient)


# ---------------------------------------------------------------------------
# Health, models, worker, CORS, unknown routes
# ---------------------------------------------------------------------------


def test_health_ok_and_unavailable(client, worker):
    assert client.get("/api/health").json() == {"status": "ok", "worker": "ok"}
    worker.available = False
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "worker": "unavailable"}


def test_models_lists_registry(client, registry):
    body = client.get("/api/models").json()
    assert [m["id"] for m in body["models"]] == [m.id for m in registry.models]
    assert [t["id"] for t in body["transcoder_sets"]] == [t.id for t in registry.transcoder_sets]


def test_worker_capabilities(client, worker):
    r = client.get("/api/worker")
    assert r.status_code == 200
    assert r.json()["device_name"] == "Fake GPU"
    worker.available = False
    err = _assert_error(client.get("/api/worker"), 503, ErrorCode.worker_unavailable)
    assert err["hint"]


def test_cors_allows_vite_dev_server(client):
    r = client.options(
        "/api/models",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = client.get("/api/models", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_unknown_route_uses_error_shape(client):
    _assert_error(client.get("/api/nope"), 404, ErrorCode.not_found)


# ---------------------------------------------------------------------------
# Fit-check
# ---------------------------------------------------------------------------


def test_fit_check_computed_locally(client, worker):
    worker.free_gb = 40.0
    r = client.post("/api/fit-check", json={"load": LOAD, "job_type": "generate"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fits"] is True
    assert body["available_gb"] == pytest.approx(40.0 * 0.9, abs=1e-3)


def test_fit_check_does_not_fit_has_suggestions(client, worker):
    worker.free_gb = 0.5
    body = client.post("/api/fit-check", json={"load": LOAD}).json()
    assert body["fits"] is False
    assert body["suggestions"]


def test_fit_check_worker_unavailable(client, worker):
    worker.available = False
    _assert_error(client.post("/api/fit-check", json={"load": LOAD}), 503, ErrorCode.worker_unavailable)


def test_fit_check_registry_errors(client):
    r = client.post("/api/fit-check", json={"load": {"model_id": "gpt-5", "transcoder_set_id": "x"}})
    _assert_error(r, 400, ErrorCode.unsupported_model)
    r = client.post(
        "/api/fit-check", json={"load": {"model_id": "qwen3-0.6b", "transcoder_set_id": "gemma-scope-plt-16k"}}
    )
    _assert_error(r, 400, ErrorCode.incompatible_assets)


def test_fit_check_invalid_body(client):
    r = client.post("/api/fit-check", json={"load": {"model_id": "qwen3-0.6b"}})
    err = _assert_error(r, 422, ErrorCode.invalid_request)
    assert "transcoder_set_id" in err["message"]


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def test_create_and_get_experiment(client):
    exp = _create(client)
    assert exp["prompt"] == PROMPT
    assert exp["input_token_ids"] is None
    r = client.get(f"/api/experiments/{exp['id']}")
    assert r.status_code == 200
    assert r.json() == {"experiment": exp, "jobs": []}


def test_create_experiment_unsupported_model(client, store):
    r = client.post("/api/experiments", json={"prompt": PROMPT, "load": {"model_id": "gpt-5", "transcoder_set_id": "x"}})
    err = _assert_error(r, 400, ErrorCode.unsupported_model)
    assert "gpt-5" in err["message"] and "qwen3-0.6b" in err["message"]
    assert err["hint"]
    assert store.experiments == {}


def test_create_experiment_incompatible_assets(client, store):
    r = client.post(
        "/api/experiments",
        json={"prompt": PROMPT, "load": {"model_id": "qwen3-0.6b", "transcoder_set_id": "gemma-scope-plt-16k"}},
    )
    err = _assert_error(r, 400, ErrorCode.incompatible_assets)
    assert "qwen3-0.6b-plt-lowl0" in err["hint"]
    r = client.post(
        "/api/experiments",
        json={"prompt": PROMPT, "load": {"model_id": "qwen3-0.6b", "transcoder_set_id": "no-such-set"}},
    )
    _assert_error(r, 400, ErrorCode.incompatible_assets)
    assert store.experiments == {}


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "", "load": LOAD},
        {"prompt": "   ", "load": LOAD},
        {"load": LOAD},
        {"prompt": PROMPT, "load": {**LOAD, "dtype": "int4"}},
    ],
)
def test_create_experiment_invalid(client, body):
    _assert_error(client.post("/api/experiments", json=body), 422, ErrorCode.invalid_request)


def test_list_experiments_newest_first_with_paging(client):
    ids = [_create(client, title=f"e{i}")["id"] for i in range(3)]
    listed = [e["id"] for e in client.get("/api/experiments").json()]
    assert listed == list(reversed(ids))
    page = [e["id"] for e in client.get("/api/experiments", params={"limit": 1, "offset": 1}).json()]
    assert page == [ids[1]]
    _assert_error(client.get("/api/experiments", params={"limit": 0}), 422, ErrorCode.invalid_request)


def test_get_missing_experiment(client):
    err = _assert_error(client.get("/api/experiments/nope"), 404, ErrorCode.not_found)
    assert "nope" in err["message"]


def test_patch_notes(client):
    exp = _create(client)
    r = client.patch(f"/api/experiments/{exp['id']}", json={"notes": "looks like a France feature"})
    assert r.status_code == 200
    assert r.json()["notes"] == "looks like a France feature"
    r = client.patch(f"/api/experiments/{exp['id']}", json={"notes": None})
    assert r.json()["notes"] is None
    _assert_error(client.patch("/api/experiments/nope", json={"notes": "x"}), 404, ErrorCode.not_found)
    _assert_error(client.patch(f"/api/experiments/{exp['id']}", json={}), 422, ErrorCode.invalid_request)


def test_experiment_record_fields_default_and_create(client):
    exp = _create(client)
    assert exp["hypothesis"] is None and exp["expected_result"] is None and exp["observed_result"] is None
    assert exp["validation_status"] == "untested"
    r = client.post(
        "/api/experiments",
        json={"prompt": PROMPT, "load": LOAD, "hypothesis": "a France feature drives ' Paris'",
              "expected_result": "ablating it drops p(Paris)", "validation_status": "supported"},
    )
    assert r.status_code == 201
    body = r.json()
    assert body["hypothesis"] == "a France feature drives ' Paris'"
    assert body["expected_result"] == "ablating it drops p(Paris)"
    assert body["observed_result"] is None and body["validation_status"] == "supported"
    _assert_error(
        client.post("/api/experiments", json={"prompt": PROMPT, "load": LOAD, "validation_status": "maybe"}),
        422, ErrorCode.invalid_request,
    )


def test_patch_record_fields_partial(client):
    exp = _create(client, title="t0")
    url = f"/api/experiments/{exp['id']}"
    client.patch(url, json={"notes": "keep me"})
    r = client.patch(url, json={"hypothesis": "h", "expected_result": "e"})
    assert r.status_code == 200
    body = r.json()
    assert body["hypothesis"] == "h" and body["expected_result"] == "e"
    assert body["notes"] == "keep me" and body["title"] == "t0" and body["validation_status"] == "untested"
    r = client.patch(url, json={"observed_result": "o", "validation_status": "refuted", "title": "t1"})
    body = r.json()
    assert body["observed_result"] == "o" and body["validation_status"] == "refuted" and body["title"] == "t1"
    assert body["hypothesis"] == "h" and body["notes"] == "keep me"
    r = client.patch(url, json={"hypothesis": None})
    assert r.json()["hypothesis"] is None and r.json()["expected_result"] == "e"
    assert client.get(url).json()["experiment"] == r.json()


@pytest.mark.parametrize(
    "body",
    [
        {"validation_status": "maybe"},
        {"validation_status": None},
        {"unknown_field": 1},
        {"prompt": "changed"},
    ],
)
def test_patch_record_fields_invalid(client, body):
    exp = _create(client)
    _assert_error(client.patch(f"/api/experiments/{exp['id']}", json=body), 422, ErrorCode.invalid_request)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def test_submit_job_builds_request_and_persists(client, store, worker):
    exp = _create(client, load={**LOAD, "dtype": "float16", "lazy_encoder": True})
    job = _submit(client, exp["id"])
    assert job["status"] == "queued"
    assert job["experiment_id"] == exp["id"]
    req = worker.submitted[0]
    assert req.experiment_id == exp["id"]
    assert req.load.model_dump(mode="json") == exp["load"]
    assert req.input_token_ids is None
    assert store.jobs[job["job_id"]].status is JobStatus.queued
    detail = client.get(f"/api/experiments/{exp['id']}").json()
    assert [j["job_id"] for j in detail["jobs"]] == [job["job_id"]]


def test_submit_job_errors(client, worker):
    _assert_error(
        client.post("/api/experiments/nope/jobs", json={"params": {"kind": "generate", "prompt": PROMPT}}),
        404,
        ErrorCode.not_found,
    )
    exp = _create(client)
    _assert_error(
        client.post(f"/api/experiments/{exp['id']}/jobs", json={"params": {"kind": "teleport", "prompt": PROMPT}}),
        422,
        ErrorCode.invalid_request,
    )
    _assert_error(
        client.post(f"/api/experiments/{exp['id']}/jobs", json={"params": {"kind": "generate", "prompt": "other"}}),
        400,
        ErrorCode.invalid_request,
    )
    worker.available = False
    _assert_error(
        client.post(f"/api/experiments/{exp['id']}/jobs", json={"params": {"kind": "generate", "prompt": PROMPT}}),
        503,
        ErrorCode.worker_unavailable,
    )
    assert worker.submitted == []


def test_job_status_refresh_and_token_ids_propagate(client, store, worker):
    exp = _create(client)
    job1 = _submit(client, exp["id"])

    worker.run(job1["job_id"])
    r = client.get(f"/api/jobs/{job1['job_id']}")
    assert r.json()["status"] == "running"
    assert store.jobs[job1["job_id"]].status is JobStatus.running
    assert store.experiments[exp["id"]].input_token_ids is None

    worker.finish(job1["job_id"])
    body = client.get(f"/api/jobs/{job1['job_id']}").json()
    assert body["status"] == "succeeded"
    assert body["repro"]["input_token_ids"] == TOKEN_IDS
    assert store.experiments[exp["id"]].input_token_ids == TOKEN_IDS
    assert client.get(f"/api/experiments/{exp['id']}").json()["experiment"]["input_token_ids"] == TOKEN_IDS

    _submit(client, exp["id"], kind="attribute")
    assert worker.submitted[1].input_token_ids == TOKEN_IDS
    assert worker.submitted[1].params.kind == "attribute"


def test_token_ids_not_overwritten(client, store, worker):
    exp = _create(client)
    store.set_input_token_ids(exp["id"], [1, 2, 3])
    job = _submit(client, exp["id"])
    assert worker.submitted[0].input_token_ids == [1, 2, 3]
    worker.finish(job["job_id"])
    worker.jobs[job["job_id"]].repro.input_token_ids = [9, 9]
    client.get(f"/api/jobs/{job['job_id']}")
    assert store.experiments[exp["id"]].input_token_ids == [1, 2, 3]


def test_finished_job_not_refreshed(client, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.fail(job["job_id"])
    body = client.get(f"/api/jobs/{job['job_id']}").json()
    assert body["status"] == "failed"
    assert body["error"]["code"] == "does_not_fit"
    calls = worker.status_calls
    worker.available = False
    assert client.get(f"/api/jobs/{job['job_id']}").json()["status"] == "failed"
    assert worker.status_calls == calls


def test_job_status_worker_unavailable(client, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.available = False
    _assert_error(client.get(f"/api/jobs/{job['job_id']}"), 503, ErrorCode.worker_unavailable)


def test_worker_forgot_job_marks_failed(client, store, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.forget_all()
    r = client.get(f"/api/jobs/{job['job_id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "failed"
    assert "restart" in body["error"]["message"]
    assert body["error"]["hint"]
    assert body["finished_at"] is not None
    assert store.jobs[job["job_id"]].status is JobStatus.failed
    # Polling again does not keep asking the worker.
    calls = worker.status_calls
    assert client.get(f"/api/jobs/{job['job_id']}").json()["status"] == "failed"
    assert worker.status_calls == calls


def test_get_missing_job(client):
    _assert_error(client.get("/api/jobs/nope"), 404, ErrorCode.not_found)
    _assert_error(client.get("/api/jobs/nope/result"), 404, ErrorCode.not_found)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def test_result_fetched_once_then_cached(client, store, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.finish(job["job_id"])
    r = client.get(f"/api/jobs/{job['job_id']}/result")
    assert r.status_code == 200, r.text
    assert r.json() == {"schema_version": 1, **_generate_result()}  # saved results say their format
    assert worker.result_calls == 1
    assert store.save_result_calls == 2  # the job's settings, then its result
    assert store.jobs[job["job_id"]].result_ref == f"mem://results/{job['job_id']}"
    assert store.jobs[job["job_id"]].status is JobStatus.succeeded
    # Fetching the result also stored the token ids (job status was refreshed on the way).
    assert store.experiments[exp["id"]].input_token_ids == TOKEN_IDS

    worker.available = False
    r = client.get(f"/api/jobs/{job['job_id']}/result")
    assert r.status_code == 200
    assert r.json() == {"schema_version": 1, **_generate_result()}  # saved results say their format
    assert worker.result_calls == 1
    assert store.save_result_calls == 2  # the job's settings, then its result
    # result_ref survives later status reads.
    assert client.get(f"/api/jobs/{job['job_id']}").json()["result_ref"] == f"mem://results/{job['job_id']}"


def test_attribute_result_round_trip(client, worker):
    exp = _create(client)
    job = _submit(client, exp["id"], kind="attribute")
    result = {
        "kind": "attribute",
        "input_tokens": ["The"],
        "logit_targets": [{"token": " Paris", "token_id": 1, "prob": 0.8}],
        "nodes": [{"id": "t:P0", "kind": "token", "position": 0}, {"id": "l:Paris", "kind": "logit"}],
        "edges": [{"source": "t:P0", "target": "l:Paris", "weight": 0.4}],
        "n_active_features": 0,
        "pruning": {"node_threshold": 0.8},
    }
    worker.finish(job["job_id"], result)
    body = client.get(f"/api/jobs/{job['job_id']}/result").json()
    assert body["kind"] == "attribute"
    assert body["edges"][0]["weight"] == 0.4


def test_result_not_ready(client, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    err = _assert_error(client.get(f"/api/jobs/{job['job_id']}/result"), 409, ErrorCode.invalid_request)
    assert "queued" in err["message"]
    assert worker.result_calls == 0


def test_result_of_failed_job(client, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.fail(job["job_id"])
    err = _assert_error(client.get(f"/api/jobs/{job['job_id']}/result"), 409, ErrorCode.invalid_request)
    assert "Too big" in err["message"]


@pytest.mark.parametrize("path", ["/api/jobs/{job}", "/api/experiments/{exp}"])
def test_result_is_saved_when_the_job_is_seen_to_finish(client, store, worker, path):
    exp = _create(client)
    job = _submit(client, exp["id"])
    client.get(f"/api/jobs/{job['job_id']}")
    assert worker.result_calls == 0
    worker.finish(job["job_id"])
    assert client.get(path.format(job=job["job_id"], exp=exp["id"])).status_code == 200
    worker.forget_all()  # e.g. a rented machine that was deleted
    worker.available = False
    assert client.get(f"/api/jobs/{job['job_id']}/result").status_code == 200
    assert store.jobs[job["job_id"]].result_ref and worker.result_calls == 1


def _finished_but_not_saved(store, worker, job_id) -> None:
    worker.finish(job_id)
    store.save_job(store.get_job(job_id).model_copy(update={"status": JobStatus.succeeded}))


def test_result_worker_unavailable(client, store, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    _finished_but_not_saved(store, worker, job["job_id"])
    worker.available = False
    _assert_error(client.get(f"/api/jobs/{job['job_id']}/result"), 503, ErrorCode.worker_unavailable)


def test_result_lost_by_worker(client, store, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    _finished_but_not_saved(store, worker, job["job_id"])
    worker.forget_all()
    err = _assert_error(client.get(f"/api/jobs/{job['job_id']}/result"), 404, ErrorCode.worker_lost_job)
    assert err["hint"]


def test_malformed_worker_result_not_cached(client, store, worker):
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.finish(job["job_id"], {"kind": "generate", "oops": True})
    _assert_error(client.get(f"/api/jobs/{job['job_id']}/result"), 502, ErrorCode.internal)
    assert job["job_id"] not in store.results  # only its settings are saved


# ---------------------------------------------------------------------------
# Unexpected errors and entry point
# ---------------------------------------------------------------------------


def test_unexpected_error_is_500_with_error_shape(store, worker, registry):
    def boom(*_a, **_k):
        raise RuntimeError("disk on fire")

    store.list_experiments = boom
    client = TestClient(create_app(store, worker, registry), raise_server_exceptions=False)
    err = _assert_error(client.get("/api/experiments"), 500, ErrorCode.internal)
    assert "disk on fire" not in err["message"]


def test_default_registry_loaded(store, worker):
    client = TestClient(create_app(store, worker))
    assert client.get("/api/models").json()["models"]


def test_main_module_imports_without_storage_or_worker():
    import importlib

    mod = importlib.import_module("aimd.api.__main__")
    assert callable(mod.main)
    assert mod.DEFAULT_DB_URL == "sqlite:///data/aimd.db"
    assert mod.DEFAULT_WORKER_URL == "http://localhost:8001"


# ---------------------------------------------------------------------------
# Activation inspector (proxied to the worker)
# ---------------------------------------------------------------------------


def _capture_result() -> dict:
    return {"kind": "capture_activations", "storage_ref": "/worker/data/activations/x.parquet",
            "index": {"n_rows": 2}}


def _finished_capture(client, worker) -> str:
    exp = _create(client)
    job = _submit(client, exp["id"], kind="capture_activations")
    worker.finish(job["job_id"], _capture_result())
    return job["job_id"]


def test_activations_proxied_with_defaults(client, worker):
    job_id = _finished_capture(client, worker)
    r = client.get(f"/api/jobs/{job_id}/activations", params={"component": "mlp_out"})
    assert r.status_code == 200, r.text
    assert r.json()["layers"] == [0, 1] and "values" not in r.json()["rows"][0]
    assert worker.activation_calls[-1] == {"job_id": job_id, "component": "mlp_out", "layer": None,
                                           "positions": None, "summary": True}
    r = client.get(f"/api/jobs/{job_id}/activations", params={"component": "mlp_out", "layer": 1, "positions": "0,2"})
    assert r.status_code == 200 and r.json()["rows"][0]["values"] == [0.1, -0.9]
    assert worker.activation_calls[-1] == {"job_id": job_id, "component": "mlp_out", "layer": 1,
                                           "positions": [0, 2], "summary": False}
    client.get(f"/api/jobs/{job_id}/activations", params={"layer": 1, "summary": "true"})
    assert worker.activation_calls[-1]["summary"] is True
    assert worker.activation_calls[-1]["component"] == "resid_pre"


def test_activations_bad_query_is_400(client, worker):
    job_id = _finished_capture(client, worker)
    for params in ({"component": "nope"}, {"layer": "x"}, {"positions": "a"}):
        _assert_error(client.get(f"/api/jobs/{job_id}/activations", params=params), 400, ErrorCode.invalid_request)
    assert worker.activation_calls == []
    # the worker's own 400 (layer not captured) is relayed with its message and hint
    err = _assert_error(client.get(f"/api/jobs/{job_id}/activations", params={"layer": 5}),
                        400, ErrorCode.invalid_request)
    assert "Layer 5" in err["message"] and err["hint"] == "pick 0 or 1"


def test_activations_job_state_errors(client, worker):
    _assert_error(client.get("/api/jobs/nope/activations"), 404, ErrorCode.not_found)
    exp = _create(client)
    gen = _submit(client, exp["id"])
    worker.finish(gen["job_id"])
    _assert_error(client.get(f"/api/jobs/{gen['job_id']}/activations"), 409, ErrorCode.invalid_request)
    cap = _submit(client, exp["id"], kind="capture_activations")
    err = _assert_error(client.get(f"/api/jobs/{cap['job_id']}/activations"), 409, ErrorCode.invalid_request)
    assert "queued" in err["message"]
    worker.fail(cap["job_id"])
    err = _assert_error(client.get(f"/api/jobs/{cap['job_id']}/activations"), 409, ErrorCode.invalid_request)
    assert "Too big" in err["message"]
    assert worker.activation_calls == []


def test_activations_worker_unavailable_and_lost(client, worker):
    job_id = _finished_capture(client, worker)
    client.get(f"/api/jobs/{job_id}")  # succeeded in storage
    worker.available = False
    _assert_error(client.get(f"/api/jobs/{job_id}/activations"), 503, ErrorCode.worker_unavailable)
    worker.available = True
    worker.forget_all()
    _assert_error(client.get(f"/api/jobs/{job_id}/activations"), 404, ErrorCode.worker_lost_job)


def test_feature_quality_is_what_was_measured(client):
    found = client.get("/api/feature-quality").json()
    assert {"miss", "kl", "active", "never"} <= set(next(iter(found.values()))["average"])
    assert set(found) <= {t["id"] for t in client.get("/api/models").json()["transcoder_sets"]}
