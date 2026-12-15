"""Worker service tests: fake runtime, no GPU, no torch required."""

from __future__ import annotations

import sys
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from aimd import activations as act
from aimd.contracts import (
    AttributeParams,
    AttributeResult,
    CaptureActivationsParams,
    CaptureActivationsResult,
    ExtractFeaturesParams,
    ExtractFeaturesResult,
    FeatureIntervention,
    FitCheckRequest,
    GenerateParams,
    GenerateResult,
    InterveneParams,
    InterveneResult,
    JobInfo,
    JobRequest,
    JobStatus,
    LoadConfig,
    WorkerCapabilities,
)
from aimd.ports import NotFoundError, WorkerClient, WorkerUnavailableError
from aimd.registry import DType
from aimd.worker import JobFailure, RunOutcome
from aimd.worker.client import HttpWorkerClient, WorkerRequestError
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.server import create_app
from aimd.worker.service import JobManager

QWEN = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0",
                  dtype=DType.float32, lazy_encoder=True, lazy_decoder=True)
PROMPT = "The capital of France is"


@pytest.fixture
def runtime(tmp_path):
    return FakeRuntime(data_dir=tmp_path)


@pytest.fixture
def app(runtime):
    app = create_app(runtime)
    yield app
    app.state.manager.stop()


@pytest.fixture
def http(app):
    return TestClient(app)


@pytest.fixture
def client(app):
    return HttpWorkerClient("http://worker", transport=AppTransport(app))


class AppTransport(httpx.BaseTransport):
    """Sync httpx transport that forwards to the ASGI app (httpx.ASGITransport is async-only)."""

    def __init__(self, app):
        self.tc = TestClient(app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self.tc.request(request.method, request.url.raw_path.decode(), content=request.read(),
                            headers={"content-type": request.headers.get("content-type", "application/json")})
        return httpx.Response(r.status_code, headers={"content-type": r.headers.get("content-type", "")},
                              content=r.content)


def req(params, load=QWEN, token_ids=None, exp="exp-1") -> dict:
    return JobRequest(experiment_id=exp, load=load, params=params, input_token_ids=token_ids).model_dump(mode="json")


def wait(http, job_id, timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = http.get(f"/jobs/{job_id}").json()
        if info["status"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish: {info}")


def run_job(http, params, **kw) -> tuple[dict, dict]:
    r = http.post("/jobs", json=req(params, **kw))
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "queued"
    info = wait(http, r.json()["job_id"])
    assert info["status"] == "succeeded", info
    res = http.get(f"/jobs/{info['job_id']}/result")
    assert res.status_code == 200
    return info, res.json()


# ---------------------------------------------------------------------------- basic endpoints


def test_dry_run_path_does_not_import_torch():
    import subprocess

    code = ("import sys, aimd.worker.server, aimd.worker.client, aimd.worker.fake_runtime;"
            "from aimd.worker.server import create_app; from aimd.worker.fake_runtime import FakeRuntime;"
            "create_app(FakeRuntime()); assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_health(http):
    assert http.get("/health").json() == {"status": "ok"}


def test_capabilities(http):
    r = http.get("/capabilities")
    assert r.status_code == 200
    caps = WorkerCapabilities.model_validate(r.json())
    assert caps.free_memory_gb > 0 and caps.loaded_model_id is None


def test_fit_check(http):
    r = http.post("/fit-check", json=FitCheckRequest(load=QWEN).model_dump(mode="json"))
    assert r.status_code == 200
    assert r.json()["fits"] is True


def test_fit_check_unknown_model(http):
    bad = QWEN.model_copy(update={"model_id": "gpt-5"})
    r = http.post("/fit-check", json=FitCheckRequest(load=bad).model_dump(mode="json"))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_model"


def test_submit_incompatible_assets(http):
    bad = QWEN.model_copy(update={"transcoder_set_id": "gemma-scope-plt-16k"})
    r = http.post("/jobs", json=req(GenerateParams(prompt=PROMPT), load=bad))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "incompatible_assets"


def test_invalid_body_is_422_with_error_body(http):
    r = http.post("/jobs", json={"experiment_id": "x"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------- every job type


def test_generate(http):
    info, res = run_job(http, GenerateParams(prompt=PROMPT))
    out = GenerateResult.model_validate(res)
    assert out.output_token_ids and out.next_token_top_k
    repro = JobInfo.model_validate(info).repro
    assert repro is not None and repro.model_revision and repro.transcoder_revision
    assert repro.input_token_ids[0] == 0 and len(repro.input_token_ids) == 6  # BOS + 5 words
    assert info["progress"] == 1.0 and info["started_at"] and info["finished_at"]


def test_capture_activations(http, tmp_path):
    _, res = run_job(http, CaptureActivationsParams(prompt=PROMPT, layers=[0, 3]))
    out = CaptureActivationsResult.model_validate(res)
    assert out.storage_ref.startswith(tmp_path.as_posix())
    assert out.index["n_rows"] > 0
    arr = act.read(out.storage_ref, component=act.ActivationComponent.resid_pre, layer=3)
    assert arr.shape[0] == 6


def test_extract_features(http):
    _, res = run_job(http, ExtractFeaturesParams(prompt=PROMPT, layers=[1, 2], top_k_per_position=2))
    out = ExtractFeaturesResult.model_validate(res)
    assert {f.layer for f in out.features} == {1, 2}


def test_attribute(http):
    _, res = run_job(http, AttributeParams(prompt=PROMPT))
    out = AttributeResult.model_validate(res)
    ids = {n.id for n in out.nodes}
    assert all(e.source in ids and e.target in ids for e in out.edges)
    assert {n.kind for n in out.nodes} == {"feature", "error", "token", "logit"}
    assert out.pruning


def test_intervene(http):
    p = InterveneParams(prompt=PROMPT, interventions=[FeatureIntervention(layer=20, position=5, feature=7, value=0)])
    _, res = run_job(http, p)
    out = InterveneResult.model_validate(res)
    assert out.freeze_attention and out.kl_divergence >= 0 and out.baseline_top_k and out.modified_top_k


def test_intervene_out_of_range_fails(http):
    p = InterveneParams(prompt=PROMPT, interventions=[FeatureIntervention(layer=20, position=99, feature=7, value=0)])
    r = http.post("/jobs", json=req(p))
    info = wait(http, r.json()["job_id"])
    assert info["status"] == "failed" and info["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------- tokenization


def test_token_ids_passed_through(http, runtime):
    ids = [151643, 785, 6722, 315, 9625, 374]
    info, res = run_job(http, AttributeParams(prompt="something else entirely"), token_ids=ids)
    assert runtime.last_tokens == ids
    assert info["repro"]["input_token_ids"] == ids
    assert len(res["input_tokens"]) == len(ids)


def test_first_job_ids_reused_give_same_tokens(http, runtime):
    info, _ = run_job(http, GenerateParams(prompt=PROMPT))
    ids = info["repro"]["input_token_ids"]
    info2, _ = run_job(http, InterveneParams(prompt="ignored", interventions=[
        FeatureIntervention(layer=0, position=len(ids) - 1, feature=1, value=0)]), token_ids=ids)
    assert info2["repro"]["input_token_ids"] == ids == runtime.last_tokens


def test_token_ids_out_of_vocab_fail(http):
    r = http.post("/jobs", json=req(GenerateParams(prompt=PROMPT), token_ids=[10**9]))
    info = wait(http, r.json()["job_id"])
    assert info["status"] == "failed" and info["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------- lifecycle / errors


def test_does_not_fit(tmp_path):
    app = create_app(FakeRuntime(data_dir=tmp_path, free_memory_gb=1.0))
    http = TestClient(app)
    r = http.post("/jobs", json=req(AttributeParams(prompt=PROMPT)))
    info = wait(http, r.json()["job_id"])
    assert info["status"] == "failed"
    assert info["error"]["code"] == "does_not_fit"
    assert info["error"]["hint"]
    app.state.manager.stop()


def test_oom_and_internal_errors(http):
    r = http.post("/jobs", json=req(GenerateParams(prompt="x __oom__")))
    info = wait(http, r.json()["job_id"])
    assert info["error"]["code"] == "out_of_memory"
    r = http.post("/jobs", json=req(GenerateParams(prompt="x __boom__")))
    info = wait(http, r.json()["job_id"])
    assert info["error"]["code"] == "internal"
    # worker thread survives
    run_job(http, GenerateParams(prompt=PROMPT))


def test_result_of_failed_job_is_409_with_job_error(http):
    r = http.post("/jobs", json=req(GenerateParams(prompt="x __oom__")))
    job_id = r.json()["job_id"]
    wait(http, job_id)
    res = http.get(f"/jobs/{job_id}/result")
    assert res.status_code == 409 and res.json()["error"]["code"] == "out_of_memory"


def test_404s(http):
    for method, path in [("GET", "/jobs/nope"), ("GET", "/jobs/nope/result"), ("POST", "/jobs/nope/cancel")]:
        r = http.request(method, path)
        assert r.status_code == 404, path
        assert "error" in r.json()


class BlockingRuntime(FakeRuntime):
    """Holds each job until released, so queued / running states can be observed."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.release = threading.Event()
        self.started = threading.Event()

    def run(self, job_id, request, progress) -> RunOutcome:
        self.started.set()
        progress(0.5, "blocked")
        assert self.release.wait(10)
        return super().run(job_id, request, progress)


def test_lifecycle_queue_cancel_and_409(tmp_path):
    rt = BlockingRuntime(data_dir=tmp_path)
    app = create_app(rt)
    http = TestClient(app)
    first = http.post("/jobs", json=req(GenerateParams(prompt=PROMPT))).json()["job_id"]
    second = http.post("/jobs", json=req(GenerateParams(prompt=PROMPT))).json()["job_id"]
    assert rt.started.wait(5)
    running = http.get(f"/jobs/{first}").json()
    assert running["status"] == "running" and running["progress"] == 0.5
    assert http.get(f"/jobs/{second}").json()["status"] == "queued"  # one at a time

    # result of an unfinished job: 409
    r = http.get(f"/jobs/{first}/result")
    assert r.status_code == 409 and r.json()["error"]["code"] == "invalid_request"
    # running job cannot be cancelled
    assert http.post(f"/jobs/{first}/cancel").status_code == 409
    # queued job can
    c = http.post(f"/jobs/{second}/cancel")
    assert c.status_code == 200 and c.json()["status"] == "cancelled"

    rt.release.set()
    assert wait(http, first)["status"] == "succeeded"
    time.sleep(0.05)
    assert http.get(f"/jobs/{second}").json()["status"] == "cancelled"
    assert http.get(f"/jobs/{second}/result").status_code == 409
    # cancel on finished job is a no-op
    assert http.post(f"/jobs/{first}/cancel").json()["status"] == "succeeded"
    app.state.manager.stop()


def test_model_stays_resident_and_reloads_on_change(http, runtime):
    run_job(http, GenerateParams(prompt=PROMPT))
    run_job(http, GenerateParams(prompt=PROMPT))
    assert runtime.load_count == 1
    caps = http.get("/capabilities").json()
    assert caps["loaded_model_id"] == "qwen3-0.6b"
    run_job(http, GenerateParams(prompt=PROMPT), load=QWEN.model_copy(update={"dtype": DType.float16}))
    assert runtime.load_count == 2


def test_job_manager_direct():
    class Boom:
        registry = None

        def run(self, job_id, request, progress):
            raise JobFailure(code="invalid_request", message="nope")

    m = JobManager(Boom())
    info = m.submit(JobRequest(experiment_id="e", load=QWEN, params=GenerateParams(prompt="x")))
    deadline = time.monotonic() + 5
    while m.get(info.job_id).status not in (JobStatus.failed,) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert m.get(info.job_id).error.message == "nope"
    m.stop()


# ---------------------------------------------------------------------------- client


def test_client_implements_protocol(client):
    assert isinstance(client, WorkerClient)


def test_client_round_trip(client):
    caps = client.capabilities()
    assert caps.worker_id == "fake-worker"
    assert client.fit_check(FitCheckRequest(load=QWEN)).fits
    info = client.submit(JobRequest(experiment_id="e", load=QWEN, params=GenerateParams(prompt=PROMPT)))
    assert info.status is JobStatus.queued
    deadline = time.monotonic() + 10
    while client.status(info.job_id).status is not JobStatus.succeeded:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    res = client.result(info.job_id)
    assert res["kind"] == "generate"
    assert client.cancel(info.job_id).status is JobStatus.succeeded


def test_client_errors(client):
    with pytest.raises(NotFoundError):
        client.status("missing")
    with pytest.raises(NotFoundError):
        client.result("missing")
    bad = QWEN.model_copy(update={"model_id": "nope"})
    with pytest.raises(WorkerRequestError) as ei:
        client.fit_check(FitCheckRequest(load=bad))
    assert ei.value.error.code.value == "unsupported_model"


def test_client_unavailable():
    c = HttpWorkerClient("http://127.0.0.1:9", timeout=1.0)
    with pytest.raises(WorkerUnavailableError):
        c.capabilities()


def test_dry_run_env(monkeypatch, tmp_path):
    from aimd.worker import server

    monkeypatch.setenv("WORKER_DRY_RUN", "1")
    assert isinstance(server.default_runtime(), FakeRuntime)


# ---------------------------------------------------------------------------- activation inspector


def _capture_job(http, **kw) -> str:
    info, _ = run_job(http, CaptureActivationsParams(prompt=PROMPT, **kw))
    return info["job_id"]


def test_activations_all_layers_summary(http):
    job_id = _capture_job(http)
    r = http.get(f"/jobs/{job_id}/activations", params={"component": "resid_pre"})
    assert r.status_code == 200, r.text
    body = r.json()
    n_layers = len(body["layers"])
    assert body["component"] == "resid_pre" and n_layers > 1 and body["layers"] == sorted(body["layers"])
    assert len(body["tokens"]) == 6 and body["tokens"][0] == "<|bos|>"
    assert len(body["rows"]) == n_layers * 6
    row = body["rows"][0]
    assert set(row) == {"layer", "position", "token", "norm", "mean", "std", "top"}  # summary: no values
    assert len(row["top"]) == 16
    mags = [abs(t["value"]) for t in row["top"]]
    assert mags == sorted(mags, reverse=True)


def test_activations_single_layer_values_match_parquet(http):
    job_id = _capture_job(http, layers=[0, 3])
    r = http.get(f"/jobs/{job_id}/activations", params={"component": "mlp_out", "layer": 3, "positions": "1,4"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["layers"] == [0, 3]
    assert [(x["layer"], x["position"]) for x in body["rows"]] == [(3, 1), (3, 4)]
    assert body["rows"][0]["token"] == body["tokens"][1]
    ref = http.get(f"/jobs/{job_id}/result").json()["storage_ref"]
    import numpy as np
    arr = act.read(ref, component=act.ActivationComponent.mlp_out, layer=3, positions=[1, 4])
    vals = np.asarray(body["rows"][1]["values"], dtype=np.float32)  # layer given: values by default
    assert np.allclose(vals, arr[1])
    assert body["rows"][1]["norm"] == pytest.approx(float(np.linalg.norm(arr[1])), rel=1e-5)
    assert body["rows"][1]["mean"] == pytest.approx(float(arr[1].mean()), abs=1e-6)
    # summary=true drops the raw values
    r = http.get(f"/jobs/{job_id}/activations", params={"component": "mlp_out", "layer": 3, "summary": "true"})
    assert "values" not in r.json()["rows"][0] and len(r.json()["rows"]) == 6


def test_activations_errors(http):
    job_id = _capture_job(http, layers=[0, 1], components=["resid_pre"])
    for params in ({"component": "nope"}, {"component": "attn_out"}, {"layer": 9}, {"layer": "x"},
                   {"positions": "1,a"}, {"positions": "99"}):
        r = http.get(f"/jobs/{job_id}/activations", params=params)
        assert r.status_code == 400, (params, r.text)
        assert r.json()["error"]["code"] == "invalid_request" and r.json()["error"]["message"]
    r = http.get("/jobs/missing/activations")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    gen, _ = run_job(http, GenerateParams(prompt=PROMPT))
    r = http.get(f"/jobs/{gen['job_id']}/activations")
    assert r.status_code == 409 and r.json()["error"]["code"] == "invalid_request"
    r = http.post("/jobs", json=req(CaptureActivationsParams(prompt="x __oom__")))
    failed = r.json()["job_id"]
    wait(http, failed)
    assert http.get(f"/jobs/{failed}/activations").status_code == 409


def test_client_activations(client, http):
    job_id = _capture_job(http, layers=[2])
    body = client.activations(job_id, "attn_out")
    assert body["layers"] == [2] and "values" not in body["rows"][0]
    body = client.activations(job_id, "attn_out", layer=2, positions=[0], summary=False)
    assert len(body["rows"]) == 1 and len(body["rows"][0]["values"]) == 16
    with pytest.raises(NotFoundError):
        client.activations("missing", "resid_pre")
    with pytest.raises(WorkerRequestError) as ei:
        client.activations(job_id, "resid_pre", layer=7)
    assert ei.value.status_code == 400 and ei.value.error.code.value == "invalid_request"


def test_activations_survive_worker_restart(tmp_path):
    """A capture file on disk stays inspectable after the in-memory job record is gone."""
    import time
    from fastapi.testclient import TestClient
    from aimd.worker.fake_runtime import FakeRuntime
    from aimd.worker.server import create_app

    rt = FakeRuntime(data_dir=tmp_path)
    c1 = TestClient(create_app(runtime=rt))
    body = {"experiment_id": "e1",
            "load": {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0",
                     "lazy_encoder": True, "lazy_decoder": True},
            "params": {"kind": "capture_activations", "prompt": "The capital of France is"}}
    job_id = c1.post("/jobs", json=body).json()["job_id"]
    for _ in range(200):
        if c1.get(f"/jobs/{job_id}").json()["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    before = c1.get(f"/jobs/{job_id}/activations").json()

    c2 = TestClient(create_app(runtime=FakeRuntime(data_dir=tmp_path)))  # "restarted" worker
    assert c2.get(f"/jobs/{job_id}").status_code == 404
    after = c2.get(f"/jobs/{job_id}/activations")
    assert after.status_code == 200, after.text
    assert after.json() == before
    # Unknown or unsafe ids are still 404, never a path lookup outside the data dir.
    assert c2.get("/jobs/nope/activations").status_code == 404
    assert c2.get("/jobs/..%2F..%2Fsecret/activations").status_code == 404
