"""Intervention jobs end to end: API -> HTTP worker client -> worker service -> fake runtime -> SQL store."""

from __future__ import annotations

import time

import httpx
import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app as create_api
from aimd.contracts import InterveneResult
from aimd.storage import SqlExperimentStore
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.server import create_app as create_worker

PROMPT = "The capital of France is"
LOAD = {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0", "dtype": "float32",
        "lazy_encoder": True, "lazy_decoder": True, "offload": "none"}


class AppTransport(httpx.BaseTransport):
    def __init__(self, app):
        self.tc = TestClient(app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self.tc.request(request.method, request.url.raw_path.decode(), content=request.read(),
                            headers={"content-type": request.headers.get("content-type", "application/json")})
        return httpx.Response(r.status_code, headers={"content-type": r.headers.get("content-type", "")},
                              content=r.content)


@pytest.fixture
def api(tmp_path):
    worker_app = create_worker(FakeRuntime(data_dir=tmp_path / "worker"))
    store = SqlExperimentStore(f"sqlite:///{(tmp_path / 'aimd.db').as_posix()}", tmp_path / "results")
    client = HttpWorkerClient("http://worker", transport=AppTransport(worker_app))
    yield TestClient(create_api(store, client))
    worker_app.state.manager.stop()


def _wait(api, job_id: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        info = api.get(f"/api/jobs/{job_id}").json()
        if info["status"] in ("succeeded", "failed", "cancelled"):
            return info
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


def _run(api, exp_id: str, params: dict) -> tuple[dict, dict | None]:
    r = api.post(f"/api/experiments/{exp_id}/jobs", json={"params": params})
    assert r.status_code == 202, r.text
    info = _wait(api, r.json()["job_id"])
    if info["status"] != "succeeded":
        return info, None
    res = api.get(f"/api/jobs/{info['job_id']}/result")
    assert res.status_code == 200, res.text
    return info, res.json()


def _experiment(api) -> str:
    r = api.post("/api/experiments", json={"prompt": PROMPT, "load": LOAD})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_intervene_through_api_is_saved_and_self_describing(api):
    exp = _experiment(api)
    ivs = [{"layer": 3, "position": 2, "feature": 7, "value": 0.0},
           {"layer": 3, "position": 4, "feature": 7, "value": 0.0}]
    info, res = _run(api, exp, {"kind": "intervene", "prompt": PROMPT, "interventions": ivs})
    assert info["job_type"] == "intervene" and info["status"] == "succeeded"
    out = InterveneResult.model_validate(res)
    assert out.freeze_attention is True
    assert out.baseline_top_k and out.modified_top_k and out.kl_divergence >= 0
    assert out.generated_text is None and out.generation is None
    assert [iv.model_dump(exclude_none=True) for iv in out.interventions] == ivs

    # Re-opening the experiment lists the job, and its result is served from storage.
    detail = api.get(f"/api/experiments/{exp}").json()
    assert [j["job_id"] for j in detail["jobs"] if j["job_type"] == "intervene"] == [info["job_id"]]
    again = api.get(f"/api/jobs/{info['job_id']}/result").json()
    assert again == res


def test_intervene_with_generation_echoes_settings(api):
    exp = _experiment(api)
    gen = {"max_new_tokens": 3, "temperature": 0.0, "top_p": 1.0, "seed": 0}
    info, res = _run(api, exp, {"kind": "intervene", "prompt": PROMPT, "freeze_attention": False, "generation": gen,
                                "interventions": [{"layer": 1, "position": 0, "feature": 2, "value": 5.0}]})
    out = InterveneResult.model_validate(res)
    assert out.freeze_attention is False
    assert out.generated_text
    assert out.generation is not None and out.generation.max_new_tokens == 3
    assert info["repro"]["generation"]["max_new_tokens"] == 3


def test_intervene_out_of_range_fails_with_plain_error(api):
    exp = _experiment(api)
    info, res = _run(api, exp, {"kind": "intervene", "prompt": PROMPT,
                                "interventions": [{"layer": 1, "position": 999, "feature": 2, "value": 0.0}]})
    assert res is None and info["status"] == "failed"
    assert info["error"]["code"] == "invalid_request"


def test_intervene_requires_an_intervention(api):
    exp = _experiment(api)
    r = api.post(f"/api/experiments/{exp}/jobs", json={"params": {"kind": "intervene", "prompt": PROMPT, "interventions": []}})
    assert r.status_code == 422


def test_old_results_without_echo_still_validate():
    out = InterveneResult.model_validate({"kind": "intervene", "freeze_attention": True, "baseline_top_k": [],
                                          "modified_top_k": [], "kl_divergence": 0.0})
    assert out.interventions == [] and out.generation is None
