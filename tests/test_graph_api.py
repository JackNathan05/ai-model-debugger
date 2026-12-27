"""Attribution graph endpoints: reserve split, neighbours paging, saved graph list, target picking."""

from __future__ import annotations

import pytest

from aimd.contracts import JobStatus, AttributeParams, ErrorCode, JobRequest, LoadConfig
from aimd.worker import JobFailure
from aimd.worker.fake_runtime import FakeRuntime, VOCAB, _vocab_id

from test_api import LOAD, PROMPT, _assert_error, _create, _submit  # noqa: F401  (fixtures below)
from test_api import client, registry, store, worker  # noqa: F401


def _fake_attr(params: AttributeParams | None = None) -> dict:
    rt = FakeRuntime(free_memory_gb=200.0, total_memory_gb=256.0)
    req = JobRequest(experiment_id="e", load=LoadConfig(**LOAD), params=params or AttributeParams(prompt=PROMPT))
    return rt.run("j", req, lambda *_: None).result.model_dump(mode="json")


def _finished_graph(client, worker, exp_id: str, result: dict) -> str:
    job = _submit(client, exp_id, kind="attribute")
    worker.finish(job["job_id"], result)
    return job["job_id"]


def test_reserve_is_split_from_result_and_served_by_neighbours(client, worker, store):
    exp = _create(client)
    raw = _fake_attr()
    assert raw["reserve"]["edges"]
    job_id = _finished_graph(client, worker, exp["id"], raw)

    body = client.get(f"/api/jobs/{job_id}/result").json()
    assert "reserve" not in body
    assert body["pruning"]["n_reserve_edges"] == len(raw["reserve"]["edges"])
    assert f"{job_id}.graph-reserve" in store.results

    shown = {(e["source"], e["target"]) for e in body["edges"]}
    names = [n["id"] for n in raw["reserve"]["nodes"]]
    # A node with hidden outgoing edges.
    src_idx = raw["reserve"]["edges"][0][0]
    node = names[src_idx]
    total = sum(1 for s, _, _ in raw["reserve"]["edges"] if s == src_idx)
    r = client.get(f"/api/jobs/{job_id}/graph/neighbours", params={"node": node, "direction": "out", "limit": 1})
    assert r.status_code == 200, r.text
    page = r.json()
    assert page["total"] == total and len(page["edges"]) == 1
    e = page["edges"][0]
    assert e["source"] == node and (e["source"], e["target"]) not in shown
    assert {n["id"] for n in page["nodes"]} == {e["target"]}
    # Paging: strongest first, no repeats.
    all_out = client.get(f"/api/jobs/{job_id}/graph/neighbours",
                         params={"node": node, "direction": "out", "limit": 200}).json()["edges"]
    weights = [abs(x["weight"]) for x in all_out]
    assert weights == sorted(weights, reverse=True)
    second = client.get(f"/api/jobs/{job_id}/graph/neighbours",
                        params={"node": node, "direction": "out", "limit": 1, "offset": 1}).json()["edges"]
    assert second == all_out[1:2]
    # Incoming edges of a hidden feature include its token.
    hidden = next(n for n in raw["reserve"]["nodes"] if n["kind"] == "feature" and n["id"] not in {x["id"] for x in body["nodes"]})
    ins = client.get(f"/api/jobs/{job_id}/graph/neighbours", params={"node": hidden["id"], "direction": "in"}).json()
    assert any(x["source"] == f"t:P{hidden['position']}" for x in ins["edges"])
    # Unknown node: nothing hidden.
    assert client.get(f"/api/jobs/{job_id}/graph/neighbours", params={"node": "f:L0:P0:1"}).json()["total"] == 0


def test_neighbours_errors(client, worker, store):
    exp = _create(client)
    _assert_error(client.get("/api/jobs/nope/graph/neighbours", params={"node": "x"}), 404, ErrorCode.not_found)
    gen = _submit(client, exp["id"])
    _assert_error(client.get(f"/api/jobs/{gen['job_id']}/graph/neighbours", params={"node": "x"}), 409,
                  ErrorCode.invalid_request)
    # Not loaded yet.
    raw = _fake_attr()
    job_id = _finished_graph(client, worker, exp["id"], raw)
    _assert_error(client.get(f"/api/jobs/{job_id}/graph/neighbours", params={"node": "x"}), 409,
                  ErrorCode.invalid_request)
    # An old graph without a reserve.
    old = dict(raw)
    old.pop("reserve")
    old_id = _finished_graph(client, worker, exp["id"], old)
    assert client.get(f"/api/jobs/{old_id}/result").status_code == 200
    err = _assert_error(client.get(f"/api/jobs/{old_id}/graph/neighbours", params={"node": "x"}), 404,
                        ErrorCode.not_found)
    assert "Rebuild" in err["hint"]
    r = client.get(f"/api/jobs/{job_id}/graph/neighbours", params={"node": "x", "direction": "sideways"})
    assert r.status_code in (400, 422)


def test_list_graphs_shows_targets(client, worker, store):  # noqa: F811
    exp = _create(client)
    auto = _finished_graph(client, worker, exp["id"], _fake_attr())
    chosen_raw = _fake_attr(AttributeParams(prompt=PROMPT, target_tokens=[" Austin"]))
    chosen = _finished_graph(client, worker, exp["id"], chosen_raw)
    unloaded = _finished_graph(client, worker, exp["id"], _fake_attr())
    for j in (auto, chosen):
        client.get(f"/api/jobs/{j}/result")
    # The third job finished, but its result was not saved (the worker went away in between).
    store.save_job(store.get_job(unloaded).model_copy(update={"status": JobStatus.succeeded}))
    graphs = client.get(f"/api/experiments/{exp['id']}/graphs").json()
    by_id = {g["job_id"]: g for g in graphs}
    assert set(by_id) == {auto, chosen, unloaded}
    assert by_id[chosen]["target_mode"] == "chosen"
    assert [t["token"] for t in by_id[chosen]["targets"]] == [" Austin"]
    assert by_id[auto]["target_mode"] == "auto" and by_id[auto]["has_reserve"] is True
    assert by_id[unloaded]["targets"] is None
    _assert_error(client.get("/api/experiments/nope/graphs"), 404, ErrorCode.not_found)


def test_fake_runtime_target_rules():
    ids = [_vocab_id(VOCAB[3], 151936)]
    out = _fake_attr(AttributeParams(prompt=PROMPT, target_token_ids=ids, target_tokens=[" Dallas"]))
    assert [t["token"] for t in out["logit_targets"]] == [VOCAB[3], " Dallas"]
    assert out["pruning"]["target_mode"] == "chosen"
    assert {n["id"] for n in out["nodes"] if n["kind"] == "logit"} == {f"l:{t['token_id']}" for t in out["logit_targets"]}
    with pytest.raises(JobFailure) as e:
        _fake_attr(AttributeParams(prompt=PROMPT, target_tokens=[" New York"]))
    assert "not a single token" in e.value.error.message
