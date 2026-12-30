"""Circuit discovery (ADR-008): the engine on small graphs with known answers, whole-circuit controls,
and the full path through worker, API and report on the fake runtime."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app as create_api
from aimd.contracts import AppliedIntervention, CircuitParams, FeatureIntervention, FeatureRef, TokenProb
from aimd.dictionary import set_dir
from aimd.registry import CheckStatus, load_registry
from aimd.storage import SqlExperimentStore
from aimd.worker import JobFailure
from aimd.worker.circuits import CircuitGraph, find_circuit, influence, strongest_paths, traceable
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.interventions import pick_circuit_controls
from aimd.worker.server import create_app as create_worker

from test_intervention import AppTransport, LOAD, _run

SET_ID = "qwen3-0.6b-plt-lowl0"
PROMPT = "The capital of France is"


# --- engine ------------------------------------------------------------------------------


def graph(edges: dict, features: list[tuple[int, int, int]], n_pos=2, targets=((7, 0.8),)) -> CircuitGraph:
    """edges: {(target, source): weight} with names 'f0', 'e0', 't0', 'o0'."""
    n_layers = 3
    nf, ne = len(features), n_layers * n_pos
    start = {"f": 0, "e": nf, "t": nf + ne, "o": nf + ne + n_pos}
    n = nf + ne + n_pos + len(targets)
    a = np.zeros((n, n), dtype=np.float32)
    for (t, s), w in edges.items():
        a[start[t[0]] + int(t[1:]), start[s[0]] + int(s[1:])] = w
    return CircuitGraph(adjacency=a, features=np.array(features), activations=np.arange(1.0, nf + 1), n_errors=ne,
                        n_pos=n_pos, targets=[TokenProb(token=f" t{i}", token_id=i, prob=p) for i, p in targets])


@pytest.fixture
def g() -> CircuitGraph:
    # output = 50% f0, 25% f1 (negative), 15% t1 directly, 10% error. f0 = 80% t0, 20% error. f1 = f2 = t1.
    return graph({("o0", "f0"): 5, ("o0", "f1"): -2.5, ("o0", "t1"): 1.5, ("o0", "e0"): 1,
                  ("f0", "t0"): 8, ("f0", "e1"): 2, ("f1", "f2"): 3, ("f2", "t1"): 1},
                 [(1, 0, 11), (2, 1, 22), (0, 1, 33), (0, 0, 44)])


def params(**kw) -> CircuitParams:
    return CircuitParams(prompt="x", graph_job_id="g", **kw)


def test_shares_match_a_hand_worked_graph(g):
    out = g.output(None)
    inf = influence(g, out)
    assert inf[:4] == pytest.approx([0.5, 0.25, 0.25, 0])
    assert traceable(g)[:3] == pytest.approx([0.8, 1, 1])
    r = find_circuit(g, params())
    explained = 0.4 + 0.25 + 0.15  # t0 through f0, t1 through f2 and f1, t1 directly
    assert [f.id for f in r.features] == ["f:L1:P0:11", "f:L0:P1:33", "f:L2:P1:22"]  # f3 carries nothing: left out
    assert r.features[0].importance == pytest.approx(0.4 / explained)
    assert r.share_carried == pytest.approx(1)
    assert r.share_direct == pytest.approx(0.15 / explained)
    assert r.share_unexplained == pytest.approx(0.2)
    # Every pathway is listed, the direct one and the one that pushes the output down included.
    assert [(p.nodes, round(p.share, 4), p.sign, p.n_features) for p in r.pathways] == [
        (["t:P0", "f:L1:P0:11", "l:7"], 0.5, 1, 1),
        (["t:P1", "f:L0:P1:33", "f:L2:P1:22", "l:7"], 0.3125, -1, 2),
        (["t:P1", "l:7"], 0.1875, 1, 0)]
    assert r.pathways[1].weights == [1, 3, -2.5]
    assert [p.in_circuit for p in r.pathways] == [True, True, False]
    assert {f.id: f.net < 0 for f in r.features} == {"f:L1:P0:11": False, "f:L0:P1:33": True, "f:L2:P1:22": True}


def test_smaller_circuit_carries_less_and_ties_break_by_layer(g):
    r = find_circuit(g, params(size=2))
    # f1 and f2 carry the same; the lower layer wins, and alone it connects to nothing.
    assert [f.feature for f in r.features] == [11, 33]
    assert r.share_carried == pytest.approx((0.4 + 0.15) / 0.8)


def test_leaving_features_out(g):
    r = find_circuit(g, params(broad=[FeatureRef(layer=1, feature=11)]))
    assert r.features[0].broad is True and r.n_broad == 1
    r = find_circuit(g, params(broad=[FeatureRef(layer=1, feature=11)], exclude_broad=True))
    assert [f.feature for f in r.features] == [33, 22] and r.share_carried == pytest.approx(0.5)
    r = find_circuit(g, params(exclude=[FeatureRef(layer=1, feature=11)]))
    assert 11 not in [f.feature for f in r.features] and r.n_broad is None
    with pytest.raises(JobFailure, match="left out"):
        find_circuit(g, params(exclude=[FeatureRef(layer=a, feature=f) for a, _, f in g.features.tolist()]))
    with pytest.raises(JobFailure, match="does not explain"):
        find_circuit(g, params(target_token_id=99))


def test_no_route_through_features_is_a_plain_error():
    with pytest.raises(JobFailure, match="no circuit to find"):
        find_circuit(graph({("o0", "e0"): 1}, [(0, 0, 1)]), params())


def test_same_word_features_with_similar_connections_are_grouped():
    g = graph({("o0", "f0"): 3, ("o0", "f1"): 2, ("o0", "f2"): 2, ("f0", "t0"): 1, ("f1", "t0"): 1, ("f2", "t1"): 1},
              [(1, 0, 1), (1, 0, 2), (1, 1, 3)])
    r = find_circuit(g, params())
    assert [x.members for x in r.groups] == [["f:L1:P0:1", "f:L1:P0:2"], ["f:L1:P1:3"]]
    assert r.groups[0].importance == pytest.approx(5 / 7)
    # In a chain the second carries what the first does: counted once.
    chain = graph({("o0", "f1"): 1, ("f1", "f0"): 1, ("f0", "t0"): 1}, [(0, 0, 1), (1, 0, 2)])
    groups = find_circuit(chain, params()).groups
    assert all(x.importance == pytest.approx(1) for x in groups)


def test_strongest_paths_match_brute_force():
    rng = np.random.default_rng(0)
    nf = 9
    edges = {(f"f{t}", f"f{s}"): rng.normal() for t in range(nf) for s in range(t) if rng.random() < 0.5}
    edges |= {(f"f{t}", f"t{p}"): rng.normal() for t in range(nf) for p in range(2)}
    edges |= {("o0", f"f{s}"): rng.normal() for s in range(nf)} | {("o0", "e0"): 1.0, ("o0", "t0"): 0.1}
    g = graph(edges, [(0, 0, i) for i in range(nf)])
    out, every = g.output(None), []

    def walk(node, weight, path):
        for s in np.nonzero(g.weights[node])[0].tolist():
            if s in range(g.tokens.start, g.tokens.stop):
                every.append((weight * g.weights[node, s], (*path, s)))
            elif s < nf:
                walk(s, weight * g.weights[node, s], (*path, s))

    walk(out, 1.0, (out,))
    want = sorted(every, reverse=True)[:12]
    got = strongest_paths(g, out, 12)
    assert [p for _, p in got] == [p for _, p in want]
    assert sum(w for w, _ in every) == pytest.approx(float(influence(g, out)[g.tokens].sum()), rel=1e-4)


# --- controls for whole circuits -----------------------------------------------------------


def applied(*feats) -> list[AppliedIntervention]:
    return [AppliedIntervention(intervention=FeatureIntervention(layer=a, position=p, feature=f, value=0, op="suppress"),
                                original_activation=v, location="") for a, p, f, v in feats]


def test_circuit_controls_prefer_similar_features_of_the_same_layer():
    circuit = applied((3, 1, 1, 10.0), (3, 2, 2, 5.0), (4, 1, 3, 2.0))
    pool = {(layer, pos): {100 * pos + i: 0.5 * (i + 1) for i in range(30)} | {1: 10.0, 2: 5.0, 3: 2.0}
            for layer in (3, 4) for pos in (1, 2, 3)}
    args = (circuit, lambda a, p: pool.get((a, p), {}), 10, 0, range(1, 4), [3, 4])
    plans, quality, note = pick_circuit_controls(*args)
    assert len(plans) == 10 and note is None
    members = {(3, 1, 1), (3, 2, 2), (4, 1, 3)}
    sets = [frozenset((i.layer, i.position, i.feature) for i in p.interventions) for p in plans]
    assert len(set(sets)) == 10
    assert all(len(s) == 3 and not s & members for s in sets)
    assert quality.same_layer == 1 and quality.within_half == 1
    assert plans == pick_circuit_controls(*args)[0]  # same seed, same controls


def test_circuit_controls_loosen_instead_of_giving_up():
    circuit = applied((3, 1, 1, 100.0))  # nothing within 50%, and layer 3 has nothing else
    plans, quality, _ = pick_circuit_controls(circuit, lambda a, p: {9 + i: 1.0 + i for i in range(12)} if a == 5 else {1: 100.0},
                                              5, 0, [1], [3, 5])
    assert len(plans) == 5 and quality.within_half == 0 and quality.same_layer == 0
    plans, quality, note = pick_circuit_controls(circuit, lambda a, p: {1: 100.0}, 5, 0, [1], [3])
    assert plans == [] and quality is None and "too few" in note


# --- through worker, API and report ---------------------------------------------------------


@pytest.fixture
def api(tmp_path):
    reg = load_registry()
    reg.transcoder_set(SET_ID).check = CheckStatus.checked  # these tests are about the rules, not about which models passed the check
    d = set_dir(tmp_path / "dictionary", SET_ID, reg.transcoder_set(SET_ID).revision)
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"corpus": {"n_contexts": 10, "ctx_len": 128}}))
    for layer in range(28):
        ids = list(range(163840))[::101]
        pq.write_table(pa.table({"feature": ids, "max_activation": [9.0] * len(ids), "frequency": [0.5] * len(ids)}),
                       d / f"stats_{layer}.parquet")
    transport = AppTransport(create_worker(FakeRuntime(free_memory_gb=200.0, total_memory_gb=256.0)))
    store = SqlExperimentStore(f"sqlite:///{(tmp_path / 'app.db').as_posix()}", tmp_path / "results")
    with TestClient(create_api(store, HttpWorkerClient("http://worker", transport=transport), reg,
                               dictionary_root=tmp_path / "dictionary")) as c:
        yield c


def _experiment(api, prompt=PROMPT) -> str:
    return api.post("/api/experiments", json={"prompt": prompt, "load": LOAD}).json()["id"]


def _circuit(api, exp: str, prompt=PROMPT, **kw) -> tuple[dict, dict | None, dict]:
    job, attr = _run(api, exp, {"kind": "attribute", "prompt": prompt})
    cjob, circuit = _run(api, exp, {"kind": "circuit", "prompt": prompt, "graph_job_id": job["job_id"], **kw})
    return cjob, circuit, attr


def _off(circuit: dict) -> list[dict]:
    return [{"layer": f["layer"], "position": f["position"], "feature": f["feature"], "op": "suppress"}
            for f in circuit["features"]]


def test_find_test_and_report_a_circuit(api):
    exp = _experiment(api)
    job, circuit, attr = _circuit(api, exp, size=5)
    assert job["status"] == "succeeded", job
    assert circuit["input_tokens"] == attr["input_tokens"] and len(circuit["features"]) == 5
    assert circuit["target"] == max(attr["logit_targets"], key=lambda t: t["prob"])
    assert circuit["n_broad"] is not None and 0 < circuit["share_carried"] <= 1
    listed = api.get(f"/api/experiments/{exp}/circuits").json()
    assert [(c["job_id"], c["evidence_level"]) for c in listed["circuits"]] == [(job["job_id"], None)]

    _, test = _run(api, exp, {"kind": "intervene", "prompt": PROMPT, "interventions": _off(circuit),
                              "modes": ["free"], "controls": 10, "circuit_job_id": job["job_id"],
                              "control_match": "close"})
    assert test["control_match"] == "loose" and test["circuit_job_id"] == job["job_id"]
    assert len(test["controls"]) == 10 and test["control_quality"]["same_layer"] > 0
    assert test["target_token"]["token_id"] == circuit["target"]["token_id"]
    assert test["evidence"]["controls_run"] == 10
    assert api.get(f"/api/experiments/{exp}/circuits").json()["circuits"][0]["evidence_level"] == test["evidence"]["level"]

    report = api.get(f"/api/experiments/{exp}/report?format=md").text
    assert "Candidate circuits" in report and "a whole circuit switched off (5 features)" in report
    assert "Random sets" in report


def test_alternative_uses_none_of_the_first_circuits_features(api):
    exp = _experiment(api)
    _, first, _ = _circuit(api, exp, size=4)
    used = [{"layer": f["layer"], "feature": f["feature"]} for f in first["features"]]
    job, second = _run(api, exp, {"kind": "circuit", "prompt": PROMPT, "graph_job_id": first["graph_job_id"],
                                  "size": 4, "exclude": used})
    assert job["status"] == "succeeded"
    assert not {(f["layer"], f["feature"]) for f in second["features"]} & {(u["layer"], u["feature"]) for u in used}
    assert api.get(f"/api/experiments/{exp}/circuits").json()["circuits"][0]["is_alternative"] is True


def test_only_the_exact_circuit_gets_the_looser_controls(api):
    exp = _experiment(api)
    job, circuit, _ = _circuit(api, exp, size=3)
    body = {"kind": "intervene", "prompt": PROMPT, "controls": 10, "circuit_job_id": job["job_id"]}
    url = f"/api/experiments/{exp}/jobs"
    for ivs in (_off(circuit)[:2], [{**i, "op": "scale", "scale": 2} for i in _off(circuit)],
                [*_off(circuit), _off(circuit)[0]]):
        r = api.post(url, json={"params": {**body, "interventions": ivs}})
        assert r.status_code == 400 and "exactly the features" in r.json()["error"]["message"]
    other = _experiment(api, "Paris is in")
    r = api.post(f"/api/experiments/{other}/jobs", json={"params": {**body, "prompt": "Paris is in", "interventions": _off(circuit)}})
    assert r.status_code == 400
    _, plain = _run(api, exp, {"kind": "intervene", "prompt": PROMPT, "interventions": _off(circuit)[:1],
                               "controls": 1, "control_match": "loose"})
    assert plain["control_match"] == "word" and plain["control_quality"] is None


def test_a_circuit_needs_a_graph_of_the_same_experiment(api):
    exp, other = _experiment(api), _experiment(api, "Paris is in")
    job, _ = _run(api, exp, {"kind": "attribute", "prompt": PROMPT})
    url = f"/api/experiments/{other}/jobs"
    r = api.post(url, json={"params": {"kind": "circuit", "prompt": "Paris is in", "graph_job_id": job["job_id"]}})
    assert r.status_code == 400
    r = api.post(url, json={"params": {"kind": "circuit", "prompt": "Paris is in", "graph_job_id": "nope"}})
    assert r.status_code == 404


def test_repeated_features_are_found_across_prompts():
    from aimd.api.circuit_routes import patterns

    def c(job, prompt, *feats):
        return {"job_id": job, "prompt": prompt, "target": {"token": " x"}, "_result": {
            "input_tokens": ["a", "b"], "features": [{"layer": a, "feature": f, "position": p, "importance": i, "broad": False}
                                                     for a, f, p, i in feats]}}

    rows = patterns([c("new", "one", (1, 5, 0, .2), (1, 5, 1, .3), (2, 6, 0, .1)), c("old", "one", (1, 5, 0, .9), (3, 7, 0, .1)),
                     c("two", "two", (1, 5, 1, .1), (3, 7, 1, .4))])
    assert [(r["layer"], r["feature"], r["n_prompts"]) for r in rows] == [(3, 7, 2), (1, 5, 2)]
    one = next(u for r in rows if r["feature"] == 5 for u in r["uses"] if u["prompt"] == "one")
    assert one["job_id"] == "new" and one["words"] == ["a", "b"] and one["importance"] == .3


def test_other_prompts_are_listed_on_request(api):
    a, b = _experiment(api), _experiment(api, "The capital of Spain is")
    _circuit(api, a, size=5)
    _circuit(api, b, prompt="The capital of Spain is", size=5)
    assert len(api.get(f"/api/experiments/{a}/circuits").json()["circuits"]) == 1
    both = api.get(f"/api/experiments/{a}/circuits?all_prompts=true").json()
    assert len(both["circuits"]) == 2 and both["n_prompts"] == 2
