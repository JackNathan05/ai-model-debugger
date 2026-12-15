"""Intervention laboratory (ADR-004): worker semantics on the fake runtime, and the API's patch
sources, enrichment (out-of-range, graph direction, evidence), Reproduce and record gating."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app as create_api
from aimd.contracts import (
    ErrorCode,
    FeatureIntervention,
    GenerateParams,
    InterveneParams,
    InterveneResult,
    JobRequest,
    LoadConfig,
)
from aimd.dictionary import set_dir
from aimd.registry import load_registry
from aimd.storage import SqlExperimentStore
from aimd.worker import JobFailure
from aimd.worker import interventions as ivx
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime, fake_weight
from aimd.worker.server import create_app as create_worker

from test_api import _assert_error, _create, _submit  # noqa: F401
from test_api import client, registry, store, worker  # noqa: F401  (fixtures)
from test_intervention import LOAD, PROMPT, AppTransport, _run, _wait

SET_ID = "qwen3-0.6b-plt-lowl0"
WIDTH = 163840
N_LAYERS = 28


# ---------------------------------------------------------------------------
# Worker: fake runtime called directly
# ---------------------------------------------------------------------------


@pytest.fixture
def rt():
    return FakeRuntime(free_memory_gb=200.0, total_memory_gb=256.0)


def _ids(rt, prompt=PROMPT) -> list[int]:
    req = JobRequest(experiment_id="e", load=LoadConfig(**LOAD), params=GenerateParams(prompt=prompt))
    return rt._tokenize(req, 151936)[0]


def _intervene(rt, prompt=PROMPT, token_ids=None, **params) -> InterveneResult:
    req = JobRequest(experiment_id="e", load=LoadConfig(**LOAD), params=InterveneParams(prompt=prompt, **params),
                     input_token_ids=token_ids)
    return rt.run("j", req, lambda *_: None).result


def _active_feature(rt, layer=3, pos=2, prompt=PROMPT) -> tuple[int, float]:
    act = rt._active(_ids(rt, prompt), layer, pos, WIDTH)
    f = max(act, key=act.get)
    return f, act[f]


def _iv(layer, pos, feature, **kw) -> dict:
    return {"layer": layer, "position": pos, "feature": feature, **kw}


def test_each_op_resolves_its_target(rt):
    ids = _ids(rt)
    f, a = _active_feature(rt)
    a4 = rt._act(ids, 3, 4, f, WIDTH)
    other = [101, 202, 303, 404]
    src_act = rt._active(other, 3, 2, WIDTH)
    sf = next(iter(src_act))
    r = _intervene(rt, modes=["free"], interventions=[
        _iv(3, 2, f, op="suppress", value=123.0),
        _iv(3, 2, f, op="set", value=2.5),
        _iv(3, 2, f, op="scale", scale=3.0, value=0.0),
        _iv(3, 2, f, op="patch", source={"position": 4}),
        _iv(3, 2, sf, op="patch", source={"experiment_id": "x", "position": 2, "token_ids": other}),
        _iv(3, 2, f, value=7.0),  # legacy: value as-is
    ])
    targets = [x.intervention.value for x in r.applied]
    assert targets == [0.0, 2.5, pytest.approx(3.0 * a), a4, src_act[sf], 7.0]
    assert [x.original_activation for x in r.applied][:4] == [a, a, a, a]
    assert r.applied[0].location == "MLP output, layer 3, token 2"
    assert r.applied[0].intervention.op == "suppress" and r.applied[2].intervention.scale == 3.0
    # The echo keeps what was asked; applied holds what was run.
    assert r.interventions[0].value == 123.0
    assert all(x.reference_max is None and x.out_of_range is False for x in r.applied)  # filled by the API


def test_scale_on_a_silent_feature_is_zero(rt):
    r = _intervene(rt, modes=["free"], interventions=[_iv(3, 0, 5, op="scale", scale=4.0)])
    assert r.applied[0].original_activation == 0.0 and r.applied[0].intervention.value == 0.0


def test_legacy_params_give_one_run_with_freeze_attention(rt):
    f, _ = _active_feature(rt)
    for freeze in (True, False):
        r = _intervene(rt, freeze_attention=freeze, generation={"max_new_tokens": 2},
                       interventions=[_iv(3, 2, f, value=0.0)])
        assert [run.mode for run in r.runs] == ["frozen" if freeze else "free"]
        assert r.freeze_attention is freeze and r.generated_text  # legacy: generation always runs
        assert r.baseline_top_k == r.runs[0].baseline_top_k and r.kl_divergence == r.runs[0].kl_divergence
        assert r.controls is None and r.controls_note is None


def test_both_modes_and_generation_modes(rt):
    f, _ = _active_feature(rt)
    r = _intervene(rt, modes=["frozen", "free"], generation={"max_new_tokens": 3},
                   interventions=[_iv(3, 2, f, op="suppress")])
    frozen, free = r.runs
    assert (frozen.mode, free.mode) == ("frozen", "free")
    assert frozen.generated_text is None and free.generated_text  # default generation_modes = ["free"]
    assert frozen.baseline_top_k == free.baseline_top_k
    assert abs(free.delta_target_prob) < abs(frozen.delta_target_prob)  # the fake model "compensates"
    assert r.freeze_attention is True and r.modified_top_k == frozen.modified_top_k
    assert r.generated_text is None
    r2 = _intervene(rt, modes=["free", "frozen"], generation={"max_new_tokens": 3},
                    generation_modes=["frozen", "free"], interventions=[_iv(3, 2, f, op="suppress")])
    assert r2.freeze_attention is False and all(run.generated_text for run in r2.runs)
    assert _intervene(rt, modes=["free"], interventions=[_iv(3, 2, f, op="suppress")]).runs[0].seconds is not None


def test_target_token_default_and_chosen(rt):
    f, _ = _active_feature(rt)
    r = _intervene(rt, modes=["free"], interventions=[_iv(3, 2, f, op="suppress")])
    top = r.runs[0].baseline_top_k[0]
    assert r.target_token.token_id == top.token_id and r.target_token.prob == top.prob
    run = r.runs[0]
    assert run.target_prob_before == top.prob
    assert run.delta_target_prob == pytest.approx(run.target_prob_after - run.target_prob_before, abs=1e-6)
    third = r.runs[0].baseline_top_k[2]
    r2 = _intervene(rt, modes=["free"], target_token_id=third.token_id, interventions=[_iv(3, 2, f, op="suppress")])
    assert r2.target_token.token_id == third.token_id and r2.runs[0].target_prob_before == third.prob
    # A token outside the top-k is read from the full distribution (0 in the fake model).
    r3 = _intervene(rt, modes=["free"], target_token_id=12345, interventions=[_iv(3, 2, f, op="suppress")])
    assert r3.runs[0].target_prob_before == 0.0
    with pytest.raises(JobFailure) as e:
        _intervene(rt, modes=["free"], target_token_id=10**9, interventions=[_iv(3, 2, f, op="suppress")])
    assert e.value.error.code is ErrorCode.invalid_request


def test_controls_are_matched_distinct_and_seeded(rt):
    ids = _ids(rt)
    f, a = _active_feature(rt, layer=5, pos=3)
    f2, a2 = _active_feature(rt, layer=7, pos=4)
    params = dict(modes=["free"], controls=10, control_seed=7,
                  interventions=[_iv(5, 3, f, op="scale", scale=2.0), _iv(7, 4, f2, op="suppress")])
    r = _intervene(rt, **params)
    assert len(r.controls) == 10 and r.controls_note is None
    seen = {0: set(), 1: set()}
    for c in r.controls:
        assert len(c.interventions) == 2
        for i, (civ, orig, (lyr, pos, tf, ta)) in enumerate(zip(c.interventions, c.original_activations,
                                                                [(5, 3, f, a), (7, 4, f2, a2)])):
            assert (civ.layer, civ.position) == (lyr, pos) and civ.feature != tf
            assert orig == rt._act(ids, lyr, pos, civ.feature, WIDTH)
            assert 0.5 * ta <= orig <= 1.5 * ta
            seen[i].add(civ.feature)
        assert c.interventions[0].op == "scale" and c.interventions[0].value == pytest.approx(2.0 * c.original_activations[0])
        assert c.interventions[1].value == 0.0
        assert c.kl_divergence >= 0
    assert len(seen[0]) == 10 and len(seen[1]) == 10  # no control feature reused
    again = _intervene(rt, **params)
    assert again.controls == r.controls
    other_seed = _intervene(rt, **{**params, "control_seed": 8})
    assert other_seed.controls != r.controls


def test_controls_short_with_a_plain_note(rt):
    # A silent target (position 0 is zeroed) has no activation to match.
    r = _intervene(rt, modes=["free"], controls=10, interventions=[_iv(3, 0, 11, op="set", value=4.0)])
    assert r.controls == [] and "No controls ran" in r.controls_note and "not active" in r.controls_note
    # Few active features at the layer, on every token: as many as possible, then a note.
    rt.N_ACTIVE = 2
    f, a = _active_feature(rt)
    r = _intervene(rt, modes=["free"], controls=10, interventions=[_iv(3, 2, f, op="suppress")])
    n = len(r.controls)
    assert n < 10
    assert r.controls_note.startswith(f"Only {n} of the 10" if n else "No controls ran")
    assert "±50%" in r.controls_note and "layer 3 (any token of the prompt)" in r.controls_note


def test_controls_use_other_tokens_when_the_token_is_short():
    """Amendment 1: same-token matches first, then the same layer at other prompt tokens."""
    from aimd.contracts import AppliedIntervention

    applied = [AppliedIntervention(intervention=FeatureIntervention(layer=1, position=2, feature=9, value=0.0, op="suppress"),
                                   original_activation=2.0, location="x")]
    acts = {1: {7: 2.1, 8: 9.0}, 2: {9: 2.0, 3: 1.5}, 3: {4: 2.5, 5: 0.5}}
    plans, note = ivx.pick_controls(applied, lambda l, p: acts.get(p, {}), 10, 0, positions=[1, 2, 3])
    picked = [(pl.interventions[0].position, pl.interventions[0].feature) for pl in plans]
    assert picked[0] == (2, 3)  # the same token comes first
    assert sorted(picked[1:]) == [(1, 7), (3, 4)]  # then other tokens, within ±50%
    assert note and "Only 3 of the 10" in note and "any token" in note
    assert all(pl.interventions[0].value == 0.0 for pl in plans)


def test_pick_controls_relative_change_and_zero_original():
    from aimd.contracts import AppliedIntervention

    applied = [AppliedIntervention(intervention=FeatureIntervention(layer=1, position=1, feature=9, value=6.0, op="set"),
                                   original_activation=2.0, location="x")]
    plans, note = ivx.pick_controls(applied, lambda l, p: {9: 2.0, 3: 1.0, 4: 3.0, 5: 3.1, 6: 0.9}, 5, 0)
    assert note and "Only 2 of the 5" in note
    assert sorted(pl.interventions[0].feature for pl in plans) == [3, 4]
    for pl in plans:
        assert pl.interventions[0].value == pytest.approx(pl.original_activations[0] * 3.0)


def test_changed_features(rt):
    f, _ = _active_feature(rt, layer=10, pos=3)
    r = _intervene(rt, modes=["frozen", "free"], interventions=[_iv(10, 3, f, op="suppress")])
    for run in r.runs:
        ch = run.changed_features
        assert 0 < len(ch) <= 20
        assert all(c.layer >= 10 and c.position >= 3 for c in ch)
        assert all((c.layer, c.position, c.feature) != (10, 3, f) for c in ch)
        diffs = [abs(c.after - c.before) for c in ch]
        assert diffs == sorted(diffs, reverse=True) and diffs[-1] > 0
    off = _intervene(rt, modes=["free"], capture_changes=False, interventions=[_iv(10, 3, f, op="suppress")])
    assert off.runs[0].changed_features == []


def test_validation_messages(rt):
    with pytest.raises(JobFailure) as e:
        _intervene(rt, interventions=[_iv(3, 2, 1, op="patch", source={"position": 99})])
    assert e.value.error.code is ErrorCode.invalid_request and "only 6 tokens" in e.value.error.message
    with pytest.raises(JobFailure) as e:
        _intervene(rt, interventions=[_iv(3, 2, 1, op="patch",
                                          source={"experiment_id": "x", "position": 3, "token_ids": [5, 6]})])
    assert "source prompt has only 2 tokens" in e.value.error.message
    with pytest.raises(JobFailure):
        _intervene(rt, interventions=[_iv(N_LAYERS, 2, 1, op="suppress")])
    with pytest.raises(JobFailure):
        _intervene(rt, interventions=[_iv(3, 2, WIDTH, op="suppress")])


# ---------------------------------------------------------------------------
# API end to end: SQL store + HTTP worker client + fake runtime
# ---------------------------------------------------------------------------


def _write_dictionary(root, stats: dict[tuple[int, int], float]) -> None:
    reg = load_registry()
    d = set_dir(root, SET_ID, reg.transcoder_set(SET_ID).revision)
    d.mkdir(parents=True)
    by_layer: dict[int, list[tuple[int, float]]] = {}
    for (layer, feature), mx in stats.items():
        by_layer.setdefault(layer, []).append((feature, mx))
    for layer, rows in by_layer.items():
        pq.write_table(pa.table({
            "feature": pa.array([r[0] for r in rows], pa.int32()),
            "max_activation": pa.array([r[1] for r in rows], pa.float32()),
            "frequency": pa.array([0.01] * len(rows), pa.float32()),
        }), d / f"stats_{layer}.parquet")
    (d / "manifest.json").write_text(json.dumps({"transcoder_set_id": SET_ID}))


@pytest.fixture
def lab(tmp_path):
    runtime = FakeRuntime(data_dir=tmp_path / "worker", free_memory_gb=200.0, total_memory_gb=256.0)
    worker_app = create_worker(runtime)
    sql = SqlExperimentStore(f"sqlite:///{(tmp_path / 'aimd.db').as_posix()}", tmp_path / "results")
    http = HttpWorkerClient("http://worker", transport=AppTransport(worker_app))
    api = TestClient(create_api(sql, http, dictionary_root=tmp_path / "dictionary"))
    api.runtime = runtime
    api.sql = sql
    api.dict_root = tmp_path / "dictionary"
    yield api
    worker_app.state.manager.stop()


def _exp(api, prompt=PROMPT, load=None) -> str:
    r = api.post("/api/experiments", json={"prompt": prompt, "load": load or LOAD})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _strong_feature(rt, specific: bool):
    """A strong active feature whose free-mode effect beats all 10 controls (specific) or not."""
    ids = _ids(rt)
    for layer in range(N_LAYERS):
        for pos in range(1, len(ids)):
            for f, v in rt._active(ids, layer, pos, WIDTH).items():
                if fake_weight(layer, f) < 0.4 or v < 4:
                    continue
                r = _intervene(rt, modes=["free"], controls=10, interventions=[_iv(layer, pos, f, op="suppress")])
                d = abs(r.runs[0].delta_target_prob)
                beats = len(r.controls) == 10 and all(abs(c.delta_target_prob) < d for c in r.controls)
                if beats == specific:
                    return layer, pos, f
    raise AssertionError("no suitable fake feature")


def test_patch_from_another_experiment(lab):
    src = _exp(lab, "Tokyo is the capital of")
    exp = _exp(lab)
    iv = _iv(3, 2, 5, op="patch", source={"experiment_id": src, "position": 3})
    params = {"kind": "intervene", "prompt": PROMPT, "modes": ["free"], "interventions": [iv]}
    r = lab.post(f"/api/experiments/{exp}/jobs", json={"params": params})
    err = _assert_error(r, 400, ErrorCode.invalid_request)
    assert "has not been run yet" in err["message"]

    _run(lab, src, {"kind": "generate", "prompt": "Tokyo is the capital of"})
    src_ids = lab.get(f"/api/experiments/{src}").json()["experiment"]["input_token_ids"]
    info, res = _run(lab, exp, params)
    assert info["status"] == "succeeded"
    applied = res["applied"][0]["intervention"]
    assert applied["source"]["token_ids"] == src_ids and applied["source"]["experiment_id"] == src
    assert applied["value"] == lab.runtime._act(src_ids, 3, 3, 5, WIDTH)

    # Same experiment as source: this prompt, no token ids sent.
    iv_self = _iv(3, 2, 5, op="patch", source={"experiment_id": exp, "position": 4, "token_ids": [1, 2]})
    _, res = _run(lab, exp, {**params, "interventions": [iv_self]})
    assert res["applied"][0]["intervention"]["source"]["token_ids"] is None

    llama = _exp(lab, "Tokyo is the capital of",
                 {**LOAD, "model_id": "llama-3.2-1b", "transcoder_set_id": "llama-3.2-1b-plt"})
    bad = {**params, "interventions": [_iv(3, 2, 5, op="patch", source={"experiment_id": llama, "position": 1})]}
    err = _assert_error(lab.post(f"/api/experiments/{exp}/jobs", json={"params": bad}), 400,
                        ErrorCode.invalid_request)
    assert "same model and transcoder set" in err["message"] and "llama-3.2-1b" in err["message"]
    missing = {**params, "interventions": [_iv(3, 2, 5, op="patch", source={"experiment_id": "nope", "position": 1})]}
    err = _assert_error(lab.post(f"/api/experiments/{exp}/jobs", json={"params": missing}), 400,
                        ErrorCode.invalid_request)
    assert "does not exist" in err["message"]


def test_enrichment_out_of_range_and_persisted_once(lab):
    f, a = _active_feature(lab.runtime, layer=4, pos=2)
    _write_dictionary(lab.dict_root, {(4, f): a * 1.2})
    exp = _exp(lab)
    ivs = [_iv(4, 2, f, op="scale", scale=2.0), _iv(4, 3, 77, op="set", value=-1.0), _iv(4, 2, 99, op="set", value=1.0)]
    info, res = _run(lab, exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["free"], "interventions": ivs})
    applied = res["applied"]
    assert applied[0]["reference_max"] == pytest.approx(a * 1.2, rel=1e-6) and applied[0]["out_of_range"] is True
    assert applied[1]["reference_max"] is None and applied[1]["out_of_range"] is True  # negative
    assert applied[2]["reference_max"] is None and applied[2]["out_of_range"] is False  # no stats
    assert res["out_of_range"] is True
    assert res["evidence"]["level"] <= 1
    saved = lab.sql.get_result(info["job_id"])
    assert saved["evidence"] == res["evidence"] and saved["applied"] == applied
    assert lab.get(f"/api/jobs/{info['job_id']}/result").json() == res


def test_evidence_level_2_then_record_gating(lab):
    exp = _exp(lab)
    url = f"/api/experiments/{exp}"
    err = _assert_error(lab.patch(url, json={"validation_status": "supported"}), 409, ErrorCode.invalid_request)
    assert err["message"].startswith("Mark a hypothesis Supported only after an intervention reaches evidence level 2")
    assert lab.patch(url, json={"validation_status": "inconclusive"}).status_code == 200

    layer, pos, f = _strong_feature(lab.runtime, specific=True)
    # Without controls: level 1, and still gated.
    _, res = _run(lab, exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["frozen", "free"],
                             "interventions": [_iv(layer, pos, f, op="suppress")]})
    ev = res["evidence"]
    assert ev["level"] == 1 and ev["label"] == "Changes the output on this prompt"
    assert ev["controls_run"] == 0 and ev["controls_beaten"] is None and ev["graph_direction"] == "no_graph"
    assert any("Not level 2" in r and "fewer than 10" in r for r in ev["reasons"])
    assert ev["thresholds"] == {"delta_target_prob": 0.05, "kl": 0.01, "controls_required": 10}
    assert lab.patch(url, json={"validation_status": "supported"}).status_code == 409

    _, res = _run(lab, exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["frozen", "free"], "controls": 10,
                             "interventions": [_iv(layer, pos, f, op="suppress")]})
    ev = res["evidence"]
    assert ev["level"] == 2 and ev["controls_run"] == 10 and ev["controls_beaten"] == 10
    assert ev["label"] == "Specific effect on this prompt: larger than 10 matched controls"
    r = lab.patch(url, json={"validation_status": "supported"})
    assert r.status_code == 200 and r.json()["validation_status"] == "supported"


def test_evidence_level_1_when_a_control_does_as_much(lab):
    exp = _exp(lab)
    layer, pos, f = _strong_feature(lab.runtime, specific=False)
    _, res = _run(lab, exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["free"], "controls": 10,
                             "interventions": [_iv(layer, pos, f, op="suppress")]})
    ev = res["evidence"]
    assert ev["level"] == 1 and ev["controls_run"] == 10 and ev["controls_beaten"] < 10
    assert any("level 2 needs all of them" in r for r in ev["reasons"])


def test_reproduce_endpoint(lab):
    exp = _exp(lab)
    f, _ = _active_feature(lab.runtime)
    params = {"kind": "intervene", "prompt": PROMPT, "modes": ["frozen", "free"], "controls": 3,
              "interventions": [_iv(3, 2, f, op="scale", scale=0.5)]}
    info, res = _run(lab, exp, params)
    assert res["reproduction"] is None
    r = lab.post(f"/api/jobs/{info['job_id']}/reproduce")
    assert r.status_code == 202, r.text
    again = _wait(lab, r.json()["job_id"])
    assert again["status"] == "succeeded" and again["experiment_id"] == exp
    res2 = lab.get(f"/api/jobs/{again['job_id']}/result").json()
    assert res2["reproduction"] == {"of_job_id": info["job_id"], "max_abs_diff": 0.0, "matches": True,
                                    "tolerance": 1e-4}
    strip = lambda runs: [{k: v for k, v in run.items() if k != "seconds"} for run in runs]  # noqa: E731
    assert strip(res2["runs"]) == strip(res["runs"]) and res2["controls"] == res["controls"]

    gen_info, _ = _run(lab, exp, {"kind": "generate", "prompt": PROMPT})
    _assert_error(lab.post(f"/api/jobs/{gen_info['job_id']}/reproduce"), 400, ErrorCode.invalid_request)
    _assert_error(lab.post("/api/jobs/nope/reproduce"), 404, ErrorCode.not_found)


def test_failed_intervention_leaves_no_state(lab):
    bad = _exp(lab, "__fail_in_intervention__ The capital of France is")
    good = _exp(lab)
    f, _ = _active_feature(lab.runtime)
    info, res = _run(lab, bad, {"kind": "intervene", "prompt": "__fail_in_intervention__ The capital of France is",
                                "modes": ["free"], "interventions": [_iv(3, 2, f, op="set", value=50.0)]})
    assert info["status"] == "failed" and res is None
    assert lab.runtime._hooks == []
    _, clean = _run(lab, good, {"kind": "generate", "prompt": PROMPT})
    _, res = _run(lab, good, {"kind": "intervene", "prompt": PROMPT, "modes": ["free"],
                              "interventions": [_iv(3, 2, f, op="suppress")]})
    assert res["baseline_top_k"] == clean["next_token_top_k"]
    fresh = FakeRuntime(free_memory_gb=200.0, total_memory_gb=256.0)
    expected = _intervene(fresh, modes=["free"], interventions=[_iv(3, 2, f, op="suppress")]).model_dump(mode="json")
    for run in (res["runs"][0], expected["runs"][0]):
        run.pop("seconds")
    assert res["runs"] == expected["runs"]


# ---------------------------------------------------------------------------
# API with a scripted worker: crafted results for graph direction, evidence and reproduction
# ---------------------------------------------------------------------------

TID = 12366  # " Paris" in test_api's scripted world


def _tp(tid, p):
    return {"token": f"<{tid}>", "token_id": tid, "prob": p}


def _run_dict(mode, delta, kl, before=0.6):
    return {"mode": mode, "baseline_top_k": [_tp(TID, before), _tp(5, 0.1)],
            "modified_top_k": [_tp(TID, before + delta), _tp(5, 0.1)], "kl_divergence": kl,
            "target_prob_before": before, "target_prob_after": before + delta, "delta_target_prob": delta}


def _iv_result(delta=-0.3, kl=0.4, controls=None, value=0.0, original=4.0, modes=("frozen", "free"), layer=6,
               pos=3, feature=42) -> dict:
    iv = {"layer": layer, "position": pos, "feature": feature, "value": value, "op": "set"}
    runs = [_run_dict(m, delta * (1.5 if m == "frozen" else 1.0), kl) for m in modes]
    return {
        "kind": "intervene", "freeze_attention": modes[0] == "frozen", "baseline_top_k": runs[0]["baseline_top_k"],
        "modified_top_k": runs[0]["modified_top_k"], "kl_divergence": kl, "interventions": [iv],
        "target_token": _tp(TID, 0.6), "runs": runs,
        "applied": [{"intervention": iv, "original_activation": original, "location": "x"}],
        "controls": None if controls is None else [
            {"interventions": [{**iv, "feature": 100 + i}], "original_activations": [original], "delta_target_prob": d,
             "kl_divergence": 0.01} for i, d in enumerate(controls)],
    }


def _graph(weight: float | None, in_reserve=False, targets=(TID,)) -> dict:
    node = {"id": "f:L6:P3:42", "kind": "feature", "layer": 6, "position": 3, "feature": 42, "activation": 4.0}
    logits = [{"id": f"l:{t}", "kind": "logit", "position": 4} for t in targets]
    edges, reserve = [], {"nodes": [node, logits[0]], "edges": []}
    if weight is not None and not in_reserve:
        edges.append({"source": node["id"], "target": logits[0]["id"], "weight": weight})
    if weight is not None and in_reserve:
        reserve["edges"].append([0, 1, weight])
    return {"kind": "attribute", "input_tokens": ["a"], "logit_targets": [_tp(t, 0.5) for t in targets],
            "nodes": [node] + logits, "edges": edges, "n_active_features": 1,
            "pruning": {"n_reserve_edges": len(reserve["edges"])}, "reserve": reserve}


def _finish(client, worker, exp_id, kind, result) -> str:
    job = _submit(client, exp_id, kind=kind) if kind != "intervene" else client.post(
        f"/api/experiments/{exp_id}/jobs",
        json={"params": {"kind": "intervene", "prompt": PROMPT,
                         "interventions": result.get("interventions") or [_iv(1, 1, 1, value=0.0)]}}).json()
    worker.finish(job["job_id"], result)
    return job["job_id"]


def _evidence(client, job_id) -> dict:
    r = client.get(f"/api/jobs/{job_id}/result")
    assert r.status_code == 200, r.text
    return r.json()["evidence"]


@pytest.mark.parametrize("weight,in_reserve,delta,expected", [
    (None, False, -0.3, "not_in_graph"),
    (2.0, False, -0.3, "agrees"),        # suppress (4 -> 0) a positive edge: p goes down
    (2.0, False, +0.3, "disagrees"),
    (-2.0, True, +0.3, "agrees"),        # found in the reserve
    (2.0, False, 0.0, "not_in_graph"),   # the output did not move: nothing to compare
])
def test_graph_direction(client, worker, weight, in_reserve, delta, expected):
    exp = _create(client)["id"]
    g = _finish(client, worker, exp, "attribute", _graph(weight, in_reserve))
    client.get(f"/api/jobs/{g}/result")
    j = _finish(client, worker, exp, "intervene", _iv_result(delta=delta, controls=[0.01] * 10))
    ev = _evidence(client, j)
    assert ev["graph_direction"] == expected
    if delta:
        assert ev["level"] == (1 if expected == "disagrees" else 2)


def test_graph_direction_uses_newest_graph_for_the_token(client, worker):
    exp = _create(client)["id"]
    _finish(client, worker, exp, "attribute", _graph(2.0))                # explains TID: agrees
    _finish(client, worker, exp, "attribute", _graph(-2.0, targets=(7,)))  # newer, other token: ignored
    j = _finish(client, worker, exp, "intervene", _iv_result(delta=-0.3))
    assert _evidence(client, j)["graph_direction"] == "agrees"            # unfetched graphs are loaded too
    _finish(client, worker, exp, "attribute", _graph(-2.0))                # newest for TID: disagrees
    j = _finish(client, worker, exp, "intervene", _iv_result(delta=-0.3))
    assert _evidence(client, j)["graph_direction"] == "disagrees"


def test_evidence_levels_from_crafted_results(client, worker):
    exp = _create(client)["id"]
    # Level 0: both below threshold.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(delta=-0.01, kl=0.005)))
    assert ev["level"] == 0 and ev["label"] == "No measurable effect on this prompt"
    # KL alone is enough for level 1.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(delta=-0.01, kl=0.05)))
    assert ev["level"] == 1
    # Level 2 with no graph.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(controls=[0.1] * 12)))
    assert ev["level"] == 2 and ev["graph_direction"] == "no_graph" and ev["controls_beaten"] == 12
    assert ev["label"] == "Specific effect on this prompt: larger than 12 matched controls"
    # A control that ties is not beaten.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(controls=[0.1] * 9 + [-0.3])))
    assert ev["level"] == 1 and ev["controls_beaten"] == 9
    # 9 controls are not enough.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(controls=[0.0] * 9)))
    assert ev["level"] == 1 and ev["controls_run"] == 9
    # Out of range caps at level 1.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(value=-2.0, controls=[0.0] * 10)))
    assert ev["level"] == 1 and any("capped at level 1" in r for r in ev["reasons"])
    # Measured on the free run: a big frozen effect does not count when the free one is small.
    res = _iv_result(controls=[0.0] * 10)
    res["runs"][1].update(delta_target_prob=0.001, kl_divergence=0.001)
    ev = _evidence(client, _finish(client, worker, exp, "intervene", res))
    assert ev["level"] == 0
    # Frozen only: measured on the frozen run.
    ev = _evidence(client, _finish(client, worker, exp, "intervene", _iv_result(modes=("frozen",))))
    assert ev["level"] == 1 and "attention fixed" in ev["reasons"][0]


def test_old_results_without_runs_are_left_alone(client, worker, store):
    exp = _create(client)["id"]
    old = {"kind": "intervene", "freeze_attention": True, "baseline_top_k": [_tp(TID, 0.6)],
           "modified_top_k": [_tp(TID, 0.2)], "kl_divergence": 0.5}
    j = _finish(client, worker, exp, "intervene", old)
    body = client.get(f"/api/jobs/{j}/result").json()
    assert body["runs"] is None and body["evidence"] is None and body["out_of_range"] is False
    # Stored before this release (no new keys at all): returned exactly as saved.
    store.results["legacy"] = dict(old)
    from aimd.contracts import JobInfo, JobStatus, JobType
    from datetime import datetime, timezone
    store.save_job(JobInfo(job_id="legacy", experiment_id=exp, job_type=JobType.intervene,
                           status=JobStatus.succeeded, created_at=datetime.now(timezone.utc)))
    assert client.get("/api/jobs/legacy/result").json() == old
    # And it can still be reproduced, from its echo (no saved params).
    store.results["legacy"]["interventions"] = [_iv(1, 1, 1, value=0.0)]
    r = client.post("/api/jobs/legacy/reproduce")
    assert r.status_code == 202, r.text
    sent = worker.submitted[-1].params
    assert sent.reproduces_job_id == "legacy" and sent.modes is None and sent.freeze_attention is True
    worker.finish(r.json()["job_id"], _iv_result(modes=("frozen",), delta=-0.4))
    rep = client.get(f"/api/jobs/{r.json()['job_id']}/result").json()["reproduction"]
    assert rep["of_job_id"] == "legacy" and rep["matches"] is False and rep["max_abs_diff"] == pytest.approx(0.2)


def test_reproduction_compares_runs_by_mode(client, worker):
    exp = _create(client)["id"]
    orig = _finish(client, worker, exp, "intervene", _iv_result())
    client.get(f"/api/jobs/{orig}/result")
    r = client.post(f"/api/jobs/{orig}/reproduce")
    assert r.status_code == 202
    assert worker.submitted[-1].params.reproduces_job_id == orig
    redo = _iv_result()
    redo["runs"][1]["target_prob_after"] += 5e-5
    worker.finish(r.json()["job_id"], redo)
    rep = client.get(f"/api/jobs/{r.json()['job_id']}/result").json()["reproduction"]
    assert rep["matches"] is True and rep["max_abs_diff"] == pytest.approx(5e-5)
    r = client.post(f"/api/jobs/{orig}/reproduce")
    redo = _iv_result()
    redo["runs"][0]["modified_top_k"][1]["prob"] += 0.01
    worker.finish(r.json()["job_id"], redo)
    rep = client.get(f"/api/jobs/{r.json()['job_id']}/result").json()["reproduction"]
    assert rep["matches"] is False and rep["max_abs_diff"] == pytest.approx(0.01)


def test_supported_already_stored_is_not_changed(client):
    exp = _create(client, validation_status="supported")
    r = client.patch(f"/api/experiments/{exp['id']}", json={"validation_status": "supported", "notes": "n"})
    assert r.status_code == 200 and r.json()["validation_status"] == "supported"
    assert client.patch(f"/api/experiments/{exp['id']}", json={"validation_status": "refuted"}).status_code == 200
    _assert_error(client.patch(f"/api/experiments/{exp['id']}", json={"validation_status": "supported"}), 409,
                  ErrorCode.invalid_request)
