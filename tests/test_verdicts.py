"""Verdicts (ADR-010): the rules, the published Dallas example, the second run at half strength, and the new templates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aimd.api import plans as tpl
from aimd.api import verdicts as vd
from aimd.contracts import CircuitResult, Experiment, FeatureSite, TokenProb

from test_circuits import PROMPT, _circuit, _experiment, api  # noqa: F401
from test_intervention import LOAD, _run, _wait
from test_plans import SITES, _finish, _plans, _suggest, active, builder, g, params, ready  # noqa: F401

DALLAS = json.loads((Path(__file__).parents[1] / "experiments/results/dallas_austin_gemma-2-2b.json").read_text(encoding="utf-8"))


def res(delta, controls=(-0.01,) * 10, frozen=None, before=0.5, applied=(), watched=None, disagrees=False, top=()) -> dict:
    def run(mode, d):
        return {"mode": mode, "delta_target_prob": d, "target_prob_before": before, "baseline_top_k": list(top),
                "watched": [] if watched is None else [{"layer": 1, "position": 1, "feature": 11, "before": 2.0, "after": 2 + watched}]}
    return {"runs": [run("frozen", delta if frozen is None else frozen), run("free", delta)], "applied": list(applied),
            "controls": [{"delta_target_prob": c, "watched": []} for c in controls],
            "evidence": {"level": 1, "label": "x", "graph_direction": "disagrees" if disagrees else "agrees"}}


def off(value=0.0, original=2.0, op="suppress", ref=9.0, out=False) -> dict:
    return {"intervention": {"layer": 0, "position": 1, "feature": 10, "op": op, "value": value}, "original_activation": original,
            "reference_max": ref, "out_of_range": out}


def spec_of(g, template="needed"):  # noqa: F811
    s = next(s for s in builder(g).build() if s.template == template)
    return s.model_copy(update={"target": s.target.model_copy(update={"prob": 0.5})})


@pytest.mark.parametrize("result, half, verdict, says", [
    (res(-0.2), res(-0.1), "supported", "every safeguard"),
    (res(-0.2), res(-0.05), "supported", "every safeguard"),  # exactly a quarter
    (res(-0.2), res(-0.04), "partial", "Half strength"),
    (res(-0.2), res(0.1), "partial", "Half strength"),
    (res(-0.2), None, "partial", "Half strength"),
    (res(-0.2, controls=[-0.01] * 9 + [0.3]), None, "partial", "1 of 10 controls"),
    (res(-0.2, controls=[-0.01] * 4), res(-0.1), "partial", "Only 4"),
    (res(-0.2, applied=[off(9.5, op="scale", out=True)]), res(-0.1), "partial", "outside"),
    (res(-0.2, applied=[off(4, op="scale", ref=None)]), res(-0.1), "partial", "not known"),
    (res(-0.2, applied=[off(14.6, original=14.6, op="set", ref=14.2, out=True)]), res(-0.1), "supported", "every safeguard"),  # held
    (res(-0.2, applied=[off(-1, op="set", out=True)]), res(-0.1), "partial", "outside"),
    (res(-0.04), None, "not_supported", "Did not come true"),
    (res(0.2), None, "not_supported", "Did not come true"),
    (res(-0.2, frozen=-0.02), None, "inconclusive", "only one attention mode"),
    (res(-0.02, frozen=-0.2), None, "inconclusive", "only one attention mode"),
    (res(-0.2, applied=[off(original=0.0)]), None, "invalid", "not active"),
    (res(-0.2, before=0.52), None, "invalid", "unchanged run"),
])
def test_the_rules(g, result, half, verdict, says):  # noqa: F811
    v = vd.assess(spec_of(g), [result], half)
    assert v["id"] == verdict and says in " ".join(v["reasons"]), v
    assert v["label"] == vd.LABELS[verdict] and v["conclusion"].startswith(vd.CONCLUSIONS[verdict])
    assert (vd.ALONE in v["conclusion"]) == (verdict == "not_supported")


def test_an_answer_that_starts_too_low_is_inconclusive(g):  # noqa: F811
    s = spec_of(g)
    s = s.model_copy(update={"target": s.target.model_copy(update={"prob": 0.04})})
    assert vd.assess(s, [res(-0.03, before=0.04)])["id"] == "inconclusive"


def test_the_second_run_only_starts_when_it_can_change_the_verdict(g):  # noqa: F811
    s = spec_of(g)
    assert vd.wants_confirmation(s, [res(-0.2)]) and vd.wants_confirmation(s, [res(-0.2, controls=[0.01] * 3)])
    for r in (res(-0.02), res(-0.2, controls=[0.3] * 10), res(-0.2, frozen=0), res(-0.2, before=0.9)):
        assert not vd.wants_confirmation(s, [r])


def test_contributes_is_judged_on_b_and_direct_on_the_held_run(g):  # noqa: F811
    ab, ten = spec_of(g, "contributes"), [{"delta_target_prob": 0, "watched": [
        {"layer": 1, "position": 1, "feature": 11, "before": 2.0, "after": 1.99}]}] * 10
    r = res(0.0, watched=-1.0) | {"controls": ten}
    assert vd.assess(ab, [r], res(0, watched=-0.4))["id"] == "supported"
    assert vd.assess(ab, [r], res(0, watched=-0.1))["id"] == "partial"
    assert vd.assess(ab, [res(-0.4) | {"controls": ten}])["id"] == "inconclusive"  # B was not measured
    direct = spec_of(g, "direct")
    assert vd.assess(direct, [res(-0.2), res(-0.15)], res(-0.1))["id"] == "supported"
    assert vd.assess(direct, [res(-0.2), res(-0.01)])["id"] == "not_supported"
    assert vd.assess(direct, [res(0.2), res(-0.01)])["id"] == "not_supported"  # not "could not be measured"


def test_warnings_do_not_change_the_verdict_and_the_graph_can_be_wrong(g):  # noqa: F811
    v = vd.assess(spec_of(g), [res(-0.2, controls=[0.06] * 3 + [0.0] * 7)], res(-0.1))
    assert v["id"] == "supported" and [c["key"] for c in v["checks"] if c["status"] == "warning"] == ["fragile"]
    assert v["rival"].startswith("Ruled out") and v["against_graph"] is None
    assert "against the graph" in vd.assess(spec_of(g), [res(0.02)])["against_graph"]
    assert "against the graph" in vd.assess(spec_of(g), [res(-0.2, disagrees=True)])["against_graph"]
    assert vd.assess(spec_of(g), [res(0.005)])["against_graph"] is None


@pytest.mark.parametrize("group, verdict", [  # published roles: only "state" is "largely ineffective"
    ("Say a capital", "supported"), ("Texas", "supported"), ("Say Austin", "supported"), ("capital", "partial"), ("state", "not_supported")])
def test_the_dallas_example_agrees_with_what_was_published(g, group, verdict):  # noqa: F811
    e = DALLAS["evidence"][group]
    # Half strength was not measured there, so a second run that agrees is assumed.
    v = vd.assess(spec_of(g), [res(e["delta"], e["control_deltas"])], res(e["delta"] / 2))
    assert v["id"] == verdict, v["reasons"]


def test_two_features_together(g):  # noqa: F811
    kind = lambda *d, before=0.5: tpl.interaction([res(x, before=before) for x in d])["label"]  # noqa: E731
    assert kind(-0.2, -0.1, -0.12) == "They act separately"
    assert kind(-0.2, -0.2, -0.15) == "They overlap"
    assert kind(-0.3, -0.05, -0.05) == "Together they do more than apart"
    assert kind(-0.4, -0.3, -0.3) == "Cannot be told"  # 60 points cannot be lost from 50
    assert kind(-0.01, 0.01, -0.02) == "Too small to tell"
    b = builder(g)
    x, y = b.found.candidates[0], b.found.candidates[1]
    assert b.pairs([x, y]) == []  # one feeds the other
    y = y.model_copy(update={"feature": 77})
    pair = b.pairs([x.model_copy(update={"supplies": []}), y])[0]
    assert [len(t.params.interventions) for t in pair.tests] == [2, 1, 1] and len(pair.confirm) == 1
    assert "similar pairs" in pair.prediction.text
    out = tpl.outcome(pair, [res(-0.2), res(-0.1), res(-0.1)])
    assert out["interaction"]["label"] == "They act separately"
    pair = pair.model_copy(update={"target": pair.target.model_copy(update={"prob": 0.5})})
    judge = lambda *d: vd.assess(pair, [res(x) for x in d], res(d[0] / 2))  # noqa: E731
    assert judge(-0.2, -0.1, -0.1)["id"] == judge(-0.2, -0.2, -0.2)["id"] == judge(-0.2, 0.0, 0.0)["id"] == "supported"
    passenger = judge(-0.2, -0.2, -0.01)
    assert passenger["id"] == "partial" and "B changes almost nothing" in passenger["reasons"][0]


def test_half_strength_is_halfway_from_the_normal_value(g):  # noqa: F811
    b = builder(g)
    need = b.build()[0]
    iv = need.confirm[0].params
    assert [(i.op, i.scale) for i in iv.interventions] == [("scale", 0.5)] and iv.controls == 0 and iv.modes == ["free"]
    c = b.found.candidates[1]
    assert b.amplify(c, c, 2.0, 3).confirm[0].params.interventions[0].scale == 1.5
    assert tpl.test_key(need.model_copy(update={"confirm": []})) == tpl.test_key(need)


def circuit(token: TokenProb, *feats) -> CircuitResult:
    return CircuitResult(graph_job_id="g", input_tokens=["a", " b"], target=token, size=2, groups=[], edges=[], n_edges=0, pathways=[],
                         share_carried=0.5, share_direct=0, share_unexplained=0, n_graph_features=4, method="m", group_similarity=0.5, features=[
        {"id": str(f), "layer": a, "position": p, "feature": f, "activation": v, "importance": 0.1, "influence": 0.1, "traceable": 1,
         "net": 1, "direct": 1} for a, p, f, v in feats])


def test_swap_puts_in_the_other_circuit_at_its_normal_values(g):  # noqa: F811
    b = builder(g, circuit_job_id="c")
    b.circuit = circuit(b.found.target, (0, 1, 10, 1.0), (1, 1, 11, 2.0))
    tokyo = TokenProb(token=" Tokyo", token_id=99, prob=0.9)
    other = Experiment(id="e2", prompt="a c", load=LOAD, created_at="2026-12-26T00:00:00Z")
    b.swap = (other, circuit(tokyo, (1, 1, 11, 6.0), (1, 1, 60, 4.0)), 0.01)
    s = b.swap_test()
    p = s.tests[0].params
    assert [(i.feature, i.op, i.scale, i.value) for i in p.interventions] == [
        (10, "suppress", None, 0), (11, "scale", 3.0, 0), (60, "set", None, 4.0)]
    assert [(i.feature, i.scale, i.value) for i in s.confirm[0].params.interventions] == [(10, 0.5, 0), (11, 2.0, 0), (60, None, 2.0)]
    assert p.target_token_id == 99 and p.controls == 0 and s.prediction.text == '" Tokyo" rises by at least 5 points.'
    top = [{"token_id": s.baseline.token_id, "token": "x", "prob": s.baseline.prob}]
    ok = res(0.3, (), before=0.01, top=top)
    v = vd.assess(s, [ok], res(0.1, (), before=0.01, top=top))
    assert v["id"] == "partial" and "0 other prompts" in v["reasons"][0] and v["rival"].startswith("Not ruled out")
    old = s.model_copy(update={"template_version": 2})  # approved before Amendment 1: the rules it was locked under
    v = vd.assess(old, [ok], res(0.0, (), before=0.01, top=top))
    assert v["id"] == "partial" and "no tested way" in v["reasons"][0] and "Half strength" in v["reasons"][1]
    assert vd.assess(s, [res(0.3, (), before=0.01)])["id"] == "invalid"  # the graph's own answer is missing


def _swap(g, n):  # noqa: F811
    b = builder(g, circuit_job_id="c")
    b.circuit = circuit(b.found.target, (0, 1, 10, 1.0), (1, 1, 11, 2.0))
    def like(i):
        return (Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z"),
                circuit(TokenProb(token=f" t{i}", token_id=90 + i, prob=0.9), (1, 1, 11, 1.0 + i), (1, 1, 60 + i, 4.0)))
    b.swap, b.rivals = (*like(0), 0.01), [like(i) for i in range(1, n + 1)]
    s = b.swap_test()
    return s, [{"token_id": s.baseline.token_id, "token": "x", "prob": s.baseline.prob}]


@pytest.mark.parametrize("n, others, verdict, says", [
    (10, [0.29] * 10, "supported", "every safeguard"),
    (10, [0.29] * 9 + [0.3], "partial", "1 of 10 other circuits raised it as much"),
    (10, [-0.5] * 10, "supported", "every safeguard"),  # only a rise counts against it
    (9, [0.1] * 9, "partial", "10 are needed"),
    (3, [0.1] * 3, "partial", "10 are needed"),
    (2, [0.1] * 2, "partial", "at least 3 are needed"),
])
def test_a_swap_is_compared_with_the_circuits_of_other_prompts(g, n, others, verdict, says):  # noqa: F811
    s, top = _swap(g, n)
    run = lambda d: res(d, (), before=0.01, top=top)  # noqa: E731
    assert len(s.confirm) == 1 + n and all(t.params.target_token_id == 90 and t.params.modes == ["free"] for t in s.confirm[1:])
    assert [(i.feature, i.op, i.scale, i.value) for i in s.confirm[1].params.interventions] == [
        (10, "suppress", None, 0), (11, "scale", 1.0, 0), (61, "set", None, 4.0)]
    assert (f"any of {n} other prompts" in s.prediction.text) == (n >= 3)
    assert vd.wants_confirmation(s, [run(0.3)]) and not vd.wants_confirmation(s, [run(0.01)])
    v = vd.assess(s, [run(0.3)], run(0.0), [run(x) for x in others])
    assert v["id"] == verdict and says in v["reasons"][0] and len(v["reasons"]) == 1  # half strength is shown but does not count
    assert next(c for c in v["checks"] if c["key"] == "half")["status"] == "warning"
    if verdict == "supported":
        assert "similar features" not in v["conclusion"] and "Ruled out" in v["rival"]
    parts = tpl.outcome(s, [run(0.3)], [run(x) for x in others])["parts"]
    assert len(parts) == (2 if n >= 3 else 1) and parts[-1]["met"] is ("raised it as much" not in says)
    assert vd.assess(s, [run(0.3)], run(0.1), [res(0.1, (), before=0.01)] * n)["id"] == "invalid"  # a comparison on another setup


def test_like_prompts_have_the_same_shape_and_answers_of_their_own():
    from aimd.api.plan_routes import PlanSupport

    def exp(i, ids):
        return Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z", input_token_ids=ids)
    # answer 1 is this prompt's own, and 2 comes up twice
    rows = [(exp(i, ids), t) for i, (ids, t) in enumerate([([1, 5, 3], 1), ([1, 6, 3], 2), ([1, 7, 3], 2), ([1, 8, 3, 4], 3), ([7, 8, 9], 4),
                                                           *[([1, 20 + k, 3], 10 + k) for k in range(12)]])]
    s = PlanSupport.__new__(PlanSupport)
    s._same_model = lambda e: iter([e for e, _ in rows])
    s._finished = lambda i, kind: [(None, circuit(TokenProb(token="t", token_id=dict((e.id, t) for e, t in rows)[i], prob=0.9),
                                                  (1, 1, 11, 6.0)).model_dump(mode="json") | {"graph_job_id": i, "excluded": []})]
    s._load = lambda i: {"logit_targets": [{"token_id": dict((e.id, t) for e, t in rows)[i], "prob": 0.9}]}
    found = s._like_prompts(exp("x", [1, 2, 3]), {1: 0.8, 2: 0.1})
    assert [c.target.token_id for _, c, _ in found] == [2, *range(10, 20)] and found[0][2] == 0.1


def test_further_prompts_need_four_comparisons_each(g):  # noqa: F811
    rows = [(Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z"), TokenProb(token=" x", token_id=5, prob=0.5),
             [FeatureSite(layer=0, position=1, feature=10)]) for i in range(5)]
    s, h = tpl.across(spec_of(g), rows), res(-0.1)
    few, less = res(-0.2, controls=(-0.01,) * 4), res(-0.2, controls=(-0.01,) * 3)
    good = vd.assess_across(s, [few] * 5, [h] * 5)
    assert good["id"] == "supported" and "compared with 4 similar features" in good["reasons"][0]
    assert vd.assess_across(s, [few] * 3 + [less] * 2, [h] * 5)["id"] == "partial"
    beaten = res(-0.2, controls=(-0.01, -0.01, -0.01, -0.3))
    assert vd.assess_across(s, [few] * 3 + [beaten] * 2, [h] * 5)["id"] == "partial"
    old = s.model_copy(update={"template_version": 2, "min_controls": 10})
    assert vd.assess_across(old, [few] * 5, [h] * 5)["id"] == "partial"  # approved before Amendment 1
    assert vd.assess(spec_of(g), [few], h)["id"] == "partial"  # the first prompt still needs 10
    assert "at least 4" in s.prediction.text


def test_several_prompts(g):  # noqa: F811
    base, answer = spec_of(g), TokenProb(token=" x", token_id=5, prob=0.5)
    rows = [(Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z"), answer,
             [FeatureSite(layer=0, position=q, feature=10) for q in (1, 2)][:i]) for i in (0, 1, 2, 2, 2)]
    s = tpl.across(base, rows)
    assert s.absent == ["p0"] and len(s.tests) == len(s.confirm) == 4 and "at least 4 of 5" in s.prediction.text
    assert [t.params.target_token_id for t in s.tests] == [5] * 4 and len(s.tests[1].params.interventions) == 2
    yes, no, odd, h = res(-0.2), res(0.0), res(-0.2, frozen=0.0), res(-0.1)
    verdict = lambda rs, hs: vd.assess_across(s, rs, hs)["id"]  # noqa: E731
    assert verdict([yes] * 4, [h] * 4) == "supported"
    assert verdict([yes, yes, yes, no], [h, h, h, None]) == "not_supported"  # the absent prompt counts too
    assert verdict([yes, yes, yes, odd], [h, h, h, None]) == "inconclusive"
    assert verdict([yes] * 4, [h, h, h, None]) == "partial"
    assert [vd.needed_prompts(n) for n in (5, 6, 7, 10)] == [4, 5, 6, 8]


# --- through the API ---------------------------------------------------------------------------------


def test_every_approved_test_gets_a_verdict_and_a_report(ready):  # noqa: F811
    api, exp, graph_id, _ = ready  # noqa: F811
    seen = {}
    for p in _suggest(api, exp, graph_id)["plans"]:
        assert p["verdict"] is None and p["confirm_job_ids"] == []
        api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
        done = _settle(api, exp, p["id"])
        assert done["state"] == "done" and done["verdict"]["id"] in vd.LABELS
        if done["verdict"]["id"] == "invalid":  # the fake graph also lists features the fake model does not have
            assert "not active" in done["verdict"]["reasons"][0], done["verdict"]
        seen[p["spec"]["template"]] = done
        ran = [j for j in done["confirm_job_ids"] if j]
        if done["verdict"]["id"] in ("not_supported", "inconclusive"):
            assert ran == []
        md = api.get(f"/api/plans/{p['id']}/report?format=md").text
        heads = [x[3:].split(" `")[0] for x in md.splitlines() if x.startswith("## ")]
        assert heads == ["Hypothesis", "Original graph", "Intervention details", "Expected result", "Observed result", "Comparison",
                         "Limitations", "Conclusion"]
        assert done["verdict"]["label"] in md
    assert "<h2>" in api.get(f"/api/plans/{p['id']}/report").text
    tally = api.get(f"/api/experiments/{exp}/plans").json()["tally"]
    assert sum(tally["verdicts"].values()) == tally["finished"] == len(_plans(api, exp))
    assert "Verdicts: " in api.get(f"/api/experiments/{exp}/report?format=md").text


def _settle(api, exp, plan_id) -> dict:  # noqa: F811
    """Wait for the first tests, then for the second runs that reading the plan starts."""
    p = _finish(api, exp, plan_id)
    for j in filter(None, p["confirm_job_ids"]):
        _wait(api, j)
    return next(x for x in _plans(api, exp) if x["id"] == plan_id)


@pytest.fixture
def passes(monkeypatch):
    """Every first test passes, so the second run is due; the verdict is then "supported"."""
    monkeypatch.setattr(vd, "wants_confirmation", lambda spec, results: True)
    real = vd.assess
    monkeypatch.setattr(vd, "assess", lambda s, r, h=None, others=(): real(s, r, h, others) | {"id": "supported" if h else "partial"})


def test_the_second_run_starts_by_itself_once_and_survives_a_worker_that_is_down(ready, passes, monkeypatch):  # noqa: F811
    from aimd.ports import WorkerUnavailableError

    api, exp, graph_id, _ = ready  # noqa: F811
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == "needed")
    real, sent = api.app.state.worker.submit, []
    with monkeypatch.context() as m:
        def once(request):
            if sent:
                raise WorkerUnavailableError("down")
            sent.append(request)
            return real(request)
        m.setattr(api.app.state.worker, "submit", once)
        p = api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).json()
        _wait(api, p["job_ids"][0])
        waiting = next(x for x in _plans(api, exp) if x["id"] == p["id"])
        assert waiting["state"] == "queued" and "not start yet" in waiting["message"] and waiting["verdict"] is None
    done = _settle(api, exp, p["id"])
    assert done["state"] == "done" and done["verdict"]["id"] == "supported" and len(done["confirm_job_ids"]) == 1
    iv = api.get(f"/api/jobs/{done['confirm_job_ids'][0]}/result").json()["interventions"][0]
    assert (iv["op"], iv["scale"]) == ("scale", 0.5)
    _plans(api, exp)
    jobs = [j for j in api.get(f"/api/experiments/{exp}").json()["jobs"] if j["job_type"] == "intervene"]
    assert len(jobs) == 2  # reading it again starts nothing


def test_a_swap_runs_its_comparisons_only_after_it_passed(ready, monkeypatch):  # noqa: F811
    from aimd.api.plan_routes import PlanSupport
    from aimd.contracts import JobType

    api, exp, graph_id, _ = ready  # noqa: F811
    _run(api, exp, {"kind": "circuit", "prompt": PROMPT, "graph_job_id": graph_id, "size": 5})
    real = PlanSupport._like_prompts

    def like(self, e, here):
        mine = CircuitResult.model_validate(next(r for _, r in self._finished(e.id, JobType.circuit)))
        assert real(self, e, here) == []
        return [(e.model_copy(update={"prompt": f"like {i}"}), mine.model_copy(update={
            "target": TokenProb(token=f" t{i}", token_id=500 + i, prob=0.9), "features": mine.features[:2]}), 0.0) for i in range(5)]
    monkeypatch.setattr(PlanSupport, "_like_prompts", like)
    passed = []
    monkeypatch.setattr(vd, "wants_confirmation", lambda spec, results: bool(passed))
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == "swap")
    assert len(p["spec"]["confirm"]) == 5 and "partially supported" in p["spec"]["checks"]["notes"][0]
    api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    done = _settle(api, exp, p["id"])
    assert done["state"] == "done" and not any(done["confirm_job_ids"])
    passed.append(True)
    done = _settle(api, exp, p["id"])
    assert done["state"] == "done" and len(set(done["confirm_job_ids"])) == 5 and all(done["confirm_job_ids"])
    assert "of 4" in done["outcome"]["parts"][-1]["measured"]
    md = api.get(f"/api/plans/{p['id']}/report?format=md").text
    assert "like 4" in md and "other circuits" in md


def test_a_failed_second_run_can_be_started_again(ready, passes, monkeypatch):  # noqa: F811
    from aimd.worker.fake_runtime import FakeRuntime

    api, exp, graph_id, _ = ready  # noqa: F811
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == "needed")
    real = FakeRuntime._intervene

    def broken(self, ids, q, *a):
        if q.interventions[0].op == "scale":
            raise RuntimeError("half failed")
        return real(self, ids, q, *a)
    monkeypatch.setattr(FakeRuntime, "_intervene", broken)
    api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    bad = _settle(api, exp, p["id"])
    assert bad["state"] == "failed" and bad["verdict"]["id"] == "invalid"
    monkeypatch.setattr(FakeRuntime, "_intervene", real)
    assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).status_code == 202
    good = _settle(api, exp, p["id"])
    assert good["state"] == "done" and good["verdict"]["id"] == "supported" and good["job_ids"] == bad["job_ids"]


def test_checking_a_supported_result_on_other_prompts(ready, passes, monkeypatch):  # noqa: F811
    from aimd.api.plan_routes import PlanSupport

    api, exp, graph_id, _ = ready  # noqa: F811
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == "needed")
    assert api.get(f"/api/plans/{p['id']}/prompts").status_code == 409  # not run yet
    api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    _settle(api, exp, p["id"])
    others = []
    for w in ("so", "now", "called", "here", "about"):
        other = _experiment(api, f"{PROMPT} {w}")
        _run(api, other, {"kind": "attribute", "prompt": f"{PROMPT} {w}"})
        others.append(other)
    listed = api.get(f"/api/plans/{p['id']}/prompts").json()
    assert {x["experiment_id"] for x in listed["prompts"]} == set(others) and listed["min"] == 5
    assert api.post(f"/api/plans/{p['id']}/across", json={"experiment_ids": others[:4]}).status_code == 400
    # The fake graphs share no feature.
    r = api.post(f"/api/plans/{p['id']}/across", json={"experiment_ids": others})
    assert r.status_code == 400 and "nothing to switch off" in r.json()["error"]["message"]
    first = []

    def shared(self, job_id, graph, layer, feature):
        first.append(job_id)
        return [] if job_id == first[0] else [FeatureSite(layer=layer, position=2, feature=feature)]
    monkeypatch.setattr(PlanSupport, "_places", shared)
    r = api.post(f"/api/plans/{p['id']}/across", json={"experiment_ids": others})
    assert r.status_code == 201, r.text
    new = next(x for x in r.json()["plans"] if x["spec"]["template"] == "across")
    assert new["state"] == "suggested" and (len(new["spec"]["tests"]), len(new["spec"]["absent"])) == (4, 1)
    assert api.post(f"/api/plans/{p['id']}/across", json={"experiment_ids": others}).status_code == 409
    api.post(f"/api/plans/{new['id']}/approve", json={"fingerprint": new["fingerprint"]})
    done = _settle(api, exp, new["id"])
    assert done["state"] == "done" and len(done["outcome"]["parts"]) == 5 and done["verdict"]["prompts"]["tested"] == 5
    assert done["verdict"]["prompts"]["supported"] == len(new["spec"]["tests"])
    assert "Only the listed prompts" in api.get(f"/api/plans/{new['id']}/report?format=md").text


def test_hidden_graph_features_count_as_places():
    from aimd.api.plan_routes import PlanSupport

    class Store:
        def get_result(self, key):
            return {"nodes": [{"kind": "feature", "layer": 1, "feature": 5, "position": q} for q in (0, 3)]}
    support = PlanSupport.__new__(PlanSupport)
    support.store = Store()
    shown = {"nodes": [{"kind": "feature", "layer": 1, "feature": 5, "position": 2}, {"kind": "feature", "layer": 1, "feature": 6, "position": 4}]}
    assert [x.position for x in support._places("j", shown, 1, 5)] == [2, 3]  # never the first word


def test_a_database_from_before_verdicts_opens(tmp_path):
    from sqlalchemy import create_engine, text

    from aimd.storage import SqlExperimentStore

    url = f"sqlite:///{(tmp_path / 'a.db').as_posix()}"
    SqlExperimentStore(url, tmp_path / "r")
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text("ALTER TABLE experiment_plans DROP COLUMN confirm_job_ids"))
    engine.dispose()
    SqlExperimentStore(url, tmp_path / "r")
    with create_engine(url).connect() as c:
        assert "confirm_job_ids" in [r[1] for r in c.execute(text("PRAGMA table_info(experiment_plans)"))]
