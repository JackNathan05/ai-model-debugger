"""Verdicts (ADR-010): the rules, the published Dallas example, the second run at half strength, and the new templates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aimd.api import plans as tpl
from aimd.api import verdicts as vd
from aimd.contracts import ActiveFeature, CircuitResult, Experiment, FeatureSite, TokenProb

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
    (res(-0.2, controls=[-0.01] * 9 + [0.3]), None, "partial", "1 of its 10 comparisons moved the answer as much"),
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
    assert v["label"] == vd.LABELS[verdict] and v["conclusion"].startswith(vd.CONCLUSIONS[verdict].split("{alike}")[0])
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
    assert v["rival"].startswith("It did more than each of 10") and "This does not exclude the other explanation" in v["rival"] and v["against_graph"] is None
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
    assert kind(-0.2, -0.1, -0.12) == "Compatible with adding up"
    assert kind(-0.036, 0.0, -0.036) == "Cannot be told"  # adding up means nothing when one of them does nothing
    assert kind(-0.255, -0.418, 0.054) == "They pull in opposite directions"
    assert kind(-0.04, -0.02, -0.02) == "Too small to tell"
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
    assert out["interaction"]["label"] == "Compatible with adding up"
    pair = pair.model_copy(update={"target": pair.target.model_copy(update={"prob": 0.5})})
    judge = lambda *d: vd.assess(pair, [res(x) for x in d], res(d[0] / 2))  # noqa: E731
    assert judge(-0.2, -0.1, -0.1)["id"] == judge(-0.2, -0.2, -0.2)["id"] == judge(-0.2, 0.0, 0.0)["id"] == "supported"
    passenger = judge(-0.2, -0.2, -0.01)
    assert passenger["id"] == "partial" and "switching off B does not lower the answer by 3 points" in passenger["reasons"][0]


def test_the_texts_do_not_say_more_than_was_measured(g):  # noqa: F811
    small = vd.assess(spec_of(g), [res(-0.02)])
    assert small["id"] == "not_supported" and small["rival"].startswith("Does not apply")
    r = res(-0.2)
    for i, c in enumerate(r["controls"]):  # the same three features, switched off at ten words
        c["interventions"] = [{"layer": 1, "feature": i % 3, "position": 90 + i}]
    old = spec_of(g).model_copy(update={"template_version": 4})
    v = vd.assess(old, [r], res(-0.1))  # approved before Amendment 3: a warning only
    assert v["id"] == "supported" and "10 comparisons with similar features, 0 of them at the tested word and only 3 of them different" in v["conclusion"]
    assert "Only 3 different features were compared" in next(c["text"] for c in v["checks"] if c["key"] == "controls")
    lost = vd.assess(spec_of(g), [res(-0.2, controls=[-0.3] + [0.0] * 9)], res(-0.1))
    assert lost["id"] == "partial" and "at least one part of the prediction" in lost["conclusion"]
    label = lambda level, delta, **kw: tpl.evidence_label({"evidence": {"level": level, "label": "x"}, "controls": [{}] * 10, **kw}, delta)  # noqa: E731
    assert label(0, -0.043).startswith("Below the cut-offs: with attention free")
    assert "answer itself moved by less than 5 points" in label(1, 0.0) and label(1, -0.2) == "x"
    assert label(2, -0.2) == "Larger than all 10 comparisons on this prompt"  # also for results saved with stronger words
    assert label(2, -0.2, circuit_job_id="c") == "Larger than 10 random sets of features, which are only loosely alike"
    near = {"applied": [off()], "controls": [{"interventions": [{"position": 1 + i // 3}]} for i in range(10)]}
    assert label(2, -0.2, **near) == "Larger than all 10 comparisons on this prompt, 3 of them at the changed word, so this level says little"
    assert tpl.outcome(spec_of(g), [res(-0.2)])["answer"]["moved"] == -0.2


@pytest.mark.parametrize("different, further, verdict", [
    (4, False, "partial"), (5, False, "supported"), (10, False, "supported"),
    (3, True, "partial"), (4, True, "supported")])  # a further prompt needs only 4 comparisons, so 4 different features
def test_supported_needs_enough_different_features(g, different, further, verdict):  # noqa: F811
    r, s = res(-0.2), spec_of(g)
    s = s.model_copy(update={"min_controls": tpl.ACROSS_CONTROLS}) if further else s
    for i, c in enumerate(r["controls"]):
        c["interventions"] = [{"layer": 1, "feature": i % different, "position": s.features[0].position}]
    v = vd.assess(s, [r], res(-0.1))
    assert s.template_version == tpl.VERSION and v["id"] == verdict
    assert vd.wants_confirmation(s, [r])  # half strength still runs, so the report is complete
    r["controls"][0]["interventions"] = [{"layer": f.layer, "feature": f.feature, "position": 1} for f in s.features]
    assert vd.compared(s, r)["different"] == different - (different == 10)  # the tested feature at another word does not count
    if verdict == "partial":
        assert "are needed for \"supported\"" in v["reasons"][0]
    for c in r["controls"][vd.enough_different(s) - 1:]:
        c["interventions"][0]["position"] = 80  # a comparison at another word does not count any more
    away = vd.assess(s, [r], res(-0.1))
    assert away["id"] == "partial" and "needed for \"supported\"" in away["reasons"][0]
    assert vd.assess(s.model_copy(update={"template_version": 5}), [r], res(-0.1))["id"] == verdict  # finished ones keep theirs


def test_the_report_gives_numbers_instead_of_strong_words(g):  # noqa: F811
    v = vd.assess(spec_of(g), [res(-0.083, controls=[-0.064] + [0.01] * 9)], res(-0.05))
    assert v["id"] == "supported" and "The closest one: -6.4 points, against -8.3 points." in v["rival"]
    lost = vd.assess(spec_of(g), [res(-0.083, controls=[0.09] + [0.0] * 9)])
    assert lost["rival"].startswith("Not settled, because what did as much went the other way: 1 of its 10 comparisons moved the answer as much or more")
    assert "It moved the answer +9.0 points, against -8.3 points. 0 of the 10 moved the answer the same way by the predicted size, and 1 the other way. 9 of the 10" in lost["rival"]
    two = vd.assess(spec_of(g), [res(-0.083, controls=[0.09, -0.1] + [0.0] * 8)])
    assert two["rival"].startswith("Not excluded: 2 of its 10") and "They moved the answer -10.0 points and +9.0 points" in two["rival"]
    assert vd.assess(spec_of(g), [res(-0.02, controls=[0.09] * 10)])["rival"].startswith("Does not apply")  # no effect to explain
    s = spec_of(g)
    s = s.model_copy(update={"target": s.target.model_copy(update={"prob": 0.061})})
    low = " ".join(vd.assess(s, [res(-0.055, before=0.061)], res(-0.03, before=0.061))["reasons"])
    assert "starts at 6.1%, so the predicted 5 points are 82% of all it can lose" in low
    ab = spec_of(g, "contributes")
    ten = [{"delta_target_prob": 0, "watched": [{"layer": 1, "position": 1, "feature": 11, "before": 2.0, "after": 1.99}]}] * 10
    link = vd.assess(ab, [res(0.0, watched=-1.0) | {"controls": ten}], res(0, watched=-0.4))
    assert "does not show that the answer depends" in link["conclusion"]
    # Level 2 is one comparison. When another check on the same effect fails, its label says so.
    r = res(-0.2, frozen=-0.01)
    r["evidence"]["level"] = 2
    out, v = tpl.outcome(s, [r]), vd.assess(spec_of(g), [r])
    assert vd.effect_label(out, v).endswith("Not all checks held: both attention modes")
    everywhere = " ".join(json.dumps(vd.assess(spec_of(g, t), [res(d), res(d / 2)], h)) for t in ("needed", "direct") for d in (-0.2, 0.2, 0.0)
                          for h in (None, res(-0.1)))
    assert "uled out" not in everywhere and "pecific effect" not in everywhere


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
    assert v["id"] == "partial" and "No random sets" in v["reasons"][0] and v["rival"].startswith("Not tested")
    old = s.model_copy(update={"template_version": 2})  # approved before Amendment 1: the rules it was locked under
    v = vd.assess(old, [ok], res(0.0, (), before=0.01, top=top))
    assert v["id"] == "partial" and "no tested way" in v["reasons"][0] and "Half strength" in v["reasons"][1]
    assert vd.assess(s, [res(0.3, (), before=0.01)])["id"] == "invalid"  # the graph's own answer is missing


def _swap(g, n, **found):  # noqa: F811
    b = builder(g, circuit_job_id="c")
    b.circuit = circuit(b.found.target, (0, 1, 10, 1.0), (1, 1, 11, 2.0))
    b.found = b.found.model_copy(update={"swap_sets": [[ActiveFeature(layer=1, position=1, feature=11, activation=1.0 + i),
                                                        ActiveFeature(layer=1, position=1, feature=60 + i, activation=4.0)] for i in range(1, n + 1)]})
    b.swap = (Experiment(id="e0", prompt="p0", load=LOAD, created_at="2026-12-26T00:00:00Z"),
              circuit(TokenProb(token=" t0", token_id=90, prob=0.9), (1, 1, 11, 1.0), (1, 1, 60, 4.0)), 0.01)
    s = b.swap_test()
    return s, [{"token_id": s.baseline.token_id, "token": "x", "prob": s.baseline.prob}]


@pytest.mark.parametrize("n, others, says", [
    (10, [0.29] * 10, "match the circuit only loosely"),
    (10, [0.29] * 9 + [0.3], "1 of 10 random sets from the source prompt raised it as much"),
    (10, [-0.5] * 10, "match the circuit only loosely"),  # only a rise counts against it
    (0, [], "No random sets"),
])
def test_a_swap_is_compared_with_random_sets_of_its_source(g, n, others, says):  # noqa: F811
    s, top = _swap(g, n)
    run = lambda d: res(d, (), before=0.01, top=top)  # noqa: E731
    assert s.source_experiment_id == "e0" and s.template_version == tpl.VERSION
    assert len(s.confirm) == 1 + n and all(t.params.target_token_id == 90 and t.params.modes == ["free"] for t in s.confirm[1:])
    if n:
        # This prompt's own circuit is off in every comparison, as in the swap itself.
        assert [(i.feature, i.op, i.scale, i.value) for i in s.confirm[1].params.interventions] == [
            (10, "suppress", None, 0), (11, "scale", 1.0, 0), (61, "set", None, 4.0)]
    assert ("random sets" in s.prediction.text) == (n > 0)
    assert vd.wants_confirmation(s, [run(0.3)]) and not vd.wants_confirmation(s, [run(0.01)])
    v = vd.assess(s, [run(0.3)], run(0.0), [run(x) for x in others])
    assert v["id"] == "partial" and says in v["reasons"][0] and len(v["reasons"]) == 1  # never more than partial, and half does not count
    assert next(c for c in v["checks"] if c["key"] == "half")["status"] == "warning"
    parts = tpl.outcome(s, [run(0.3)], [run(x) for x in others])["parts"]
    assert len(parts) == (2 if n else 1) and parts[-1]["met"] is ("raised it as much" not in says)
    if n:
        assert vd.assess(s, [run(0.3)], run(0.1), [res(0.1, (), before=0.01)] * n)["id"] == "invalid"  # a comparison on another setup


@pytest.mark.parametrize("n, others, verdict, says", [
    (10, [0.29] * 10, "supported", "every safeguard"),
    (10, [0.29] * 9 + [0.3], "partial", "1 of 10 other circuits raised it as much"),
    (10, [-0.5] * 10, "supported", "every safeguard"),
    (9, [0.1] * 9, "partial", "10 are needed"),
    (3, [0.1] * 3, "partial", "10 are needed"),
    (2, [0.1] * 2, "partial", "at least 3 are needed"),
])
def test_a_swap_approved_under_amendment_1_keeps_its_rules(g, n, others, verdict, says):  # noqa: F811
    s, top = _swap(g, 10)
    s = tpl.with_text(s.model_copy(update={"template_version": 3, "source_experiment_id": None, "confirm": s.confirm[:1 + n]}))
    run = lambda d: res(d, (), before=0.01, top=top)  # noqa: E731
    assert (f"circuit of any of {n} other prompts" in s.prediction.text) == (n >= 3)
    v = vd.assess(s, [run(0.3)], run(0.0), [run(x) for x in others])
    assert v["id"] == verdict and says in v["reasons"][0] and len(v["reasons"]) == 1
    if verdict == "supported":
        assert "similar features" not in v["conclusion"] and "rose more than with the circuit of any of 10" in v["rival"]


def test_the_verdict_says_when_the_graphs_top_features_were_not_compared(g):  # noqa: F811
    left = [{"layer": 0, "position": 1, "feature": 5}]
    v = vd.assess(spec_of(g), [res(-0.2) | {"controls_left_out": left}], res(-0.1))
    assert v["id"] == "supported" and "10 features the graph rates highest" in v["conclusion"]
    assert "1 similar feature was left out" in v["checks"][0]["text"]
    old = vd.assess(spec_of(g), [res(-0.2)], res(-0.1))  # a run that did not leave any out does not claim it
    assert old["conclusion"] == vd.CONCLUSIONS["supported"].replace("{alike}", "10 similar features") and "left out" not in old["checks"][0]["text"]


def test_the_source_of_a_swap_is_the_one_used_least():
    N = SimpleNamespace
    from aimd.api.plan_routes import PlanSupport

    def exp(i):
        return Experiment(id=i, prompt=i, load=LOAD, created_at="2026-12-26T00:00:00Z")
    s = PlanSupport.__new__(PlanSupport)
    c = circuit(TokenProb(token="t", token_id=9, prob=0.9), (1, 1, 11, 6.0))
    s._like_prompts = lambda e, here: [(exp(i), f"job-{i}", c) for i in ("new", "mid", "old")]
    s._same_model = lambda e: iter([exp("other")])
    plans = {"me": [], "other": []}
    s.store = N(list_plans=lambda i: [N(status=st, spec=N(source_experiment_id=src)) for st, src in plans[i]])
    pick = lambda: s._source(exp("me"), {1: 0.9})[0].id  # noqa: E731
    assert pick() == "new"
    plans["me"] = [("suggested", "new")]
    assert pick() == "new"  # searching again does not change it
    plans["other"] = [("approved", "new"), ("dismissed", "mid")]
    assert pick() == "mid"
    plans["me"] = [("dismissed", "mid")]
    assert pick() == "old"
    assert s._source(exp("me"), {9: 0.99}) is None  # that answer cannot rise by 5 points here


def test_like_prompts_have_the_same_shape_and_answers_of_their_own():
    from aimd.api.plan_routes import PlanSupport

    def exp(i, ids):
        return Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z", input_token_ids=ids)
    # answer 1 is this prompt's own, and 2 comes up twice
    rows = [(exp(i, ids), t) for i, (ids, t) in enumerate([([1, 5, 3], 1), ([1, 6, 3], 2), ([1, 7, 3], 2), ([1, 8, 3, 4], 3), ([7, 8, 9], 4),
                                                           *[([1, 20 + k, 3], 10 + k) for k in range(12)]])]
    s = PlanSupport.__new__(PlanSupport)
    s._same_model = lambda e: iter([e for e, _ in rows])
    s._finished = lambda i, kind: [(SimpleNamespace(job_id=f"job-{i}"), circuit(TokenProb(token="t", token_id=dict((e.id, t) for e, t in rows)[i], prob=0.9),
                                                  (1, 1, 11, 6.0)).model_dump(mode="json") | {"graph_job_id": i, "excluded": []})]
    s._load = lambda i: {"logit_targets": [{"token_id": dict((e.id, t) for e, t in rows)[i], "prob": 0.9}]}
    found = s._like_prompts(exp("x", [1, 2, 3]), {1: 0.8, 2: 0.1})
    assert [c.target.token_id for _, _, c in found] == [2, *range(10, 22)] and found[0][1] == "job-e1"


def test_further_prompts_need_four_comparisons_each(g):  # noqa: F811
    rows = [(Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z"), TokenProb(token=" x", token_id=5, prob=0.5),
             [FeatureSite(layer=0, position=1, feature=10)], f"graph{i}") for i in range(5)]
    s, h = tpl.across(spec_of(g), rows), res(-0.1)
    assert [t.params.control_graph_job_id for t in s.tests] == [f"graph{i}" for i in range(5)]  # each prompt has its own top features
    few, less = res(-0.2, controls=(-0.01,) * 4), res(-0.2, controls=(-0.01,) * 3)
    good = vd.assess_across(s, [few] * 5, [h] * 5)
    assert good["id"] == "supported" and "did more than each of 4 similar features" in good["reasons"][0]
    assert vd.assess_across(s, [few] * 3 + [less] * 2, [h] * 5)["id"] == "inconclusive"  # 2 are open: too few comparisons
    beaten = res(-0.2, controls=(-0.01, -0.01, -0.01, -0.3))
    assert vd.assess_across(s, [few] * 3 + [beaten] * 2, [h] * 5)["id"] == "not_supported"
    six = s.model_copy(update={"template_version": 6})  # finished ones keep their verdict
    assert [vd.assess_across(six, [few] * 3 + [x] * 2, [h] * 5)["id"] for x in (less, beaten)] == ["partial"] * 2
    old = s.model_copy(update={"template_version": 2, "min_controls": 10})
    assert vd.assess_across(old, [few] * 5, [h] * 5)["id"] == "partial"  # approved before Amendment 1
    assert vd.assess(spec_of(g), [few], h)["id"] == "partial"  # the first prompt needs 5
    assert "at least 4" in s.prediction.text


def test_several_prompts(g):  # noqa: F811
    base, answer = spec_of(g), TokenProb(token=" x", token_id=5, prob=0.5)
    rows = [(Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-26T00:00:00Z"), answer,
             [FeatureSite(layer=0, position=q, feature=10) for q in (1, 2)][:i], "g") for i in (0, 1, 2, 2, 2)]
    s = tpl.across(base, rows)
    assert s.absent == ["p0"] and len(s.tests) == len(s.confirm) == 4 and "at least 4 of 5" in s.prediction.text
    assert [t.params.target_token_id for t in s.tests] == [5] * 4 and len(s.tests[1].params.interventions) == 2
    yes, no, odd, h = res(-0.2), res(0.0), res(-0.2, frozen=0.0), res(-0.1)
    verdict = lambda rs, hs: vd.assess_across(s, rs, hs)["id"]  # noqa: E731
    assert verdict([yes] * 4, [h] * 4) == "supported"
    assert verdict([yes, yes, yes, no], [h, h, h, None]) == "not_supported"  # the absent prompt counts too
    assert verdict([yes, yes, yes, odd], [h, h, h, None]) == "not_supported"  # only one attention mode: it can never become a yes
    assert verdict([yes] * 4, [h, h, h, res(-0.01)]) == "not_supported"  # less than a quarter at half strength
    assert verdict([yes] * 4, [h, h, h, None]) == "inconclusive"
    six = s.model_copy(update={"template_version": 6})
    old = vd.assess_across(six, [yes, yes, yes, odd], [h, h, h, None])
    assert old["id"] == "inconclusive" and "Under the rules this test was approved with" in old["conclusion"]
    assert [m["says"] for m in old["prompts"]["moved"]] == [True, True, True, False]  # what is said about each prompt is right in any case
    assert [vd.needed_prompts(n) for n in (5, 6, 7, 10)] == [4, 5, 6, 8]


def test_a_failed_part_is_never_called_open(g):  # noqa: F811
    """ADR-010 Amendment 5, over many made-up results, by a check that does not use the app's own rules."""
    import importlib.util
    import random
    spec = importlib.util.spec_from_file_location("nothing_hidden", Path(__file__).parents[1] / "experiments/nothing_hidden.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    rng, seen = random.Random(5), set()
    move = lambda: rng.choice([0.0, 0.02, -0.02, 0.06, -0.06, -0.06, -0.2, -0.2, -0.2])  # noqa: E731

    def one(before=0.5):
        return res(max(move(), -before), [rng.choice([0.0, 0.01, -0.01, 0.01, move()]) for _ in range(rng.choice([0, 1, 3, 4, 5, 10]))], max(move(), -before), before=before)

    rows = [(Experiment(id=f"e{i}", prompt=f"p{i}", load=LOAD, created_at="2026-12-29T00:00:00Z"), TokenProb(token=" x", token_id=5, prob=0.5),
             [FeatureSite(layer=0, position=1, feature=10)], "g") for i in range(5)]
    many = tpl.across(spec_of(g), rows)
    needed, direct = spec_of(g), spec_of(g, "direct")
    for i in range(1500):
        s = (many, needed, direct)[i % 3]
        if s is many:
            low = i % 7 == 0
            results = [res(-0.2, (-0.01,) * 5) if rng.random() < 0.6 else one() for _ in range(5)]
            if low:
                results[0] = one(0.04)
                s = s.model_copy(update={"tests": [s.tests[0].model_copy(update={"target": TokenProb(token=" x", token_id=5, prob=0.04)}), *s.tests[1:]]})
            halves = [res(rng.choice([-0.1, -0.1, -0.1, -0.001])) if vd.wants_confirmation(vd.one_prompt(s, t), [r]) else None for t, r in zip(s.tests, results)]
            v = vd.assess_across(s, results, halves)
            out = tpl.outcome_across(s, results, [m["says"] for m in v["prompts"]["moved"]], halves)
        else:
            results = [one() for _ in s.tests]
            halves = [res(-0.1)] if vd.wants_confirmation(s, results) else [None]
            v, out = vd.assess(s, results, halves[0]), tpl.outcome(s, results)
        seen.add((s.template, v["id"]))
        if s is needed and 0 < len(results[0]["controls"]) < 5:  # the check itself does see the error of the earlier rules
            six = s.model_copy(update={"template_version": 6})
            before = {"spec": six.model_dump(mode="json"), "verdict": vd.assess(six, results), "outcome": tpl.outcome(six, results)}
            seen.add(("caught", bool(check.problems(before, results, [None]))))
        assert check.problems({"spec": s.model_dump(mode="json"), "verdict": v, "outcome": out}, results, halves) == [], (v, results)
    assert {("across", x) for x in ("supported", "not_supported", "inconclusive")} | {("direct", x) for x in ("supported", "partial", "not_supported", "inconclusive")} | {("caught", True)} <= seen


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

    api, exp, graph_id, _ = ready  # noqa: F811
    _run(api, exp, {"kind": "circuit", "prompt": PROMPT, "graph_job_id": graph_id, "size": 5})
    prompt = PROMPT.rsplit(" ", 1)[0] + " so"
    other = _experiment(api, prompt)
    their_graph = _run(api, other, {"kind": "attribute", "prompt": prompt})[0]["job_id"]
    theirs = _run(api, other, {"kind": "circuit", "prompt": prompt, "graph_job_id": their_graph, "size": 5})[0]["job_id"]

    def like(self, e, here):
        c = CircuitResult.model_validate(self._load(theirs))
        # The fake model often gives both prompts the same answer.
        return [(self.experiment(other), theirs, c.model_copy(update={"target": TokenProb(token=" t", token_id=500, prob=0.9)}))]
    monkeypatch.setattr(PlanSupport, "_like_prompts", like)
    real = PlanSupport._chosen_source
    monkeypatch.setattr(PlanSupport, "_chosen_source", lambda self, found, here: (
        x := real(self, found, here)) and (x[0], like(self, None, None)[0][2], 0.0))
    passed = []
    monkeypatch.setattr(vd, "wants_confirmation", lambda spec, results: bool(passed))
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == "swap")
    assert len(p["spec"]["confirm"]) == 11 and p["spec"]["source_experiment_id"] == other
    own = {(f["layer"], f["position"], f["feature"]) for f in api.get(f"/api/jobs/{theirs}/result").json()["features"]}
    for t in p["spec"]["confirm"][1:]:
        put = {(i["layer"], i["position"], i["feature"]) for i in t["params"]["interventions"] if i["op"] != "suppress"}
        assert len(put) == len(own) and not put & own
    api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    done = _settle(api, exp, p["id"])
    assert done["state"] == "done" and not any(done["confirm_job_ids"])
    passed.append(True)
    done = _settle(api, exp, p["id"])
    assert done["state"] == "done" and len(set(done["confirm_job_ids"])) == 11 and all(done["confirm_job_ids"])
    assert "of 10" in done["outcome"]["parts"][-1]["measured"]
    md = api.get(f"/api/plans/{p['id']}/report?format=md").text
    assert "random set 10 of 10" in md


def test_the_graph_whose_top_features_are_left_out_is_named_in_the_test(ready):  # noqa: F811
    api, exp, graph_id, _ = ready  # noqa: F811
    plans = _suggest(api, exp, graph_id)["plans"]
    assert {p["spec"]["tests"][0]["params"]["control_graph_job_id"] for p in plans
            if p["spec"]["template"] in ("needed", "direct", "together")} == {graph_id}
    assert all(p["spec"]["tests"][0]["params"]["control_graph_job_id"] is None for p in plans if p["spec"]["template"] == "contributes")
    found = api.get(f"/api/jobs/{plans[0]['spec']['suggest_job_id']}/result").json()
    assert all(c["fair_controls"] <= c["close_controls"] for c in found["candidates"])
    p = next(p for p in plans if p["spec"]["template"] == "needed")
    api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    done = _settle(api, exp, p["id"])
    assert api.get(f"/api/jobs/{done['job_ids'][0]}/result").json()["controls_left_out"] is not None  # the worker was told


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


@pytest.mark.parametrize("template", ["needed", "direct"])
def test_checking_a_supported_result_on_other_prompts(ready, passes, monkeypatch, template):  # noqa: F811
    from aimd.api.plan_routes import PlanSupport

    api, exp, graph_id, _ = ready  # noqa: F811
    p = next(p for p in _suggest(api, exp, graph_id)["plans"] if p["spec"]["template"] == template)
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
    assert r.status_code == 400 and "in none of the 5 graphs" in r.json()["error"]["message"]
    assert "carry over" not in r.json()["error"]["message"]  # nothing was measured there
    first = []

    def shared(self, job_id, graph, layer, feature):
        first.append(job_id)
        return [] if job_id == first[0] else [FeatureSite(layer=layer, position=2, feature=feature)]
    monkeypatch.setattr(PlanSupport, "_places", shared)
    r = api.post(f"/api/plans/{p['id']}/across", json={"experiment_ids": others})
    assert r.status_code == 201, r.text
    new = next(x for x in r.json()["plans"] if x["spec"]["template"] == "across")
    assert new["state"] == "suggested" and (len(new["spec"]["tests"]), len(new["spec"]["absent"])) == (4, 1)
    assert all(len(t["params"]["interventions"]) == 1 and t["params"]["controls"] for t in new["spec"]["tests"])  # nothing held, all compared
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
