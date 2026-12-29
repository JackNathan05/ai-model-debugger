"""Suggested experiments (ADR-009): what a graph offers, the templates, the locked prediction, and approval."""

from __future__ import annotations

import numpy as np
import pytest

from aimd.api import plans as tpl
from aimd.contracts import ActiveFeature, Experiment, FeatureRef, FeatureSite, InterveneParams, PlanSpec, SuggestParams
from aimd.worker import JobFailure
from aimd.worker.interventions import pick_controls, pick_word_controls, reaches, validate
from aimd.worker.suggest import ActiveFeatures, suggest

from test_circuits import PROMPT, _circuit, _experiment, api, applied, graph  # noqa: F401  (api is a fixture)
from test_intervention import LOAD, _run, _wait

OTHER = "Paris is in"


# --- what a graph offers ---------------------------------------------------------------------------


@pytest.fixture
def g():
    # f0 (layer 0) feeds f1 (layer 1) with 40% of its input and the output directly; f1 pushes the output up, f2 down.
    return graph({("o0", "f0"): 3, ("o0", "f1"): 5, ("o0", "f2"): -2, ("f1", "f0"): 4, ("f1", "t1"): 6, ("f0", "t1"): 1,
                  ("f2", "t0"): 1, ("o0", "f3"): 1, ("f3", "t0"): 1},
                 [(0, 1, 10), (1, 1, 11), (1, 1, 12), (1, 0, 13)], targets=((7, 0.5), (8, 0.3)))


def active(*rows) -> ActiveFeatures:
    return ActiveFeatures(np.array([r[:3] for r in rows]), np.array([float(r[3]) for r in rows]))


def params(**kw) -> SuggestParams:
    return SuggestParams(prompt="x", graph_job_id="g", **kw)


SITES = [(0, 1, 10, 1), (1, 1, 11, 2), (1, 1, 12, 3), (1, 1, 50, 1), (1, 1, 51, 3), (1, 1, 52, 3.1), (0, 2, 10, 4), (1, 0, 13, 4)]


def test_a_graph_offers_its_strongest_features_with_what_they_feed(g):
    r = suggest(g, active(*SITES), params(input_tokens=["a", "b"]))
    assert r.is_top and [(c.layer, c.position, c.feature) for c in r.candidates] == [(0, 1, 10), (1, 1, 11), (1, 1, 12)]
    a, b, down = r.candidates  # the feature at the first word is left out
    total = 11
    assert b.share == pytest.approx(5 / total) and a.share == pytest.approx((3 + 5 * 0.4) / total)
    assert a.direct_share == pytest.approx(3 / 5) and a.feeds_share == pytest.approx(1)
    assert [(x.feature, x.weight, round(x.input_share, 3)) for x in a.supplies] == [(11, 4, 0.4)]
    assert a.other_words[0].position == 2 and down.net < 0 and down.direct == -2
    # 12 fires at 3 and 50 at 1 are inside 1 to 3; 51 is too, and so is 10 one layer below; 52 and the first word's 13 are not.
    assert b.close_controls == 4


def word_controls(rows, *tested, n=20, seed=0, length=lambda layer, f: 1.0, reach=reaches(8, 4), avoid=()):
    table = {}
    for layer, pos, f, v in rows:
        table.setdefault((layer, pos), {})[f] = v
    plans, left, note = pick_word_controls(applied(*tested), lambda la, p: table.get((la, p), {}), n, seed,
                                           lambda la, fs: {f: length(la, f) for f in fs}, reach, avoid)
    return [[(i.layer, i.position, i.feature) for i in p.interventions] for p in plans], [(x.layer, x.position, x.feature) for x in left], note


ROWS = [(layer, p, 10 * layer + f, v) for layer in range(8) for p in (1, 2, 3) for f, v in ((1, 1.0), (2, 1.5), (3, 1.51), (4, 0.5), (5, 0.4))]


def test_close_controls_equal_what_the_worker_can_build():
    a = active(*ROWS)
    for last in (None, 3):
        reach = reaches(8, 4, last and FeatureSite(layer=last, position=3, feature=9))
        got, _, note = word_controls(ROWS, (2, 2, 21, 1.0), reach=reach)
        assert a.close_controls(2, 2, 21, 1.0, reach) == len(got) == (8 if last else 14) and "Only" in note


def test_comparisons_are_at_the_tested_word_nearest_layer_first():
    for seed in range(5):
        got, left, note = word_controls(ROWS, (4, 2, 41, 1.0), n=10, seed=seed, avoid={(4, 2, 42), (4, 1, 41), (0, 2, 1), (4, 2, 45)})
        flat = [x for (x,) in got]
        assert len(set(flat)) == 10 and note is None and all(p == 2 for _, p, _ in flat) and (4, 2, 41) not in flat
        assert [abs(layer - 4) for layer, *_ in flat] == [0] + [1] * 6 + [2] * 3
        assert left == [(4, 2, 42)]  # only what would have fitted: 45 is too weak, the others are elsewhere
    assert word_controls(ROWS, (4, 2, 41, 1.0), n=10, seed=1)[0] != word_controls(ROWS, (4, 2, 41, 1.0), n=10, seed=2)[0]


def test_strength_decides_what_is_similar():
    # The same activation with a decoder vector ten times as long is a change ten times as strong.
    rows = [(1, 1, 1, 1.0), (1, 1, 2, 1.0), (2, 1, 3, 0.1), (2, 1, 4, 1.0)]
    long = lambda layer, f: 10.0 if layer == 2 else 1.0  # noqa: E731
    assert word_controls(rows, (1, 1, 1, 1.0), length=long)[0] == [[(1, 1, 2)], [(2, 1, 3)]]


def test_a_comparison_can_always_reach_what_is_measured():
    answer = reaches(8, 4)
    assert answer(7, 3) and answer(6, 2) and not answer(7, 2) and not answer(8, 3)  # the last layer at an earlier word reaches nothing
    link = reaches(8, 4, FeatureSite(layer=5, position=2, feature=1))
    assert link(4, 2) and link(4, 1) and not link(5, 2) and not link(4, 3)
    got = word_controls(ROWS, (4, 2, 41, 1.0), reach=link)[0]
    assert {layer for ((layer, *_),) in got} == {2, 3, 4}


def test_no_two_pairs_share_a_feature_and_each_half_stays_at_its_word():
    for second in ((4, 3, 41, 1.0), (4, 2, 42, 1.5)):  # at two words, and at one word where both look in the same place
        got = word_controls(ROWS, (4, 2, 41, 1.0), second)[0]
        used = [(layer, f) for pair in got for layer, _, f in pair]
        assert len(got) >= 5 and len(set(used)) == len(used) and all([p for _, p, _ in pair] == [2, second[1]] for pair in got)
        assert not {(4, 41), second[:3:2]} & set(used) or second[1] == 3
    assert "not active" in word_controls(ROWS, (4, 2, 99, 0.0))[2]


def test_comparisons_use_different_features_before_the_same_one_again():
    # At the tested word: feature 2. Elsewhere: 2 and 3 at three words, 4 at one word, and the tested feature 1 itself.
    table = {(1, 2): {1: 1.0, 2: 1.0}, (1, 3): {1: 1.0, 2: 1.0, 3: 1.0}, (1, 4): {2: 1.0, 3: 1.0}, (1, 5): {2: 1.0, 3: 1.0, 4: 1.0}}
    for seed in range(20):
        plans, _ = pick_controls(applied((1, 2, 1, 1.0)), lambda l, p: table.get((l, p), {}), 9, seed, positions=[1, 2, 3, 4, 5])
        picked = [p.interventions[0] for p in plans]
        assert picked[0].position == 2 and {i.feature for i in picked[:3]} == {2, 3, 4}  # the tested word first, then new ones
        assert len(plans) == 9 and len({(i.position, i.feature) for i in picked}) == 9  # none is lost


def test_nothing_to_suggest_is_a_plain_error():
    with pytest.raises(JobFailure, match="nothing to test"):
        suggest(graph({("o0", "e0"): 1}, [(0, 1, 1)]), active((0, 1, 1, 1)), params())


def test_the_other_prompt_is_searched_for_the_circuits_features(g):
    other = active((0, 3, 10, 2), (0, 5, 10, 1), (1, 1, 99, 1))
    r = suggest(g, active(*SITES), params(circuit=[FeatureRef(layer=0, feature=10), FeatureRef(layer=1, feature=11)]), other)
    assert [(m.layer, m.position, m.feature) for m in r.other_matches] == [(0, 3, 10), (0, 5, 10)]
    assert suggest(g, active(*SITES), params()).other_matches is None


# --- templates -------------------------------------------------------------------------------------


def test_the_ten_features_the_graph_rates_highest_are_not_counted_as_comparisons(g):
    from aimd.worker.suggest import rated_highest

    r = suggest(g, active(*SITES), params())
    top = rated_highest(g, None)
    assert top == {(0, 1, 10), (1, 1, 11), (1, 1, 12)}
    b = r.candidates[1]  # 2.0 at layer 1: 12, 50, 51 (3.0), and 10 one layer below; 13 is at the first word
    assert (b.close_controls, b.fair_controls) == (4, 2)
    assert r.candidates[0].supplies[0].close_controls == 0  # of what can reach B, nothing else fires at A's word


def test_sets_from_the_source_prompt_match_its_circuit_and_leave_it_out(g):
    rows = [(layer, pos, 100 * layer + f, 2 + f / 10) for layer in (0, 1) for pos in (0, 1) for f in range(12)]
    mine = [ActiveFeature(layer=0, position=1, feature=3, activation=2.3), ActiveFeature(layer=1, position=1, feature=104, activation=2.4)]
    r = suggest(g, active(*SITES), params(swap_experiment_id="e2", swap_circuit_job_id="c2", swap_circuit=mine), None, active(*rows))
    assert len(r.swap_sets) == 10 and r.swap_quality.same_layer == 1 and r.swap_experiment_id == "e2"
    for s in r.swap_sets:
        assert sorted(f.layer for f in s) == [0, 1] and all(f.position == 1 for f in s)
        assert not {f.feature for f in s} & {3, 104}
    assert suggest(g, active(*SITES), params(swap_circuit=mine)).swap_sets is None  # its graph file is not on this worker


def builder(g, facts=lambda l, f: tpl.FeatureFacts(broad=False, max_activation=9.0), **kw) -> tpl.Builder:
    exp = Experiment(id="e1", prompt="a b", load=LOAD, created_at="2026-12-26T00:00:00Z")
    return tpl.Builder(exp, "s1", suggest(g, active(*SITES), params(input_tokens=["a", " b"], **kw)), facts)


def test_every_suggestion_is_a_full_specification(g):
    specs = builder(g).build()
    assert {s.template for s in specs} == {"needed", "contributes", "direct"}
    for s in specs:
        assert "on this prompt" in s.hypothesis.lower()
        assert all((s.prediction.text, s.if_not, s.rival, s.rival_ruled_out, s.why_suggested.text))
        assert s.tests[0].params.controls == 10 and "free" in s.tests[0].params.modes
        assert not s.checks.can_reach_level_2 and any("5 are needed" in n for n in s.checks.notes)
    # The feature that pushes the output down is never called needed for it.
    assert 12 not in {s.features[0].feature for s in specs}
    ab = next(s for s in specs if s.template == "contributes")
    assert [w.feature for w in ab.tests[0].params.watch] == [11] and ab.prediction.text.startswith("B falls by at least 10%")
    held = next(s for s in specs if s.template == "direct").tests[1].params
    assert [(i.op, i.value) for i in held.interventions] == [("suppress", 0), ("set", 2)] and held.controls == 0


def test_an_output_that_is_not_the_top_one_is_unexpected_and_a_tiny_one_cannot_fall(g):
    with pytest.raises(JobFailure, match="nothing to test"):
        builder(g, target_token_id=8)  # explained by nothing in this graph
    g.targets[0].prob = 0.02
    small = builder(g, target_token_id=7)
    assert {s.template for s in small.build()} == {"contributes"} and "cannot fall by 5 points" in small.notes[0]
    g.targets[0].prob = 0.2
    assert "unexpected" in {s.template for s in builder(g, target_token_id=7).build()}


def test_choice_has_no_repeats_and_keeps_to_the_limits(g):
    specs = builder(g).build()
    chosen = tpl.choose(specs + specs, set(), 8)
    keys = [tpl.test_key(s) for s in chosen]
    assert len(keys) == len(set(keys))
    # The first half of "direct" is the "needed" test: a feature gets one of them.
    singles = [s.features[0].feature for s in chosen if s.template in ("needed", "direct")]
    assert len(singles) == len(set(singles))
    assert tpl.choose(specs, set(keys), 8) == [] or not {tpl.test_key(s) for s in tpl.choose(specs, set(keys), 8)} & set(keys)
    assert len(tpl.choose(specs, set(), 1)) == 1


def test_amplifying_never_leaves_the_normal_range(g):
    b = builder(g, lambda l, f: tpl.FeatureFacts(max_activation=3.1))
    c = b.found.candidates[1]  # value 2
    s = b.amplify(c, c, c.activation, 3)
    assert s.tests[0].params.interventions[0].scale == 1.55 and s.prediction.direction == "up"
    assert "highest value" in builder(g, lambda l, f: tpl.FeatureFacts(max_activation=2.1)).amplify(c, c, 2.0, 3)
    assert tpl.edit(s, 0.6, None).startswith('" t0" cannot change') or "cannot change" in tpl.edit(s, 0.6, None)


def test_editing_rewrites_the_prediction_and_the_version_but_not_the_test(g):
    s = builder(g).build()[0]
    e = tpl.edit(s, 0.2, 5)
    assert "20 points" in e.prediction.text and e.tests[0].params.control_seed == 5
    assert tpl.fingerprint(e) != tpl.fingerprint(s) and tpl.test_key(e) == tpl.test_key(s)


# --- the prediction next to the result --------------------------------------------------------------


def res(delta, controls=(), watched=None, before=0.5, level=2) -> dict:
    def w(after):
        return [] if after is None else [{"layer": 1, "position": 1, "feature": 11, "before": 2.0, "after": after}]
    return {"runs": [{"mode": "frozen", "delta_target_prob": 0.9, "target_prob_before": before},
                     {"mode": "free", "delta_target_prob": delta, "target_prob_before": before, "watched": w(watched)}],
            "controls": [{"delta_target_prob": d, "watched": w(a)} for d, a in controls], "evidence": {"level": level, "label": "x"}}


def spec_of(g, template) -> PlanSpec:
    return next(s for s in builder(g).build() if s.template == template)


def test_parts_of_a_prediction(g):
    ten = [(-0.02, 1.9)] * 10
    met = lambda s, *r: [p["met"] for p in tpl.outcome(s, list(r))["parts"]]  # noqa: E731
    need = spec_of(g, "needed")
    assert met(need, res(-0.2, ten)) == [True, True] and tpl.outcome(need, [res(-0.2, ten)])["all_met"] is True
    assert met(need, res(0.2, ten)) == [False, None]  # wrong direction: beating the comparisons does not count
    assert met(need, res(-0.2, [*ten[:9], (0.3, 2)])) == [True, False]  # one control moved it more
    few = tpl.outcome(need, [res(-0.2, ten[:4])])
    assert [p["met"] for p in few["parts"]] == [True, None] and few["all_met"] is None  # never counted as a pass
    ab = spec_of(g, "contributes")
    assert met(ab, res(0, ten, watched=1.0)) == [True, True]
    assert met(ab, res(-0.4, ten, watched=1.95)) == [False, False]  # the output does not matter here
    assert met(ab, res(-0.4, ten, watched=3.0)) == [False, None]
    direct = spec_of(g, "direct")
    assert met(direct, res(-0.2, ten), res(-0.12)) == [True, True, True]
    assert met(direct, res(-0.2, ten), res(-0.05)) == [True, True, False]
    assert met(direct, res(0.1, ten), res(-0.05))[2] is None


def test_the_tally_counts_failures_and_leaves_out_tests_run_before_their_prediction():
    def p(status, template="needed", all_met=True, level=2, done=True):
        return {"status": status, "spec": {"template": template}, "outcome": {"all_met": all_met, "evidence_level": level} if done else None}
    t = tpl.tally([p("approved"), p("approved", all_met=False, level=1), p("approved", all_met=None, level=1), p("known"),
                   p("approved", "contributes", level=2), p("approved", done=False), p("suggested", done=False)])
    assert t == {"approved": 5, "finished": 4, "all_met": 2, "about_output": 3, "level_2": 1, "verdicts": {}}


def test_a_watched_feature_must_exist_and_not_be_changed():
    iv = [{"layer": 1, "position": 1, "feature": 5, "op": "suppress"}]
    ok = InterveneParams(prompt="x", interventions=iv, watch=[{"layer": 2, "position": 1, "feature": 5}])
    validate(ok, 3, 4, 10, 100)
    for bad in ({"layer": 1, "position": 1, "feature": 5}, {"layer": 9, "position": 1, "feature": 5}):
        with pytest.raises(JobFailure, match="watched"):
            validate(InterveneParams(prompt="x", interventions=iv, watch=[bad]), 3, 4, 10, 100)


# --- through the API ---------------------------------------------------------------------------------


def _suggest(api, exp, graph_id, prompt=PROMPT, **kw) -> dict:  # noqa: F811
    job, r = _run(api, exp, {"kind": "suggest", "prompt": prompt, "graph_job_id": graph_id, **kw})
    assert job["status"] == "succeeded", job
    out = api.post(f"/api/experiments/{exp}/plans", json={"suggest_job_id": job["job_id"]})
    assert out.status_code == 201, out.text
    return out.json()


def _plans(api, exp) -> list[dict]:  # noqa: F811
    return api.get(f"/api/experiments/{exp}/plans").json()["plans"]


def _finish(api, exp, plan_id) -> dict:  # noqa: F811
    for j in next(p for p in _plans(api, exp) if p["id"] == plan_id)["job_ids"]:
        _wait(api, j)
    return next(p for p in _plans(api, exp) if p["id"] == plan_id)


@pytest.fixture
def ready(api):  # noqa: F811
    exp = _experiment(api)
    job, circuit, attr = _circuit(api, exp, size=5)
    return api, exp, circuit["graph_job_id"], job["job_id"]


def test_suggesting_runs_nothing_and_approving_runs_exactly_what_was_shown(ready):
    api, exp, graph_id, _ = ready  # noqa: F811
    jobs = lambda: [j for j in api.get(f"/api/experiments/{exp}").json()["jobs"] if j["job_type"] == "intervene"]  # noqa: E731
    out = _suggest(api, exp, graph_id)
    assert 0 < len(out["plans"]) <= 8 and jobs() == []
    assert {p["state"] for p in out["plans"]} == {"suggested"} and out["plans"][0]["spec"]["template"] == "circuit"

    p = next(p for p in out["plans"] if p["spec"]["template"] == "needed")
    changed = api.patch(f"/api/plans/{p['id']}", json={"min_change": 0.06, "control_seed": 3}).json()
    r = api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]})
    assert r.status_code == 409 and jobs() == []  # it changed since that version was read
    r = api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": changed["fingerprint"]})
    assert r.status_code == 202 and r.json()["approved_at"]
    done = _finish(api, exp, p["id"])
    assert done["state"] == "done" and done["spec"] == changed["spec"] and len(done["outcome"]["parts"]) == 2
    ran = jobs()
    assert [j["job_id"] for j in ran] == done["job_ids"] and ran[0]["created_at"] >= done["approved_at"]
    result = api.get(f"/api/jobs/{ran[0]['job_id']}/result").json()
    iv, want = result["interventions"][0], done["spec"]["features"][0]
    assert all(iv[k] == want[k] for k in ("layer", "position", "feature")) and iv["op"] == "suppress"

    # Locked, run once, and never hidden.
    assert api.patch(f"/api/plans/{p['id']}", json={"min_change": 0.3}).status_code == 409
    assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": changed["fingerprint"]}).status_code == 409
    assert api.post(f"/api/plans/{p['id']}/dismiss").status_code == 409
    again = _suggest(api, exp, graph_id)
    assert [x["test_key"] for x in again["plans"]].count(p["test_key"]) == 1 and again["tally"]["approved"] == 1
    report = api.get(f"/api/experiments/{exp}/report?format=md").text
    assert "Planned experiments" in report and "before the test ran" in report and "Came true" in report
    assert api.delete(f"/api/experiments/{exp}").status_code == 200
    assert api.get(f"/api/plans/{p['id']}").status_code in (404, 405)
    assert api.post(f"/api/plans/{p['id']}/dismiss").status_code == 404


def test_every_template_runs_and_reads_back(ready):
    api, exp, graph_id, _ = ready  # noqa: F811
    seen = set()
    for p in _suggest(api, exp, graph_id)["plans"]:
        if p["spec"]["template"] in seen:
            continue
        seen.add(p["spec"]["template"])
        assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).status_code == 202
        done = _finish(api, exp, p["id"])
        assert done["state"] == "done", done["message"]
        assert len(done["job_ids"]) == len(p["spec"]["tests"])
        if p["spec"]["template"] == "contributes":
            r = api.get(f"/api/jobs/{done['job_ids'][0]}/result").json()
            assert r["runs"][1]["watched"] and all(c["watched"] for c in r["controls"])
    assert {"circuit", "needed", "contributes"} <= seen


def test_dismissed_suggestions_stay_away_until_put_back(ready):
    api, exp, graph_id, _ = ready  # noqa: F811
    p = _suggest(api, exp, graph_id)["plans"][0]
    assert api.post(f"/api/plans/{p['id']}/dismiss").json()["state"] == "dismissed"
    assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).status_code == 409
    keys = [(x["test_key"], x["status"]) for x in _suggest(api, exp, graph_id)["plans"]]
    assert (p["test_key"], "dismissed") in keys and (p["test_key"], "suggested") not in keys
    assert api.post(f"/api/plans/{p['id']}/restore").json()["state"] == "suggested"


def test_a_test_that_was_already_run_shows_its_result_and_does_not_count(ready):
    api, exp, graph_id, circuit_id = ready  # noqa: F811
    spec = _suggest(api, exp, graph_id)["plans"][0]["spec"]
    _run(api, exp, spec["tests"][0]["params"])  # the user runs it by hand first
    # Finding the same circuit again saves it under a new id. It is still the same test.
    again, _ = _run(api, exp, {"kind": "circuit", "prompt": PROMPT, "graph_job_id": graph_id, "size": 5})
    assert again["job_id"] != circuit_id
    out = _suggest(api, exp, graph_id)
    known = [p for p in out["plans"] if p["status"] == "known"]
    assert len(known) == 1 and known[0]["spec"]["tests"][0]["params"]["circuit_job_id"] == again["job_id"]
    assert known[0]["state"] == "done" and known[0]["outcome"]["parts"] and out["tally"]["approved"] == 0
    assert "circuit" not in {p["spec"]["template"] for p in out["plans"] if p["status"] == "suggested"}


def test_variants_only_on_request(ready):
    api, exp, graph_id, _ = ready  # noqa: F811
    plans = _suggest(api, exp, graph_id)["plans"]
    assert "amplify" not in {p["spec"]["template"] for p in plans}
    whole = plans[0]
    assert api.post(f"/api/plans/{whole['id']}/variants", json={"kind": "amplify"}).status_code == 400
    p = next(p for p in plans if p["spec"]["template"] == "needed")
    r = api.post(f"/api/plans/{p['id']}/variants", json={"kind": "amplify"})
    if r.status_code == 201:
        new = next(x for x in r.json()["plans"] if x["spec"]["template"] == "amplify")
        assert new["spec"]["tests"][0]["params"]["interventions"][0]["scale"] <= 2
        assert api.post(f"/api/plans/{p['id']}/variants", json={"kind": "amplify"}).status_code == 409
    else:
        assert "highest value" in r.json()["error"]["message"]


def test_a_worker_that_is_down_leaves_the_suggestion_undecided(ready, monkeypatch):
    from aimd.ports import WorkerUnavailableError

    api, exp, graph_id, _ = ready  # noqa: F811
    p = _suggest(api, exp, graph_id)["plans"][0]
    def down(request):
        raise WorkerUnavailableError("down")
    monkeypatch.setattr(api.app.state.worker, "submit", down)
    assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).status_code == 503
    assert next(x for x in _plans(api, exp) if x["id"] == p["id"])["state"] == "suggested"


def test_two_prompts_with_one_answer_become_two_linked_tests(ready):
    api, exp, graph_id, _ = ready  # noqa: F811
    token = max(api.get(f"/api/jobs/{graph_id}/result").json()["logit_targets"], key=lambda t: t["prob"])["token_id"]
    # Prompts that start with the same words share active features in the fake model.
    for prompt in (f"{PROMPT} {w}" for w in ("so", "now", "called", "here", "about", "a", "the", "not", "just", "in")):
        other = _experiment(api, prompt)
        _, attr = _run(api, other, {"kind": "attribute", "prompt": prompt})
        if max(attr["logit_targets"], key=lambda t: t["prob"])["token_id"] == token:
            break
    else:
        pytest.skip("no fake prompt gives the same answer")
    found = _suggest(api, exp, graph_id)
    p = next(p for p in found["plans"] if p["spec"]["template"] == "two_prompts")
    assert [t["experiment_id"] for t in p["spec"]["tests"]] == [exp, other]
    assert api.post(f"/api/plans/{p['id']}/approve", json={"fingerprint": p["fingerprint"]}).status_code == 202
    done = _finish(api, exp, p["id"])
    assert done["state"] == "done" and len(done["outcome"]["parts"]) == 3
    # Deleting the other prompt removes that result; the plan says so instead of passing.
    assert api.delete(f"/api/experiments/{other}").status_code == 200
    assert next(x for x in _plans(api, exp) if x["id"] == p["id"])["state"] == "failed"


def test_a_graph_of_another_experiment_is_refused(ready):
    api, _, graph_id, _ = ready  # noqa: F811
    other = _experiment(api, OTHER)
    r = api.post(f"/api/experiments/{other}/jobs", json={"params": {"kind": "suggest", "prompt": OTHER, "graph_job_id": graph_id}})
    assert r.status_code == 400


@pytest.fixture
def few_jobs(monkeypatch):
    monkeypatch.setenv("AIMD_MAX_JOBS_PER_EXPERIMENT", "4")


def test_an_experiment_is_only_approved_when_all_of_it_fits_in_the_job_limit(few_jobs, ready):
    api, exp, graph_id, _ = ready
    plans = _suggest(api, exp, graph_id)["plans"]
    used = len(api.get(f"/api/experiments/{exp}").json()["jobs"])
    big = next(p for p in plans if len(p["spec"]["tests"]) + len(p["spec"]["confirm"]) > 4 - used)
    r = api.post(f"/api/plans/{big['id']}/approve", json={"fingerprint": big["fingerprint"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "limit_reached"
    assert next(p for p in _plans(api, exp) if p["id"] == big["id"])["status"] == "suggested"
    assert len(api.get(f"/api/experiments/{exp}").json()["jobs"]) == used
