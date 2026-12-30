"""What the stronger circuit tests may say (ADR-016), and that the app keeps the rules around them."""

from __future__ import annotations

import pytest

from aimd.api import readings as rd
from aimd.worker.odds import extra, share_kept

from test_circuits import PROMPT, _circuit, _experiment, api  # noqa: F401
from test_intervention import _run

T = {"token": " Paris", "token_id": 5, "prob": 0.9}


def alone(kept=0.6, others=(0.2,) * 10, empty=0.1, full=0.9) -> dict:
    run = {"mode": "free", "prob_full": full, "prob_empty": empty, "prob_alone": kept, "share": share_kept(full, empty, kept), "control_probs": list(others)}
    return {"kind": "alone", "target": T, "features": [{}] * 20, "n_active": 5000, "runs": [run]}


@pytest.mark.parametrize("r, id, says", [
    (alone(), "enough", "more than each of 10 random sets"), (alone(kept=0.4), "not_enough", "less than half is left"),
    (alone(kept=0.05), "not_enough", " 0% of what"),  # below nothing is not a negative share
    (alone(others=[0.2] * 9 + [0.7]), "not_enough", "1 of 10 random sets of the same size does as well"),
    (alone(others=[0.2] * 4), "not_enough", "only 4 random sets"), (alone(empty=0.85), "no_room", "hardly matter")])
def test_enough(r, id, says):
    got = rd.enough(r)
    assert got["id"] == id and says in got["text"] and "complete" not in got["text"]


def pair(before, a, b, both, others=(0.0,) * 10) -> dict:
    def run(a, b, both):
        lo, points = extra(before, a, b, both)
        return {"mode": "free", "prob_before": before, "prob_a": a, "prob_b": b, "prob_both": both, "extra_log_odds": lo, "extra_points": points}
    return {"kind": "interact", "target": T, "a": [], "b": [], "runs": [run(a, b, both)], "controls": [run(before, before, before + o) for o in others]}


@pytest.mark.parametrize("r, id, says", [
    (pair(0.9, 0.88, 0.87, 0.5), "replace", "can replace each other"),
    (pair(0.9, 0.88, 0.87, 0.5, [-0.45] * 10), "none", "10 of 10 similar pairs"),
    (pair(0.9, 0.7, 0.7, 0.2), "interaction", "do more than"), (pair(0.9, 0.5, 0.5, 0.45), "interaction", "do less than"),
    (pair(0.9, 0.7, 0.7, 0.2, [-0.6] + [0.0] * 9), "none", "1 of 10"), (pair(0.9, 0.7, 0.7, 0.2, [0.0] * 9), "not_known", "Only 9"),
    (pair(0.9, 0.7, 0.7, 0.377), "none", "below 3 points")])
def test_interaction(r, id, says):
    got = rd.interaction(r)
    assert got["id"] == id and says in got["text"], got


def heads(total=1.0, moved=-0.3, held=(-0.1, -0.3), rnd=(-0.29,)) -> dict:
    row = lambda h, m, r: {"layer": 9, "head": h, "random": r, "moved_attention_held": m, "moved_output_held": m}  # noqa: E731
    return {"kind": "heads", "target": T, "total": total, "straight": 0.0, "moved": moved, "heads": [{"amount": 1.0}],
            "holds": [*(row(i, m, False) for i, m in enumerate(held)), *(row(9 + i, m, True) for i, m in enumerate(rnd))]}


def test_heads():
    got = rd.head_views(heads())
    assert got["carriers"] == [[9, 0]] and got["id"] == "agree"
    assert rd.head_views(heads(held=(-0.295, -0.3)))["carriers"] == [] and "Several may share it" in rd.head_views(heads(held=(-0.3,)))["text"]
    assert rd.head_views(heads(total=-1.0))["id"] == "disagree"
    assert "too little" in rd.head_views(heads(moved=0.001))["text"]


def test_well_tested_needs_both_on_four_of_five_other_prompts():
    good = {"prompt": "p", "target": T, "n_features": 20, "moved": {"free": -0.4, "frozen": -0.3}, "half": -0.2, "random_moved": [-0.01] * 10, "alone": alone()}
    bad, silent = good | {"alone": alone(kept=0.2)}, good | {"n_features": 0, "alone": None}
    says = lambda *rows: rd.on_prompts({"prompts": list(rows)})  # noqa: E731
    assert says(*[good] * 6)["id"] == says(*[good] * 5, silent)["id"] == "well_tested"
    assert says(*[good] * 4, bad, bad)["id"] == says(bad, *[good] * 5)["id"] == says(*[good] * 5)["id"] == "not_well_tested"
    assert "not enough alone" in says(bad)["text"] and "4 were given" in says(*[good] * 5)["text"]
    for k, v in (("half", -0.05), ("random_moved", [-0.5] + [0.0] * 9), ("random_moved", [0.0] * 9), ("moved", {"free": -0.4, "frozen": -0.01})):
        assert not says(good | {k: v})["prompts"][0]["needed"]


def test_the_app_runs_them_and_keeps_what_they_say_with_the_circuit(api):  # noqa: F811
    exp = _experiment(api)
    cjob, circuit, _ = _circuit(api, exp)
    sites = [{k: f[k] for k in ("layer", "position", "feature")} for f in circuit["features"]]
    job, r = _run(api, exp, {"kind": "alone", "prompt": PROMPT, "features": sites, "circuit_job_id": cjob["job_id"]})
    assert r["target"]["token_id"] == circuit["target"]["token_id"]
    said = api.get(f"/api/jobs/{job['job_id']}/reading").json()["reading"]
    assert said == rd.enough(r)
    others = [f"Other prompt number {i}" for i in range(5)]
    _run(api, exp, {"kind": "elsewhere", "prompt": PROMPT, "features": sites, "others": others, "circuit_job_id": cjob["job_id"]})
    listed = next(c for c in api.get(f"/api/experiments/{exp}/circuits").json()["circuits"] if c["job_id"] == cjob["job_id"])
    assert listed["enough"]["text"] == said["text"] and len(listed["well_tested"]["prompts"]) == 6
    for body in ({"kind": "alone", "features": sites[1:]}, {"kind": "elsewhere", "features": sites, "others": [PROMPT]}, {"kind": "elsewhere", "features": sites, "others": ["a", "a"]}):
        assert api.post(f"/api/experiments/{exp}/jobs", json={"params": {"prompt": PROMPT, "circuit_job_id": cjob["job_id"], **body}}).status_code == 400
    for body in ({"kind": "interact", "a": sites[:1], "b": sites[1:2]}, {"kind": "heads", "feature": sites[0]}):
        job, _ = _run(api, exp, {"prompt": PROMPT, **body})
        assert api.get(f"/api/jobs/{job['job_id']}/reading").json()["reading"]["text"]
    report = api.get(f"/api/experiments/{exp}/report?format=md").text
    for text in ("Stronger tests", "Enough alone?", "On several prompts?", "Other prompt number 4", "Parts of circuits, tested in the model", "Attention heads that carry"):
        assert text in report, text
