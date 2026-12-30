"""Comparing two versions of a model (ADR-018): the rules on made-up numbers, and the saved results in the API."""

from __future__ import annotations

import json
import random
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aimd import watch as w
from aimd.api.errors import install_error_handlers
from aimd.api.watch_routes import install_watch_routes


def snap(n, change=lambda i, k, x: x, miss=1.0, answer=lambda i: 7, seed=1):
    r = random.Random(seed)
    rows = []
    for i in range(n):
        base = {(k % 3, k): 10 + 5 * r.random() for k in range(100)}
        rows.append({"prompt": f"p{i}", "expected": " a", "top": [{"token_id": answer(i), "token": " a" if answer(i) == 7 else " b", "prob": 0.6}],
                     "strongest": list(base), "all": {k: change(i, k, x) for k, x in base.items()}})
    return {"prompts": rows, "layers": [{"layer": j, "missed": miss, "total": 10.0, "miss": miss / 10, "active": 5.0} for j in range(3)]}


def test_signed_rank_matches_known_values():
    assert w.signed_rank([1, 2, 3, 4, 5]) == pytest.approx(2 / 32)
    assert w.signed_rank([1, -2, 3, 4, 5]) == pytest.approx(2 * 3 / 32)
    assert w.signed_rank([1, -1]) == 1.0 and w.signed_rank([0, 0]) == 1.0
    one, many = w.signed_rank([x + 1 for x in range(50)]), w.signed_rank([x + 1 for x in range(51)])
    assert one < 1e-14 and many < 1e-8


def test_correction_for_many_features():
    assert w.passes([0.001, 0.5, 0.04]) == [True, False, False]
    assert w.passes([0.01, 0.02, 0.03]) == [True] * 3


def test_a_model_against_itself_gives_no_alarm():
    r = w.compare(snap(20), snap(20))
    assert r["alarms"] == [] and not r["uncertain"] and not any(a["changed"] for a in r["answers"])


def test_random_noise_gives_few_alarms():
    r = random.Random(3)
    lists = sum(bool(w.compare(snap(20), snap(20, lambda i, k, x: x * (1 + 0.5 * r.gauss(0, 1))))["alarms"]) for _ in range(20))
    assert lists <= 3


def test_a_regular_change_is_found_and_a_tiny_one_is_not():
    r = w.compare(snap(20), snap(20, lambda i, k, x: x * 0.7 if k[1] == 5 else x * 1.01))
    assert [(a["layer"], a["feature"]) for a in r["alarms"]] == [(2, 5)] and r["alarms"][0]["size"] == pytest.approx(0.3)


def test_too_few_prompts_or_a_bad_fit():
    cut = lambda i, k, x: x * 0.5 if k[1] == 5 else x  # noqa: E731
    few = w.compare(snap(19), snap(19, cut))
    assert not few["enough"] and few["alarms"] == [] and few["others"]
    bad = w.compare(snap(20), snap(20, cut, miss=1.3))
    assert bad["uncertain"] and bad["alarms"]


def test_alarms_on_changed_answers_come_first():
    # Feature 5 changes on every prompt; feature 6 is only active, and changes, on prompts whose answer stays.
    def change(i, k, x):
        return x * 0.5 if k[1] == 5 else 0.0 if k[1] == 6 and i < 2 else x * 0.4 if k[1] == 6 else x
    old = snap(20)
    for i in (0, 1):
        old["prompts"][i]["all"][(0, 6)] = 0.0
    r = w.compare(old, snap(20, change, answer=lambda i: 8 if i < 2 else 7))
    assert [a["feature"] for a in r["alarms"]] == [5, 6] and [a["wrong"] for a in r["alarms"]] == [2, 0]
    assert r["answers"][0]["wrong_after"] and not r["answers"][0]["wrong_before"]


def test_the_list_is_checked(tmp_path):
    f = tmp_path / "l.json"
    for bad in ({}, {"prompts": []}, {"prompts": ["a", "a"]}):
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            w.read_list(f)
    f.write_text(json.dumps({"prompts": ["a", {"prompt": "b", "expected": " c"}]}))
    assert w.read_list(f)["prompts"] == [{"prompt": "a"}, {"prompt": "b", "expected": " c"}]
    with pytest.raises(ValueError, match="exact version"):
        w.open_version("someone/model@main", None)


def test_api(tmp_path):
    app = FastAPI()
    install_error_handlers(app)
    install_watch_routes(app, tmp_path)
    api = TestClient(app)
    assert api.get("/api/watch").json() == {"comparisons": []}
    wid = str(uuid.uuid4())
    found = w.compare(snap(20), snap(20, lambda i, k, x: x * 0.7 if k[1] == 5 else x))
    (tmp_path / "watch").mkdir()
    (tmp_path / "watch" / f"{wid}.json").write_text(json.dumps({"id": wid, "created_at": "2026-12-30", "name": "n", "model_id": "m", "reference": "r", "new": "x", "marks": {}, **found}))
    assert api.get("/api/watch").json()["comparisons"][0]["alarms"] == 1
    url = f"/api/watch/{wid}"
    assert api.post(f"{url}/marks", json={"layer": 2, "feature": 5, "mark": "expected"}).status_code == 422, "a reason is needed"
    assert api.post(f"{url}/marks", json={"layer": 0, "feature": 1, "mark": "expected", "reason": "x"}).status_code == 422
    api.post(f"{url}/marks", json={"layer": 2, "feature": 5, "mark": "expected", "reason": "trained on it"})
    api.post(f"{url}/marks", json={"layer": 2, "feature": 5, "mark": None})
    assert [m["mark"] for m in api.get(url).json()["marks"]["2/5"]] == ["expected", None], "the history keeps both"
    assert api.get("/api/watch/..%5C..%5Cx").status_code == 404
    assert api.delete(url).status_code == 204 and api.get(url).status_code == 404
