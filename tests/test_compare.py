"""Comparing models (ADR-017): what is compared, the labels, and the saved results in the API."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aimd import compare as c
from aimd.api.errors import install_error_handlers
from aimd.api.watch_routes import install_watch_routes


def test_only_prompts_that_two_models_know():
    rows = lambda *known: {p: {"expected": p in known} for p in "abcdefg"}  # noqa: E731
    answers = {"x": rows(*"abcdefg"), "y": rows(*"abcdef"), "z": rows("g")}
    assert c.usable(answers, {"k": [[p, ""] for p in "abcdefg"]}) == {"k": list("abcde")}, "at most five of a kind"
    assert c.usable({"x": rows("a"), "y": rows("b")}, {"k": [["a", ""], ["b", ""]]}) == {"k": []}


def test_same_role_needs_both_on_four_of_five_prompts():
    good, bad = ["supported"] * 4 + ["inconclusive"], ["supported"] * 3 + ["not_supported"] * 2
    assert c.label(good, good) == "Same role on these prompts"
    assert c.label(good, bad) == c.label(bad, good) == "Fires alike"
    assert c.label(["supported"] * 4, ["supported"] * 4) == "Fires alike", "four prompts are too few, even if all agree"


def test_expected_answers():
    assert c.as_expected(" Par", "Paris") and not c.as_expected(" ", "Paris") and not c.as_expected(" Parisian", "Paris")


def test_the_file_is_checked(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"sets": ["a"], "kinds": {"k": []}}))
    with pytest.raises(ValueError):
        c.read_list(f)
    assert len(c.read_list(c.Path("experiments/facts.json"))["sets"]) == 3


def test_api(tmp_path):
    app = FastAPI()
    install_error_handlers(app)
    install_watch_routes(app, tmp_path)
    api = TestClient(app)
    cid = str(uuid.uuid4())
    (tmp_path / "compare").mkdir()
    (tmp_path / "compare" / f"{cid}.json").write_text(json.dumps({"id": cid, "created_at": "2026", "name": "n", "sets": ["a", "b"], "answers": {}}))
    assert api.get("/api/comparisons").json() == {"comparisons": [{"id": cid, "created_at": "2026", "name": "n", "sets": ["a", "b"]}]}
    assert api.get(f"/api/comparisons/{cid}").json()["answers"] == {} and api.get(f"/api/watch/{cid}").status_code == 404
    assert api.delete(f"/api/comparisons/{cid}").status_code == 204 and api.get(f"/api/comparisons/{cid}").status_code == 404
