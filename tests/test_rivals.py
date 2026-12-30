"""Competing explanations (ADR-019): what each expects, the fixed rules, and a whole investigation with the pretend worker."""

from __future__ import annotations

import pytest

from aimd.api import rivals as rv
from aimd.api.agent import every, last
from aimd.contracts import Explanation, FeatureSite

from test_agent import Claude, World
from aimd.api import agent_claude as cl
from aimd.dictionary import label as llm

PROMPT = "The capital of France is"


def word(i, text, moved=-0.1):
    return {"text": text, "positions": [i + 1], "n_features": 2, "moved": {"free": moved, "frozen": moved}, "features": [{"layer": 1, "position": i + 1, "feature": 10 * i + j} for j in range(2)]}


WORDS = {"words": [word(i, w, m) for i, (w, m) in enumerate(zip(PROMPT.split(), (-0.01, -0.2, -0.02, -0.6, -0.9)))]}


def e(i, kind, words=(), *sites):
    return Explanation(id=f"E{i}", kind=kind, words=list(words), features=[FeatureSite(layer=a, position=b, feature=c) for a, b, c in sites], text=f"{kind} {i}")


def ask(chosen, others=()):
    return rv.trials(chosen, WORDS, PROMPT, list(others), 5)


def answer(tests, truth):
    return {t["id"]: {"answer": truth(t), "measured": ""} for t in tests}


def test_a_word_is_replaced_and_its_punctuation_stays():
    assert rv.swapped("In France, the capital is", [1], "something") == "In something, the capital is"
    assert rv.swapped(PROMPT, [3], "The capital of Peru is".split()) == "The capital of Peru is"
    assert rv.swaps(PROMPT, [3], ["The capital of Spain is", "Where is it"])[:2] == ["The capital of Spain is", "The capital of something is"]


def test_two_words_and_habit_expect_different_things():
    tests, reserve = ask([e(1, "words", [3]), e(2, "words", [1]), e(3, "habit")])
    by = {(t["kind"], t["of"]): t["expects"] for t in tests}
    assert by["swap", "E1"] == {"E1": True, "E2": False, "E3": False} and by["swap", "E2"] == {"E1": False, "E2": True, "E3": False}
    assert by["off", "E1"] == {"E1": True, "E2": None, "E3": False}, "features at a later word may carry the earlier one"
    assert by["off", "E2"] == {"E1": False, "E2": True, "E3": False}
    assert all(set(t["expects"].values()) >= {True, False} for t in tests), "a test on which all agree is left out"
    assert reserve == [] or all(t["id"][0] == "Y" for t in reserve)


def test_the_right_word_is_favoured_and_needs_other_prompts():
    chosen = [e(1, "words", [3]), e(2, "words", [1]), e(3, "habit")]
    tests, _ = ask(chosen)
    said = answer(tests, lambda t: t["of"] == "E1")
    v = rv.judge(chosen, tests, said)
    assert (v["kind"], v["favoured"]) == ("favoured_here", "E1")
    rows = lambda n: {"E1": [{"prompt": "", "holds": i < n, "measured": ""} for i in range(5)]}  # noqa: E731
    assert rv.judge(chosen, tests, said, rows(4))["kind"] == "favoured"
    assert rv.judge(chosen, tests, said, rows(3))["kind"] == "favoured_here"


def test_nothing_falls_means_habit_and_everything_falls_means_none():
    chosen = [e(1, "words", [3]), e(2, "words", [1]), e(3, "habit")]
    tests, _ = ask(chosen)
    assert rv.judge(chosen, tests, answer(tests, lambda t: False))["favoured"] == "E3"
    elsewhere = lambda n: {"E3": [{"prompt": "p", "holds": i < n, "measured": ""} for i in range(5)]}  # noqa: E731
    assert rv.judge(chosen, tests, answer(tests, lambda t: False), elsewhere(4))["kind"] == "favoured"
    v = rv.judge(chosen, tests, answer(tests, lambda t: False), elsewhere(3))
    assert v["favoured"] is None and v["kind"] == "none_of_these" and "No general habit" in v["text"], "a habit that fails on other prompts is no habit"
    v = rv.judge(chosen, tests, answer(tests, lambda t: True))
    assert v["kind"] == "none_of_these" and "several of them" in v["text"]
    assert rv.judge(chosen, tests, answer(tests, lambda t: None))["kind"] == "undecided"


def test_features_that_show_nothing_do_not_speak_against_a_word():
    """The word is replaced and the answer falls, but its features do nothing: the features miss it. Not "None of these"."""
    chosen = [e(1, "words", [3]), e(2, "words", [1]), e(3, "habit")]
    tests, _ = ask(chosen)
    said = answer(tests, lambda t: t["kind"] == "swap" and t["of"] == "E1")
    v = rv.judge(chosen, tests, said)
    first = v["rows"][0]
    assert v["kind"] == "undecided" and v["favoured"] is None and not first["wrong"] and len(first["unclear"]) == 1
    assert "do not show how the model uses it" in v["text"]
    assert all(r["wrong"] for r in v["rows"][1:]), "the others did expect something wrong"


def test_contradiction_and_the_test_kept_for_it():
    chosen = [e(1, "words", [3]), e(3, "habit")]
    tests, reserve = ask(chosen, [f"The capital of {c} is" for c in ("Spain", "Peru", "Italy", "Japan", "Egypt", "Chile")])
    said = answer(tests, lambda t: t["kind"] == "off")
    v = rv.judge(chosen, tests, said, reserve=reserve)
    assert v["kind"] == "contradict" and rv.needs_reserve(v) == ["E1"] and reserve
    assert not set(reserve[0]["prompts"]) & {p for t in tests for p in t.get("prompts", [])}, "the tie-breaker uses other words"
    for says, kind in ((False, "none_of_these"), (True, "contradict"), (None, "contradict")):
        assert rv.judge(chosen, tests, said | {reserve[0]["id"]: {"answer": says, "measured": ""}}, reserve=reserve)["kind"] == kind


def test_both_can_be_true_is_not_a_comparison():
    assert rv.agree([e(1, "words", [3]), e(2, "words", [1]), e(3, "habit")], WORDS) == []
    # A later feature may carry the word, so nothing tells these two apart.
    assert rv.agree([e(1, "words", [1]), e(2, "feature", (), (5, 5, 7))], WORDS) == [("E1", "E2")]


def test_reading_results():
    t = {"kind": "off"}
    run = lambda m, c: [{"runs": [{"mode": "free", "delta_target_prob": m}], "controls": [{"delta_target_prob": x} for x in c]}]  # noqa: E731
    assert rv.read(t, run(-0.3, [-0.01] * 10))["answer"] is True
    assert rv.read(t, run(-0.3, [-0.01] * 9 + [-0.4]))["answer"] is None, "random sets do as much"
    assert rv.read(t, run(-0.3, [-0.01] * 3))["answer"] is None, "too few random sets"
    assert rv.read(t, run(-0.02, [0.0] * 10))["answer"] is False
    held = [*run(-0.4, []), *run(-0.1, [])]
    assert rv.read({"kind": "held"}, held)["answer"] is True
    assert rv.read({"kind": "held"}, [*run(-0.01, []), *run(0.0, [])])["answer"] is None


# -- a whole investigation --------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def begin(world, **more):
    i = world.post("", {"question": "Is it the place or a habit?"})["id"]
    world.post(f"/{i}/setup", {**world.setup(), "compare": True, "limits": {"tests": 20}, **more})
    return i


def test_from_setup_to_report(world):
    i = begin(world)
    v = world.go(i)
    assert v["waiting"]["kind"] == "explanations"
    offered = [c["explanation"] for c in v["waiting"]["candidates"] if c["proposed"]]
    assert 2 <= len(offered) <= 3 and offered[-1]["kind"] == "habit"
    bad = {"step": v["waiting"]["step"], "explanations": offered[:1]}
    world.post(f"/{i}/decide", bad, ok=False)
    v = world.post(f"/{i}/decide", {**bad, "explanations": offered})
    steps = world.go(i)["steps"]
    first = next(s["n"] for s in steps if s["kind"] == "started" and s["data"]["what"] in ("intervene", "swaps"))
    assert next(s["n"] for s in steps if s["kind"] == "locked") < first, "locked before the first test"
    v = world.read(i)
    if v["status"] == "waiting":
        assert v["waiting"]["kind"] == "prompts"
        v = world.post(f"/{i}/decide", {"step": v["waiting"]["step"], "skip": True})
        v = world.go(i)
    assert v["status"] == "finished" and v["conclusion"]["kind"] == v["rivals"]["verdict"]["kind"]
    assert v["conclusion"]["tests"] == sum(s["kind"] == "trial" for s in v["steps"]) == v["used"]["tests"] > 0
    assert all(t["as_noted"] for t in v["rivals"]["tests"])
    html = world.api.get(f"/api/investigations/{i}/report").text
    assert "What each expected" in html and "same as noted" in html

    again = begin(world)  # the same prompt: the earlier one is named, and does not count
    assert [x["id"] for x in world.read(again)["earlier"]] == [i]

    copy = world.post(f"/{i}/replay")["id"]
    w = world.go(copy)
    assert w["status"] in ("finished", "waiting") and all(r["same"] for r in w["compared"] if r["same"] is not None)


def test_without_asking_and_with_other_prompts(world):
    others = [f"The capital of {c} is" for c in ("Spain", "Italy", "Japan", "Peru", "Egypt")]
    v = world.go(begin(world, unattended=True, other_prompts=others))
    assert v["status"] == "finished"
    assert last(world.store.list_steps(v["id"]), "decision", kind="explanations").data["auto"]


def test_stops_at_the_limit(world):
    v = world.go(begin(world, unattended=True, limits={"tests": 1}))
    assert v["used"]["tests"] == 1 and v["conclusion"]["kind"] in ("undecided", "contradict", "none_of_these")
    assert "limit" in v["conclusion"]["ended"]


def test_claude_only_picks_from_the_list(world, monkeypatch):
    c = Claude(lambda schema: {"prompt": world.setup()["prompt"], "answer": world.top(), "model": "M1", "criterion": "x", "note": ""},
               {"ids": ["C1", "C99"], "reason": "x"}, lambda schema: {"ids": schema["properties"]["ids"]["items"]["enum"][:1] + schema["properties"]["ids"]["items"]["enum"][-1:], "reason": "They exclude each other."})
    monkeypatch.setattr(llm, "ask", c.ask, raising=False)
    monkeypatch.setattr(cl.llm if hasattr(cl, "llm") else llm, "ask", c.ask, raising=False)
    i = world.post("", {"question": "Why this?", "use_claude": True, "consent": True})["id"]
    world.go(i)
    world.post(f"/{i}/setup", {**world.setup(), "compare": True})
    v = world.go(i)
    assert v["waiting"]["kind"] == "explanations" and v["waiting"]["note"] == "They exclude each other."
    assert [x["explanation"]["id"] for x in v["waiting"]["candidates"] if x["proposed"]][0] == "C1"
    assert every(world.store.list_steps(i), "unusable")
    assert "%" not in c.sent[-1][1], "no result is shown to Claude before the explanations are locked"
