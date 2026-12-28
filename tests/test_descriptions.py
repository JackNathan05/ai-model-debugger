"""Collecting firings, testing descriptions, and people's reviews (ADR-007). No GPU, no real Claude."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app
from aimd.api.report import HUMAN_LABEL_MARK, LABEL_MARK, _label_mark
from aimd.contracts import CollectFiringsParams, FeatureRef, JobInfo, JobRequest, LoadConfig
from aimd.dictionary import evidence, set_dir
from aimd.dictionary.label import check_description, label_feature
from aimd.dictionary.store import DictionaryStore
from aimd.ports import NotFoundError
from aimd.registry import load_registry
from aimd.worker.fake_runtime import FakeRuntime

SET_ID = "qwen3-0.6b-plt-lowl0"
BASE = f"/api/dictionary/{SET_ID}/features/24/7"
N_CTX, CTX_LEN = 100, 12
# Feature 7 fires on " cat": strongly in texts 0-29, at medium strength in 30-49, faintly in 50-54.
# In texts 60-79 " cat" appears but the feature stays silent.
FIRINGS = [(c, 5, 10.0 - c * 0.1) for c in range(30)] + [(c, 5, 2.0) for c in range(30, 50)] \
    + [(c, 7, 0.5) for c in range(50, 55)]


def build(root):
    d = set_dir(root, SET_ID, load_registry().transcoder_set(SET_ID).revision)
    d.mkdir(parents=True)
    tokens = [["<p>"] + [" w"] * (CTX_LEN - 1) for _ in range(N_CTX)]
    for c in [*range(50), *range(60, 80)]:
        tokens[c][5] = " cat"
    pq.write_table(pa.table({"context": list(range(N_CTX)), "token_ids": [[0] * CTX_LEN] * N_CTX, "tokens": tokens}),
                   d / "contexts.parquet")
    # Feature 8 shares 3 of feature 7's strongest examples; feature 9 shares one.
    rows = [(7, r, 10.0 - r * 0.1, r, 5) for r in range(10)] + [(8, r, 1.0, r, 5) for r in range(3)] + [(9, 0, 1.0, 0, 5)]
    pq.write_table(pa.table(dict(zip(("feature", "rank", "activation", "context", "position"), map(list, zip(*rows))))),
                   d / "layer_24.parquet")
    n_tokens = N_CTX * (CTX_LEN - 1)
    pq.write_table(pa.table({"feature": [7, 8, 9], "max_activation": [10.0, 1.0, 1.0],
                             "frequency": [len(FIRINGS) / n_tokens, 3 / n_tokens, 1 / n_tokens]}), d / "stats_24.parquet")
    (d / "manifest.json").write_text(json.dumps({"model_id": "qwen3-0.6b", "corpus": {"n_contexts": N_CTX, "ctx_len": CTX_LEN}}))
    return d


@pytest.fixture
def store(tmp_path):
    return DictionaryStore(build(tmp_path))


def claude(answer):
    """A fake SDK client; ``answer(prompt)`` gives the structured output."""
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5",
                               content=[SimpleNamespace(type="text", text=json.dumps(answer(kw["messages"][0]["content"])))],
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)), calls=calls)


def picks(pattern):
    return lambda prompt: {"fires": [int(m[1]) for m in re.finditer(r"^(\d+)\. (.*)$", prompt, re.M)
                                     if re.search(pattern, m[2])]}


# -- firings --------------------------------------------------------------------------------


def test_firings_round_trip_and_summary(store):
    assert evidence.load(store, 24, 7) is None
    evidence.save(store, 24, 7, FIRINGS, {"job_id": "j"})
    got = evidence.load(store, 24, 7)
    assert got[0] == (0, 4, 10.0)  # the position no longer counts the prefix token
    s = evidence.summary(store, got)
    assert s["bands"] == {"strong": 30, "medium": 20, "faint": 5} and s["count"] == 55
    assert [t["token"] for t in s["tokens"]] == [" cat"]  # faint firings on " w" are not listed
    assert len(s["medium_examples"]) == 5


@pytest.mark.parametrize("bad", [FIRINGS[:-10], [(c, p, a * 2) for c, p, a in FIRINGS], []])
def test_firings_that_do_not_match_the_dictionary_are_refused(store, bad):
    with pytest.raises(ValueError, match="dictionary has 55"):
        evidence.save(store, 24, 7, bad, {})
    assert evidence.load(store, 24, 7) is None


# -- describing and testing -----------------------------------------------------------------

DESCRIPTION = {"label": "cat", "explanation": "fires on cat", "confidence": "high",
               "other_readings": ["pets"], "several_meanings": False}


def test_description_uses_strong_medium_and_silent_texts_once_collected(store):
    evidence.save(store, 24, 7, FIRINGS, {})
    client = claude(lambda _: DESCRIPTION)
    rec = label_feature(store, 24, 7, client=client)
    kinds = [e["kind"] for e in rec["examples_used"]]
    assert {k: kinds.count(k) for k in set(kinds)} == {"strong": 8, "medium": 5, "same_token": 5}
    assert rec["prompt_version"] == "v3" and rec["other_readings"] == ["pets"]
    assert "(20%)" in client.calls[0]["messages"][0]["content"]  # share of the feature's own maximum
    again = label_feature(store, 24, 7, client=client)
    assert [e["context"] for e in again["examples_used"]] != [e["context"] for e in rec["examples_used"]]


def test_check_uses_only_unseen_texts_and_does_not_reveal_the_answer(store):
    evidence.save(store, 24, 7, FIRINGS, {})
    rec = label_feature(store, 24, 7, client=claude(lambda _: DESCRIPTION))
    client = claude(picks(r"\[\[ cat\]\]"))
    check = check_description(store, 24, 7, rec["id"], client=client)
    used, tested = ({e["context"] for e in items} for items in (rec["examples_used"], check["items"]))
    assert not used & tested and len(tested) == len(check["items"]) == 40
    prompt = client.calls[0]["messages"][0]["content"]
    assert "activation" not in prompt and "%" not in prompt and "strong" not in prompt
    # It catches every firing, but also picks " cat" where the feature is silent.
    assert check["groups"]["strong"] == {"picked": 10, "total": 10}
    assert check["groups"]["same_token"] == {"picked": 10, "total": 10}
    assert check["status"] == "partly" and check["reasons"] == ["too_loose"]
    assert store.label(24, 7)["check"]["status"] == "partly"


def test_a_feature_that_fires_in_every_text_is_still_tested_on_silent_tokens(store):
    firings = [(c, 5, 10.0) for c in range(N_CTX)]
    for items in (evidence.writing_items(store, firings, 0), evidence.test_items(store, firings, set(), 0)):
        silent = [i for i in items if i["kind"] in ("random", "same_token")]
        assert silent and all((i["context"], i["position"]) not in {(c, p) for c, p, _ in firings} for i in silent)
        assert len({i["context"] for i in items}) == len(items)
    assert sum(i["kind"] == "random" for i in items) == 10


def test_no_silent_token_means_no_test(store, monkeypatch):
    everywhere = [(c, p, 10.0) for c in range(N_CTX) for p in range(CTX_LEN - 1)]
    items = evidence.test_items(store, everywhere, set(), 0)
    assert {i["kind"] for i in items} == {"strong"}
    monkeypatch.setattr(evidence, "load", lambda *a: everywhere)
    label = store.append_label({"layer": 24, "feature": 7, "label": "anything", "explanation": "", "source": "human"})
    client = claude(picks("."))
    assert check_description(store, 24, 7, label["id"], client=client)["status"] == "too_few"
    assert client.calls == []


def test_too_few_unseen_strong_texts_is_reported_without_asking_claude(store):
    evidence.save(store, 24, 7, FIRINGS, {})
    rec = store.append_label({"layer": 24, "feature": 7, "label": "x", "explanation": "",
                              "examples_used": [{"context": c} for c in range(26)]})
    client = claude(picks("."))
    assert check_description(store, 24, 7, rec["id"], client=client)["status"] == "too_few"
    assert client.calls == []


def test_a_correction_is_not_tested_on_texts_its_original_was_written_from(store):
    evidence.save(store, 24, 7, FIRINGS, {})
    old = store.append_label({"layer": 24, "feature": 7, "label": "x", "examples_used": [{"context": c} for c in range(15)]})
    new = store.append_label({"layer": 24, "feature": 7, "label": "y", "source": "human", "corrects": old["id"]})
    check = check_description(store, 24, 7, new["id"], client=claude(picks("cat")))
    assert min(i["context"] for i in check["items"] if i["kind"] == "strong") >= 15


def items(**picked):
    return [{"kind": k, "picked": i < n} for k, n in picked.items() for i in range(10)]


@pytest.mark.parametrize("picked, status, reasons", [
    (dict(strong=8, medium=5, random=0, same_token=4), "supported", []),
    (dict(strong=10, medium=4, random=0, same_token=0), "partly", ["misses_medium"]),
    (dict(strong=7, medium=7, random=0, same_token=0), "partly", ["misses_strong"]),
    (dict(strong=10, medium=9, random=1, same_token=4), "partly", ["too_loose"]),
    (dict(strong=3, medium=2, random=0, same_token=0), "not_supported", ["misses_strong", "misses_medium"]),
    (dict(strong=10, medium=10, random=10, same_token=10), "not_supported", ["too_loose"]),
])
def test_status_rules(picked, status, reasons):
    s = evidence.score(items(**picked))
    assert (s["status"], s["reasons"]) == (status, reasons)


# -- which description counts ---------------------------------------------------------------


def test_people_come_before_claude_and_rejected_descriptions_are_never_used(store):
    def add(label, **kw):
        return store.append_label({"layer": 24, "feature": 7, "label": label, "explanation": "", **kw})["id"]

    def review(label_id, verdict):
        store.append_review({"label_id": label_id, "layer": 24, "feature": 7, "verdict": verdict})

    def current():
        a, b = store.label(24, 7), DictionaryStore(store.dir).label(24, 7)  # the same from disk
        assert a == b
        return a and a["label"]

    first, second = add("first", source="llm"), add("second", source="llm")
    assert current() == "second"
    review(first, "confirmed")
    assert current() == "first"
    add("third", source="llm")
    assert current() == "first"  # a new Claude description doesn't replace a confirmed one
    mine = add("mine", source="human", corrects=second, created_at="2099-01-01T00:00:00+00:00")
    assert current() == "mine"
    review(mine, "rejected")
    assert current() == "first"
    review(first, "cleared")
    assert current() == "third"
    for d in store.descriptions(24, 7):
        review(d["id"], "rejected")
    assert current() is None and store.all_labels() == []
    assert len(store.descriptions(24, 7)) == 4  # nothing is lost


def test_old_descriptions_without_an_id_get_a_stable_one(store):
    line = json.dumps({"layer": 24, "feature": 7, "label": "old", "explanation": ""})
    (store.dir / "labels.jsonl").write_text(line + "\n", encoding="utf-8")
    label_id = store.label(24, 7)["id"]
    store.append_review({"label_id": label_id, "layer": 24, "feature": 7, "verdict": "confirmed"})
    assert DictionaryStore(store.dir).label(24, 7)["review"]["verdict"] == "confirmed"
    assert int(label_id, 16) >= 0


def test_related_features_share_strongest_examples(store):
    store.append_label({"layer": 24, "feature": 8, "label": "kitten", "explanation": ""})
    [r] = store.related(24, 7)  # feature 9 shares only one, which proves little
    assert (r["feature"], r["shared_examples"], r["of"], r["label"]["label"]) == (8, 3, 10, "kitten")


def test_report_marks_who_wrote_a_description():
    assert _label_mark({"source": "human"}) == HUMAN_LABEL_MARK
    assert _label_mark({"source": "llm"}) == LABEL_MARK == _label_mark(None)


# -- API ------------------------------------------------------------------------------------


class Worker:
    """Runs one job when asked for its status the second time."""

    def __init__(self, firings):
        self.firings, self.requests, self.polls, self.lost = firings, [], 0, False

    def capabilities(self):
        return SimpleNamespace(loaded_config=None)

    def submit(self, request):
        self.requests.append(JobRequest.model_validate(request.model_dump(mode="json")))
        return self._info("queued")

    def _info(self, status):
        return JobInfo(job_id="j1", experiment_id="dictionary", job_type="collect_firings", status=status,
                       created_at=datetime.now(timezone.utc), progress=0.5)

    def status(self, job_id):
        if self.lost:
            raise NotFoundError(job_id)
        self.polls += 1
        return self._info("running" if self.polls < 2 else "succeeded")

    def result(self, job_id):
        return {"kind": "collect_firings", "n_contexts": N_CTX,
                "features": [{"layer": 24, "feature": 7, "firings": self.firings}]}


def make_api(tmp_path, worker):
    build(tmp_path)

    def labeler(s, layer, feature):
        return label_feature(s, layer, feature, client=claude(lambda _: DESCRIPTION))

    def checker(s, layer, feature, label_id):
        return check_description(s, layer, feature, label_id, client=claude(picks(r"\[\[ cat\]\]")))

    return TestClient(create_app(object(), worker, load_registry(), dictionary_root=tmp_path,
                                 labeler=labeler, checker=checker))


def test_api_collect_describe_test_and_review(tmp_path):
    worker = Worker(FIRINGS)
    api = make_api(tmp_path, worker)
    assert api.get(f"{BASE}/firings").json() == {"status": "none"}
    assert api.get(BASE).json()["firings"] is None
    assert api.post(f"{BASE}/firings").json()["status"] == "queued"
    assert api.post(f"{BASE}/firings").json()["status"] == "running"  # not started twice
    assert api.get(f"{BASE}/firings").json() == {"status": "ready"}
    [req] = worker.requests
    assert len(req.params.contexts) == N_CTX and req.load.dtype.value == "float32"

    label = api.post(f"{BASE}/label").json()
    body = api.post(f"{BASE}/descriptions/{label['id']}/test").json()
    assert body["check"]["status"] == "partly" and "items" not in body["check"]
    assert [w["kind"] for w in body["check"]["wrong"]] == ["same_token"] * 10
    shown = api.get(BASE).json()["label"]
    assert shown == body, "the current description carries its full test, with groups and wrong texts"
    w = body["check"]["wrong"][0]
    assert w["tokens"][w["position"]] == " cat"

    fixed = api.post(f"{BASE}/descriptions", json={"label": " my cat ", "corrects": label["id"]})
    assert fixed.status_code == 201 and fixed.json()["label"] == "my cat" and fixed.json()["source"] == "human"
    r = api.post(f"{BASE}/descriptions/{label['id']}/review", json={"verdict": "rejected", "note": "too loose"})
    assert r.json()["review"]["note"] == "too loose"
    f = api.get(BASE).json()
    assert f["label"]["label"] == "my cat" and f["firings"]["bands"]["medium"] == 20
    assert [d["label"] for d in f["descriptions"]] == ["my cat", "cat"]
    assert [x["feature"] for x in api.get(f"{BASE}/related").json()] == [8]


def test_api_refuses_results_that_do_not_match_the_dictionary(tmp_path):
    fake = FakeRuntime()  # a dry-run worker: well-formed, but invented
    load = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id=SET_ID, lazy_encoder=True)
    out = fake.run("j", JobRequest(experiment_id="d", load=load, params=CollectFiringsParams(
        features=[FeatureRef(layer=24, feature=7)], contexts=[[0] * CTX_LEN] * N_CTX)), lambda *a: None)
    api = make_api(tmp_path, Worker([list(x) for x in out.result.features[0].firings]))
    api.post(f"{BASE}/firings")
    api.get(f"{BASE}/firings")
    r = api.get(f"{BASE}/firings").json()
    assert r["status"] == "failed" and "does not match the dictionary" in r["error"]["message"]
    assert api.get(BASE).json()["firings"] is None
    assert api.get(f"{BASE}/firings").json() == {"status": "none"}  # can be started again


def test_api_errors(tmp_path):
    worker = Worker(FIRINGS)
    api = make_api(tmp_path, worker)
    label = api.post(f"{BASE}/label").json()
    assert label["prompt_version"] == "v2"  # nothing collected yet: the strongest texts only
    r = api.post(f"{BASE}/descriptions/{label['id']}/test")
    assert r.status_code == 409 and "not been collected" in r.json()["error"]["message"]
    assert api.post(f"{BASE}/descriptions/nope/review", json={"verdict": "confirmed"}).status_code == 404
    assert api.post(f"{BASE}/descriptions", json={"label": "x", "corrects": "nope"}).status_code == 404
    assert api.post(f"{BASE}/descriptions", json={"label": "   "}).status_code == 422
    assert api.post(f"{BASE}/descriptions/{label['id']}/review", json={"verdict": "maybe"}).status_code == 422
    assert api.post(f"/api/dictionary/{SET_ID}/features/24/555/firings").status_code == 404
    api.post(f"{BASE}/firings")
    worker.lost = True
    assert "restarted" in api.get(f"{BASE}/firings").json()["error"]["message"]


def test_a_description_added_through_another_store_is_seen_at_once(store):
    """The API keeps several stores of one dictionary: the page that adds a description, the planner and the reports."""
    other = DictionaryStore(store.dir)
    assert (other.label(24, 7) or {}).get("label") != "new one"
    added = store.append_label({"layer": 24, "feature": 7, "label": "new one", "explanation": "", "source": "human"})
    assert other.label(24, 7)["label"] == "new one"
    other.append_review({"label_id": added["id"], "layer": 24, "feature": 7, "verdict": "rejected"})
    assert [d["id"] for d in store.descriptions(24, 7)].count(added["id"]) == 1
    assert (store.label(24, 7) or {}).get("id") != added["id"]
