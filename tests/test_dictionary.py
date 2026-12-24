"""Tests for the feature dictionary: store reads, labels, the API routes and the labeller (faked)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app
from aimd.dictionary import set_dir
from aimd.dictionary.label import LabelerUnavailable, build_prompt, label_feature, render_example
from aimd.dictionary.store import DictionaryStore, top_features
from aimd.registry import load_registry

SET_ID = "qwen3-0.6b-plt-lowl0"
# Two contexts of 6 tokens; position 0 is the prefix token.
TOKENS = [["<p>", "The", " city", " of", " Patras", "."],
          ["<p>", "In", " 199", "0", "s", ","]]


def build_fake(root, revision):
    d = set_dir(root, SET_ID, revision)
    d.mkdir(parents=True)
    pq.write_table(pa.table({"context": [0, 1], "token_ids": [[0] * 6, [0] * 6], "tokens": TOKENS}),
                   d / "contexts.parquet")
    # Feature 7 fires on " of" (ctx 0, pos 3) and "0" (ctx 1, pos 3); feature 9 once, weakly.
    pq.write_table(pa.table({
        "feature": pa.array([7, 7, 9], pa.int32()), "rank": pa.array([1, 0, 0], pa.int8()),
        "activation": pa.array([5.0, 8.0, 1.5], pa.float32()),
        "context": pa.array([1, 0, 0], pa.int32()), "position": pa.array([3, 3, 4], pa.int16()),
    }), d / "layer_24.parquet")
    pq.write_table(pa.table({
        "feature": pa.array([7, 9], pa.int32()),
        "max_activation": pa.array([8.0, 1.5], pa.float32()),
        "frequency": pa.array([0.02, 0.001], pa.float32()),
    }), d / "stats_24.parquet")
    (d / "manifest.json").write_text(json.dumps({"transcoder_set_id": SET_ID, "top_k": 10,
                                                 "model_id": "qwen3-0.6b",
                                                 "corpus": {"n_contexts": 2, "ctx_len": 6}}))
    return d


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture
def store(tmp_path, registry):
    build_fake(tmp_path, registry.transcoder_set(SET_ID).revision)
    return DictionaryStore.for_set(SET_ID, registry.transcoder_set(SET_ID).revision, tmp_path)


def test_examples_are_ranked_and_drop_the_prefix_token(store):
    ex = store.examples(24, 7)
    assert [e["activation"] for e in ex] == [8.0, 5.0]
    assert ex[0]["tokens"] == ["The", " city", " of", " Patras", "."]
    assert ex[0]["tokens"][ex[0]["position"]] == " of"
    assert ex[1]["tokens"][ex[1]["position"]] == "0"


def test_feature_never_fired_is_none(store):
    assert store.feature(24, 12345) is None
    assert store.feature(3, 7) is None  # layer not built
    assert store.layers() == [24]
    assert top_features(store, 24, 1) == [7]


def test_labels_append_latest_wins_and_search(store):
    assert store.label(24, 7) is None
    store.append_label({"layer": 24, "feature": 7, "label": "old", "explanation": ""})
    store.append_label({"layer": 24, "feature": 7, "label": "preposition after a place",
                        "explanation": "fires on ' of' in 'city of X'"})
    assert store.label(24, 7)["label"] == "preposition after a place"
    # A fresh reader sees the same thing from disk.
    assert DictionaryStore(store.dir).label(24, 7)["label"] == "preposition after a place"
    assert [r["feature"] for r in store.search_labels("CITY OF")] == [7]
    assert store.search_labels("nothing like this") == []


def test_render_marks_the_firing_token(store):
    ex = store.examples(24, 7)[0]
    assert render_example(ex).startswith("The city[[ of]] Patras.")
    prompt = build_prompt(24, 7, store.examples(24, 7))
    assert "L24:7" in prompt and "[[0]]" in prompt


class FakeMessages:
    def __init__(self, payload=None, stop_reason="end_turn", exc=None):
        self.payload, self.stop_reason, self.exc, self.calls = payload, stop_reason, exc, []

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(
            stop_reason=self.stop_reason, model="claude-opus-5-5",
            content=[SimpleNamespace(type="text", text=json.dumps(self.payload))],
            usage=SimpleNamespace(input_tokens=300, output_tokens=40),
        )


def fake_client(**kw):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(**kw)))


def test_label_feature_records_provenance(store):
    client = fake_client(payload={"label": "x", "explanation": "y", "confidence": "high"})
    rec = label_feature(store, 24, 7, client=client)
    assert rec["model"] == "claude-opus-5-5" and rec["prompt_version"] == "v2"
    assert [e["context"] for e in rec["examples_used"]] == [0, 1]
    call = client.beta.messages.calls[0]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["fallbacks"] == "default"
    assert store.label(24, 7)["label"] == "x"


def test_labelling_prompt_names_the_dictionarys_own_model(store):
    m = json.loads((store.dir / "manifest.json").read_text())
    for model_id, name in (("qwen3-0.6b", "Qwen3 0.6B"), ("gemma-2-2b", "Gemma 2 2B")):
        (store.dir / "manifest.json").write_text(json.dumps({**m, "model_id": model_id}))
        client = fake_client(payload={"label": "x", "explanation": "y", "confidence": "high"})
        label_feature(store, 24, 7, client=client)
        system = client.beta.messages.calls[0]["system"]
        assert name in system
        assert ("Qwen" in system) == (model_id == "qwen3-0.6b")


def test_flags_for_features_that_fire_too_often_or_too_rarely(store):
    m = json.loads((store.dir / "manifest.json").read_text())
    m["corpus"] = {"n_contexts": 1000, "ctx_len": 11}  # 10,000 tokens
    (store.dir / "manifest.json").write_text(json.dumps(m))
    assert store.corpus_tokens() == 10_000
    assert store.flags(0.01) == ["broad"]
    assert store.flags(0.0099) == []
    assert store.flags(0.0005) == []  # exactly 5 firings
    assert store.flags(0.0004) == ["rare"]


def test_label_feature_refusal_and_missing_credentials(store):
    with pytest.raises(RuntimeError, match="declined"):
        label_feature(store, 24, 7, client=fake_client(payload={}, stop_reason="refusal"))
    with pytest.raises(LabelerUnavailable):
        label_feature(store, 24, 7, client=fake_client(
            exc=TypeError("Could not resolve authentication method. Expected one of api_key")))
    assert store.label(24, 7) is None


def _cli_result(**over):
    out = {"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn",
           "structured_output": {"label": "city name", "explanation": "e", "confidence": "medium"},
           "modelUsage": {"claude-haiku-5-5": {"outputTokens": 5}, "claude-opus-5-5": {"outputTokens": 40}},
           "usage": {"input_tokens": 2, "cache_creation_input_tokens": 300,
                     "cache_read_input_tokens": 0, "output_tokens": 40}}
    out.update(over)
    return json.dumps(out)


def test_label_feature_via_claude_code(store, monkeypatch):
    from aimd.dictionary import label as label_mod

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return SimpleNamespace(stdout=_cli_result(), stderr="", returncode=0)

    monkeypatch.setattr(label_mod.subprocess, "run", fake_run)
    rec = label_feature(store, 24, 7, client=label_mod.ClaudeCodeClient("claude"))
    assert rec["label"] == "city name" and rec["via"] == "claude-code"
    assert rec["model"] == "claude-opus-5-5"
    assert rec["usage"] == {"input_tokens": 302, "output_tokens": 40}
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"] and "--json-schema" in cmd
    assert cmd[cmd.index("--tools") + 1] == ""  # no tools for the labeller
    assert "L24:7" in seen["kw"]["input"]  # prompt goes on stdin
    assert store.label(24, 7)["label"] == "city name"


def test_claude_code_not_signed_in_and_errors(store, monkeypatch):
    from aimd.dictionary import label as label_mod

    client = label_mod.ClaudeCodeClient("claude")
    monkeypatch.setattr(label_mod.subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        stdout=_cli_result(is_error=True, subtype="error", result="Not logged in · Please run /login"),
        stderr="", returncode=1))
    with pytest.raises(LabelerUnavailable, match="not signed in"):
        label_feature(store, 24, 7, client=client)
    monkeypatch.setattr(label_mod.subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        stdout=_cli_result(stop_reason="refusal", structured_output=None), stderr="", returncode=0))
    with pytest.raises(RuntimeError, match="declined"):
        label_feature(store, 24, 7, client=client)
    assert store.label(24, 7) is None


def test_make_client_backend_choice(monkeypatch):
    from aimd.dictionary import label as label_mod

    monkeypatch.setattr(label_mod.shutil, "which", lambda name: "C:/bin/claude.exe")
    assert isinstance(label_mod.make_client("auto"), label_mod.ClaudeCodeClient)
    assert not isinstance(label_mod.make_client("api"), label_mod.ClaudeCodeClient)
    monkeypatch.setattr(label_mod.shutil, "which", lambda name: None)
    with pytest.raises(LabelerUnavailable, match="not on PATH"):
        label_mod.make_client("claude-code")
    assert not isinstance(label_mod.make_client("auto"), label_mod.ClaudeCodeClient)
    with pytest.raises(LabelerUnavailable):
        label_mod.make_client("bogus")


@pytest.fixture
def api(tmp_path, registry):
    build_fake(tmp_path, registry.transcoder_set(SET_ID).revision)
    calls = []

    def labeler(s, layer, feature):
        calls.append((layer, feature))
        if feature == 9:
            raise LabelerUnavailable("no credentials")
        return s.append_label({"layer": layer, "feature": feature, "label": "lbl", "explanation": "e"})

    client = TestClient(create_app(object(), object(), registry, dictionary_root=tmp_path, labeler=labeler))
    client.calls = calls
    return client


def test_api_feature_examples_and_label_flow(api):
    info = api.get(f"/api/dictionary/{SET_ID}").json()
    assert info["layers"] == [24] and info["n_labels"] == 0

    r = api.get(f"/api/dictionary/{SET_ID}/features/24/7?examples=1")
    assert r.status_code == 200
    body = r.json()
    assert body["flags"] == ["broad"]
    assert body["max_activation"] == 8.0 and len(body["examples"]) == 1 and body["label"] is None

    r = api.post(f"/api/dictionary/{SET_ID}/features/24/7/label")
    assert r.status_code == 200 and r.json()["label"] == "lbl"
    assert api.get(f"/api/dictionary/{SET_ID}/features/24/7").json()["label"]["label"] == "lbl"
    assert [x["feature"] for x in api.get(f"/api/dictionary/{SET_ID}/labels?q=LBL").json()] == [7]


def test_api_errors(api):
    r = api.get(f"/api/dictionary/{SET_ID}/features/24/5")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert api.get("/api/dictionary/nope").status_code == 404
    assert api.get("/api/dictionary/gemma-scope-plt-16k").json()["error"]["code"] == "not_found"  # not built
    r = api.post(f"/api/dictionary/{SET_ID}/features/24/9/label")
    assert r.status_code == 503 and r.json()["error"]["code"] == "labeler_unavailable"
    r = api.post(f"/api/dictionary/{SET_ID}/features/24/5/label")
    assert r.status_code == 404 and api.calls == [(24, 9)]
