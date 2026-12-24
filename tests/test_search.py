"""Finding features by meaning. A tiny fake embedder stands in for the model, which CI does not download."""

import hashlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aimd.api.app import create_app
from aimd.dictionary import search
from aimd.dictionary.search import DescriptionSearch, MiniLM, SearchUnavailable
from aimd.dictionary.store import DictionaryStore
from aimd.registry import load_registry
from test_descriptions import SET_ID, build

URL = f"/api/dictionary/{SET_ID}/search"
MEANINGS = [("city", "place", "geographic"), ("money", "finance")]


class Fake:
    """One axis per meaning, plus one for everything else."""

    def __init__(self):
        self.texts = []

    def __call__(self, texts):
        self.texts += texts
        v = np.array([[*(sum(w in t.lower() for w in m) for m in MEANINGS), 0.1] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def store(tmp_path):
    s = DictionaryStore(build(tmp_path))
    s.append_label({"layer": 24, "feature": 7, "label": "major city names", "explanation": "", "source": "llm"})
    s.append_label({"layer": 24, "feature": 8, "label": "money words", "explanation": "", "source": "llm"})
    return s


def client(tmp_path, find):
    return TestClient(create_app(object(), object(), load_registry(), dictionary_root=tmp_path, search=find))


def test_finds_by_meaning_with_evidence(store, tmp_path):
    body = client(tmp_path, DescriptionSearch(Fake)).get(URL, params={"q": "geographic places"}).json()
    assert body["described"] == 2
    [hit] = body["hits"]  # the money feature is too far away to be shown
    assert (hit["layer"], hit["feature"], hit["label"]["label"]) == (24, 7, "major city names")
    assert hit["score"] > 0.9 and len(hit["examples"]) == 3
    assert hit["examples"][0]["tokens"][hit["examples"][0]["position"]] == " cat"


def test_uses_current_descriptions_and_embeds_each_text_once(store):
    fake = Fake()
    find = DescriptionSearch(lambda: fake)
    assert [d["feature"] for _, d in find(store, "finance")] == [8]
    n = len(fake.texts)
    find(store, "finance")
    assert fake.texts[n:] == ["finance"]
    old = store.label(24, 8)
    store.append_review({"label_id": old["id"], "verdict": "rejected"})
    assert find(store, "finance") == []
    store.append_label({"layer": 24, "feature": 7, "label": "finance", "explanation": "", "source": "human"})
    assert [d["label"] for _, d in find(store, "money")] == ["finance"]


def test_nothing_described_yet(tmp_path):
    build(tmp_path)
    assert client(tmp_path, DescriptionSearch(Fake)).get(URL, params={"q": "x"}).json() == {"described": 0, "hits": []}


def test_not_installed_says_how_to_set_it_up(store, tmp_path):
    def missing():
        raise SearchUnavailable("the search model has not been downloaded")
    r = client(tmp_path, DescriptionSearch(missing)).get(URL, params={"q": "x"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "search_unavailable"
    assert "--download" in r.json()["error"]["hint"]


def test_blank_question_is_refused(store, tmp_path):
    api = client(tmp_path, DescriptionSearch(Fake))
    assert api.get(URL, params={"q": "  "}).status_code == 400
    assert api.get(URL, params={"q": ""}).status_code == 422


def test_model_folder_without_files_is_unavailable(tmp_path):
    with pytest.raises(SearchUnavailable):
        MiniLM(tmp_path)


def test_download_refuses_a_wrong_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(search.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"data"))
    monkeypatch.setattr(search, "FILES", {"onnx/model.onnx": "0" * 64})
    with pytest.raises(RuntimeError, match="checksum"):
        search.download(tmp_path)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(search, "FILES", {"onnx/model.onnx": hashlib.sha256(b"data").hexdigest()})
    search.download(tmp_path)
    assert (tmp_path / "model.onnx").read_bytes() == b"data"
