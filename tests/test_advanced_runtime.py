"""Stronger circuit tests (ADR-016) on the tiny random model of test_intervention_runtime, each checked against a second way of working it out."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("circuit_tracer")

from test_intervention_runtime import D_TC, N_LAYERS, _n_temp_hooks, model, tokens  # noqa: E402,F401

from aimd.contracts import AloneParams, HeadsParams, InteractParams, WordsParams  # noqa: E402
from aimd.worker import JobFailure, advanced  # noqa: E402
from aimd.worker import torch_intervene as ti  # noqa: E402
from aimd.worker.odds import words_of  # noqa: E402


def active(model, tokens):  # noqa: F811
    logits, acts = model.get_activations(tokens)
    return ti.last_probs(logits), [(int(a), int(b), int(c)) for a, b, c in acts.nonzero() if b >= model.zero_positions.stop]


def site(s):
    return {"layer": s[0], "position": s[1], "feature": s[2]}


def test_keeping_every_feature_changes_nothing_and_dropping_one_is_the_usual_test(model, tokens):  # noqa: F811
    base, sites = active(model, tokens)
    assert torch.allclose(advanced.alone_pass(model, tokens, sites_all(model, tokens)), base, atol=1e-6)
    gone = max(sites, key=lambda s: s[0] == N_LAYERS - 1)  # in the last layer nothing later can start to fire
    logits, _ = model.feature_intervention(tokens, [(*gone, 0.0)], freeze_attention=False, return_activations=False)
    kept = [s for s in sites_all(model, tokens) if s != gone]
    assert torch.allclose(advanced.alone_pass(model, tokens, kept), ti.last_probs(logits), atol=1e-6)
    assert _n_temp_hooks(model) == 0


def sites_all(model, tokens):  # noqa: F811
    """Every feature at every word, also those that are silent now."""
    return [(la, p, f) for la in range(N_LAYERS) for p in range(len(tokens)) for f in range(D_TC)]


def test_alone_with_no_features_is_the_model_without_its_dictionary(model, tokens):  # noqa: F811
    """Worked out again by hand: each MLP output minus what the dictionary rebuilds of it, from the input it then gets."""
    seen = {}

    def read(x, hook):
        seen[hook.layer()] = x

    def cut(x, hook):
        t = model.transcoders[hook.layer()]
        a = torch.relu(seen[hook.layer()] @ t.W_enc.T + t.b_enc)
        a[:, model.zero_positions] = 0
        return x - a @ t.W_dec

    hooks = [(f"blocks.{i}.{n}", fn) for i in range(N_LAYERS) for n, fn in ((model.feature_input_hook, read), (model.feature_output_hook, cut))]
    with torch.no_grad(), model.hooks(hooks):
        want = ti.last_probs(model(tokens))
    assert torch.allclose(advanced.alone_pass(model, tokens, []), want, atol=1e-5)


def test_alone_job(model, tokens):  # noqa: F811
    _, sites = active(model, tokens)
    r = advanced.alone(model, tokens, AloneParams(prompt="x", features=[site(s) for s in sites[:3]], controls=2), D_TC)
    assert [x.mode for x in r.runs] == ["free", "frozen"] and len(r.runs[0].control_probs) == 2 and not r.runs[1].control_probs
    assert r.n_active == int((model.get_activations(tokens)[1] > 0).sum())
    x = r.runs[0]
    assert x.share == advanced.share_kept(x.prob_full, x.prob_empty, x.prob_alone)


def test_share_kept():
    assert advanced.share_kept(0.9, 0.1, 0.5) == pytest.approx(0.5)
    assert advanced.share_kept(0.9, 0.1, 0.9) == pytest.approx(1) and advanced.share_kept(0.5, 0.45, 0.5) is None


def test_two_groups(model, tokens):  # noqa: F811
    base, sites = active(model, tokens)
    a, b = sites[0], sites[-1]
    r = advanced.interact(model, tokens, InteractParams(prompt="x", a=[site(a)], b=[site(b)], controls=3), D_TC)
    t = r.target.token_id

    def prob(group, frozen):
        return float(ti.last_probs(model.feature_intervention(tokens, [(*s, 0.0) for s in group], freeze_attention=frozen)[0])[t])

    for run in r.runs:
        frozen = run.mode == "frozen"
        assert [run.prob_a, run.prob_b, run.prob_both] == pytest.approx([prob([a], frozen), prob([b], frozen), prob([a, b], frozen)], abs=1e-6)
    assert len(r.controls) == 3
    for bad in ([site(a)], [site((a[0], a[1], next(f for f in range(D_TC) if (a[0], a[1], f) not in sites)))]):  # shared, and not active
        with pytest.raises(JobFailure):
            advanced.interact(model, tokens, InteractParams(prompt="x", a=[site(a)], b=bad, controls=0), D_TC)


def test_extra_is_zero_when_effects_add_up():
    lo, points = advanced.extra(0.5, 1 / (1 + 2.718281828), 1 / (1 + 2.718281828 ** 2), 1 / (1 + 2.718281828 ** 3))
    assert lo == pytest.approx(0, abs=1e-6) and points == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("last", [False, True])
def test_head_shares_add_up_to_the_connection_in_the_graph(model, tokens, last):  # noqa: F811
    """The whole is compared with circuit-tracer's own number."""
    _, sites = active(model, tokens)
    s = next(x for x in sites if x[0] == 0 and (x[1] == len(tokens) - 1) == last)
    value = float(model.get_activations(tokens)[1][s])
    tid = 7
    heads, straight, total = advanced.head_shares(model, tokens, s, value, tid)
    assert len(heads) == (N_LAYERS - 1) * model.cfg.n_heads
    from circuit_tracer.attribution.attribute import attribute
    g = attribute(tokens, model, max_n_logits=40, desired_logit_prob=1.0, batch_size=64, verbose=False)
    feats = g.active_features[g.selected_features].tolist()
    row = [t.vocab_idx for t in g.logit_targets].index(tid) - len(g.logit_targets)
    assert total == pytest.approx(float(g.adjacency_matrix[row, feats.index(list(s))]), rel=1e-3, abs=1e-5)
    assert sum(h.amount for h in heads) + straight == pytest.approx(total)
    if not last:  # another word than the last can only reach the answer through a head
        assert straight == pytest.approx(0, abs=1e-5)


def test_heads_job(model, tokens):  # noqa: F811
    _, sites = active(model, tokens)
    s = next(x for x in sites if x[0] == 0)
    r = advanced.heads(model, tokens, HeadsParams(prompt="x", feature=site(s), top=3, controls=2), D_TC)
    assert [h.random for h in r.holds] == [False] * 3 + [True] * 2
    logits, _ = model.feature_intervention(tokens, [(*s, 0.0)], freeze_attention=False, return_activations=False)
    assert r.moved == pytest.approx(float(ti.last_probs(logits)[r.target.token_id]) - r.target.prob, abs=1e-6)
    assert _n_temp_hooks(model) == 0


def test_each_direction_is_read_once(model, monkeypatch):  # noqa: F811
    read = []
    real = model.transcoders._get_decoder_vectors
    monkeypatch.setattr(model.transcoders, "_get_decoder_vectors", lambda layer, ids: read.extend(ids.tolist()) or real(layer, ids))
    d = advanced.Directions(model)
    for ids in ([3, 9], [1, 3, 20], [9, 20]):
        assert torch.equal(d(1, torch.tensor(ids)), model.transcoders[1].W_dec[ids])
    assert read == [3, 9, 1, 20]


def test_a_circuit_on_other_prompts(model, tokens, monkeypatch):  # noqa: F811
    from aimd.contracts import ElsewhereParams

    other = torch.tensor([1, 2, 4, 6, 8])
    monkeypatch.setattr(model, "ensure_tokenized", lambda p: other, raising=False)
    _, sites = active(model, tokens)
    r = advanced.elsewhere(model, tokens, ElsewhereParams(prompt="x", features=[site(s) for s in sites[:4]], others=["y"], controls=2), D_TC)
    home, there = r.prompts
    assert home.n_features == 4 and home.prompt == "x" and set(home.moved) == {"free", "frozen"} and len(home.random_moved) == 2
    acts = model.get_activations(other)[1]
    kinds = {(s[0], s[2]) for s in sites[:4]}
    assert there.n_features == sum(float(acts[a, p, c]) > 0 for a, c in kinds for p in range(1, 5))


def test_words_of_a_prompt():
    assert words_of(["<s>", "The", " cap", "ital", " of", " ", "France", ".", "\n", "It"], 1) == [
        ("The", [1]), ("capital", [2, 3]), ("of", [4]), ("France.", [6, 7]), ("It", [9])]


def test_each_word_is_switched_off_with_the_graphs_best_features(model, tokens, monkeypatch):  # noqa: F811
    import numpy as np

    from aimd.worker import circuits

    first = model.zero_positions.stop
    n_pos = len(tokens)
    feats = np.array([(la, p, f) for p in range(first, n_pos - 1) for la in range(N_LAYERS) for f in range(D_TC)])
    graph = type("G", (), {"features": feats, "nf": len(feats), "output": lambda self, t: 0})()
    worth = np.random.default_rng(0).random(len(feats))
    monkeypatch.setattr(circuits, "influence", lambda g, out: worth)
    monkeypatch.setattr(circuits, "traceable", lambda g: np.ones(len(feats)))
    pieces = ["<s>"] * first + [" a"] * (n_pos - first - 2) + ["b", " c"]
    r = advanced.words(model, tokens, WordsParams(prompt="x", graph_job_id="g", per_piece=3), D_TC, graph, pieces)
    assert len(r.words) == n_pos - first - 1 and r.words[-1].n_features == 0 and r.words[-1].moved == {"frozen": 0.0, "free": 0.0}
    w = r.words[-2]
    assert w.text == "ab" and len(w.positions) == 2 and w.n_features == 6
    best = [tuple(int(x) for x in feats[i]) for i in np.argsort(-worth) if feats[i][1] == w.positions[0]][:3] + \
           [tuple(int(x) for x in feats[i]) for i in np.argsort(-worth) if feats[i][1] == w.positions[1]][:3]
    with torch.no_grad():
        logits, _ = model.feature_intervention(tokens, [(*s, 0.0) for s in best], freeze_attention=False, return_activations=False)
    assert w.moved["free"] == pytest.approx(float(ti.last_probs(logits)[r.target.token_id]) - r.target.prob, abs=1e-6)
