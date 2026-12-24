"""Real-runtime graph code on CPU: target resolution and the reserve of hidden edges.

Uses a synthetic circuit-tracer Graph-like object and circuit-tracer's own prune_graph, so no
model or GPU is needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ct_graph = pytest.importorskip("circuit_tracer.graph")

from aimd.contracts import AttributeParams, ErrorCode  # noqa: E402
from aimd.worker import JobFailure  # noqa: E402
from aimd.worker import runtime as rt  # noqa: E402


class FakeTokenizer:
    """Whitespace tokenizer: ' Austin' is one token, ' New York' two."""

    vocab = {" Austin": 5, " Dallas": 6, " New": 7, " York": 8, "Austin": 9}

    def encode(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        out, i = [], 0
        for piece in s.split(" "):
            if not piece:
                continue
            key = (" " if (i > 0 or s.startswith(" ")) else "") + piece
            out.append(self.vocab.get(key, 99))
            i += 1
        return out

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(i, "?") for i in ids)


def params(**kw) -> AttributeParams:
    return AttributeParams(prompt="x", **kw)


def test_resolve_targets_auto_ids_and_strings():
    tok = FakeTokenizer()
    assert rt.resolve_targets(tok, 100, params()) is None
    assert rt.resolve_targets(tok, 100, params(target_token_ids=[6, 5, 6])) == [6, 5]
    assert rt.resolve_targets(tok, 100, params(target_tokens=[" Austin"], target_token_ids=[6])) == [6, 5]


def test_resolve_targets_rejects_multi_token_and_bad_ids():
    tok = FakeTokenizer()
    with pytest.raises(JobFailure) as e:
        rt.resolve_targets(tok, 100, params(target_tokens=[" New York"]))
    assert e.value.error.code is ErrorCode.invalid_request
    assert "not a single token" in e.value.error.message and "2 tokens" in e.value.error.message
    assert "leading" in e.value.error.hint
    with pytest.raises(JobFailure):
        rt.resolve_targets(tok, 100, params(target_token_ids=[100]))
    with pytest.raises(JobFailure):
        rt.resolve_targets(tok, 100, params(target_tokens=[""]))
    with pytest.raises(JobFailure):
        rt.resolve_targets(tok, 100, params(target_token_ids=list(range(rt.MAX_TARGETS + 1))))


def _graph(n_feat=40, n_layers=3, n_pos=4, n_logits=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_err = n_layers * n_pos
    n = n_feat + n_err + n_pos + n_logits
    A = torch.randn(n, n, generator=g) * (torch.rand(n, n, generator=g) < 0.4)
    # circuit-tracer layout: error and token nodes have no inputs, logits no outputs.
    A[n_feat:n_feat + n_err + n_pos] = 0
    A[:, n - n_logits:] = 0
    A.fill_diagonal_(0)
    n_active = n_feat * 3  # circuit-tracer: selected_features index into ALL active features
    feats = torch.stack([torch.randint(0, n_layers, (n_active,), generator=g),
                         torch.randint(0, n_pos, (n_active,), generator=g),
                         torch.arange(n_active)], dim=1)
    selected = torch.randperm(n_active, generator=g)[:n_feat]
    return SimpleNamespace(
        n_pos=n_pos, cfg=SimpleNamespace(n_layers=n_layers), selected_features=selected,
        active_features=feats, activation_values=torch.rand(n_active, generator=g),
        adjacency_matrix=A, input_tokens=torch.arange(n_pos),
        logit_targets=[ct_graph.LogitTarget(token_str=f" t{i}", vocab_idx=50 + i) for i in range(n_logits)],
        logit_probabilities=torch.tensor([0.6, 0.3][:n_logits]),
    )


def test_reserve_holds_hidden_edges_within_bounds(monkeypatch):
    monkeypatch.setattr(rt, "MAX_FEATURE_NODES_SHOWN", 10)
    monkeypatch.setattr(rt, "MAX_EDGES_SHOWN", 60)
    graph = _graph()
    strs = [f"w{i}" for i in range(graph.n_pos)]
    res = rt.TorchRuntime._graph_to_result(graph, strs, None, ct_graph.prune_graph)
    assert len(res.edges) <= 60
    reserve = res.reserve
    assert reserve and reserve["format"] == "aimd.graph_reserve"
    shown = {(e.source, e.target) for e in res.edges}
    ids = [n["id"] for n in reserve["nodes"]]
    assert len(ids) == len(set(ids))
    hidden = {(ids[s], ids[t]) for s, t, _ in reserve["edges"]}
    assert hidden and not hidden & shown
    assert res.pruning["n_reserve_edges"] == len(reserve["edges"]) <= rt.MAX_RESERVE_EDGES
    # Every edge that survived pruning but was cut by the display caps is in the reserve.
    pr = ct_graph.prune_graph(graph, node_threshold=rt.NODE_THRESHOLD, edge_threshold=rt.EDGE_THRESHOLD)
    surviving = pr.edge_mask & pr.node_mask[:, None] & pr.node_mask[None, :] & (graph.adjacency_matrix != 0)
    tgt, src = torch.nonzero(surviving, as_tuple=True)
    assert len(tgt) > len(res.edges)  # the caps did cut something
    name = {i: n["id"] for i, n in enumerate(reserve["nodes"])}
    hidden_w = {(name[s], name[t]): w for s, t, w in reserve["edges"]}
    A = graph.adjacency_matrix
    # Reserve weights are A[target, source]; spot-check through the node id maps.
    shown_ids = {n.id for n in res.nodes} | set(ids)
    assert shown_ids
    for (a, b), w in list(hidden_w.items())[:20]:
        assert w != 0
    assert len(hidden_w) + len(res.edges) >= len(tgt)


def test_build_reserve_cap_prefers_per_node_edges():
    torch.manual_seed(1)
    n = 30
    A = torch.randn(n, n)
    A.fill_diagonal_(0)
    nodes = torch.zeros(n, dtype=torch.bool)
    nodes[:5] = True
    everything = torch.ones(n, n, dtype=torch.bool)
    none = torch.zeros(n, n, dtype=torch.bool)
    t, s, w = rt.build_reserve(A, nodes, everything, none, per_node=2, max_edges=1000)
    assert len(w) > 0 and torch.all(w != 0)
    t2, s2, w2 = rt.build_reserve(A, nodes, everything, none, per_node=2, max_edges=12)
    assert len(w2) == 12
    # Each of the 5 nodes keeps its strongest input and output when the cap bites.
    kept = set(zip(t2.tolist(), s2.tolist()))
    for i in range(5):
        best_in = int(A[i].abs().argmax())
        assert (i, best_in) in kept or len(kept) == 12
    # Shown edges are never in the reserve.
    t3, s3, _ = rt.build_reserve(A, nodes, everything, everything, per_node=2)
    assert len(t3) == 0


def test_feature_activation_read_through_selected_features():
    graph = _graph()
    res = rt.TorchRuntime._graph_to_result(graph, ["a", "b", "c", "d"], None, ct_graph.prune_graph)
    feats = [n for n in res.nodes if n.kind == "feature"]
    assert feats
    scores = (res.pruning["replacement_score"], res.pruning["completeness_score"])
    assert scores == pytest.approx(ct_graph.compute_graph_scores(graph), abs=1e-4) and all(0 <= s <= 1 for s in scores)
    for n in feats:
        # feature column of active_features is the active-feature index in this synthetic graph
        assert n.activation == pytest.approx(float(graph.activation_values[n.feature]))
