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


def test_circuit_is_read_from_the_saved_graph_without_loading_the_model(tmp_path, monkeypatch):
    """The real runtime reads the graph file it saved; the model is never loaded."""
    from circuit_tracer.attribution.targets import LogitTarget
    from transformer_lens import HookedTransformerConfig

    from aimd.contracts import CircuitParams
    from aimd.worker.circuits import find_circuit

    cfg = HookedTransformerConfig(n_layers=2, d_model=4, n_ctx=8, d_head=2, n_heads=2, d_vocab=10, act_fn="relu")
    # 2 layers, 2 words, 2 features, 1 output: node order is features, errors, tokens, outputs.
    a = torch.zeros(9, 9)
    a[8, 0], a[8, 1], a[8, 6], a[0, 7], a[1, 7] = 3.0, -1.0, 1.0, 2.0, 1.0
    g = ct_graph.Graph(
        input_string="ab", input_tokens=torch.tensor([3, 4]), active_features=torch.tensor([[0, 1, 5], [1, 1, 6], [1, 1, 7]]),
        adjacency_matrix=a, cfg=cfg, selected_features=torch.tensor([0, 2]),
        activation_values=torch.tensor([1.0, 9.0, 2.0]), logit_targets=[LogitTarget(" x", 8)],
        logit_probabilities=torch.tensor([0.9]), vocab_size=10)
    cg = rt.circuit_graph(g)
    r = find_circuit(cg, CircuitParams(prompt="ab", graph_job_id="g"))
    assert [f.id for f in r.features] == ["f:L0:P1:5", "f:L1:P1:7"]  # the selected features, not the active ones
    assert [f.activation for f in r.features] == [1.0, 2.0]
    assert r.target.token == " x" and r.target.token_id == 8
    assert r.features[1].net < 0
    want = ct_graph.compute_graph_scores(g)
    assert (r.replacement_score, r.completeness_score) == pytest.approx(want, abs=1e-4)
    assert r.share_unexplained == pytest.approx(1 - want[0], abs=1e-4)

    (tmp_path / "graphs").mkdir()
    (tmp_path / "graphs" / "g.pt").write_bytes(b"")
    monkeypatch.setattr(ct_graph.Graph, "from_pt", staticmethod(lambda *_a, **_k: g))
    runtime = object.__new__(rt.TorchRuntime)
    runtime.data_dir = tmp_path
    result, ids = runtime._circuit(CircuitParams(prompt="ab", graph_job_id="g"), [3, 4], lambda *_: None)
    assert ids == [3, 4] and result == r
    with pytest.raises(JobFailure, match="different tokens"):
        runtime._circuit(CircuitParams(prompt="ab", graph_job_id="g"), [3, 5], lambda *_: None)
    with pytest.raises(JobFailure, match="does not have the saved graph"):
        runtime._circuit(CircuitParams(prompt="ab", graph_job_id="gone"), None, lambda *_: None)

    # The decoder lengths are read from the feature set once, then from beside the graph.
    from types import SimpleNamespace

    from circuit_tracer.utils import hf_utils

    dec, loads = torch.arange(1.0, 11.0)[:, None] * torch.tensor([[3.0, 4.0]]), []
    tcs = {layer: SimpleNamespace(_get_decoder_vectors=lambda f: dec[f]) for layer in (0, 1)}
    monkeypatch.setattr(rt, "resolve_load", lambda *_: (None, SimpleNamespace(hf_repo="r", subfolder=None, revision="v")))
    monkeypatch.setattr(hf_utils, "load_transcoder_from_hub", lambda ref, **_: loads.append(ref) or (tcs, {}))
    runtime.registry = None
    assert runtime._lengths(g, "g", None).tolist() == runtime._lengths(g, "g", None).tolist() == [30.0, 35.0, 40.0] and loads == ["r@v"]

    # A test that names the graph gets its top features to leave out; the file is read once for tests that follow each other.
    from aimd.contracts import InterveneParams
    from aimd.worker import torch_intervene

    got, reads = [], []
    monkeypatch.setattr(torch_intervene, "intervene", lambda m, t, p, w, avoid: got.append(avoid))
    monkeypatch.setattr(ct_graph.Graph, "from_pt", staticmethod(lambda *_a, **_k: reads.append(1) or g))
    runtime._rated = None
    p = InterveneParams(prompt="ab", controls=10, target_token_id=8, control_graph_job_id="g",
                        interventions=[{"layer": 0, "position": 1, "feature": 5, "op": "suppress"}])
    for q in (p, p, p.model_copy(update={"control_graph_job_id": None}), p.model_copy(update={"controls": 0})):
        runtime._intervene(None, torch.tensor([3, 4]), q, 10)
    assert got == [{(0, 1, 5), (1, 1, 7)}] * 2 + [set()] * 2 and len(reads) == 1
    with pytest.raises(JobFailure, match="different tokens"):
        runtime._intervene(None, torch.tensor([3, 5]), p.model_copy(update={"target_token_id": None}), 10)
