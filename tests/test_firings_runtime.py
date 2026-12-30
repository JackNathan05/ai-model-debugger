"""TorchRuntime._collect_firings on a tiny stand-in model (CPU). Skipped without torch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from aimd.contracts import CollectFiringsParams, FeatureRef  # noqa: E402
from aimd.worker import JobFailure  # noqa: E402
from aimd.worker.runtime import TorchRuntime, encoder_threshold  # noqa: E402


class TinyModel:
    """Its MLP input at layer L is one-hot(token) * (L + 1), so features can be checked by hand."""

    cfg = SimpleNamespace(d_vocab=4, n_layers=2)
    feature_input_hook = "mlp.hook_in"
    zero_positions = slice(0, 1)

    def __init__(self, act):
        W = torch.tensor([[1.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, -1.0, 3.0]])
        self.transcoders = [SimpleNamespace(W_enc=W, b_enc=torch.tensor([0.0, -1.0, 0.0]), activation_function=act)] * 2

    def run_with_hooks(self, toks, fwd_hooks, stop_at_layer):
        assert stop_at_layer == max(int(n.split(".")[1]) for n, _ in fwd_hooks) + 1
        for name, fn in fwd_hooks:
            fn(torch.nn.functional.one_hot(toks, 4).float() * (int(name.split(".")[1]) + 1), hook=None)


def collect(act, features, contexts, batch_size=1):
    rt = SimpleNamespace(device=torch.device("cpu"))
    p = CollectFiringsParams(features=[FeatureRef(layer=la, feature=f) for la, f in features],
                             contexts=contexts, batch_size=batch_size)
    r = TorchRuntime._collect_firings(rt, TinyModel(act), p, 3, lambda *a: None)
    return {(f.layer, f.feature): f.firings for f in r.features}


CONTEXTS = [[1, 1, 0], [3, 3, 2], [0, 2, 1]]


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_finds_every_firing_except_on_the_prefix_token(batch_size):
    got = collect(torch.nn.functional.relu, [(1, 2), (0, 1), (1, 1)], CONTEXTS, batch_size)
    assert got[(0, 1)] == [(0, 1, 1.0), (2, 2, 1.0)]  # token 1: 2 - 1
    assert got[(1, 1)] == [(0, 1, 3.0), (2, 2, 3.0)]  # twice the input at layer 1
    assert got[(1, 2)] == [(1, 1, 6.0)]  # token 3 fires, token 2 is negative


def test_jumprelu_uses_each_features_own_threshold():
    act = SimpleNamespace(threshold=torch.tensor([0.0, 1.5, 0.0]))
    got = collect(act, [(0, 1), (1, 1)], CONTEXTS)
    assert got[(0, 1)] == [] and got[(1, 1)] == [(0, 1, 3.0), (2, 2, 3.0)]
    with pytest.raises(JobFailure, match="only ReLU and JumpReLU"):
        encoder_threshold(SimpleNamespace(k=5), torch.tensor([0]), "cpu")


@pytest.mark.parametrize("features, contexts", [([(2, 0)], CONTEXTS), ([(0, 3)], CONTEXTS),
                                                ([(0, 0)], [[0, 1], [0]]), ([(0, 0)], [[0, 9]])])
def test_bad_requests(features, contexts):
    with pytest.raises(JobFailure):
        collect(torch.nn.functional.relu, features, contexts)
