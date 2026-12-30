"""Activation capture tests on a tiny random TransformerLens model (CPU, no downloads)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tl = pytest.importorskip("transformer_lens")

from aimd import activations as act  # noqa: E402
from aimd.contracts import ActivationComponent as C  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = tl.HookedTransformerConfig(
        n_layers=3, d_model=16, n_ctx=32, d_head=4, n_heads=4, d_mlp=32,
        d_vocab=50, act_fn="gelu", normalization_type="LN", device="cpu",
    )
    return tl.HookedTransformer(cfg)


@pytest.fixture
def tokens():
    return torch.tensor([[1, 7, 3, 9, 4]])


def _capture(model, tokens, **kw):
    # Tiny model has no tokenizer: feed tokens via to_tokens override.
    model.to_tokens = lambda prompt: tokens  # type: ignore[method-assign]
    return act.capture(model, "unused", **kw)


def test_hook_names_exist_on_model(tiny_model):
    for c in [C.resid_pre, C.resid_mid, C.mlp_in, C.mlp_out, C.attn_out]:
        for layer in range(tiny_model.cfg.n_layers):
            assert act.hook_name(c, layer) in tiny_model.hook_dict


def test_capture_shapes(tiny_model, tokens):
    cap = _capture(tiny_model, tokens)
    assert cap.n_positions == 5
    assert cap.tensors[(C.resid_pre, 0)].shape == (5, 16)
    assert cap.tensors[(C.mlp_in, 2)].shape == (5, 16)
    assert cap.tensors[(C.logits, act.LOGITS_LAYER)].shape == (5, 50)
    assert len(cap.tensors) == 5 * 3 + 1


def test_capture_does_not_change_weights(tiny_model, tokens):
    before = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    _capture(tiny_model, tokens)
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_capture_matches_plain_forward(tiny_model, tokens):
    cap = _capture(tiny_model, tokens, components=[C.logits])
    with torch.no_grad():
        expected = tiny_model(tokens)[0].numpy()
    np.testing.assert_allclose(cap.tensors[(C.logits, -1)], expected, rtol=1e-5, atol=1e-5)


def test_layer_subset_and_validation(tiny_model, tokens):
    cap = _capture(tiny_model, tokens, components=[C.resid_pre], layers=[1])
    assert list(cap.tensors) == [(C.resid_pre, 1)]
    with pytest.raises(ValueError, match="out of range"):
        _capture(tiny_model, tokens, layers=[9])


def test_parquet_roundtrip_and_filtered_reads(tiny_model, tokens, tmp_path):
    cap = _capture(tiny_model, tokens)
    path = act.write(tmp_path / "cap.parquet", cap, metadata={"model_id": "tiny", "seed": 0})

    full = act.read(path, component=C.mlp_out, layer=2)
    np.testing.assert_array_equal(full, cap.tensors[(C.mlp_out, 2)])

    one_token = act.read(path, component=C.resid_pre, layer=0, positions=[3])
    np.testing.assert_array_equal(one_token[0], cap.tensors[(C.resid_pre, 0)][3])

    idx = act.index(path)
    assert idx["metadata"] == {"model_id": "tiny", "seed": 0}
    assert {"component": "logits", "layer": -1} in idx["components"]
    assert idx["n_rows"] == 5 * (5 * 3 + 1)


def test_mixed_width_read_is_rejected(tiny_model, tokens, tmp_path):
    path = act.write(tmp_path / "cap.parquet", _capture(tiny_model, tokens))
    with pytest.raises(ValueError, match="different widths"):
        act.read(path)
