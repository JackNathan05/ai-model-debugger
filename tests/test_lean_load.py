"""The low-memory loader gives the same model as TransformerLens's own loading (no downloads, CPU)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from aimd.registry import load_registry  # noqa: E402
from aimd.families import FAMILIES  # noqa: E402
from aimd.worker.lean_load import _EmptyOn, copy_weights  # noqa: E402

LEAN_ARCHITECTURES = {f.id for f in FAMILIES.values() if f.lean}


def tiny(arch: str):
    """A tiny random model in Hugging Face form (bfloat16) and its TransformerLens config and converter."""
    import transformers
    from transformer_lens import HookedTransformerConfig
    from transformer_lens.pretrained.weight_conversions import convert_llama_weights, convert_qwen3_weights

    torch.manual_seed(0)
    sizes = dict(hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=4, vocab_size=30, max_position_embeddings=32)
    cls, conf, convert = {
        "qwen3": (transformers.Qwen3ForCausalLM, transformers.Qwen3Config, convert_qwen3_weights),
        "llama": (transformers.LlamaForCausalLM, transformers.LlamaConfig, convert_llama_weights),
    }[arch]
    hf = cls(conf(**sizes)).to(torch.bfloat16).requires_grad_(False)
    cfg = HookedTransformerConfig(
        n_layers=2, d_model=16, n_ctx=32, d_head=4, n_heads=4, n_key_value_heads=2, d_mlp=24, d_vocab=30, act_fn="silu",
        normalization_type="RMS", positional_embedding_type="rotary", rotary_dim=4, gated_mlp=True, final_rms=True,
        use_qk_norm=arch == "qwen3", original_architecture=cls.__name__, device="cpu", dtype=torch.float32)
    return hf, cfg, convert


@pytest.mark.parametrize("arch", sorted(LEAN_ARCHITECTURES))
def test_same_weights_and_output_as_the_library(arch):
    from transformer_lens import HookedTransformer

    hf, cfg, convert = tiny(arch)
    library = HookedTransformer(cfg, move_to_device=False)
    library.load_and_process_state_dict(
        convert(hf.float(), cfg), fold_ln=False, center_writing_weights=False, center_unembed=False)

    hf, cfg, convert = tiny(arch)
    with _EmptyOn(torch.device("cpu")):
        lean = HookedTransformer(cfg, move_to_device=False)
    weights = convert(hf, cfg)
    copy_weights(lean, weights)
    assert weights == {}  # freed as they were copied

    a, b = library.state_dict(), lean.state_dict()
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].dtype == b[key].dtype and torch.equal(a[key], b[key]), key
    tokens = torch.tensor([[1, 5, 7, 9]])
    assert torch.equal(library(tokens), lean(tokens))


def test_only_empty_weights_are_created_on_the_device():
    with _EmptyOn(torch.device("meta")):
        assert torch.empty(3).device.type == "meta"
        assert torch.empty(3, device="cpu").device.type == "cpu"
        assert torch.zeros(3).device.type == torch.arange(3).device.type == "cpu"
    assert torch.empty(3).device.type == "cpu"


def test_refuses_weights_it_cannot_copy_faithfully():
    from transformer_lens import HookedTransformer

    hf, cfg, convert = tiny("qwen3")
    model = HookedTransformer(cfg, move_to_device=False)
    biased = convert(hf, cfg)
    biased["blocks.1.attn._b_V"] = torch.ones_like(biased["blocks.1.attn._b_V"])
    with pytest.raises(RuntimeError, match="not zero"):
        copy_weights(model, biased)
    missing = convert(hf, cfg)
    del missing["blocks.0.mlp.W_in"]
    with pytest.raises(RuntimeError, match="Missing"):
        copy_weights(model, missing)


def test_gemma_keeps_the_library_path():
    archs = {m.architecture.lower() for m in load_registry().models}
    assert LEAN_ARCHITECTURES < archs
    assert not any(a.startswith("gemma") for a in LEAN_ARCHITECTURES)
