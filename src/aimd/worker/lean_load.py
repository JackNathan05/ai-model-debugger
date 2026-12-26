"""Load a model without holding several full copies of it in main memory.

TransformerLens reads the checkpoint at the requested precision, builds a second full-size model in
main memory, and clones every weight once more while processing them, before moving the result to the
GPU. For Qwen3 0.6B at float32 that needs about 10 GB of RAM for a 3.5 GB model.

Here the checkpoint is read at its stored precision, the model's weights are created on the target
device straight away, and each weight is converted as it is copied across. The result is the same
model, bit for bit: widening bfloat16 to float32 is exact, and the skipped processing does nothing for
these architectures (no layer norm folding or centering is asked for, and they have no value biases,
which is checked).
"""

from __future__ import annotations

import gc

import torch
from torch.overrides import TorchFunctionMode

# Architectures whose TransformerLens weight converter only renames, reshapes and transposes. Others
# (Gemma scales its embedding, for example) must be converted at full precision by the library.
LEAN_ARCHITECTURES = {"qwen3", "llama"}


class _EmptyOn(TorchFunctionMode):
    """Creates `torch.empty` tensors on `device`. TransformerLens uses `torch.empty` only for weights that
    are about to be filled; computed buffers (rotary tables) stay on the CPU, so their values do not change."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.empty and kwargs.get("device") is None:
            kwargs["device"] = self.device
        return func(*args, **kwargs)


def copy_weights(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Copy `state_dict` into `model` one weight at a time, emptying `state_dict` as it goes."""
    params = dict(model.named_parameters())
    missing = sorted(params.keys() - state_dict.keys())
    unknown = sorted(state_dict.keys() - params.keys())
    if missing or unknown:
        raise RuntimeError(f"Weights do not match the model. Missing: {missing[:5]}. Unknown: {unknown[:5]}.")
    for key in list(state_dict):
        value = state_dict.pop(key)
        if key.endswith("b_V") and value.any():
            raise RuntimeError(f"{key} is not zero: this model needs TransformerLens's own weight processing.")
        if value.shape != params[key].shape:
            raise RuntimeError(f"{key} has shape {tuple(value.shape)}, expected {tuple(params[key].shape)}.")
        with torch.no_grad():
            params[key].copy_(value)


def load_replacement_model(hf_repo: str, revision: str, transcoder_ref: str, *, tokenizer, device: torch.device,
                           dtype: torch.dtype, lazy_encoder: bool, lazy_decoder: bool):
    """Same result as circuit-tracer's `ReplacementModel.from_pretrained(..., backend="transformerlens")`."""
    from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
    from transformer_lens import loading_from_pretrained as loading
    from transformers import AutoModelForCausalLM

    transcoders, _ = load_transcoder_from_hub(
        transcoder_ref, device=device, dtype=dtype, lazy_encoder=lazy_encoder, lazy_decoder=lazy_decoder)
    name = loading.get_official_model_name(hf_repo)
    cfg = loading.get_pretrained_model_config(name, hf_cfg={}, fold_ln=False, device=device, dtype=dtype, revision=revision)
    with _EmptyOn(device):
        model = TransformerLensReplacementModel(cfg, tokenizer, move_to_device=False)
    hf_model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype="auto")
    state_dict = loading.get_pretrained_state_dict(name, cfg, hf_model)
    del hf_model  # state_dict now holds the only references, so each weight is freed once copied
    gc.collect()
    copy_weights(model, state_dict)
    model.move_model_modules_to_device()
    model._configure_replacement_model(transcoders)
    return model
