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
import json
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

# Only for families whose TransformerLens weight converter just renames, reshapes and transposes (``Family.lean``). Others
# (Gemma scales its embedding, for example) must be converted at full precision by the library.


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


LOCAL = "folder:"  # in place of a Hugging Face reference: a set trained here


def load_transcoders(ref: str, **kw):
    """circuit-tracer's own loading, from Hugging Face or from a folder that aimd.dictionary.train wrote."""
    from circuit_tracer.utils import hf_utils

    if not ref.startswith(LOCAL):
        return hf_utils.load_transcoder_from_hub(ref, **kw)
    folder = Path(ref.removeprefix(LOCAL))
    s = json.loads((folder / "set.json").read_text(encoding="utf-8"))
    config = {"model_kind": "transcoder_set", "scan_name": s["fingerprint"], "feature_input_hook": s["feature_input_hook"], "feature_output_hook": s["feature_output_hook"],
              "transcoders": [str(folder / f"layer_{i}.safetensors") for i in range(s["n_layers"])]}
    return hf_utils.load_transcoders(config, **kw), config


def load_replacement_model(hf_repo: str, revision: str, transcoder_ref: str, *, tokenizer, device: torch.device,
                           dtype: torch.dtype, lazy_encoder: bool, lazy_decoder: bool):
    """Same result as circuit-tracer's `ReplacementModel.from_pretrained(..., backend="transformerlens")`."""
    from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
    from transformer_lens import loading_from_pretrained as loading
    from transformers import AutoModelForCausalLM

    transcoders, _ = load_transcoders(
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


def keep_readers(model) -> None:
    """Keep the weights that read features on the GPU, in the number format of their file, instead of reading them from disk at every use.

    The numbers used are the same as without this: each layer is converted when it is needed. A set stored in bfloat16 takes half of
    what `lazy_encoder=False` takes in float32.
    """
    from circuit_tracer.transcoder.single_layer_transcoder import SingleLayerTranscoder
    from safetensors import safe_open

    class Kept(SingleLayerTranscoder):
        def __getattr__(self, name):
            if name == "W_enc" and (stored := self.__dict__.get("stored_enc")) is not None:
                return stored.to(self.dtype)
            return super().__getattr__(name)

    for t in model.transcoders:
        if t.lazy_encoder:
            with safe_open(t.transcoder_path, framework="pt", device=str(t.device)) as f:
                t.__dict__["stored_enc"] = f.get_tensor("W_enc")
            t.__class__ = Kept
