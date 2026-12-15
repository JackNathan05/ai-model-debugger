"""Activation capture and storage (PRD Phase 1.1, ADR-001 decision 5).

Captures the first-release components from a TransformerLens model and stores them in
Parquet, one row per (component, layer, token position). Rows can be read back filtered
by component, layer or position, so a UI can inspect a single token without loading the
whole capture (PRD §10.1: large activation data never goes entirely into the browser).

Naming: every stored activation is identified by `component` + `layer` + `position`.
`logits` uses layer = -1 because it isn't per-layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from aimd.contracts import ActivationComponent

if TYPE_CHECKING:  # torch / transformer_lens are worker-only dependencies
    from transformer_lens import HookedTransformer

LOGITS_LAYER = -1
SCHEMA_VERSION = "1"

# TransformerLens hook for each component. mlp_in is the normalized input the MLP actually
# reads (ln2 output), which is what per-layer transcoders encode.
_HOOKS: dict[ActivationComponent, str] = {
    ActivationComponent.resid_pre: "blocks.{layer}.hook_resid_pre",
    ActivationComponent.mlp_in: "blocks.{layer}.ln2.hook_normalized",
    ActivationComponent.mlp_out: "blocks.{layer}.hook_mlp_out",
    ActivationComponent.attn_out: "blocks.{layer}.hook_attn_out",
}


def hook_name(component: ActivationComponent, layer: int) -> str:
    if component is ActivationComponent.logits:
        raise ValueError("logits are the model output, not a hook")
    return _HOOKS[component].format(layer=layer)


@dataclass
class Capture:
    token_ids: list[int]
    token_strs: list[str]
    # (component, layer) -> array of shape (n_positions, dim), float32
    tensors: dict[tuple[ActivationComponent, int], np.ndarray] = field(default_factory=dict)

    @property
    def n_positions(self) -> int:
        return len(self.token_ids)


def capture(
    model: "HookedTransformer",
    prompt: "str | Sequence[int] | torch.Tensor",
    components: Sequence[ActivationComponent] = tuple(ActivationComponent),
    layers: Iterable[int] | None = None,
) -> Capture:
    """Run one forward pass and capture the requested components. Weights are not modified.

    `prompt` is either text (tokenized with `model.to_tokens`) or the exact token ids to run
    (a list of ints or a 1-D / (1, n) tensor). Pass token ids whenever an experiment already
    has canonical ids, so positions line up with attribution and interventions (ADR-001 obs. 6).
    """
    import torch

    layer_list = list(range(model.cfg.n_layers)) if layers is None else sorted(set(layers))
    for layer in layer_list:
        if not 0 <= layer < model.cfg.n_layers:
            raise ValueError(f"layer {layer} out of range 0..{model.cfg.n_layers - 1}")

    wanted = {
        hook_name(c, layer): (c, layer)
        for c in components if c is not ActivationComponent.logits
        for layer in layer_list
    }
    if isinstance(prompt, str):
        tokens = model.to_tokens(prompt)
    else:
        tokens = torch.as_tensor(prompt, dtype=torch.long).reshape(1, -1).to(model.cfg.device)
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens, names_filter=lambda n: n in wanted)

    result = Capture(
        token_ids=[int(t) for t in tokens[0]],
        token_strs=[model.tokenizer.decode([int(t)]) if model.tokenizer else str(int(t)) for t in tokens[0]],
    )
    for name, key in wanted.items():
        result.tensors[key] = cache[name][0].detach().float().cpu().numpy()
    if ActivationComponent.logits in components:
        result.tensors[(ActivationComponent.logits, LOGITS_LAYER)] = logits[0].detach().float().cpu().numpy()
    del cache
    return result


def write(path: str | Path, cap: Capture, metadata: dict | None = None) -> Path:
    """Write a capture to Parquet. `metadata` (e.g. ReproMetadata.model_dump()) is embedded."""
    comps, layers, positions, token_ids, values = [], [], [], [], []
    for (component, layer), arr in sorted(cap.tensors.items(), key=lambda kv: (kv[0][0].value, kv[0][1])):
        if arr.shape[0] != cap.n_positions:
            raise ValueError(f"{component.value}/{layer}: {arr.shape[0]} rows for {cap.n_positions} tokens")
        for pos in range(arr.shape[0]):
            comps.append(component.value)
            layers.append(layer)
            positions.append(pos)
            token_ids.append(cap.token_ids[pos])
            values.append(arr[pos].astype(np.float32))

    table = pa.table({
        "component": pa.array(comps, pa.string()).dictionary_encode(),
        "layer": pa.array(layers, pa.int16()),
        "position": pa.array(positions, pa.int32()),
        "token_id": pa.array(token_ids, pa.int32()),
        "values": pa.array(values, pa.list_(pa.float32())),
    })
    table = table.replace_schema_metadata({
        "aimd_schema_version": SCHEMA_VERSION,
        "token_strs": json.dumps(cap.token_strs),
        "metadata": json.dumps(metadata or {}, default=str),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def read(
    path: str | Path,
    component: ActivationComponent | None = None,
    layer: int | None = None,
    positions: Sequence[int] | None = None,
) -> np.ndarray:
    """Read activations as an array of shape (n_rows, dim), filtered and ordered by position.

    Only row groups matching the filter are decoded, so reading one token's activation from a
    large capture is cheap.
    """
    filters = []
    if component is not None:
        filters.append(("component", "=", component.value))
    if layer is not None:
        filters.append(("layer", "=", layer))
    if positions is not None:
        filters.append(("position", "in", list(positions)))
    table = pq.read_table(path, filters=filters or None)
    if table.num_rows and len(set(pc.list_value_length(table.column("values")).to_pylist())) > 1:
        raise ValueError("Rows have different widths (e.g. logits vs. residual); filter by component first.")
    table = table.sort_by([("layer", "ascending"), ("position", "ascending")])
    if table.num_rows == 0:
        return np.empty((0, 0), dtype=np.float32)
    return np.asarray(table.column("values").to_pylist(), dtype=np.float32)


def index(path: str | Path) -> dict:
    """Describe a stored capture without loading activation values."""
    pf = pq.ParquetFile(path)
    meta = pf.schema_arrow.metadata or {}
    cols = pq.read_table(path, columns=["component", "layer"])
    pairs = sorted({(c, l) for c, l in zip(cols.column("component").to_pylist(), cols.column("layer").to_pylist())})
    return {
        "schema_version": meta.get(b"aimd_schema_version", b"").decode(),
        "tokens": json.loads(meta.get(b"token_strs", b"[]")),
        "metadata": json.loads(meta.get(b"metadata", b"{}")),
        "components": [{"component": c, "layer": l} for c, l in pairs],
        "n_rows": pf.metadata.num_rows,
    }
