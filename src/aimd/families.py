"""What each supported model family does differently (ADR-014). No torch here: the API reads this too.

A family without an entry is refused before anything is downloaded. Adding one means: describe it here, add a model to
``config/models.yaml``, then run ``python -m aimd.check_model <transcoder set>``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    id: str
    name: str
    start_marker: bool  # whether the tokenizer puts a start-of-text token first
    lean: bool  # loaded by aimd.worker.lean_load (same weights, less main memory); otherwise by circuit-tracer
    attention: str  # in plain words
    zero_first: int = 1  # first tokens that have no features
    zero_first_chat: int = 1  # the same, for the family's chat versions
    engine: str = "transformerlens"


FAMILIES: dict[str, Family] = {f.id: f for f in (
    Family("qwen3", "Qwen 3", start_marker=False, lean=True, attention="One kind: every layer sees the whole text."),
    Family("llama", "Llama 3", start_marker=True, lean=True, attention="One kind: every layer sees the whole text."),
    Family("gemma2", "Gemma 2", start_marker=True, lean=False,
           attention="Two kinds, in turn: one sees the last 4,096 tokens, the next sees the whole text."),
    Family("gemma3", "Gemma 3", start_marker=True, lean=False, zero_first_chat=4,
           attention="Two kinds: five layers that see the last 512 tokens, then one that sees the whole text."),
)}

KINDS = ("per_layer",)  # "cross_layer" waits for Phase 3.3 (ADR-016 decision 8)

# The value a feature set's features read, as the app names it. The hook names are TransformerLens's.
READS = {"mlp.hook_in": "mlp_in", "ln2.hook_normalized": "mlp_in", "hook_resid_mid": "resid_mid"}


def family(architecture: str) -> Family | None:
    return FAMILIES.get(architecture.lower())
