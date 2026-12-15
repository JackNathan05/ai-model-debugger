"""Registry of supported models and interpretability assets (PRD Phase 1.1, ADR-001).

The registry is the single source of truth for which model / transcoder combinations the
platform supports. Anything not in it is rejected with an understandable error rather than
attempted.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


class DType(str, Enum):
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    @property
    def nbytes(self) -> int:
        return 4 if self is DType.float32 else 2


class ModelRole(str, Enum):
    development = "development"
    reference = "reference"


class ModelSpec(BaseModel):
    id: str
    display_name: str
    hf_repo: str
    revision: str
    architecture: str
    backend: str = "transformerlens"
    role: ModelRole
    gated: bool
    n_params: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    d_mlp: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    native_dtype: DType


class TranscoderSetSpec(BaseModel):
    id: str
    model_id: str
    hf_repo: str
    revision: str
    circuit_tracer_ref: str
    kind: str  # "per_layer" today; "cross_layer" later
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    width: int = Field(gt=0)
    stored_dtype: DType
    has_skip: bool = False
    download_gb: float = Field(ge=0)
    feature_input_hook: str
    feature_output_hook: str

    @property
    def params_per_matrix(self) -> int:
        """Parameters in one encoder (or one decoder) matrix across all layers."""
        return self.n_layers * self.width * self.d_model

    @property
    def small_params(self) -> int:
        """Biases, thresholds and skip connections: always held in memory."""
        per_layer = self.width + self.d_model + self.width  # b_enc, b_dec, threshold (upper bound)
        if self.has_skip:
            per_layer += self.d_model * self.d_model
        return self.n_layers * per_layer


class RegistryError(ValueError):
    """Raised for unknown or incompatible model / asset selections."""


class Registry(BaseModel):
    models: list[ModelSpec]
    transcoder_sets: list[TranscoderSetSpec]

    @model_validator(mode="after")
    def _check_consistency(self) -> "Registry":
        model_ids = [m.id for m in self.models]
        if len(set(model_ids)) != len(model_ids):
            raise ValueError("duplicate model ids in registry")
        tc_ids = [t.id for t in self.transcoder_sets]
        if len(set(tc_ids)) != len(tc_ids):
            raise ValueError("duplicate transcoder set ids in registry")
        by_id = {m.id: m for m in self.models}
        for t in self.transcoder_sets:
            m = by_id.get(t.model_id)
            if m is None:
                raise ValueError(f"transcoder set {t.id!r} references unknown model {t.model_id!r}")
            if t.n_layers != m.n_layers or t.d_model != m.d_model:
                raise ValueError(
                    f"transcoder set {t.id!r} shape (layers={t.n_layers}, d_model={t.d_model}) "
                    f"does not match model {m.id!r} (layers={m.n_layers}, d_model={m.d_model})"
                )
        return self

    def model(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        known = ", ".join(m.id for m in self.models)
        raise RegistryError(f"Model {model_id!r} is not supported. Supported models: {known}.")

    def transcoder_set(self, set_id: str) -> TranscoderSetSpec:
        for t in self.transcoder_sets:
            if t.id == set_id:
                return t
        known = ", ".join(t.id for t in self.transcoder_sets)
        raise RegistryError(f"Transcoder set {set_id!r} is not available. Available sets: {known}.")

    def transcoders_for(self, model_id: str) -> list[TranscoderSetSpec]:
        self.model(model_id)
        return [t for t in self.transcoder_sets if t.model_id == model_id]

    def resolve(self, model_id: str, set_id: str) -> tuple[ModelSpec, TranscoderSetSpec]:
        """Return a compatible (model, transcoder set) pair or raise a readable error."""
        model = self.model(model_id)
        tc = self.transcoder_set(set_id)
        if tc.model_id != model.id:
            options = ", ".join(t.id for t in self.transcoders_for(model.id)) or "none"
            raise RegistryError(
                f"Transcoder set {tc.id!r} was trained for {tc.model_id!r}, not {model.id!r}. "
                f"Compatible sets for {model.id!r}: {options}."
            )
        return model, tc


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> Registry:
    with open(path, encoding="utf-8") as f:
        return Registry.model_validate(yaml.safe_load(f))
