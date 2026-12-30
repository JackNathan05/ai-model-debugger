"""Registry of supported models and interpretability assets (PRD Phase 1.1, ADR-001).

The registry is the single source of truth for which model / transcoder combinations the
platform supports. Anything not in it is rejected with an understandable error rather than
attempted.
"""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, computed_field, model_validator

from aimd import families

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
CHECKS_FILE = "model_checks.json"  # beside the registry: the saved results of ``python -m aimd.check_model``
QUALITY_FILE = "feature_quality.json"  # what aimd.dictionary.quality measured (ADR-015)
OWN = "trained here"
OWN_SETS_DIR = Path(os.environ.get("AIMD_OWN_SETS", "data/feature_sets"))
MAX_KL, MAX_NEVER = 1.5, 0.30  # ADR-015 decision 3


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


class CheckStatus(str, Enum):
    """What the check of ADR-014 found for a model with one feature set."""

    checked = "checked"
    runs = "runs"  # runs correctly, but the limits for "supported" are not checked or did not hold
    not_checked = "not_checked"


class TranscoderSetSpec(BaseModel):
    id: str
    model_id: str
    hf_repo: str
    revision: str
    circuit_tracer_ref: str
    kind: str  # one of families.KINDS
    subfolder: str | None = None
    folder: str | None = None  # of a set trained here (aimd.dictionary.train); hf_repo is then OWN and revision the fingerprint of its files
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    width: int = Field(gt=0)
    stored_dtype: DType
    has_skip: bool = False
    download_gb: float = Field(ge=0)
    feature_input_hook: str
    feature_output_hook: str
    check: CheckStatus = CheckStatus.not_checked  # filled from CHECKS_FILE
    checked_on: str | None = None
    like: str | None = None  # for a set trained here: the published set it was compared with
    problems: list[str] = Field(default_factory=list)  # why a set trained here is not good enough

    @computed_field
    @property
    def reads(self) -> str | None:
        """The captured value its features read (an ActivationComponent), None when the app does not capture it."""
        return families.READS.get(self.feature_input_hook)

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
    quality: dict[str, dict] = Field(default_factory=dict)  # from QUALITY_FILE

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
        if (fam := families.family(model.architecture)) is None:
            known = ", ".join(f.name for f in families.FAMILIES.values())
            raise RegistryError(f"{model.display_name} belongs to the family {model.architecture!r}, which this app has no description of. "
                                f"Supported families: {known}.")
        if model.backend != fam.engine:
            raise RegistryError(f"{model.display_name} asks for the engine {model.backend!r}; {fam.name} models run on {fam.engine!r}.")
        if tc.model_id != model.id:
            options = ", ".join(t.id for t in self.transcoders_for(model.id)) or "none"
            raise RegistryError(
                f"Transcoder set {tc.id!r} was trained for {tc.model_id!r}, not {model.id!r}. "
                f"Compatible sets for {model.id!r}: {options}."
            )
        if tc.kind not in families.KINDS:
            raise RegistryError(f"{tc.id!r} is a feature set of the kind {tc.kind!r}. Only features that belong to one layer are supported so far.")
        return model, tc


def check_status(record: dict) -> CheckStatus:
    """The label a saved check gives. Everything but the limits for "supported" (check 4) must have passed for ``runs``."""
    passed = {k: bool(c.get("passed")) for k, c in (record.get("checks") or {}).items()}
    if not all(passed.get(k) for k in ("original", "nothing", "graph", "memory")):
        return CheckStatus.not_checked
    return CheckStatus.checked if passed.get("random") else CheckStatus.runs


def good_enough(own: dict | None, like: dict | None) -> list[str]:
    """What keeps a set trained here from being used like a published one (ADR-015 decision 3). Empty: nothing."""
    if own is None or like is None:
        return ["its quality was not compared with a published set"]
    a, b, why = own["average"], like["average"], []
    if a["kl"] > MAX_KL * b["kl"]:
        why.append(f"it copies the model {a['kl'] / b['kl']:.1f} times worse than the published set; the limit is {MAX_KL}")
    if a["never"] > MAX_NEVER:
        why.append(f"{a['never']:.0%} of its features never fire; the limit is {MAX_NEVER:.0%}")
    return why


def own_sets(folder: Path) -> list[TranscoderSetSpec]:
    """Sets trained here. A set of only some layers cannot make graphs, so it is left out."""
    out = []
    for f in sorted(folder.glob("*/seed*/set.json")) if folder.is_dir() else []:
        s = json.loads(f.read_text(encoding="utf-8"))
        if s["layers"] == list(range(s["n_layers"])):
            size = sum(x.stat().st_size for x in f.parent.glob("layer_*.safetensors")) / 1e9
            out.append(TranscoderSetSpec(
                id=f"own-{f.parent.parent.name}-{f.parent.name}", model_id=s["model_id"], hf_repo=OWN, revision=s["fingerprint"], circuit_tracer_ref=OWN, kind="per_layer",
                folder=str(f.parent), like=s["like"], n_layers=s["n_layers"], d_model=s["d_model"], width=s["width"], stored_dtype=DType.float32, download_gb=round(size, 2),
                feature_input_hook=s["feature_input_hook"], feature_output_hook=s["feature_output_hook"]))
    return out


def _saved(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH, own: Path | None = None) -> Registry:
    with open(path, encoding="utf-8") as f:
        reg = Registry.model_validate(yaml.safe_load(f))
    mine = own_sets(own or OWN_SETS_DIR)
    if mine:
        reg = Registry(models=reg.models, transcoder_sets=[*reg.transcoder_sets, *[t for t in mine if t.model_id in {m.id for m in reg.models}]])
    quality = reg.quality = _saved(Path(path).parent / QUALITY_FILE)
    records = _saved(Path(path).parent / CHECKS_FILE)
    for tc in reg.transcoder_sets:
        rec = records.get(tc.id)
        # A check of other weights says nothing about these.
        if rec and rec.get("transcoder_revision") == tc.revision and rec.get("model_revision") == reg.model(tc.model_id).revision:
            tc.check, tc.checked_on = check_status(rec), rec.get("date")
        if tc.folder:
            q = quality.get(tc.id)
            tc.problems = good_enough(q if q and q["transcoder_revision"] == tc.revision else None, quality.get(tc.like))
            if tc.problems and tc.check is CheckStatus.checked:
                tc.check = CheckStatus.runs
    return reg
