import pytest
from pydantic import TypeAdapter, ValidationError

from aimd.contracts import (
    AttributeParams,
    InterveneParams,
    JobParams,
    JobType,
    LoadConfig,
    SoftwareVersions,
    WorkerCapabilities,
)
from aimd.fitcheck import check, estimate
from aimd.registry import DType, Registry, RegistryError, load_registry


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


@pytest.fixture
def rtx2060() -> WorkerCapabilities:
    """The dev PC as measured: 6 GB card with ~0.9 GB used by the display."""
    return WorkerCapabilities(
        worker_id="local-pc",
        address="localhost:8001",
        device_name="NVIDIA GeForce RTX 2060",
        compute_capability=(7, 5),
        total_memory_gb=6.0,
        free_memory_gb=5.3,
        host_ram_gb=16.0,
        native_bf16=False,
        software=SoftwareVersions(python="3.11", torch="2.14.1+cu126"),
    )


# --- registry -------------------------------------------------------------------------


def test_registry_loads_all_models(registry):
    assert {m.id for m in registry.models} == {"qwen3-0.6b", "llama-3.2-1b", "gemma-2-2b", "gemma-3-270m", "gemma-3-1b"}
    assert registry.model("gemma-2-2b").role.value == "reference"


def test_each_model_has_a_transcoder_set(registry):
    for m in registry.models:
        assert registry.transcoders_for(m.id), m.id


def test_unknown_model_gives_readable_error(registry):
    with pytest.raises(RegistryError, match="not supported.*Supported models"):
        registry.model("gpt-5")


def test_mismatched_transcoders_rejected(registry):
    with pytest.raises(RegistryError, match="trained for 'gemma-2-2b'.*Compatible sets"):
        registry.resolve("qwen3-0.6b", "gemma-scope-plt-16k")


def test_registry_rejects_shape_mismatch(registry):
    data = registry.model_dump(mode="json")
    data["transcoder_sets"][0]["d_model"] = 999
    with pytest.raises(ValidationError, match="does not match model"):
        Registry.model_validate(data)


# --- fit-check ------------------------------------------------------------------------


def test_transcoder_size_matches_download(registry):
    """Eager encoder+decoder in the stored dtype should be close to the published download size."""
    for tc in registry.transcoder_sets:
        load = LoadConfig(model_id=tc.model_id, transcoder_set_id=tc.id, dtype=tc.stored_dtype,
                          lazy_encoder=False, lazy_decoder=False)
        gb = estimate(registry, load, JobType.generate).transcoder_resident_gb * (1024**3) / 1e9
        assert gb == pytest.approx(tc.download_gb, rel=0.05), tc.id


def test_qwen_eager_fp32_does_not_fit_but_lazy_does(registry, rtx2060):
    load = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", dtype=DType.float32)
    r = check(registry, load, rtx2060)
    assert not r.fits
    assert r.breakdown.transcoder_resident_gb > 15  # 163,840-wide encoders x 28 layers
    assert any("lazy_encoder" in s for s in r.suggestions)

    lazy = load.model_copy(update={"dtype": DType.float16, "lazy_encoder": True})
    assert check(registry, lazy, rtx2060).fits


def test_gemma_reference_needs_a_bigger_worker(registry, rtx2060):
    load = LoadConfig(model_id="gemma-2-2b", transcoder_set_id="gemma-scope-plt-16k",
                      dtype=DType.float16, lazy_encoder=True, lazy_decoder=True)
    r = check(registry, load, rtx2060)
    assert not r.fits
    assert any("worker with at least" in s for s in r.suggestions)
    assert any("gated" in w for w in r.warnings)


def test_bf16_on_turing_warns(registry, rtx2060):
    load = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0",
                      dtype=DType.bfloat16, lazy_encoder=True)
    assert any("no native bfloat16" in w for w in check(registry, load, rtx2060).warnings)


# --- contracts ------------------------------------------------------------------------


def test_job_params_discriminated_by_kind():
    adapter = TypeAdapter(JobParams)
    p = adapter.validate_python({"kind": "attribute", "prompt": "Fact: the capital of the state containing Dallas is"})
    assert isinstance(p, AttributeParams)
    p = adapter.validate_python({"kind": "intervene", "prompt": "x",
                                 "interventions": [{"layer": 3, "position": 5, "feature": 42, "value": 0.0}]})
    assert isinstance(p, InterveneParams)


def test_intervention_requires_at_least_one_change():
    with pytest.raises(ValidationError):
        InterveneParams(prompt="x", interventions=[])


def test_worker_pins_registry_revisions():
    """The real runtime must load the exact registry commits, not `main` (PRD 10.4)."""
    import pytest
    pytest.importorskip("torch")
    from aimd.worker.runtime import pinned_model_kwargs, pinned_transcoder_ref

    reg = load_registry()
    for tc in reg.transcoder_sets:
        ref = pinned_transcoder_ref(tc)
        assert ref == "/".join(filter(None, (tc.hf_repo, tc.subfolder))) + f"@{tc.revision}"
        from circuit_tracer.utils.hf_utils import HfUri
        uri = HfUri.from_str(ref)
        assert (uri.repo_id, uri.file_path, uri.revision) == (tc.hf_repo, tc.subfolder, tc.revision)
    for m in reg.models:
        assert pinned_model_kwargs(m) == {"revision": m.revision}
        assert len(m.revision) == 40  # a full commit hash, never a branch name


def test_memory_held_by_a_loaded_model_counts_as_available(registry, rtx2060):
    """After a job the worker keeps the model on the GPU, so little memory looks free."""
    fp32 = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", dtype=DType.float32,
                      lazy_encoder=True, lazy_decoder=True)
    fp16 = fp32.model_copy(update={"dtype": DType.float16})
    busy = rtx2060.model_copy(update={"free_memory_gb": 1.36, "loaded_config": fp32, "loaded_memory_gb": 3.2,
                                      "reusable_memory_gb": 0.4})
    # Same setup: reused, only the attribution working memory is needed.
    same = check(registry, fp32, busy)
    assert same.fits
    assert same.estimated_gb == estimate(registry, fp32, JobType.attribute).workspace_gb
    assert same.available_gb == round((1.36 + 0.4) * 0.9, 3)
    assert any("already loaded" in w for w in same.warnings)
    # Different setup: the loaded one is freed first, so its memory counts as available.
    other = check(registry, fp16, busy)
    assert other.available_gb == round((1.36 + 3.2) * 0.9, 3)
    assert other.fits
