"""Model families, refusals, the saved model check and what it does to verdicts (ADR-014)."""

import json
import re
import shutil
from pathlib import Path

import pytest

from aimd.api import verdicts
from aimd.families import FAMILIES, READS
from aimd.registry import DEFAULT_REGISTRY_PATH, CheckStatus, RegistryError, check_status, load_registry

ROOT = Path(__file__).parents[1]


def passed(*names):
    return {"checks": {k: {"passed": k in names} for k in ("original", "nothing", "graph", "random", "memory")}}


def test_every_model_has_a_described_family_and_a_known_input():
    reg = load_registry()
    assert {m.architecture for m in reg.models} == set(FAMILIES)
    for t in reg.transcoder_sets:
        reg.resolve(t.model_id, t.id)
        assert t.reads in READS.values()
    assert {t.reads for t in reg.transcoder_sets if t.model_id == "llama-3.2-1b"} == {"resid_mid"}


def test_unknown_family_and_kind_are_refused():
    reg = load_registry()
    m, t = reg.models[0], reg.transcoder_sets[0]
    m.architecture = "mamba"
    with pytest.raises(RegistryError, match="no description of"):
        reg.resolve(m.id, t.id)
    m.architecture, t.kind = "qwen3", "cross_layer"
    with pytest.raises(RegistryError, match="belong to one layer"):
        reg.resolve(m.id, t.id)


@pytest.mark.parametrize("names,status", [
    (("original", "nothing", "graph", "random", "memory"), "checked"), (("original", "nothing", "graph", "memory"), "runs"),
    (("original", "graph", "random", "memory"), "not_checked"), ((), "not_checked")])
def test_check_status(names, status):
    assert check_status(passed(*names)).value == status


def test_a_check_counts_only_for_the_same_weights(tmp_path):
    shutil.copy(DEFAULT_REGISTRY_PATH, tmp_path / "models.yaml")
    reg = load_registry(tmp_path / "models.yaml")
    t = reg.transcoder_sets[0]
    assert t.check is CheckStatus.not_checked
    rec = passed("original", "nothing", "graph", "random", "memory") | {
        "date": "2026-12-29", "model_revision": reg.model(t.model_id).revision, "transcoder_revision": t.revision}
    for revision, want in ((t.revision, CheckStatus.checked), ("other", CheckStatus.not_checked)):
        (tmp_path / "model_checks.json").write_text(json.dumps({t.id: rec | {"transcoder_revision": revision}}), encoding="utf-8")
        assert load_registry(tmp_path / "models.yaml").transcoder_sets[0].check is want


def test_saved_checks_were_made_with_the_pinned_libraries():
    """The check must run again whenever one of these changes (ADR-014 decision 3)."""
    path = DEFAULT_REGISTRY_PATH.parent / "model_checks.json"
    if not path.is_file():
        pytest.skip("no saved checks")
    pins = dict(re.findall(r"^([\w-]+)==(\S+)$", (ROOT / "docker/worker/requirements.txt").read_text(encoding="utf-8"), re.M))
    for set_id, rec in json.loads(path.read_text(encoding="utf-8")).items():
        v = rec["versions"]
        assert (v["torch"], v["transformers"], v["transformer_lens"], v["circuit_tracer"]) == (
            pins["torch"], pins["transformers"], pins["transformer-lens"], pins["circuit-tracer"]), set_id


@pytest.mark.parametrize("check,want", [("checked", "supported"), (None, "supported"), ("runs", "partial"), ("not_checked", "partial")])
def test_no_support_on_a_model_that_did_not_pass(check, want):
    spec = type("Spec", (), {"model_check": check})()
    v = verdicts.cap(spec, {"id": "supported", "label": "x", "conclusion": "y", "reasons": ["all held", "Warning"]})
    assert v["id"] == want and ("Warning" in v["reasons"])
    assert verdicts.cap(spec, {"id": "not_supported"}) == {"id": "not_supported"}
