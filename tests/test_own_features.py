"""Features trained here (ADR-015): conversion, the list of sets, and the limits a set must meet."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from aimd import registry as rg  # noqa: E402
from aimd.dictionary.quality import alike, summary  # noqa: E402
from aimd.dictionary.train import convert, fingerprint, learning_rate, lowest_value  # noqa: E402
from aimd.worker.lean_load import LOCAL, keep_readers, load_transcoders  # noqa: E402

LAYERS, D, WIDTH = 18, 640, 48


class Coder:
    """What the training library's transcoder has."""

    def __init__(self, seed: int = 0):
        torch.manual_seed(seed)
        self.encoder, self.W_dec, self.b_dec = torch.nn.Linear(D, WIDTH), torch.nn.Parameter(torch.randn(WIDTH, D)), torch.nn.Parameter(torch.randn(D))


@pytest.fixture
def folder(tmp_path):
    from safetensors.torch import save_file

    d = tmp_path / "sets" / "try" / "seed0"
    d.mkdir(parents=True)
    for i in range(LAYERS):
        save_file({k: v.contiguous() for k, v in convert(Coder(i), (2.0, 5.0), 0.3).items()}, d / f"layer_{i}.safetensors")
    about = {"model_id": "gemma-3-270m", "like": "gemma-3-270m-scope2-16k-small", "layers": list(range(LAYERS)), "n_layers": LAYERS, "d_model": D, "width": WIDTH,
             "feature_input_hook": "mlp.hook_in", "feature_output_hook": "hook_mlp_out", "fingerprint": fingerprint(d)}
    (d / "set.json").write_text(json.dumps(about), encoding="utf-8")
    return d


def test_a_converted_set_gives_what_was_trained(folder):
    kw = {"device": torch.device("cpu"), "dtype": torch.float32}
    tcs, config = load_transcoders(LOCAL + str(folder), lazy_encoder=True, lazy_decoder=True, **kw)
    c, t = Coder(3), tcs[3]
    x = torch.randn(7, D) * 2
    acts = torch.nn.functional.linear(x / 2, c.encoder.weight, c.encoder.bias)
    acts = acts * (acts > 0.3)
    assert torch.allclose(t.encode(x), acts, atol=1e-5) and torch.allclose(t(x), (acts @ c.W_dec + c.b_dec) * 5, atol=1e-3)
    assert config["feature_output_hook"] == "hook_mlp_out"

    model = type("M", (), {"transcoders": tcs})
    before = tcs[3].W_enc
    keep_readers(model)
    assert torch.equal(tcs[3].W_enc, before) and "stored_enc" in tcs[3].__dict__


def test_the_lowest_value_keeps_the_average_number_of_active_features():
    c, xs = Coder(), [torch.randn(500, D), torch.randn(300, D)]
    low = lowest_value(c, xs, 5)
    n = sum(int(((x @ c.encoder.weight.T + c.encoder.bias) > low).sum()) for x in xs)
    assert abs(n / 800 - 5) < 0.01


def test_our_sets_are_listed_and_held_to_the_limits(folder, tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "models.yaml").write_text(rg.DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    own_id, like = "own-try-seed0", "gemma-3-270m-scope2-16k-small"
    plain = rg.load_registry(config / "models.yaml")
    revisions = {"transcoder_revision": fingerprint(folder), "model_revision": plain.model("gemma-3-270m").revision}
    (config / rg.CHECKS_FILE).write_text(json.dumps({own_id: revisions | {"checks": {k: {"passed": True} for k in ("original", "nothing", "graph", "random", "memory")}}}), encoding="utf-8")

    def mine(kl: float, never: float):
        (config / rg.QUALITY_FILE).write_text(json.dumps({own_id: revisions | {"average": {"kl": kl, "never": never}}, like: {"average": {"kl": 0.1, "never": 0.05}}}), encoding="utf-8")
        return rg.load_registry(config / "models.yaml", tmp_path / "sets").transcoder_set(own_id)

    good, far, dead = mine(0.15, 0.3), mine(0.16, 0.1), mine(0.1, 0.31)
    assert good.check is rg.CheckStatus.checked and not good.problems
    assert far.check is dead.check is rg.CheckStatus.runs and "1.6 times worse" in far.problems[0] and "31%" in dead.problems[0]
    (config / rg.QUALITY_FILE).unlink()
    assert "not compared" in rg.load_registry(config / "models.yaml", tmp_path / "sets").transcoder_set(own_id).problems[0]

    about = json.loads((folder / "set.json").read_text(encoding="utf-8"))
    (folder / "set.json").write_text(json.dumps(about | {"layers": [9]}), encoding="utf-8")
    assert not rg.own_sets(tmp_path / "sets")  # one layer cannot make graphs


def test_alike_needs_both_directions():
    enc, dec = torch.eye(6), torch.eye(6)
    best, who = alike(enc, dec, enc.flip(0) * 3, dec.flip(0) * 2)
    assert best.tolist() == [1.0] * 6 and who.tolist() == [5, 4, 3, 2, 1, 0]
    assert alike(enc, dec, enc, dec.roll(1, 0))[0].max() == 0
    assert alike(enc, dec, enc, dec, same_set=True)[0].max() == 0


def test_rate_and_summary():
    assert learning_rate(0, 0) < learning_rate(0.1, 499) == 1 and abs(learning_rate(0.8, 9999) - 1) < 1e-9 and learning_rate(1, 9999) == 0
    row = dict.fromkeys(("miss", "kl", "active", "never", "broad", "similar"), 1.0)
    assert summary([row | {"steady": None}, row | {"steady": 0.5, "kl": 3.0}])["kl"] == 2 and summary([row | {"steady": None}])["steady"] is None
