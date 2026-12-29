"""Real intervention code (aimd.worker.torch_intervene) on CPU, with a tiny random circuit-tracer
ReplacementModel (3 layers, 64 features per layer), so no checkpoint or GPU is needed."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("circuit_tracer")

from transformer_lens import HookedTransformerConfig  # noqa: E402
from circuit_tracer.replacement_model.replacement_model_transformerlens import (  # noqa: E402
    TransformerLensReplacementModel,
)
from circuit_tracer.transcoder.single_layer_transcoder import (  # noqa: E402
    SingleLayerTranscoder,
    TranscoderSet,
)

from aimd.contracts import ErrorCode, InterveneParams  # noqa: E402
from aimd.worker import JobFailure  # noqa: E402
from aimd.worker import torch_intervene as ti  # noqa: E402

N_LAYERS, D_TC, VOCAB = 3, 64, 40
TOKENS = [1, 5, 7, 9, 3, 11]


class Tok:
    eos_token_id = None
    padding_side = "right"
    all_special_ids = (TOKENS[0],)
    vocab_size = VOCAB

    def decode(self, ids):
        return "".join(f"<{i}>" for i in ([ids] if isinstance(ids, int) else ids))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = HookedTransformerConfig(n_layers=N_LAYERS, d_model=16, n_ctx=32, d_head=4, n_heads=4, d_mlp=32,
                                  d_vocab=VOCAB, act_fn="relu", normalization_type="LN", device="cpu",
                                  dtype=torch.float32)
    tcs = {}
    for layer in range(N_LAYERS):
        t = SingleLayerTranscoder(16, D_TC, torch.nn.ReLU(), layer, device=torch.device("cpu"), dtype=torch.float32)
        with torch.no_grad():
            t.W_enc.normal_(0, 0.5)
            t.W_dec.normal_(0, 0.3)
            t.b_enc.fill_(0.1)
        tcs[layer] = t
    m = TransformerLensReplacementModel.from_config(
        cfg, TranscoderSet(tcs, feature_input_hook="ln2.hook_normalized", feature_output_hook="hook_mlp_out"))
    m.tokenizer = Tok()
    return m


@pytest.fixture
def tokens():
    return torch.tensor(TOKENS)


def _n_temp_hooks(m) -> int:
    return sum(1 for h in m.hook_dict.values() for handle in h.fwd_hooks if not handle.is_permanent)


def _clean(model, tokens):
    logits, acts = model.get_activations(tokens)
    return ti.last_probs(logits), acts


def _top_feature(model, tokens, layer, pos):
    _, acts = _clean(model, tokens)
    f = int(acts[layer, pos].argmax())
    return f, float(acts[layer, pos, f])


def _params(**kw) -> InterveneParams:
    return InterveneParams(prompt="x", **kw)


def test_targets_baseline_modes_and_reference_logits(model, tokens):
    base_p, acts = _clean(model, tokens)
    f, a = _top_feature(model, tokens, 1, 2)
    other = torch.tensor([2, 4, 6, 8])
    _, src_acts = model.get_activations(other)
    sf = int(src_acts[1, 3].argmax())
    p = _params(modes=["frozen", "free"], interventions=[
        {"layer": 1, "position": 2, "feature": f, "op": "scale", "scale": 2.0},
        {"layer": 1, "position": 3, "feature": f, "op": "patch", "source": {"position": 2}},
        {"layer": 1, "position": 4, "feature": sf, "op": "patch",
         "source": {"experiment_id": "x", "position": 3, "token_ids": other.tolist()}},
    ])
    r = ti.intervene(model, tokens, p, D_TC)
    vals = [x.intervention.value for x in r.applied]
    assert vals == pytest.approx([2 * a, a, float(src_acts[1, 3, sf])], rel=1e-5)
    assert [x.original_activation for x in r.applied] == pytest.approx(
        [a, float(acts[1, 3, f]), float(acts[1, 4, sf])], rel=1e-5)
    assert r.applied[0].location == "MLP output, layer 1, token 2"

    tid = int(base_p.argmax())
    assert r.target_token.token_id == tid and r.target_token.prob == pytest.approx(float(base_p[tid]))
    ivs = [(1, 2, f, vals[0]), (1, 3, f, vals[1]), (1, 4, sf, vals[2])]
    for run, freeze in zip(r.runs, (True, False)):
        ref_logits, _ = model.feature_intervention(tokens, ivs, freeze_attention=freeze, return_activations=False)
        ref = ti.last_probs(ref_logits)
        assert run.target_prob_after == pytest.approx(float(ref[tid]), abs=1e-6)
        assert run.target_prob_before == pytest.approx(float(base_p[tid]), abs=1e-6)
        assert run.kl_divergence == pytest.approx(ti.kl(base_p, ref), abs=1e-6)
        assert [t.token_id for t in run.modified_top_k] == ref.topk(10).indices.tolist()
    assert r.freeze_attention is True and r.modified_top_k == r.runs[0].modified_top_k
    assert _n_temp_hooks(model) == 0


def test_changed_features_match_a_dense_reference(model, tokens):
    f, _ = _top_feature(model, tokens, 0, 2)
    p = _params(modes=["free"], interventions=[{"layer": 0, "position": 2, "feature": f, "op": "suppress"}])
    r = ti.intervene(model, tokens, p, D_TC)
    _, clean = model.get_activations(tokens)
    _, after = model.feature_intervention(tokens, [(0, 2, f, 0.0)], freeze_attention=False)
    diff = (after - clean).abs()
    diff[:, :2] = 0
    diff[0, 2, f] = 0
    vals, idx = diff.flatten().topk(20)
    expected = [(i // (len(TOKENS) * D_TC), (i // D_TC) % len(TOKENS), i % D_TC) for i in idx.tolist()]
    got = [(c.layer, c.position, c.feature) for c in r.runs[0].changed_features]
    assert got == expected
    c0 = r.runs[0].changed_features[0]
    assert c0.before == pytest.approx(float(clean[c0.layer, c0.position, c0.feature]), abs=1e-5)
    assert c0.after == pytest.approx(float(after[c0.layer, c0.position, c0.feature]), abs=1e-5)


def test_controls_and_target_choice(model, tokens):
    _, acts = _clean(model, tokens)
    f, a = _top_feature(model, tokens, 2, 3)
    p = _params(modes=["free"], controls=4, control_seed=1, target_token_id=7,
                interventions=[{"layer": 2, "position": 3, "feature": f, "op": "scale", "scale": 0.5}])
    r = ti.intervene(model, tokens, p, D_TC)
    assert r.target_token.token_id == 7
    window = [i for i in range(D_TC) if i != f and 0 < float(acts[2, 3, i]) and 0.5 * a <= float(acts[2, 3, i]) <= 1.5 * a]
    assert len(r.controls) == min(4, len(window))
    if len(window) < 4:
        assert r.controls_note
    for c in r.controls:
        civ = c.interventions[0]
        assert civ.feature in window and c.original_activations[0] == pytest.approx(float(acts[2, 3, civ.feature]))
        assert civ.value == pytest.approx(0.5 * c.original_activations[0])
        ref, _ = model.feature_intervention(tokens, [(2, 3, civ.feature, civ.value)], freeze_attention=False,
                                            return_activations=False)
        assert c.delta_target_prob == pytest.approx(float(ti.last_probs(ref)[7]) - r.target_token.prob, abs=1e-6)
    # Features the graph rates highest are never compared with (ADR-010 Amendment 2), and only those that could have been are listed.
    assert r.controls_left_out is None and len(window) > 2
    every = p.model_copy(update={"controls": 20})
    far = next((i for i in range(D_TC) if i not in window and i != f), None)
    avoid = {(2, 3, window[0]), (2, 3, window[1]), (2, 3, f), (1, 3, 0), *([(2, 3, far)] if far is not None else [])}
    fair = ti.intervene(model, tokens, every, D_TC, avoid)
    used = {(2, c.interventions[0].position, c.interventions[0].feature) for c in fair.controls}
    assert not used & avoid and {i for _, q, i in used if q == 3} == set(window[2:])  # then the same layer at other words
    assert [(x.layer, x.position, x.feature) for x in fair.controls_left_out] == [(2, 3, i) for i in window[:2]]
    # At the tested word only, in the layers around it, by strength (ADR-010 Amendment 4).
    near = ti.intervene(model, tokens, every.model_copy(update={"control_match": "word"}), D_TC, avoid)
    size = lambda layer, i: float(acts[layer, 3, i]) * float(model.transcoders[layer].W_dec[i].norm())  # noqa: E731
    fits = {(layer, i) for layer in range(N_LAYERS - 1) for i in range(D_TC)  # word 3 is not the last one: layer 2 cannot reach the answer
            if (layer, 3, i) not in avoid and 0.5 * size(2, f) <= size(layer, i) <= 1.5 * size(2, f) and float(acts[layer, 3, i]) > 0}
    got = [(c.interventions[0].layer, c.interventions[0].feature) for c in near.controls]
    assert set(got) <= fits and len(set(got)) == len(got) == min(20, len(fits)) > 2 and all(c.interventions[0].position == 3 for c in near.controls)
    assert near.control_match == "word" and any(c.delta_target_prob for c in near.controls)
    with pytest.raises(JobFailure) as e:
        ti.intervene(model, tokens, _params(target_token_id=VOCAB, interventions=[
            {"layer": 0, "position": 1, "feature": 0, "op": "suppress"}]), D_TC)
    assert e.value.error.code is ErrorCode.invalid_request


def test_legacy_params_and_generation(model, tokens):
    f, _ = _top_feature(model, tokens, 1, 2)
    p = _params(freeze_attention=False, generation={"max_new_tokens": 2},
                interventions=[{"layer": 1, "position": 2, "feature": f, "value": 0.0}])
    r = ti.intervene(model, tokens, p, D_TC)
    assert [run.mode for run in r.runs] == ["free"] and r.freeze_attention is False
    assert r.generated_text and r.generated_text == r.runs[0].generated_text
    assert r.applied[0].intervention.value == 0.0 and r.controls is None


def test_failed_intervention_leaves_no_hooks_and_clean_baseline(model, tokens, monkeypatch):
    base_p, _ = _clean(model, tokens)
    before_hooks = _n_temp_hooks(model)
    f, _ = _top_feature(model, tokens, 1, 2)
    calls = {"n": 0}
    real = model.transcoders._get_decoder_vectors

    def boom(layer, feats):
        calls["n"] += 1
        raise RuntimeError("simulated failure inside the intervention hook")

    monkeypatch.setattr(model.transcoders, "_get_decoder_vectors", boom)
    with pytest.raises(RuntimeError):
        ti.intervene(model, tokens, _params(modes=["free"], interventions=[
            {"layer": 1, "position": 2, "feature": f, "op": "set", "value": 50.0}]), D_TC)
    assert calls["n"] == 1
    monkeypatch.setattr(model.transcoders, "_get_decoder_vectors", real)
    assert _n_temp_hooks(model) == before_hooks == 0
    # The next job's baseline equals a clean run.
    r = ti.intervene(model, tokens, _params(modes=["free"], interventions=[
        {"layer": 2, "position": 4, "feature": 0, "op": "suppress"}]), D_TC)
    tid = int(base_p.argmax())
    assert r.target_token.prob == pytest.approx(float(base_p[tid]), abs=1e-7)
    assert [t.prob for t in r.baseline_top_k] == pytest.approx(base_p.topk(10).values.tolist(), abs=1e-7)


# --- watching and holding features (ADR-009) ---------------------------------------------------


def _edit_params(ivs, **kw):
    return InterveneParams(prompt="x", interventions=ivs, modes=["frozen", "free"], **kw)


def test_watched_features_are_read_in_every_run_and_change_nothing(model, tokens):
    f, _ = _top_feature(model, tokens, 0, 2)
    _, clean = _clean(model, tokens)
    watch = [{"layer": 2, "position": 4, "feature": int(clean[2, 4].argmax())},
             {"layer": 1, "position": 3, "feature": int(clean[1, 3].argmax())}]
    off = [{"layer": 0, "position": 2, "feature": f, "op": "suppress"}]
    r = ti.intervene(model, tokens, _edit_params(off, controls=3, watch=watch), D_TC)
    plain = ti.intervene(model, tokens, _edit_params(off, controls=3), D_TC)
    light = ti.intervene(model, tokens, _edit_params(off, controls=3, watch=watch, capture_changes=False), D_TC)
    assert [c.delta_target_prob for c in r.controls] == [c.delta_target_prob for c in plain.controls]
    assert [x.delta_target_prob for x in r.runs] == [x.delta_target_prob for x in plain.runs]
    assert r.runs[0].changed_features == plain.runs[0].changed_features and plain.runs[0].watched == []
    assert [x.watched for x in light.runs] == [x.watched for x in r.runs] and light.runs[0].changed_features == []

    def direct(ivs, freeze):
        _, acts = model.feature_intervention(tokens, ivs, freeze_attention=freeze, return_activations=True)
        return [float(acts[w["layer"], w["position"], w["feature"]]) for w in watch]

    for run, freeze in zip(r.runs, (True, False)):
        assert [x.after for x in run.watched] == pytest.approx(direct([(0, 2, f, 0.0)], freeze), abs=1e-6)
        assert [x.before for x in run.watched] == pytest.approx(
            [float(clean[w["layer"], w["position"], w["feature"]]) for w in watch], abs=1e-6)
    assert any(abs(x.after - x.before) > 1e-4 for x in r.runs[1].watched)
    for c in r.controls:
        iv = c.interventions[0]
        assert [x.after for x in c.watched] == pytest.approx(direct([(iv.layer, iv.position, iv.feature, iv.value)], False), abs=1e-6)
    assert _n_temp_hooks(model) == 0


def test_holding_a_later_feature_cancels_exactly_its_own_reaction(model, tokens):
    """'Set to its normal value' with attention free must undo the change the first edit causes in it, no more."""
    f, value = _top_feature(model, tokens, 0, 2)
    base, clean = _clean(model, tokens)
    held = [(layer, pos, int(b)) for layer in (1, 2) for pos in (2, 4, 5) for b in clean[layer, pos].topk(2).indices]
    ivs = [{"layer": 0, "position": 2, "feature": f, "op": "suppress"}] + [
        {"layer": a, "position": p, "feature": b, "op": "set", "value": float(clean[a, p, b])} for a, p, b in held]
    r = ti.intervene(model, tokens, _edit_params(ivs), D_TC)

    # The same by hand: encode each layer's input, and add (normal - current) x decoder to that layer's output.
    now = {}

    def read(x, hook, layer):
        now[layer] = model.transcoders[layer].encode(x[0])

    def write(x, hook, layer):
        t = model.transcoders[layer]
        for a, p, b in held:
            if a == layer:
                x[0, p] += (clean[a, p, b] - now[layer][p, b]) * t.W_dec[b]
        if layer == 0:
            x[0, 2] -= value * t.W_dec[f]
        return x

    hooks = [(f"blocks.{i}.ln2.hook_normalized", lambda x, hook, i=i: read(x, hook, i)) for i in range(N_LAYERS)]
    hooks += [(f"blocks.{i}.hook_mlp_out", lambda x, hook, i=i: write(x, hook, i)) for i in range(N_LAYERS)]
    with torch.no_grad(), model.hooks(hooks):
        want = ti.last_probs(model(tokens))
    free = next(x for x in r.runs if x.mode == "free")
    got = {t.token_id: t.prob for t in free.modified_top_k}
    assert all(got[i] == pytest.approx(float(want[i]), abs=1e-5) for i in got)
    alone = ti.intervene(model, tokens, _edit_params(ivs[:1]), D_TC)
    assert abs(next(x for x in alone.runs if x.mode == "free").kl_divergence - free.kl_divergence) > 1e-5
    # Holding everything at its normal value while nothing else changes does nothing.
    still = ti.intervene(model, tokens, _edit_params(ivs[1:]), D_TC)
    assert all(x.kl_divergence < 1e-6 for x in still.runs)


def test_stopping_real_work_anywhere_leaves_the_model_as_it_was(model, tokens):
    """ADR-005 Amendment 1: stop at the first, second, ... check of a graph and of an intervention, then do the same work
    again. The result must be exactly what it was before."""
    from circuit_tracer.attribution.attribute_transformerlens import attribute

    from aimd.worker import JobStopped, Progress
    from aimd.worker.runtime import stoppable

    f, _ = _top_feature(model, tokens, 1, 2)
    p = _params(modes=["frozen", "free"], interventions=[{"layer": 1, "position": 2, "feature": f, "op": "set", "value": 0.0}])

    def graph():
        g = attribute(tokens, model, max_feature_nodes=60, batch_size=4)
        return [g.adjacency_matrix, g.activation_values, g.selected_features]

    def intervene():
        r = ti.intervene(model, tokens, p, D_TC)
        for run in r.runs:
            run.seconds = 0  # the only part that differs from run to run
        return r

    for work in (graph, intervene):
        before, checks = work(), [0]

        def count():
            checks[0] += 1
            return False

        with stoppable(Progress(lambda *_: None, count)):
            work()
        total = checks[0]
        assert total > 10
        for n in {1, 2, total // 3, total // 2, total - 1, total}:
            left = [n]

            def stop():
                left[0] -= 1
                return left[0] <= 0

            with pytest.raises(JobStopped), stoppable(Progress(lambda *_: None, stop)):
                work()
            model.reset_hooks()  # what the worker does after a stop
            assert _n_temp_hooks(model) == 0
            again = work()
            if isinstance(before, list):
                assert all(torch.equal(a, b) for a, b in zip(before, again, strict=True)), (work.__name__, n)
            else:
                assert again == before, (work.__name__, n)
