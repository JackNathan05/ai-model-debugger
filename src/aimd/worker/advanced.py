"""Stronger tests of a circuit, on the real model (ADR-016): is it enough on its own, do two groups of features work together, which heads carry a connection.

Everything is a forward pass with hooks that are gone afterwards, as in ``torch_intervene``. The model is never changed.

"Alone" switches off every active feature except the circuit's, at every word that has features. The part of each MLP that the features miss, and the
model's own skip path, stay on. The circuit's features react: they fire as strongly as their input now makes them.
"""

from __future__ import annotations

import functools
import random
from typing import Iterable, Sequence

import torch

from aimd.contracts import (
    AloneParams,
    AloneResult,
    AloneRun,
    AppliedIntervention,
    ElsewhereParams,
    ElsewhereResult,
    ErrorCode,
    FeatureIntervention,
    FeatureSite,
    HeadHold,
    HeadShare,
    HeadsParams,
    HeadsResult,
    InteractParams,
    InteractResult,
    InteractRun,
    InterveneParams,
    PromptTest,
    SwapGroupResult,
    SwapProb,
    SwapsParams,
    SwapsResult,
    TokenProb,
    WordEffect,
    WordsParams,
    WordsResult,
)
from aimd.worker import JobFailure
from aimd.worker import interventions as ivx
from aimd.worker.odds import extra, share_kept, words_of
from aimd.worker.torch_intervene import ActiveIndex, clean_activations, intervene, last_probs

Site = tuple[int, int, int]


def sites(features: Iterable[FeatureSite]) -> list[Site]:
    return [(f.layer, f.position, f.feature) for f in features]


def check_sites(wanted: Sequence[Site], n_pos: int, n_layers: int, width: int) -> None:
    for layer, pos, f in wanted:
        if not (0 <= layer < n_layers and 0 <= pos < n_pos and 0 <= f < width):
            raise JobFailure(ErrorCode.invalid_request, f"Feature {ivx.feature_name(layer, f)} at token {pos} is out of range for this prompt and model.")


def target_of(model, probs: torch.Tensor, token_id: int | None) -> TokenProb:
    tid = int(probs.argmax()) if token_id is None else token_id
    if not 0 <= tid < probs.shape[-1]:
        raise JobFailure(ErrorCode.invalid_request, f"Output token id {tid} is outside this model's vocabulary.")
    return TokenProb(token=model.tokenizer.decode([tid]), token_id=tid, prob=float(probs[tid]))


# -- alone ------------------------------------------------------------------------------------------------------------------------------------------------


class Directions:
    """Output directions of features, read once where possible: with the weights on disk, reading them again for every pass is what takes the time.
    Which features fire changes from pass to pass, so without a limit this would grow to many GB. When ``room`` (bytes) is used up, new ones are not kept."""

    def __init__(self, model, room: int | None = None):
        self.model, self.known = model, {}
        if room is None:
            room = 1024**3
            if torch.cuda.is_available():
                free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                room = min(4 * room, int(0.3 * free))
        self.room = room

    def __call__(self, layer: int, wanted: torch.Tensor) -> torch.Tensor:
        """``wanted``: feature numbers, sorted and without repeats."""
        ids, rows = self.known.get(layer, (wanted[:0], None))
        new = wanted[~torch.isin(wanted, ids)]
        if len(new):
            more = self.model.transcoders._get_decoder_vectors(layer, new)
            if rows is not None:
                have = torch.isin(ids, wanted)  # only what is needed now is put together, so that a large store is not copied for nothing
                more = torch.cat([rows[have], more])
                new = torch.cat([ids[have], new])
            order = new.argsort()
            out = more[order]
            size = out.element_size() * out.shape[1]
            fresh = len(wanted) - (0 if rows is None else int(have.sum()))
            if fresh * size <= self.room:
                self.room -= fresh * size
                if rows is not None:
                    ids, rows = torch.cat([ids[~have], new]), torch.cat([rows[~have], more])
                    order = ids.argsort()
                    self.known[layer] = ids[order], rows[order]
                else:
                    self.known[layer] = new[order], out
            return out
        return rows[torch.searchsorted(ids, wanted)]


def alone_pass(model, tokens: torch.Tensor, keep: Iterable[Site], freeze_attention: bool = False, directions: Directions | None = None) -> torch.Tensor:
    """Next-word probabilities with every active feature switched off, except ``keep``."""
    kept: dict[int, tuple[list[int], list[int]]] = {}
    for layer, pos, f in keep:
        p, q = kept.setdefault(layer, ([], []))
        p.append(pos)
        q.append(f)
    current: dict[int, torch.Tensor] = {}
    directions = directions or Directions(model)

    def read(acts, hook, layer):  # noqa: ARG001
        current[layer] = acts.detach()

    def cut(out, hook, layer):  # noqa: ARG001
        a = model.transcoders.encode_layer(current.pop(layer), layer, apply_activation_function=True).squeeze(0)
        a[model.zero_positions] = 0
        if layer in kept:
            a[kept[layer][0], kept[layer][1]] = 0
        pos, f = a.nonzero(as_tuple=True)
        if not len(f):
            return out
        used, back = f.unique(return_inverse=True)  # each output direction is read once, also from disk
        rows = directions(layer, used).to(out.dtype)
        gone = torch.zeros_like(out.reshape(-1, out.shape[-1]))
        for i in range(0, len(f), 8192):
            part = slice(i, i + 8192)
            gone.index_add_(0, pos[part], rows[back[part]] * a[pos[part], f[part]].to(out.dtype)[:, None])
        return out - gone.reshape(out.shape)

    hooks = []
    if freeze_attention:
        patterns: dict[str, torch.Tensor] = {}
        names = [f"blocks.{i}.attn.hook_pattern" for i in range(model.cfg.n_layers)]
        with model.hooks([(n, lambda x, hook: patterns.__setitem__(hook.name, x.detach())) for n in names]):
            model(tokens)
        hooks += [(n, lambda x, hook: patterns[hook.name]) for n in names]
    for i in range(model.cfg.n_layers):
        hooks.append((f"blocks.{i}.{model.feature_input_hook}", functools.partial(read, layer=i)))
        hooks.append((f"blocks.{i}.{model.feature_output_hook}", functools.partial(cut, layer=i)))
    with model.hooks(hooks):
        return last_probs(model(tokens))


@torch.no_grad()
def alone(model, tokens: torch.Tensor, p: AloneParams, width: int, progress=lambda *_: None) -> AloneResult:
    keep = sites(p.features)
    check_sites(keep, int(tokens.shape[0]), model.cfg.n_layers, width)
    logits, clean = clean_activations(model, tokens)
    base = last_probs(logits)
    del logits
    active = ActiveIndex(clean)
    target = target_of(model, base, p.target_token_id)
    applied = [AppliedIntervention(intervention=FeatureIntervention(layer=a, position=b, feature=c, op="suppress"), original_activation=active.get(a, b, c),
                                   location=ivx.location(a, b)) for a, b, c in keep]
    plans, quality, note = ivx.pick_circuit_controls(
        applied, active.at, p.controls, p.control_seed, positions=range(model.zero_positions.stop, int(tokens.shape[0])), layers=sorted(clean))
    n_active = sum(int(t.values().ne(0).sum()) for t in clean.values())
    runs, directions = [], Directions(model)
    for mode in p.modes:
        fixed = mode == "frozen"

        def prob(which) -> float:
            return float(alone_pass(model, tokens, which, fixed, directions)[target.token_id])

        empty, now = prob([]), prob(keep)
        others = []
        for i, plan in enumerate(plans if not fixed else []):  # the comparisons run with attention free, as in every other test
            progress(0.2 + 0.75 * i / len(plans), f"comparison {i + 1} of {len(plans)}")
            others.append(prob([(iv.layer, iv.position, iv.feature) for iv in plan.interventions]))
        runs.append(AloneRun(mode=mode, prob_full=target.prob, prob_empty=empty, prob_alone=now, share=share_kept(target.prob, empty, now),
                             control_probs=others, control_shares=[share_kept(target.prob, empty, q) for q in others]))
    return AloneResult(target=target, features=list(p.features), n_active=n_active, runs=runs, controls_note=note, control_quality=quality,
                       circuit_job_id=p.circuit_job_id)


def one_prompt(model, tokens: torch.Tensor, prompt: str, where: list[Site], token_id: int | None, p: ElsewhereParams, width: int) -> PromptTest:
    off = [FeatureIntervention(layer=a, position=b, feature=c, op="suppress") for a, b, c in where]
    r = intervene(model, tokens, InterveneParams(prompt=prompt, interventions=off, modes=["frozen", "free"], controls=p.controls, control_seed=p.control_seed,
                                                 control_match="loose", target_token_id=token_id, capture_changes=False), width)
    half = intervene(model, tokens, InterveneParams(prompt=prompt, interventions=[i.model_copy(update={"op": "scale", "scale": 0.5}) for i in off], modes=["free"],
                                                    target_token_id=r.target_token.token_id, capture_changes=False), width)
    return PromptTest(prompt=prompt, target=r.target_token, n_features=len(where), moved={x.mode: x.delta_target_prob for x in r.runs},
                      half=half.runs[0].delta_target_prob, random_moved=[c.delta_target_prob for c in r.controls or []],
                      alone=alone(model, tokens, AloneParams(prompt=prompt, features=[FeatureSite(layer=a, position=b, feature=c) for a, b, c in where],
                                                             target_token_id=r.target_token.token_id, controls=p.controls, control_seed=p.control_seed), width))


@torch.no_grad()
def elsewhere(model, tokens: torch.Tensor, p: ElsewhereParams, width: int, progress=lambda *_: None) -> ElsewhereResult:
    where = sites(p.features)
    check_sites(where, int(tokens.shape[0]), model.cfg.n_layers, width)
    rows = [one_prompt(model, tokens, p.prompt, where, p.target_token_id, p, width)]
    kinds = {(a, c) for a, _, c in where}
    for i, prompt in enumerate(p.others):
        progress(0.15 + 0.8 * (i + 1) / (len(p.others) + 1), f"prompt {i + 2} of {len(p.others) + 1}")
        there = model.ensure_tokenized(prompt)
        logits, clean = clean_activations(model, there, {a for a, _ in kinds})
        probs = last_probs(logits)
        del logits
        active = ActiveIndex(clean)
        found = sorted(((v, (a, pos, c)) for a, c in kinds for pos in range(model.zero_positions.stop, int(there.shape[0])) if (v := active.get(a, pos, c)) > 0), reverse=True)
        rows.append(one_prompt(model, there, prompt, [s for _, s in found[:64]], None, p, width) if found else
                    PromptTest(prompt=prompt, target=target_of(model, probs, None), n_features=0))
    return ElsewhereResult(target=rows[0].target, features=list(p.features), prompts=rows, circuit_job_id=p.circuit_job_id)


# -- together ---------------------------------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def interact(model, tokens: torch.Tensor, p: InteractParams, width: int, progress=lambda *_: None) -> InteractResult:
    a, b = sites(p.a), sites(p.b)
    n_pos = int(tokens.shape[0])
    check_sites([*a, *b], n_pos, model.cfg.n_layers, width)
    if set(a) & set(b):
        raise JobFailure(ErrorCode.invalid_request, "The two groups share a feature. Each feature can be in only one.")
    logits, clean = clean_activations(model, tokens)
    base = last_probs(logits)
    del logits
    active = ActiveIndex(clean)
    target = target_of(model, base, p.target_token_id)
    off = [s for s in (*a, *b) if active.get(*s) <= 0]
    if off:
        raise JobFailure(ErrorCode.invalid_request, f"{ivx.feature_name(off[0][0], off[0][2])} is not active at token {off[0][1]}, so switching it off changes nothing.")

    def prob(group: Sequence[Site], frozen: bool) -> float:
        out, _ = model.feature_intervention(tokens, [(*s, 0.0) for s in group], freeze_attention=frozen, return_activations=False)
        return float(last_probs(out)[target.token_id])

    def run(x: Sequence[Site], y: Sequence[Site], mode: str) -> InteractRun:
        pa, pb, both = prob(x, mode == "frozen"), prob(y, mode == "frozen"), prob([*x, *y], mode == "frozen")
        lo, points = extra(target.prob, pa, pb, both)
        return InteractRun(mode=mode, prob_before=target.prob, prob_a=pa, prob_b=pb, prob_both=both, extra_log_odds=lo, extra_points=points)

    runs = [run(a, b, m) for m in p.modes]
    applied = [AppliedIntervention(intervention=FeatureIntervention(layer=x, position=y, feature=z, op="suppress"), original_activation=active.get(x, y, z),
                                   location=ivx.location(x, y)) for x, y, z in (*a, *b)]
    plans, quality, note = ivx.pick_circuit_controls(applied, active.at, p.controls, p.control_seed,
                                                     positions=range(model.zero_positions.stop, n_pos), layers=sorted(clean))
    controls = []
    for i, plan in enumerate(plans):
        progress(0.2 + 0.75 * i / len(plans), f"comparison {i + 1} of {len(plans)}")
        group = [(iv.layer, iv.position, iv.feature) for iv in plan.interventions]
        controls.append(run(group[:len(a)], group[len(a):], "free"))
    return InteractResult(target=target, a=list(p.a), b=list(p.b), runs=runs, controls=controls, controls_note=note, control_quality=quality)


# -- heads ------------------------------------------------------------------------------------------------------------------------------------------------


def head_shares(model, tokens: torch.Tensor, source: Site, activation: float, token_id: int) -> tuple[list[HeadShare], float, float]:
    """The graph's connection from a feature to the answer, split by the first head it goes through.

    With attention, layer norms and later MLPs held fixed the model is linear, so the parts add up to the whole: one part goes on at the feature's own
    word without any head (possible only at the last word), the others each start through one head. Returns (heads, straight, total).
    """
    layer, pos, f = source
    grads: dict[str, torch.Tensor] = {}
    kept: dict[str, torch.Tensor] = {}
    later = range(layer + 1, model.cfg.n_layers)
    out_name = f"blocks.{layer}.{model.feature_output_hook}"

    def keep_grad(x, hook):
        x.register_hook(lambda g: grads.__setitem__(hook.name, g.detach()))
        kept[hook.name] = x.detach()
        return x

    def keep(x, hook):
        kept[hook.name] = x.detach()

    fwd = [(out_name, keep_grad)]
    for i in later:
        fwd += [(f"blocks.{i}.attn.hook_z", keep_grad), (f"blocks.{i}.attn.hook_pattern", keep), (f"blocks.{i}.ln1.hook_scale", keep)]
    with torch.enable_grad(), model.zero_softcap(), model.hooks(fwd):
        logits = model(tokens)
        last = logits.reshape(-1, logits.shape[-1])[-1]
        (last[token_id] - last.mean()).backward()
    direction = model.transcoders._get_decoder_vectors(layer, torch.tensor([f], device=tokens.device))[0].to(model.cfg.dtype) * activation
    total = float(grads[out_name].reshape(-1, model.cfg.d_model)[pos] @ direction)
    heads = []
    for i in later:
        name = f"blocks.{i}.attn.hook_z"
        scale = kept[f"blocks.{i}.ln1.hook_scale"].reshape(int(tokens.shape[0]), -1)[pos]
        centred = (model.cfg.normalization_type or "").startswith("LN")  # the older norm also takes away the mean
        moved = (direction - direction.mean() if centred else direction) / scale
        if hasattr(model.blocks[i].ln1, "w"):
            moved = moved * model.blocks[i].ln1.w
        v = torch.einsum("d,hdk->hk", moved, model.blocks[i].attn.W_V)  # what each head would copy
        pattern = kept[f"blocks.{i}.attn.hook_pattern"].reshape(model.cfg.n_heads, int(tokens.shape[0]), -1)[:, :, pos]  # (head, to)
        g = grads[name].reshape(int(tokens.shape[0]), model.cfg.n_heads, -1)
        through = torch.einsum("hq,hk,qhk->hq", pattern, v, g)
        for h, x in enumerate(through.sum(1).tolist()):
            to = int(through[h].abs().argmax())
            heads.append(HeadShare(layer=i, head=h, amount=x, to_position=to, attention=float(pattern[h, to])))
    return heads, total - sum(h.amount for h in heads), total


def held_pass(model, tokens: torch.Tensor, source: Site, held: tuple[int, int] | None, what: str, normal: dict[str, torch.Tensor]) -> torch.Tensor:
    """The feature off, attention free, and one head held at its normal attention or its normal output."""
    hooks, _, _ = model._get_feature_intervention_hooks(tokens, [(*source, 0.0)], freeze_attention=False, return_activations=False)
    if held:
        i, h = held
        name = f"blocks.{i}.attn.hook_{'pattern' if what == 'attention' else 'z'}"

        def hold(x, hook):  # noqa: ARG001
            x = x.clone()
            if what == "attention":
                x[..., h, :, :] = normal[name][..., h, :, :]
            else:
                x[..., h, :] = normal[name][..., h, :]
            return x

        hooks.append((name, hold))
    with torch.no_grad(), model.hooks(hooks):
        return last_probs(model(tokens))


def heads(model, tokens: torch.Tensor, p: HeadsParams, width: int, progress=lambda *_: None) -> HeadsResult:
    source = (p.feature.layer, p.feature.position, p.feature.feature)
    check_sites([source], int(tokens.shape[0]), model.cfg.n_layers, width)
    with torch.no_grad():
        logits, clean = clean_activations(model, tokens, {source[0]})
        base = last_probs(logits)
        del logits
    activation = ActiveIndex(clean).get(*source)
    if activation <= 0:
        raise JobFailure(ErrorCode.invalid_request, "This feature is not active at that word, so there is no connection to split.")
    target = target_of(model, base, p.target_token_id)
    shares, straight, total = head_shares(model, tokens, source, activation, target.token_id)
    shares.sort(key=lambda h: -abs(h.amount))
    normal: dict[str, torch.Tensor] = {}
    names = [f"blocks.{i}.attn.hook_{x}" for i in range(source[0] + 1, model.cfg.n_layers) for x in ("pattern", "z")]
    with torch.no_grad(), model.hooks([(n, lambda x, hook: normal.__setitem__(hook.name, x.detach().clone())) for n in names]):
        model(tokens)

    def moved(held, what) -> float:
        return float(held_pass(model, tokens, source, held, what, normal)[target.token_id]) - target.prob

    free = moved(None, "")
    top = shares[:p.top]
    rest = random.Random(p.control_seed).sample(shares[p.top:], min(p.controls, max(len(shares) - p.top, 0)))
    holds = []
    for i, h in enumerate([*top, *rest]):
        progress(0.2 + 0.75 * i / max(len(top) + len(rest), 1), f"head {i + 1} of {len(top) + len(rest)}")
        at = (h.layer, h.head)
        holds.append(HeadHold(layer=h.layer, head=h.head, random=i >= len(top), moved_attention_held=moved(at, "attention"), moved_output_held=moved(at, "output")))
    return HeadsResult(target=target, feature=p.feature, activation=activation, total=total, straight=straight, heads=shares[:max(p.top, 20)],
                       n_heads=len(shares), rest=sum(h.amount for h in shares[max(p.top, 20):]), moved=free, holds=holds)


# -- words ------------------------------------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def words(model, tokens: torch.Tensor, p: WordsParams, width: int, graph, pieces: list[str], progress=lambda *_: None) -> WordsResult:
    """``graph``: the prompt's CircuitGraph. A word at which the graph has no feature is listed with an effect of nothing."""
    from aimd.worker.circuits import influence, traceable

    target = target_of(model, last_probs(model(tokens)), p.target_token_id)
    score = (influence(graph, graph.output(target.token_id)) * traceable(graph))[:graph.nf]
    best: dict[int, list[Site]] = {}
    for i in score.argsort()[::-1]:
        layer, pos, f = (int(x) for x in graph.features[i])
        if score[i] > 0 and len(best.setdefault(pos, [])) < p.per_piece:
            best[pos].append((layer, pos, f))
    rows, found = [], words_of(pieces, 1)  # the first piece is the start marker
    for n, (text, at) in enumerate(found):
        progress(0.2 + 0.75 * n / len(found), f"word {n + 1} of {len(found)}")
        where = [s for i in at for s in best.get(i, [])]
        moved = {"frozen": 0.0, "free": 0.0}
        if where:
            off = [FeatureIntervention(layer=a, position=b, feature=c, op="suppress") for a, b, c in where]
            r = intervene(model, tokens, InterveneParams(prompt=p.prompt, interventions=off, modes=["frozen", "free"], target_token_id=target.token_id, capture_changes=False), width)
            moved = {x.mode: x.delta_target_prob for x in r.runs}
        rows.append(WordEffect(text=text, positions=at, n_features=len(where), moved=moved,
                               features=[FeatureSite(layer=a, position=b, feature=c) for a, b, c in where]))
    return WordsResult(target=target, words=rows, per_piece=p.per_piece, graph_job_id=p.graph_job_id)


@torch.no_grad()
def swaps(model, p: SwapsParams, progress=lambda *_: None) -> SwapsResult:
    """The chance of one next word after each text. Each text gets a pass of its own: padding would change the numbers a little."""
    out, n = [], sum(1 + len(g.others) for g in p.groups)
    for g in p.groups:
        rows = []
        target = None
        for text in [g.prompt, *g.others]:
            probs = last_probs(model(model.ensure_tokenized(text)))
            target = target or target_of(model, probs, p.target_token_id)
            rows.append(SwapProb(prompt=text, prob=float(probs[target.token_id])))
            progress(0.1 + 0.85 * (sum(1 + len(x.others) for x in out) + len(rows)) / n, "reading the texts")
        out.append(SwapGroupResult(prompt=g.prompt, target=target, prob=rows[0].prob, others=rows[1:]))
    return SwapsResult(groups=out)
