"""Real intervention runs on a circuit-tracer ReplacementModel (TransformerLens backend), ADR-004.

One clean pass gives the baseline distribution and the clean transcoder activations of the
layers that matter (sparse, kept once per job). Each requested attention mode is then one intervened pass, plus optional
generation; matched controls are extra fast passes in the free mode.

Memory (6 GB RTX 2060, Qwen3 0.6B, 28 layers x 163,840 features): activations are held sparse.
Changed features are found one layer at a time, so at most two dense (n_pos, d_transcoder)
tensors exist at once. The frozen mode's own clean pass inside circuit-tracer is dense, as before.

Hooks are only ever attached with ``model.hooks(...)`` context managers, and ``intervene`` calls
``model.reset_hooks()`` (non-permanent hooks only) when it returns or fails, so a failed job
leaves nothing behind (ADR-004 "no lasting effect").
"""

from __future__ import annotations

import functools
import time
from collections.abc import Collection

import torch

from aimd.contracts import (
    ActivationChange,
    ControlRun,
    GenerationSettings,
    InterveneParams,
    InterveneResult,
    InterventionRun,
    TokenProb,
)
from aimd.worker import interventions as ivx

TOP_K = 10
CHANGE_EPS = 1e-6


def last_probs(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3:
        logits = logits[0]
    return torch.softmax(logits[-1].float(), dim=-1)


def kl(base_p: torch.Tensor, new_p: torch.Tensor) -> float:
    return max(float((base_p * (base_p.clamp_min(1e-12).log() - new_p.clamp_min(1e-12).log())).sum()), 0.0)


def top_k(model, probs: torch.Tensor, k: int = TOP_K) -> list[TokenProb]:
    p, idx = probs.float().topk(k)
    return [TokenProb(token=model.tokenizer.decode([int(i)]), token_id=int(i), prob=float(q))
            for q, i in zip(p.tolist(), idx.tolist())]


def sample(probs: torch.Tensor, g: GenerationSettings, gen: torch.Generator) -> int:
    if g.temperature <= 0:
        return int(probs.argmax())
    logits = probs.clamp_min(1e-20).log() / g.temperature
    p = torch.softmax(logits, dim=-1)
    if g.top_p < 1.0:
        sp, si = p.sort(descending=True)
        keep = sp.cumsum(-1) - sp < g.top_p
        p = torch.zeros_like(p).scatter(0, si[keep], sp[keep])
        p = p / p.sum()
    return int(torch.multinomial(p.cpu(), 1, generator=gen))


def _hook_layer(hook) -> int | None:
    """Layer of one of circuit-tracer's activation-caching hooks, else None."""
    fn = hook[1]
    if isinstance(fn, functools.partial) and getattr(fn.func, "__name__", "") == "cache_activations":
        return fn.keywords.get("layer")
    return None


def clean_activations(model, tokens: torch.Tensor, layers: set[int] | None = None):
    """One clean forward pass. Returns (logits, {layer: sparse (n_pos, d_transcoder) activations})."""
    cache, hooks = model._get_activation_caching_hooks(sparse=True)
    if layers is not None:
        hooks = [h for h in hooks if _hook_layer(h) in layers]
    with model.hooks(hooks):
        logits = model(tokens)
    return logits, {layer: t.coalesce() for layer, t in enumerate(cache) if t is not None}


class ActiveIndex:
    """{(layer, position): {feature: activation}} for active features, built per layer on demand."""

    def __init__(self, acts: dict[int, torch.Tensor]):
        self.acts = acts
        self._by_layer: dict[int, dict[int, dict[int, float]]] = {}

    def at(self, layer: int, position: int) -> dict[int, float]:
        if layer not in self._by_layer:
            per_pos: dict[int, dict[int, float]] = {}
            t = self.acts.get(layer)
            if t is not None:
                idx = t.indices().cpu().tolist()
                vals = t.values().float().cpu().tolist()
                for pos, f, v in zip(idx[0], idx[1], vals):
                    if v != 0:
                        per_pos.setdefault(pos, {})[f] = v
            self._by_layer[layer] = per_pos
        return self._by_layer[layer].get(position, {})

    def get(self, layer: int, position: int, feature: int) -> float:
        return self.at(layer, position).get(feature, 0.0)


def decoder_lengths(transcoder, features: list[int]) -> dict[int, float]:
    """The length of each feature's output direction. A lazy decoder reads only these rows from disk."""
    if not features:
        return {}
    rows = transcoder._get_decoder_vectors(torch.tensor(features))
    return dict(zip(features, rows.float().flatten(1).norm(dim=1).cpu().tolist()))


def intervened_pass(model, tokens, ivs, constrained, freeze: bool, capture: set[int]):
    """Logits of one intervened pass and, if ``capture`` names any layers, their sparse
    activations in that pass (list indexed by layer, None for skipped layers)."""
    if not capture:
        logits, _ = model.feature_intervention(tokens, ivs, constrained_layers=constrained,
                                               freeze_attention=freeze, return_activations=False)
        return logits, None
    # feature_intervention(return_activations=True) would encode every layer; the caching hooks of
    # the others are dropped (the layers being intervened on keep theirs: circuit-tracer reads
    # the current activation from them).
    keep = capture | {layer for layer, *_ in ivs}
    hooks, _, cache = model._get_feature_intervention_hooks(
        tokens, ivs, constrained_layers=constrained, freeze_attention=freeze, sparse=True,
        return_activations=True)
    hooks = [h for h in hooks if (_hook_layer(h) is None or _hook_layer(h) in keep)]
    with model.hooks(hooks):
        logits = model(tokens)
    return logits, cache


def read_watched(watch, clean: "ActiveIndex", after: list | None) -> list[ActivationChange]:
    """Each watched feature before and after an intervened pass that captured its layer."""
    dense = {w.layer: after[w.layer].to_dense() for w in watch} if after is not None else {}
    return [ActivationChange(layer=w.layer, position=w.position, feature=w.feature,
                             before=clean.get(w.layer, w.position, w.feature),
                             after=float(dense[w.layer][w.position, w.feature])) for w in watch if w.layer in dense]


def changed_features(clean: dict[int, torch.Tensor], after: list, n_layers: int, min_layer: int, min_pos: int,
                     intervened: set[tuple[int, int, int]]):
    entries = []
    for layer in range(min_layer, n_layers):
        a = after[layer] if layer < len(after) else None
        if a is None:
            continue
        a = a.to_dense().float()
        b = clean[layer].to_dense().float() if layer in clean else torch.zeros_like(a)
        diff = (a - b).abs()
        diff[:min_pos] = 0
        for (lyr, pos, f) in intervened:
            if lyr == layer:
                diff[pos, f] = 0
        k = min(ivx.MAX_CHANGED_FEATURES, diff.numel())
        vals, idx = diff.flatten().topk(k)
        d = diff.shape[1]
        for v, i in zip(vals.tolist(), idx.tolist()):
            if v <= CHANGE_EPS:
                break
            pos, f = divmod(i, d)
            entries.append((v, layer, pos, f, float(b[pos, f]), float(a[pos, f])))
        del a, b, diff
    return ivx.top_changes(entries)


def generate_with(model, tokens, ivs, constrained, freeze: bool, g: GenerationSettings,
                  first_probs: torch.Tensor) -> str:
    """Greedy/sampled loop without KV cache: the intervention stays applied at its prompt
    positions on every step, and positions always match the canonical token ids."""
    gen = torch.Generator().manual_seed(g.seed)
    seq, out_ids, probs = tokens, [], first_probs
    eos = model.tokenizer.eos_token_id
    for step in range(g.max_new_tokens):
        if step > 0:
            logits, _ = model.feature_intervention(seq, ivs, constrained_layers=constrained,
                                                   freeze_attention=freeze, return_activations=False)
            probs = last_probs(logits)
        nxt = sample(probs, g, gen)
        out_ids.append(nxt)
        if eos is not None and nxt == eos:
            break
        seq = torch.cat([seq, torch.tensor([nxt], device=seq.device)])
    return model.tokenizer.decode(out_ids)


@torch.no_grad()
def intervene(model, tokens: torch.Tensor, p: InterveneParams, width: int,
              avoid: Collection[tuple[int, int, int]] = ()) -> InterveneResult:
    try:
        return _intervene(model, tokens, p, width, avoid)
    finally:
        model.reset_hooks()  # non-permanent hooks only; normally already gone (context managers)


def _intervene(model, tokens: torch.Tensor, p: InterveneParams, width: int,
               avoid: Collection[tuple[int, int, int]]) -> InterveneResult:
    n_pos, n_layers, vocab = int(tokens.shape[0]), model.cfg.n_layers, model.cfg.d_vocab
    ivx.validate(p, n_pos, n_layers, width, vocab)
    constrained = None
    if p.constrained_layers is not None:
        a, b = p.constrained_layers
        constrained = range(a, b + 1)  # inclusive (start, end)

    # Clean activations are needed at the intervened layers (targets, controls) and, to find
    # changed features, at every later layer. Earlier layers are not encoded (with lazy
    # transcoders each layer's encoder is read from disk).
    first_layer = min(iv.layer for iv in p.interventions)
    needed = set(range(first_layer, n_layers)) if p.capture_changes else {iv.layer for iv in p.interventions}
    watched_layers = {w.layer for w in p.watch}
    reach = ivx.reaches(n_layers, n_pos, p.watch[0] if p.watch else None)
    if p.controls and p.control_match == "word":
        needed = needed | {x for iv in p.interventions for x in ivx.layers_near(iv.layer, iv.position, reach)}
    base_logits, clean = clean_activations(model, tokens, needed | watched_layers)
    base_p = last_probs(base_logits)
    del base_logits
    active = ActiveIndex(clean)

    # Patch sources on another prompt: one clean pass per source, only the layers needed.
    sources: dict[tuple[int, ...], set[int]] = {}
    for iv in p.interventions:
        if iv.op == "patch" and iv.source is not None and iv.source.token_ids is not None:
            sources.setdefault(tuple(iv.source.token_ids), set()).add(iv.layer)
    source_index: dict[tuple[int, ...], ActiveIndex] = {}
    for ids, layers in sources.items():
        src = torch.tensor(list(ids), dtype=torch.long, device=tokens.device)
        _, acts = clean_activations(model, src, layers)
        source_index[ids] = ActiveIndex(acts)

    applied = ivx.resolve(p, active.get, lambda ids, l, pos, f: source_index[tuple(ids)].get(l, pos, f))
    ivs = ivx.as_tuples(applied)
    intervened = {(l, pos, f) for l, pos, f, _ in ivs}
    min_layer = min(l for l, _, _, _ in ivs)
    min_pos = min(pos for _, pos, _, _ in ivs)

    tid = p.target_token_id if p.target_token_id is not None else int(base_p.argmax())
    before = float(base_p[tid])
    target = TokenProb(token=model.tokenizer.decode([tid]), token_id=tid, prob=before)
    baseline_top = top_k(model, base_p)

    runs: list[InterventionRun] = []
    for mr in ivx.modes_to_run(p):
        t0 = time.perf_counter()
        capture = watched_layers | (set(range(min_layer, n_layers)) if p.capture_changes else set())
        logits, after_acts = intervened_pass(model, tokens, ivs, constrained, mr.freeze_attention, capture)
        new_p = last_probs(logits)
        del logits
        changes = []
        watched = read_watched(p.watch, active, after_acts)
        if p.capture_changes:
            changes = changed_features(clean, after_acts, n_layers, min_layer, min_pos, intervened)
        del after_acts
        text = None
        if mr.generate and p.generation is not None:
            text = generate_with(model, tokens, ivs, constrained, mr.freeze_attention, p.generation, new_p)
        after = float(new_p[tid])
        runs.append(InterventionRun(
            mode=mr.mode, baseline_top_k=baseline_top, modified_top_k=top_k(model, new_p),
            kl_divergence=kl(base_p, new_p), target_prob_before=before, target_prob_after=after,
            delta_target_prob=after - before, generated_text=text, changed_features=changes,
            watched=watched,
            seconds=round(time.perf_counter() - t0, 3)))
        del new_p

    controls: list[ControlRun] | None = None
    note = quality = skipped = None
    if p.controls > 0:
        if p.control_match == "loose":
            plans, quality, note = ivx.pick_circuit_controls(applied, active.at, p.controls, p.control_seed,
                                                             positions=range(1, n_pos), layers=sorted(clean))
        elif p.control_match == "word":
            plans, skipped, note = ivx.pick_word_controls(applied, active.at, p.controls, p.control_seed,
                                                          lambda layer, fs: decoder_lengths(model.transcoders[layer], fs), reach, avoid)
            skipped = skipped if avoid else None
        else:
            plans, note = ivx.pick_controls(applied, active.at, p.controls, p.control_seed, positions=range(1, n_pos),
                                            avoid=avoid)
            skipped = ivx.left_out(applied, active.at, range(1, n_pos), avoid) if avoid else None
        controls = []
        for plan in plans:
            logits, after_acts = intervened_pass(model, tokens, plan.tuples(), constrained, False, watched_layers)
            cp = last_probs(logits)
            controls.append(ControlRun(interventions=plan.interventions,
                                       original_activations=plan.original_activations,
                                       delta_target_prob=float(cp[tid]) - before, kl_divergence=kl(base_p, cp),
                                       watched=read_watched(p.watch, active, after_acts)))

    first = runs[0]
    return InterveneResult(
        freeze_attention=first.mode == "frozen", baseline_top_k=first.baseline_top_k,
        modified_top_k=first.modified_top_k, kl_divergence=first.kl_divergence,
        generated_text=first.generated_text, interventions=list(p.interventions), generation=p.generation,
        target_token=target, runs=runs, applied=applied, controls=controls, controls_note=note,
        controls_left_out=skipped,
        control_match=p.control_match, control_quality=quality, circuit_job_id=p.circuit_job_id,
    )
