"""Intervention logic shared by the real and the fake runtime (ADR-004). No torch here.

The runtimes supply the numbers (clean activations, forward passes); this module decides what
to run: validation, the target value of each operation, which attention modes to run, and the
matched control features.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Collection, Iterable, Sequence

from aimd.contracts import (
    ActivationChange,
    AppliedIntervention,
    ControlQuality,
    ErrorCode,
    FeatureIntervention,
    FeatureSite,
    InterveneParams,
    InterventionMode,
)
from aimd.worker import JobFailure

MAX_CHANGED_FEATURES = 20
CONTROL_WINDOW = 0.5  # controls have a clean activation (or strength) within ±50% of the target's
CONTROL_LAYERS = 2  # controls at the tested word come from at most this many layers up or down (ADR-010 Amendment 4, provisional)
NEAREST = 8  # loose controls pick at random among this many of the closest activations

# (layer, position, feature) -> clean activation on this prompt
CleanFn = Callable[[int, int, int], float]
# (source token ids, layer, position, feature) -> clean activation on the source prompt
SourceFn = Callable[[list[int], int, int, int], float]
# (layer, position) -> {feature: clean activation} for every active feature there
ActiveFn = Callable[[int, int], dict[int, float]]
# (layer, features) -> the length of each one's decoder vector. Activation x length = strength: how much switching it off changes the model's state
LengthFn = Callable[[int, list[int]], dict[int, float]]
# (layer, position) -> whether a change there can reach what is measured
ReachFn = Callable[[int, int], bool]


def location(layer: int, position: int) -> str:
    return f"MLP output, layer {layer}, token {position}"


def feature_name(layer: int, feature: int) -> str:
    return f"L{layer}:{feature}"


def validate(p: InterveneParams, n_pos: int, n_layers: int, width: int, vocab_size: int) -> None:
    """Fail with invalid_request, in plain words, before any GPU work."""
    for iv in p.interventions:
        if iv.layer >= n_layers or iv.position >= n_pos or iv.feature >= width:
            raise JobFailure(ErrorCode.invalid_request,
                             f"Intervention {iv.model_dump(exclude_none=True)} is out of range for {n_pos} tokens, "
                             f"{n_layers} layers, {width} features.")
        if iv.op == "patch" and iv.source is not None:
            src = iv.source
            if src.token_ids is not None:
                if not src.token_ids:
                    raise JobFailure(ErrorCode.invalid_request, "The patch source prompt has no tokens.")
                bad = [t for t in src.token_ids if not 0 <= t < vocab_size]
                if bad:
                    raise JobFailure(ErrorCode.invalid_request,
                                     f"The patch source's token ids are outside this model's vocabulary: {bad[:5]}")
                n_src = len(src.token_ids)
                where = "the source prompt"
            else:
                n_src = n_pos
                where = "this prompt"
            if src.position >= n_src:
                raise JobFailure(
                    ErrorCode.invalid_request,
                    f"The patch for {feature_name(iv.layer, iv.feature)} copies from token {src.position}, but "
                    f"{where} has only {n_src} tokens (0 to {n_src - 1}).",
                    "Pick a source token inside the source prompt.",
                )
    changed = {(iv.layer, iv.position, iv.feature) for iv in p.interventions}
    for w in p.watch:
        if w.layer >= n_layers or w.position >= n_pos or w.feature >= width:
            raise JobFailure(ErrorCode.invalid_request,
                             f"The watched feature {feature_name(w.layer, w.feature)} at token {w.position} is out of "
                             f"range for {n_pos} tokens, {n_layers} layers, {width} features.")
        if (w.layer, w.position, w.feature) in changed:
            raise JobFailure(ErrorCode.invalid_request,
                             f"{feature_name(w.layer, w.feature)} cannot be watched: this test sets its value.")
    if p.target_token_id is not None and not 0 <= p.target_token_id < vocab_size:
        raise JobFailure(ErrorCode.invalid_request,
                         f"The measured token id {p.target_token_id} is outside this model's vocabulary "
                         f"(0 to {vocab_size - 1}).")


def resolve(p: InterveneParams, clean: CleanFn, source: SourceFn) -> list[AppliedIntervention]:
    """The absolute target of every intervention (ADR-004 decision 2), with its clean activation."""
    applied = []
    for iv in p.interventions:
        original = float(clean(iv.layer, iv.position, iv.feature))
        if iv.op == "suppress":
            target = 0.0
        elif iv.op == "scale":
            target = float(iv.scale or 0.0) * original
        elif iv.op == "patch":
            src = iv.source
            assert src is not None  # FeatureIntervention's validator
            if src.token_ids is not None:
                target = float(source(list(src.token_ids), iv.layer, src.position, iv.feature))
            else:
                target = float(clean(iv.layer, src.position, iv.feature))
        else:  # "set" and legacy interventions (op None): value is the target
            target = float(iv.value)
        applied.append(AppliedIntervention(
            intervention=iv.model_copy(update={"value": target}),
            original_activation=original,
            location=location(iv.layer, iv.position),
        ))
    return applied


def as_tuples(applied: Iterable[AppliedIntervention]) -> list[tuple[int, int, int, float]]:
    """(layer, position, feature, value) for circuit-tracer."""
    return [(a.intervention.layer, a.intervention.position, a.intervention.feature, a.intervention.value)
            for a in applied]


@dataclass(frozen=True)
class ModeRun:
    mode: InterventionMode
    freeze_attention: bool
    generate: bool


def modes_to_run(p: InterveneParams) -> list[ModeRun]:
    """None = legacy: one run with freeze_attention (and generation if asked). Else each mode once."""
    if p.modes is None:
        return [ModeRun("frozen" if p.freeze_attention else "free", p.freeze_attention, p.generation is not None)]
    out: list[ModeRun] = []
    for m in dict.fromkeys(p.modes):
        out.append(ModeRun(m, m == "frozen", p.generation is not None and m in p.generation_modes))
    return out


@dataclass
class ControlPlan:
    interventions: list[FeatureIntervention]
    original_activations: list[float]

    def tuples(self) -> list[tuple[int, int, int, float]]:
        return [(iv.layer, iv.position, iv.feature, iv.value) for iv in self.interventions]


def pick_controls(applied: Sequence[AppliedIntervention], active: ActiveFn, n: int,
                  seed: int, positions: Sequence[int] | None = None,
                  avoid: Collection[tuple[int, int, int]] = ()) -> tuple[list[ControlPlan], str | None]:
    """Matched random controls (ADR-004 decision 7, Amendment 1). Only for tests locked before ADR-010 Amendment 4, and for repeating them.

    Each replicate replaces every intervened feature with a different feature at the same layer
    whose clean activation is within ±50% of the target's, and applies the same relative change
    (value × target/original) at that feature's own token. Candidates at the same token come
    first; when there are too few (these transcoders have ~10 active features per layer and
    token), candidates at the other prompt tokens in ``positions`` are added: features that were not
    compared yet first, then the same ones again at other tokens (ADR-010 Amendment 3). A control feature
    is used at most once per (layer, token) across all replicates, so replicates are distinct.
    Features in ``avoid`` are never used (ADR-010 Amendment 2: the ones the graph rates highest).
    Returns the plans and, if fewer than ``n`` could be matched, a plain explanation.
    """
    if n <= 0:
        return [], None
    rng = random.Random(seed)
    intervened: dict[tuple[int, int], set[int]] = defaultdict(set)
    for a in applied:
        iv = a.intervention
        intervened[(iv.layer, iv.position)].add(iv.feature)

    def matches(layer: int, pos: int, lo: float, hi: float) -> list[tuple[int, int, float]]:
        return sorted((pos, f, v) for f, v in active(layer, pos).items()
                      if f not in intervened[(layer, pos)] and (layer, pos, f) not in avoid and v > 0 and lo <= v <= hi)

    pools: list[list[tuple[int, int, float]]] = []
    for a in applied:
        iv, orig = a.intervention, a.original_activation
        if orig > 0:
            lo, hi = orig * (1 - CONTROL_WINDOW), orig * (1 + CONTROL_WINDOW)
            same = matches(iv.layer, iv.position, lo, hi)
            rng.shuffle(same)
            other: list[tuple[int, int, float]] = []
            for pos in positions or []:
                if pos != iv.position:
                    other += matches(iv.layer, pos, lo, hi)
            rng.shuffle(other)
            seen, fresh, again = {iv.feature, *(f for _, f, _ in same)}, [], []
            for c in other:
                (again if c[1] in seen else fresh).append(c)
                seen.add(c[1])
            cands = same + fresh + again
        else:
            cands = []
        pools.append(cands)

    used: dict[tuple[int, int], set[int]] = defaultdict(set)
    plans: list[ControlPlan] = []
    for _ in range(n):
        ivs, origs = [], []
        taken: list[tuple[int, int, int]] = []
        for a, pool in zip(applied, pools):
            iv = a.intervention
            pick = next(((pos, f, v) for pos, f, v in pool
                         if f not in used[(iv.layer, pos)] and (iv.layer, pos, f) not in taken), None)
            if pick is None:
                break
            pos, f, v = pick
            taken.append((iv.layer, pos, f))
            if a.original_activation > 0:
                value = v * iv.value / a.original_activation
            else:
                value = iv.value
            op = "set" if iv.op == "patch" else iv.op
            ivs.append(FeatureIntervention(layer=iv.layer, position=pos, feature=f, value=value, op=op,
                                           scale=iv.scale if op == "scale" else None))
            origs.append(v)
        if len(ivs) < len(applied):
            break
        for layer, pos, f in taken:
            used[(layer, pos)].add(f)
        plans.append(ControlPlan(ivs, origs))

    note = None
    if len(plans) < n:
        note = _controls_note(applied, pools, len(plans), n, bool(positions))
    return plans, note


def reaches(n_layers: int, n_pos: int, watch: FeatureSite | None = None) -> ReachFn:
    """The model reads only backwards and upwards: a change reaches a watched feature from the layers before it, and the next word
    from every layer at the last word, but at other words not from the last layer."""
    if watch is not None:
        return lambda layer, pos: 0 <= layer < watch.layer and pos <= watch.position
    return lambda layer, pos: 0 <= layer < n_layers and (pos == n_pos - 1 or layer < n_layers - 1)


def layers_near(layer: int, position: int, reach: ReachFn) -> list[int]:
    return [x for x in range(layer - CONTROL_LAYERS, layer + CONTROL_LAYERS + 1) if reach(x, position)]


def word_pool(site: tuple[int, int, int], value: float, active: ActiveFn, lengths: LengthFn, reach: ReachFn,
              skip: Collection[tuple[int, int, int]]) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    """(layer, feature, activation) of the features at the word of ``site`` with a similar strength, and of those among them that are in
    ``skip``, which are not used."""
    layer, pos, feature = site
    mine = value * lengths(layer, [feature])[feature] if value > 0 else 0.0
    pool, skipped = [], []
    if mine <= 0:
        return pool, skipped
    for x in layers_near(layer, pos, reach):
        there = {f: v for f, v in active(x, pos).items() if v > 0 and (x, f) != (layer, feature)}
        size = lengths(x, sorted(there)) if there else {}
        for f, v in sorted(there.items()):
            if mine * (1 - CONTROL_WINDOW) <= v * size[f] <= mine * (1 + CONTROL_WINDOW):
                (skipped if (x, pos, f) in skip else pool).append((x, f, v))
    return pool, skipped


def pick_word_controls(applied: Sequence[AppliedIntervention], active: ActiveFn, n: int, seed: int, lengths: LengthFn, reach: ReachFn,
                       avoid: Collection[tuple[int, int, int]] = ()) -> tuple[list[ControlPlan], list[FeatureSite], str | None]:
    """Controls that can really compete (ADR-010 Amendment 4): other features at the tested word itself, in the same layer or up to
    CONTROL_LAYERS away, with a similar strength and the same relative change. The nearest layers come first, at random within a layer
    distance. A feature is used once: every control is another feature, or a pair that shares none with another pair.

    Returns the plans, the features in ``avoid`` that would have fitted, and why there are fewer than ``n``, if so."""
    if n <= 0:
        return [], [], None
    rng = random.Random(seed)
    tested = {(a.intervention.layer, a.intervention.position, a.intervention.feature) for a in applied}
    pools, out = [], set()
    for a in applied:
        iv = a.intervention
        pool, skipped = word_pool((iv.layer, iv.position, iv.feature), a.original_activation, active, lengths, reach, tested | set(avoid))
        out |= {(x, iv.position, f) for x, f, _ in skipped} - tested
        rng.shuffle(pool)
        pools.append(sorted(pool, key=lambda c: abs(c[0] - iv.layer)))
    order = sorted(range(len(applied)), key=lambda i: len(pools[i]))  # the one with the fewest look-alikes chooses first

    used: set[tuple[int, int]] = set()
    plans: list[ControlPlan] = []
    for _ in range(n):
        picks: dict[int, tuple[int, int, float]] = {}
        taken: set[tuple[int, int]] = set()
        for i in order:
            pick = next((c for c in pools[i] if c[:2] not in used and c[:2] not in taken), None)
            if pick is None:
                break
            picks[i] = pick
            taken.add(pick[:2])
        if len(picks) < len(applied):
            break
        used |= taken
        ivs = []
        for i, a in enumerate(applied):
            iv, (layer, f, v) = a.intervention, picks[i]
            op = "set" if iv.op == "patch" else iv.op
            ivs.append(FeatureIntervention(layer=layer, position=iv.position, feature=f, value=v * iv.value / a.original_activation, op=op,
                                           scale=iv.scale if op == "scale" else None))
        plans.append(ControlPlan(ivs, [picks[i][2] for i in range(len(applied))]))

    note = None
    if len(plans) < n:
        i = order[0]
        iv = applied[i].intervention
        name = feature_name(iv.layer, iv.feature)
        note = "No comparisons ran: " if not plans else f"Only {len(plans)} of the {n} requested comparisons ran: "
        note += (f"{name} is not active at token {iv.position}, so there is nothing to match." if applied[i].original_activation <= 0 else
                 f"at token {iv.position}, only {len(pools[i])} other features in layers {iv.layer - CONTROL_LAYERS} to {iv.layer + CONTROL_LAYERS} "
                 f"can reach what is measured and have a strength within 50% of {name}'s.")
    return plans, [FeatureSite(layer=x, position=pos, feature=f) for x, pos, f in sorted(out)], note


def left_out(applied: Sequence[AppliedIntervention], active: ActiveFn, positions: Sequence[int],
             avoid: Collection[tuple[int, int, int]]) -> list[FeatureSite]:
    """The features in ``avoid`` that ``pick_controls`` could otherwise have used."""
    tested = {(a.intervention.layer, a.intervention.position, a.intervention.feature) for a in applied}
    return [FeatureSite(layer=layer, position=pos, feature=f) for layer, pos, f in sorted(set(avoid) - tested)
            if pos in positions and any(
                a.intervention.layer == layer and abs(active(layer, pos).get(f, 0.0) - a.original_activation) <= CONTROL_WINDOW * a.original_activation
                for a in applied if a.original_activation > 0)]


def pick_circuit_controls(applied: Sequence[AppliedIntervention], active: ActiveFn, n: int, seed: int,
                          positions: Sequence[int], layers: Sequence[int],
                          ) -> tuple[list[ControlPlan], ControlQuality | None, str | None]:
    """Loosely matched controls for a whole circuit (ADR-008 decision 9).

    Each control swaps every circuit feature for a random active feature that is not in the circuit,
    in the same layer, or the nearest of ``layers`` that has one left. The pick is at random among the
    NEAREST closest activations, so similar ones are preferred but not required. Each control is a
    different set of features, though two controls may share some.
    """
    if n <= 0:
        return [], None, None
    rng = random.Random(seed)
    circuit = {(a.intervention.layer, a.intervention.position, a.intervention.feature) for a in applied}
    pools = {layer: [(layer, pos, f, v) for pos in positions for f, v in sorted(active(layer, pos).items())
                     if v > 0 and (layer, pos, f) not in circuit] for layer in sorted(set(layers))}
    # The strongest features choose first: they have the fewest look-alikes.
    order = sorted(range(len(applied)), key=lambda i: -applied[i].original_activation)

    def distance(v: float, original: float) -> float:
        return abs(math.log(v / original)) if original > 0 else v

    plans: list[ControlPlan] = []
    seen: set[frozenset] = set()
    close = same = 0
    totals: list[float] = []
    for _ in range(n * 5):  # a repeat of an earlier set is thrown away and drawn again
        if len(plans) == n:
            break
        picks: list[tuple[int, int, int, float] | None] = [None] * len(applied)
        taken: set[tuple[int, int, int]] = set()
        for i in order:
            iv, original = applied[i].intervention, applied[i].original_activation
            for layer in sorted(pools, key=lambda x: (abs(x - iv.layer), x)):
                free = [c for c in pools[layer] if c[:3] not in taken]
                if free:
                    nearest = sorted(free, key=lambda c: (distance(c[3], original), c[:3]))[:NEAREST]
                    picks[i] = rng.choice(nearest)
                    taken.add(picks[i][:3])
                    break
        chosen = [p for p in picks if p is not None]
        if len(chosen) < len(applied):
            break  # not enough other active features for even one control
        if frozenset(taken) in seen:
            continue
        seen.add(frozenset(taken))
        ivs = []
        for a, (layer, pos, f, v) in zip(applied, chosen):
            value = v * a.intervention.value / a.original_activation if a.original_activation > 0 else 0.0
            ivs.append(FeatureIntervention(layer=layer, position=pos, feature=f, value=value, op=a.intervention.op))
            same += layer == a.intervention.layer
            close += abs(v - a.original_activation) <= CONTROL_WINDOW * a.original_activation
        origs = [v for *_, v in chosen]
        totals.append(sum(origs) / max(sum(a.original_activation for a in applied), 1e-12))
        plans.append(ControlPlan(ivs, origs))

    note = None
    if len(plans) < n:
        head = "No controls ran" if not plans else f"Only {len(plans)} of the {n} requested controls ran"
        note = f"{head}: this prompt has too few other active features to build more sets of {len(applied)}."
    if not plans:
        return [], None, note
    count = len(plans) * len(applied)
    return plans, ControlQuality(within_half=round(close / count, 4), same_layer=round(same / count, 4),
                                 total_activation=round(statistics.median(totals), 4)), note


def _controls_note(applied, pools, ran: int, wanted: int, all_tokens: bool) -> str:
    head = "No controls ran" if ran == 0 else f"Only {ran} of the {wanted} requested controls ran"
    # The intervention with the fewest candidates limits the count.
    i = min(range(len(applied)), key=lambda j: len(pools[j]))
    a = applied[i]
    iv = a.intervention
    name = feature_name(iv.layer, iv.feature)
    if a.original_activation <= 0:
        return (f"{head}: {name} is not active at token {iv.position} (activation 0), so there is no "
                f"activation to match control features to.")
    where = f"layer {iv.layer} (any token of the prompt)" if all_tokens else f"layer {iv.layer}, token {iv.position}"
    return (f"{head}: at {where} only {len(pools[i])} other active features have an "
            f"activation within ±50% of {name}'s ({a.original_activation:.3g}).")


def top_changes(entries: Iterable[tuple[float, int, int, int, float, float]],
                k: int = MAX_CHANGED_FEATURES) -> list[ActivationChange]:
    """entries: (|after − before|, layer, position, feature, before, after). Largest first, zero changes dropped."""
    best = sorted((e for e in entries if e[0] > 0), key=lambda e: (-e[0], e[1], e[2], e[3]))[:k]
    return [ActivationChange(layer=l, position=pos, feature=f, before=float(b), after=float(a))
            for _, l, pos, f, b, a in best]
