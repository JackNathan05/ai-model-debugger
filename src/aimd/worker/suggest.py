"""What a saved attribution graph offers for testing (ADR-009). NumPy only: no model, no GPU, no torch.

This only reads numbers off the graph. Which experiments to suggest, and what each predicts, is decided
by fixed templates in ``aimd.api.plans``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from aimd.contracts import (
    ActiveFeature,
    AppliedIntervention,
    ControlQuality,
    ErrorCode,
    FeatureIntervention,
    FeatureSite,
    SuggestCandidate,
    SuggestedSite,
    SuggestLink,
    SuggestParams,
    SuggestResult,
)
from aimd.worker import JobFailure
from aimd.worker.circuits import CircuitGraph, influence, traceable
from aimd.worker.interventions import ReachFn, pick_circuit_controls, reaches, word_pool

CANDIDATES = 20
MAX_FEEDS = 19  # with the feature itself, 20 features in one test (ADR-009 decision 6)
RATED_HIGHEST = 10  # not used as controls for this output (ADR-010 Amendment 2, provisional)
SWAP_SETS = 10
MIN_INPUT_SHARE = 0.05  # A supplies at least this much of B's input


class ActiveFeatures:
    """Every active feature of a prompt: ``sites`` is (n, 3) layer, position, feature. ``lengths``: of their decoder vectors (None: all alike)."""

    def __init__(self, sites: np.ndarray, values: np.ndarray, lengths: np.ndarray | None = None):
        keep = (values > 0) & (sites[:, 1] >= 1)  # the first token is never changed or used as a control
        self.sites, self.values = sites[keep], values[keep]
        self.lengths = np.ones(len(self.values)) if lengths is None else lengths[keep]
        self._at: dict[tuple[int, int], dict[int, float]] = {}
        self._length: dict[tuple[int, int], float] = {}
        for (layer, pos, f), v, d in zip(self.sites.tolist(), self.values.tolist(), self.lengths.tolist()):
            self._at.setdefault((layer, pos), {})[f] = v
            self._length[layer, f] = d

    def close_controls(self, layer: int, position: int, feature: int, value: float, reach: ReachFn,
                       avoid: Iterable[tuple[int, int, int]] = ()) -> int:
        """How many control runs the worker can build for this feature (interventions.pick_word_controls)."""
        return len(word_pool((layer, position, feature), value, lambda x, pos: self._at.get((x, pos), {}),
                             lambda x, fs: {f: self._length.get((x, f), 1.0) for f in fs}, reach, set(avoid))[0])

    def words_of(self, layer: int, feature: int) -> list[tuple[int, float]]:
        at = (self.sites[:, 0] == layer) & (self.sites[:, 2] == feature)
        return sorted((int(p), float(v)) for p, v in zip(self.sites[at][:, 1], self.values[at]))


def carried(g: CircuitGraph, inf: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The influence on the output that passes through each feature, and the features in that order.
    Features at the first token are left out: the app never changes that token's features."""
    through = (inf * traceable(g))[:g.nf]
    order = np.lexsort((g.features[:, 2], g.features[:, 1], g.features[:, 0], -through))
    return through, [i for i in order.tolist() if through[i] > 0 and g.features[i][1] >= 1]


def rated_highest(g: CircuitGraph, target_token_id: int | None) -> set[tuple[int, int, int]]:
    """The features this graph rates as most important for an output. A control should not be one of them."""
    top = carried(g, influence(g, g.output(target_token_id)))[1][:RATED_HIGHEST]
    return {tuple(int(x) for x in g.features[i]) for i in top}


def swap_sets(active: ActiveFeatures, circuit: list[ActiveFeature], n_pos: int) -> tuple[list[list[ActiveFeature]], ControlQuality | None]:
    """Random sets of a prompt's other active features, as many as its circuit has, in the nearest layers and values
    (ADR-010 Amendment 2). They may include features the graph rates highly: that makes the comparison harder."""
    at: dict[tuple[int, int], dict[int, float]] = {}
    for (layer, pos, f), v in zip(active.sites.tolist(), active.values.tolist()):
        at.setdefault((layer, pos), {})[f] = v
    applied = [AppliedIntervention(intervention=FeatureIntervention(layer=f.layer, position=f.position, feature=f.feature, op="set",
                                                                    value=f.activation), original_activation=f.activation, location="")
               for f in circuit]
    plans, quality, _ = pick_circuit_controls(applied, lambda layer, pos: at.get((layer, pos), {}), SWAP_SETS, 0,
                                              positions=range(1, n_pos), layers=sorted({layer for layer, _ in at}))
    return [[ActiveFeature(layer=i.layer, position=i.position, feature=i.feature, activation=v)
             for i, v in zip(p.interventions, p.original_activations)] for p in plans], quality


def suggest(g: CircuitGraph, active: ActiveFeatures, p: SuggestParams, other: ActiveFeatures | None = None,
            source: ActiveFeatures | None = None) -> SuggestResult:
    out = g.output(p.target_token_id)
    target = g.targets[out - (g.n - len(g.targets))]
    w, a = g.weights, g.adjacency
    inf = influence(g, out)
    explained = float(inf[g.tokens].sum())
    if explained <= 0:
        raise JobFailure(ErrorCode.invalid_request,
                         f"No feature in this graph connects the input words to {target.token!r}, so there is nothing to test.",
                         "Pick another output token, or build the graph again.")
    through, order = carried(g, inf)
    net = influence(g, out, matrix=a / np.maximum(np.abs(a).sum(1), 1e-10)[:, None])
    top = order[:CANDIDATES]

    def site(i: int) -> tuple[int, int, int]:
        layer, position, feature = (int(x) for x in g.features[i])
        return layer, position, feature

    n_layers = g.n_errors // g.n_pos
    reach = reaches(n_layers, g.n_pos)

    def link(b: int, i: int, count: bool = False) -> SuggestLink:
        layer, position, feature = site(b)
        to = FeatureSite(layer=layer, position=position, feature=feature)
        return SuggestLink(layer=layer, position=position, feature=feature, activation=float(g.activations[b]),
                           weight=float(a[b, i]), input_share=float(w[b, i]), close_controls=active.close_controls(
                               *site(i), float(g.activations[i]), reaches(n_layers, g.n_pos, to)) if count else None)

    highest = {site(i) for i in top[:RATED_HIGHEST]}
    candidates = []
    for rank, i in enumerate(top, 1):
        layer, position, feature = site(i)
        value = float(g.activations[i])
        flow = inf[:g.nf] * w[:g.nf, i]  # its influence on the output through each later feature
        indirect = float(flow.sum())
        feeds = [b for b in np.argsort(-flow, kind="stable")[:MAX_FEEDS].tolist() if flow[b] > 0]
        candidates.append(SuggestCandidate(
            layer=layer, position=position, feature=feature, activation=value,
            close_controls=active.close_controls(layer, position, feature, value, reach),
            fair_controls=active.close_controls(layer, position, feature, value, reach, highest), rank=rank,
            share=float(through[i]) / explained, net=float(net[i]), direct=float(a[out, i]),
            direct_share=float(w[out, i] / inf[i]), feeds=[link(b, i) for b in feeds],
            feeds_share=float(flow[feeds].sum()) / indirect if indirect > 0 else 1.0,
            supplies=[link(b, i, True) for b in top if w[b, i] >= MIN_INPUT_SHARE],
            other_words=[SuggestedSite(layer=layer, position=q, feature=feature, activation=v,
                                       close_controls=active.close_controls(layer, q, feature, v, reach),
                                       fair_controls=active.close_controls(layer, q, feature, v, reach, highest))
                         for q, v in active.words_of(layer, feature) if q != position]))
    if not candidates:
        raise JobFailure(ErrorCode.invalid_request, "No feature after the first token carries influence on this output.",
                         "Pick another output token.")

    matches = None
    if other is not None and p.circuit is not None:
        matches = [ActiveFeature(layer=layer, position=q, feature=f, activation=v)
                   for layer, f in sorted({(r.layer, r.feature) for r in p.circuit}) for q, v in other.words_of(layer, f)]
    sets, quality = swap_sets(source, p.swap_circuit, g.n_pos) if source is not None and p.swap_circuit else (None, None)
    return SuggestResult(
        swap_experiment_id=p.swap_experiment_id, swap_circuit_job_id=p.swap_circuit_job_id, swap_sets=sets, swap_quality=quality,
        graph_job_id=p.graph_job_id, input_tokens=p.input_tokens or [], target=target,
        is_top=target.prob >= max(t.prob for t in g.targets), candidates=candidates, n_graph_features=g.nf,
        circuit_job_id=p.circuit_job_id, other_experiment_id=p.other_experiment_id, other_matches=matches)
