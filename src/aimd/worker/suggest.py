"""What a saved attribution graph offers for testing (ADR-009). NumPy only: no model, no GPU, no torch.

This only reads numbers off the graph. Which experiments to suggest, and what each predicts, is decided
by fixed templates in ``aimd.api.plans``.
"""

from __future__ import annotations

import numpy as np

from aimd.contracts import (
    ActiveFeature,
    ErrorCode,
    SuggestCandidate,
    SuggestedSite,
    SuggestLink,
    SuggestParams,
    SuggestResult,
)
from aimd.worker import JobFailure
from aimd.worker.circuits import CircuitGraph, influence, traceable
from aimd.worker.interventions import CONTROL_WINDOW

CANDIDATES = 20
MAX_FEEDS = 19  # with the feature itself, 20 features in one test (ADR-009 decision 6)
MIN_INPUT_SHARE = 0.05  # A supplies at least this much of B's input


class ActiveFeatures:
    """Every active feature of a prompt: ``sites`` is (n, 3) layer, position, feature."""

    def __init__(self, sites: np.ndarray, values: np.ndarray):
        keep = (values > 0) & (sites[:, 1] >= 1)  # the first token is never changed or used as a control
        self.sites, self.values = sites[keep], values[keep]

    def close_controls(self, layer: int, position: int, feature: int, value: float) -> int:
        """How many control runs the worker can build for this feature (interventions.pick_controls)."""
        s, v = self.sites, self.values
        itself = (s[:, 1] == position) & (s[:, 2] == feature)
        return int(((s[:, 0] == layer) & ~itself & (v >= value * (1 - CONTROL_WINDOW))
                    & (v <= value * (1 + CONTROL_WINDOW))).sum())

    def words_of(self, layer: int, feature: int) -> list[tuple[int, float]]:
        at = (self.sites[:, 0] == layer) & (self.sites[:, 2] == feature)
        return sorted((int(p), float(v)) for p, v in zip(self.sites[at][:, 1], self.values[at]))


def suggest(g: CircuitGraph, active: ActiveFeatures, p: SuggestParams, other: ActiveFeatures | None = None) -> SuggestResult:
    out = g.output(p.target_token_id)
    target = g.targets[out - (g.n - len(g.targets))]
    w, a = g.weights, g.adjacency
    inf = influence(g, out)
    explained = float(inf[g.tokens].sum())
    if explained <= 0:
        raise JobFailure(ErrorCode.invalid_request,
                         f"No feature in this graph connects the input words to {target.token!r}, so there is nothing to test.",
                         "Pick another output token, or build the graph again.")
    through = (inf * traceable(g))[:g.nf]
    net = influence(g, out, matrix=a / np.maximum(np.abs(a).sum(1), 1e-10)[:, None])
    order = np.lexsort((g.features[:, 2], g.features[:, 1], g.features[:, 0], -through))
    # Features at the first token are left out: the app never changes that token's features.
    top = [i for i in order.tolist() if through[i] > 0 and g.features[i][1] >= 1][:CANDIDATES]

    def site(i: int) -> tuple[int, int, int]:
        layer, position, feature = (int(x) for x in g.features[i])
        return layer, position, feature

    def link(b: int, i: int) -> SuggestLink:
        layer, position, feature = site(b)
        return SuggestLink(layer=layer, position=position, feature=feature, activation=float(g.activations[b]),
                           weight=float(a[b, i]), input_share=float(w[b, i]))

    candidates = []
    for rank, i in enumerate(top, 1):
        layer, position, feature = site(i)
        value = float(g.activations[i])
        flow = inf[:g.nf] * w[:g.nf, i]  # its influence on the output through each later feature
        indirect = float(flow.sum())
        feeds = [b for b in np.argsort(-flow, kind="stable")[:MAX_FEEDS].tolist() if flow[b] > 0]
        candidates.append(SuggestCandidate(
            layer=layer, position=position, feature=feature, activation=value,
            close_controls=active.close_controls(layer, position, feature, value), rank=rank,
            share=float(through[i]) / explained, net=float(net[i]), direct=float(a[out, i]),
            direct_share=float(w[out, i] / inf[i]), feeds=[link(b, i) for b in feeds],
            feeds_share=float(flow[feeds].sum()) / indirect if indirect > 0 else 1.0,
            supplies=[link(b, i) for b in top if w[b, i] >= MIN_INPUT_SHARE],
            other_words=[SuggestedSite(layer=layer, position=q, feature=feature, activation=v,
                                       close_controls=active.close_controls(layer, q, feature, v))
                         for q, v in active.words_of(layer, feature) if q != position]))
    if not candidates:
        raise JobFailure(ErrorCode.invalid_request, "No feature after the first token carries influence on this output.",
                         "Pick another output token.")

    matches = None
    if other is not None and p.circuit is not None:
        matches = [ActiveFeature(layer=layer, position=q, feature=f, activation=v)
                   for layer, f in sorted({(r.layer, r.feature) for r in p.circuit}) for q, v in other.words_of(layer, f)]
    return SuggestResult(
        graph_job_id=p.graph_job_id, input_tokens=p.input_tokens or [], target=target,
        is_top=target.prob >= max(t.prob for t in g.targets), candidates=candidates, n_graph_features=g.nf,
        circuit_job_id=p.circuit_job_id, other_experiment_id=p.other_experiment_id, other_matches=matches)
