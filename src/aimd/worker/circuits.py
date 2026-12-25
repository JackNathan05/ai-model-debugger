"""Circuit discovery on a saved attribution graph (ADR-008). NumPy only: no model, no GPU, no torch.

Everything here is an estimate read off the graph. Influence follows edge weights by size and ignores
their sign, as circuit-tracer's own scores do; the sign is reported separately (``net``).

Node order is circuit-tracer's: features, then error nodes, then input tokens, then outputs, and
``adjacency[t, s]`` is the direct effect of node s on node t.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from aimd.contracts import (
    CircuitFeature,
    CircuitGroup,
    CircuitParams,
    CircuitPathway,
    CircuitResult,
    ErrorCode,
    GraphEdge,
    TokenProb,
)
from aimd.worker import JobFailure

GROUP_SIMILARITY = 0.5  # provisional (ADR-008 decision 4)
MAX_PATHWAYS = 15  # strongest in the whole graph, and as many again inside the circuit
MAX_CIRCUIT_EDGES = 300
METHOD = "throughput: influence on the output x share of the feature's own input traceable to the input words"


@dataclass
class CircuitGraph:
    adjacency: np.ndarray  # (n, n) float32
    features: np.ndarray  # (n_features, 3): layer, position, feature
    activations: np.ndarray  # (n_features,)
    n_errors: int
    n_pos: int
    targets: list[TokenProb]
    replacement_score: float | None = None
    completeness_score: float | None = None
    _w: np.ndarray | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return self.adjacency.shape[0]

    @property
    def nf(self) -> int:
        return len(self.features)

    @property
    def errors(self) -> slice:
        return slice(self.nf, self.nf + self.n_errors)

    @property
    def tokens(self) -> slice:
        return slice(self.nf + self.n_errors, self.nf + self.n_errors + self.n_pos)

    @property
    def weights(self) -> np.ndarray:
        """Each node's inputs as shares of their total size (circuit-tracer's normalize_matrix)."""
        if self._w is None:
            a = np.abs(self.adjacency)
            self._w = a / np.maximum(a.sum(1, keepdims=True), 1e-10)
        return self._w

    def output(self, target_token_id: int | None) -> int:
        """Index of the output node to explain; None = the most likely one."""
        if target_token_id is None:
            i = max(range(len(self.targets)), key=lambda j: self.targets[j].prob)
        else:
            i = next((j for j, t in enumerate(self.targets) if t.token_id == target_token_id), -1)
            if i < 0:
                names = ", ".join(repr(t.token) for t in self.targets)
                raise JobFailure(ErrorCode.invalid_request, "This graph does not explain that output token.",
                                 f"Pick one it explains ({names}), or build a graph for the token you want.")
        return self.n - len(self.targets) + i

    def node_id(self, i: int) -> str:
        if i < self.nf:
            layer, pos, f = (int(x) for x in self.features[i])
            return f"f:L{layer}:P{pos}:{f}"
        if i < self.tokens.start:
            layer, pos = divmod(i - self.nf, self.n_pos)
            return f"e:L{layer}:P{pos}"
        if i < self.tokens.stop:
            return f"t:P{i - self.tokens.start}"
        return f"l:{self.targets[i - (self.n - len(self.targets))].token_id}"


def influence(g: CircuitGraph, out: int, keep: Iterable[int] | None = None, matrix: np.ndarray | None = None) -> np.ndarray:
    """Every node's influence on the output; with ``keep``, only along paths inside those features."""
    w = g.weights if matrix is None else matrix
    mask = None
    if keep is not None:
        mask = np.zeros(g.n, dtype=w.dtype)
        mask[list(keep)] = 1
    cur = np.zeros(g.n, dtype=w.dtype)
    cur[out] = 1
    total = np.zeros(g.n, dtype=w.dtype)
    for _ in range(g.n + 1):  # the graph has no cycles, so this ends after its longest path
        cur = cur @ w
        if not cur.any():
            break
        total += cur
        if mask is not None:
            cur = cur * mask
    return total


def traceable(g: CircuitGraph) -> np.ndarray:
    """Share of each node's input that comes from the input words through features only."""
    base = np.zeros(g.n, dtype=g.weights.dtype)
    base[g.tokens] = 1
    r = base
    for _ in range(g.n + 1):
        new = base + g.weights @ r
        new[g.tokens] = 1
        new[g.errors] = 0
        if np.allclose(new, r, rtol=0, atol=1e-9):
            return new
        r = new
    return r


def strongest_paths(g: CircuitGraph, out: int, k: int, keep: Iterable[int] | None = None) -> list[tuple[float, tuple[int, ...]]]:
    """The k strongest word-to-output paths through features (never error nodes), strongest first.
    Best-first search with an exact bound. A path is (weight, nodes from the output back to the word)."""
    allowed = np.zeros(g.n, dtype=bool)
    allowed[g.tokens] = True
    allowed[slice(0, g.nf) if keep is None else list(keep)] = True
    w = np.where(allowed[None, :], g.weights, 0)
    best = np.zeros(g.n, dtype=w.dtype)  # strongest way from a word to each node
    best[g.tokens] = 1
    for _ in range(g.n + 1):
        new = np.maximum(best, (w * best).max(1))
        if np.array_equal(new, best):
            break
        best = new
    heap: list[tuple[float, tuple[int, ...], float]] = [(-float(best[out]), (out,), 1.0)]
    found: list[tuple[float, tuple[int, ...]]] = []
    while heap and len(found) < k:
        _, path, weight = heapq.heappop(heap)
        node = path[-1]
        if g.tokens.start <= node < g.tokens.stop:
            found.append((weight, path))
            continue
        score = w[node] * best * weight
        for s in np.argsort(-score, kind="stable")[:k].tolist():
            if score[s] <= 0:
                break
            heapq.heappush(heap, (-float(score[s]), (*path, s), weight * float(w[node, s])))
    return found


def group_similar(g: CircuitGraph, chosen: list[int], threshold: float = GROUP_SIMILARITY) -> list[list[int]]:
    """Features at the same word whose connections (in and out) point the same way. A feature joins a
    group only if it is similar to every member, so a chain of look-alikes does not become one box."""
    v = np.concatenate([g.weights[chosen], g.weights[:, chosen].T], axis=1)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    sim = v @ v.T
    groups: list[list[int]] = []  # positions in ``chosen``
    for i, node in enumerate(chosen):
        home = next((m for m in groups if g.features[chosen[m[0]]][1] == g.features[node][1]
                     and all(sim[i, j] >= threshold for j in m)), None)
        if home is None:
            groups.append([i])
        else:
            home.append(i)
    return [[chosen[i] for i in m] for m in groups]


def find_circuit(g: CircuitGraph, p: CircuitParams) -> CircuitResult:
    """The candidate circuit for one output token of one graph (ADR-008 decisions 1 to 7)."""
    out = g.output(p.target_token_id)
    target = g.targets[out - (g.n - len(g.targets))]
    w, a = g.weights, g.adjacency
    inf = influence(g, out)
    explained = float(inf[g.tokens].sum())
    unexplained = float(inf[g.errors].sum())
    if explained <= 0:
        raise JobFailure(ErrorCode.invalid_request,
                         f"No feature in this graph connects the input words to {target.token!r}, so there is no circuit to find.",
                         "Pick another output token, or build the graph again.")
    trace = traceable(g)
    through = (inf * trace)[:g.nf]
    size = np.abs(a).sum(1)
    signed = a / np.maximum(size[:, None], 1e-10)
    net = influence(g, out, matrix=signed)
    typical = float(np.median(inf[:g.nf][inf[:g.nf] > 0])) if (inf[:g.nf] > 0).any() else 0.0

    broad = None if p.broad is None else {(r.layer, r.feature) for r in p.broad}
    left_out = {(r.layer, r.feature) for r in p.exclude}
    keys = [(int(x[0]), int(x[2])) for x in g.features]
    order = np.lexsort((g.features[:, 2], g.features[:, 1], g.features[:, 0], -through))
    chosen: list[int] = []
    for i in order.tolist():
        if len(chosen) == p.size or through[i] <= 0:
            break
        if keys[i] in left_out or (p.exclude_broad and broad is not None and keys[i] in broad):
            continue
        chosen.append(i)
    if not chosen:
        raise JobFailure(ErrorCode.invalid_request, "Every feature that carries influence was left out, so no circuit remains.",
                         "Leave fewer features out.")

    inside = influence(g, out, chosen)
    carried = float(inside[g.tokens].sum()) / explained
    direct = float(w[out, g.tokens].sum()) / explained
    members = set(chosen)

    def passes_through(group: list[int]) -> float:
        """Share of the explained influence that goes through at least one member, counted once."""
        if len(group) == 1:
            return float(through[group[0]]) / explained
        rest = np.setdiff1d(np.arange(g.nf), group)
        return 1 - float(influence(g, out, rest)[g.tokens].sum()) / explained

    groups = group_similar(g, chosen)
    features = [CircuitFeature(
        id=g.node_id(i), layer=int(g.features[i][0]), position=int(g.features[i][1]), feature=int(g.features[i][2]),
        activation=float(g.activations[i]), importance=float(through[i]) / explained, influence=float(inf[i]),
        traceable=float(trace[i]), net=float(net[i]), direct=float(a[out, i]),
        times_typical=float(inf[i]) / typical if typical > 0 else None,
        broad=None if broad is None else keys[i] in broad) for i in chosen]

    # Edges among the circuit, the words and the output, the ones that carry most first.
    nodes = [*chosen, *range(g.tokens.start, g.tokens.stop), out]
    flow = inside.copy()
    flow[out] = 1
    edges = sorted(((float(flow[t] * w[t, s]), t, s) for t in [*chosen, out] for s in nodes if a[t, s] != 0),
                   key=lambda e: (-e[0], e[1], e[2]))
    shown = edges[:MAX_CIRCUIT_EDGES]

    def pathway(weight: float, path: tuple[int, ...]) -> CircuitPathway:
        steps = list(zip(path, path[1:]))
        return CircuitPathway(
            nodes=[g.node_id(i) for i in reversed(path)], weights=[float(a[t, s]) for t, s in reversed(steps)], share=weight / explained,
            sign=-1 if sum(a[t, s] < 0 for t, s in steps) % 2 else 1,
            n_features=len(path) - 2, in_circuit=len(path) > 2 and all(i in members for i in path[1:-1]))

    found = {path: weight for weight, path in [*strongest_paths(g, out, MAX_PATHWAYS),
                                               *strongest_paths(g, out, MAX_PATHWAYS, chosen)]}
    pathways = [pathway(weight, path) for path, weight in sorted(found.items(), key=lambda x: (-x[1], x[0]))]

    return CircuitResult(
        graph_job_id=p.graph_job_id, input_tokens=p.input_tokens or [], target=target, size=p.size,
        exclude_broad=p.exclude_broad, excluded=list(p.exclude), features=features,
        groups=[CircuitGroup(position=int(g.features[m[0]][1]), members=[g.node_id(i) for i in m],
                             importance=passes_through(m)) for m in groups],
        edges=[GraphEdge(source=g.node_id(s), target=g.node_id(t), weight=float(a[t, s])) for _, t, s in shown],
        n_edges=len(edges), pathways=pathways, share_carried=carried, share_direct=direct,
        share_unexplained=unexplained / (explained + unexplained),
        replacement_score=g.replacement_score, completeness_score=g.completeness_score,
        n_graph_features=g.nf, n_broad=None if broad is None else sum(keys[i] in broad for i in chosen),
        method=METHOD, group_similarity=GROUP_SIMILARITY)
