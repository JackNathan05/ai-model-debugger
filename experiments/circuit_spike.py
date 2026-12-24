"""Phase 2.2 (DG 2.2): what could a "circuit" be, on graphs we already have? CPU only.

For the newest saved full graph of each prompt, explaining its most likely output token:
  - replacement and completeness scores
  - how much of the influence from input tokens to the output the best single paths carry
  - how much a small set of features carries, for three ways of choosing the set. "Carries" means
    influence along paths that use only the chosen features, never an error node or another feature.

    python experiments/circuit_spike.py
"""
from __future__ import annotations

import heapq
import json
import random
import time
from pathlib import Path

import torch
from circuit_tracer.graph import Graph, compute_graph_scores, normalize_matrix

ROOT = Path(__file__).resolve().parents[1]
SIZES = (5, 10, 20, 50, 100, 200)


def newest() -> dict[str, Path]:
    best: dict[str, tuple[float, Path]] = {}
    for p in (ROOT / "data" / "results").glob("*.json"):
        if "." in p.stem:
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        r = r.get("result", r)
        pt = ROOT / "data" / "graphs" / f"{p.stem}.pt"
        if r.get("kind") == "attribute" and pt.exists():
            key = "".join(r["input_tokens"][1:])
            if key not in best or p.stat().st_mtime > best[key][0]:
                best[key] = (p.stat().st_mtime, pt)
    return {k: v[1] for k, v in sorted(best.items())}


class G:
    def __init__(self, path: Path):
        g = Graph.from_pt(str(path))
        self.scores = compute_graph_scores(g)
        self.nf, self.np = len(g.selected_features), int(g.n_pos)
        self.ne = int(g.cfg.n_layers) * self.np
        self.n = g.adjacency_matrix.shape[0]
        self.locs = g.active_features[g.selected_features].tolist()
        self.W = normalize_matrix(g.adjacency_matrix)
        self.sign = torch.sign(g.adjacency_matrix).to(torch.int8)
        self.out = self.n - len(g.logit_targets) + int(g.logit_probabilities.argmax())
        lt = g.logit_targets[self.out - self.n]
        self.target, self.prob = lt.token_str, float(g.logit_probabilities.max())
        self.tokens = slice(self.nf + self.ne, self.nf + self.ne + self.np)

    def influence(self, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Influence of every node on the output; with ``keep``, only along paths inside it."""
        cur = torch.zeros(self.n)
        cur[self.out] = 1
        total = torch.zeros(self.n)
        while True:
            cur = cur @ self.W
            if not cur.any():
                return total
            total += cur
            if keep is not None:
                cur = cur * keep

    def carried(self, feats) -> float:
        keep = torch.zeros(self.n)
        keep[list(feats)] = 1
        return float(self.influence(keep)[self.tokens].sum())

    def reach(self) -> torch.Tensor:
        """Share of each node's input that comes from tokens through features only."""
        r = torch.zeros(self.n)
        r[self.tokens] = 1
        base = r.clone()
        while True:
            new = base + self.W @ r
            new[self.tokens] = 1
            new[self.nf:self.nf + self.ne] = 0
            if torch.allclose(new, r, atol=1e-9):
                return new
            r = new

    def paths(self, k: int):
        """The k strongest token-to-output paths, strongest first (exact best-first search)."""
        W = self.W.clone()
        W[:, self.nf:self.nf + self.ne] = 0
        best = torch.zeros(self.n)  # strongest way from a token to each node
        best[self.tokens] = 1
        while True:
            new = torch.maximum(best, (W * best).amax(1))
            if torch.equal(new, best):
                break
            best = new
        heap, out = [(-float(best[self.out]), 1.0, (self.out,))], []
        lo, hi = self.tokens.start, self.tokens.stop
        while heap and len(out) < k:
            bound, w, path = heapq.heappop(heap)
            node = path[-1]
            if lo <= node < hi:
                out.append((w, path))
                continue
            score = W[node] * best * w
            for v, s in zip(*(x.tolist() for x in score.topk(min(k, 200)))):
                if v > 0:
                    heapq.heappush(heap, (-v, w * float(W[node, s]), path + (s,)))
        return out


def main() -> None:
    rows = []
    for prompt, path in newest().items():
        g = G(path)
        inf = g.influence()
        tok = float(inf[g.tokens].sum())
        err = float(inf[g.nf:g.nf + g.ne].sum())
        t0 = time.perf_counter()
        reach = g.reach()
        through = (inf * reach)[:g.nf]
        t_node = time.perf_counter() - t0
        t0 = time.perf_counter()
        paths = g.paths(1000)
        t_path = time.perf_counter() - t0
        print(f"\n{prompt!r} -> {g.target!r} {g.prob:.2f}; {g.nf} features; replacement {g.scores[0]:.2f}, completeness "
              f"{g.scores[1]:.2f}; for this output: tokens {tok:.3f}, errors {err:.3f}; {t_node:.1f} s + {t_path:.1f} s")
        cum = [sum(w for w, _ in paths[:k]) / tok for k in (1, 10, 100, 1000)]
        print("  best paths carry (1/10/100/1000):", " ".join(f"{c:.1%}" for c in cum),
              "| direct token->output", f"{float(g.W[g.out, g.tokens].sum()) / tok:.1%}")
        by_path = list(dict.fromkeys(n for _, p in paths for n in p if n < g.nf))
        ranked = {"influence": inf[:g.nf].argsort(descending=True).tolist(),
                  "throughput": through.argsort(descending=True).tolist(),
                  "paths": by_path}
        ranked["random"] = random.Random(0).sample(ranked["influence"][:1000], min(1000, g.nf))
        carried = {m: [round(g.carried(r[:n]) / tok, 4) if len(r) >= n else None for n in SIZES] for m, r in ranked.items()}
        for m, c in carried.items():
            print(f"  {m:10}", " ".join(f"{n}:{'-' if x is None else format(x, '.1%')}" for n, x in zip(SIZES, c)))
        for w, p in paths[:3]:
            names = [f"L{g.locs[n][0]}:{g.locs[n][2]}@{g.locs[n][1]}" if n < g.nf else "tok" if n < g.tokens.stop else "out" for n in p]
            print(f"    {w / tok:.2%}", " <- ".join(names))
        rows.append({"prompt": prompt, "graph": path.stem, "target": g.target, "probability": g.prob, "features": g.nf,
                     "replacement": g.scores[0], "completeness": g.scores[1], "path_share": cum, "carried": carried,
                     "sizes": SIZES,
                     "sets": {m: [g.locs[n] for n in r[:20]] for m, r in ranked.items()}})
    (ROOT / "experiments" / "results" / "circuit_spike.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
