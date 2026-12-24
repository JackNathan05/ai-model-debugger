"""Phase 2.2 (DG 2.2): how the feature sets from circuit_spike.py compare. CPU only.

Per prompt: how much three rankings agree, how many of the top 20 are broad features, and whether
features at the same word connect alike. Then: features shared between prompts, and whether repeated
graphs of one prompt give the same top 20.

    python experiments/circuit_spike.py      # first: writes the sets
    python experiments/circuit_overlap.py
"""
from __future__ import annotations

import itertools
import json

from circuit_spike import ROOT, G, newest

import torch

from aimd.dictionary.store import DictionaryStore

BROAD = 0.01  # fires on over 1% of corpus tokens (ADR-007)


def main() -> None:
    store = DictionaryStore(next((ROOT / "data" / "dictionary").glob("*/*/labels.jsonl")).parent)
    rows = json.loads((ROOT / "experiments/results/circuit_spike.json").read_text(encoding="utf-8"))
    sets = {r["prompt"]: r["sets"] for r in rows}
    for prompt, path in newest().items():
        s = {m: {tuple(x) for x in v[:20]} for m, v in sets[prompt].items() if m != "random"}
        agree = {f"{a}/{b}": len(s[a] & s[b]) for a, b in itertools.combinations(s, 2)}
        stats = [store.stats(layer, feature) for layer, _, feature in s["throughput"]]
        broad = sum(bool(t) and t["frequency"] >= BROAD for t in stats)
        g = G(path)
        top = (g.influence() * g.reach())[:g.nf].topk(50).indices.tolist()
        V = torch.cat([g.W[top], g.W[:, top].T], 1)
        V = V / V.norm(dim=1, keepdim=True)
        C = V @ V.T
        same, other = [], []
        for i, j in itertools.combinations(range(len(top)), 2):
            (same if g.locs[top[i]][1] == g.locs[top[j]][1] else other).append(float(C[i, j]))
        print(f"{prompt!r}: same in top 20 {agree}; broad {broad}/20; similarity same word "
              f"{sum(same) / len(same):.2f}, other words {sum(other) / len(other):.2f}")

    feats = {p: {(a, c) for a, _, c in s["throughput"][:20]} for p, s in sets.items()}
    for a, b in itertools.combinations(feats, 2):
        print(f"shared by {a!r} and {b!r}: {len(feats[a] & feats[b])}")

    seen: dict[tuple[str, str], list] = {}
    for pt in sorted((ROOT / "data" / "graphs").glob("*.pt")):
        saved = ROOT / "data" / "results" / f"{pt.stem}.json"
        if not saved.exists():
            continue
        r = json.loads(saved.read_text(encoding="utf-8"))
        g = G(pt)
        order = (g.influence() * g.reach())[:g.nf].argsort(descending=True)[:20].tolist()
        key = ("".join(r.get("result", r)["input_tokens"][1:]), g.target)
        seen.setdefault(key, []).append([g.locs[i] for i in order])
    for key, tops in seen.items():
        if len(tops) > 1:
            print(f"{key}: {len(tops)} graphs, identical top 20 in order: {all(t == tops[0] for t in tops)}")


if __name__ == "__main__":
    main()
