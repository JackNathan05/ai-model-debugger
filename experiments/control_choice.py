"""Which "random" features matter by the graph's own estimate, and what leaving them out would change (ADR-010, Amendment 2).

Reads saved results and graphs only: no model, no GPU. Two questions:
  1. In every saved test of one feature with a saved graph: how strongly does the graph rate each comparison feature, how
     often does one pass the first test by luck, and which tests lose only to a highly rated one?
  2. For swaps: can 10 sets of other active features be drawn from the prompt a circuit came from, and how similar are they?

    python experiments/control_choice.py
"""
from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

import numpy as np
from circuit_tracer.graph import Graph

from aimd.contracts import AppliedIntervention, FeatureIntervention
from aimd.worker.circuits import influence, traceable
from aimd.worker.interventions import pick_circuit_controls
from aimd.worker.runtime import circuit_graph

DATA = Path(__file__).parents[1] / "data"
RULES = [("keep all", None), ("leave out the graph's top 10", 10), ("top 20", 20), ("top 50", 50), ("top 100", 100)]


def load(job: str) -> dict:
    return json.loads((DATA / "results" / f"{job}.json").read_text(encoding="utf-8"))


def ranks(path: Path, token: int) -> dict[tuple[int, int, int], tuple[int, float]]:
    """Every feature's place by influence through it on this output (1 = most), and its signed share."""
    g = circuit_graph(Graph.from_pt(str(path)))
    out = g.output(token)
    inf = influence(g, out)
    through = (inf * traceable(g))[:g.nf]
    a = g.adjacency
    net = influence(g, out, matrix=a / np.maximum(np.abs(a).sum(1), 1e-10)[:, None])
    order = np.argsort(-through, kind="stable")
    return {tuple(int(x) for x in g.features[i]): (r, float(net[i])) for r, i in enumerate(order.tolist(), 1)}


def main() -> None:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    jobs = db.execute("select j.job_id, j.job_type, e.prompt, e.id from jobs j join experiments e on e.id = j.experiment_id "
                      "where j.status = 'succeeded' order by j.created_at").fetchall()
    graphs = {}
    for job, kind, prompt, _ in jobs:
        if kind == "attribute" and (DATA / "graphs" / f"{job}.pt").exists() and (DATA / "results" / f"{job}.json").exists():
            graphs.setdefault(prompt, []).append((job, {t["token_id"] for t in load(job)["logit_targets"]}))
    tests, cache = {}, {}
    for job, kind, prompt, _ in jobs:
        if kind != "intervene" or not (DATA / "results" / f"{job}.json").exists():
            continue
        r = load(job)
        if len(r.get("applied") or []) != 1 or len(r.get("controls") or []) < 3:
            continue
        iv, token = r["applied"][0]["intervention"], r["target_token"]["token_id"]
        graph = next((g for g, t in reversed(graphs.get(prompt, [])) if token in t), None)
        if graph is None or (iv.get("op") != "suppress" and iv.get("value") != 0):
            continue
        tests.setdefault((prompt, iv["layer"], iv["position"], iv["feature"], token), (graph, r))
    rows = []
    for (prompt, *site, token), (graph, r) in sorted(tests.items(), key=lambda kv: kv[1][0]):
        if (graph, token) not in cache:
            cache = {(graph, token): ranks(DATA / "graphs" / f"{graph}.pt", token)}  # one graph in memory at a time
        rk = cache[graph, token]
        free = next((x for x in r["runs"] if x["mode"] == "free"), r["runs"][0])["delta_target_prob"]
        controls = [(rk.get((i["layer"], i["position"], i["feature"]), (10**6, 0.0)), c["delta_target_prob"])
                    for c in r["controls"] for i in c["interventions"]]
        rows.append((prompt, tuple(site), rk.get(tuple(site), (10**6, 0.0))[0], free, controls))
    every = [c for *_, cs in rows for c in cs]
    strong = [c for c in every if c[1] <= -.05]
    print(f"1. {len(rows)} tests of one feature with a graph, {len(every)} comparisons; {len(strong)} of them fall 5 points or more")
    for k in (10, 20, 50, 100, 200):
        print(f"   in the graph's top {k}: {sum(c[0][0] <= k for c in every)} of all, {sum(c[0][0] <= k for c in strong)} of the strong ones")
    rnd = random.Random(0)
    print("   rule | comparisons left | left per test (median, least) | random features passing against 4 | tests that fall 5 points: beat all / do not")
    for name, k in RULES:
        kept = [(row, [c for c in row[4] if k is None or c[0][0] > k]) for row in rows]
        tries = passed = 0
        for _, cs in kept:
            m = [d for _, d in cs]
            for i, x in enumerate(m):
                if len(m) > 4:
                    for _ in range(100):
                        others = rnd.sample(m[:i] + m[i + 1:], 4)
                        tries += 1
                        passed += x <= -.05 and all(abs(x) > abs(o) for o in others)
        fall = [(row, cs) for row, cs in kept if row[3] <= -.05]
        beat = [all(abs(row[3]) > abs(d) for _, d in cs) for row, cs in fall]
        sizes = sorted(len(cs) for _, cs in kept)
        print(f"   {name} | {sum(sizes)} | {sizes[len(sizes) // 2]}, {sizes[0]} | {100 * passed / tries:.1f}% | {sum(beat)} / {len(beat) - sum(beat)}")
    print("   tests that lose to a comparison (place of the tested feature; place and fall of the ones that beat it):")
    for prompt, site, place, free, cs in rows:
        worse = [(c[0][0], round(100 * c[1], 1)) for c in cs if abs(c[1]) >= abs(free)]
        if free <= -.05 and worse:
            print(f"     {prompt!r} {site} place {place}, {100 * free:.1f} points; {worse}")

    print("2. Sets of other active features from the prompt a circuit came from:")
    for job, kind, prompt, exp in jobs:
        title = db.execute("select title from experiments where id = ?", (exp,)).fetchone()[0] or ""
        if kind != "circuit" or not title.startswith(("Amendment 1 check", "Validation 2.4")):
            continue
        c = load(job)
        path = DATA / "graphs" / f"{c['graph_job_id']}.pt"
        g = Graph.from_pt(str(path))
        sites, values = g.active_features.cpu().numpy(), g.activation_values.float().cpu().numpy()
        at: dict[tuple[int, int], dict[int, float]] = {}
        for (layer, pos, f), v in zip(sites.tolist(), values.tolist()):
            at.setdefault((layer, pos), {})[f] = v
        applied = [AppliedIntervention(intervention=FeatureIntervention(layer=f["layer"], position=f["position"], feature=f["feature"],
                                                                        op="set", value=f["activation"]), original_activation=f["activation"], location="")
                   for f in c["features"]]
        n_pos = len(c["input_tokens"])
        plans, q, note = pick_circuit_controls(applied, lambda a, b: at.get((a, b), {}), 10, 0, range(1, n_pos), range(int(sites[:, 0].max()) + 1))
        token = c["target"]["token_id"]
        rk = ranks(path, token)
        high = [sum(rk.get((i.layer, i.position, i.feature), (10**6, 0))[0] <= 50 for i in p.interventions) for p in plans]
        print(f"   {prompt}: {len(plans)} sets of {len(applied)}; {q.within_half:.0%} within 50% of the value, {q.same_layer:.0%} same layer, "
              f"{q.total_activation:.0%} of the total; from the graph's top 50 in each set: {min(high)} to {max(high)} {note or ''}")


if __name__ == "__main__":
    main()
