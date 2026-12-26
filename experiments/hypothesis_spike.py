"""Phase 2.3 (DG 2.3): what would automatically proposed experiments look like, and can they be tested?

Reads saved graphs and saved intervention results only: no model and no GPU.
For each validation prompt it takes the 20 features with the most throughput (ADR-008) and asks:
  1. Does a single-feature test have the 10 close controls that evidence level 2 needs (ADR-004)?
  2. How many "A contributes to B" pairs does the graph contain?
  3. Is the feature's effect on the output direct, or through other features?
Then, for every saved single-feature test: how it ended, and whether the features the graph says it feeds
are in the list of changed features that the test recorded.

    python experiments/hypothesis_spike.py
"""
from __future__ import annotations

import gc
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch

from aimd.contracts import TokenProb
from aimd.worker.circuits import CircuitGraph, influence, traceable

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROMPTS = ("Validation 1: yen", "Validation 2: Spanish", "Validation 3: basketball", "Validation 4: Paris")
SIZE, CONTROLS = 20, 10


def result(job_id: str) -> dict:
    path = next(p for p in DATA.rglob(f"{job_id}.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def load_graph(job_id: str, targets: list[dict]) -> tuple[CircuitGraph, np.ndarray, np.ndarray]:
    d = torch.load(DATA / "graphs" / f"{job_id}.pt", map_location="cpu", weights_only=False)
    active, values, sel = d["active_features"].numpy(), d["activation_values"].float().numpy(), d["selected_features"].numpy()
    a = d["adjacency_matrix"].float().numpy()
    n_pos = len(d["input_tokens"])
    g = CircuitGraph(adjacency=a, features=active[sel], activations=values[sel],
                     n_errors=a.shape[0] - len(sel) - n_pos - len(targets), n_pos=n_pos,
                     targets=[TokenProb(**t) for t in targets])
    return g, active, values


def main() -> None:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    title = dict(db.execute("select id, title from experiments"))
    out: dict = {"graphs": [], "tests": []}
    graphs: dict[str, str] = {}
    for exp, job in db.execute("select experiment_id, job_id from jobs where job_type='attribute' and status='succeeded' order by created_at"):
        graphs[exp] = job
    for exp, job in graphs.items():
        if title[exp] not in PROMPTS:
            continue
        g, active, values = load_graph(job, result(job)["logit_targets"])
        o = g.output(None)
        inf = influence(g, o)
        through = (inf * traceable(g))[: g.nf]
        top = np.argsort(-through)[:SIZE]
        rows = []
        for i in top:
            layer, pos, f = g.features[i]
            v = g.activations[i]
            same = (active[:, 0] == layer) & (active[:, 1] >= 1) & ~((active[:, 1] == pos) & (active[:, 2] == f))
            n = int((same & (values >= v / 2) & (values <= v * 1.5)).sum())
            direct = g.weights[o, i] / max(inf[i], 1e-12)
            rows.append({"feature": f"L{layer}:P{pos}:{f}", "close_controls": n, "direct_share": float(direct)})
        w = g.weights[np.ix_(top, top)]
        children = g.weights[: g.nf, :][:, top]
        out["graphs"].append({
            "prompt": title[exp], "graph": job, "features": g.nf, "testable": sum(r["close_controls"] >= CONTROLS for r in rows),
            "mostly_direct": sum(r["direct_share"] >= 0.5 for r in rows),
            "pairs_any": int((w > 0).sum()), "pairs_5pct": int((w >= 0.05).sum()), "pairs_all_graph_5pct": int((g.weights[: g.nf, : g.nf] >= 0.05).sum()),
            "strongest_input_share": float(children.max()), "rows": rows})
        r = out["graphs"][-1]
        print(f"{r['prompt']}: {g.nf} features; of the top {SIZE}, {r['testable']} have {CONTROLS}+ close controls, {r['mostly_direct']} act mostly directly; "
              f"pairs inside the top {SIZE}: {r['pairs_any']} linked, {r['pairs_5pct']} supply 5%+ of B's input ({r['pairs_all_graph_5pct']} such pairs in the whole graph)")
        print("   controls:", sorted(x["close_controls"] for x in rows), "direct shares:", [round(x["direct_share"], 2) for x in rows])
        del g, active, values
        gc.collect()

    seen = set()
    for exp, job in db.execute("select experiment_id, job_id from jobs where job_type='intervene' and status='succeeded' order by created_at desc"):
        d = result(job)
        ivs, ev = d.get("interventions") or [], d.get("evidence")
        if len(ivs) != 1 or not ev or ivs[0].get("op") != "suppress":
            continue
        iv = ivs[0]
        node = f"f:L{iv['layer']}:P{iv['position']}:{iv['feature']}"
        if node in seen or exp not in graphs:
            continue
        run = next((r for r in d["runs"] if r["mode"] == "free"), None)
        frozen = next((r for r in d["runs"] if r["mode"] == "frozen"), None)
        if run is None or frozen is None:
            continue
        seen.add(node)
        edges = [e for e in result(graphs[exp])["edges"] if e["source"] == node and e["target"].startswith("f:")]
        kids = [e for e in sorted(edges, key=lambda e: -abs(e["weight"]))[:5]]
        hits = {}
        for r in (run, frozen):
            changed = {f"f:L{c['layer']}:P{c['position']}:{c['feature']}": c["after"] - c["before"] for c in r["changed_features"]}
            hits[r["mode"]] = (sum(e["target"] in changed for e in kids),
                               sum(e["target"] in changed and (changed[e["target"]] < 0) == (e["weight"] > 0) for e in kids))
        row = {"feature": node, "target": d["target_token"]["token"], "delta": run["delta_target_prob"], "level": ev["level"], "direction": ev["graph_direction"],
               "beaten": ev["controls_beaten"], "run": ev["controls_run"], "children": len(kids), "found_right_way": hits}
        out["tests"].append(row)
        print(row)
    (ROOT / "experiments/results/hypothesis_spike.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
