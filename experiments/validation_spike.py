"""Phase 2.4 (DG 2.4): how would verdict rules behave on the tests already saved?

Reads saved intervention results only: no model and no GPU.
  1. Does the answer depend on the attention mode?
  2. How often do matched controls cross the effect threshold themselves?
  3. How many close controls exist: enough for a second, separate set of 10?
  4. Do single features add up to what their group does? (Gemma 2 2B, Dallas)
  5. What verdict would each distinct test get?

    python experiments/validation_spike.py
"""
from __future__ import annotations

import json
import sqlite3
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EFFECT, NEED = 0.05, 10


def rows(kind: str) -> list[tuple[str, str, str, dict]]:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    out = []
    for job, prompt, load in db.execute(
            "select j.job_id, e.prompt, e.load_config from jobs j join experiments e on e.id = j.experiment_id "
            "where j.job_type = ? and j.status = 'succeeded' order by j.created_at", (kind,)):
        path = DATA / "results" / f"{job}.json"
        if path.exists():
            out.append((job, prompt, json.loads(load)["model_id"], json.loads(path.read_text(encoding="utf-8"))))
    return out


def newest_graphs() -> dict[str, str]:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    found = {}
    for job, title, load in db.execute(
            "select j.job_id, e.title, e.load_config from jobs j join experiments e on e.id = j.experiment_id "
            "where j.job_type = 'attribute' and j.status = 'succeeded' and e.title like 'Validation _:%' order by j.created_at"):
        found[f"{title.split(': ')[1]} ({json.loads(load)['model_id'].split('-')[0]})"] = job
    return found


def close_controls(path: Path) -> list[int]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    active, values = d["active_features"].numpy(), d["activation_values"].float().numpy()
    sel, a = d["selected_features"].numpy(), d["adjacency_matrix"].float().numpy()
    n = len(sel)
    probs = np.zeros(a.shape[0], dtype=np.float32)
    k = len(d["logit_probabilities"]) if "logit_probabilities" in d else 1
    probs[-k:] = 1 / k
    # Influence as in circuit-tracer: incoming edges by size, normalised, followed back from the output.
    w = np.abs(a)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-10)
    total, step = np.zeros_like(probs), probs
    for _ in range(200):
        step = step @ w
        if not step.any():
            break
        total += step
    out = []
    for i in np.argsort(-total[:n])[:20]:
        layer, pos, feature = active[sel[i]]
        v = values[sel[i]]
        near = (active[:, 0] == layer) & (active[:, 1] > 0) & (values >= v * .5) & (values <= v * 1.5)
        out.append(int(near.sum()) - 1)
    return out


def main() -> None:
    graphs = newest_graphs()
    saved = rows("intervene")
    tests: dict[tuple, tuple] = {}
    for job, prompt, model, r in saved:
        if not r.get("runs") or not r.get("applied"):
            continue
        change = tuple(sorted((a["intervention"]["layer"], a["intervention"]["position"], a["intervention"]["feature"],
                               round(a["intervention"]["value"], 2)) for a in r["applied"]))
        key = (model, prompt, r["target_token"]["token_id"], change)
        old = tests.get(key)
        if old is None or len(r.get("controls") or []) >= len(old[3].get("controls") or []):
            tests[key] = (job, prompt, model, r)
    print(f"{len(saved)} saved interventions, {len(tests)} distinct tests; by model {Counter(t[2] for t in tests.values())}")

    both = []
    for _, prompt, model, r in tests.values():
        m = {x["mode"]: x["delta_target_prob"] for x in r["runs"]}
        if len(m) == 2:
            both.append((prompt, model, r, m["frozen"], m["free"]))
    big = [b for b in both if max(abs(b[3]), abs(b[4])) >= EFFECT]
    flips = [b for b in big if (abs(b[3]) >= EFFECT) != (abs(b[4]) >= EFFECT)]
    signs = [b for b in big if b[3] * b[4] < 0]
    print(f"\n1. Both modes ran in {len(both)} tests; {len(big)} reach {EFFECT} in at least one.")
    print(f"   Only one mode reaches it: {len(flips)}. Opposite directions: {len(signs)}.")
    for p, model, r, a, b in flips + [s for s in signs if s not in flips]:
        print(f"     {model} {p[:48]!r} {len(r['applied'])} features: fixed {a:+.3f}, free {b:+.3f}")
    print("   free/fixed size, median:", round(st.median(abs(b[4]) / abs(b[3]) for b in big if b[3]), 2))

    single = [(t, c) for t in tests.values() if len(t[3]["applied"]) == 1 for c in t[3].get("controls") or []]
    hits = sum(abs(c["delta_target_prob"]) >= EFFECT for _, c in single)
    kls = sum(c["kl_divergence"] >= 0.01 for _, c in single)
    print(f"\n2. Single-feature controls: {hits} of {len(single)} move the target by {EFFECT} or more; {kls} reach KL 0.01.")
    base = [t[3]["runs"][0]["target_prob_before"] for t in tests.values()]
    print(f"   Target probability before the change: {min(base):.2f} to {max(base):.2f}")

    # Take each control as if it were the tested feature and the rest of its set as its controls.
    n = passes = falls = 0
    for t in tests.values():
        c = [x["delta_target_prob"] for x in t[3].get("controls") or []]
        if len(t[3]["applied"]) != 1 or len(c) < NEED:
            continue
        for i, x in enumerate(c):
            n += 1
            falls += x <= -EFFECT
            passes += x <= -EFFECT and all(abs(x) > abs(y) for j, y in enumerate(c) if j != i)
    print(f"   Random features that would pass the first test (9 controls each): {passes} of {n}; fall by {EFFECT}: {falls}")

    print("\n3. Close controls for the 20 features with the most throughput in each graph (same layer, within 50%)")
    counts = []
    for title, job in graphs.items():
        path = next(DATA.rglob(f"{job}.pt"), None)
        if path is None:
            continue
        k = close_controls(path)
        counts += k
        print(f"   {title:<24} at least 10: {sum(x >= 10 for x in k)}, at least 20: {sum(x >= 20 for x in k)} of {len(k)}")
    print(f"   all: at least 10: {sum(x >= 10 for x in counts)}, at least 20: {sum(x >= 20 for x in counts)} of {len(counts)}")

    d = json.loads((ROOT / "experiments/results/dallas_austin_gemma-2-2b.json").read_text(encoding="utf-8"))["evidence"]
    print("\n4. Group against the sum of its features switched off one at a time")
    for g in ("capital", "state", "Texas", "Say a capital"):
        parts = [v["delta"] for k, v in d.items() if k.startswith(g + ": ")]
        print(f"   {g:<14} together {d[g]['delta']:+.3f}, sum of singles {sum(parts):+.3f}, largest single {min(parts):+.3f}")

    print("\n5. Draft verdicts for 'this is needed for the output' (attention free, first test only)")
    out = Counter()
    for _, prompt, model, r in tests.values():
        if any(a["intervention"]["value"] > 0 for a in r["applied"]) or not r.get("controls"):
            continue
        m = {x["mode"]: x["delta_target_prob"] for x in r["runs"]}
        if "free" not in m:
            continue
        c = [abs(x["delta_target_prob"]) for x in r["controls"]]
        falls, beats = m["free"] <= -EFFECT, sum(abs(m["free"]) > x for x in c)
        if falls and len(c) >= NEED and beats == len(c):
            v = "passes the first test"
        elif falls and len(c) >= NEED:
            v = "partial: falls, but a control does as much"
        elif falls:
            v = "partial: falls, too few controls"
        elif m.get("frozen", 0) <= -EFFECT:
            v = "inconclusive: only with attention fixed"
        else:
            v = "not supported"
        out[(model, "one feature" if len(r["applied"]) == 1 else "several", v)] += 1
    for k, v in sorted(out.items()):
        print(f"   {v:>3}  {' | '.join(k)}")
    print("   (The tests were picked by hand, so these are not rates to expect.)")


if __name__ == "__main__":
    main()
