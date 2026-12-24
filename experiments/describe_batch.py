"""Phase 2.1: describe and test about 30 features, to check ADR-007's provisional cut-offs on more
than the six they were set on.

    python experiments/describe_batch.py collect    # needs the GPU worker; one pass for all candidates
    python experiments/describe_batch.py describe   # about 60 Claude calls; can be re-run to resume
    python experiments/describe_batch.py redo       # what fixed the first run, see redo()
    python experiments/describe_batch.py report     # no model, no GPU

Which features (fixed before seeing any result), leaving out already described ones and those with
fewer than 100 firings on the corpus:
  graph   from the newest saved attribution graph of each prompt, strongest edges first, one prompt
          after another
  random  uniformly from the whole dictionary (seed 0)
24 candidates of each are collected; the first 15 of each with at least 15 strong texts are used.
Do not run "describe" while the API is running: the API would not see the new descriptions.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from aimd.contracts import CollectFiringsParams, FeatureRef, JobRequest, LoadConfig
from aimd.dictionary import evidence
from aimd.dictionary.label import check_description, label_feature
from aimd.dictionary.store import DictionaryStore
from aimd.registry import load_registry

SET = "qwen3-0.6b-plt-lowl0"
WORKER = "http://127.0.0.1:8001"
ROOT = Path(__file__).resolve().parents[1]
CANDIDATES, USED, MIN_FIRINGS, MIN_STRONG_TEXTS = 24, 15, 100, 15
PICKS = ROOT / "experiments" / "results" / "describe_batch_features.json"
OUT = ROOT / "experiments" / "results" / "describe_batch.json"
TC = load_registry().transcoder_set(SET)
STORE = DictionaryStore.for_set(SET, TC.revision)


def candidates() -> dict[str, list[tuple[int, int]]]:
    least = MIN_FIRINGS / STORE.corpus_tokens()
    done = {(d["layer"], d["feature"]) for d in STORE.all_labels()}
    ok: list[tuple[int, int]] = []
    for layer in STORE.layers():
        t = pq.read_table(STORE.dir / f"stats_{layer}.parquet", columns=["feature", "frequency"],
                          filters=[("frequency", ">=", least)])
        ok += [(layer, f) for f in sorted(t.column("feature").to_pylist()) if (layer, f) not in done]
    allowed = set(ok)

    newest: dict[str, tuple[float, dict]] = {}
    for p in (ROOT / "data" / "results").glob("*.json"):
        if p.stem.count("."):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        r = r.get("result", r)
        if r.get("kind") == "attribute":
            prompt, at = "".join(r["input_tokens"]), p.stat().st_mtime
            if at > newest.get(prompt, (0, None))[0]:
                newest[prompt] = (at, r)
    ranked = []
    for prompt in sorted(newest):
        r = newest[prompt][1]
        nodes = {n["id"]: (n["layer"], n["feature"]) for n in r["nodes"] if n["kind"] == "feature"}
        weight: Counter = Counter()
        for e in r["edges"]:
            for end in (e["source"], e["target"]):
                if nodes.get(end) in allowed:
                    weight[nodes[end]] = max(weight[nodes[end]], abs(e["weight"]))
        ranked.append([k for k, _ in weight.most_common()])
    graph: list[tuple[int, int]] = []
    while len(graph) < CANDIDATES and any(ranked):
        for r in ranked:
            while r and r[0] in graph:
                r.pop(0)
            if r and len(graph) < CANDIDATES:
                graph.append(r.pop(0))
    rest = [k for k in ok if k not in graph]
    print(f"{len(ok):,} eligible features; {len(newest)} prompts")
    return {"graph": graph, "random": random.Random(0).sample(rest, CANDIDATES)}


def collect() -> None:
    cand = candidates()
    contexts = pq.read_table(STORE.dir / "contexts.parquet", columns=["context", "token_ids"]).sort_by("context")
    todo = [k for g in cand.values() for k in g if evidence.load(STORE, *k) is None]
    http = httpx.Client(base_url=WORKER, timeout=120)
    if todo:
        req = JobRequest(experiment_id="dictionary",
                         load=LoadConfig(model_id=TC.model_id, transcoder_set_id=SET, lazy_encoder=True, lazy_decoder=True),
                         params=CollectFiringsParams(features=[FeatureRef(layer=a, feature=b) for a, b in todo],
                                                     contexts=contexts.column("token_ids").to_pylist()))
        t0 = time.perf_counter()
        r = http.post("/jobs", content=req.model_dump_json(), headers={"content-type": "application/json"})
        r.raise_for_status()
        job = r.json()
        while job["status"] in ("queued", "running"):
            time.sleep(2)
            job = http.get(f"/jobs/{job['job_id']}").json()
        print(f"{len(todo)} features: {job['status']} in {time.perf_counter() - t0:.0f} s", job.get("error") or "")
        if job["status"] != "succeeded":
            raise SystemExit(1)
        for f in http.get(f"/jobs/{job['job_id']}/result").json()["features"]:
            evidence.save(STORE, f["layer"], f["feature"], f["firings"],
                          {"job_id": job["job_id"], "finished_at": job.get("finished_at"), "repro": job.get("repro")})
    picks = []
    for group, keys in cand.items():
        good = []
        for k in keys:
            firings = evidence.load(STORE, *k)
            top = max(a for _, _, a in firings)
            n = len({c for c, _, a in firings if evidence.band(a, top) == "strong"})
            if n >= MIN_STRONG_TEXTS:
                good.append(k)
        print(f"{group}: {len(good)} of {len(keys)} have at least {MIN_STRONG_TEXTS} strong texts")
        picks += [{"group": group, "layer": a, "feature": b} for a, b in good[:USED]]
    PICKS.write_text(json.dumps(picks, indent=1), encoding="utf-8")
    print(len(picks), "features chosen")


def redo() -> None:
    """Six features fire somewhere in every text. The first run had no silent texts for them, so their
    tests meant nothing (fixed in evidence.take_silent). Mark those tests as such, describe and test again."""
    for p in json.loads(PICKS.read_text(encoding="utf-8")):
        k = (p["layer"], p["feature"])
        d = STORE.descriptions(*k)[0]
        c = d["check"]
        if c["status"] == "too_few" or sum(c["groups"][g]["total"] for g in ("random", "same_token")) >= evidence.MIN_STRONG:
            continue
        STORE.append_check({"label_id": d["id"], "layer": k[0], "feature": k[1], "prompt_version": c["prompt_version"],
                            "cutoffs": c["cutoffs"], "status": "too_few", "reasons": [], "balanced_accuracy": None,
                            "groups": {}, "items": [], "voids": c["id"]})
        print(f"L{k[0]}:{k[1]}: test voided, was {c['status']} {c['balanced_accuracy']}")
    describe()


def describe() -> None:
    def run(p: dict) -> None:
        k = (p["layer"], p["feature"])
        try:
            old = STORE.descriptions(*k)
            keep = bool(old) and not (old[0]["check"] or {}).get("voids")
            d = old[0] if keep else label_feature(STORE, *k)
            if not (keep and old[0]["check"]):
                check_description(STORE, *k, d["id"])
        except Exception as exc:  # noqa: BLE001 - report it and carry on; a re-run resumes
            print(f"L{k[0]}:{k[1]} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            return
        print(f"L{k[0]}:{k[1]} done", flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, json.loads(PICKS.read_text(encoding="utf-8"))))


def report() -> None:
    rng = random.Random(0)
    rows = []
    for p in json.loads(PICKS.read_text(encoding="utf-8")):
        d = STORE.descriptions(p["layer"], p["feature"])[0]
        c = d["check"]
        row = {**p, "label": d["label"], "confidence": d["confidence"], "several_meanings": d["several_meanings"],
               "frequency": STORE.stats(p["layer"], p["feature"])["frequency"],
               "status": c["status"], "reasons": c["reasons"], "accuracy": c["balanced_accuracy"], "groups": c["groups"]}
        # How firm is the status? Redraw the test texts within each group 1,000 times.
        by = {k: [i for i in c["items"] if i["kind"] == k] for k in evidence.GROUPS}
        same = Counter(evidence.score([i for g in by.values() if g for i in rng.choices(g, k=len(g))])["status"]
                       for _ in range(1000))
        row["same_status"] = same[c["status"]] / 1000
        rows.append(row)
    for r in sorted(rows, key=lambda r: -r["accuracy"]):
        g = " ".join(f"{v['picked']}/{v['total']}" for v in r["groups"].values())
        print(f"{r['group']:6} L{r['layer']}:{r['feature']:<7} {r['accuracy']:.2f} {r['status']:13} {r['same_status']:.0%} "
              f"[{g}] {r['confidence']:6} {'multi' if r['several_meanings'] else '     '} {r['label'][:70]}")
    for name in ("graph", "random", None):
        some = [r for r in rows if name in (None, r["group"])]
        print(name or "all", len(some), dict(Counter(r["status"] for r in some)),
              f"mean {sum(r['accuracy'] for r in some) / len(some):.2f}",
              "reasons", dict(Counter(x for r in some for x in r["reasons"])))
    for key in ("confidence", "several_meanings"):
        for v in sorted({r[key] for r in rows}, key=str):
            some = [r["accuracy"] for r in rows if r[key] == v]
            print(f"{key}={v}: {len(some)}, mean {sum(some) / len(some):.2f}")
    print(f"status unchanged in {sum(r['same_status'] for r in rows) / len(rows):.0%} of redraws")
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"collect": collect, "describe": describe, "redo": redo, "report": report}[sys.argv[1]]()
