"""Phase 2.1: do descriptions written from strong, medium and silent texts (prompt v3) test better than
ones written from the 10 strongest texts (v2)? Runs through the real API, so it also checks the flow.

    python experiments/describe_compare.py [--api http://127.0.0.1:8000] [--features 18:33190,...]

Needs the API and a GPU worker. Makes 3 Claude calls per feature: test the newest saved v1/v2
description, write a v3 one, test it. The new descriptions and tests are saved in the dictionary.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

DEFAULT = "17:109547,20:60979,23:102211,24:148858,16:121007,18:33190"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--set", default="qwen3-0.6b-plt-lowl0")
    ap.add_argument("--features", default=DEFAULT)
    args = ap.parse_args()
    http = httpx.Client(base_url=f"{args.api}/api/dictionary/{args.set}/features", timeout=300)

    def call(method: str, path: str) -> dict:
        r = http.request(method, path)
        if r.status_code >= 400:
            raise SystemExit(f"{method} {path}: {r.status_code} {r.text}")
        return r.json()

    feats = [f.replace(":", "/") for f in args.features.split(",")]
    for f in feats:
        t0, s = time.perf_counter(), call("POST", f"/{f}/firings")
        while s["status"] in ("queued", "running"):
            time.sleep(1)
            s = call("GET", f"/{f}/firings")
        print(f"{f}: firings {s['status']} in {time.perf_counter() - t0:.0f} s {s.get('error', '')}", flush=True)
        if s["status"] != "ready":
            raise SystemExit(1)

    def run(f: str) -> dict:
        old = next(d for d in call("GET", f"/{f}")["descriptions"] if d.get("prompt_version") in ("v1", "v2"))
        new = call("POST", f"/{f}/label")
        return {"feature": f.replace("/", ":"), **{k: call("POST", f"/{f}/descriptions/{d['id']}/test")
                                                   for k, d in (("old", old), ("new", new))}}

    with ThreadPoolExecutor(3) as ex:
        rows = list(ex.map(run, feats))
    for r in rows:
        for k in ("old", "new"):
            d, c = r[k], r[k]["check"]
            g = {n: f"{v['picked']}/{v['total']}" for n, v in c["groups"].items()}
            print(f"L{r['feature']:<10} {k} {c['balanced_accuracy']} {c['status']:<13} {g} [{d['confidence']}] {d['label']}")
    out = Path(__file__).parent / "results" / "describe_compare.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
