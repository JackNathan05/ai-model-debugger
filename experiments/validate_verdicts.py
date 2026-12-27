"""Phase 2.4 on the real model: approve suggested tests through the running API and print their verdicts.

Uses the saved "Validation" experiments (their graphs and circuits), so only the tests themselves run.
Approving is normally the user's click; this script does it for its own validation experiments only.

    python experiments/validate_verdicts.py suggest            # list what would run; needs no model
    python experiments/validate_verdicts.py run needed swap    # approve and wait, one test per template and prompt
    python experiments/validate_verdicts.py summary            # all verdicts so far, saved to results/
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
API = "http://127.0.0.1:8000/api"
OUT = Path(__file__).parent / "results" / "verdicts_qwen3-0.6b.json"


def call(method: str, path: str, body: dict | None = None) -> dict | list:
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path}: {e.code} {e.read().decode()[:400]}")


def wait(job: str) -> dict:
    while (j := call("GET", f"/jobs/{job}"))["status"] in ("queued", "running"):
        time.sleep(2)
    return j


def experiments() -> list[tuple[dict, str]]:
    """Validation experiments on Qwen with a circuit, and the graph that circuit came from."""
    out = []
    for e in call("GET", "/experiments?limit=200"):
        if not (e.get("title") or "").startswith("Validation") or not e["load"]["model_id"].startswith("qwen"):
            continue
        jobs = call("GET", f"/experiments/{e['id']}")["jobs"]
        if any(j["job_type"] == "circuit" and j["status"] == "succeeded" for j in jobs):
            out.append((e, next(j["job_id"] for j in reversed(jobs) if j["job_type"] == "attribute" and j["status"] == "succeeded")))
    return out


def line(p: dict) -> str:
    v = p.get("verdict")
    return f"  [{p['spec']['template']}] {p['spec']['hypothesis']}\n      {p['state']}" + (
        f": {v['label']}. {' '.join(v['reasons'])}" + (f" !! {v['against_graph']}" if v["against_graph"] else "") if v else "")


def main() -> None:
    what, wanted = (sys.argv[1] if len(sys.argv) > 1 else "summary"), sys.argv[2:]
    rows = []
    for e, graph in experiments():
        print(f"\n{e['prompt']}  ({e['id'][:8]})")
        if what == "suggest":
            job = call("POST", f"/experiments/{e['id']}/jobs", {"params": {"kind": "suggest", "prompt": e["prompt"], "graph_job_id": graph}})
            done = wait(job["job_id"])
            if done["status"] != "succeeded":
                print("  search failed:", done["error"])
                continue
            for n in call("POST", f"/experiments/{e['id']}/plans", {"suggest_job_id": job["job_id"]})["notes"]:
                print("  note:", n)
        plans = call("GET", f"/experiments/{e['id']}/plans")["plans"]
        if what == "run":
            for t in wanted:
                p = next((p for p in plans if p["spec"]["template"] == t and p["state"] == "suggested"), None)
                if p is None:
                    continue
                t0 = time.time()
                call("POST", f"/plans/{p['id']}/approve", {"fingerprint": p["fingerprint"]})
                while (p := next(x for x in call("GET", f"/experiments/{e['id']}/plans")["plans"] if x["id"] == p["id"]))["state"] in (
                        "queued", "running"):
                    time.sleep(3)
                print(line(p), f"\n      {time.time() - t0:.0f} s", flush=True)
            continue
        for p in plans:
            print(line(p))
            if p["state"] in ("done", "failed") and p["status"] == "approved":
                rows.append({"prompt": e["prompt"], "template": p["spec"]["template"], "hypothesis": p["spec"]["hypothesis"],
                             "prediction": p["spec"]["prediction"]["text"], "outcome": p["outcome"], "verdict": p["verdict"]})
    if what == "summary":
        OUT.write_text(json.dumps({"written": datetime.now(timezone.utc).isoformat(), "experiments": rows}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\n{len(rows)} finished experiments saved to {OUT.name}")


if __name__ == "__main__":
    main()
