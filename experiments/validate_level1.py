"""Level 1 validation and benchmarks (PRD Phase 1.6), through the public API only.

For each reference prompt it runs the whole manual workflow the way the UI does:
generate -> capture activations -> extract features -> attribution graph -> graph navigation ->
intervention (top graph input, suppressed, both attention modes, 10 matched controls) ->
reproduce -> reopen the experiment -> report and export.

It also checks:
- determinism: the same prompt run twice gives identical output, features and graph;
- failure isolation: an invalid intervention fails cleanly and the next job matches a clean run.

Results go to experiments/results/level1_validation_<model>.json. Needs the API (and a worker)
running; nothing here touches the backend's code or storage directly.

    python experiments/validate_level1.py                 # all prompts, Qwen3 0.6B (local GPU)
    python experiments/validate_level1.py --quick         # first prompt only, no repeat
    python experiments/validate_level1.py --model gemma   # reference run: Gemma 2 2B (rented GPU,
                                                          # see docs/gcp-gemma-runbook.md)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000/api"
GEN = {"max_new_tokens": 8, "temperature": 0.0, "top_p": 1.0, "seed": 0}

# (prompt, expected top next token, kind). Two-hop prompts are the Dallas-style shape (ADR-001 Amendment 1).
SHARED_PROMPTS = [
    ("Fact: the currency of the country containing Tokyo is the", " yen", "two-hop"),
    ("Fact: the language spoken in the country whose capital is Madrid is", " Spanish", "two-hop"),
    ("Fact: Michael Jordan plays the sport of", " basketball", "one-hop"),
    ("The capital of France is", " Paris", "one-hop"),
]
DALLAS = ("Fact: the capital of the state containing Dallas is", " Austin", "two-hop")

# Model profiles. Gemma runs in float32 (its native dtype, as in circuit-tracer's reference graphs);
# that needs a 16-24 GB GPU, so it runs on a rented worker.
PROFILES = {
    "qwen": {"load": {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0", "dtype": "float32",
                      "lazy_encoder": True, "lazy_decoder": True, "offload": "none"},
             "prompts": SHARED_PROMPTS},
    "gemma": {"load": {"model_id": "gemma-2-2b", "transcoder_set_id": "gemma-scope-plt-16k", "dtype": "float32",
                       "lazy_encoder": True, "lazy_decoder": True, "offload": "none"},
              "prompts": [DALLAS, *SHARED_PROMPTS]},
}
LOAD: dict = PROFILES["qwen"]["load"]
PROMPTS: list = PROFILES["qwen"]["prompts"]

c = httpx.Client(timeout=120, trust_env=False)


def call(method: str, path: str, **kw) -> httpx.Response:
    r = c.request(method, API + path, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:400]}")
    return r


def run_job(exp_id: str, params: dict) -> tuple[dict, dict, float]:
    """Submit, wait, fetch. Returns (job info, result, wall seconds)."""
    t0 = time.time()
    job = call("POST", f"/experiments/{exp_id}/jobs", json={"params": params}).json()
    return finish(job["job_id"], t0)


def finish(job_id: str, t0: float) -> tuple[dict, dict, float]:
    while True:
        info = call("GET", f"/jobs/{job_id}").json()
        if info["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(1.0)
    wall = time.time() - t0
    if info["status"] != "succeeded":
        return info, {}, wall
    return info, call("GET", f"/jobs/{job_id}/result").json(), wall


def peak_gb(info: dict) -> float | None:
    msg = info.get("message") or ""
    if "peak GPU" in msg:
        try:
            return float(msg.split("peak GPU")[1].split("GB")[0])
        except ValueError:
            return None
    return None


def bench(name: str, info: dict, wall: float, out: dict) -> None:
    out.setdefault("timings", []).append({"step": name, "status": info["status"], "wall_s": round(wall, 1),
                                          "peak_gpu_gb": peak_gb(info), "worker_message": info.get("message")})
    print(f"   {name:<22} {info['status']:<9} {wall:6.1f}s  {info.get('message') or ''}")


def top_feature_input(graph: dict, target_id: int) -> dict | None:
    """The feature with the largest positive edge into the target logit."""
    logit = f"l:{target_id}"
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    best = None
    for e in graph.get("edges", []):
        if e["target"] == logit and e["source"].startswith("f:") and e["weight"] > 0:
            if best is None or e["weight"] > best[1]:
                best = (e["source"], e["weight"])
    if best is None:
        return None
    n = nodes.get(best[0], {})
    return {"node": best[0], "layer": n.get("layer"), "position": n.get("position"),
            "feature": n.get("feature"), "edge_weight": best[1]}


def investigate(prompt: str, expected: str, kind: str, title: str) -> dict:
    rec: dict = {"prompt": prompt, "expected": expected, "kind": kind, "checks": {}}
    chk = rec["checks"]
    print(f"\n== {title}: {prompt!r}")
    exp = call("POST", "/experiments", json={"title": title, "prompt": prompt, "load": LOAD}).json()
    rec["experiment_id"] = exp["id"]

    # 1-2. load model + generate
    info, gen, wall = run_job(exp["id"], {"kind": "generate", "prompt": prompt, "generation": GEN})
    bench("generate", info, wall, rec)
    chk["model_loading"] = info["status"] == "succeeded"
    if not gen:
        return rec
    top = gen["next_token_top_k"][0]
    rec["top_token"], rec["top_prob"] = top["token"], top["prob"]
    rec["output_text"] = gen.get("output_text")
    chk["expected_top_token"] = top["token"] == expected
    target_id = top["token_id"]

    # 3. activations
    info, _, wall = run_job(exp["id"], {"kind": "capture_activations", "prompt": prompt})
    bench("capture_activations", info, wall, rec)
    acts_ok = info["status"] == "succeeded"
    if acts_ok:
        a = call("GET", f"/jobs/{info['job_id']}/activations", params={"component": "resid_pre", "layer": 10}).json()
        acts_ok = bool(a)
    chk["activation_extraction"] = acts_ok

    # 4. features
    info, feats, wall = run_job(exp["id"], {"kind": "extract_features", "prompt": prompt})
    bench("extract_features", info, wall, rec)
    chk["feature_extraction"] = bool(feats) and len(feats.get("features", [])) > 0
    rec["active_features"] = len(feats.get("features", []))

    # 5. attribution graph for the top token
    info, graph, wall = run_job(exp["id"], {"kind": "attribute", "prompt": prompt, "target_token_ids": [target_id]})
    bench("attribute", info, wall, rec)
    chk["attribution_graph"] = bool(graph) and len(graph.get("nodes", [])) > 0
    if not graph:
        return rec
    rec["graph_size"] = {"nodes": len(graph["nodes"]), "edges": len(graph["edges"])}
    graph_job = info["job_id"]

    # 6. graph navigation: hidden connections of the strongest input
    feat = top_feature_input(graph, target_id)
    rec["top_graph_input"] = feat
    nav_ok = False
    if feat:
        t0 = time.time()
        nb = call("GET", f"/jobs/{graph_job}/graph/neighbours", params={"node": feat["node"], "direction": "in"}).json()
        rec.setdefault("timings", []).append({"step": "graph_neighbours", "status": "succeeded",
                                              "wall_s": round(time.time() - t0, 2)})
        nav_ok = isinstance(nb, dict)
    chk["graph_navigation"] = nav_ok
    if not feat:
        return rec

    # 7-8. intervention + comparison
    iv = {"kind": "intervene", "prompt": prompt, "modes": ["frozen", "free"], "controls": 10,
          "target_token_id": target_id,
          "interventions": [{"layer": feat["layer"], "position": feat["position"], "feature": feat["feature"],
                             "op": "suppress", "value": 0.0}]}
    info, res, wall = run_job(exp["id"], iv)
    bench("intervene (2 modes, 10 controls)", info, wall, rec)
    chk["intervention_execution"] = bool(res)
    if res:
        runs = {r["mode"]: r for r in res["runs"]}
        rec["intervention"] = {
            "feature": f"L{feat['layer']}:{feat['feature']} @ {feat['position']}",
            "frozen": [runs["frozen"]["target_prob_before"], runs["frozen"]["target_prob_after"]],
            "free": [runs["free"]["target_prob_before"], runs["free"]["target_prob_after"]],
            "evidence_level": res["evidence"]["level"], "graph_direction": res["evidence"]["graph_direction"],
            "controls_beaten": res["evidence"]["controls_beaten"], "controls_run": res["evidence"]["controls_run"]}
        chk["output_comparison"] = all(k in r for r in res["runs"] for k in ("baseline_top_k", "modified_top_k",
                                                                             "kl_divergence"))
        # reproduce
        t0 = time.time()
        rj = call("POST", f"/jobs/{info['job_id']}/reproduce").json()
        rinfo, rres, rwall = finish(rj["job_id"], t0)
        bench("reproduce", rinfo, rwall, rec)
        repro = (rres or {}).get("reproduction") or {}
        rec["reproduction"] = repro
        chk["intervention_reproducible"] = bool(repro.get("matches"))

    # persistence: reopen, every job listed and results identical on a second read
    detail = call("GET", f"/experiments/{exp['id']}").json()
    statuses = [j["status"] for j in detail["jobs"]]
    same = all(call("GET", f"/jobs/{j['job_id']}/result").json() == call("GET", f"/jobs/{j['job_id']}/result").json()
               for j in detail["jobs"] if j["status"] == "succeeded" and j["job_type"] != "intervene")
    chk["experiment_persistence"] = all(s == "succeeded" for s in statuses) and same
    # report + export
    t0 = time.time()
    rep = c.get(f"{API}/experiments/{exp['id']}/report", params={"format": "md"})
    zp = c.get(f"{API}/experiments/{exp['id']}/export")
    rec.setdefault("timings", []).append({"step": "report + export", "status": "succeeded",
                                          "wall_s": round(time.time() - t0, 2)})
    chk["report_and_export"] = rep.status_code == 200 and zp.status_code == 200 and "Observed through intervention" in rep.text
    return rec


def determinism(prompt: str) -> dict:
    """The same prompt twice in fresh experiments: identical output, features and graph."""
    print(f"\n== determinism: {prompt!r} (twice)")
    out = []
    for k in range(2):
        exp = call("POST", "/experiments", json={"title": f"Validation: determinism run {k + 1}", "prompt": prompt,
                                                 "load": LOAD}).json()
        _, gen, _ = run_job(exp["id"], {"kind": "generate", "prompt": prompt, "generation": GEN})
        _, feats, _ = run_job(exp["id"], {"kind": "extract_features", "prompt": prompt})
        tid = gen["next_token_top_k"][0]["token_id"]
        _, graph, _ = run_job(exp["id"], {"kind": "attribute", "prompt": prompt, "target_token_ids": [tid]})
        out.append((gen, feats, graph))
    (g1, f1, a1), (g2, f2, a2) = out
    edges = lambda a: {(e["source"], e["target"]): e["weight"] for e in a["edges"]}  # noqa: E731
    e1, e2 = edges(a1), edges(a2)
    max_edge_diff = max((abs(e1[k] - e2.get(k, 0.0)) for k in e1), default=0.0)
    r = {"same_text": g1.get("output_text") == g2.get("output_text"),
         "same_top_k": g1["next_token_top_k"] == g2["next_token_top_k"],
         "same_features": f1.get("features") == f2.get("features"),
         "same_graph_nodes": sorted(n["id"] for n in a1["nodes"]) == sorted(n["id"] for n in a2["nodes"]),
         "max_edge_weight_diff": max_edge_diff}
    print("   ", r)
    return r


def failure_isolation(prompt: str) -> dict:
    """An intervention on a layer that does not exist fails cleanly; the next run matches a clean one."""
    print("\n== failure isolation")
    exp = call("POST", "/experiments", json={"title": "Validation: failure isolation", "prompt": prompt,
                                             "load": LOAD}).json()
    _, clean, _ = run_job(exp["id"], {"kind": "generate", "prompt": prompt, "generation": GEN})
    bad = c.post(f"{API}/experiments/{exp['id']}/jobs", json={"params": {
        "kind": "intervene", "prompt": prompt, "modes": ["free"],
        "interventions": [{"layer": 999, "position": 1, "feature": 1, "op": "suppress"}]}})
    if bad.status_code < 400:
        info, _, _ = finish(bad.json()["job_id"], time.time())
        failed_cleanly = info["status"] == "failed" and bool(info.get("error", {}).get("message"))
        how = f"job {info['status']}: {(info.get('error') or {}).get('message')}"
    else:
        failed_cleanly = bad.status_code in (400, 409, 422)
        how = f"rejected with HTTP {bad.status_code}: {bad.json().get('error', {}).get('message')}"
    _, after, _ = run_job(exp["id"], {"kind": "generate", "prompt": prompt, "generation": GEN})
    r = {"failed_cleanly": failed_cleanly, "how": how,
         "next_run_matches_clean": after.get("next_token_top_k") == clean.get("next_token_top_k")}
    print("   ", r)
    return r


def main() -> int:
    global LOAD, PROMPTS, API
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--model", choices=sorted(PROFILES), default="qwen")
    ap.add_argument("--api", default=API, help="API base URL, e.g. http://127.0.0.1:8010/api")
    args = ap.parse_args()
    API = args.api.rstrip("/")
    LOAD, PROMPTS = PROFILES[args.model]["load"], PROFILES[args.model]["prompts"]
    caps = call("GET", "/worker").json()
    started = datetime.now(timezone.utc)
    prompts = PROMPTS[:1] if args.quick else PROMPTS
    report = {"started": started.isoformat(), "load": LOAD, "generation": GEN,
              "worker": {k: caps.get(k) for k in ("worker_id", "device_name", "total_memory_gb", "software")},
              "client": platform.platform(), "prompts": []}
    for i, (p, exp_tok, kind) in enumerate(prompts, 1):
        report["prompts"].append(investigate(p, exp_tok, kind, f"Validation {i}: {exp_tok.strip()}"))
    if not args.quick:
        report["determinism"] = determinism(PROMPTS[0][0])
        report["failure_isolation"] = failure_isolation(PROMPTS[-1][0])
    report["finished"] = datetime.now(timezone.utc).isoformat()
    out = Path(__file__).parent / "results" / f"level1_validation_{LOAD['model_id']}{'_quick' if args.quick else ''}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    failed = [(p["prompt"], k) for p in report["prompts"] for k, v in p["checks"].items() if not v]
    print("failed checks:", failed or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
