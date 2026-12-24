"""Phase 2.2 (DG 2.2): do the feature sets that circuit_spike.py picks matter in the real model?

For each prompt and each way of choosing 10 features, set all 10 to zero and measure the change in the
output token's probability, against 10 runs that do the same to matched random features (ADR-004,
attention free). "activation" (the 10 strongest features) is the naive baseline: no graph needed.

    python experiments/circuit_spike.py     # first: writes the sets
    python experiments/circuit_causal.py    # needs the GPU worker; about 5 minutes
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from circuit_tracer.graph import Graph

from aimd.contracts import FeatureIntervention, InterveneParams, JobRequest, LoadConfig

ROOT = Path(__file__).resolve().parents[1]
N = 10
METHODS = ("influence", "throughput", "paths", "activation")


def main() -> None:
    http = httpx.Client(base_url="http://127.0.0.1:8001", timeout=120)
    load = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", lazy_encoder=True, lazy_decoder=True)
    rows = []
    for r in json.loads((ROOT / "experiments/results/circuit_spike.json").read_text(encoding="utf-8")):
        g = Graph.from_pt(str(ROOT / "data" / "graphs" / f"{r['graph']}.pt"))
        ids, locs = g.input_tokens.tolist(), g.active_features[g.selected_features]
        acts = g.activation_values[g.selected_features]
        target = int(g.logit_targets[int(g.logit_probabilities.argmax())].vocab_idx)
        r["sets"]["activation"] = locs[acts.argsort(descending=True)[:N]].tolist()
        for m in METHODS:
            t0 = time.perf_counter()
            params = InterveneParams(prompt=r["prompt"], modes=["free"], target_token_id=target, controls=10, capture_changes=False,
                                     interventions=[FeatureIntervention(layer=a, position=b, feature=c, op="suppress")
                                                    for a, b, c in r["sets"][m][:N]])
            req = JobRequest(experiment_id="circuit-spike", load=load, params=params, input_token_ids=ids)
            job = http.post("/jobs", content=req.model_dump_json(), headers={"content-type": "application/json"}).raise_for_status().json()
            while job["status"] in ("queued", "running"):
                time.sleep(1)
                job = http.get(f"/jobs/{job['job_id']}").json()
            if job["status"] != "succeeded":
                print(r["prompt"], m, "FAILED", job.get("error"), flush=True)
                continue
            res = http.get(f"/jobs/{job['job_id']}/result").json()
            run, controls = res["runs"][0], [c["delta_target_prob"] for c in res["controls"] or []]
            beaten = sum(abs(run["delta_target_prob"]) > abs(c) for c in controls)
            rows.append({"prompt": r["prompt"], "target": r["target"], "method": m, "before": run["target_prob_before"],
                         "delta": run["delta_target_prob"], "kl": run["kl_divergence"], "controls": controls,
                         "controls_kl": [c["kl_divergence"] for c in res["controls"] or []], "note": res["controls_note"]})
            print(f"{r['target']!r:14} {m:10} {run['target_prob_before']:.2f} {run['delta_target_prob']:+.3f} KL {run['kl_divergence']:.2f}; "
                  f"beats {beaten}/{len(controls)} controls (largest {max(map(abs, controls), default=0):.3f}) "
                  f"{time.perf_counter() - t0:.0f} s {res['controls_note'] or ''}", flush=True)
    (ROOT / "experiments/results/circuit_causal.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
