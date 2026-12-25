"""Phase 2.2 (DG 2.2): circuit_causal.py with smaller sets. Ten features often remove the answer
whatever the ranking, so this compares 1, 3, 5 and 10. No controls: it compares rankings only.
"random" is ten random features among the 1,000 with the most influence.

    python experiments/circuit_causal_sizes.py    # needs the GPU worker; about 5 minutes
"""
from __future__ import annotations

import json
import math
import time

import httpx
from circuit_causal import METHODS, ROOT
from circuit_tracer.graph import Graph

from aimd.contracts import FeatureIntervention, InterveneParams, JobRequest, LoadConfig

SIZES = (1, 3, 5, 10)


def main() -> None:
    http = httpx.Client(base_url="http://127.0.0.1:8001", timeout=120)
    load = LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", lazy_encoder=True, lazy_decoder=True)
    rows = []
    for r in json.loads((ROOT / "experiments/results/circuit_spike.json").read_text(encoding="utf-8")):
        g = Graph.from_pt(str(ROOT / "data" / "graphs" / f"{r['graph']}.pt"))
        ids, locs = g.input_tokens.tolist(), g.active_features[g.selected_features]
        acts = g.activation_values[g.selected_features]
        target = int(g.logit_targets[int(g.logit_probabilities.argmax())].vocab_idx)
        r["sets"]["activation"] = locs[acts.argsort(descending=True)[:10]].tolist()
        for m in (*METHODS, "random"):
            for n in SIZES:
                params = InterveneParams(prompt=r["prompt"], modes=["free"], target_token_id=target, capture_changes=False,
                                         interventions=[FeatureIntervention(layer=a, position=b, feature=c, op="suppress")
                                                        for a, b, c in r["sets"][m][:n]])
                req = JobRequest(experiment_id="circuit-spike", load=load, params=params, input_token_ids=ids)
                job = http.post("/jobs", content=req.model_dump_json(), headers={"content-type": "application/json"}).raise_for_status().json()
                while job["status"] in ("queued", "running"):
                    time.sleep(0.2)
                    job = http.get(f"/jobs/{job['job_id']}").json()
                if job["status"] != "succeeded":
                    raise SystemExit(f"{r['prompt']} {m} {n}: {job.get('error')}")
                run = http.get(f"/jobs/{job['job_id']}/result").json()["runs"][0]
                rows.append({"target": r["target"], "method": m, "n": n, "before": run["target_prob_before"],
                             "after": run["target_prob_after"], "kl": run["kl_divergence"]})
    (ROOT / "experiments/results/circuit_causal_sizes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print("probability left, as a share of the start (5 prompts, then geometric mean); lower = the set matters more")
    for n in SIZES:
        for m in (*METHODS, "random"):
            x = [max(q["after"], 1e-6) / q["before"] for q in rows if q["n"] == n and q["method"] == m]
            print(f"{n:3} {m:10}", " ".join(f"{v:6.2f}" for v in x), f"  mean {math.exp(sum(map(math.log, x)) / len(x)):.3f}")


if __name__ == "__main__":
    main()
