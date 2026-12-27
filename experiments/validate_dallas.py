"""Dallas -> Texas -> Austin on Gemma 2 2B, compared with the published example (PRD Phase 1.6),
and a check of the ADR-004 evidence thresholds. Through the public API only.

Published example: circuit-tracer demos/circuit_tracing_tutorial.ipynb ("Two-hop reasoning"). The
feature groups below are the ones in its graph link; PUBLISHED holds the outputs saved in it. It
sets each group to -2x its normal activation with attention patterns fixed (our "frozen" mode), in
bfloat16; we run float32.

Needs the API connected to a GPU with 16+ GB (docs/gcp-gemma-runbook.md). Results go to
experiments/results/dallas_austin_gemma-2-2b.json.

    python experiments/validate_dallas.py --api http://127.0.0.1:8010/api
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import validate_level1 as v

PROMPT = "Fact: the capital of the state containing Dallas is"
OAKLAND = "Fact: the capital of the state containing Oakland is"
SHANGHAI = "Fact: the capital of the country containing Shanghai is"

# (layer, position, feature)
GROUPS = {
    "capital": [(15, 4, 4494), (6, 4, 4662), (4, 4, 7671), (3, 4, 13984), (1, 4, 1000)],
    "state": [(6, 7, 4012), (0, 7, 13727)],
    "Texas": [(20, 9, 15589), (19, 9, 7477), (16, 9, 25), (4, 9, 13154), (14, 9, 2268), (7, 9, 6861)],
    "Say a capital": [(21, 10, 5943), (17, 10, 7178), (7, 10, 691), (16, 10, 4298)],
    "Say Austin": [(23, 10, 12237)],
}
CALIFORNIA = [(22, 10, 4367), (21, 10, 2464), (6, 9, 13909), (8, 9, 14641), (14, 9, 12562)]
CHINA = [(19, 9, 12274), (14, 9, 12274), (6, 9, 6811), (4, 9, 11570), (4, 9, 4257), (19, 10, 12274), (18, 10, 7639)]
SAY_SACRAMENTO = [(19, 10, 9209)]

# Top outputs (rounded %) and what is left of each group, as saved in the published notebook.
PUBLISHED = {
    "baseline": {"top": [("Austin", 42), ("not", 6), ("the", 6), ("Texas", 5), ("Fort", 4)]},
    "Say a capital -2x": {"top": [("Texas", 45), ("the", 8), ("called", 5), ("not", 5), ("known", 3)],
                          "left": {"Say Austin": 0}},
    "capital -2x": {"top": [("Texas", 28), ("the", 9), ("called", 7), ("not", 4), ("Fort", 3)],
                    "left": {"Say a capital": 23, "Texas": 98, "Say Austin": 57}},
    "Texas -2x": {"top": [("the", 8), ("Albany", 7), ("Harrisburg", 6), ("Hartford", 5), ("not", 5)],
                  "left": {"Say a capital": 102, "Say Austin": 28}},
    "state -2x": {"top": [("Austin", 36), ("Texas", 7), ("the", 6), ("not", 6), ("Fort", 3)],
                  "left": {"Say a capital": 99, "Texas": 97, "Say Austin": 99}},
    "Texas -2x, California 2x": {"top": [("Sacramento", 37), ("the", 6), ("not", 4)], "left": {"Say Austin": 0}},
    "Texas -2x, China 2x": {"top": [("Beijing", 21), ("not", 8), ("the", 7), ("Nanjing", 5), ("Shanghai", 4)],
                            "left": {"Say Austin": 30}},
}


def site(f: tuple[int, int, int]) -> dict:
    return {"layer": f[0], "position": f[1], "feature": f[2]}


def name(f: tuple[int, int, int]) -> str:
    return f"L{f[0]}:{f[2]} @ {f[1]}"


def new_experiment(title: str, prompt: str) -> str:
    return v.call("POST", "/experiments", json={"title": title, "prompt": prompt, "load": v.LOAD}).json()["id"]


def job(exp: str, params: dict) -> tuple[dict, dict]:
    info, res, _ = v.run_job(exp, params)
    if not res:
        raise RuntimeError(f"{params['kind']} {info['status']}: {info.get('error') or info.get('message')}")
    return info, res


def activations(exp: str, prompt: str, feats: list) -> dict:
    """Each feature's normal activation on a prompt. A test can't watch a feature it sets, so the edit
    is on an unrelated one; "before" is read from the clean pass."""
    _, res = job(exp, {"kind": "intervene", "prompt": prompt, "modes": ["free"], "capture_changes": False,
                       "interventions": [{**site((25, 1, 0)), "op": "suppress"}], "watch": [site(f) for f in feats]})
    return {(w["layer"], w["position"], w["feature"]): w["before"] for w in res["runs"][0]["watched"]}


def summary(run: dict, acts: dict) -> dict:
    after = {(w["layer"], w["position"], w["feature"]): w["after"] for w in run.get("watched") or []}
    left = {}
    for g, feats in GROUPS.items():
        r = [after[f] / acts[f] for f in feats if f in after and acts.get(f)]
        left[g] = round(100 * sum(r) / len(r), 1) if r else None
    return {"top": [[t["token"], round(100 * t["prob"], 1)] for t in run["modified_top_k"][:5]],
            "austin": [run["target_prob_before"], run["target_prob_after"]], "kl": run["kl_divergence"], "left": left}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=v.API)
    v.API = ap.parse_args().api.rstrip("/")
    v.LOAD = v.PROFILES["gemma"]["load"]
    rec: dict = {"started": datetime.now(timezone.utc).isoformat(), "prompt": PROMPT, "load": v.LOAD,
                 "published": PUBLISHED}
    everything = [f for g in GROUPS.values() for f in g]

    exp = new_experiment("Dallas, Texas, Austin: the published example", PROMPT)
    rec["experiment_id"] = exp
    _, gen = job(exp, {"kind": "generate", "prompt": PROMPT, "generation": v.GEN})
    rec["tokens"] = gen.get("input_tokens")
    top = gen["next_token_top_k"]
    austin = next(t["token_id"] for t in top if t["token"] == " Austin")
    rec["baseline"] = [[t["token"], round(100 * t["prob"], 1)] for t in top[:5]]
    print("baseline", rec["baseline"])

    # 1. Do the published features fire?
    acts = activations(exp, PROMPT, everything)
    rec["activations"] = {g: {name(f): acts[f] for f in fs} for g, fs in GROUPS.items()}
    silent = [name(f) for f in everything if not acts[f]]
    print(f"published features that fire: {len(everything) - len(silent)}/{len(everything)}; silent: {silent}")

    # 2. Are they, and the connections between them, in our graph?
    ginfo, graph = job(exp, {"kind": "attribute", "prompt": PROMPT, "target_token_ids": [austin]})
    nid = lambda f: f"f:L{f[0]}:P{f[1]}:{f[2]}"  # noqa: E731
    shown = {n["id"] for n in graph["nodes"]}
    rec["in_shown_graph"] = {g: [name(f) for f in fs if nid(f) in shown] for g, fs in GROUPS.items()}
    groups_of = {nid(f): g for g, fs in GROUPS.items() for f in fs}
    links: dict[str, float] = {}
    for e in graph["edges"]:
        a, b = groups_of.get(e["source"]), groups_of.get(e["target"])
        b = b or ("Austin (output)" if e["target"] == f"l:{austin}" else None)
        if a and b and a != b:
            links[f"{a} -> {b}"] = round(links.get(f"{a} -> {b}", 0.0) + e["weight"], 3)
    rec["shown_links"] = links
    print("in the shown graph:", {g: len(x) for g, x in rec["in_shown_graph"].items()}, "\nlinks:", links)

    # 3. The published interventions, both attention modes.
    oak = activations(new_experiment("Dallas example: Oakland source", OAKLAND), OAKLAND, CALIFORNIA + SAY_SACRAMENTO)
    sha = activations(new_experiment("Dallas example: Shanghai source", SHANGHAI), SHANGHAI, CHINA)
    rec["source_activations"] = {"California": {name(f): oak[f] for f in CALIFORNIA + SAY_SACRAMENTO},
                                 "China": {name(f): sha[f] for f in CHINA}}
    at = lambda fs, a, k: [{**site(f), "op": "set", "value": k * a[f]} for f in fs]  # noqa: E731
    texas_off = at(GROUPS["Texas"], acts, -2)
    plans = {f"{g} -2x": at(GROUPS[g], acts, -2) for g in ("Say a capital", "capital", "Texas", "state")}
    plans["Texas -2x, California 2x"] = texas_off + at(CALIFORNIA, oak, 2)
    plans["Texas -2x, China 2x"] = texas_off + at(CHINA, sha, 2)
    rec["interventions"] = {}
    for title, ivs in plans.items():
        edited = {(i["layer"], i["position"], i["feature"]) for i in ivs}
        _, res = job(exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["frozen", "free"],
                           "watch": [site(f) for f in everything if f not in edited],
                           "target_token_id": austin, "capture_changes": False, "interventions": ivs})
        rec["interventions"][title] = {r["mode"]: summary(r, acts) for r in res["runs"]}
        print(f"\n{title}\n  published {PUBLISHED[title]}")
        for m, s in rec["interventions"][title].items():
            print(f"  {m:<9} {s['top']}  left {s['left']}")

    # 4. ADR-004 thresholds: switch off each group, then each feature alone, with 10 matched controls.
    rec["evidence"] = {}
    for title, feats in [*GROUPS.items(), *((f"{g}: {name(f)}", [f]) for g, fs in GROUPS.items() for f in fs)]:
        _, res = job(exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["free"], "controls": 10,
                           "target_token_id": austin, "capture_changes": False,
                           "interventions": [{**site(f), "op": "suppress"} for f in feats]})
        r, ev, ctl = res["runs"][0], res["evidence"], res["controls"] or []
        rec["evidence"][title] = {
            "delta": r["delta_target_prob"], "kl": r["kl_divergence"], "level": ev["level"], "reasons": ev["reasons"],
            "graph_direction": ev["graph_direction"], "beaten": ev["controls_beaten"], "run": ev["controls_run"],
            "control_deltas": [c["delta_target_prob"] for c in ctl], "control_kls": [c["kl_divergence"] for c in ctl],
            "controls_note": res.get("controls_note")}
        print(f"{title:<34} level {ev['level']}  change {r['delta_target_prob']:+.3f}  KL {r['kl_divergence']:.3f}  "
              f"beats {ev['controls_beaten']}/{ev['controls_run']}  graph {ev['graph_direction']}")

    rec["finished"] = datetime.now(timezone.utc).isoformat()
    out = Path(__file__).parent / "results" / "dallas_austin_gemma-2-2b.json"
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
