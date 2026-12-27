"""Check of ADR-010 Amendment 1 on a new kind of question. The plan was fixed and committed before anything ran.

Prompts. Candidates in the order of COUNTRIES, with the first wording in WORDINGS for which the model gives at least 12
different answers that are names of languages (a capital letter after the space). The first 12 such prompts are used. Only
the model's answer decides this, no test result does.
Tests. On each of the 12: the swap (with 10 other circuits) and the first two suggested tests of one feature. Then the first
MAX_ACROSS supported tests of one feature, in that order, are repeated on 10 of the other prompts.
What would speak against the rules:
  - swaps: in half or more of the swaps that raise the answer by 5 points, another circuit raises it as much;
  - several prompts: more than 5% of random features pass the first test when compared with 4 others (new tests only).
Every result is reported, whatever it is. Needs a running API (AIMD_API) with the model on its worker.

    python experiments/check_amendment1.py outputs    # redo the seven lost text outputs of the "Validation 2.4" prompts
    python experiments/check_amendment1.py prompts    # choose the 12 prompts, build their graphs and circuits
    python experiments/check_amendment1.py run
    python experiments/check_amendment1.py summary    # saved to results/
"""
from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from validate_verdicts import call, finish, job, line, wait

COUNTRIES = ("Germany Spain Italy Russia Japan France China Poland Turkey Greece Sweden Korea Portugal Thailand Hungary Finland "
             "Denmark Vietnam Norway Israel Iran Ukraine Romania Netherlands").split()
WORDINGS = ("The language spoken in {} is", "The official language of {} is", "People in {} speak")
N, MAX_ACROSS, TITLE = 12, 4, "Amendment 1 check"
OUT = Path(__file__).parent / "results" / "amendment1_check.json"


def mine(title: str) -> list[dict]:
    return [e for e in reversed(call("GET", "/experiments?limit=200")) if (e.get("title") or "").startswith(title)]


def result(job_id: str) -> dict:
    return call("GET", f"/jobs/{job_id}/result")


def outputs() -> None:
    for e in mine("Validation 2.4"):
        r = result(job(e["id"], "generate", e["prompt"], generation={"max_new_tokens": 4}))
        print(f"{e['prompt']}:{r['output_text']!r}", flush=True)


def prompts() -> None:
    load = next(e["load"] for e in mine("Validation 2.4"))
    for wording in WORDINGS:
        chosen, answers = [], set()
        for c in COUNTRIES:
            if len(chosen) == N:
                break
            prompt = wording.format(c)
            e = call("POST", "/experiments", {"title": f"{TITLE}: {c}", "prompt": prompt, "load": load})["id"]
            top = result(job(e, "generate", prompt, generation={"max_new_tokens": 4}))["next_token_top_k"][0]["token"]
            good = top[:1] == " " and top[1:2].isupper() and top not in answers
            print(f"{prompt} {top!r}{'' if good else '  (not used)'}", flush=True)
            if good:
                answers.add(top)
                chosen.append((e, prompt))
            else:
                call("PATCH", f"/experiments/{e}", {"title": f"Not used in the check: {c}"})
        if len(chosen) == N:
            break
        for e, _ in chosen:
            call("PATCH", f"/experiments/{e}", {"title": "Not used in the check"})
    else:
        raise SystemExit("No wording gave 12 different languages.")
    for e, prompt in chosen:
        t0 = time.time()
        graph = job(e, "attribute", prompt)
        circuit = result(job(e, "circuit", prompt, graph_job_id=graph))
        print(f"{prompt}: {circuit['target']['token']!r}, {len(circuit['features'])} features, {time.time() - t0:.0f} s", flush=True)


def run() -> None:
    found = mine(TITLE)
    for e in found:
        jobs = call("GET", f"/experiments/{e['id']}")["jobs"]
        graph = next(j["job_id"] for j in reversed(jobs) if j["job_type"] == "attribute" and j["status"] == "succeeded")
        s = call("POST", f"/experiments/{e['id']}/jobs", {"params": {"kind": "suggest", "prompt": e["prompt"], "graph_job_id": graph}})
        wait(s["job_id"])
        call("POST", f"/experiments/{e['id']}/plans", {"suggest_job_id": s["job_id"]})
    supported = []
    for kind, most in (("swap", 1), ("needed", 2)):
        for e in found:
            plans = [p for p in call("GET", f"/experiments/{e['id']}/plans")["plans"] if p["spec"]["template"] == kind and p["state"] == "suggested"]
            for p in plans[:most]:
                t0 = time.time()
                p = finish(e["id"], p)
                print(f"{e['prompt']}\n{line(p)}\n      {time.time() - t0:.0f} s", flush=True)
                if kind == "needed" and (p["verdict"] or {}).get("id") == "supported":
                    supported.append((e, p))
    print(f"\n{len(supported)} supported tests of one feature; the first {MAX_ACROSS} are repeated on 10 other prompts")
    for e, p in supported[:MAX_ACROSS]:
        ids = [x["id"] for x in found if x["id"] != e["id"]][:10]
        try:
            r = call("POST", f"/plans/{p['id']}/across", {"experiment_ids": ids})
        except SystemExit as exc:  # the feature is on none of the other prompts: it counts as one of the MAX_ACROSS
            print(f"{e['prompt']}\n  {p['spec']['hypothesis']}\n      does not carry over: {exc}", flush=True)
            continue
        q = next(x for x in r["plans"] if x["spec"]["template"] == "across" and x["state"] == "suggested")
        print(f"{e['prompt']}\n{line(finish(e['id'], q))}", flush=True)


def move(r: dict) -> float:
    return next(x for x in r["runs"] if x["mode"] == "free")["delta_target_prob"]


def summary() -> None:
    rows, controls = [], []
    for e in mine(TITLE):
        for p in call("GET", f"/experiments/{e['id']}/plans")["plans"]:
            if p["status"] != "approved":
                continue
            kind, tests = p["spec"]["template"], [result(j) for j in p["job_ids"]]
            row = {"prompt": e["prompt"], "template": kind, "hypothesis": p["spec"]["hypothesis"], "prediction": p["spec"]["prediction"]["text"],
                   "state": p["state"], "outcome": p["outcome"], "verdict": p["verdict"], "moves": [move(r) for r in tests]}
            if kind == "swap":
                row["half"], *row["others"] = [move(result(j)) if j else None for j in p["confirm_job_ids"] or [""]]
            else:
                row["controls"] = [[c["delta_target_prob"] for c in r.get("controls") or []] for r in tests]
                if kind == "needed":
                    controls += row["controls"]
            rows.append(row)
            print(e["prompt"], "\n" + line(p))
    rnd, luck = random.Random(0), {}
    for n in (4, 9):
        tries = passed = 0
        for c in (c for c in controls if len(c) > n):
            for i, x in enumerate(c):
                for _ in range(200):
                    others = rnd.sample(c[:i] + c[i + 1:], n)
                    tries += 1
                    passed += x <= -.05 and all(abs(x) > abs(o) for o in others)
        luck[n] = passed / tries if tries else None
    print(f"\n{len(rows)} experiments. Random features that pass the first test: {luck} ({sum(map(len, controls))} controls)")
    OUT.write_text(json.dumps({"written": datetime.now(timezone.utc).isoformat(), "luck": luck, "experiments": rows}, indent=1, ensure_ascii=False),
                   encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"outputs": outputs, "prompts": prompts, "run": run, "summary": summary}[sys.argv[1]]()
