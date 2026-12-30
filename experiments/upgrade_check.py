"""Do the results of two saved sets of questions (24 investigations, Qwen3 0.6B) stay the same after a library upgrade? (ADR-014, order of building, step 1)

Every approved test runs again: each change and each of its comparisons, exactly as saved. Then the app's rules judge the new numbers.

    python experiments/upgrade_check.py export out.json    # on the computer with the saved investigations
    python experiments/upgrade_check.py run out.json       # on a GPU
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
SAVED = ROOT / "data" / "level2-check"  # not in git
OUT = ROOT / "experiments" / "results" / "upgrade_check.json"


def export(path: str) -> None:
    import level2_new2
    import level2_new3  # noqa: F401  both fill the same lists, so the module is read again for each

    import importlib
    out = []
    for name in ("new2", "new3"):
        mod = importlib.reload({"new2": level2_new2, "new3": level2_new3}[name])
        others = {q[3]: q[5] for q in mod.f.ANSWERABLE}
        c = sqlite3.connect(f"file:{(SAVED / name / 'aimd.db').as_posix()}?mode=ro", uri=True)
        prompts = dict(c.execute("select id, prompt from experiments"))
        jobs = {}
        for job, repro in c.execute("select job_id, repro from jobs where job_type='intervene' and status='succeeded'"):
            at = SAVED / name / "data" / "results" / f"{job}.json"
            params = at.with_name(f"{job}.intervene-params.json")
            jobs[job] = {"ids": json.loads(repro)["input_token_ids"], "params": json.loads(params.read_text(encoding="utf-8")),
                         "result": json.loads(at.read_text(encoding="utf-8"))}
        for exp, spec, first, more in c.execute("select experiment_id, spec, job_ids, confirm_job_ids from experiment_plans where status='approved'"):
            first, more = json.loads(first), json.loads(more or "[]")
            if first and all(j in jobs for j in [*first, *[m for m in more if m]]):
                out.append({"set": name, "prompt": prompts[exp], "others": others.get(prompts[exp], []), "spec": json.loads(spec),
                            "first": [jobs[j] for j in first], "more": [jobs[j] if j else None for j in more]})
    Path(path).write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "tests,", sum(len(t["first"]) + sum(m is not None for m in t["more"]) for t in out), "runs")


def run(path: str) -> None:
    from aimd.api import verdicts
    from aimd.check_model import Runner
    from aimd.contracts import FeatureIntervention, InterveneParams, LoadConfig, PlanSpec
    from aimd.registry import load_registry
    from aimd.worker.runtime import TorchRuntime

    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, worst = [], {"tested": 0.0, "comparison": 0.0}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(load_registry(), data_dir=tmp)
        rt.keep_readers = True
        go = Runner(rt, LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", lazy_encoder=True, lazy_decoder=True))

        def again(j: dict | None) -> dict | None:
            if j is None:
                return None
            p = InterveneParams.model_validate(j["params"] | {"controls": 0, "capture_changes": False, "generation": None})
            new, old = go(p, j["ids"]).result.model_dump(mode="json"), j["result"]
            for a, b in zip(new["runs"], old["runs"], strict=True):
                worst["tested"] = max(worst["tested"], abs(a["delta_target_prob"] - b["delta_target_prob"]))
            controls = []
            for c in old.get("controls") or []:
                ivs = [FeatureIntervention.model_validate(i | {"op": "set"}) for i in c["interventions"]]
                r = go(p.model_copy(update={"interventions": ivs, "modes": ["free"]}), j["ids"]).result.model_dump(mode="json")["runs"][0]
                worst["comparison"] = max(worst["comparison"], abs(r["delta_target_prob"] - c["delta_target_prob"]))
                controls.append(c | {"delta_target_prob": r["delta_target_prob"], "watched": r["watched"]})
            return old | {"runs": new["runs"], "applied": [a | {"reference_max": b.get("reference_max"), "out_of_range": b.get("out_of_range")} for a, b in zip(new["applied"], old["applied"], strict=True)],
                          "controls": controls}

        def judge(spec: PlanSpec, first: list, more: list) -> str:
            if spec.template == "across":
                return verdicts.assess_across(spec, first, more)["id"]
            return verdicts.assess(spec, first, more[0] if more else None, [m for m in more[1:] if m])["id"]

        for i, t in enumerate(saved):
            spec = PlanSpec.model_validate(t["spec"])
            old = judge(spec, [j["result"] for j in t["first"]], [m and m["result"] for m in t["more"]])
            new = judge(spec, [again(j) for j in t["first"]], [again(m) for m in t["more"]])
            rows.append({"set": t["set"], "prompt": t["prompt"], "test": spec.hypothesis, "before": old, "now": new})
            if (i + 1) % 10 == 0:
                print(i + 1, worst, flush=True)
    changed = [r for r in rows if r["before"] != r["now"]]
    out = {"tests": len(rows), "runs": go.n, "changed": changed, "largest_difference": worst, "verdicts": {k: sum(r["now"] == k for r in rows) for k in verdicts.LABELS}}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"export": export, "run": run}[sys.argv[1]](sys.argv[2])
