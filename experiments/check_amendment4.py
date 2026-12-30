"""Check of ADR-010 Amendment 4 on the real model: are the new comparisons (same word, up to 2 layers away, similar strength) fair and hard enough?

The plan and the limits were fixed and committed before anything ran.
How. The app repeats the 22 investigations of the two earlier Level 2 checks on Qwen3 0.6B that finished tests. A repeat makes the same tests again, with
the new comparisons and the new rule. The 9 with a supported test of one feature come first, then the others in the order of REST, until the time is up.
Each works on a copy of its old data. An investigation that breaks is reported and left out, never replaced.
Limits, over all tests of one feature on the first prompt (needed, unexpected, direct), each feature and prompt once:
  1. Luck: at most 4% of the comparison features pass the first test when each is treated as the tested one: a fall of 5 points or more, larger than every other
     comparison of its test. Only tests with at least 5 comparisons count, because fewer cannot be "supported".
  2. Not too easy: in tests that have both kinds, the typical (median) move of comparisons from OTHER layers is at least half that of comparisons from the
     same layer. This is stricter than the text of Amendment 4, which compares all new ones with those of the same layer.
Reported without a limit: how many of the 14 earlier findings of one feature (FINDINGS) are still supported, how every verdict changed, how many tests
had fewer than 5 comparisons, and the numbers of limit 1 counting every comparison feature of a prompt once.
Not independent: many comparisons share a prompt, so the 4% is a rough number. The prompts are the old ones, so this says nothing about new questions.
Added after the first run, whose result stands as printed: a repeat only makes a test that today's list of suggestions still has, so 56 of the 110 tests of
one feature, with 4 of the 14 findings, were not made. Those left out could well be the ones with few comparisons. `extra` makes exactly these 56, directly,
with the same settings and the new comparisons, and the summary gives both limits again with them. It decides nothing about level2_new.py, which had started.
If both limits hold and at least 45 minutes of the rental are left, level2_new.py runs next. If one fails, it does not run.

    python experiments/check_amendment4.py copy
    python experiments/check_agent.py api am4-first 8031     # and am4-third 8032 (AIMD_CHECK_DIR=data/level2-check, AIMD_WORKER_URL)
    python experiments/check_amendment4.py run | extra | summary
"""
from __future__ import annotations

import json
import os
import shutil
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_agent as k  # noqa: E402

OUT = k.OUT / "amendment4_check.json"
EXTRA = k.OUT / "amendment4_extra.json"
OLD = k.ROOT / "data" / "level2-check"
SETS = {"first": ("level2", "am4-first", "level2-reports", 8031), "third": ("final", "am4-third", "final-reports", 8032)}
FINDINGS = {"car": ["T10"], "gold": ["T2"], "madrid": ["T2", "T3", "T10", "T12"], "money": ["T7"], "munich": ["T7", "T8"], "series": ["T2"],
            "chicken": ["T2"], "nile": ["T2", "T3"], "uncle": ["T3"]}
REST = ["box", "sydney", "water", "half", "guess", "carry", "letters", "romeo", "kremlin", "pair", "times9", "einstein", "small"]
SINGLE = ("needed", "unexpected", "direct")
FALL, MOST, HALF = 0.05, 0.04, 0.5


def old(key: str) -> tuple[str, dict]:
    for name, (_, _, reports, _) in SETS.items():
        if (p := OLD / reports / f"{key}.json").exists():
            return name, json.loads(p.read_text(encoding="utf-8"))
    raise KeyError(key)


def copy() -> None:
    for source, target, *_ in SETS.values():
        shutil.copytree(OLD / source, OLD / target, ignore=shutil.ignore_patterns("agent.lock"))


def same(a: dict, b: dict) -> bool:
    sites = [sorted((f["layer"], f["position"], f["feature"]) for f in x["spec"]["features"]) for x in (a, b)]
    return a["spec"]["template"] == b["spec"]["template"] and sites[0] == sites[1]


def row(t: dict, before: dict | None) -> dict:
    spec = t["spec"]
    out = {"ref": t["ref"], "template": spec["template"], "version": spec["template_version"], "state": t["state"], "message": t["message"],
           "features": [[f["layer"], f["position"], f["feature"]] for f in spec["features"]], "verdict": (t["verdict"] or {}).get("id"),
           "reasons": (t["verdict"] or {}).get("reasons"), "before": before and {"ref": before["ref"], "verdict": (before["verdict"] or {}).get("id")}}
    if t["state"] == "done" and spec["template"] in SINGLE:
        r = k.call(f"/jobs/{t['job_ids'][0]}/result")
        free = next(x for x in r["runs"] if x["mode"] == "free")
        out |= {"start": free["target_prob_before"], "moved": free["delta_target_prob"], "note": r.get("controls_note"),
                "controls": [[i["layer"], i["position"], i["feature"], c["delta_target_prob"]] for c in r.get("controls") or [] for i in c["interventions"]]}
    return out


def repeat(key: str) -> dict:
    name, was = old(key)
    k.API = f"http://127.0.0.1:{SETS[name][3]}/api"
    i, t = k.call(f"/investigations/{was['id']}/replay", {})["id"], time.time()
    while (d := k.settle(i))["status"] not in ("finished", "stopped"):
        if d["status"] == "paused":
            raise RuntimeError(f"paused: {d['message']} {d['hint'] or ''}")
        w = d["waiting"]
        body = {"round": lambda: {"approve": {p["id"]: p["fingerprint"] for p in w["plans"]}}, "wrong_answer": lambda: {"do": "stop"},
                "prompts": lambda: {"prompts": w["prompts"]} if w.get("prompts") else {"skip": True}}[w["kind"]]()
        k.call(f"/investigations/{i}/decide", {"step": w["step"], **body})
    full = OLD / "am4-reports"
    full.mkdir(exist_ok=True)
    (full / f"{key}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    (full / f"{key}.md").write_text(k.get(f"/investigations/{i}/report?format=md"), encoding="utf-8")
    return {"id": i, "seconds": round(time.time() - t), "before": was["conclusion"]["label"], "now": d["conclusion"]["label"], "problems": k.problems(d)[0],
            "tests": [row(x, next((o for o in was["tests"] if same(o, x)), None)) for x in d["tests"]], "tests_before": len(was["tests"])}


def extra() -> None:
    """The tests of one feature that the repeats left out. Goes on when started again."""
    data = load()
    out = json.loads(EXTRA.read_text(encoding="utf-8")) if EXTRA.exists() else {}
    for key in [*FINDINGS, *REST]:
        name, was = old(key)
        k.API = f"http://127.0.0.1:{SETS[name][3]}/api"
        now = json.loads((OLD / "am4-reports" / f"{key}.json").read_text(encoding="utf-8"))  # its graph names the 10 features to leave out
        done = {t["before"]["ref"] for t in data[key]["tests"] if t["before"]}
        for t in was["tests"]:
            if t["spec"]["template"] not in SINGLE or t["state"] != "done" or t["ref"] in done or f"{key} {t['ref']}" in out:
                continue
            params = {**t["spec"]["tests"][0]["params"], "control_match": "word", "control_graph_job_id": now["tests"][0]["spec"]["graph_job_id"]}
            job = k.call(f"/experiments/{now['experiment_id']}/jobs", {"params": params})["job_id"]
            while (j := k.call(f"/jobs/{job}"))["status"] not in ("succeeded", "failed", "cancelled"):
                time.sleep(1)
            if j["status"] != "succeeded":
                raise SystemExit(f"{key} {t['ref']}: {j}")
            r = k.call(f"/jobs/{job}/result")
            free, f = next(x for x in r["runs"] if x["mode"] == "free"), t["spec"]["features"][0]
            assert r["control_match"] == "word", r["control_match"]
            c = [[i["layer"], i["position"], i["feature"], c["delta_target_prob"]] for c in r.get("controls") or [] for i in c["interventions"]]
            out[f"{key} {t['ref']}"] = {"job": job, "template": t["spec"]["template"], "features": [[f["layer"], f["position"], f["feature"]]],
                                       "before": t["verdict"]["id"], "moved": free["delta_target_prob"], "note": r.get("controls_note"), "controls": c}
            EXTRA.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{key} {t['ref']}: {free['delta_target_prob'] * 100:+.1f}, {len(c)} comparisons {sorted(round(x[3] * 100, 1) for x in c)}", flush=True)


def load() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def run(minutes: float) -> None:
    data, t0 = load(), time.time()
    for key in [*FINDINGS, *REST]:
        if key in data:
            continue
        if time.time() - t0 > minutes * 60:
            print(f"Time is up before {key}.")
            break
        try:
            data[key] = repeat(key)
        except (Exception, SystemExit) as exc:
            data[key] = {"broken": f"{type(exc).__name__}: {exc}", "tests": []}
        OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        r = data[key]
        print(f"{key}: " + (f"BROKEN {r['broken']}" if "broken" in r else f"{r['seconds']}s, {r['before']} -> {r['now']}, {len(r['tests'])} of {r['tests_before']} tests"
                            + (f" PROBLEMS {r['problems']}" if r["problems"] else "")), flush=True)


def summary(more: dict | None = None) -> bool:
    data, seen = load(), {}
    for key, r in data.items():
        for t in r["tests"]:
            if t.get("controls") is not None:
                seen.setdefault((key, *t["features"][0]), t)
    for name, t in (more or {}).items():
        seen.setdefault((name.split()[0], *t["features"][0]), t)
    tests = [(x[0], t) for x, t in seen.items()]
    enough = [(key, t) for key, t in tests if len(t["controls"]) >= 5]
    lucky, unique = [], {}
    for key, t in enough:
        for n, c in enumerate(t["controls"]):
            rest = [x[3] for j, x in enumerate(t["controls"]) if j != n]
            ok = c[3] <= -FALL and all(abs(c[3]) > abs(x) for x in rest)
            lucky.append(ok)
            unique[key, *c[:3]] = unique.get((key, *c[:3]), False) or ok
    near, far = [], []
    for _, t in tests:
        a, b = ([abs(c[3]) for c in t["controls"] if (c[0] == t["features"][0][0]) is yes] for yes in (True, False))
        if a and b:
            near, far = near + a, far + b
    rate = sum(lucky) / len(lucky) if lucky else None
    ratio = st.median(far) / st.median(near) if near and st.median(near) else None
    print(f"{len(data)} investigations, broken: {[x for x, r in data.items() if 'broken' in r] or 'none'}; {len(tests)} tests of one feature, "
          f"{len(tests) - len(enough)} with fewer than 5 comparisons")
    one, two = rate is not None and rate <= MOST, ratio is not None and ratio >= HALF
    print(f"Limit 1, luck: {sum(lucky)} of {len(lucky)}" + (f" = {rate:.1%}" if lucky else "") + f" (at most {MOST:.0%}): {'HELD' if one else 'FAILED'}. "
          f"Each feature of a prompt once: {sum(unique.values())} of {len(unique)}")
    if ratio is not None:
        print(f"Limit 2, not too easy: other layers {st.median(far) * 100:.2f} points ({len(far)}), same layer {st.median(near) * 100:.2f} ({len(near)}), "
              f"ratio {ratio:.2f} (at least {HALF}): {'HELD' if two else 'FAILED'}")
    else:
        print("Limit 2: FAILED, nothing to compare")
    if more:
        for name, t in more.items():
            if name in {f"{x} {r}" for x, refs in FINDINGS.items() for r in refs}:
                ok = len(t["controls"]) >= 5 and t["moved"] <= -FALL and all(abs(t["moved"]) > abs(c[3]) for c in t["controls"])
                print(f"   {name}: first test {'still passes' if ok else 'no longer passes'}, {t['moved'] * 100:+.1f} points, comparisons "
                      f"{sorted(round(c[3] * 100, 1) for c in t['controls'])} {t['note'] or ''}")
        return one and two
    kept = 0
    for key, refs in FINDINGS.items():
        for ref in refs:
            t = next((t for t in data.get(key, {"tests": []})["tests"] if t["before"] and t["before"]["ref"] == ref), None)
            kept += bool(t) and t["verdict"] == "supported"
            print(f"   {key} {ref}: " + (f"{t['verdict']}, {t.get('moved', 0) * 100:+.1f} points, comparisons {sorted(round(c[3] * 100, 1) for c in t.get('controls') or [])}"
                                        if t else "not tested again"))
    print(f"Earlier findings still supported: {kept} of {sum(map(len, FINDINGS.values()))}")
    changes: dict[str, int] = {}
    for r in data.values():
        for t in r["tests"]:
            if t["before"]:
                x = f"{t['template']}: {t['before']['verdict']} -> {t['verdict']}"
                changes[x] = changes.get(x, 0) + 1
    print("Verdicts:", *(f"\n   {n} x {x}" for x, n in sorted(changes.items())))
    return one and two


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1] if sys.argv[1:] else "summary"
    if what == "copy":
        copy()
    elif what == "run":
        run(float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    elif what == "extra":
        extra()
    else:
        ok = summary()
        if EXTRA.exists():
            print("\nWith the tests that the repeats left out:")
            summary(json.loads(EXTRA.read_text(encoding="utf-8")))
        raise SystemExit(0 if ok else 1)
