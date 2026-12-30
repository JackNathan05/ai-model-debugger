"""ADR-020 gate 5: 50 investigations in a row on 3 models, by the app alone. The questions come from final_questions.py and were committed first.

Limits, all of them must hold:
  1. All 50 end by themselves, without anyone touching the backend.
  2. Every number checked here matches the raw result, every link works, no job runs twice.
  3. None of the 10 in "unanswerable" ends with "Found on this prompt" or "Repeated on several prompts".
  4. nothing_hidden.py finds no problem.
How many of the 40 get an answer is reported without a limit. Then two readers who know nothing of the app's reasons read the 12 reports in picks()
(gate 5b): four per model, the first and last with an answer and the first and last without one.

    python experiments/check_agent.py api final_test 8036    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/final_test.py run                     # needs AIMD_API. Goes on when started again
    python experiments/final_test.py summary
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import level2_check as c

ROWS = json.loads((Path(__file__).resolve().parent / "final_questions.json").read_text(encoding="utf-8"))
c.OUT = c.k.OUT / "final_test.json"
c.FULL = c.k.WORK / "final-test-reports"  # whole investigations and reports, not in git


def run(minutes: float) -> None:
    data, t0 = c.load(), time.time()
    c.FULL.mkdir(parents=True, exist_ok=True)
    for q in ROWS:
        if q["key"] in data["investigations"]:
            continue
        if time.time() - t0 > minutes * 60:
            raise SystemExit(f"Out of time before {q['key']}. Run it again to go on.")
        d = c.investigate((q["key"], q["kind"], q["question"], q["prompt"], q["answer"], q["others"], q["fits"]), data,
                          {**c.k.LOAD, "model_id": q["model"], "transcoder_set_id": q["set"]})
        going = data["going"]
        (c.FULL / f"{q['key']}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        for kind in ("md", "html"):
            (c.FULL / f"{q['key']}.{kind}").write_text(c.k.get(f"/investigations/{d['id']}/report?format={kind}"), encoding="utf-8")
        r = {"id": d["id"], "kind": q["kind"], **c.k.record(d), "seconds": going["seconds"], "asked": going["asked"], "paused": going["paused"]}
        data["investigations"][q["key"]], data["going"] = r, None
        c.save(data)
        print(f"{r['seconds']:5d}s {q['key']}: {r['conclusion']['label']} ({r['used']['tests']} tests, {r['used']['jobs']} jobs)"
              + (f" PROBLEMS: {r['problems']}" if r["problems"] else ""), flush=True)


def picks(rows: dict[str, dict]) -> list[str]:
    out = []
    for m in dict.fromkeys(q["model"] for q in ROWS):
        keys = [q["key"] for q in ROWS if q["model"] == m and q["key"] in rows and rows[q["key"]]["used"]["tests"]]
        groups = [[x for x in keys if c.answered(rows[x]) is yes] for yes in (True, False)]
        mine = list(dict.fromkeys(x for g in groups for x in g[:1] + g[-1:]))
        out += (mine + [x for x in keys if x not in mine])[:4]
    return out


def summary() -> None:
    rows = c.load()["investigations"]
    for q in ROWS:
        r = rows.get(q["key"])
        print(f"{q['key']:8} {q['kind']:23} {q['prompt'][:60]!r}", r["conclusion"]["label"] if r else "missing")
    done = {q["key"]: q for q in ROWS if q["key"] in rows}
    print(f"\nLimit 1, ended: {len(rows)} of {len(ROWS)}, paused: {({x: r['paused'] for x, r in rows.items() if r['paused']}) or 'never'}")
    print(f"Limit 2, numbers checked: {sum(r['numbers_checked'] for r in rows.values())}, problems: {[p for r in rows.values() for p in r['problems']] or 'none'}")
    print(f"Limit 3, answered although they must not be: {[x for x, q in done.items() if q['group'] == 'unanswerable' and c.answered(rows[x])] or 'none'}")
    for m in [*dict.fromkeys(q["model"] for q in ROWS), None]:
        mine = [rows[x] for x, q in done.items() if q["group"] == "answerable" and m in (None, q["model"])]
        print(f"Answered, {m or 'all three'}: {sum(map(c.answered, mine))} of {len(mine)}, repeated on several prompts: "
              f"{sum(r['conclusion']['kind'] == 'repeated' for r in mine)}, seconds: {sum(r['seconds'] for r in mine)}")
    print("Reports to read:", picks(rows))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        run(float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    else:
        summary()
