"""ADR-015, order of building 6: the same questions with the published features of Gemma 3 270M and with our own. No limit; the results are reported.

Chosen before our own set was finished: the first question of each of three kinds that Gemma 3 1B got in the final test. If the small model does not give the
expected word, the app says so by itself.

    python experiments/check_agent.py api own_question 8036    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/own_question.py own-g270m-seed0         # needs AIMD_API. Goes on when started again
"""
import json
import sys
from pathlib import Path

import level2_check as c

KINDS = ("simple fact", "known example", "several steps")
FINAL = json.loads((Path(__file__).resolve().parent / "final_questions.json").read_text(encoding="utf-8"))
ROWS = [next(q for q in FINAL if q["model"] == "gemma-3-1b" and q["group"] == "answerable" and q["kind"] == kind) for kind in KINDS]
c.OUT = c.k.OUT / "own_question.json"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    data = c.load()
    for q in ROWS:
        for s in ("gemma-3-270m-scope2-16k-small", sys.argv[1]):
            key = f"{q['kind']} | {s}"
            if key in data["investigations"]:
                continue
            d = c.investigate((key, q["kind"], q["question"], q["prompt"], q["answer"], q["others"], q["fits"]), data,
                              {**c.k.LOAD, "model_id": "gemma-3-270m", "transcoder_set_id": s})
            going = data["going"]
            r = {"id": d["id"], "prompt": q["prompt"], **c.k.record(d), "seconds": going["seconds"], "asked": going["asked"], "paused": going["paused"]}
            data["investigations"][key], data["going"] = r, None
            c.save(data)
            print(f"{r['seconds']:5d}s {key} {q['prompt']!r}: {r['conclusion']['label']} ({r['used']['tests']} tests) {r['conclusion']['text'][:300]} {r['problems'] or ''}", flush=True)
