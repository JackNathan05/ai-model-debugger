"""How often would a random feature pass, depending on how many others it is compared with? (ADR-010, Amendment 1)

Reads saved results only. In every saved test of one feature with 8 or more controls, each control is treated as if it
were the tested feature and compared with n of the others. It passes if the answer falls by 5 points or more, and by more
than with any of the n. Tests share prompts and some controls, so these are rough figures.

    python experiments/control_luck.py
"""
from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"


def control_sets() -> list[list[float]]:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    out = {}
    for job, prompt in db.execute("select j.job_id, e.prompt from jobs j join experiments e on e.id = j.experiment_id "
                                  "where j.job_type = 'intervene' and j.status = 'succeeded' order by j.created_at"):
        path = DATA / "results" / f"{job}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        if len(r.get("applied") or []) == 1 and len(r.get("controls") or []) >= 8:
            key = (prompt, json.dumps(r["applied"][0]["intervention"], sort_keys=True), (r.get("target_token") or {}).get("token"))
            out.setdefault(key, [c["delta_target_prob"] for c in r["controls"]])
    return list(out.values())


def main() -> None:
    sets, rnd = control_sets(), random.Random(0)
    every = [x for c in sets for x in c]
    print(f"{len(sets)} tests, {len(every)} controls; {100 * sum(x <= -.05 for x in every) / len(every):.1f}% of controls fall 5 points or more")
    for n in (3, 4, 5, 6, 8, 9):
        tries = passed = 0
        for c in (c for c in sets if len(c) > n):
            for i, x in enumerate(c):
                for _ in range(200):
                    others = rnd.sample(c[:i] + c[i + 1:], n)
                    tries += 1
                    passed += x <= -.05 and all(abs(x) > abs(o) for o in others)
        print(f"compared with {n}: {100 * passed / tries:.1f}% pass")


if __name__ == "__main__":
    main()
