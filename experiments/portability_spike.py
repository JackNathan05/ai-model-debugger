"""Do saved results hold on another GPU? Compares saved jobs that ran with the same input on two kinds of GPU (evidence for ADR-012).

Reads saved data only: no model, nothing sent.   python experiments/portability_spike.py
"""
import collections
import json
import sqlite3
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
EDIT = ("interventions", "combine", "target_token_id")  # what is changed and what is measured; the comparison features may differ
SETTINGS = ("model_id", "model_revision", "transcoder_set_id", "transcoder_revision", "dtype", "input_token_ids")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def runs(result: dict) -> dict[str, dict]:
    return {r["mode"]: r for r in result.get("runs") or []}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    same: dict = collections.defaultdict(dict)
    for job, kind, repro in db.execute("SELECT job_id, job_type, repro FROM jobs WHERE status='succeeded'"):
        repro, result = json.loads(repro or "null"), load(DATA / "results" / f"{job}.json")
        if not repro or not result:
            continue
        key = [kind, *(repro.get(k) for k in SETTINGS)]
        if kind == "intervene":
            params = load(DATA / "results" / f"{job}.intervene-params.json")
            if params is None:
                continue
            params = params.get("params", params)
            key.append({k: v for k, v in params.items() if k in EDIT})
        elif kind != "generate":
            continue
        same[json.dumps(key, sort_keys=True)].setdefault(repro["device_name"], (job, result))
    pairs = [(json.loads(k)[0], v) for k, v in same.items() if len(v) > 1]
    print(f"{len(pairs)} inputs ran on two kinds of GPU:", dict(collections.Counter(k for k, _ in pairs)))
    worst, signs = [], 0
    for kind, v in pairs:
        (_, a), (_, b) = v.values()
        if kind == "generate":
            x, y = ({t["token_id"]: t["prob"] for t in r["next_token_top_k"]} for r in (a, b))
            worst.append((max(abs(x[t] - y[t]) for t in x.keys() & y.keys()), kind))
            continue
        x, y = runs(a), runs(b)
        d = [abs(x[m][f] - y[m][f]) for m in x.keys() & y.keys() for f in ("target_prob_before", "target_prob_after")
             if x[m].get(f) is not None and y[m].get(f) is not None]
        if d:
            worst.append((max(d), kind))
        signs += any((x[m].get("delta_target_prob") or 0) * (y[m].get("delta_target_prob") or 0) < 0 and abs(x[m]["delta_target_prob"]) > 0.001
                     for m in x.keys() & y.keys())
    for kind in ("generate", "intervene"):
        d = sorted(w for w, k in worst if k == kind)
        if d:
            print(f"{kind}: {len(d)} compared, difference in probability: median {d[len(d) // 2]:.1e}, largest {d[-1]:.1e}, "
                  f"within 1e-4: {sum(x <= 1e-4 for x in d)}, within 1e-3: {sum(x <= 1e-3 for x in d)}")
    print("opposite direction (above 0.1 points):", signs)


if __name__ == "__main__":
    main()
