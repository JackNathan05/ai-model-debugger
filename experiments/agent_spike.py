"""Numbers behind ADR-011 (research agent), from saved jobs and saved experiments only. No model is run, nothing is written
and nothing is sent anywhere.

    python experiments/agent_spike.py"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from fastapi.testclient import TestClient

from aimd.api import create_app
from aimd.ports import WorkerUnavailableError
from aimd.registry import load_registry
from aimd.storage import SqlExperimentStore

DATA = Path(__file__).resolve().parents[1] / "data"


class NoWorker:
    def __getattr__(self, name):
        def call(*_, **__):
            raise WorkerUnavailableError("not used here")
        return call


def main() -> None:
    db = sqlite3.connect(f"file:{(DATA / 'aimd.db').as_posix()}?mode=ro", uri=True)
    seconds, per = defaultdict(list), Counter()
    cols = [r[1] for r in db.execute("pragma table_info(jobs)")]
    for row in db.execute("select * from jobs"):
        j = dict(zip(cols, row))
        per[j["experiment_id"]] += 1
        if j["status"] == "succeeded" and j["started_at"] and j["finished_at"]:
            t = [datetime.fromisoformat(j[k]) for k in ("started_at", "finished_at")]
            seconds[j["job_type"]].append((t[1] - t[0]).total_seconds())
    print("seconds per job (count, median, longest):")
    for k, v in sorted(seconds.items()):
        print(f"  {k:20} {len(v):4} {median(v):7.0f} {max(v):7.0f}")

    api = TestClient(create_app(SqlExperimentStore(f"sqlite:///{(DATA / 'aimd.db').as_posix()}", DATA / "results"),
                                NoWorker(), load_registry()))
    verdict, jobs, first_rank, prompts, suggested = defaultdict(Counter), defaultdict(list), [], Counter(), 0
    sizes = []
    for e in api.get("/api/experiments").json():
        plans = api.get(f"/api/experiments/{e['id']}/plans").json()["plans"]
        suggested += len(plans)
        for p in plans:
            if p["status"] != "approved" or not p.get("verdict"):
                continue
            verdict[p["spec"]["template"]][p["verdict"]["id"]] += 1
            jobs[p["spec"]["template"]].append(len([j for j in [*p["job_ids"], *(p.get("confirm_job_ids") or [])] if j]))
            prompts[e["prompt"]] += 1
            sizes.append(len(json.dumps(p)))
    print(f"\nsaved experiments: {suggested} suggested, {sum(map(lambda c: sum(c.values()), verdict.values()))} finished, "
          f"on {len(prompts)} prompts")
    for k, c in verdict.items():
        print(f"  {k:12} {dict(c)}  jobs each: median {median(jobs[k])}, most {max(jobs[k])}")
    if sizes:
        print(f"one finished experiment as JSON: median {median(sizes):.0f} characters, largest {max(sizes)}")


if __name__ == "__main__":
    main()
