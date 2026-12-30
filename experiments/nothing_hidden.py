"""The automatic check of ADR-010 Amendment 5: nothing in a report is called open, missing or "could not be checked" when a number
that was measured has already ruled it out. It recalculates from the raw results and does not use the app's own rules.

    python experiments/nothing_hidden.py <folder with <name>.json and <name>.md> <folder with the raw results>
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

STRONG = ("less likely", "It stands", "could not be judged", "(not supported)",
          "carry over", "may not hold", "may do something else")  # said about prompts or words on which nothing was measured


def free(r: dict) -> dict:
    return next((x for x in r["runs"] if x["mode"] == "free"), r["runs"][0])


def size(spec: dict, run: dict) -> float | None:
    if spec["template"] != "contributes":
        return run["delta_target_prob"]
    w = spec["watch"][0]
    row = next((x for x in run.get("watched") or [] if (x["layer"], x["position"], x["feature"]) == (w["layer"], w["position"], w["feature"])), None)
    return None if row is None or row["before"] <= 0 else (row["after"] - row["before"]) / row["before"]


def beaten(spec: dict, r: dict) -> bool:
    mine = size(spec, free(r))
    return mine is not None and any(m is not None and abs(m) >= abs(mine) for m in (size(spec, c) for c in r.get("controls") or []))


def ruled_out(spec: dict, r: dict, half: dict | None) -> list[str]:
    """What rules out that one of several prompts supports the hypothesis."""
    need, run, out = spec["prediction"]["min_change"], free(r), []
    if beaten(spec | {"template": "needed"}, r):
        out.append("a comparison did as much")
    if run["target_prob_before"] >= need:
        falls = [x["delta_target_prob"] <= -need for x in r["runs"]]
        if not falls[r["runs"].index(run)]:
            out.append("fell too little")
        elif not all(falls):
            out.append("only one attention mode")
    if half is not None and -free(half)["delta_target_prob"] < 0.25 * abs(run["delta_target_prob"]):
        out.append("half strength")
    return out


def problems(t: dict, results: list[dict], halves: list[dict | None]) -> list[str]:
    """``t``: a finished test as the API gives it, approved under version 7 or later."""
    spec, v, out = t["spec"], t["verdict"], []
    parts, says = t["outcome"]["parts"], json.dumps([v, t["outcome"]], ensure_ascii=False)
    out += [f'says "{x}"' for x in STRONG if x in says]
    if v["id"] == "invalid":
        return out
    if spec["template"] == "across":
        halves = [*halves, *[None] * len(results)][:len(results)]
        yes, could = 0, 0
        for i, (r, h) in enumerate(zip(results, halves)):
            why, met = ruled_out(spec, r, h), parts[i]["met"]
            yes, could = yes + (met is True), could + (met is not False)
            if why and met is not False:
                out.append(f"prompt {i + 1} is called {'a yes' if met else 'open'}, but: {', '.join(why)}")
            if met is False and not why:
                out.append(f"prompt {i + 1} is called a no, but nothing measured says so")
            if v["prompts"]["moved"][i]["says"] is not met or not re.search(rf": {({True: 'yes', False: 'no', None: 'open'})[met]}\. ", v["reasons"][i]):
                out.append(f"prompt {i + 1}: the table and the text differ")
        n = v["prompts"]["needed"]
        want = "supported" if yes >= n else "inconclusive" if could >= n else "not_supported"
        if v["id"] != want:
            out.append(f"the verdict is {v['id']}, but {yes} yes and {could - yes} open of {n} needed make it {want}")
        return out
    if spec["prediction"]["beats_controls"] and beaten(spec, results[0]):
        row, check = next(p for p in parts if p["part"] == "controls"), next(c for c in v["checks"] if c["key"] == "controls")
        if row["met"] is not False:
            out.append("a comparison did as much, but the table does not say no")
        if check["status"] != "failed":
            out.append(f"a comparison did as much, but the check says {check['status']}")
        if v["id"] == "supported":
            out.append("a comparison did as much, but it is supported")
    extra = [p for p in parts if p["part"] == "extra" and p["met"] is False]
    if v["id"] in ("supported", "partial") and [p for p in parts if p["part"] != "controls" and p["met"] is False]:
        out.append("a part of the prediction failed, but the verdict is not \"not supported\"")
    if v["id"] == "inconclusive" and extra and parts[0]["met"]:
        out.append("inconclusive, although another part has failed")
    return out


def main(reports: Path, raw: Path) -> int:
    bad, seen = 0, Counter()
    load = lambda j: json.loads((raw / f"{j}.json").read_text(encoding="utf-8")) if j else None  # noqa: E731
    for path in sorted(reports.glob("*.json")):
        text = path.with_suffix(".md").read_text(encoding="utf-8")
        found = [f'the report says "{x}"' for x in STRONG if x in text]
        for i, t in enumerate(json.loads(path.read_text(encoding="utf-8"))["tests"], 1):
            if t["state"] == "done" and t.get("verdict"):
                seen[t["spec"]["template"]] += 1
                found += [f"T{i}: {x}" for x in problems(t, [load(j) for j in t["job_ids"]], [load(j) for j in t["confirm_job_ids"] or []])]
        bad += len(found)
        for x in found:
            print(f"{path.stem}: {x}")
    print(f"{sum(seen.values())} tests checked {dict(seen)}. Problems: {bad}")
    return bad if seen else 1  # nothing checked is not a pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(bool(main(Path(sys.argv[1]), Path(sys.argv[2]))))
