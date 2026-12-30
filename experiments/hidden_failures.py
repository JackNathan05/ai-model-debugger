"""Where a missing check hides a part that has already failed, in every saved investigation on Qwen (for ADR-010 Amendment 5). No model runs.

Every test is judged again by today's code, then by the proposed rule. The verdicts saved in the investigations are not changed.

    python experiments/hidden_failures.py > experiments/results/hidden_failures.txt
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from aimd.api.verdicts import assess, assess_across, one_prompt, measure, needed_prompts
from aimd.api.plans import free_run
from aimd.contracts import PlanSpec

ROOT = Path(__file__).resolve().parent.parent / "data" / "level2-check"
SETS = {"first check": ("level2-reports", ("level2",)), "third check": ("final-reports", ("final",)),
        "Amendment 4 repeats": ("am4-reports", ("am4-first", "am4-third")), "new questions": ("new-reports", ("new",))}


def prompt_now(v: dict, spec: PlanSpec, result: dict) -> tuple[str, list[str]]:
    """One further prompt: yes, no, or open, and every measured part that rules out a yes. Open only if there is none."""
    if v["id"] == "supported":
        return "yes", []
    status = {c["key"]: c["status"] for c in v["checks"]}
    if status.get("baseline") == "failed":
        return "open: invalid", []
    if v["id"] == "inconclusive" and status.get("modes") != "failed":
        return "open: starts too low", []
    effect = measure(spec, free_run(result))
    moves = [m for c in result.get("controls") or [] if (m := measure(spec, c)) is not None]
    failed = [x for x, bad in (("fell too little", -effect < spec.prediction.min_change), ("a comparison did as much", any(abs(m) >= abs(effect) for m in moves)),
                               ("half strength", status.get("half") == "failed"), ("range", status.get("range") == "failed"),
                               ("only one attention mode", status.get("modes") == "failed")) if bad]
    return ("no" if failed else "open: too few comparisons"), failed


def few_but_beaten(spec: PlanSpec, result: dict) -> bool:
    effect = measure(spec, free_run(result))
    moves = [m for c in result.get("controls") or [] if (m := measure(spec, c)) is not None]
    return spec.prediction.beats_controls and effect is not None and 0 < len(moves) < spec.min_controls and any(abs(m) >= abs(effect) for m in moves)


def main() -> None:
    changes, kinds, loose, prompts = Counter(), Counter(), Counter(), Counter()
    beaten, both, rivals, across = [], [], [], 0
    for name, (reports, homes) in SETS.items():
        for path in sorted((ROOT / reports).glob("*.json")):
            if path.stem == "gemma":
                continue
            for t in json.loads(path.read_text(encoding="utf-8"))["tests"]:
                if t["state"] != "done":
                    continue
                def load(j):
                    return next(json.loads(p.read_text(encoding="utf-8")) for h in homes if (p := ROOT / h / "data" / "results" / f"{j}.json").exists()) if j else None
                spec, results = PlanSpec(**t["spec"]), [load(j) for j in t["job_ids"]]
                halves = [load(j) for j in t["confirm_job_ids"] or []]
                where, kind = f"{path.stem} {t['ref']} ({name})", spec.template
                if kind == "across":
                    across += 1
                    halves += [None] * (len(results) - len(halves))
                    old = assess_across(spec, results, halves)["id"]
                    judged = [prompt_now(assess(one_prompt(spec, x), [r], h), one_prompt(spec, x), r) for x, r, h in zip(spec.tests, results, halves)]
                    each = [x for x, _ in judged]
                    prompts.update(x if x != "no" else f"no: {' + '.join(f)}" for x, f in judged)
                    n, need = len(each) + len(spec.absent), needed_prompts(len(each) + len(spec.absent))
                    def verdict(modes_open):
                        yes = each.count("yes")
                        left = sum(x.startswith("open") or modes_open and f == ["only one attention mode"] for x, f in judged)
                        return "supported" if yes >= need else "inconclusive" if yes + left >= need else "not_supported"
                    new, softer = verdict(False), verdict(True)
                    changes[old, new] += 1
                    loose[old, softer] += 1
                    print(f"{where}: {old} -> {new}{'' if new == softer else f' (or {softer}, if the attention modes stay open)'}   "
                          f"{dict(Counter(each))}, {len(spec.absent)} not in the graph, {need} of {n} needed")
                    pairs = [(one_prompt(spec, x), r) for x, r in zip(spec.tests, results)]
                    beaten += [f"{where} {x.tests[0].params.prompt!r}" for x, r in pairs if few_but_beaten(x, r)]
                    continue
                if few_but_beaten(spec, results[0]):
                    beaten.append(f"{where} {kind}")
                kinds[kind] += 1
                half = halves[0] if halves and kind != "swap" else None
                if kind == "swap":
                    continue
                v = assess(spec, results, half)
                modes = next((c for c in v["checks"] if c["key"] == "modes"), {})
                if kind in ("direct", "two_prompts") and modes.get("status") == "failed":
                    from aimd.api.plans import outcome
                    if any(p["met"] is False for p in outcome(spec, results)["parts"] if p["part"] == "extra"):
                        both.append(f"{where} {kind}")
                if "does not exclude the other explanation" in v["rival"]:  # said "less likely" when this was measured
                    moves = [m for c in results[0].get("controls") or [] if (m := measure(spec, c)) is not None]
                    big = sum(abs(m) >= spec.prediction.min_change for m in moves)
                    rivals.append((where, kind, big, len(moves)))
    print(f"\n{across} checks on several prompts. Today -> proposed:", *(f"\n   {n} x {a} -> {b}" for (a, b), n in sorted(changes.items())))
    print("If a disagreement of the attention modes stays open:", *(f"\n   {n} x {a} -> {b}" for (a, b), n in sorted(loose.items())))
    print("Each prompt:", *(f"\n   {n} x {k}" for k, n in sorted(prompts.items())))
    print(f"\nToo few comparisons, but one already did as much ({len(beaten)}):", *(f"\n   {x}" for x in beaten))
    print(f"\nThe modes disagree and another part failed too ({len(both)}):", *(f"\n   {x}" for x in both))
    half = [x for x in rivals if x[2] * 2 >= x[3]]
    print(f"\n\"Less likely\" is said {len(rivals)} times. At least half of the comparisons moved it by the predicted size, up or down, in {len(half)}:",
          *(f"\n   {w} {k}: {b} of {n}" for w, k, b, n in half))
    print(f"\nOther tests looked at: {sum(kinds.values())} {dict(kinds)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
