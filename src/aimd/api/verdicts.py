"""What a finished experiment means for its hypothesis (ADR-010). Pure functions over saved results.

Fixed rules, checked from top to bottom: invalid, inconclusive, not supported, partially supported, supported.
There is no score. Every verdict comes with the checks that led to it, and none can be edited.
"""

from __future__ import annotations

import math

from aimd.api.plans import ADDS_UP, CONTROLS, MIN_CHANGE, MIN_CIRCUITS, SETS, free_run, others_text, outcome, points, show, signed, site
from aimd.contracts import PlanSpec, PlanTest

MATCH = 0.01  # the unchanged run may differ this much from the graph's probability
HALF_KEEPS = 0.25  # at half strength, at least this share of the full effect (provisional)
FRAGILE = 3  # this many controls reaching 5 points: many edits change this answer (provisional)
AGAINST = 0.01  # a move of 1 point against the graph is reported
FEW = 5  # different features a comparison needs for "supported" (ADR-010 Amendment 3, provisional). Older tests only get a warning
MIN_PROMPTS = 5
ROBUST_SHARE = 0.8  # 4 of 5 prompts (provisional)

LABELS = {"supported": "Supported by intervention", "partial": "Partially supported", "not_supported": "Not supported",
          "inconclusive": "Inconclusive", "invalid": "Invalid experiment"}
CONCLUSIONS = {
    "supported": "This experiment supports the hypothesis on this prompt, against {alike}, and a second run at "
                 "half strength agreed. That is evidence, not proof, and it says nothing about other prompts.",
    "partial": "The change was as large as predicted on this prompt, but at least one part of the prediction or one safeguard did not "
               "hold or could not be checked. Something other than the hypothesis could explain it.",
    "not_supported": "The prediction did not come true on this prompt.",
    "inconclusive": "This experiment cannot settle the hypothesis on this prompt.",
    "invalid": "The experiment itself did not work, so it says nothing about the hypothesis.",
}
SWAPPED = (f"This experiment supports the hypothesis on this prompt: the circuits of {CONTROLS} other prompts, put in the same way, did "
           "less. That is evidence, not proof, and it says nothing about other prompts.")
FAIR = ("This experiment supports the hypothesis on this prompt, against {alike} that the graph does not rate among "
        "its 10 most important ones for this answer, and a second run at half strength agreed. That is evidence, not proof. It does not "
        "show that the feature matters more than its strongest neighbours, and it says nothing about other prompts.")
NOT_DIRECT = "The fall itself was as large as predicted. Only the part about acting directly did not come true."
ALONE = "This is about the feature alone. Its group may still matter."
SINGLE = ("needed", "unexpected", "direct", "amplify")
REPEATABLE = ("needed", "unexpected", "direct")  # their first run switches one feature off, which a check on other prompts repeats
STRICT = ("needed", "unexpected", "contributes", "amplify", "together")  # comparable features exist for these


def compared(spec: PlanSpec, result: dict) -> dict:
    """What the comparisons really were. When too few similar features are active, the worker switches the same one off at several words
    (ADR-004 Amendment 1), so ten comparisons can be three features."""
    controls = [c.get("interventions") or [] for c in result.get("controls") or []]
    tested = spec.tests[0].params.interventions
    words = {i.position for i in tested}
    # The tested feature at another word is not a different feature.
    different = {tuple(sorted((i["layer"], i["feature"]) for i in c)) for c in controls if c} - {tuple(sorted((i.layer, i.feature) for i in tested))}
    return {"runs": len(controls), "different": len(different) if all(controls) else len(controls),
            "at_word": sum(bool(c) and all(i["position"] in words for i in c) for c in controls), "known": all(controls), "needed": enough_different(spec)}


def enough_different(spec: PlanSpec) -> int:
    """Each further prompt needs only ``min_controls`` comparisons, so it cannot need more different features than that."""
    return min(FEW, spec.min_controls)


def alike(spec: PlanSpec, result: dict) -> str:
    n, what = compared(spec, result), "pairs of features" if spec.template == "together" else "features"
    if not n["known"] or n["runs"] == 0:
        return f"{n['runs'] or CONTROLS} similar {what}"
    if n["different"] == n["runs"]:
        return f"{n['runs']} similar {what} ({n['at_word']} of them at the tested word)"
    what = what if n["different"] > 1 else "feature"
    return f"{n['runs']} comparisons that use only {n['different']} different similar {what}, at different words ({n['at_word']} of the {n['runs']} at the tested word)"


def _check(key: str, name: str, status: str, text: str) -> dict:
    """status: passed, failed, partly, warning, skipped or not_possible."""
    return {"key": key, "name": name, "status": status, "text": text}


def _run(result: dict, mode: str) -> dict | None:
    return next((r for r in result["runs"] if r["mode"] == mode), None)


def measure(spec: PlanSpec, run: dict) -> float | None:
    """The number the prediction is about: B's move as a share of its normal value, or the answer's change."""
    if spec.template != "contributes":
        return float(run["delta_target_prob"])
    w = spec.watch[0]
    row = next((r for r in run.get("watched") or [] if (r["layer"], r["position"], r["feature"]) == site(w)), None)
    return None if row is None or row["before"] <= 0 else (row["after"] - row["before"]) / row["before"]


def _say(spec: PlanSpec, x: float) -> str:
    return f"{x * 100:+.1f}%" if spec.template == "contributes" else signed(x)


def _problem(spec: PlanSpec, result: dict) -> str | None:
    """Why the test itself did not work."""
    changed = [a for a in result.get("applied") or [] if a["intervention"].get("op") in ("suppress", "scale")]
    if changed and all(a["original_activation"] <= 0 for a in changed):
        return "The feature was not active on this prompt, so nothing was switched off."
    run, want = free_run(result), spec.baseline or spec.target
    now = float(run["target_prob_before"])
    if spec.baseline is not None:
        row = next((t for t in run.get("baseline_top_k") or [] if t["token_id"] == want.token_id), None)
        now = float(row["prob"]) if row else 0.0
    if abs(now - want.prob) > MATCH:
        return (f"The unchanged run gives {show(want.token)} {now * 100:.1f}%, but the graph says {want.prob * 100:.1f}%. "
                "The model, a setting or the prompt is not the same.")
    return None


def _by_circuits(spec: PlanSpec) -> bool:
    """A swap that is compared with other things put in, so that half strength is only shown (ADR-010 Amendment 1)."""
    return spec.template == "swap" and spec.template_version >= 3


def _random_sets(spec: PlanSpec, effect: float | None, others: list[dict]) -> dict:
    """Loosely matched, so passing it is not a full safeguard (ADR-010 Amendment 2)."""
    label = "Compared with random sets"
    if len(spec.confirm) - 1 < SETS:
        return _check("controls", label, "not_possible", "No random sets could be drawn from the source prompt.")
    if not others or effect is None:
        return _check("controls", label, "skipped", "Not run: the first run already settled the verdict.")
    as_much = sum(float(free_run(r)["delta_target_prob"]) >= effect for r in others)
    if as_much:
        return _check("controls", label, "failed", f"{as_much} of {len(others)} random sets from the source prompt raised it as much.")
    return _check("controls", label, "partly", f"It rose more than with {others_text(spec)}, but those match the circuit only loosely.")


def _fair(result: dict) -> bool:
    """The run itself says that it left out what the graph rates highest: an older worker or run does not."""
    return result.get("controls_left_out") is not None


def _other_circuits(effect: float | None, others: list[dict], planned: int) -> dict:
    label = "Compared with other circuits"
    if planned < MIN_CIRCUITS:
        return _check("controls", label, "not_possible",
                      f"{planned} other {'prompt had' if planned == 1 else 'prompts had'} a circuit to put in, and at least {MIN_CIRCUITS} are needed.")
    if not others or effect is None:
        return _check("controls", label, "skipped", "Not run: the first run already settled the verdict.")
    as_much = sum(float(free_run(r)["delta_target_prob"]) >= effect for r in others)
    if as_much:
        return _check("controls", label, "failed", f"{as_much} of {len(others)} other circuits raised it as much.")
    text = f"It rose more than with the circuit of any of {len(others)} other prompts"
    if len(others) < CONTROLS:
        return _check("controls", label, "partly", f"{text}. {CONTROLS} are needed for \"supported\".")
    return _check("controls", label, "passed", f"{text}.")


def _checks(spec: PlanSpec, results: list[dict], half: dict | None, sign: int, effect: float | None, others: list[dict]) -> list[dict]:
    first, out = results[0], []
    need = spec.prediction.min_change
    moves = [m for c in first.get("controls") or [] if (m := measure(spec, c)) is not None]

    if _by_circuits(spec):
        out.append(_random_sets(spec, effect, others) if spec.template_version >= 4 else
                   _other_circuits(effect, others, len(spec.confirm) - 1))
    elif not spec.prediction.beats_controls:
        out.append(_check("controls", "Compared with other features", "not_possible",
                          "There is no tested way to choose comparable features for this experiment."))
    elif len(moves) < spec.min_controls or effect is None:
        out.append(_check("controls", "Compared with other features", "not_possible",
                          f"Only {len(moves)} comparable features exist, and {spec.min_controls} are needed."))
    elif not all(abs(effect) > abs(m) for m in moves):
        out.append(_check("controls", "Compared with other features", "failed",
                          f"{sum(abs(effect) <= abs(m) for m in moves)} of {len(moves)} controls moved it as much."))
    elif spec.template in STRICT or spec.template == "direct":
        out.append(_check("controls", "Compared with other features", "passed", f"It moved more than with any of {alike(spec, first)}."))
    else:
        out.append(_check("controls", "Compared with other features", "partly",
                          f"It moved more than with any of {len(moves)} random sets, but those match the circuit only loosely."))

    few = compared(spec, first)
    if few["known"] and out[-1]["status"] == "passed" and few["different"] < enough_different(spec) and spec.template in (*STRICT, "direct"):
        rule = spec.template_version >= 5
        out[-1]["status"] = "partly" if rule else "passed"
        out[-1]["text"] += f" Only {few['different']} different {'feature was' if few['different'] == 1 else 'features were'} compared, " + (
            f"and {enough_different(spec)} are needed for \"supported\"." if rule else "so this comparison is weak.")
    if n := len(first.get("controls_left_out") or []):
        out[-1]["text"] += (f" {n} similar feature{'s were' if n != 1 else ' was'} left out, because the graph rates "
                            f"{'them' if n != 1 else 'it'} highly for this answer.")

    fixed = _run(first, "frozen")
    other = measure(spec, fixed) if fixed else None
    if other is None or effect is None or _run(first, "free") is None:
        out.append(_check("modes", "Both attention modes", "not_possible", "Only one attention mode was measured."))
    else:
        same = (sign * effect >= need) == (sign * other >= need)
        out.append(_check("modes", "Both attention modes", "passed" if same else "failed",
                          f"{_say(spec, effect)} with attention free, {_say(spec, other)} with attention fixed." + (
                              "" if not same else " Both reach the predicted size." if sign * effect >= need else
                              " Neither reaches the predicted size.")))

    if half is None:
        out.append(_check("half", "Half strength", "skipped", "Not run: the first run already settled the verdict."))
    else:
        h = measure(spec, free_run(half))
        if h is None or effect is None:
            out.append(_check("half", "Half strength", "failed", "The second run could not measure the effect."))
        else:
            ok = sign * h >= HALF_KEEPS * abs(effect)
            shown = _by_circuits(spec)
            out.append(_check("half", "Half strength", "passed" if ok else "warning" if shown else "failed",
                              f"{_say(spec, h)} at half strength, against {_say(spec, effect)} at full strength. " + (
                                  "Shown only: half of a swap leaves half of each answer, so this does not count." if shown else
                                  "At least a quarter of the full effect was needed.")))

    applied = [a for r in results for a in r.get("applied") or []]
    # The corpus sample misses rare high values, so a value the model reached on one of the prompts counts as seen too:
    # up to the feature's own value here, and in a swap (which copies the other prompt's values) every value.
    raised = [a for a in applied if spec.template != "swap"
              and float(a["intervention"]["value"]) > 1.01 * max(a["original_activation"], 0) + 1e-6]
    if any(a.get("out_of_range") for a in raised) or any(float(a["intervention"]["value"]) < 0 for a in applied):
        out.append(_check("range", "Values seen on real text", "failed", "At least one value is outside the feature's normal range."))
    elif any(a.get("reference_max") is None for a in raised):
        out.append(_check("range", "Values seen on real text", "not_possible", "The normal range of a raised feature is not known."))
    else:
        out.append(_check("range", "Values seen on real text", "passed", "No value was raised beyond what the feature reaches on real text or on this prompt."))

    if spec.template == "together":
        both, a, b = (abs(float(free_run(r)["delta_target_prob"])) for r in results[:3])
        idle = [n for n, alone, rest in (("A", a, b), ("B", b, a)) if alone < ADDS_UP and both - rest < ADDS_UP]
        out.append(_check("each", "Each feature matters", "failed" if idle else "passed",
                          f"With attention free, {' and '.join(idle)} {'each change' if len(idle) > 1 else 'changes'} the answer by less than {points(ADDS_UP)}, alone and on top of the other." if idle else
                          "Each one changes the answer, alone or on top of the other."))

    big = sum(abs(float(c["delta_target_prob"])) >= MIN_CHANGE for c in first.get("controls") or [])
    if big >= FRAGILE:
        out.append(_check("fragile", "Is the prompt fragile?", "warning",
                          f"{big} controls also moved the answer by {points(MIN_CHANGE)} or more, so many edits change it."))
    if spec.checks.broad:
        out.append(_check("broad", "General features", "warning",
                          "A switched-off feature fires on over 1% of all text, so the effect may not be about this prompt."))
    return out


def _against_graph(spec: PlanSpec, result: dict, sign: int) -> str | None:
    """The answer moved the way the graph says it should not (reported whatever the verdict)."""
    delta = float(free_run(result)["delta_target_prob"])
    if abs(delta) < AGAINST:
        return None
    if (result.get("evidence") or {}).get("graph_direction") == "disagrees" or (spec.template != "contributes" and sign * delta < 0):
        return f"Goes against the graph: {show(spec.target.token)} moved {signed(delta)}, the opposite of what the graph suggests."
    return None


def _rival(spec: PlanSpec, checks: list[dict], fair: bool, appeared: bool, others: str) -> str:
    controls = next(c for c in checks if c["key"] == "controls")
    if not appeared and controls["status"] in ("passed", "partly"):
        return "Does not apply: the predicted effect did not appear, so there is nothing to explain."
    if _by_circuits(spec):
        new = spec.template_version >= 4
        return {"failed": f"Not ruled out: {'a random set' if new else 'another circuit'} raised it as much.",
                "not_possible": "Not ruled out: there was not enough to compare with.",
                "skipped": "Not tested: the first run already settled the verdict."}.get(
            controls["status"], "Partly: no random set raised it as much, but the sets match the circuit only loosely." if new else
            "Ruled out for these circuits: none of them raised it as much.")
    if controls["status"] == "failed":
        return "Not ruled out: other features moved it as much."
    if controls["status"] == "not_possible":
        return "Not ruled out: there was not enough to compare with."
    if controls["status"] == "partly" and spec.template in (*STRICT, "direct"):
        return f"Only partly: none of {others} moved it as much, but those are too few different features."
    if controls["status"] == "partly" or spec.template not in STRICT:
        return spec.rival_ruled_out
    return f"Ruled out for this kind of edit: none of {others} moved it as much." + (
        " Features the graph rates highly were not compared." if fair else "")


def assess(spec: PlanSpec, results: list[dict], half: dict | None = None, others: list[dict] = ()) -> dict:
    """The verdict on one hypothesis. ``half`` is the confirmation, None when it did not run. ``others``: see ``outcome``."""
    sign = -1 if spec.prediction.direction == "down" else 1
    need = spec.prediction.min_change
    parts = outcome(spec, results, others)["parts"]
    main = [p for p in parts if p["part"] != "controls"]
    run = free_run(results[0])
    effect = measure(spec, run)
    checks = _checks(spec, results, half, sign, effect, others)
    failed = {c["key"]: c for c in checks if c["status"] == "failed"}

    problem = next((p for r in (results[0], half, *others) if r and (p := _problem(spec, r))), None)
    checks.append(_check("baseline", "Unchanged run matches the graph", "failed" if problem else "passed",
                         problem or "The unchanged model gives the probability the graph was built from."))
    before = float(run["target_prob_before"])
    room = before if sign < 0 else 1 - before
    if problem:
        verdict, reasons = "invalid", [problem]
    elif "modes" in failed:
        verdict, reasons = "inconclusive", ["The effect reaches the predicted size in only one attention mode. " + failed["modes"]["text"]]
    elif spec.template != "contributes" and room < need:
        verdict, reasons = "inconclusive", [
            f"{show(spec.target.token)} starts at {before * 100:.1f}%, so it cannot {'fall' if sign < 0 else 'rise'} by {points(need)}."]
    elif main[0]["met"] is None or (main[0]["met"] and any(p["met"] is None for p in main)):
        verdict, reasons = "inconclusive", [f"Could not be measured: {p['text']} ({p['measured']})." for p in main if p["met"] is None]
    elif any(p["met"] is False for p in main):
        verdict, reasons = "not_supported", [f"Did not come true: {p['text']}. Measured: {p['measured']}." for p in main if p["met"] is False]
    else:
        counts = ("controls", "modes", "range", "each", *(() if _by_circuits(spec) else ("half",)))
        weak = [c for c in checks if c["key"] in counts and c["status"] != "passed"]
        if half is None and len(weak) > 1:
            weak = [c for c in weak if c["key"] != "half"]  # it was skipped because of the others
        verdict, reasons = ("partial", [f"{c['name']}: {c['text']}" for c in weak]) if weak else (
            "supported", ["Every part of the prediction came true, and every safeguard that decides the verdict held."])
        reasons += [f"Warning, {c['name'].lower()}: {c['text']}" for c in checks if c["status"] == "warning" and c["key"] != "half" and verdict == "supported"]
    conclusion = CONCLUSIONS[verdict]
    if verdict == "supported":
        conclusion = SWAPPED if _by_circuits(spec) else (FAIR if _fair(results[0]) else conclusion).replace("{alike}", alike(spec, results[0]))
    if verdict == "not_supported" and spec.template in (*SINGLE, "contributes"):
        conclusion = f"{conclusion} {NOT_DIRECT if spec.template == 'direct' and main[0]['met'] else ALONE}"
    return {"id": verdict, "label": LABELS[verdict], "reasons": reasons, "conclusion": conclusion, "checks": checks, "compared": compared(spec, results[0]),
            "rival": _rival(spec, checks, _fair(results[0]), main[0]["met"] is True, alike(spec, results[0])), "against_graph": _against_graph(spec, results[0], sign)}


def failed_run(message: str | None) -> dict:
    return {"id": "invalid", "label": LABELS["invalid"], "reasons": [f"A run did not finish: {message}"],
            "conclusion": CONCLUSIONS["invalid"], "checks": [], "rival": "Not ruled out: the experiment did not finish.",
            "against_graph": None}


def wants_confirmation(spec: PlanSpec, results: list[dict]) -> bool:
    """The first test passed. When a safeguard already failed, a second run cannot change the verdict."""
    v = assess(spec, results)
    return v["id"] in ("supported", "partial") and not any(c["status"] == "failed" for c in v["checks"])


# -- several prompts (level 3) ---------------------------------------------------------------------


def one_prompt(spec: PlanSpec, test: PlanTest) -> PlanSpec:
    """One prompt of a several-prompts check, as the ordinary experiment it is."""
    return spec.model_copy(update={"template": "needed", "tests": [test], "target": test.target or spec.target})


def needed_prompts(n: int) -> int:
    return math.ceil(ROBUST_SHARE * n - 1e-9)


def assess_across(spec: PlanSpec, results: list[dict], halves: list[dict | None]) -> dict:
    each = [assess(one_prompt(spec, t), [r], h) for t, r, h in zip(spec.tests, results, halves)]
    n = len(each) + len(spec.absent)
    need = needed_prompts(n)
    count = {k: sum(v["id"] == k for v in each) for k in LABELS}
    undecided = count["inconclusive"] + count["invalid"]
    if count["supported"] >= need:
        verdict = "supported"
    elif count["supported"] + undecided >= need:
        verdict = "inconclusive"
    elif count["supported"] + count["partial"] + undecided >= need:
        verdict = "partial"
    else:
        verdict = "not_supported"
    conclusions = {
        "supported": f"Robust: the same feature is needed on {count['supported']} of the {n} prompts chosen before the test. "
                     "Other kinds of prompt were not tested.",
        "partial": f"Too few prompts passed every safeguard: {need} of {n} were needed.",
        "inconclusive": f"Too many prompts could not be judged to say whether {need} of {n} support it.",
        "not_supported": f"The feature was shown to be needed on {count['supported']} of the {n} prompts, and {need} were needed. So it does not hold "
                         "for these prompts in general.",
    }

    def why(t: PlanTest, r: dict, h: dict | None, v: dict) -> str:
        if v["id"] != "supported" or h is None:
            return v["reasons"][0]
        full, weak = (signed(float(free_run(x)["delta_target_prob"])) for x in (r, h))
        return f"The answer moved {full}, and {weak} at half strength, where at least a quarter of the full effect was needed."

    reasons = [f"{show(t.params.prompt)}: {v['label'].lower()}. {why(t, r, h, v)}" + (
        f" It moved more than with any of {alike(one_prompt(spec, t), r)}." if v["id"] == "supported" and spec.template_version >= 3 else "")
        for t, r, h, v in zip(spec.tests, results, halves, each)]
    reasons += [f"{show(p)}: not tested, and counted against the hypothesis. The feature is not in this prompt's graph." for p in spec.absent]
    against = [v["against_graph"] for v in each if v["against_graph"]]
    weakest = min((v["compared"] for v in each if v["id"] == "supported"), key=lambda c: c["different"], default=None)
    return {"id": verdict, "label": LABELS[verdict], "reasons": reasons, "conclusion": conclusions[verdict], "checks": [], "compared": weakest,
            "rival": "Judged for each prompt separately.", "against_graph": " ".join(against) or None,
            "prompts": {"supported": count["supported"], "tested": n, "needed": need}}
