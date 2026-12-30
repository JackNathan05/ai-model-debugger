"""What a finished experiment means for its hypothesis (ADR-010). Pure functions over saved results.

Fixed rules, checked from top to bottom: invalid, inconclusive, not supported, partially supported, supported.
There is no score. Every verdict comes with the checks that led to it, and none can be edited.
"""

from __future__ import annotations

import math

from aimd.api.plans import (
    NOTHING,
    ADDS_UP,
    CONTROLS,
    FEW,
    MIN_CHANGE,
    MIN_CIRCUITS,
    SETS,
    STILL,
    free_run,
    hardly,
    in_place,
    listed,
    others_text,
    outcome,
    percent,
    places,
    points,
    show,
    signed,
    site,
    thing,
)
from aimd.contracts import PlanSpec, PlanTest

MATCH = 0.01  # the unchanged run may differ this much from the graph's probability
HALF_KEEPS = 0.25  # at half strength, at least this share of the full effect (provisional)
FRAGILE = 3  # this many controls reaching 5 points: many edits change this answer (provisional)
AGAINST = 0.01  # a move of 1 point against the graph is reported
FAR_APART = 0.10  # the two attention modes differ by at least this much, and by a factor of 2: said next to the check
MIN_PROMPTS = 5
ROBUST_SHARE = 0.8  # 4 of 5 prompts (provisional)

LABELS = {"supported": "Supported by intervention", "partial": "Partially supported", "not_supported": "Not supported",
          "inconclusive": "Inconclusive", "invalid": "Invalid experiment"}
CONCLUSIONS = {
    "supported": "This experiment supports the hypothesis on this prompt: the effect was as large as predicted and larger than with each of {alike}. "
                 "At half strength, at least a quarter of it was left. That is evidence, not proof, and it says nothing about other prompts.",
    "partial": "The change was as large as predicted on this prompt, but at least one part of the prediction or one safeguard did not "
               "hold or could not be checked. The checks say which.",
    "not_supported": "The prediction did not come true on this prompt.",
    "inconclusive": "This experiment cannot settle the hypothesis on this prompt.",
    "invalid": "The experiment itself did not work, so it says nothing about the hypothesis.",
}
SWAPPED = (f"This experiment supports the hypothesis on this prompt: the circuits of {CONTROLS} other prompts, put in the same way, did "
           "less. That is evidence, not proof, and it says nothing about other prompts.")
FAIR = (CONCLUSIONS["supported"] + " The 10 features the graph rates highest for this answer, each at its own word, were not among the comparisons, so it does not show that "
        "this {one} does more than those.")
LINK = " It is about the link from A to B. It does not show that the answer depends on A or on B."
TIGHT = "{token} starts at {before}, so the predicted {need} are {share} of all it can {way}."
NOT_DIRECT = "The fall itself was as large as predicted. Only the part about acting directly did not come true."
ONE_MODE = "The fall itself was as large as predicted with attention free, but not with attention fixed. The part about acting directly did not come true."
HALF_OPEN = " It was not checked at half strength here."
ALONE = "This is about the feature alone. Its group may still matter."
SINGLE = ("needed", "unexpected", "direct", "amplify")
REPEATABLE = ("needed", "unexpected", "direct")  # their first run switches one feature off, which a check on other prompts repeats
STRICT = ("needed", "unexpected", "contributes", "amplify", "together")  # comparable features exist for these


def compared(spec: PlanSpec, result: dict) -> dict:
    """What the comparisons really were. When too few similar features are active, the worker switches the same one off at several words
    (ADR-004 Amendment 1), so ten comparisons can be three features."""
    controls = [c.get("interventions") or [] for c in result.get("controls") or []]
    tested = spec.tests[0].params.interventions
    words = [i.position for i in tested]
    # The tested feature at another word is not a different feature.
    different = {tuple(sorted((i["layer"], i["feature"]) for i in c)) for c in controls if c} - {tuple(sorted((i.layer, i.feature) for i in tested))}
    return {"runs": len(controls), "different": len(different) if all(controls) else len(controls),
            "at_word": sum(in_place(words, c) for c in controls), "known": all(controls), "needed": enough_different(spec),
            "itself": sum(any((i["layer"], i["feature"]) in {(t.layer, t.feature) for t in tested} for i in c) for c in controls),
            "telling": telling(spec, result), "reached": _reached(spec, _moves(spec, result)),
            "away": _away(spec, _moves(spec, result))}


def _reached(spec: PlanSpec, moves: list[float]) -> int:
    """How many moved it the predicted way by the predicted size. A rise explains no part of a fall."""
    return sum(m * (-1 if spec.prediction.direction == "down" else 1) >= spec.prediction.min_change for m in moves)


def _away(spec: PlanSpec, moves: list[float]) -> int:
    """How many moved it the other way by that size."""
    return _reached(spec, [-m for m in moves])


def _moves(spec: PlanSpec, result: dict) -> list[float]:
    return [m for c in result.get("controls") or [] if (m := measure(spec, c)) is not None]


def telling(spec: PlanSpec, result: dict) -> int:
    """How many comparisons can say something: different features, at the tested word. Elsewhere a change often cannot do anything."""
    words = [i.position for i in spec.tests[0].params.interventions]
    return len({tuple((i["layer"], i["feature"]) for i in c["interventions"]) for c in result.get("controls") or [] if in_place(words, c.get("interventions") or [])})


def _spot(spec: PlanSpec) -> str:
    return "at the tested word" if len({i.position for i in spec.tests[0].params.interventions}) < 2 else "at all the tested words"


def weak(spec: PlanSpec, result: dict) -> str:
    """Said wherever a comparison is said to be passed, when most of it was no real test."""
    n = compared(spec, result)
    if not n["known"] or not n["runs"] or spec.tests[0].params.circuit_job_id or n["telling"] >= n["needed"]:
        return ""
    return (f" {'Only ' + str(n['telling']) if n['telling'] else 'None'} of these {n['runs']} comparisons changed a different {'pair' if spec.template == 'together' else 'feature'} "
            f"{_spot(spec)}, and a change elsewhere often does nothing. So this comparison is weak.")


def enough_different(spec: PlanSpec) -> int:
    """Each further prompt needs only ``min_controls`` comparisons, so it cannot need more different features than that."""
    return min(FEW, spec.min_controls)


def alike(spec: PlanSpec, result: dict) -> str:
    n, what = compared(spec, result), "pairs of features" if spec.template == "together" else "features"
    if not n["known"] or n["runs"] == 0:
        return f"{n['runs'] or CONTROLS} similar {what}"
    if n["at_word"] == n["runs"] == n["different"]:
        return f"{n['runs']} similar {what} at the same {'words' if len({i.position for i in spec.tests[0].params.interventions}) > 1 else 'word'}"
    return f"{n['runs']} comparisons with similar {what}, {n['at_word']} of them {_spot(spec)}" + (
        f" and only {n['different']} of them different" if n["different"] < n["runs"] else "") + (
        f" ({n['itself']} {'use' if n['itself'] > 1 else 'uses'} a tested feature itself, at another word)" if n["itself"] else "")


def closest(spec: PlanSpec, result: dict) -> str:
    """What the comparisons did, in numbers: the one that came nearest, and how many did nothing at all."""
    effect = measure(spec, free_run(result))
    moves = _moves(spec, result)
    if effect is None or not moves:
        return ""
    still, more = sum(abs(m) < STILL * spec.prediction.min_change for m in moves), sum(abs(m) >= abs(effect) for m in moves)
    reached = _reached(spec, moves)
    near = max(moves, key=abs)
    words = [i.position for i in spec.tests[0].params.interventions]
    here = [m for c in result.get("controls") or [] if in_place(words, c.get("interventions") or []) and (m := measure(spec, c)) is not None]
    text = f" The closest one: {_say(spec, near, effect)}, against {_say(spec, effect, near)}."
    if more:
        won = sorted((m for m in moves if abs(m) >= abs(effect)), key=abs, reverse=True)
        text = f" {'They' if more > 1 else 'It'} moved {thing(spec)} {listed([_say(spec, m, effect) for m in won])}, against {_say(spec, effect, won[-1])}."
    elif near and near * effect < 0:
        text += " It went the other way."
    away = _away(spec, moves)
    if (reached or away) and _reached(spec, [effect]):
        text += f" {reached} of the {len(moves)} moved {thing(spec)} the same way by the predicted size, and {away} the other way."
        text += f" Of the {len(here)} {_spot(spec)}, {_reached(spec, here)} did." if here and len(here) < len(moves) else ""
    size = f"{spec.prediction.min_change * STILL * 100:.2g}{'%' if spec.template == 'contributes' else ' points'}"
    return text + (f" {hardly(still, len(moves), size, thing(spec))}." if still else "")


def _words_shared(spec: PlanSpec, result: dict) -> str:
    """A random set takes its features from any word, also where the circuit hardly has any."""
    words = [i.position for i in spec.tests[0].params.interventions]
    same = [sum(i["position"] == w for i, w in zip(c["interventions"], words)) for c in result.get("controls") or [] if len(c.get("interventions") or []) == len(words)]
    return f" (on average, {sum(same) / len(same):.2g} of their {len(words)} features are at the same word as the one they replace)" if same else ""


def beat(spec: PlanSpec, result: dict) -> str:
    """The effect next to its comparisons, without a judgement."""
    effect = measure(spec, free_run(result))
    moves = _moves(spec, result)
    as_much = sum(effect is not None and abs(m) >= abs(effect) for m in moves)
    sets = f"{len(moves)} random sets of features, which are only loosely alike{_words_shared(spec, result)}"
    if as_much:
        return (f"{as_much} of its {len(moves)} comparisons moved {thing(spec)} as much or more (compared with "
                f"{sets if spec.tests[0].params.circuit_job_id else alike(spec, result)}).") + closest(spec, result)
    return f"It did more than each of {sets if spec.tests[0].params.circuit_job_id else alike(spec, result)}." + closest(spec, result)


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


def _say(spec: PlanSpec, x: float, other: float | None = None) -> str:
    return (percent if spec.template == "contributes" else signed)(x, other)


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


def fragile(result: dict) -> int:
    return sum(abs(float(c["delta_target_prob"])) >= MIN_CHANGE for c in result.get("controls") or [])


def _set_size(result: dict) -> str:
    n = len((result["controls"][0].get("interventions") or []))
    return f" (each switches off {n} features at once)" if n > 2 else ""


def each_alone(results: list[dict]) -> str:
    """Of a pair: what A and B do alone and on top of the other, in each attention mode that was measured."""
    out = []
    for mode, name in (("free", "With attention free"), ("frozen", "With attention fixed")):
        runs = [_run(r, mode) for r in results[:3]]
        if any(r is None for r in runs):
            out.append(f"{name}, this test did not run A and B alone, so it does not show what each one does there.")
            continue
        both, a, b = (float(r["delta_target_prob"]) for r in runs)
        out.append(f"{name}, A does {signed(a)} alone and {signed(both - b)} on top of B; B does {signed(b)} alone and {signed(both - a)} on top of A.")
    return " ".join(out)


def not_needed(results: list[dict]) -> list[str]:
    """Of a pair: which of the two does not lower the answer when it is switched off, alone or on top of the other."""
    both, a, b = (-float(free_run(r)["delta_target_prob"]) for r in results[:3])
    return [n for n, alone, rest in (("A", a, b), ("B", b, a)) if alone < ADDS_UP and both - rest < ADDS_UP]


def _checks(spec: PlanSpec, results: list[dict], half: dict | None, sign: int, effect: float | None, others: list[dict]) -> list[dict]:
    first, out = results[0], []
    need = spec.prediction.min_change
    moves = _moves(spec, first)

    if _by_circuits(spec):
        out.append(_random_sets(spec, effect, others) if spec.template_version >= 4 else
                   _other_circuits(effect, others, len(spec.confirm) - 1))
    elif not spec.prediction.beats_controls:
        out.append(_check("controls", "Compared with other features", "not_possible",
                          "There is no tested way to choose comparable features for this experiment."))
    elif spec.template_version >= 7 and len(moves) < spec.min_controls and effect is not None and any(abs(m) >= abs(effect) for m in moves):
        # More comparisons could not repair this (Amendment 5).
        out.append(_check("controls", "Compared with other features", "failed",
                          f"Only {len(moves)} {'comparison was' if len(moves) == 1 else 'comparisons were'} possible, and {spec.min_controls} are needed. {beat(spec, first)}"))
    elif len(moves) < spec.min_controls or effect is None:
        out.append(_check("controls", "Compared with other features", "not_possible",
                          f"Only {len(moves)} {'comparison was' if len(moves) == 1 else 'comparisons were'} possible, and {spec.min_controls} are needed."
                          + (f" They use only {n} different {'feature' if n == 1 else 'features'}." if 0 < (n := compared(spec, first)["different"]) < len(moves) else "")))
    elif not all(abs(effect) > abs(m) for m in moves):
        out.append(_check("controls", "Compared with other features", "failed", beat(spec, first)))
    else:
        out.append(_check("controls", "Compared with other features", "passed" if spec.template in STRICT or spec.template == "direct" else "partly", beat(spec, first)))
    if spec.prediction.beats_controls and effect is not None and sign * effect < 0 and out[-1]["status"] in ("passed", "partly"):
        out[-1]["status"] = "not_possible"
        out[-1]["text"] += " But it did not move the predicted way, so this does not count."

    few = compared(spec, first)
    there = few["at_word"] if spec.template_version >= 6 else few["different"]  # only those at the tested word count (Amendment 4)
    if few["known"] and out[-1]["status"] == "passed" and min(there, few["different"]) < enough_different(spec) and spec.template in (*STRICT, "direct"):
        rule = spec.template_version >= 5
        out[-1]["status"] = "partly" if rule else "warning"  # those approved before Amendment 3 keep their verdict
        out[-1]["text"] += (f" Only {few['different']} different {'feature was' if few['different'] == 1 else 'features were'} compared, " if few["different"] <= there else
                            f" Only {there} {'was' if there == 1 else 'were'} at the tested word, ") + (
            f"and {enough_different(spec)} are needed for \"supported\"." if rule else "so this comparison is weak. Tests approved under later rules need more.")
        if spec.template_version < 6 and out[-1]["status"] == "partly" and all(abs(m) < NOTHING for m in moves):
            out[-1]["status"] = "not_possible"  # partially supported either way
            out[-1]["text"] += " None of the comparisons moved it at all, so they say nothing."
    elif out[-1]["status"] == "passed" and (poor := weak(spec, first)):
        out[-1]["status"] = "warning"
        out[-1]["text"] += poor
    if n := len(first.get("controls_left_out") or []):
        out[-1]["text"] += (f" {n} similar feature{'s were' if n != 1 else ' was'} left out, because the graph rates "
                            f"{'them' if n != 1 else 'it'} among its 10 highest for this answer. {'They' if n != 1 else 'It'} may do as much or more.")

    fixed = _run(first, "frozen")
    other = measure(spec, fixed) if fixed else None
    if other is None or effect is None or _run(first, "free") is None:
        out.append(_check("modes", "Both attention modes", "not_possible", "Only one attention mode was measured."))
    else:
        same = (sign * effect >= need) == (sign * other >= need)
        out.append(_check("modes", "Both attention modes", "passed" if same else "failed",
                          f"{_say(spec, effect)} with attention free, {_say(spec, other)} with attention fixed." + (
                              "" if not same else (" The two are far apart." if abs(effect - other) >= FAR_APART and max(abs(effect), abs(other)) >= 2 * min(
                                  abs(effect), abs(other)) else "") + (" Both move the predicted way, by at least the predicted size." if sign * effect >= need else
                              " They agree only in that neither moves the predicted way by the predicted size.")) + (
                              " They point in opposite directions." if effect * other < 0 and max(abs(effect), abs(other)) >= AGAINST and min(abs(effect), abs(other)) >= AGAINST / 4 else "")))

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
        said = f"alone moves the answer by less than {points(ADDS_UP)}, and both together end up less than {points(ADDS_UP)} further from the start than the other one alone. "
        if spec.template_version >= 6:  # "needed" means that switching it off lowers the answer: raising it does not count
            idle = not_needed(results)
            said = f"does not lower the answer by {points(ADDS_UP)}, alone or on top of the other. "
        out.append(_check("each", "What each feature does", "failed" if idle else "warning" if not_needed(results) else "passed", (
            f"With attention free, switching off {' or '.join(idle)} {said}" if idle else "") + each_alone(results)))

    big = fragile(first)
    if big >= FRAGILE:
        out.append(_check("fragile", "Is the prompt fragile?", "warning",
                          f"{big} of {len(first['controls'])} comparisons{_set_size(first)} moved the answer by {points(MIN_CHANGE)} or more, so other changes can move it too."))
    if spec.checks.broad:
        out.append(_check("broad", "General features", "warning",
                          "A switched-off feature fires on over 1% of all text, so the effect may not be about this prompt."))
    return out


def _against_graph(spec: PlanSpec, result: dict, sign: int) -> str | None:
    """The answer moved the way the graph says it should not (reported whatever the verdict)."""
    delta = float(free_run(result)["delta_target_prob"])
    if spec.template == "contributes" and (b := measure(spec, free_run(result))) is not None and sign * b <= -spec.prediction.min_change / 2:
        return f"Goes against the graph: with attention free, B moved {percent(b)}, the opposite of what the graph suggests."
    if abs(delta) < AGAINST:
        return None
    if (result.get("evidence") or {}).get("graph_direction") == "disagrees" or (spec.template != "contributes" and sign * delta < 0):
        fixed = _run(result, "frozen")
        return (f"Goes against the graph: with attention free, {show(spec.target.token)} moved {signed(delta)}, the opposite of what the graph suggests."
                + (f" With attention fixed, it moved {signed(float(fixed['delta_target_prob']))}." if fixed else ""))
    return None


NOT_EXCLUDED = " This does not exclude the other explanation."
LOOSELY = " They are too loosely alike to say much about the other explanation."


def _rival(spec: PlanSpec, checks: list[dict], appeared: bool, results: list[dict], direct: bool = True) -> str:
    """What the comparisons say about the other explanation. Never that it is excluded: a few similar changes cannot show that."""
    controls, first = next(c for c in checks if c["key"] == "controls"), results[0]
    if not appeared and any(c["key"] == "modes" and c["status"] == "failed" for c in checks):
        return "Cannot be said: the predicted effect appeared only with attention fixed, and the comparisons were run with attention free."
    if not appeared:
        return "Does not apply: the predicted effect did not appear, so there is nothing to explain."
    if _by_circuits(spec):
        new = spec.template_version >= 4
        return {"failed": f"Not excluded: {'a random set' if new else 'another circuit'} raised the answer as much.",
                "not_possible": "Not tested: there was not enough to compare with.",
                "skipped": "Not tested: the first run already settled the verdict."}.get(controls["status"], controls["text"] + (LOOSELY if new else NOT_EXCLUDED))
    if controls["status"] == "not_possible":
        return "Not tested: there was not enough to compare with."
    if spec.template == "two_prompts":
        here, there = (-float(free_run(r)["delta_target_prob"]) / max(float(free_run(r)["target_prob_before"]), 1e-9) for r in results[:2])
        return (f"Not tested. The answer lost {here * 100:.0f}% of its probability here ({places(spec, 0)} switched off) and {there * 100:.0f}% on the other prompt "
                f"({places(spec, 1)} switched off). That does not show why.")
    if spec.template == "direct":
        if not direct:
            return "Does not apply: most of the effect went away when the later features were held, so it does not act mostly directly."
        return "Not excluded: only the features that were held are covered. Routes the graph does not show stay open."
    if controls["status"] == "failed":
        effect, moves = measure(spec, free_run(first)), _moves(spec, first)
        same = any(abs(m) >= abs(effect) and m * effect > 0 for m in moves)
        return ("Not excluded: " if same else "Not settled, because what did as much went the other way: ") + beat(spec, first)
    if controls["status"] == "partly" and spec.template not in STRICT:
        return beat(spec, first) + LOOSELY
    if poor := weak(spec, first):
        return beat(spec, first) + poor
    return beat(spec, first) + NOT_EXCLUDED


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
    elif "modes" in failed and spec.template_version >= 7 and main[0]["met"] and any(p["met"] is False for p in main):
        verdict = "not_supported"  # the attention modes disagree about the fall, but another part has failed anyway (Amendment 5)
        reasons = [f"Did not come true: {p['text']}. Measured: {p['measured']}." for p in main if p["met"] is False] + [f"{failed['modes']['name']}: {failed['modes']['text']}"]
    elif "modes" in failed:
        verdict, reasons = "inconclusive", ["The effect moves the predicted way by the predicted size in only one attention mode. " + failed["modes"]["text"]]
    elif spec.template != "contributes" and room < need:
        verdict, reasons = "inconclusive", [
            f"{show(spec.target.token)} starts at {before * 100:.1f}%, so it cannot {'fall' if sign < 0 else 'rise'} by {points(need)}."]
    elif main[0]["met"] is None or (main[0]["met"] and any(p["met"] is None for p in main)):
        verdict, reasons = "inconclusive", [f"Could not be measured: {p['text']} ({p['measured']})." for p in main if p["met"] is None]
    elif any(p["met"] is False for p in main):
        verdict, reasons = "not_supported", [f"Did not come true: {p['text']}. Measured: {p['measured']}." for p in main if p["met"] is False]
        if spec.template != "contributes" and need > room / 2:
            reasons.append(TIGHT.format(token=show(spec.target.token), before=f"{before * 100:.1f}%", need=points(need), share=f"{need / room * 100:.0f}%", way="lose" if sign < 0 else "gain"))
    else:
        counts = ("controls", "modes", "range", "each", *(() if _by_circuits(spec) else ("half",)))
        lacking = [c for c in checks if c["key"] in counts and c["status"] not in ("passed", "warning")]
        if half is None and len(lacking) > 1:
            lacking = [c for c in lacking if c["key"] != "half"]  # it was skipped because of the others
        verdict, reasons = ("partial", [f"{c['name']}: {c['text']}" for c in lacking]) if lacking else (
            "supported", ["Every part of the prediction came true, and every safeguard that decides the verdict held."])
        if spec.template != "contributes" and need > room / 2:
            reasons.append(TIGHT.format(token=show(spec.target.token), before=f"{before * 100:.1f}%", need=points(need), share=f"{need / room * 100:.0f}%", way="lose" if sign < 0 else "gain"))
        reasons += [f"Warning, {c['name'].lower()}: {c['text']}" for c in checks if c["status"] == "warning" and c["key"] not in ("half", "controls") and verdict == "supported"]
    conclusion = CONCLUSIONS[verdict]
    if verdict == "not_supported" and spec.template == "two_prompts":
        conclusion = "The prediction did not come true. It is about two prompts."
    if verdict == "supported":
        conclusion = SWAPPED if _by_circuits(spec) else (FAIR if _fair(results[0]) else conclusion).replace(
            "{alike}", alike(spec, results[0])).replace("{one}", "pair" if spec.template == "together" else "feature") + (
            LINK if spec.template == "contributes" else "") + weak(spec, results[0])
        if weak(spec, results[0]):
            conclusion = conclusion.replace("This experiment supports the hypothesis on this prompt:", "This experiment gives weak support to the hypothesis on this prompt:")
            reasons[0] = "Every part of the prediction came true. The rules this test was approved under asked no more of the comparisons, which were weak."
    if spec.template == "together" and verdict in ("supported", "partial"):
        for x in not_needed(results):
            conclusion = conclusion.replace("supports the hypothesis", "supports only a part of the hypothesis").replace("weak support to the hypothesis", "weak support to only a part of the hypothesis")
            conclusion += f" It does not show that {x} is needed: with attention free, switching {x} off did not lower the answer by {points(ADDS_UP)}, alone or on top of the other."
    if spec.template == "direct" and verdict == "supported":
        conclusion += " That it acts mostly directly rests on one run with the later features held, without comparisons and not repeated at half strength."
        if (held := float(free_run(results[1])["delta_target_prob"])) < effect - ADDS_UP:
            conclusion += f" In that run the fall was larger ({signed(held)}, against {signed(effect)}), so the later features work against {points(effect - held)} of it."
    if verdict == "not_supported" and spec.template in (*SINGLE, "contributes"):
        conclusion = f"{conclusion} {(NOT_DIRECT if 'modes' not in failed else ONE_MODE) + (HALF_OPEN if half is None else '') if spec.template == 'direct' and main[0]['met'] else ALONE}"
        if spec.template == "direct" and not main[0]["met"]:
            conclusion += " There was no fall as large as predicted, so it does not show whether the feature acts directly or through later features."
    return {"id": verdict, "label": LABELS[verdict], "reasons": reasons, "conclusion": conclusion, "checks": checks, "compared": compared(spec, results[0]),
            "rival": _rival(spec, checks, main[0]["met"] is True, results, main[-1]["met"] is not False), "against_graph": _against_graph(spec, results[0], sign)}


CAPS = {"runs": "The app runs this model correctly, but on this model random features pass this kind of test too often, or that was not checked",
        "not_checked": "This model did not pass the app's own check, or was never checked"}


def cap(spec: PlanSpec, verdict: dict) -> dict:
    """On a model that did not pass the whole check of ADR-014, no test ends higher than "partially supported"."""
    if verdict["id"] != "supported" or spec.model_check not in CAPS:
        return verdict
    return verdict | {"id": "partial", "label": LABELS["partial"], "conclusion": CONCLUSIONS["partial"],
                      "reasons": [f"{CAPS[spec.model_check]}. So no test on it can end higher than \"partially supported\".", *verdict["reasons"][1:]]}


def effect_label(outcome: dict, verdict: dict) -> str | None:
    """Level 2 is about one comparison. When another check on the same effect did not hold, the label says so. The checks of a link
    are about B, and its level is about the answer."""
    if any(p["text"].startswith("B ") for p in outcome["parts"]):
        a = outcome.get("answer") or {}
        if outcome["evidence_level"] == 2 and a.get("fixed") is not None and abs(a["fixed"]) < MIN_CHANGE <= abs(a["moved"]):
            return f"{outcome['evidence_label']}. This is with attention free only: with attention fixed, the answer moved {signed(a['fixed'])}"
        if outcome["evidence_level"] == 2 and a.get("half") is not None and a["half"] / a["moved"] < HALF_KEEPS:
            return f"{outcome['evidence_label']}. At half strength, the answer moved only {signed(a['half'])}, less than a quarter of {signed(a['moved'])}"
        return outcome["evidence_label"]
    failed = [c["name"].lower() for c in verdict["checks"] if c["key"] in ("modes", "half", "range", "each") and c["status"] == "failed"]
    failed += [c["name"].lower() + " (only in part)" for c in verdict["checks"] if c["key"] == "controls" and c["status"] == "partly"]
    label = outcome["evidence_label"]
    return label if outcome["evidence_level"] != 2 or not failed else f"{label}. Not all checks held: {', '.join(failed)}"


def failed_run(message: str | None) -> dict:
    return {"id": "invalid", "label": LABELS["invalid"], "reasons": [f"A run did not finish: {message}"],
            "conclusion": CONCLUSIONS["invalid"], "checks": [], "rival": "Not tested: the experiment did not finish.",
            "against_graph": None}


def wants_confirmation(spec: PlanSpec, results: list[dict]) -> bool:
    """The first test passed. When a safeguard already failed, a second run cannot change the verdict."""
    v = assess(spec, results)
    return v["id"] in ("supported", "partial") and not any(c["status"] == "failed" for c in v["checks"])


# -- several prompts (level 3) ---------------------------------------------------------------------


SAYS = {True: "yes", False: "no", None: "open"}


def one_prompt(spec: PlanSpec, test: PlanTest) -> PlanSpec:
    """One prompt of a several-prompts check, as the ordinary experiment it is."""
    return spec.model_copy(update={"template": "needed", "tests": [test], "target": test.target or spec.target})


def needed_prompts(n: int) -> int:
    return math.ceil(ROBUST_SHARE * n - 1e-9)


def on_prompt(spec: PlanSpec, result: dict, half: dict | None, v: dict) -> tuple[bool | None, str]:
    """Whether one of several prompts supports the hypothesis, and why not. Open (None) only if nothing that was measured has ruled it
    out (ADR-010 Amendment 5). ``spec`` and ``v`` are those of this prompt alone."""
    if v["id"] == "supported":
        return True, ""
    if v["id"] == "invalid":
        return None, v["reasons"][0]
    status = {c["key"]: c for c in v["checks"]}
    run, need = free_run(result), spec.prediction.min_change
    effect, moves = float(run["delta_target_prob"]), _moves(spec, result)
    low = float(run["target_prob_before"]) < need
    failed = []
    if effect > -need and not low:
        failed.append(f"The answer moved {signed(effect)}, and a fall of {points(need)} was needed.")
    if more := sorted((m for m in moves if abs(m) >= abs(effect)), key=abs, reverse=True):
        failed.append(f"{len(more)} of {len(moves)} comparisons moved the answer as much or more: {listed([signed(m, effect) for m in more])}, against {signed(effect, more[-1])}.")
    if effect <= -need and status["modes"]["status"] == "failed":
        failed.append(f"The answer fell enough in only one attention mode: {status['modes']['text']}")
    failed += [status[k]["text"] for k in ("half", "range") if status[k]["status"] == "failed"]
    if failed:
        return False, " ".join(failed)
    if low:
        return None, v["reasons"][0]
    return None, next((c["text"] for k in ("controls", "range", "half") if (c := status[k])["status"] != "passed"), v["reasons"][0])


def assess_across(spec: PlanSpec, results: list[dict], halves: list[dict | None]) -> dict:
    each = [assess(one_prompt(spec, t), [r], h) for t, r, h in zip(spec.tests, results, halves)]
    n = len(each) + len(spec.absent)
    need = needed_prompts(n)
    count = {k: sum(v["id"] == k for v in each) for k in LABELS}
    undecided = count["inconclusive"] + count["invalid"]
    says = [on_prompt(one_prompt(spec, t), r, h, v) for t, r, h, v in zip(spec.tests, results, halves, each)]
    left = sum(x is None for x, _ in says)
    if spec.template_version >= 7:
        verdict = "supported" if count["supported"] >= need else "inconclusive" if count["supported"] + left >= need else "not_supported"
    elif count["supported"] >= need:
        verdict = "supported"
    elif count["supported"] + undecided >= need:
        verdict = "inconclusive"
    elif count["supported"] + count["partial"] + undecided >= need:
        verdict = "partial"
    else:
        verdict = "not_supported"
    good = [compared(one_prompt(spec, t), r) for t, r, v in zip(spec.tests, results, each) if v["id"] == "supported"]
    poor = sum(c["known"] and c["telling"] < c["needed"] for c in good)
    thin = "" if not poor else (f" On {poor} of these {len(good)}, fewer than {spec.min_controls if spec.min_controls < FEW else FEW} comparisons changed a different feature at the tested "
                                "words. So it is weak evidence there.")
    if repeats := sum(c["known"] and c["different"] < c["needed"] for c in good):
        thin += (f" On {repeats} of them, fewer than {spec.min_controls if spec.min_controls < FEW else FEW} different features were compared at all: "
                 "the same feature was used at several words.")
    asked = ", ".join(dict.fromkeys(show((t.target or spec.target).token) for t in spec.tests))
    was = spec.features[0]
    spots = sorted(len(t.params.interventions) for t in spec.tests)
    place = (f" On the first prompt it was switched off at {show(was.word)} (token {was.position}). The measured values name the tokens on these prompts"
             + (f": {spots[0]}{f' to {spots[-1]}' if spots[-1] != spots[0] else ''} {'word' if spots[-1] == 1 else 'words'} on each." if spots else "."))
    conclusions = {
        "supported": f"Switching the same feature off lowered the answer by at least {points(spec.prediction.min_change)}, by more than each comparison that was run there, and at half strength by at least a quarter as much, on {count['supported']} of the {n} prompts "
                     f"chosen before the test ({need} were needed). It was switched off at every "
                     f"word where a prompt's graph has it.{place}{thin} Other kinds of prompt were not tested.",
        "partial": f"Too few prompts passed every safeguard: {count['supported']} of the {n} did, and {need} were needed.{place}{thin}",
        "inconclusive": (f"{count['supported']} of the {n} prompts support it and {left} {'is' if left == 1 else 'are'} open. {need} were needed, so this check cannot say." if spec.template_version >= 7 else
                         f"Under the rules this test was approved with, a prompt counts as undecided also when a part of it failed. So this is not \"not supported\", although {count['supported']} of the {n} prompts "
                         f"support it, {left} {'is' if left == 1 else 'are'} open and {need} were needed.") + place + thin,
        "not_supported": f"The feature was shown to be needed on {count['supported']} of the {n} prompts{f', {left} ' + ('is' if left == 1 else 'are') + ' open' if left else ''}, and {need} were needed. So this check did not "
                         f"show that it holds for these prompts.{place}{thin}" + (f" {len(spec.absent)} of them {'was' if len(spec.absent) == 1 else 'were'} not run." if spec.absent else "") + (
                             f" The answers measured were {asked}. A prompt with another kind of answer than the first one says little." if asked else ""),
    }

    def why(r: dict, h: dict | None, v: dict, no: str) -> str:
        if v["id"] != "supported" or h is None:
            return no or v["reasons"][0]
        full, weak = (signed(float(free_run(x)["delta_target_prob"])) for x in (r, h))
        return f"The answer moved {full}, and {weak} at half strength, where at least a quarter of the full effect was needed."

    reasons = [f"{show(t.params.prompt)}: {SAYS[x]}. {why(r, h, v, no)}" + (
        f" {beat(one_prompt(spec, t), r)}" if v["id"] == "supported" and spec.template_version >= 3 else "")
        for t, r, h, v, (x, no) in zip(spec.tests, results, halves, each, says)]
    reasons += [f"{show(p)}: not tested, and counted against the hypothesis. The feature is not in this prompt's graph." for p in spec.absent]
    against = [v["against_graph"] for v in each if v["against_graph"]]
    # Of the prompts that support it, the worst in each respect.
    weakest = {k: (max if k in ("reached", "away", "itself") else min)(c[k] for c in good) for k in good[0]} | {"thin": poor, "prompts": len(good)} if good else None
    moved = [{"answer": show((t.target or spec.target).token), "before": float(free_run(r)["target_prob_before"]), "moved": float(free_run(r)["delta_target_prob"]),
              "supported": x is True, "says": x} for t, r, (x, _) in zip(spec.tests, results, says)]
    return {"id": verdict, "label": LABELS[verdict], "reasons": reasons, "conclusion": conclusions[verdict], "checks": [], "compared": weakest,
            "rival": "Judged for each prompt separately.", "against_graph": " ".join(against) or None,
            "prompts": {"supported": count["supported"], "open": left, "tested": n, "needed": need, "moved": moved}}
