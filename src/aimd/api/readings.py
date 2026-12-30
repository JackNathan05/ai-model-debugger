"""What the stronger circuit tests say, in fixed words (ADR-016). Pure functions over saved results; the app, its reports and the experiments all use these.

The limits were fixed before any run. Nothing here calls a circuit complete.
"""

from __future__ import annotations

from aimd.api.plans import percent, points, show, signed

ENOUGH = 0.5  # of what all features together give the answer
BY_CHANCE = 10  # comparisons that must be beaten
TOGETHER = 0.03  # an interaction smaller than this is not reported
ALONE_SMALL, BOTH_LARGE = 0.05, 0.10  # "can replace each other"
FALL, HALF_KEEPS = 0.05, 0.25  # the circuit test of the app
PROMPTS, SHARE = 5, 0.8


def _run(result: dict, mode: str) -> dict | None:
    return next((r for r in result["runs"] if r["mode"] == mode), None)


def enough(r: dict) -> dict:
    """Does the circuit keep the answer when every other active feature is off?"""
    run, token, n = _run(r, "free") or r["runs"][0], show(r["target"]["token"]), len(r["features"])
    share, others = run["share"], run["control_probs"]
    better = sum(q >= run["prob_alone"] for q in others)
    if share is None:
        return {"id": "no_room", "text": f"All features together hardly matter for {token} here, so this test cannot say what the circuit gives alone."}
    ok = share >= ENOUGH and better == 0 and len(others) >= BY_CHANCE
    numbers = (f"{token} has {run['prob_full'] * 100:.1f}% in the unchanged model, {run['prob_empty'] * 100:.1f}% with every active feature off, and "
               f"{run['prob_alone'] * 100:.1f}% with only these {n} features on: {max(share, 0) * 100:.0f}% of what the features give it (counted in log-odds).")
    if ok:
        text = f"On this prompt, the circuit alone keeps at least half of what all {r['n_active']:,} active features give, and more than each of {len(others)} random sets."
    elif share < ENOUGH:
        text = "The circuit alone is not enough: less than half is left. Other features matter too."
    elif better:
        text = f"The circuit alone keeps half, but {better} of {len(others)} random sets of the same size {'do' if better > 1 else 'does'} as well, so this says nothing about the circuit."
    else:
        text = f"The circuit alone keeps half, but only {len(others)} random sets could be compared, and {BY_CHANCE} are needed."
    return {"id": "enough" if ok else "not_enough", "text": f"{text} {numbers} The part of the model that features miss stayed on."}


def interaction(r: dict) -> dict:
    run, token = _run(r, "free") or r["runs"][0], show(r["target"]["token"])
    before = run["prob_before"]
    a, b, both, extra = run["prob_a"] - before, run["prob_b"] - before, run["prob_both"] - before, run["extra_points"]
    others = [c["extra_points"] for c in r["controls"]]
    as_much = sum(abs(x) >= abs(extra) for x in others)
    numbers = f"{token}: A off {signed(a)}, B off {signed(b)}, both off {signed(both)}. That is {signed(extra)} away from simply adding up."
    if len(others) < BY_CHANCE:
        return {"id": "not_known", "text": f"Only {len(others)} similar pairs could be compared, and {BY_CHANCE} are needed. {numbers}"}
    if abs(a) < ALONE_SMALL and abs(b) < ALONE_SMALL and -both >= BOTH_LARGE and all(-(c["prob_both"] - c["prob_before"]) < -both for c in r["controls"]):
        return {"id": "replace", "text": f"A and B can replace each other on this prompt: each one off does little, both off do much, and more than each of {len(others)} similar pairs. {numbers}"}
    if abs(extra) >= TOGETHER and not as_much:
        kind = "more" if extra * both > 0 else "less"
        return {"id": "interaction", "text": f"A and B interact on this prompt: together they do {kind} than their effects added up, by more than in each of {len(others)} similar pairs. {numbers}"}
    why = f"the difference is below {points(TOGETHER)}" if abs(extra) < TOGETHER else f"{as_much} of {len(others)} similar pairs show as large a difference"
    return {"id": "none", "text": f"No interaction found: {why}. {numbers}"}


def head_views(r: dict) -> dict:
    """The graph, the heads and the measurement next to each other, never as one number. Says where they disagree."""
    token, moved, held = show(r["target"]["token"]), r["moved"], [h for h in r["holds"] if not h["random"]]
    notes = []
    if abs(moved) >= 0.01 and r["total"] * moved > 0:  # a feature that raises the answer should lower it when switched off
        notes.append("The graph and the measurement disagree: the graph says this feature "
                     f"{'raises' if r['total'] > 0 else 'lowers'} {token}, but switching it off moved it {signed(moved)}.")
    through = sum(abs(h["amount"]) for h in r["heads"])
    if not through and not r["straight"]:
        notes.append("The graph has no connection from this feature to the answer.")
    chance = [abs(h["moved_output_held"] - moved) for h in r["holds"] if h["random"]]
    carriers = [h for h in held if abs(h["moved_output_held"] - moved) >= 0.01 and abs(h["moved_output_held"] - moved) > max(chance, default=0)
                and abs(h["moved_output_held"]) < abs(moved)]
    if abs(moved) < 0.01:
        measured = f"Switching the feature off moved {token} by {signed(moved)}, too little to test which head carries it."
    elif carriers:
        measured = "Measured: " + "; ".join(f"with head {h['head']} of layer {h['layer']} kept as normal, the effect is {signed(h['moved_output_held'])} instead of {signed(moved)}" for h in carriers) + "."
    else:
        measured = f"Measured: no single one of these heads carries a clear part of the effect ({signed(moved)}). Several may share it."
    return {"id": "disagree" if notes else "agree", "text": " ".join([measured, *notes]), "carriers": [[h["layer"], h["head"]] for h in carriers]}


def circuit_needed(moves: dict[str, float], half: float, others: list[float]) -> bool:
    """The app's circuit test: at least 5 points in both attention modes, more than 10 random sets, a quarter left at half strength."""
    return (max(moves.values()) <= -FALL and len(others) >= BY_CHANCE and all(abs(o) < abs(moves["free"]) for o in others) and half <= HALF_KEEPS * moves["free"])


def on_prompts(r: dict) -> dict:
    """The whole test of a circuit, prompt by prompt. The first one is the prompt it was found on."""
    rows = []
    for p in r["prompts"]:
        if not p["n_features"]:
            rows.append({"prompt": p["prompt"], "needed": False, "enough": False, "text": "None of the circuit's features is active here."})
            continue
        need, alone = circuit_needed(p["moved"], p["half"], p["random_moved"]), enough(p["alone"])
        rows.append({"prompt": p["prompt"], "needed": need, "enough": alone["id"] == "enough",
                     "text": f"{show(p['target']['token'])}: {signed(p['moved']['free'])} with the circuit off, against at most {signed(min(p['random_moved'], default=0.0))} with a random set. {alone['text']}"})
    home, rest = rows[0], rows[1:]
    good = sum(x["needed"] and x["enough"] for x in rest)
    ok = home["needed"] and home["enough"] and len(rest) >= PROMPTS and good >= SHARE * len(rest)
    if ok:
        text = f"Well tested on these prompts: here and on {good} of {len(rest)} other prompts, the answer needs the circuit and the circuit alone keeps at least half of it."
    elif not (home["needed"] and home["enough"]):
        lacks = [w for w, x in (("the answer does not clearly need it", home["needed"]), ("it is not enough alone", home["enough"])) if not x]
        text = f"Not well tested: on its own prompt, {' and '.join(lacks)}."
    elif len(rest) < PROMPTS:
        text = f"Needed and enough on its own prompt. For \"well tested\", {PROMPTS} other prompts of the same kind are needed, and {len(rest)} were given."
    else:
        text = f"Needed and enough on its own prompt, but only on {good} of {len(rest)} other prompts."
    return {"id": "well_tested" if ok else "not_well_tested", "text": text, "prompts": rows}


READ = {"alone": enough, "interact": interaction, "heads": head_views, "elsewhere": on_prompts}


def reading(result: dict) -> dict | None:
    fn = READ.get(result.get("kind"))
    return fn(result) if fn else None


__all__ = ["READ", "circuit_needed", "enough", "head_views", "interaction", "on_prompts", "percent", "reading"]
