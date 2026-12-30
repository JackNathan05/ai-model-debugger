"""Competing explanations (ADR-019): is it this, or that? No I/O.

Two or three explanations are locked together with what each expects of every test. A test on which all agree is left out. Fixed rules say which
explanation is favoured, if any. "None of these" is always possible.

What an explanation claims: the answer depends on its own part, and not on the parts the others name. If the answer needs both, both come out wrong, and
that is what the report says.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

from aimd.api.plans import MIN_CHANGE, signed
from aimd.contracts import (
    ElsewhereParams,
    Explanation,
    FeatureIntervention,
    FeatureSite,
    HeadsParams,
    InterveneParams,
    SwapGroup,
    SwapsParams,
)

MOST, CONTROLS, OTHERS, SOURCES = 3, 10, 5, 4  # explanations, random sets, other prompts, replacements per test
HOLDS = 4  # of 5 other prompts
BACK = 0.5  # share of the loss that comes back when the second part is held
FILLERS = ("something", "anything", "nothing", "one")
WORD = re.compile(r"\S+")
KINDS = {"off": "Switch it off", "rest": "Switch off the rest of the word", "swap": "Replace the word", "held": "Hold the next feature", "head": "Hold one attention head"}


def split(prompt: str) -> list[str]:
    return WORD.findall(prompt)


def swapped(prompt: str, words: list[int], source: list[str] | str) -> str:
    """The prompt with these words replaced: by the words at the same places of another prompt, or by a filler. Punctuation at the end stays."""
    found = list(WORD.finditer(prompt))
    out, at = [], 0
    for i, m in enumerate(found):
        if i in words:
            core = m.group().rstrip(".,;:!?\"')")
            new = source if isinstance(source, str) else source[i].rstrip(".,;:!?\"')")
            out.append(prompt[at:m.start()] + new + m.group()[len(core):])
            at = m.end()
    return "".join(out) + prompt[at:]


def swaps(prompt: str, words: list[int], others: list[str]) -> list[str]:
    """Up to twice SOURCES versions of the prompt. Prompts of the same form come first, because their words fit."""
    n = len(split(prompt))
    alike = [split(o) for o in others if len(split(o)) == n]
    return list(dict.fromkeys(p for s in [*alike, *FILLERS] if (p := swapped(prompt, words, s)) != prompt))[:2 * SOURCES]


# -- what can be claimed ------------------------------------------------------------------------------------------------------------------------------------


def word_at(words: dict, position: int) -> int | None:
    return next((i for i, w in enumerate(words["words"]) if position in w["positions"]), None)


def name(f: FeatureSite) -> str:
    return f"L{f.layer}:{f.feature}"


def text_of(e: Explanation, words: dict) -> str:
    if e.kind == "habit":
        return "It is a general habit: the model says this whatever these words are"
    if e.kind == "words":
        return "It depends on " + " and ".join(f'"{words["words"][i]["text"]}"' for i in e.words)
    first = e.features[0]
    at = word_at(words, first.position)
    where = f' at "{words["words"][at]["text"]}"' if at is not None else ""
    return {"feature": f"It depends on feature {name(first)}{where}",
            "route": f"It goes from {name(first)}{where} through {name(e.features[-1])}",
            "attention": f"One attention head carries {name(first)}{where} to the answer"}[e.kind]


def candidates(words: dict, circuit: dict, others: list[str], prompt: str) -> list[dict]:
    """What the app can offer for this prompt, and which ones it would take. The last word is left out: everything ends there."""
    out: list[dict] = []
    last_word = len(words["words"]) - 1

    def add(**what: Any) -> str:
        e = Explanation(id=f"C{len(out) + 1}", **what)
        e.text = text_of(e, words)
        out.append({"explanation": e.model_dump(mode="json"), "swaps": swaps(prompt, e.words, others)[:SOURCES] if e.kind == "words" else []})
        return e.id

    ranked = sorted((w["moved"]["free"], i) for i, w in enumerate(words["words"]) if i != last_word and w["n_features"])
    by_word = {i: add(kind="words", words=[i]) for _, i in ranked[:8]}
    seen: dict[tuple, list[FeatureSite]] = {}
    ids = {}
    for f in circuit["features"]:
        ids[f["id"]] = FeatureSite(layer=f["layer"], position=f["position"], feature=f["feature"])
        if f["net"] > 0 and not f.get("broad"):
            seen.setdefault((f["layer"], f["feature"]), []).append(ids[f["id"]])
    top = [v for v in seen.values() if all(word_at(words, s.position) not in (None, last_word) for s in v)][:4]
    features = [add(kind="feature", features=v) for v in top]
    for p in circuit["pathways"]:
        chain = [ids[n] for n in p["nodes"] if n in ids]
        if p["sign"] > 0 and p["in_circuit"] and len(chain) >= 2 and word_at(words, chain[0].position) != last_word:
            add(kind="route", features=[chain[0], chain[-1]])
            break
    if top:
        add(kind="attention", features=top[0][:1])
    habit = add(kind="habit")
    by_id = {c["explanation"]["id"]: Explanation.model_validate(c["explanation"]) for c in out}
    want = [*list(by_word.values())[:2], *features[:1]]
    chosen: list[str] = [habit]
    for c in want:
        if len(chosen) < MOST and not agree([by_id[x] for x in [*chosen, c]], words):
            chosen.insert(-1, c)
    for c in out:
        c["proposed"] = c["explanation"]["id"] in chosen
    return out


# -- what each expects ------------------------------------------------------------------------------------------------------------------------------------


def span(e: Explanation, words: dict) -> set[int]:
    return set(e.words) or {w for f in e.features if (w := word_at(words, f.position)) is not None}


def expects(e: Explanation, trial: dict, words: dict) -> bool | None:
    """True: this test should lower the answer (or, for "held" and "head", bring it back). None: the explanation says nothing about it."""
    kind, on, sites = trial["kind"], set(trial["words"]), {(f["layer"], f["position"], f["feature"]) for f in trial["features"]}
    mine = {(f.layer, f.position, f.feature) for f in e.features}
    if kind in ("held", "head"):
        return True if e.id == trial["of"] else False if e.kind == "habit" or (mine and mine == {(f["layer"], f["position"], f["feature"]) for f in trial["first"]}) else None
    if e.kind == "habit":
        return False
    own = span(e, words)
    if kind == "swap":
        if e.kind == "words":
            return True if on == own else False if not on & own else None
        return True if own and own <= on else False if own and min(on) > max(own) else None
    if e.kind == "words":
        if kind == "rest":
            return True if on == own else None
        if trial["whole"]:
            return True if on == own else None if on & own or min(on) > min(own) else False
        return False if on and max(on) < min(own) else None  # a feature at the word itself or later may carry the word
    if kind == "rest":
        return False if mine and own <= on else None
    if mine & sites:
        return True
    if trial["whole"] or not mine:
        return None
    # Another single feature: only one that neither feeds this one nor reads from it says something.
    linked = any((a[0] < b[0] and a[1] <= b[1]) or (b[0] < a[0] and b[1] <= a[1]) for a in mine for b in sites)
    return None if linked else False


def trials(chosen: list[Explanation], words: dict, prompt: str, others: list[str], token_id: int) -> tuple[list[dict], list[dict]]:
    """The tests that separate the explanations, best first, and for each explanation one reserve in case its results contradict each other."""
    out, reserve = [], []
    listed = words["words"]

    def off(sites: list[FeatureSite]) -> dict:
        return InterveneParams(prompt=prompt, interventions=[FeatureIntervention(layer=f.layer, position=f.position, feature=f.feature, op="suppress") for f in sites[:64]],
                               modes=["free"], controls=CONTROLS, control_match="loose", target_token_id=token_id, capture_changes=False).model_dump(mode="json")

    def add(kind: str, of: Explanation, text: str, jobs: list[dict], on: set[int], sites: list[FeatureSite] = (), whole: bool = False, first: list[FeatureSite] = (), **more: Any) -> None:
        t = {"kind": kind, "of": of.id, "text": text, "jobs": jobs, "words": sorted(on), "features": [f.model_dump() for f in sites], "whole": whole,
             "first": [f.model_dump() for f in first], **more}
        t["expects"] = {e.id: expects(e, t, words) for e in chosen}
        out.append(t)

    def swap_job(versions: list[str]) -> dict:
        return SwapsParams(prompt=prompt, target_token_id=token_id, groups=[SwapGroup(prompt=prompt, others=versions)]).model_dump(mode="json")

    def quoted(on: set[int]) -> str:
        return " and ".join(f'"{listed[i]["text"]}"' for i in sorted(on))

    for e in chosen:
        on = span(e, words)
        if e.kind == "words":
            sites = [FeatureSite.model_validate(f) for i in sorted(on) for f in listed[i]["features"]]
            if sites:
                add("off", e, f"Switch off the {len(sites[:64])} most important features at {quoted(on)}. Does the answer fall?", [off(sites)], on, sites[:64], True)
        elif e.features:
            first = e.features if e.kind == "feature" else e.features[:1]
            add("off", e, f"Switch off {name(first[0])} at {quoted(span(e.model_copy(update={'features': first}), words))}. Does the answer fall?", [off(first)],
                {w for f in first if (w := word_at(words, f.position)) is not None}, first)
        # Not the last word: without it the prompt asks for something else.
        versions = swaps(prompt, sorted(on), others) if on and max(on) < len(listed) - 1 else []
        if versions:
            text = f"Replace {quoted(on)}" + ". Does the answer fall for at least one of the other words?"
            add("swap", e, text, [swap_job(versions[:SOURCES])], on, prompts=versions[:SOURCES])
            if versions[SOURCES:]:
                reserve.append({**out[-1], "text": f"Replace {quoted(on)} by further words. Does the answer fall?", "jobs": [swap_job(versions[SOURCES:])], "prompts": versions[SOURCES:]})
        if e.kind == "route":
            a, b = e.features[0], e.features[-1]
            both = off([a])
            both["interventions"].append(FeatureIntervention(layer=b.layer, position=b.position, feature=b.feature, op="scale", scale=1.0).model_dump(mode="json"))
            both["controls"] = 0
            add("held", e, f"Switch off {name(a)}, but hold {name(b)} where it was. Does at least half of the loss come back?", [off([a]), both], on, [a], first=[a])
        if e.kind == "attention":
            job = HeadsParams(prompt=prompt, feature=e.features[0], target_token_id=token_id).model_dump(mode="json")
            add("head", e, f"Switch off {name(e.features[0])}, but let one attention head pass on what it did before. Does at least half of the loss come back?", [job], on,
                e.features[:1], first=e.features[:1])
    for e, f in combinations(chosen, 2):
        w, x = (e, f) if e.kind == "words" else (f, e)
        if w.kind == "words" and x.kind == "feature" and span(x, words) <= set(w.words):
            mine = {(s.layer, s.position, s.feature) for s in x.features}
            sites = [s for i in w.words for g in listed[i]["features"] if ((s := FeatureSite.model_validate(g)).layer, s.position, s.feature) not in mine]
            if sites:
                add("rest", w, f"Switch off the features at {quoted(set(w.words))} except {name(x.features[0])}. Does the answer fall?", [off(sites)], set(w.words), sites[:64], True)

    def worth(t: dict) -> int:
        said = [v for v in t["expects"].values() if v is not None]
        return said.count(True) * said.count(False)

    kept: dict[str, dict] = {}
    for t in sorted((t for t in out if worth(t)), key=lambda t: -worth(t)):  # stable
        kept.setdefault(repr((t["jobs"], t["expects"])), t)
    done = [{"id": f"X{i + 1}", **t} for i, t in enumerate(kept.values())]
    return done, [{"id": f"Y{i + 1}", **t} for i, t in enumerate(reserve) if worth(t)]


def agree(chosen: list[Explanation], words: dict) -> list[tuple[str, str]]:
    """Pairs that no test can tell apart. Both can be true at once, so they are not rivals."""
    tests, _ = trials(chosen, words, " ".join(w["text"] for w in words["words"]), [], 0)
    return [(a.id, b.id) for a, b in combinations(chosen, 2)
            if not any({t["expects"][a.id], t["expects"][b.id]} == {True, False} for t in tests)]


# -- reading results --------------------------------------------------------------------------------------------------------------------------------------


def fell(before: float, after: float) -> bool:
    return after - before <= -MIN_CHANGE


def read(trial: dict, results: list[dict]) -> dict:
    """{answer: yes / no / open, measured}. Open: the test cannot say."""
    r = results[0]
    if trial["kind"] == "swap":
        g = r["groups"][0]
        low = min(g["others"], key=lambda o: o["prob"])
        return {"answer": fell(g["prob"], low["prob"]), "measured": f"{g['prob'] * 100:.1f}% before, {low['prob'] * 100:.1f}% at the lowest of {len(g['others'])}: \"{low['prompt']}\""}
    if trial["kind"] == "head":
        moved = r["moved"]
        share = lambda h: 1 - h["moved_output_held"] / moved  # noqa: E731
        if moved > -MIN_CHANGE:
            return {"answer": None, "measured": f"Without the feature the answer moved only {signed(moved)}, so there is nothing to bring back"}
        best = max((h for h in r["holds"] if not h["random"]), key=share, default=None)
        chance = max((share(h) for h in r["holds"] if h["random"]), default=0.0)
        if best is None:
            return {"answer": None, "measured": "No head was tested"}
        return {"answer": share(best) >= BACK and share(best) > chance,
                "measured": f"Head {best['head']} of layer {best['layer']} brings back {share(best) * 100:.0f}% of {signed(moved)}. The best random head: {chance * 100:.0f}%"}
    moved = next(x for x in r["runs"] if x["mode"] == "free")["delta_target_prob"]
    random_moved = [c["delta_target_prob"] for c in r.get("controls") or []]
    luck = min(random_moved, default=0.0)
    if trial["kind"] == "held":
        held = next(x for x in results[1]["runs"] if x["mode"] == "free")["delta_target_prob"]
        if moved > -MIN_CHANGE:
            return {"answer": None, "measured": f"Without the feature the answer moved only {signed(moved)}, so there is nothing to bring back"}
        return {"answer": 1 - held / moved >= BACK, "measured": f"{signed(moved)} without holding, {signed(held)} with it: {(1 - held / moved) * 100:.0f}% comes back"}
    measured = f"{signed(moved)}. Random sets of the same size: {signed(luck)} at most"
    if moved > -MIN_CHANGE:
        return {"answer": False, "measured": measured}
    if len(random_moved) < CONTROLS:
        return {"answer": None, "measured": measured + f", but only {len(random_moved)} could be made"}
    return {"answer": True if moved < luck else None, "measured": measured}


def elsewhere(e: Explanation, prompt: str, others: list[str], words: dict) -> dict | None:
    """The job that repeats the test of one explanation on up to five other prompts. None: these prompts do not allow it."""
    if e.kind == "words":
        n = len(split(prompt))
        alike = [o for o in others if len(split(o)) == n and any(split(o)[i] != split(prompt)[i] for i in e.words)][:OTHERS]
        if len(alike) < OTHERS:
            return None
        groups = [SwapGroup(prompt=o, others=swaps(o, e.words, [prompt, *others])[:SOURCES]) for o in alike]
        return SwapsParams(prompt=prompt, groups=groups).model_dump(mode="json")
    if len(others) < OTHERS:
        return None
    if e.kind == "habit":
        return SwapsParams(prompt=prompt, groups=[SwapGroup(prompt=prompt, others=others[:OTHERS])]).model_dump(mode="json")
    return ElsewhereParams(prompt=prompt, features=e.features[:1] if e.kind != "feature" else e.features, others=others[:OTHERS], controls=CONTROLS).model_dump(mode="json")


def read_elsewhere(e: Explanation, result: dict) -> list[dict]:
    if e.kind == "words":
        return [{"prompt": g["prompt"], "holds": fell(g["prob"], low := min(o["prob"] for o in g["others"])), "measured": f"{g['prob'] * 100:.1f}% to {low * 100:.1f}%"} for g in result["groups"]]
    if e.kind == "habit":
        g = result["groups"][0]
        return [{"prompt": o["prompt"], "holds": not fell(g["prob"], o["prob"]), "measured": f"{o['prob'] * 100:.1f}% here, {g['prob'] * 100:.1f}% on the main prompt"} for o in g["others"]]
    return [{"prompt": p["prompt"], "holds": bool(p["n_features"]) and p["moved"]["free"] <= -MIN_CHANGE and p["moved"]["free"] < min(p["random_moved"], default=0.0),
             "measured": signed(p["moved"]["free"]) if p["n_features"] else "the feature is not active there"} for p in result["prompts"][1:]]


# -- the rules --------------------------------------------------------------------------------------------------------------------------------------------


def judge(chosen: list[Explanation], tests: list[dict], answers: dict[str, dict], repeated: dict[str, list[dict]] | None = None, reserve: list[dict] = ()) -> dict:
    """``answers``: what each finished test said, by its id. ``repeated``: results on other prompts, by explanation.

    ``reserve``: one tie-breaking test per explanation, chosen before anything ran. If it speaks against the explanation too, that is a plain wrong
    prediction and no contradiction. It never makes an explanation win, because one of its predictions did fail.

    Switching off all features at a word, and nothing falls: that is no evidence against the word. The features may simply not show what the model does
    there (seen on both models of the first trial with planted rules, 2026-12-30). It stays open for the explanations that expected a fall."""
    rows = []
    blind = lambda t: bool(t.get("whole")) and (answers.get(t["id"]) or {}).get("answer") is False  # noqa: E731
    for e in chosen:
        right, wrong, unclear, beaten = [], [], [], set()
        for t in tests:
            want, said = t["expects"][e.id], answers.get(t["id"])
            if want is None or said is None:
                continue
            if said["answer"] is None or (want and blind(t)):
                unclear.append(t["id"])
            elif said["answer"] == want:
                right.append(t["id"])
                beaten |= {o for o, w in t["expects"].items() if w is not None and w != said["answer"] and not blind(t)}
            else:
                wrong.append(t["id"])
        kinds = {t["kind"] for t in tests if t["id"] in right and (e.kind == "habit" or not blind(t))}  # nor is it evidence for another word
        own = {t["id"] for t in tests if t["of"] == e.id}
        against = any(t["of"] == e.id and (answers.get(t["id"]) or {}).get("answer") is False for t in reserve)
        lacks = [x for x, bad in (("its own prediction failed", bool(wrong)), ("it needs two correct predictions of different kinds", len(kinds) < 2),
                                  ("no other explanation was wrong where it was right", not beaten)) if bad]
        rows.append({"id": e.id, "right": right, "wrong": wrong, "unclear": unclear, "lacks": lacks, "contradicts": bool(own & set(right)) and bool(own & set(wrong)) and not against})
    fits = [r for r in rows if not r["lacks"]]
    text = {e.id: e.text for e in chosen}
    out: dict[str, Any] = {"rows": rows, "favoured": None}
    broken = [r for r in rows if r["contradicts"]]
    if len(fits) == 1:
        best = fits[0]["id"]
        again = (repeated or {}).get(best)
        held = sum(x["holds"] for x in again or [])
        if again and held < HOLDS and next(e for e in chosen if e.id == best).kind == "habit":  # it claims just that: the same on every prompt
            alone = all(r["wrong"] for r in rows if r["id"] != best)
            return out | {"kind": "none_of_these" if alone else "undecided", "label": "None of these" if alone else "Not decided", "text":
                          f"No general habit: on other prompts of the same kind the answer stayed in only {held} of {len(again)}, and {HOLDS} are needed."
                          + (" The tests on this prompt spoke against the other explanations." if alone else "")}
        out |= {"favoured": best}
        if again and held >= HOLDS:
            return out | {"kind": "favoured", "label": "Favoured", "text": f"{text[best]}. It held on {held} of {len(again)} other prompts."}
        return out | {"kind": "favoured_here", "label": "Favoured on this prompt", "text": f"{text[best]}. " + (
            f"On other prompts it held in only {held} of {len(again)}, and {HOLDS} are needed." if again else "It was not tested on other prompts.")}
    if len(fits) > 1:
        return out | {"kind": "undecided", "label": "Not decided", "text": "More than one explanation fits all results: " + "; ".join(text[r["id"]] for r in fits) + "."}
    if broken:
        return out | {"kind": "contradict", "label": "The results contradict each other", "text": " ".join(
            f"{text[r['id']]}: {', '.join(r['right'])} spoke for it, {', '.join(r['wrong'])} against it." for r in broken)}
    if all(r["wrong"] for r in rows):
        both = [r for r in rows if set(r["right"]) & {t["id"] for t in tests if t["of"] == r["id"] and t["expects"][r["id"]]}]
        return out | {"kind": "none_of_these", "label": "None of these", "text": "Every explanation made at least one wrong prediction." + (
            " The answer depends on several of them: " + "; ".join(text[r["id"]] for r in both) + "." if len(both) > 1 else "")}
    unseen = [r for r in rows if r["right"] and not r["wrong"] and any(blind(t) and t["id"] in r["unclear"] for t in tests)]
    return out | {"kind": "undecided", "label": "Not decided", "text": " ".join(f"{text[r['id']]}: {', and '.join(r['lacks'])}." for r in rows if not r["wrong"]) + "".join(
        f" {text[r['id']]}: replacing the word changed the answer, but switching off the app's features there did not. So these features do not show how the model uses it." for r in unseen)}


def needs_reserve(verdict: dict) -> list[str]:
    """Explanations whose own tests contradict each other."""
    return [r["id"] for r in verdict["rows"] if r["contradicts"]]

