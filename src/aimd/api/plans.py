"""Experiment templates and their checks (ADR-009). Pure functions: nothing here runs a job or saves anything.

Each template has a fixed test, prediction and rival explanation. ``build`` turns what a graph offers
(SuggestResult) into specifications; ``outcome`` compares a finished test with its locked prediction. There is no
overall verdict: labels such as "supported" belong to Phase 2.4.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Iterable

from aimd.contracts import (
    ActiveFeature,
    CircuitResult,
    Experiment,
    FeatureIntervention,
    FeatureSite,
    InterveneParams,
    PlanChecks,
    PlanFeature,
    PlanPrediction,
    PlanReason,
    PlanSpec,
    PlanTest,
    SuggestCandidate,
    SuggestLink,
    SuggestResult,
)

CONTROLS = 10
MIN_CHANGE = 0.05  # 5 points, the ADR-004 threshold for an effect on the output
MIN_MOVE = 0.10  # "A contributes to B": B moves by 10% of its normal value (provisional)
MAX_OPEN = 10  # suggestions waiting for a decision
MAX_NEW = 8  # one search leaves room for variants the user asks for
MAX_PER_FEATURE = 2
MAX_FEATURES = 20  # in one test
QUOTA = {"circuit": 1, "two_prompts": 1, "unexpected": 2, "needed": 2, "contributes": 2, "direct": 2}
SAME_FIRST_TEST = ("needed", "unexpected", "direct")
MOSTLY_DIRECT = 0.5
AMPLIFY = 2.0
# Saved tests on the RTX 2060 took 28 to 82 s for one feature and 2 to 5 minutes for a circuit.
SECONDS_ONE, SECONDS_CIRCUIT, SECONDS_SHORT = 60, 210, 30

Site = tuple[int, int, int]


@dataclass
class FeatureFacts:
    """What the dictionary knows about a feature."""

    label: str | None = None
    label_status: str | None = None
    broad: bool | None = None
    max_activation: float | None = None


Facts = Callable[[int, int], FeatureFacts]


def show(token: str) -> str:
    return json.dumps(token, ensure_ascii=False)


def points(x: float) -> str:
    return f"{x * 100:.0f} points"


def site(f: FeatureSite) -> Site:
    return f.layer, f.position, f.feature


def name(f: FeatureSite) -> str:
    return f"L{f.layer}:{f.feature}"


def _hash(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]


def fingerprint(spec: PlanSpec) -> str:
    return _hash(spec.model_dump(mode="json"))


def _changes(p: InterveneParams) -> list:
    return sorted([iv.layer, iv.position, iv.feature, iv.op or "set", iv.scale or 0,
                   round(iv.value, 3) if iv.op in (None, "set") else 0] for iv in p.interventions)


def test_key(spec: PlanSpec) -> str:
    """The same for two plans that would run the same test, whatever their wording, threshold or control seed."""
    return _hash([[t.experiment_id, _changes(t.params), spec.target.token_id, sorted(site(w) for w in t.params.watch)]
                  for t in spec.tests])


def same_test(spec: PlanSpec, params: InterveneParams, token_id: int | None) -> bool:
    """Whether an earlier job already ran a plan's only test: same change, output and enough controls, attention free."""
    mine = spec.tests[0].params
    free = "free" in params.modes if params.modes is not None else not params.freeze_attention
    return (len(spec.tests) == 1 and free and params.constrained_layers is None and token_id == spec.target.token_id
            and params.controls >= CONTROLS and _changes(params) == _changes(mine)
            # The same circuit saved twice has two ids, so only whether it was tested as a circuit (other controls) counts.
            and (params.circuit_job_id is None) == (mine.circuit_job_id is None)
            and {site(w) for w in mine.watch} <= {site(w) for w in params.watch})


class Builder:
    def __init__(self, experiment: Experiment, suggest_job_id: str, found: SuggestResult, facts: Facts,
                 circuit: CircuitResult | None = None, other: Experiment | None = None):
        self.exp = experiment
        self.job_id = suggest_job_id
        self.found = found
        self.facts = facts
        self.circuit = circuit
        self.other = other
        self.token = show(found.target.token)
        self.notes: list[str] = []

    # -- pieces --------------------------------------------------------------------------------
    def word(self, position: int) -> str:
        tokens = self.found.input_tokens
        return tokens[position] if position < len(tokens) else f"token {position}"

    def feature(self, f: FeatureSite) -> PlanFeature:
        k = self.facts(f.layer, f.feature)
        return PlanFeature(layer=f.layer, position=f.position, feature=f.feature, word=self.word(f.position),
                           label=k.label, label_status=k.label_status, broad=k.broad)

    def at(self, f: FeatureSite) -> str:
        return f"{name(f)} at {show(self.word(f.position))}"

    def params(self, interventions: list[FeatureIntervention], *, prompt: str | None = None, controls: int = CONTROLS,
               both_modes: bool = True, watch: Iterable[FeatureSite] = (), circuit_job_id: str | None = None) -> InterveneParams:
        return InterveneParams(
            prompt=prompt or self.exp.prompt, interventions=interventions, freeze_attention=False,
            modes=["frozen", "free"] if both_modes else ["free"], target_token_id=self.found.target.token_id,
            controls=controls, watch=[FeatureSite(layer=w.layer, position=w.position, feature=w.feature) for w in watch],
            circuit_job_id=circuit_job_id)

    def checks(self, features: list[PlanFeature], controls: int | None, seconds: int, *, in_range: bool | None = True,
               notes: Iterable[str] = (), lacking: str = "This test cannot reach level 2.") -> PlanChecks:
        known = [f.broad for f in features if f.broad is not None]
        notes = list(notes)
        enough = controls is None or controls >= CONTROLS
        if not enough:
            notes.append(f"Only {controls} other active features are similar enough to compare with, and {CONTROLS} are needed. "
                         f"{lacking}")
        if any(known):
            notes.append("Broad features fire on over 1% of all text, so an effect may be general rather than about this prompt.")
        return PlanChecks(close_controls=controls, can_reach_level_2=enough, broad=sum(known) if known else None,
                          in_range=in_range, estimated_seconds=seconds, notes=notes)

    def spec(self, template: str, hypothesis: str, off: list[PlanFeature], tests: list[PlanTest], reason: PlanReason,
             checks: PlanChecks, *, if_not: str, rival: str, ruled_out: str, watch: Iterable[PlanFeature] = (),
             min_change: float = MIN_CHANGE, direction: str = "down", graph_job_id: str | None = None) -> PlanSpec:
        spec = PlanSpec(
            graph_job_id=graph_job_id or self.found.graph_job_id, suggest_job_id=self.job_id, template=template,
            hypothesis=hypothesis, features=off, tests=tests, target=self.found.target, watch=list(watch),
            prediction=PlanPrediction(direction=direction, min_change=min_change, text="-"),
            if_not=if_not, rival=rival, rival_ruled_out=ruled_out, why_suggested=reason, checks=checks)
        return with_text(spec)

    def off(self, f: FeatureSite) -> FeatureIntervention:
        return FeatureIntervention(layer=f.layer, position=f.position, feature=f.feature, op="suppress")

    def reason(self, c: SuggestCandidate) -> PlanReason:
        return PlanReason(share=c.share, rank=c.rank, text=(
            f"In the graph, {c.share * 100:.1f}% of the explained influence on {self.token} passes through it "
            f"(number {c.rank} of {self.found.n_graph_features:,} features)."))

    @staticmethod
    def controls_answer(n: int | None) -> str:
        if n is None:
            return "Partly: 10 random sets of similar features are switched off for comparison, but they match only loosely."
        if n >= CONTROLS:
            return f"Yes, for this kind of edit: {CONTROLS} similar features of the same layer are switched off for comparison."
        return f"No: only {n} similar features exist to compare with, and {CONTROLS} are needed."

    # -- templates -----------------------------------------------------------------------------
    def needed(self, c: SuggestCandidate, f: FeatureSite | None = None, controls: int | None = None,
               reason: PlanReason | None = None) -> PlanSpec:
        f, n = f or c, c.close_controls if controls is None else controls
        pf = self.feature(f)
        unexpected = not self.found.is_top
        return self.spec(
            "unexpected" if unexpected else "needed",
            (f"On this prompt, {self.at(f)} pushes the model towards {self.token}, which is not its most likely answer."
             if unexpected else f"On this prompt, {self.at(f)} is needed for the output {self.token}."),
            [pf], [PlanTest(name="Switch the feature off", experiment_id=self.exp.id, params=self.params([self.off(f)]))],
            reason or self.reason(c), self.checks([pf], n, SECONDS_ONE),
            if_not=f"{self.token} does not depend on this feature on this prompt, or other features make up for it.",
            rival="Any change this strong at this layer would lower it.", ruled_out=self.controls_answer(n))

    def circuit_test(self) -> PlanSpec | None:
        c = self.circuit
        if c is None or self.found.circuit_job_id is None:
            return None
        if len(c.features) > MAX_FEATURES:
            self.notes.append(f"The newest circuit has {len(c.features)} features. Suggested tests use at most {MAX_FEATURES}, "
                              "so it is not suggested. You can still test it from the Circuits panel.")
            return None
        if sum(f.net for f in c.features) <= 0:
            return None
        off = [self.feature(f) for f in c.features]
        return self.spec(
            "circuit", f"On this prompt, the circuit of {len(off)} features found in this graph is needed for the output {self.token}.",
            off, [PlanTest(name="Switch the circuit off", experiment_id=self.exp.id, params=self.params(
                [self.off(f) for f in c.features], circuit_job_id=self.found.circuit_job_id))],
            PlanReason(share=c.share_carried, text=f"In the graph, it carries {c.share_carried * 100:.1f}% of the explained "
                                                   f"influence on {self.token}."),
            self.checks(off, None, SECONDS_CIRCUIT), graph_job_id=c.graph_job_id,
            if_not="Other features carry this answer, or make up for the circuit when it is off.",
            rival="Switching off any set of features this size would lower it.", ruled_out=self.controls_answer(None))

    def contributes(self, a: SuggestCandidate, b: SuggestLink) -> PlanSpec:
        pa, pb = self.feature(a), self.feature(b)
        return self.spec(
            "contributes", f"On this prompt, {self.at(a)} {'raises' if b.weight > 0 else 'lowers'} {self.at(b)}.",
            [pa], [PlanTest(name="Switch A off and watch B", experiment_id=self.exp.id, params=self.params([self.off(a)], watch=[b]))],
            PlanReason(share=b.input_share, rank=a.rank, text=(
                f"In the graph, A ({name(a)}) supplies {b.input_share * 100:.0f}% of the input of B ({name(b)}). Both are among "
                f"the {len(self.found.candidates)} features that carry the most influence on {self.token}.")),
            self.checks([pa], a.close_controls, SECONDS_ONE, notes=[
                "The evidence level is about the output, not about B. Whether B moved is shown separately.",],
                lacking="This test cannot show whether A matters more to B than other features do."),
            watch=[pb], direction="down" if b.weight > 0 else "up", min_change=MIN_MOVE,
            if_not="B gets its input from elsewhere on this prompt, or other features make up for A.",
            rival="B reacts to any change at that layer.", ruled_out=self.controls_answer(a.close_controls))

    def direct(self, a: SuggestCandidate) -> PlanSpec:
        pa = self.feature(a)
        held = [FeatureIntervention(layer=b.layer, position=b.position, feature=b.feature, op="set", value=b.activation)
                for b in a.feeds]
        above = [b for b in a.feeds if (m := self.facts(b.layer, b.feature).max_activation) is not None and b.activation > m]
        return self.spec(
            "direct", f"On this prompt, {self.at(a)} acts on the output {self.token} mostly directly, not through later features.",
            [pa], [PlanTest(name="Switch the feature off", experiment_id=self.exp.id, params=self.params([self.off(a)])),
                   PlanTest(name=f"Switch it off and hold the {len(held)} feature{'s' if len(held) != 1 else ''} it feeds most at their normal values",
                            experiment_id=self.exp.id, params=self.params([self.off(a), *held], controls=0, both_modes=False))],
            PlanReason(share=a.share, rank=a.rank, text=(
                f"In the graph, {a.direct_share * 100:.0f}% of its influence on {self.token} goes there directly.")),
            self.checks([pa], a.close_controls, SECONDS_ONE + SECONDS_SHORT, in_range=not above),
            if_not="Its effect travels through the later features that were held.",
            rival="The effect travels through later features that the graph missed or that were not held.",
            ruled_out=f"Partly: the held features carry {a.feeds_share * 100:.0f}% of the indirect influence in the graph. "
                      "Routes the graph does not show stay open.")

    def two_prompts(self) -> PlanSpec | None:
        c, other, matches = self.circuit, self.other, self.found.other_matches
        if c is None or other is None or matches is None or len(c.features) > MAX_FEATURES or sum(f.net for f in c.features) <= 0:
            return None
        if not matches:
            self.notes.append(f"None of the circuit's features is active in {show(other.prompt)}, which gives the same answer. "
                              "The two prompts already differ there, so there is nothing to switch off.")
            return None
        if len(matches) > 64:
            return None
        off = [self.feature(f) for f in c.features]
        kinds = {(m.layer, m.feature) for m in matches}
        return self.spec(
            "two_prompts", f"This prompt and {show(other.prompt)} both lead to {self.token}, but this prompt depends on "
                           "the circuit found here and the other does not.",
            off, [PlanTest(name="Switch the circuit off here", experiment_id=self.exp.id, params=self.params(
                      [self.off(f) for f in c.features], circuit_job_id=self.found.circuit_job_id)),
                  PlanTest(name="Switch the same features off in the other prompt, wherever they are active",
                           experiment_id=other.id, params=self.params([self.off(_as_site(m)) for m in matches],
                                                                      prompt=other.prompt, controls=0, both_modes=False))],
            PlanReason(share=c.share_carried, text=(
                f"In this graph, the circuit carries {c.share_carried * 100:.1f}% of the explained influence. "
                f"{len(kinds)} of its features are also active in the other prompt.")),
            self.checks(off, None, SECONDS_CIRCUIT + SECONDS_SHORT), graph_job_id=c.graph_job_id,
            if_not="The two prompts share these features, or neither depends on them.",
            rival="The features do the same job in the other prompt, but other features there make up for them.",
            ruled_out="No: this shows that the other prompt can do without them, not why.")

    # -- on request ----------------------------------------------------------------------------
    def amplify(self, c: SuggestCandidate, f: FeatureSite, activation: float, controls: int) -> PlanSpec | str:
        top = self.facts(f.layer, f.feature).max_activation
        scale = AMPLIFY if top is None else min(AMPLIFY, top / activation)
        if scale < 1.1:
            return (f"{self.at(f)} is already at the highest value it reaches on real text, so it cannot be raised without "
                    "leaving its normal range.")
        if self.found.target.prob > 1 - MIN_CHANGE:
            return f"{self.token} is already almost certain, so it cannot rise by {points(MIN_CHANGE)}."
        scale = int(scale * 100) / 100  # rounded down, so it never passes the highest value
        pf = self.feature(f)
        return self.spec(
            "amplify", f"On this prompt, more of {self.at(f)} makes the output {self.token} more likely.", [pf],
            [PlanTest(name=f"Set the feature to {scale:g} times its normal value", experiment_id=self.exp.id, params=self.params(
                [FeatureIntervention(layer=f.layer, position=f.position, feature=f.feature, op="scale", scale=scale)]))],
            self.reason(c), self.checks([pf], controls, SECONDS_ONE, in_range=None if top is None else True), direction="up",
            if_not="The feature already does all it can on this prompt, or it does not push towards this output.",
            rival="Any change this strong at this layer would raise it.", ruled_out=self.controls_answer(controls))

    def other_words(self, c: SuggestCandidate) -> list[PlanSpec]:
        return [self.needed(c, w, w.close_controls, PlanReason(share=c.share, rank=c.rank, text=(
            f"You asked to compare the words where {name(c)} is active. The graph's influence was measured at "
            f"{show(self.word(c.position))}, not here."))) for w in sorted(c.other_words, key=lambda w: -w.activation)]

    # -- all of them ---------------------------------------------------------------------------
    def build(self) -> list[PlanSpec]:
        """Ordered, at most QUOTA per template. Tests that cannot reach level 2 come last within their template."""
        t = self.found.target
        if t.prob < MIN_CHANGE:
            self.notes.append(f"{self.token} has a probability of {t.prob * 100:.1f}%, so it cannot fall by {points(MIN_CHANGE)}. "
                              "Only tests that watch another feature can be suggested.")
        # Only features the graph says push towards this output, directly and overall.
        push = sorted((c for c in self.found.candidates if c.net > 0 and c.direct >= 0),
                      key=lambda c: (c.close_controls < CONTROLS, c.rank)) if t.prob >= MIN_CHANGE else []
        pairs = sorted(((a, b) for a in self.found.candidates for b in a.supplies),
                       key=lambda ab: (ab[0].close_controls < CONTROLS, -ab[1].input_share, ab[0].rank))
        single = [self.needed(c) for c in push]
        whole = [s for s in (self.circuit_test(), self.two_prompts()) if s] if push else []
        return [*whole, *single, *[self.contributes(a, b) for a, b in pairs],
                *[self.direct(c) for c in push if c.direct_share >= MOSTLY_DIRECT and c.feeds]]


def _as_site(m: ActiveFeature) -> FeatureSite:
    return FeatureSite(layer=m.layer, position=m.position, feature=m.feature)


def choose(specs: list[PlanSpec], taken: set[str], room: int) -> list[PlanSpec]:
    """The suggestions to show: no repeats, a mix of templates, at most two that switch off the same single feature."""
    counts: dict[str, int] = {}
    used: dict[Site, int] = {}
    switched_off: set[Site] = set()  # "needed" is also the first half of "direct": one of them per feature
    out = []
    for s in specs:
        key = test_key(s)
        sites = {site(f) for f in s.features} if len(s.features) == 1 else set()
        if len(out) >= room or key in taken or counts.get(s.template, 0) >= QUOTA.get(s.template, 0) \
                or any(used.get(x, 0) >= MAX_PER_FEATURE for x in sites) \
                or (s.template in SAME_FIRST_TEST and sites & switched_off):
            continue
        if s.template in SAME_FIRST_TEST:
            switched_off |= sites
        taken.add(key)
        counts[s.template] = counts.get(s.template, 0) + 1
        for x in sites:
            used[x] = used.get(x, 0) + 1
        out.append(s)
    return out


def with_text(spec: PlanSpec) -> PlanSpec:
    """Write the prediction out from its numbers, so the words can never say something else."""
    p, token = spec.prediction, show(spec.target.token)
    falls = "falls" if p.direction == "down" else "rises"
    rivals = f"the {CONTROLS} random sets" if spec.tests[0].params.circuit_job_id else f"the {CONTROLS} similar features"
    text = f"{token} {falls} by at least {points(p.min_change)}, and by more than with any of {rivals}."
    if spec.template == "contributes":
        text = (f"B {falls} by at least {p.min_change * 100:.0f}% of its normal value, and moves more than with any of {rivals}.")
    elif spec.template == "direct":
        text += " At least half of that effect stays when the later features are held."
    elif spec.template == "two_prompts":
        text = "Here, " + text + " In the other prompt it loses less than half as large a share of its probability."
    return spec.model_copy(update={"prediction": p.model_copy(update={"text": text})})


def edit(spec: PlanSpec, min_change: float | None, control_seed: int | None) -> PlanSpec | str:
    """Change a suggestion's settings before approval. Returns the new version, or why it is refused."""
    if min_change is not None:
        if min_change < 0.01:
            return "The smallest change that can be predicted is 1 point."
        room = spec.target.prob if spec.prediction.direction == "down" else 1 - spec.target.prob
        if spec.template != "contributes" and min_change > room:
            return f"{show(spec.target.token)} cannot change by {points(min_change)}: its probability is {spec.target.prob * 100:.1f}%."
        spec = spec.model_copy(update={"prediction": spec.prediction.model_copy(update={"min_change": min_change})})
    if control_seed is not None:
        first = spec.tests[0]
        spec = spec.model_copy(update={"tests": [
            first.model_copy(update={"params": first.params.model_copy(update={"control_seed": control_seed})}), *spec.tests[1:]]})
    return with_text(spec)


# -- after the run ---------------------------------------------------------------------------------


def _free(result: dict) -> dict:
    return next((r for r in result["runs"] if r["mode"] == "free"), result["runs"][0])


def _part(text: str, met: bool | None, measured: str) -> dict:
    return {"text": text, "met": met, "measured": measured}


def _signed(x: float) -> str:
    return f"{x * 100:+.1f} points"


def outcome(spec: PlanSpec, results: list[dict]) -> dict:
    """The prediction next to what was measured, part by part. met None = this test could not check it."""
    p, token = spec.prediction, show(spec.target.token)
    sign = -1 if p.direction == "down" else 1
    falls = "falls" if sign < 0 else "rises"
    first = _free(results[0])
    controls = results[0].get("controls") or []
    delta = float(first["delta_target_prob"])
    parts = []

    def compared(mine: float, others: list[float], what: str, digits: Callable[[float], str]) -> dict:
        beaten = sum(abs(mine) > abs(o) for o in others)
        text = f"{what} more than with any of the {CONTROLS} controls"
        if len(others) < CONTROLS:
            return _part(text, None, f"only {len(others)} controls ran; larger than {beaten} of them")
        return _part(text, beaten == len(others), f"larger than {beaten} of {len(others)}; the largest control moved it {digits(max(others, key=abs))}")

    if spec.template == "contributes":
        w = spec.watch[0]

        def move(rows: list[dict]) -> float | None:
            row = next((r for r in rows if (r["layer"], r["position"], r["feature"]) == site(w)), None)
            return None if row is None or row["before"] <= 0 else (row["after"] - row["before"]) / row["before"]

        def share(x: float) -> str:
            return f"{x * 100:+.1f}%"

        mine = move(first.get("watched") or [])
        others = [m for c in controls if (m := move(c.get("watched") or [])) is not None]
        text = f"B {falls} by at least {p.min_change * 100:.0f}% of its normal value"
        if mine is None:
            parts.append(_part(text, None, "B was not active in the unchanged run"))
        else:
            parts += [_part(text, sign * mine >= p.min_change, share(mine)), compared(mine, others, "B moves", share)]
    else:
        parts += [_part(f"{token} {falls} by at least {points(p.min_change)}", sign * delta >= p.min_change, _signed(delta)),
                  compared(delta, [float(c["delta_target_prob"]) for c in controls], f"{token} moves", _signed)]
    if spec.template == "direct":
        held = float(_free(results[1])["delta_target_prob"])
        parts.append(_part("At least half of the effect stays when the later features are held",
                           None if delta >= 0 else held <= delta / 2,
                           f"{_signed(held)} with them held" + ("; there was no fall to compare with" if delta >= 0 else "")))
    if spec.template == "two_prompts":
        there = _free(results[1])
        mine, theirs = (-float(r["delta_target_prob"]) / max(float(r["target_prob_before"]), 1e-9) for r in (first, there))
        parts.append(_part("The other prompt loses less than half as large a share", None if mine <= 0 else theirs < mine / 2,
                           f"here {mine * 100:.0f}% of the probability is lost, there {theirs * 100:.0f}%"))
    met = [x["met"] for x in parts]
    evidence = results[0].get("evidence") or {}
    return {"parts": parts, "all_met": False if False in met else None if None in met else True,
            "evidence_level": evidence.get("level"), "evidence_label": evidence.get("label")}


def tally(plans: list[dict]) -> dict:
    """How the approved experiments did, failures included. Tests run before their prediction was written do not count."""
    mine = [p for p in plans if p["status"] == "approved"]
    done = [p for p in mine if p["outcome"] is not None]
    about_output = [p for p in done if p["spec"]["template"] != "contributes"]
    return {"approved": len(mine), "finished": len(done), "all_met": sum(p["outcome"]["all_met"] is True for p in done),
            "about_output": len(about_output),
            "level_2": sum((p["outcome"]["evidence_level"] or 0) >= 2 for p in about_output)}


__all__ = ["Builder", "FeatureFacts", "choose", "edit", "fingerprint", "outcome", "same_test", "tally", "test_key"]
