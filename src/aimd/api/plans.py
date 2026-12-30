"""Experiment templates and their checks (ADR-009). Pure functions: nothing here runs a job or saves anything.

Each template has a fixed test, prediction and rival explanation. ``build`` turns what a graph offers
(SuggestResult) into specifications; ``outcome`` compares a finished test with its locked prediction. What that
means for the hypothesis is decided in ``aimd.api.verdicts`` (ADR-010).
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
    SuggestedSite,
    SuggestLink,
    SuggestResult,
    TokenProb,
)

CONTROLS = 10
FEW = 5  # different features at the tested word that "supported" needs (ADR-010 Amendments 3 and 4, provisional)
MIN_CHANGE = 0.05  # 5 points, the ADR-004 threshold for an effect on the output
MIN_MOVE = 0.10  # "A contributes to B": B moves by 10% of its normal value (provisional)
MAX_OPEN = 10  # suggestions waiting for a decision
MAX_NEW = 8  # one search leaves room for variants the user asks for
MAX_PER_FEATURE = 2
MAX_FEATURES = 20  # in one test
MAX_PROMPTS = 10  # in one check on several prompts
ACROSS_CONTROLS = 4  # comparisons on each further prompt; the first one had all of CONTROLS (ADR-010 Amendment 1, provisional)
MIN_CIRCUITS = 3  # other circuits a swap needs for any comparison; CONTROLS of them for "supported" (provisional)
ADDS_UP = 0.03  # two features act separately when their joint effect is this close to the sum (provisional)
QUOTA = {"circuit": 1, "two_prompts": 1, "swap": 1, "together": 1, "unexpected": 2, "needed": 2, "contributes": 2, "direct": 2}
SAME_FIRST_TEST = ("needed", "unexpected", "direct")
MOSTLY_DIRECT = 0.5
AMPLIFY = 2.0
# Saved tests on the RTX 2060 took 28 to 82 s for one feature and 2 to 5 minutes for a circuit.
SECONDS_ONE, SECONDS_CIRCUIT, SECONDS_SHORT = 60, 210, 30

VERDICTS = ("supported", "partial", "not_supported", "inconclusive", "invalid")
SETS = 10  # random sets a swapped-in circuit is compared with (ADR-010 Amendment 2)
LOOSE = "Whole circuits can only be compared with loosely similar sets, so the verdict is at most \"partially supported\"."

CONTROL_LAYERS = 2  # as in aimd.worker.interventions: comparisons come from this many layers up or down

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


def fair(c: SuggestedSite) -> int:
    """Similar features to compare an effect on the output with: not the ones the graph rates highest (ADR-010 Amendment 2)."""
    return c.close_controls if c.fair_controls is None else c.fair_controls


def links(a: SuggestCandidate, b: SuggestLink) -> int:
    """The same for an effect on B: only features that can reach B (ADR-010 Amendment 4)."""
    return a.close_controls if b.close_controls is None else b.close_controls


def both(a: SuggestedSite, b: SuggestedSite) -> int:
    """At least this many pairs that share no feature: at one word, the two look for theirs in overlapping layers."""
    return min(fair(a), fair(b)) // (2 if a.position == b.position and abs(a.layer - b.layer) <= 2 * CONTROL_LAYERS else 1)


def name(f: FeatureSite) -> str:
    return f"L{f.layer}:{f.feature}"


def _hash(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]


def fingerprint(spec: PlanSpec) -> str:
    data = spec.model_dump(mode="json")
    if data["model_check"] is None:  # tests saved before there was a model check keep their fingerprint
        del data["model_check"]
    return _hash(data)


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
            and (mine.circuit_job_id is not None or params.control_match == mine.control_match)
            # The same circuit saved twice has two ids, so only whether it was tested as a circuit (other controls) counts.
            and (params.circuit_job_id is None) == (mine.circuit_job_id is None)
            and {site(w) for w in mine.watch} <= {site(w) for w in params.watch})


def half(test: PlanTest) -> PlanTest:
    """The same changes at half strength: every feature goes halfway from its normal value to the tested one (ADR-010).

    A feature that is set to a value (only "swap" does this in a first test) comes from another prompt and is absent here."""
    def soften(iv: FeatureIntervention) -> FeatureIntervention:
        if iv.op == "set":
            return iv.model_copy(update={"value": iv.value / 2})
        return iv.model_copy(update={"op": "scale", "scale": ((iv.scale or 0.0) + 1) / 2 if iv.op == "scale" else 0.5})

    return test.model_copy(update={"name": f"Confirm at half strength: {test.name[0].lower()}{test.name[1:]}",
                                   "params": test.params.model_copy(update={
                                       "interventions": [soften(iv) for iv in test.params.interventions], "modes": ["free"],
                                       "controls": 0, "circuit_job_id": None, "control_graph_job_id": None})})


class Builder:
    def __init__(self, experiment: Experiment, suggest_job_id: str, found: SuggestResult, facts: Facts,
                 circuit: CircuitResult | None = None, other: Experiment | None = None,
                 swap: tuple[Experiment, CircuitResult, float] | None = None):
        self.exp = experiment
        self.job_id = suggest_job_id
        self.found = found
        self.facts = facts
        self.circuit = circuit
        self.other = other
        self.swap = swap  # a like prompt with another answer, its circuit, and that answer's probability here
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
            circuit_job_id=circuit_job_id, control_match="loose" if circuit_job_id else "word",
            # "Does A affect B" is about B, and a circuit has its own kind of controls.
            control_graph_job_id=self.found.graph_job_id if controls and not circuit_job_id and not watch else None)

    def checks(self, features: list[PlanFeature], controls: int | None, seconds: int, *, in_range: bool | None = True,
               notes: Iterable[str] = (), lacking: str = "This test cannot reach level 2.") -> PlanChecks:
        known = [f.broad for f in features if f.broad is not None]
        notes = list(notes)
        enough = controls is None or controls >= FEW
        if not enough:
            notes.append(f"Only {controls} other features at the same word are similar enough to compare with, and {FEW} are needed. "
                         f"{lacking}")
        if any(known):
            notes.append("Broad features fire on over 1% of all text, so an effect may be general rather than about this prompt.")
        return PlanChecks(close_controls=controls, can_reach_level_2=enough, broad=sum(known) if known else None,
                          in_range=in_range, estimated_seconds=seconds, notes=notes)

    def spec(self, template: str, hypothesis: str, off: list[PlanFeature], tests: list[PlanTest], reason: PlanReason,
             checks: PlanChecks, *, if_not: str, rival: str, ruled_out: str, watch: Iterable[PlanFeature] = (),
             min_change: float = MIN_CHANGE, direction: str = "down", graph_job_id: str | None = None,
             target: TokenProb | None = None) -> PlanSpec:
        checks = checks.model_copy(update={"estimated_seconds": checks.estimated_seconds + SECONDS_SHORT})
        spec = PlanSpec(
            template_version=VERSION, min_controls=CONTROLS if tests[0].params.circuit_job_id or not tests[0].params.controls else FEW, confirm=[half(tests[0])], baseline=self.found.target if target else None,
            graph_job_id=graph_job_id or self.found.graph_job_id, suggest_job_id=self.job_id, template=template,
            hypothesis=hypothesis, features=off, tests=tests, target=target or self.found.target, watch=list(watch),
            prediction=PlanPrediction(direction=direction, min_change=min_change, beats_controls=tests[0].params.controls > 0, text="-"),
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
            return "Only a little: the effect is compared with 10 random sets of other features, which are only loosely alike."
        if n >= FEW:
            return (f"In part: the effect is compared with {min(n, CONTROLS)} similar features at the same word. Even if it is larger than all of theirs, "
                    "this explanation is not excluded.")
        return f"No: only {n} similar features exist at this word to compare with, and {FEW} are needed."

    # -- templates -----------------------------------------------------------------------------
    def needed(self, c: SuggestCandidate, f: FeatureSite | None = None, controls: int | None = None,
               reason: PlanReason | None = None) -> PlanSpec:
        f, n = f or c, fair(c) if controls is None else controls
        pf = self.feature(f)
        unexpected = not self.found.is_top
        return self.spec(
            "unexpected" if unexpected else "needed",
            (f"On this prompt, {self.at(f)} pushes the model towards {self.token}, which is not its most likely answer."
             if unexpected else f"On this prompt, {self.at(f)} is needed for the output {self.token}."),
            [pf], [PlanTest(name="Switch the feature off", experiment_id=self.exp.id, params=self.params([self.off(f)]))],
            reason or self.reason(c), self.checks([pf], n, SECONDS_ONE),
            if_not=f"{self.token} does not depend on this feature on this prompt, or other features make up for it.",
            rival="Any change this strong at this word would lower it.", ruled_out=self.controls_answer(n))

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
            self.checks(off, None, SECONDS_CIRCUIT, notes=[LOOSE]), graph_job_id=c.graph_job_id,
            if_not="Other features carry this answer, or make up for the circuit when it is off.",
            rival="Switching off any set of features this size would lower it.", ruled_out=self.controls_answer(None))

    def contributes(self, a: SuggestCandidate, b: SuggestLink) -> PlanSpec:
        pa, pb = self.feature(a), self.feature(b)
        n = links(a, b)
        return self.spec(
            "contributes", f"On this prompt, {self.at(a)} {'raises' if b.weight > 0 else 'lowers'} {self.at(b)}.",
            [pa], [PlanTest(name="Switch A off and watch B", experiment_id=self.exp.id, params=self.params([self.off(a)], watch=[b]))],
            PlanReason(share=b.input_share, rank=a.rank, text=(
                f"In the graph, A ({name(a)}) supplies {b.input_share * 100:.0f}% of the input of B ({name(b)}). Both are among "
                f"the {len(self.found.candidates)} features that carry the most influence on {self.token}.")),
            self.checks([pa], n, SECONDS_ONE, notes=[
                "The evidence level is about the output, not about B. Whether B moved is shown separately.",],
                lacking="This test cannot show whether A matters more to B than other features do."),
            watch=[pb], direction="down" if b.weight > 0 else "up", min_change=MIN_MOVE,
            if_not="B gets its input from elsewhere on this prompt, or other features make up for A.",
            rival="B reacts to any change this strong at that word.", ruled_out=self.controls_answer(n))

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
            self.checks([pa], fair(a), SECONDS_ONE + SECONDS_SHORT, in_range=not above),
            if_not="Switching it off does not lower the answer enough, or its effect travels through the later features that were held.",
            rival="The effect travels through later features that the graph missed or that were not held.",
            ruled_out=f"In part: the held features carry {a.feeds_share * 100:.0f}% of the indirect influence in the graph. "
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
            self.checks(off, None, SECONDS_CIRCUIT + SECONDS_SHORT, notes=[LOOSE]), graph_job_id=c.graph_job_id,
            if_not="The two prompts share these features, or neither depends on them.",
            rival="The features do the same job in the other prompt, but other features there make up for them.",
            ruled_out="No: this compares how much each prompt loses, not why.")

    def together(self, a: SuggestCandidate, b: SuggestCandidate, shared: SuggestLink | None) -> PlanSpec:
        pa, pb = self.feature(a), self.feature(b)
        n = both(a, b)
        meet = f"both feed {self.at(shared)}" if shared else f"both push towards {self.token} directly"
        return self.spec(
            "together", f"On this prompt, {self.at(a)} and {self.at(b)} together are needed for the output {self.token}.",
            [pa, pb], [PlanTest(name="Switch both off", experiment_id=self.exp.id, params=self.params([self.off(a), self.off(b)])),
                       *[PlanTest(name=f"Switch only {x} off", experiment_id=self.exp.id,
                                  params=self.params([self.off(f)], controls=0)) for x, f in (("A", a), ("B", b))]],
            PlanReason(share=a.share + b.share, text=(
                f"In the graph, they {meet}. {a.share * 100:.1f}% and {b.share * 100:.1f}% of the explained influence on "
                f"{self.token} pass through them.")),
            self.checks([pa, pb], n, 3 * SECONDS_ONE, notes=[
                "It also shows whether the two effects add up, overlap, or do more together than apart."]),
            if_not=f"{self.token} does not depend on this pair on this prompt, or other features make up for both.",
            rival="Any two changes this strong at these words would lower it.", ruled_out=self.controls_answer(n))

    def swap_test(self) -> PlanSpec | None:
        if self.swap is None or self.circuit is None or self.found.circuit_job_id is None or not self.found.is_top:
            return None
        (other, theirs, here), mine = self.swap, self.circuit
        if max(len(mine.features), len(theirs.features)) > MAX_FEATURES or here > 1 - MIN_CHANGE:
            return None
        own = {site(f): f for f in mine.features}
        new = {site(f): f for f in theirs.features}

        def put_in(features: Iterable[ActiveFeature]) -> list[FeatureIntervention]:
            theirs = {site(f): f for f in features}
            changes = [self.off(f) for k, f in own.items() if k not in theirs]
            for k, f in theirs.items():
                at = {"layer": f.layer, "position": f.position, "feature": f.feature}
                changes.append(FeatureIntervention(**at, op="scale", scale=f.activation / own[k].activation) if k in own
                               else FeatureIntervention(**at, op="set", value=f.activation))
            return changes

        tops = [(f.activation, self.facts(f.layer, f.feature).max_activation) for f in new.values()]
        in_range = False if any(m is not None and v > m for v, m in tops) else None if any(m is None for _, m in tops) else True
        features = [self.feature(f) for f in (*[f for k, f in own.items() if k not in new], *new.values())]
        token = show(theirs.target.token)
        sets = self.found.swap_sets or []
        n = len(sets) if len(sets) >= SETS else 0
        checks = self.checks(features, None, (2 + n) * SECONDS_SHORT, in_range=in_range, notes=[LOOSE + (
            f" On average, {q.within_half * 100:.0f}% of a set's values are within half of the one they replace."
            if (q := self.found.swap_quality) else "") if n else
            f"No random sets could be drawn from {show(other.prompt)} to compare with, so the verdict is at most \"partially supported\"."])
        spec = self.spec(
            "swap", f"On this prompt, the circuit found for {show(other.prompt)} is enough to bring out its answer {token}.",
            features, [PlanTest(name=f"Switch this circuit off and put in the {len(new)} features of the other, at their normal values there",
                                experiment_id=self.exp.id, params=self.params(put_in(theirs.features), controls=0).model_copy(
                                    update={"target_token_id": theirs.target.token_id}))],
            PlanReason(share=theirs.share_carried, text=(
                f"In the other prompt's graph, that circuit carries {theirs.share_carried * 100:.1f}% of the explained influence on {token}.")),
            checks.model_copy(update={"can_reach_level_2": False, "close_controls": 0}), direction="up",
            target=TokenProb(token=theirs.target.token, token_id=theirs.target.token_id, prob=here), graph_job_id=mine.graph_job_id,
            if_not="The circuit is not enough by itself: other features, or attention to other words, are needed too.",
            rival=f"Putting in any other features of {show(other.prompt)} would also raise {token}.",
            ruled_out="Only a little: the random sets are only loosely like the circuit." if n else "No: there is nothing to compare with.")
        others = [PlanTest(
            name=f"Compare: put in random set {i} of {n} from {show(other.prompt)} instead", experiment_id=self.exp.id, params=self.params(
                put_in(s), controls=0, both_modes=False).model_copy(update={"target_token_id": theirs.target.token_id, "capture_changes": False}))
            for i, s in enumerate(sets[:n], 1)]
        return with_text(spec.model_copy(update={"confirm": [*spec.confirm, *others], "source_experiment_id": other.id}))

    def pairs(self, push: list[SuggestCandidate]) -> list[PlanSpec]:
        found = []
        for i, a in enumerate(push):
            for b in push[i + 1:]:
                if {site(x) for x in a.supplies} & {site(b)} or {site(x) for x in b.supplies} & {site(a)}:
                    continue  # one feeds the other: that is "Does A affect B?"
                theirs = {site(x) for x in b.supplies}
                shared = next((x for x in a.supplies if site(x) in theirs), None)
                if shared or (a.direct > 0 and b.direct > 0):
                    enough = both(a, b) >= FEW
                    found.append(((not enough, shared is None, a.rank + b.rank), a, b, shared))
        return [self.together(a, b, s) for _, a, b, s in sorted(found, key=lambda x: x[0])[:QUOTA["together"] * 5]]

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
            rival="Any change this strong at this word would raise it.", ruled_out=self.controls_answer(controls))

    def other_words(self, c: SuggestCandidate) -> list[PlanSpec]:
        return [self.needed(c, w, fair(w), PlanReason(share=c.share, rank=c.rank, text=(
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
                      key=lambda c: (fair(c) < FEW, c.rank)) if t.prob >= MIN_CHANGE else []
        pairs = sorted(((a, b) for a in self.found.candidates for b in a.supplies),
                       key=lambda ab: (links(*ab) < FEW, -ab[1].input_share, ab[0].rank))
        single = [self.needed(c) for c in push]
        whole = [s for s in (self.circuit_test(), self.two_prompts(), self.swap_test()) if s] if push else []
        return [*whole, *single, *self.pairs(push), *[self.contributes(a, b) for a, b in pairs],
                *[self.direct(c) for c in push if c.direct_share >= MOSTLY_DIRECT and c.feeds]]


def across(base: PlanSpec, prompts: list[tuple[Experiment, TokenProb, list[FeatureSite], str]]) -> PlanSpec:
    """``prompts``: each with its own answer, where the feature is, and its graph.

    The same feature on other prompts the user picked (level 3). Prompts without it in their graph count against it."""
    f = base.features[0]
    tests, absent = [], []
    for exp, answer, places, graph in prompts:
        if not places:
            absent.append(exp.prompt)
            continue
        first = base.tests[0].params
        tests.append(PlanTest(
            name=f"Switch it off in {show(exp.prompt)}", experiment_id=exp.id, target=answer, params=first.model_copy(update={
                "prompt": exp.prompt, "target_token_id": answer.token_id, "control_graph_job_id": graph, "control_match": "word", "interventions": [
                    FeatureIntervention(layer=p.layer, position=p.position, feature=p.feature, op="suppress") for p in places]})))
    n = len(prompts)
    return with_text(base.model_copy(update={
        "template": "across", "template_version": VERSION, "min_controls": ACROSS_CONTROLS, "tests": tests, "confirm": [half(t) for t in tests], "absent": absent, "watch": [],
        "hypothesis": f"{name(f)} is needed for the answer to prompts of this kind, not only to the first one.",
        "prediction": base.prediction.model_copy(update={"text": str(n)}),
        "if_not": "What was found on the first prompt does not hold for these prompts in general.",
        "rival": "The feature mattered on the first prompt by coincidence.",
        "rival_ruled_out": "Yes for these prompts, if enough of them agree. Other kinds of prompt stay open.",
        "why_suggested": PlanReason(share=0, text="You asked to check a supported result on prompts you picked."),
        "checks": base.checks.model_copy(update={
            "estimated_seconds": len(tests) * (SECONDS_ONE + SECONDS_SHORT), "notes": [
                f"{len(absent)} of the {n} prompts do not have this feature in their graph. They already count against the hypothesis."]
            if absent else []})}))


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


def others_text(spec: PlanSpec) -> str:
    """What a swapped-in circuit is compared with."""
    n = len(spec.confirm) - 1
    return (f"any of {n} random sets of features from the same source prompt" if spec.template_version >= 4
            else f"the circuit of any of {n} other prompts")


def with_text(spec: PlanSpec) -> PlanSpec:
    """Write the prediction out from its numbers, so the words can never say something else."""
    p, token = spec.prediction, show(spec.target.token)
    falls = "falls" if p.direction == "down" else "rises"
    rivals = f"the {CONTROLS} random sets" if spec.tests[0].params.circuit_job_id else f"the {CONTROLS} similar features"
    new = spec.template_version >= 6
    if new and not spec.tests[0].params.circuit_job_id:
        rivals = f"up to {CONTROLS} similar features at the same word (at least {spec.min_controls})"
    text = f"{token} {falls} by at least {points(p.min_change)}, and by more than with any of {rivals}."
    if spec.template == "together":
        text = text.replace("similar features", "similar pairs")
    if spec.template == "swap":
        n = len(spec.confirm) - 1
        text = f"{token} rises by at least {points(p.min_change)}" + (
            f", and by more than with {others_text(spec)}." if n >= MIN_CIRCUITS else ".")
    elif spec.template == "across":
        n = len(spec.tests) + len(spec.absent)
        rivals = f"the similar features there (at least {spec.min_controls})" if 3 <= spec.template_version < 6 else rivals
        text = (f"The hypothesis is supported on at least {-(-4 * n // 5)} of {n} prompts. On each, that prompt's own answer falls by "
                f"at least {points(p.min_change)}, by more than with any of {rivals}, and at half strength by at least a quarter of that.")
    elif spec.template == "contributes":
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
        if spec.template not in ("contributes", "across") and min_change > room:
            return f"{show(spec.target.token)} cannot change by {points(min_change)}: its probability is {spec.target.prob * 100:.1f}%."
        spec = spec.model_copy(update={"prediction": spec.prediction.model_copy(update={"min_change": min_change})})
    if control_seed is not None:
        spec = spec.model_copy(update={"tests": [
            t.model_copy(update={"params": t.params.model_copy(update={"control_seed": control_seed})}) if t.params.controls else t
            for t in spec.tests]})
    return with_text(spec)


# -- after the run ---------------------------------------------------------------------------------


def free_run(result: dict) -> dict:
    return next((r for r in result["runs"] if r["mode"] == "free"), result["runs"][0])


def _part(text: str, met: bool | None, measured: str, part: str = "extra") -> dict:
    return {"part": part, "text": text, "met": met, "measured": measured}


VERSION = 7  # of the rules a new test is approved under (``PlanSpec.template_version``)
NOTHING = 0.00005  # a move that prints as 0.00 points
STILL = 0.1  # a comparison that moved it by less than this share of the predicted size is counted separately


def digits(x: float, near: float | None = MIN_CHANGE, other: float | None = None) -> int:
    """One decimal, or more where one would hide on which side of a limit, or of the other number, it is. Beside the limit for the answer that includes
    the size under which a comparison counts as hardly moving."""
    limits = (near, near * STILL, other) if near == MIN_CHANGE else (near, other)
    d = 1
    while d < 4 and any(y is not None and abs(x) != abs(y) and f"{abs(x) * 100:.{d}f}" == f"{abs(y) * 100:.{d}f}" for y in limits):
        d += 1
    return d


def signed(x: float, other: float | None = None) -> str:
    return f"{x * 100:+.{digits(x, other=other)}f} points"


def percent(x: float, other: float | None = None) -> str:
    return f"{x * 100:+.{digits(x, MIN_MOVE, other)}f}%"


def in_place(tested: list[int], control: list) -> bool:
    """Whether each half of a comparison replaces its feature at that feature's own word. Both lists are in the same order."""
    return bool(control) and [i["position"] for i in control] == tested


def hardly(n: int, of: int, size: str, what: str) -> str:
    return f"{n} of the {of} moved {what} by less than {size}"


def thing(spec: PlanSpec) -> str:
    """What the prediction is about, so that a report never has to say "it"."""
    return "B" if spec.template == "contributes" else "the answer"


def places(spec: PlanSpec, i: int) -> str:
    n = len(spec.tests[i].params.interventions)
    return f"{n} {'place' if n == 1 else 'places'}"


def listed(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def outcome(spec: PlanSpec, results: list[dict], others: list[dict] = ()) -> dict:
    """The prediction next to what was measured, part by part. met None = this test could not check it.

    ``others``: a swap's runs with what it is compared with."""
    p, token = spec.prediction, show(spec.target.token)
    sign = -1 if p.direction == "down" else 1
    falls = "falls" if sign < 0 else "rises"
    first = free_run(results[0])
    controls = results[0].get("controls") or []
    delta = float(first["delta_target_prob"])
    parts = []

    def compared(mine: float, others: list[float], what: str, say: Callable[[float, float], str]) -> dict:
        beaten = sum(abs(mine) > abs(o) for o in others)
        few = len(others) < (spec.min_controls if spec.template_version >= 6 else CONTROLS)
        text = f"{what} more than with any of the comparisons"
        still = sum(abs(o) < STILL * p.min_change for o in others)
        size = f"{p.min_change * STILL * 100:.2g}{'%' if spec.template == 'contributes' else ' points'}"
        more = sorted((o for o in others if abs(o) >= abs(mine)), key=abs, reverse=True)
        measured = f"larger than {beaten} of {len(others)}" + ("" if not others else f"; the closest one moved {thing(spec)} {say(max(others, key=abs), mine)}" if not more else
            f"; as much or more: {listed([say(o, mine) for o in more])}") + (f"; {hardly(still, len(others), size, thing(spec))}" if still else "")
        if more and spec.template_version >= 7:  # whatever is missing, this has failed (Amendment 5)
            return _part(text, False, f"only {len(others)} {'comparison' if len(others) == 1 else 'comparisons'}, {measured}" if few else measured, "controls")
        if few:
            return _part(text, None, f"too few comparisons: {measured}", "controls")
        if sign * mine <= 0:
            return _part(text, None, f"does not count, because it did not move the predicted way ({measured})", "controls")
        if all(abs(o) < NOTHING for o in others) and spec.template_version < 6:  # at other words, where they could do nothing
            return _part(text, None, f"none of the comparisons moved it ({measured})", "controls")
        return _part(text, beaten == len(others), measured, "controls")

    if spec.template == "contributes":
        w = spec.watch[0]

        def move(rows: list[dict]) -> float | None:
            row = next((r for r in rows if (r["layer"], r["position"], r["feature"]) == site(w)), None)
            return None if row is None or row["before"] <= 0 else (row["after"] - row["before"]) / row["before"]

        mine = move(first.get("watched") or [])
        others = [m for c in controls if (m := move(c.get("watched") or [])) is not None]
        text = f"B {falls} by at least {p.min_change * 100:.0f}% of its normal value"
        if mine is None:
            parts.append(_part(text, None, "B was not active in the unchanged run", "effect"))
        else:
            parts += [_part(text, sign * mine >= p.min_change, percent(mine), "effect"), compared(mine, others, "B moves", percent)]
    else:
        parts += [_part(f"{token} {falls} by at least {points(p.min_change)}", sign * delta >= p.min_change, signed(delta), "effect")]
        if p.beats_controls:
            parts.append(compared(delta, [float(c["delta_target_prob"]) for c in controls], f"{token} moves", signed))
    if spec.template == "swap" and len(spec.confirm) > MIN_CIRCUITS:
        rises = [float(free_run(r)["delta_target_prob"]) for r in others]
        parts.append(_part(f"{token} rises more than with {others_text(spec)}",
                           all(delta > x for x in rises) if rises else None,
                           f"larger than {sum(delta > x for x in rises)} of {len(rises)}; the largest other one moved it {signed(max(rises))}"
                           if rises else "not run", "controls"))
    if spec.template == "direct":
        held = float(free_run(results[1])["delta_target_prob"])
        fell = delta <= -p.min_change
        parts.append(_part("At least half of the effect stays when the later features are held", held <= delta / 2 if fell else None,
                           f"{signed(held)} with them held" + ("; there was no fall as large as predicted to compare with" if not fell else
                               "; that is more than without holding them, so the later features work against it" if held < delta - ADDS_UP else "")))
    if spec.template == "two_prompts":
        there = free_run(results[1])
        mine, theirs = (-float(r["delta_target_prob"]) / max(float(r["target_prob_before"]), 1e-9) for r in (first, there))
        parts.append(_part("The other prompt loses less than half as large a share", None if mine <= 0 else theirs < mine / 2,
                           f"here {mine * 100:.0f}% of the probability is lost ({places(spec, 0)} switched off), there {theirs * 100:.0f}% ({places(spec, 1)} switched off)"))
    met = [x["met"] for x in parts]
    evidence = results[0].get("evidence") or {}
    return {"parts": parts, "all_met": False if False in met else None if None in met else True,
            "evidence_level": evidence.get("level"), "evidence_label": evidence_label(results[0], delta), "answer": answer_move(results[0]),
            "interaction": interaction(results) if spec.template == "together" else None}


def answer_move(result: dict) -> dict:
    """What happened to the answer itself: where it started, how far it moved, and how far with attention fixed."""
    run = free_run(result)
    fixed = next((r for r in result["runs"] if r["mode"] == "frozen"), None)
    return {"before": float(run["target_prob_before"]), "moved": float(run["delta_target_prob"]),
            "fixed": None if fixed is None else float(fixed["delta_target_prob"]),
            "top": next(({"token": t["token"], "prob": float(t["prob"])} for t in run.get("baseline_top_k") or []), None)}


def compared_label(result: dict) -> str:
    """What level 2 means, in numbers. Written from the result, because older ones were saved with stronger words."""
    controls = result.get("controls") or []
    if result.get("circuit_job_id"):
        return f"Larger than {len(controls)} random sets of features, which are only loosely alike"
    label = f"Larger than all {len(controls)} comparisons on this prompt"
    words = [a["intervention"]["position"] for a in result.get("applied") or []]
    if words and all(c.get("interventions") for c in controls):
        there = sum(in_place(words, c["interventions"]) for c in controls)
        label += "" if there == len(controls) else f", {there} of them at the changed word"
        label += ", so this level says little" if there < FEW else ""
    return label


def evidence_label(result: dict, delta: float) -> str | None:
    """The level in words that say what was below which cut-off (ADR-013: "changes the output" stood beside 0.0 points)."""
    evidence = result.get("evidence") or {}
    level = evidence.get("level")
    if level == 2:
        return compared_label(result)
    if level == 0:
        return f"Below the cut-offs: with attention free, the answer moved by less than {points(MIN_CHANGE)}, and the rest of the output hardly changed"
    if level == 1 and abs(delta) < MIN_CHANGE:
        return f"The output changed on this prompt, but with attention free the answer itself moved by less than {points(MIN_CHANGE)}"
    return evidence.get("label")


def interaction(results: list[dict]) -> dict:
    """Two features switched off together, against the sum of each alone (ADR-010 decision 4)."""
    both, a, b = (float(free_run(r)["delta_target_prob"]) for r in results[:3])
    total, before = a + b, float(free_run(results[0])["target_prob_before"])
    numbers = f"With attention free: together {signed(both)}, A alone {signed(a)}, B alone {signed(b)}, sum {signed(total)}."
    if max(abs(both), abs(a), abs(b)) < ADDS_UP:
        return {"label": "Too small to tell", "text": f"{numbers} None of these is large enough to compare."}
    if not 0 <= before + total <= 1:
        return {"label": "Cannot be told", "text": f"{numbers} The sum is more than the probability can move, so it must fall short."}
    if abs(both - total) <= ADDS_UP:
        if min(abs(a), abs(b)) < ADDS_UP:
            small = "B" if abs(a) > abs(b) else "A"
            if max(abs(a), abs(b)) < ADDS_UP:
                return {"label": "Too small to tell", "text": f"{numbers} Neither is large enough alone to compare."}
            return {"label": "Cannot be told", "text": f"{numbers} {small} alone moves the answer by less than {points(ADDS_UP)}, so "
                                                                "this does not show how the two work together."}
        return {"label": "Compatible with adding up", "text": f"{numbers} Together they come within {points(ADDS_UP)} of the sum. A smaller difference is not judged."}
    if a * b < 0:
        return {"label": "They pull in opposite directions", "text": f"{numbers} Together they do not come to the sum."}
    if abs(both) < abs(total):
        return {"label": "They overlap", "text": f"{numbers} Together they do less than the sum."}
    return {"label": "Together they do more than apart", "text": f"{numbers} For example, each may cover for the other."}


def outcome_across(spec: PlanSpec, results: list[dict], answers: list[bool | None], halves: list[dict | None] = ()) -> dict:
    """One row per prompt. ``answers``: whether each prompt supports it, None when that is open. ``halves``: their second runs."""
    parts = []
    for t, r, v, h in zip(spec.tests, results, answers, halves or [None] * len(results)):
        parts.append(_part(f"{show(t.params.prompt)}: {show((t.target or spec.target).token)} depends on it",
                           v, f"{signed(float(free_run(r)['delta_target_prob']))}, from {float(free_run(r)['target_prob_before']) * 100:.1f}%" + (
                               f"; {signed(fixed)} with attention fixed" if (fixed := answer_move(r)["fixed"]) is not None else "") + (
                               f"; {signed(float(free_run(h)['delta_target_prob']))} at half strength" if h else "") + (
                               f"; switched off at token {', '.join(str(i.position) for i in t.params.interventions)}")))
    parts += [_part(f"{show(p)}: the feature is in its graph", False, "not in the graph") for p in spec.absent]
    return {"parts": parts, "all_met": None, "evidence_level": None, "evidence_label": None, "interaction": None}


def tally(plans: list[dict]) -> dict:
    """How the approved experiments did, failures included. Tests run before their prediction was written do not count."""
    mine = [p for p in plans if p["status"] == "approved"]
    done = [p for p in mine if p["outcome"] is not None]
    about_output = [p for p in done if p["spec"]["template"] not in ("contributes", "across")]
    return {"approved": len(mine), "finished": len(done), "all_met": sum(p["outcome"]["all_met"] is True for p in done),
            "verdicts": {k: n for k in VERDICTS if (n := sum((p.get("verdict") or {}).get("id") == k for p in mine))},
            "about_output": len(about_output),
            "level_2": sum((p["outcome"]["evidence_level"] or 0) >= 2 for p in about_output)}


__all__ = ["Builder", "FeatureFacts", "across", "choose", "edit", "fingerprint", "outcome", "same_test", "tally", "test_key"]
