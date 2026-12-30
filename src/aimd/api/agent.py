"""The research agent (ADR-011): the app runs the loop, and Claude or a simple rule only picks from a list.

Everything it knows is in the store. ``tick`` takes one investigation one step further and can be called again after
a crash at any point: a choice is saved before it is carried out, and a job is announced before it is started.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import TypeAdapter

from aimd.api import agent_claude as cl
from aimd.api import plans as tpl
from aimd.api import rivals, verdicts
from aimd.api.errors import ApiError
from aimd.api.plan_routes import PlanSupport
from aimd.contracts import (
    AttributeParams,
    CircuitParams,
    ErrorCode,
    Experiment,
    ExperimentCreate,
    ExperimentPlan,
    Explanation,
    FitCheckResponse,
    GenerateParams,
    GenerationSettings,
    Investigation,
    InvestigationSetup,
    InvestigationStep,
    JobInfo,
    JobParams,
    JobStatus,
    LoadConfig,
    SuggestParams,
    WordsParams,
)
from aimd.dictionary.label import LabelerUnavailable
from aimd.filelock import FileLock
from aimd.ports import NotFoundError
from aimd.registry import Registry

log = logging.getLogger("aimd.api.agent")
_params: TypeAdapter = TypeAdapter(JobParams)

ROUND = 4  # tests in one round of approval
PER_FEATURE = 3  # tests of one feature
DRY_SPELL = 4  # finished tests in a row without support: time to stop
MAX_DESCRIBE = 10
WORKER_WAIT_S = 600
LAST_QUESTIONS = 2  # kept for writing the report
SAME_VALUE = 1e-3  # two runs of the same test: how far a held value may differ, as a share of it (GPUs differ by about 0.00001)
LUCK = 1 / 23  # ADR-010: random features that passed the first test
ENDED = ("stopped", "finished")
BUSY = (JobStatus.queued, JobStatus.running)
ACROSS_ROOM = 15  # 5 graphs, 5 tests and 5 second runs

Steps = list[InvestigationStep]
Option = dict[str, Any]  # {id, text, action}


class Paused(Exception):
    """Something the agent cannot solve. The user can continue later."""

    def __init__(self, message: str, hint: str | None = None, key: str | None = None):
        super().__init__(message)
        self.message, self.hint, self.key = message, hint, key


class OutOfTime(Exception):
    """The time limit was passed while a job was running."""


class External:
    """A question to Claude: asked without holding the lock, so that Stop works meanwhile."""

    def __init__(self, call: Callable[[], Any], then: Callable[[Any], None]):
        self.call, self.then = call, then


def last(steps: Steps, *kinds: str, **match: Any) -> InvestigationStep | None:
    return next((s for s in reversed(steps) if s.kind in kinds and all(s.data.get(k) == v for k, v in match.items())), None)


def every(steps: Steps, *kinds: str, **match: Any) -> Steps:
    return [s for s in steps if s.kind in kinds and all(s.data.get(k) == v for k, v in match.items())]


def same_elsewhere(a: ExperimentPlan, b: ExperimentPlan) -> bool:
    """Whether two plans are the same test in two investigations: unlike ``test_key`` it leaves out which experiment they ran in.
    A held feature gets the value measured in its own run. Another GPU gives a slightly different one, so values are compared with
    a tolerance: rounded values can still differ in the last digit."""
    def parts(p: ExperimentPlan) -> tuple[list, list[float]]:
        key, values = [p.spec.template, p.spec.target.token_id], []
        for t in p.spec.tests:
            ivs = sorted(t.params.interventions, key=lambda i: (i.layer, i.position, i.feature, i.op or "set", i.scale or 0))
            key.append([t.params.prompt, [(i.layer, i.position, i.feature, i.op or "set", i.scale or 0) for i in ivs],
                        sorted(tpl.site(w) for w in t.params.watch)])
            values += [i.value if i.op in (None, "set") else 0.0 for i in ivs]
        return key, values
    (key_a, values_a), (key_b, values_b) = parts(a), parts(b)
    return key_a == key_b and all(math.isclose(x, y, rel_tol=SAME_VALUE, abs_tol=SAME_VALUE) for x, y in zip(values_a, values_b))


def luck(n: int) -> int:
    """The chance, in percent, that at least one of n random features passes the first test."""
    return round(100 * (1 - (1 - LUCK) ** n))


MEANING = " The app did not test whether what was found has to do with the meaning of your question."


def were(ids: list[str]) -> str:
    return f"{', '.join(ids)} {'was' if len(ids) == 1 else 'were'}"


def feature_names(t: dict) -> set[str]:
    return {f"L{f['layer']}:{f['feature']}" for f in t["view"]["spec"].get("features", [])}


def one(t: dict) -> str | None:
    """The feature, when the test changed exactly one."""
    names = feature_names(t)
    return next(iter(names)) if len(names) == 1 else None


def on_prompts(t: dict) -> str:
    n, absent = (t["view"].get("verdict") or {}).get("prompts"), len(t["view"]["spec"].get("absent") or [])
    return t["id"] + (f": {n['supported']} of {n['tested']} prompts, {n['needed']} needed" + "".join(
        f", {m['answer']} {tpl.signed(m['moved']).removesuffix(' points')} of {m['before'] * 100:.1f} ({verdicts.SAYS[m.get('says', m['supported'])]})" for m in n.get("moved", [])) if n else "") + (
        f", {absent} not run because the feature is not in their graph" if absent else "")


def size(t: dict) -> str:
    a = (t["view"].get("outcome") or {}).get("answer")
    return t["id"] + (f": {tpl.signed(a['moved']).removesuffix(' points')} of {a['before'] * 100:.1f} points" if a else "")


def weak_comparisons(done: list[tuple], ids: list[str]) -> str:
    """Whether what was found rests on comparisons that could hardly win, or on some that nearly did."""
    of = [(t, c) for t, _ in done if t["id"] in ids and (c := (t["view"].get("verdict") or {}).get("compared")) and c["known"] and c["runs"]
          and t["view"]["spec"]["template"] not in ("circuit", "two_prompts", "swap")]
    thin = [f"{t['id']} had {c['telling']} of {c['runs']}" if t["view"]["spec"]["template"] != "across" else
            f"{t['id']} had fewer than {c['needed']} on {c['thin']} of the {c['prompts']} prompts that support it" for t, c in of if c["telling"] < c["needed"]]
    near: dict[str, list[str]] = {}
    for t, c in of:
        if c["reached"] or c.get("away"):
            kind, away = t["view"]["spec"]["template"], f", and {c['away']} the other way" if c.get("away") else ""
            near.setdefault("B" if kind == "contributes" else "the answer", []).append(
                f"{c['reached']} of {c['runs']}{away} in {t['id']}" if kind != "across" else
                f"up to {c['reached']}" + (f", and up to {c['away']} the other way," if away else "") + f" on a prompt in {t['id']}")
    return (f" Few comparisons changed a different feature at the tested word, and a change elsewhere often does nothing: {', '.join(thin)}." if thin else "") + (
        "".join(f" Comparisons that moved {what} the same way by the predicted size, each by less than the tested feature: {'; '.join(x)}." for what, x in near.items()))


def starts_low(done: list[tuple]) -> str:
    """A low start makes 5 points a large share, so that "not supported" says little."""
    for t, _ in done:
        a, p = (t["view"].get("outcome") or {}).get("answer"), t["view"]["spec"].get("prediction")
        if a and p and p["direction"] == "down" and t["view"]["spec"]["template"] in verdicts.SINGLE and p["min_change"] > a["before"] / 2:
            return (f" The answer starts at {a['before'] * 100:.1f}%, so the predicted fall of {tpl.points(p['min_change'])} is {p['min_change'] / a['before'] * 100:.0f}% of all it can lose. "
                    "A feature that matters can fail such a test.")
    return ""


def unsettled(done: list[tuple]) -> str:
    """Inconclusive tests in which the answer did fall by the predicted size in one of the attention modes."""
    rows = [t for t, v in done if v == "inconclusive" and (a := (t["view"].get("outcome") or {}).get("answer")) and t["view"]["spec"]["template"] not in ("contributes", "across", "swap")
            and min(a["moved"], a["fixed"] or 0) <= -tpl.MIN_CHANGE]
    return "" if not rows else (f" {'; '.join(two_modes(t, always=True) for t in rows)}: the answer fell by {tpl.points(tpl.MIN_CHANGE)} or more in at least one attention mode, but "
                                f"{'this test was' if len(rows) == 1 else 'these tests were'} inconclusive.")


def partly(done: list[tuple]) -> str:
    """The partially supported ones, each with its size and every check that did not hold."""
    rows, many = [], [on_prompts(t) for t, v in done if v == "partial" and t["view"]["spec"]["template"] == "across"]
    for t, v in done:
        if v == "partial" and t["view"]["spec"]["template"] != "across":
            checks = [c for c in t["view"]["verdict"].get("checks", []) if c["key"] in ("controls", "modes", "half", "range", "each")]
            failed, part, never = ([c["name"].lower() for c in checks if c["status"] == s] for s in ("failed", "partly", "not_possible"))
            why = "; ".join(filter(None, [failed and f"failed: {', '.join(failed)}", part and f"only in part: {', '.join(part)}", never and f"not possible: {', '.join(never)}"]))
            kind = t["view"]["spec"]["template"]
            moved = two_modes(t) if kind != "contributes" else t["id"]
            if kind == "contributes" and (parts := (t["view"].get("outcome") or {}).get("parts")):
                moved += f", about a link between two features: B moved {parts[0]['measured']}"
            rows.append(f"{moved}{' (' + why + ')' if why else ''}")
    return " ".join(filter(None, [rows and f"{'; '.join(rows)} {'was' if len(rows) == 1 else 'were'} partially supported: the change was as large as predicted, but at least one check did not hold "
                                           "or could not be made.",
                                  many and f"Partially supported, under the rules it was approved with: {'; '.join(many)}."]))


def only_in_part(done: list[tuple], answers: list[str]) -> str:
    """The answer fell as much as predicted, but another part of the prediction failed (most often: that the feature acts directly)."""
    known, rows = {one(t) for t, _ in done if t["id"] in answers} - {None}, []
    for t, v in done:
        parts = (t["view"].get("outcome") or {}).get("parts") or []
        if v == "not_supported" and t["view"]["spec"]["template"] in ("direct", "two_prompts") and parts and parts[0]["met"] and one(t) not in known:
            no = [p for p in parts[1:] if p["met"] is False]
            what = f"when {one(t)} was switched off, " if one(t) else ""
            rows.append(f" {two_modes(t, always=True)}: {what}the answer fell by the predicted size with attention free, but this did not come true: "
                        + "; ".join(f"{p['text'][0].lower() if not p['text'].startswith(chr(34)) else p['text'][0]}{p['text'][1:]} ({p['measured']})" for p in no)
                        + ". So the verdict is not supported. This test was not repeated at half strength.")
    return "".join(rows)


def easily_moved(done: list[tuple]) -> str:
    """Said beside the conclusion, not only at the test that showed it: it is about the prompt."""
    found = [(t["id"], c["text"]) for t, _ in done if t["view"]["spec"]["template"] != "across"
             for c in (t["view"].get("verdict") or {}).get("checks", []) if c["key"] == "fragile"]
    if not found:
        return ""
    first, text = min(found, key=lambda x: "features at once" in x[1])  # a comparison of one feature says more than one of twenty
    found = [x for x in found if x[0] == first] + [x for x in found if x[0] != first]
    many = "Other large changes can move this answer too" if "features at once" in text else "Other changes can move this answer too"
    return f" {many}: in {first}, {text.split(', so ')[0]}." + (f" The same warning stands at {', '.join(i for i, _ in found[1:])}." if found[1:] else "")


def raised(done: list[tuple]) -> str:
    """Features whose absence made the answer clearly more likely, in both attention modes: they work against it."""
    out = {}
    for t, _ in done:
        a = (t["view"].get("outcome") or {}).get("answer")
        if a and one(t) and a["fixed"] is not None and min(a["moved"], a["fixed"]) >= tpl.MIN_CHANGE and t["view"]["spec"]["template"] in (*verdicts.SINGLE, "contributes") and (
                t["view"]["spec"].get("prediction") or {}).get("direction") == "down":
            out.setdefault(one(t), two_modes(t, always=True))
    return "" if not out else f" Switching off {', and '.join(f'{k} ({v})' for k, v in out.items())} raised the answer instead."


def second_choice(done: list[tuple], setup: InvestigationSetup | None) -> str:
    for t, _ in done:
        a = (t["view"].get("outcome") or {}).get("answer") or {}
        if setup and t["view"]["spec"]["template"] not in ("across", "swap") and (top := a.get("top")) and top["prob"] > a["before"] + 1e-6:
            return f' The model\'s own first choice was {tpl.show(top["token"])} ({top["prob"] * 100:.1f}%), not "{setup.answer}" ({a["before"] * 100:.1f}%).'
    return ""


def two_modes(t: dict, always: bool = False) -> str:
    a = (t["view"].get("outcome") or {}).get("answer") or {}
    far = a and a["fixed"] is not None and (always or abs(a["fixed"] - a["moved"]) >= tpl.ADDS_UP)
    return size(t) + (f", and {tpl.signed(a['fixed'])} with attention fixed" if far else "")


def link_sizes(done: list[tuple], links: list[str]) -> str:
    moved = [two_modes(t) for t, _ in done if t["id"] in links]
    return f" What switching A off did to the answer itself ({'; '.join(moved)}) was not part of those predictions." if links else ""


def side_effects(done: list[tuple], answers: list[str]) -> str:
    """A link test also shows what happened to the answer. That was not its prediction, so it is a hint and never a finding."""
    known, out = {one(t) for t, _ in done if t["id"] in answers}, []
    for t, v in done:
        a = (t["view"].get("outcome") or {}).get("answer")
        if t["view"]["spec"]["template"] == "contributes" and v != "invalid" and a and one(t) and one(t) not in known and \
                max(a["moved"], a["fixed"] if a["fixed"] is not None else a["moved"]) <= -tpl.MIN_CHANGE:
            half = f" ({tpl.signed(a['half'])} at half strength{', less than a quarter' if a['half'] / a['moved'] < verdicts.HALF_KEEPS else ''})" if a.get("half") is not None else ""
            tested = [f"{x['id']} ran the same change to test whether it acts directly: {verdicts.LABELS[w].lower()}." if x["view"]["spec"]["template"] == "direct" else
                      f"{x['id']} tested that: {verdicts.LABELS[w].lower()}." for x, w in done
                      if x["view"]["spec"]["template"] in verdicts.SINGLE and one(x) == one(t)]
            out.append(f"In {t['id']}, switching off {one(t)} also lowered the answer by {-a['moved'] * 100:.1f} of its {a['before'] * 100:.1f} points{half}. "
                       + (" ".join(tested) or "No test predicted that, so it is a hint to test, not a finding."))
    return " ".join(out)


def depends_on(tests: list[dict], ids: list[str], setup: InvestigationSetup) -> str:
    """What was found, about this prompt and this answer. The app cannot know whether that answers the question as it was typed (ADR-013)."""
    names, alone = {}, {one(t) for t in tests if t["id"] in ids}
    many = "Each number is for that change alone. They can overlap, so do not add them up. "
    for t in tests:
        # A pair adds nothing here when one of the two was already supported alone. It is still listed as supported.
        if t["id"] in ids and (one(t) or not alone & feature_names(t)):
            found = " with ".join(dict.fromkeys(f"L{f['layer']}:{f['feature']}" for f in t["view"]["spec"]["features"])) or "the tested features"
            names.setdefault(found, []).append(size(t))
    return f'On the prompt "{setup.prompt}", the answer "{setup.answer}" depends on ' + ", and on ".join(
        f"{k} ({'; '.join(v)})" for k, v in names.items()) + ". " + (many if len(names) > 1 else "")


def conclude(tests: list[dict], ended: str | None = None, gave_up: bool = False, setup: InvestigationSetup | None = None) -> dict:
    """The main conclusion, from the verdicts only (ADR-011 decision 8). Claude has no say in these words, except that it can
    say the question needs a kind of test that does not exist, which only lowers the conclusion."""
    ids = [(t, (t["view"].get("verdict") or {}).get("id")) for t in tests]
    done = [(t, v) for t, v in ids if v and t["view"].get("state") != "failed"]  # a stopped or failed run was not finished
    singles = sum(t["view"]["spec"]["template"] in verdicts.SINGLE for t, _ in done)
    by = {k: [t["id"] for t, v in done if v == k] for k in verdicts.LABELS}
    repeated = [t["id"] for t, v in done if v == "supported" and t["view"]["spec"]["template"] == "across"]
    links = [t["id"] for t, v in done if v == "supported" and t["view"]["spec"]["template"] == "contributes"]
    answers = [i for i in by["supported"] if i not in links]  # a link between two features says nothing about the answer
    if ended or gave_up or not done:
        kind, label = "not_enough", "Not enough information"
        text = ended or ("The kinds of test this app has cannot settle this question." if gave_up else "No test was finished.")
        if by["supported"]:
            text += f" Along the way, {were(by['supported'])} supported on this prompt."
    elif repeated:
        kind, label = "repeated", "Repeated on several prompts"
        across = {one(t) for t, _ in done if t["id"] in repeated}
        first = [t["id"] for t, _ in done if t["id"] in answers and t["id"] not in repeated and one(t) in across]
        text = depends_on(tests, first or repeated, setup) if setup else ""
        counts = [n for t, _ in done if t["id"] in repeated for n in [(t["view"].get("verdict") or {}).get("prompts")]]
        every_one = all(n and n["supported"] == n["tested"] for n in counts)
        text += f"On {'all other' if every_one else 'most of the other'} prompts chosen before the test, switching the same feature off also lowered the answer as much as predicted. It was switched off there at every word their graph has it (" + "; ".join(
            on_prompts(t) for t, _ in done if t["id"] in repeated) + ")." + MEANING
        others = [t for t, _ in done if t["id"] in answers and t["id"] not in (*first, *repeated)]
        if others:
            text += " Also supported, on this prompt only: " + ", ".join(
                f"{' with '.join(sorted(feature_names(t)))} ({size(t)})" for t in others) + "."
    elif answers:
        kind, label = "found", "Found on this prompt"
        checks = [t for t, _ in done if t["view"]["spec"]["template"] == "across"]
        covered = {one(t) for t in checks}
        unchecked = [t["id"] for t, _ in done if t["id"] in answers and one(t) not in covered]
        text = depends_on(tests, answers, setup) if setup else ""
        alone = {one(t) for t, _ in done if t["id"] in answers}
        pairs = {t["id"]: len(alone & feature_names(t)) for t, _ in done if t["id"] in answers and one(t) is None and alone & feature_names(t)}
        extra, both = [i for i, n in pairs.items() if n == 1], [i for i, n in pairs.items() if n > 1]
        text += f"{were(answers)} supported on this prompt." + (
            f" {', '.join(extra)} adds no finding: it changed a feature that was already supported by itself, together with another one." if extra else "") + (
            f" {', '.join(both)} adds no finding: both of its features were already supported by themselves." if both else "") + (
            " ") + (
            f"The check on other prompts ({'; '.join(on_prompts(t) for t in checks)}) did not show that it holds there." + (
                f" No such test was run for {', '.join(unchecked)}." if unchecked else "") if checks else
            "It was not tested on other prompts.") + MEANING
    elif links or by["partial"]:
        kind, label = "lead", "A lead, not an answer"
        text = " ".join(filter(None, [
            links and f"{were(links)} supported, but only for a link between two features. No supported test shows what the answer itself depends on.{link_sizes(done, links)}{weak_comparisons(done, links)}",
            partly(done)]))
    else:
        kind, label, text = "none", "No answer found", "No test supported any explanation."
    if kind in ("repeated", "found"):
        if links:
            text += f" {were(links)} also supported, but only for a link between two features.{link_sizes(done, links)}"
        text += weak_comparisons(done, by["supported"]) + (f" {partly(done)}" if by["partial"] else "")
    if kind != "not_enough":
        text += only_in_part(done, answers) + unsettled(done) + raised(done) + easily_moved(done) + second_choice(done, setup) + starts_low(done)
    if kind != "not_enough" and (hint := side_effects(done, answers)):
        text += f" {hint}"
    out = {"kind": kind, "label": label, "text": text, "tests": len(done), "single": singles, "luck": luck(singles),
           "verdicts": {k: len(v) for k, v in by.items() if v}}
    return out


class Agent:
    def __init__(self, store, plans: PlanSupport, *, submit: Callable[[Experiment, Any], JobInfo], refresh: Callable[[JobInfo], JobInfo],
                 load_result: Callable[[str], dict], cancel: Callable[[str], JobInfo], ping: Callable[[], Any],
                 fits: Callable[[LoadConfig], FitCheckResponse], registry: Registry, features: Any = None,
                 make_client: Callable[[], Any] | None = None, wait_s: float = 1.0,
                 lock_file: Path | None = None):
        self.store, self.plans, self.submit, self.refresh, self.load_result = store, plans, submit, refresh, load_result
        self.cancel, self.ping, self.fits, self.registry, self.features = cancel, ping, fits, registry, features
        self.make_client = make_client
        self.wait_s, self.lock_file = wait_s, lock_file
        self.elsewhere = False  # another copy of the API on the same data drives the investigations
        self.guard = threading.Lock()
        self.locks: dict[str, threading.RLock] = {}
        self.down: dict[str, float] = {}  # investigation -> since when the worker does not answer
        self.unclean: set[str] = set()  # ended, but a job may still be running
        self.asking: set[str] = set()
        self.views: dict[tuple, dict] = {}
        self.wakeup = threading.Event()
        self.thread: threading.Thread | None = None

    # -- running in the background --------------------------------------------------------------
    def start(self) -> None:
        """After a restart: go on with what was running, and stop jobs an ended investigation left behind."""
        for inv in self.store.list_investigations(list(ENDED)):
            if any(j.status in BUSY for j in self.jobs(inv)):
                self.unclean.add(inv.id)
        if self.unclean or self.store.list_investigations(["running"]):
            self.wake()

    def wake(self) -> None:
        with self.guard:
            self.wakeup.set()
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, name="aimd-agent", daemon=True)
                self.thread.start()

    def _loop(self) -> None:
        held: FileLock | None = None
        while True:
            self.wakeup.clear()
            if held is None and self.lock_file is not None:
                try:
                    held = FileLock(self.lock_file)
                except OSError:  # two copies would run every job twice
                    self.elsewhere = True
                    time.sleep(self.wait_s)
                    if self.store.list_investigations(["running"]):
                        continue
                    with self.guard:
                        self.thread = None
                        return
                self.elsewhere = False
            moved, busy = False, False
            try:
                for inv in reversed(self.store.list_investigations(["running"])):
                    busy = True
                    moved = self.tick(inv.id) or moved
                for investigation_id in list(self.unclean):
                    busy = True
                    self._sweep(investigation_id)
            except Exception:  # the store itself failed; try again
                log.exception("the agent loop failed")
                busy = True
            if not busy:
                with self.guard:
                    if not self.wakeup.is_set():
                        if held is not None:
                            held.close()
                        self.thread = None
                        return
            if not moved:
                self.wakeup.wait(self.wait_s)

    def lock(self, investigation_id: str) -> threading.RLock:
        with self.guard:
            return self.locks.setdefault(investigation_id, threading.RLock())

    def tick(self, investigation_id: str) -> bool:
        """One step further. Returns whether anything changed, so that the caller can go on at once."""
        try:
            with self.lock(investigation_id):
                inv = self.store.get_investigation(investigation_id)
                if inv.status != "running" or inv.id in self.asking:
                    return False
                before = self._mark(inv.id)
                work = self._guarded(inv, lambda: self._next(inv, self.store.list_steps(inv.id)))
                if not isinstance(work, External):
                    return self._mark(inv.id) != before
                self.asking.add(inv.id)
        except NotFoundError:
            return False  # deleted
        try:
            answer, error = None, None
            try:
                answer = work.call()
            except Exception as exc:
                error = exc
            with self.lock(investigation_id):
                inv = self.store.get_investigation(investigation_id)
                if inv.status == "running":
                    self._guarded(inv, lambda: self._answered(inv, work, answer, error))
        except NotFoundError:
            pass
        finally:
            self.asking.discard(investigation_id)
        return True

    def _mark(self, investigation_id: str) -> tuple:
        steps = self.store.list_steps(investigation_id)
        return len(steps), self.store.get_investigation(investigation_id).status

    def _guarded(self, inv: Investigation, call: Callable[[], Any]) -> Any:
        try:
            out = call()
            self.down.pop(inv.id, None)
            return out
        except Paused as exc:
            self._pause(inv, exc.message, exc.hint, exc.key)
        except OutOfTime:
            self._halt(inv)
            steps = self.store.list_steps(inv.id)
            self.store.add_step(inv.id, "out_of_time", {})
            if (c := self._open(steps)) is not None:
                self.store.add_step(inv.id, "done", {"choice": c.n, "text": "Stopped: the time limit was reached."})
        except ApiError as exc:
            if exc.error.code is not ErrorCode.worker_unavailable:
                self._pause(inv, exc.error.message, exc.error.hint)
            elif time.monotonic() - self.down.setdefault(inv.id, time.monotonic()) > WORKER_WAIT_S:
                self.down.pop(inv.id, None)
                self._pause(inv, "The worker could not be reached for 10 minutes.", "Start the worker, then continue.")
        except LabelerUnavailable as exc:
            self._pause(inv, f"Claude could not be reached. {exc}", "Continue when it works again. Nothing is lost.")
        except NotFoundError as exc:
            self._pause(inv, f"Something this investigation needs was deleted: {exc}", "Stop it, and start a new one.")
        except Exception as exc:
            log.exception("investigation %s failed", inv.id)
            self._pause(inv, f"An unexpected error: {type(exc).__name__}: {exc}", "Continue to try again, or stop it.")
        return None

    def _pause(self, inv: Investigation, message: str, hint: str | None = None, key: str | None = None) -> None:
        self.store.add_step(inv.id, "paused", {"message": message, "hint": hint, "key": key})
        self.store.update_investigation(inv.id, status="paused", message=message, hint=hint)

    # -- what the user does ---------------------------------------------------------------------
    def create(self, question: str, chooser: str, share_saved: bool = False, consent: str | None = None,
               replay_of: str | None = None, project_id: str | None = None, waiting: dict | None = None) -> Investigation:
        inv = self.store.create_investigation(Investigation(
            id=str(uuid.uuid4()), created_at=datetime.now(timezone.utc), question=question, chooser=chooser,
            share_saved=share_saved, status="running" if chooser == "claude" else "waiting", replay_of=replay_of, project_id=project_id))
        if consent:
            self.store.add_step(inv.id, "consent", {"text": consent, "share_saved": share_saved})
        if chooser != "claude":
            self._wait(inv, waiting or {"kind": "setup"})
        self.wake()
        return self.store.get_investigation(inv.id)

    def approve_setup(self, inv: Investigation, setup: InvestigationSetup, use_rule: bool = False) -> None:
        """Locks the setup. Using the rule from here on is allowed; the other way round needs the user's OK first."""
        with self.lock(inv.id):
            self.store.add_step(inv.id, "setup", setup.model_dump(mode="json"))
            self.store.update_investigation(inv.id, setup=setup.model_dump(mode="json"), status="running", waiting=None, message=None,
                                            hint=None, **({"chooser": "rule"} if use_rule and inv.chooser == "claude" else {}))
        self.wake()

    def decide(self, inv: Investigation, data: dict) -> None:
        with self.lock(inv.id):
            self.store.add_step(inv.id, "decision", {"choice": inv.waiting["step"], "kind": inv.waiting["kind"], **data})
            self.store.update_investigation(inv.id, status="running", waiting=None)
        self.wake()

    def resume(self, investigation_id: str) -> bool:
        with self.lock(investigation_id):
            inv = self.store.get_investigation(investigation_id)
            if inv.status != "paused":
                return False
            paused = last(self.store.list_steps(inv.id), "paused")
            self.store.add_step(inv.id, "continued", {"key": paused.data.get("key") if paused else None})
            self.store.update_investigation(inv.id, status="running", message=None, hint=None)
        self.wake()
        return True

    def stop(self, investigation_id: str) -> bool:
        with self.lock(investigation_id):
            inv = self.store.get_investigation(investigation_id)
            if inv.status in ENDED:
                return False
            self.store.add_step(inv.id, "stopped", {})
            self.store.update_investigation(inv.id, status="stopped", waiting=None, message=None, hint=None,
                                            finished_at=datetime.now(timezone.utc))
            self.unclean.add(inv.id)
            self._halt(inv)
            self.store.update_investigation(inv.id, conclusion=self._conclusion(inv, self.store.list_steps(inv.id)))
        self.wake()
        return True

    def _halt(self, inv: Investigation) -> None:
        """Nothing of this investigation keeps running, and no second run starts later."""
        steps = self.store.list_steps(inv.id)
        for plan_id in self.plan_ids(steps):
            try:
                self.plans.hold(self.store.get_plan(plan_id))
            except NotFoundError:
                pass
        for job in self.jobs(inv):
            if job.status in BUSY:
                try:
                    self.cancel(job.job_id)
                except ApiError:
                    self.unclean.add(inv.id)  # worker unreachable: asked again later
        for s in every(steps, "started", what="collect"):
            if last(steps, "collected", choice=s.data["choice"]) is None and self.features is not None:
                self.features.cancel(s.data["job_id"])

    def _sweep(self, investigation_id: str) -> None:
        with self.lock(investigation_id):
            try:
                inv = self.store.get_investigation(investigation_id)
                busy = False
                for job in self.jobs(inv):
                    if job.status in BUSY and self.refresh(job).status in BUSY:
                        busy = True
                        self.cancel(job.job_id)
            except ApiError:
                return
            except NotFoundError:
                busy = False
            if not busy:
                self.unclean.discard(investigation_id)

    # -- reading the record ---------------------------------------------------------------------
    @staticmethod
    def _open(steps: Steps) -> InvestigationStep | None:
        c = last(steps, "choice")
        return c if c is not None and last(steps, "done", choice=c.n) is None else None

    @staticmethod
    def plan_ids(steps: Steps) -> list[str]:
        """The tests it ran, in order: the first is T1."""
        return list(dict.fromkeys(s.data["plan_id"] for s in every(steps, "started", what="test")))

    def tests(self, steps: Steps) -> list[dict]:
        out = []
        for i, plan_id in enumerate(self.plan_ids(steps)):
            try:
                plan = self.store.get_plan(plan_id)
            except NotFoundError:
                continue  # its experiment was deleted
            out.append({"id": f"T{i + 1}", "plan": plan, "view": self._view(plan)})
        return out

    def _view(self, plan: ExperimentPlan) -> dict:
        """Reading a finished test loads all its results, so what cannot change any more is kept."""
        key = (plan.id, tuple(plan.job_ids), tuple(plan.confirm_job_ids))
        if key not in self.views:
            view = self.plans.view(plan)
            if view["state"] != "done":
                return view
            plan = self.store.get_plan(plan.id)  # reading it may have started its second run
            self.views[plan.id, tuple(plan.job_ids), tuple(plan.confirm_job_ids)] = view
            return view
        return self.views[key]

    def experiments(self, inv: Investigation) -> list[Experiment]:
        return self.store.investigation_experiments(inv.id)

    def jobs(self, inv: Investigation) -> list[JobInfo]:
        return [j for e in self.experiments(inv) for j in self.store.list_jobs(e.id)]

    def used(self, inv: Investigation, steps: Steps) -> dict:
        now, jobs = datetime.now(timezone.utc), self.jobs(inv)
        seconds = sum(max(0.0, ((j.finished_at or now) - j.started_at).total_seconds()) for j in jobs if j.started_at is not None)
        collected = every(steps, "started", what="collect")
        seconds += sum(s.data.get("seconds") or 0 for s in every(steps, "collected"))
        return {"tests": len(self.plan_ids(steps)) + len(every(steps, "trial")), "jobs": len(jobs) + len(collected), "minutes": round(seconds / 60, 1),
                "prompts": len(self.experiments(inv)), "questions": len(every(steps, "asked"))}

    def _conclusion(self, inv: Investigation, steps: Steps) -> dict:
        wrong = last(steps, "decision", kind="wrong_answer")
        gave_up = last(steps, "choice")
        if inv.setup is not None and inv.setup.compare and last(steps, "trial") is not None:
            seen = self.rivals(steps)["verdict"]
            return {**{k: seen[k] for k in ("kind", "label", "text", "favoured")}, "tests": len(every(steps, "trial")), "single": 0, "luck": 0, "verdicts": {},
                    "ended": "You stopped it." if last(steps, "stopped") else gave_up.data["reason"] if gave_up and gave_up.data["actions"][0]["do"] == "finish" else None}
        ran = last(steps, "done", what="prompt")
        says = f" Its most likely next word is {tpl.show(ran.data['top'][0]['token'])} ({ran.data['top'][0]['prob'] * 100:.1f}%)." if ran and ran.data.get("top") else ""
        out = conclude(self.tests(steps),
                       f"The model does not give the expected answer {tpl.show(inv.setup.answer)} to this prompt.{says}" if wrong and wrong.data["do"] == "stop" else
                       "Nothing was tested, because you said that this kind of test does not answer your question."
                       if gave_up and gave_up.data["by"] == "you" and gave_up.data["actions"][0]["do"] == "not_enough" else None,
                       gave_up is not None and gave_up.data["actions"][0]["do"] == "not_enough", inv.setup)
        out["ended"] = ("You stopped it." if last(steps, "stopped") else
                        gave_up.data["reason"] if gave_up and gave_up.data["actions"][0]["do"] in ("finish", "not_enough") else None)
        return out

    # -- the loop -------------------------------------------------------------------------------
    def _wait(self, inv: Investigation, waiting: dict) -> None:
        self.store.update_investigation(inv.id, status="waiting", waiting=waiting)

    def _next(self, inv: Investigation, steps: Steps) -> External | None:
        if inv.setup is None:
            return self._propose(inv, steps)
        if (c := self._open(steps)) is not None:
            return self._carry(inv, steps, c)
        if inv.setup.fits_question is False:
            return self._save_choice(inv, [], [], "you", "You said that this kind of test does not answer your question.", [{"do": "not_enough"}])
        return self._choose(inv, steps)

    def _answered(self, inv: Investigation, work: External, answer: Any, error: Exception | None) -> None:
        """Claude's answer, or why there is none. An unusable one is asked for once more (ADR-011 decision 6)."""
        try:
            if error is not None:
                raise error
            work.then(answer)
        except (LabelerUnavailable, ApiError):
            raise
        except (cl.Unusable, RuntimeError, ValueError, LookupError, TypeError) as exc:
            asked = last(self.store.list_steps(inv.id), "asked")
            self.store.add_step(inv.id, "unusable", {"asked": asked.n if asked else None, "purpose": asked.data["purpose"] if asked else None,
                                                     "why": str(exc), **({k: answer[k] for k in ("structured", "model", "usage")}
                                                                         if isinstance(answer, dict) and "structured" in answer else {})})

    def _tries(self, steps: Steps, purpose: str, choice: int | None = None) -> int:
        """Unusable answers to this question since the user last continued."""
        after = max((s.n for s in steps if s.kind in ("continued", "choice", "done")), default=0)
        return sum(s.n > after and s.data["purpose"] == purpose for s in every(steps, "unusable"))

    def _ask(self, inv: Investigation, purpose: str, q: cl.Question, then: Callable[[dict], None], **data: Any) -> External:
        self.store.add_step(inv.id, "asked", {"purpose": purpose, "system": q.system, "prompt": q.prompt, **data})
        make = self.make_client

        def call() -> dict:
            return cl.ask_claude(make() if make else None, q)
        return External(call, then)

    # -- setup ----------------------------------------------------------------------------------
    def models_that_fit(self) -> list[tuple[str, LoadConfig]]:
        self.ping()
        out = []
        for t in self.registry.transcoder_sets:
            load = LoadConfig(model_id=t.model_id, transcoder_set_id=t.id, lazy_encoder=True, lazy_decoder=True)
            if self.fits(load).fits:
                out.append((f"{self.registry.model(t.model_id).display_name}, features: {t.id}", load))
        return out

    def _propose(self, inv: Investigation, steps: Steps) -> External | None:
        if self._tries(steps, "setup") >= 2:
            self._wait(inv, {"kind": "setup", "note": "Claude's proposal could not be used. Fill in the setup yourself."})
            return None
        models = self.models_that_fit()
        if not models:
            raise Paused("No model fits on this worker.", "Connect a worker with more free GPU memory, then continue.")

        def then(answer: dict) -> None:
            setup, note = cl.read_setup(answer["structured"], models)
            self.store.add_step(inv.id, "proposal", {"setup": setup, "note": note, "model": answer["model"], "usage": answer["usage"]})
            self._wait(inv, {"kind": "setup", "setup": setup, "note": note})
        return self._ask(inv, "setup", cl.setup_question(inv.question, [m for m, _ in models]), then)

    # -- choosing -------------------------------------------------------------------------------
    def _choose(self, inv: Investigation, steps: Steps) -> External | None:
        if last(steps, "out_of_time"):
            return self._save_choice(inv, [], [], "app", f"The limit of {inv.setup.limits.minutes} minutes of worker time is reached.", [{"do": "finish"}])
        if inv.setup.compare:
            return self._compare(inv, steps)
        done = {a["do"] for c in every(steps, "choice") for a in c.data["actions"]}
        for do, text in (("prompt", "Run the prompt."), ("graph", "Build the attribution graph."), ("circuit", "Look for a circuit."),
                         ("suggest", "Look for tests.")):
            if do not in done:
                if do == "graph" and self._check_answer(inv, steps):
                    return None
                return self._save_choice(inv, [{"id": do.upper(), "text": text, "action": {"do": do}}], [do.upper()], "app",
                                         "Every investigation starts with these steps.")
        tests = self.tests(steps)
        reason = self._must_finish(inv, steps, tests)
        options = [] if reason else self.options(inv, steps, tests)
        if not reason and not any(o["action"]["do"] in ("test", "vary", "across", "suggest", "describe") for o in options):
            reason = "No test is left that fits within the limits."
        if reason:
            return self._save_choice(inv, [], [], "app", reason, [{"do": "finish"}])
        if inv.chooser == "claude":
            return self._ask_choice(inv, steps, tests, options)
        return self._replay(inv, steps, options) if inv.chooser == "replay" else self._rule(inv, steps, tests, options)

    def _save_choice(self, inv: Investigation, options: list[Option], chosen: list[str], by: str, reason: str,
                     actions: list[dict] | None = None, **extra: Any) -> None:
        by_id = {o["id"]: o["action"] for o in options}
        self.store.add_step(inv.id, "choice", {
            "by": by, "options": [{"id": o["id"], "text": o["text"]} for o in options], "chosen": chosen,
            "actions": actions if actions is not None else [by_id[c] for c in chosen], "reason": reason, **extra})

    def _check_answer(self, inv: Investigation, steps: Steps) -> bool:
        """Whether to wait or end here because the model gave another answer than expected."""
        ran = last(steps, "done", what="prompt")
        if ran is None or ran.data["ok"]:
            return False
        decided = last(steps, "decision", kind="wrong_answer")
        if decided is None:
            self._wait(inv, {"kind": "wrong_answer", "step": ran.n, "expected": inv.setup.answer, "top": ran.data["top"],
                             "expected_token_id": ran.data["expected_token_id"]})
            return True
        if decided.data["do"] == "stop":
            self._save_choice(inv, [], [], "you", "The model does not give the expected answer.", [{"do": "finish"}])
            return True
        return False

    def _must_finish(self, inv: Investigation, steps: Steps, tests: list[dict]) -> str | None:
        used, limits = self.used(inv, steps), inv.setup.limits
        for key, what in (("tests", "tests"), ("jobs", "jobs"), ("minutes", "minutes of worker time")):
            if used[key] >= getattr(limits, key):
                return f"The limit of {getattr(limits, key)} {what} is reached."
        if inv.chooser == "claude" and used["questions"] >= limits.questions - LAST_QUESTIONS:
            return f"The limit of {limits.questions} questions to Claude is reached."
        found = [(t["view"].get("verdict") or {}).get("id") for t in tests]
        if len(found) >= DRY_SPELL and not any(v in ("supported", "partial") for v in found[-DRY_SPELL:]):
            return f"The last {DRY_SPELL} tests supported nothing."
        return None

    def _room(self, inv: Investigation, steps: Steps) -> dict:
        used, limits = self.used(inv, steps), inv.setup.limits
        return {"tests": limits.tests - used["tests"], "jobs": limits.jobs - used["jobs"],
                "seconds": 60 * (limits.minutes - used["minutes"]), "prompts": limits.prompts - used["prompts"],
                "questions": limits.questions - used["questions"]}

    @staticmethod
    def _cost(plan: ExperimentPlan) -> tuple[int, int]:
        return len(plan.spec.tests) + len(plan.spec.confirm), plan.spec.checks.estimated_seconds

    @staticmethod
    def _sites(plan: ExperimentPlan) -> set[tuple[int, int]]:
        return {(f.layer, f.feature) for f in plan.spec.features} if len(plan.spec.features) == 1 else set()

    def uses_saved(self, inv: Investigation, plan: ExperimentPlan) -> bool:
        """Whether the test involves a prompt of an experiment outside this investigation."""
        mine = {e.id for e in self.experiments(inv)}
        return any(t.experiment_id not in mine for t in [*plan.spec.tests, *plan.spec.confirm]) or (
            plan.spec.source_experiment_id is not None and plan.spec.source_experiment_id not in mine)

    def open_plans(self, inv: Investigation, steps: Steps, tests: list[dict]) -> list[ExperimentPlan]:
        """Suggested tests that are allowed and fit, best first."""
        room, counts, out = self._room(inv, steps), {}, []
        for t in tests:
            for x in self._sites(t["plan"]):
                counts[x] = counts.get(x, 0) + 1
        for p in self.store.list_plans(inv.experiment_id):
            jobs, seconds = self._cost(p)
            if (p.status == "suggested" and jobs <= room["jobs"] and seconds <= room["seconds"]
                    and not any(counts.get(x, 0) >= PER_FEATURE for x in self._sites(p))
                    and not (inv.chooser == "claude" and not inv.share_saved and self.uses_saved(inv, p))):
                out.append(p)
        return sorted(out, key=lambda p: p.spec.template != "across")  # stable: otherwise the app's own ranking

    def options(self, inv: Investigation, steps: Steps, tests: list[dict]) -> list[Option]:
        """Everything that is possible now. Nothing outside this list can happen (ADR-011 decision 3)."""
        room, out = self._room(inv, steps), []
        plans = self.open_plans(inv, steps, tests)
        out += [{"id": f"RUN{i + 1}", "text": cl.plan_text(p), "action": {"do": "test", "plan_id": p.id, "fingerprint": p.fingerprint}}
                for i, p in enumerate(plans)]
        tried = {(a.get("kind"), a.get("plan_id")) for c in every(steps, "choice") for a in c.data["actions"] if a["do"] in ("vary", "across")}
        waiting = sum(p.status == "suggested" for p in self.store.list_plans(inv.experiment_id))
        own = len(self.experiments(inv)) - 1
        for t in tests:
            p, verdict = t["plan"], (t["view"].get("verdict") or {}).get("id")
            if p.spec.template not in verdicts.REPEATABLE or p.experiment_id != inv.experiment_id:
                continue
            f, full = p.spec.features[0], waiting >= tpl.MAX_OPEN
            name = f"L{f.layer}:{f.feature}"
            if verdict in ("supported", "partial") and not full and p.spec.template != "direct":
                for kind, what in (("amplify", "the same feature raised instead of switched off"),
                                   ("other_words", "the same feature at its other words in this prompt")):
                    if (kind, p.id) not in tried:
                        out.append({"id": f"{'RAISE' if kind == 'amplify' else 'WORDS'}_{t['id']}",
                                    "text": f"Prepare a test of {what} ({name}, follows {t['id']}). Runs nothing yet.",
                                    "action": {"do": "vary", "kind": kind, "plan_id": p.id}})
            if (verdict == "supported" and (None, p.id) not in tried and not full and self._can_repeat(inv, steps, room)):
                out.append({"id": f"PROMPTS_{t['id']}", "action": {"do": "across", "plan_id": p.id}, "text": (
                    f"Prepare a check of {t['id']} ({name}) on several other prompts of the same kind. Only this can show that a result is "
                    "repeated. " + ("It tests whether the answer needs the feature there too, not whether it acts directly. " if p.spec.template == "direct" else "")
                    + ("Uses the prompts the user already approved." if own or inv.setup.other_prompts else
                                    f"Give {verdicts.MIN_PROMPTS} to {min(tpl.MAX_PROMPTS, room['prompts'])} prompts; the user approves them."))})
        more = last(steps, "done", what="suggest")
        if waiting == 0 and more is not None and more.data["new"] > 0:
            out.append({"id": "MORE", "text": "Look for more tests in the same graph. Runs nothing on the model.", "action": {"do": "suggest"}})
        if inv.chooser == "claude":
            out += self._claude_only(inv, steps, tests, plans, room)
        out.append({"id": "FINISH", "text": "Finish: no listed test could change the conclusion.", "action": {"do": "finish"}})
        return out

    def _claude_only(self, inv: Investigation, steps: Steps, tests: list[dict], plans: list[ExperimentPlan], room: dict) -> list[Option]:
        out: list[Option] = []
        described = {(a["layer"], a["feature"]) for c in every(steps, "choice") for a in c.data["actions"] if a["do"] == "describe"}
        if self.features is not None and len(described) < MAX_DESCRIBE and room["questions"] > LAST_QUESTIONS + 3:
            # First the features a test already spoke for: without a description, nobody knows what such a result means.
            spoke = [t["plan"] for t in tests if (t["view"].get("verdict") or {}).get("id") in ("supported", "partial")]
            seen = dict.fromkeys((f.layer, f.feature) for p in [*spoke, *plans] for f in p.spec.features if len(p.spec.features) <= 2)
            for layer, feature in seen:
                if (layer, feature) not in described and self.features.can_describe(inv.setup.load.transcoder_set_id, layer, feature):
                    out.append({"id": f"DESCRIBE_{layer}_{feature}", "action": {"do": "describe", "layer": layer, "feature": feature},
                                "text": f"Get a description of L{layer}:{feature} from public texts, and test it (about 1 minute, 2 questions)."})
                if len(out) >= 5:
                    break
        if not inv.setup.unattended:  # nobody is there to answer
            out.append({"id": "ASK", "text": "Ask the user one question.", "action": {"do": "ask"}})
        out.append({"id": "NOT_ENOUGH", "action": {"do": "not_enough"},
                    "text": "Finish: these kinds of test cannot answer the question."})
        return out

    def _can_repeat(self, inv: Investigation, steps: Steps, room: dict) -> bool:
        """Whether the limits and the user still allow a check on other prompts."""
        return (last(steps, "decision", kind="prompts", skip=True) is None and room["jobs"] >= ACROSS_ROOM and room["tests"] >= 1
                and (len(self.experiments(inv)) - 1 >= verdicts.MIN_PROMPTS or room["prompts"] >= verdicts.MIN_PROMPTS))

    def _pick_tests(self, inv: Investigation, steps: Steps, options: list[Option], wanted: list[str]) -> list[str]:
        """As many of the wanted tests as fit together in one round. The round leaves the last test of the limit free if one of its
        tests could call for a check on other prompts. If none does, the next round may use it."""
        room, picked = self._room(inv, steps), []
        by_id = {o["id"]: o["action"] for o in options}
        plans = {x: self.store.get_plan(by_id[x]["plan_id"]) for x in wanted}
        most = min(ROUND, room["tests"])
        if most == room["tests"] and self._can_repeat(inv, steps, room) and any(
                plans[x].spec.template in verdicts.REPEATABLE and plans[x].experiment_id == inv.experiment_id for x in wanted[:most - 1]):
            most -= 1
        jobs = seconds = 0
        for x in wanted:
            j, s = self._cost(plans[x])
            if len(picked) < most and jobs + j <= room["jobs"] and seconds + s <= room["seconds"]:
                picked.append(x)
                jobs, seconds = jobs + j, seconds + s
        return picked

    def _rule(self, inv: Investigation, steps: Steps, tests: list[dict], options: list[Option]) -> None:
        """Always the highest-ranked test. A supported one is checked on other prompts, and then it stops."""
        done = conclude(tests)["kind"]
        skipped = last(steps, "decision", kind="prompts", skip=True) is not None
        of = {do: [o["id"] for o in options if o["action"]["do"] == do] for do in ("test", "across", "suggest", "finish")}
        across = [o["id"] for o in options if o["action"]["do"] == "test"
                  and self.store.get_plan(o["action"]["plan_id"]).spec.template == "across"]
        if done == "repeated":
            chosen, why = of["finish"], "A result was repeated on several prompts."
        elif done == "found" and skipped:
            chosen, why = of["finish"], "A result was found, and you skipped the check on other prompts."
        elif across:
            chosen, why = across[:1], "This check can show that the result is repeated."
        elif of["across"]:
            chosen, why = of["across"][:1], "A test was supported. The next step is to see whether it holds on other prompts."
        elif of["test"]:
            chosen, why = self._pick_tests(inv, steps, options, of["test"]), "The app ranks these highest."
        elif of["suggest"]:
            chosen, why = of["suggest"], "All suggested tests are done."
        else:
            chosen, why = of["finish"], "No test is left."
        self._save_choice(inv, options, chosen, "rule", why)

    def _replay(self, inv: Investigation, steps: Steps, options: list[Option]) -> None:
        """The next choice of the investigation that is repeated. What Claude asked or described is left out."""
        theirs = self.store.list_steps(inv.replay_of)
        old = [c for c in every(theirs, "choice") if c.data["by"] != "app"
               and c.data["actions"][0]["do"] in ("test", "vary", "across", "suggest")]
        i = len(every(steps, "choice", by="replay"))
        if i >= len(old):
            return self._save_choice(inv, options, ["FINISH"], "app", "Every saved choice that was possible here was repeated.", [{"do": "finish"}])
        c, chosen, missing = old[i], [], 0
        here = [(o["action"]["do"], o["action"].get("kind"), self.store.get_plan(o["action"]["plan_id"]), o["id"])
                for o in options if o["action"].get("plan_id")]
        decided = last(theirs, "decision", choice=c.n)
        for a in c.data["actions"]:
            if a["do"] == "suggest":
                x = next((o["id"] for o in options if o["action"]["do"] == "suggest"), None)
            else:
                if a["do"] == "test" and (decided is None or a["plan_id"] not in decided.data.get("approve", {})):
                    continue  # it was not run
                try:
                    plan = self.store.get_plan(a["plan_id"])
                    x = next((i for do, kind, p, i in here if (do, kind) == (a["do"], a.get("kind")) and same_elsewhere(p, plan)), None)
                except NotFoundError:
                    x = None
            chosen += [x] if x else []
            missing += x is None
        prompts = (decided.data.get("prompts") or []) if decided is not None and decided.data["kind"] == "prompts" else None
        why = f"Repeats step {c.n}." + (f" {missing} of its choices were not possible here." if missing else "")
        self._save_choice(inv, options, chosen, "replay", why, None if chosen else [{"do": "skip"}], prompts=prompts)

    def _ask_choice(self, inv: Investigation, steps: Steps, tests: list[dict], options: list[Option]) -> External:
        if self._tries(steps, "choice") >= 2:
            raise Paused("Claude's choice could not be used twice in a row.", "Continue to ask again, or stop.")
        q = cl.choice_question(self.facts(inv, steps, tests), options, last(steps, "unusable") if self._tries(steps, "choice") else None)

        def then(answer: dict) -> None:
            c = cl.read_choice(answer["structured"], options)
            chosen = c.pop("choices")
            if chosen[0].startswith("RUN"):
                chosen = self._pick_tests(inv, steps, options, chosen)
            action = next(o["action"] for o in options if o["id"] == chosen[0])
            if action["do"] == "ask" and not c["text"].strip():
                raise cl.Unusable("ASK needs a question in 'text'")
            self._save_choice(inv, options, chosen, "claude", c.pop("reason"), None, **c, model=answer["model"], usage=answer["usage"])
        return self._ask(inv, "choice", q, then)

    def facts(self, inv: Investigation, steps: Steps, tests: list[dict]) -> cl.Facts:
        """What Claude may know: this investigation only."""
        ran, graph = last(steps, "done", what="prompt"), last(steps, "done", what="graph")
        circuit = last(steps, "done", what="circuit")
        got = self._load(graph.data.get("job_id")) if graph else None
        circ = self._load(circuit.data.get("job_id")) if circuit else None
        label = None if inv.setup is None else (self.plans.file_facts([e.id for e in self.experiments(inv)]) if inv.from_file else
                                                self.plans.facts(inv.setup.load.transcoder_set_id))
        used = self.used(inv, steps)
        left = {k: round(v - used[k], 1) for k, v in inv.setup.limits.model_dump().items()}
        talk = [(c.data.get("text"), d.data.get("answer")) for d in every(steps, "decision", kind="question")
                for c in steps if c.n == d.data["choice"]]
        return cl.Facts(question=inv.question, setup=inv.setup, top=ran.data["top"] if ran else [], graph=got, circuit=circ, label=label,
                        tests=tests, talk=talk, left=left,
                        history=[" Outcome: ".join([c.data["reason"], *(d.data["text"] for d in every(steps, "done", choice=c.n)
                                                                    if d.data.get("what") in ("vary", "across", "describe"))])
                                 for c in every(steps, "choice", by="claude")],
                        hidden=0 if inv.share_saved else sum(p.status == "suggested" and self.uses_saved(inv, p)
                                                             for p in self.store.list_plans(inv.experiment_id)))

    def _load(self, job_id: str | None) -> dict | None:
        try:
            return self.load_result(job_id) if job_id else None
        except ApiError:
            return None

    # -- carrying a choice out --------------------------------------------------------------------
    def _carry(self, inv: Investigation, steps: Steps, c: InvestigationStep) -> External | None:
        do = c.data["actions"][0]["do"]
        done = lambda **data: self.store.add_step(inv.id, "done", {"choice": c.n, "what": do, **data})  # noqa: E731
        if do == "prompt":
            return self._do_prompt(inv, steps, c, done)
        if do in ("finish", "not_enough"):
            return self._do_finish(inv, steps, c)
        if do == "skip":
            done(text="Nothing to do.")
        elif do == "graph":
            e, ran = self.plans.experiment(inv.experiment_id), last(steps, "done", what="prompt")
            decided = last(steps, "decision", kind="wrong_answer")
            top, wanted = ran.data["top"][0]["token_id"], ran.data["expected_token_id"]
            ids = [top, wanted] if decided and decided.data["do"] == "expected" and wanted not in (None, top) else None
            job = self._job(inv, steps, c, e, AttributeParams(prompt=e.prompt, target_token_ids=ids))
            if job:
                self.load_result(job.job_id)
                done(job_id=job.job_id, target_token_id=ids[1] if ids else top, text="The graph is built.")
        elif do in ("circuit", "suggest"):
            e, graph = self.plans.experiment(inv.experiment_id), last(steps, "done", what="graph").data
            kind = CircuitParams if do == "circuit" else SuggestParams
            job = self._job(inv, steps, c, e, kind(prompt=e.prompt, graph_job_id=graph["job_id"], target_token_id=graph["target_token_id"]),
                            optional=True)
            if job and job.status is not JobStatus.succeeded:
                done(job_id=job.job_id, new=0, text=job.error.message if job.error else "It found nothing.")
            elif job and do == "circuit":
                done(job_id=job.job_id, text=f"A circuit of {len(self.load_result(job.job_id)['features'])} features.")
            elif job:
                notes = self.plans.save(e, job.job_id)
                new = sum(p.status == "suggested" for p in self.store.list_plans(e.id))
                done(job_id=job.job_id, new=new, text=f"{new} tests suggested. {' '.join(notes)}".strip())
        elif do == "words":
            e, graph = self.plans.experiment(inv.experiment_id), last(steps, "done", what="graph").data
            job = self._job(inv, steps, c, e, WordsParams(prompt=e.prompt, graph_job_id=graph["job_id"], target_token_id=graph["target_token_id"]))
            if job:
                self.load_result(job.job_id)
                done(job_id=job.job_id, text="Each word was tested.")
        elif do == "explain":
            return self._do_explain(inv, steps, c, done)
        elif do in ("trials", "reserve"):
            self._do_trials(inv, steps, c, done)
        elif do == "elsewhere":
            self._do_elsewhere(inv, steps, c, done)
        elif do == "test":
            self._do_tests(inv, steps, c, done)
        elif do == "vary":
            a = c.data["actions"][0]
            try:
                notes = self.plans.variants(self.plans.plan(a["plan_id"]), a["kind"])
                done(text=" ".join(["Prepared.", *notes]))
            except ApiError as exc:  # not possible for this feature, or prepared just before a restart
                done(text=exc.error.message)
        elif do == "across":
            self._do_across(inv, steps, c, done)
        elif do == "describe":
            return self._do_describe(inv, steps, c, done)
        elif do == "ask":
            if last(steps, "decision", choice=c.n) is None:
                self._wait(inv, {"kind": "question", "step": c.n, "text": c.data["text"]})
            else:
                done(text="You answered.")
        return None

    def _job(self, inv: Investigation, steps: Steps, c: InvestigationStep, e: Experiment, params: Any, slot: str = "",
             optional: bool = False) -> JobInfo | None:
        """The finished job of this choice, started if it was not yet. None while it is busy.

        The job is announced first, with the jobs that exist by then. After a crash a job that is not among those is ours."""
        started = every(steps, "started", choice=c.n, slot=slot)
        announced = last(steps, "starting", choice=c.n, slot=slot)
        if announced is not None and (not started or started[-1].n < announced.n):
            known = set(announced.data["known"])
            ours = next((j for j in self.store.list_jobs(e.id) if j.job_type.value == params.kind and j.job_id not in known), None)
            job = ours or self.submit(e, params)
            self.store.add_step(inv.id, "started", {"choice": c.n, "what": params.kind, "slot": slot, "job_id": job.job_id})
            return None
        if not started:
            self._announce(inv, c, e, slot)
            return None
        self.ping()
        job = self.refresh(self.store.get_job(started[-1].data["job_id"]))
        if job.status is JobStatus.succeeded:
            return job
        if job.status in BUSY:
            self._check_time(inv, steps)
            return None
        code = job.error.code if job.error else None
        key = f"{c.n}:{slot}"
        if optional and code not in (ErrorCode.worker_lost_job, None):
            return job  # the graph offers nothing: a result, not a failure
        if self._may_retry(steps, key, code is ErrorCode.worker_lost_job):
            self.store.add_step(inv.id, "retry", {"key": key, "why": job.error.message if job.error else job.status.value})
            self._announce(inv, c, e, slot)
            return None
        raise Paused(job.error.message if job.error else "A job was stopped by hand.",
                     (job.error.hint if job.error else None) or "Continue to run it again, or stop the investigation.", key)

    def _announce(self, inv: Investigation, c: InvestigationStep, e: Experiment, slot: str) -> None:
        self.store.add_step(inv.id, "starting", {"choice": c.n, "slot": slot, "known": [j.job_id for j in self.store.list_jobs(e.id)]})

    @staticmethod
    def _may_retry(steps: Steps, key: str, by_itself: bool) -> bool:
        """Once by itself after a worker restart, and once each time the user continues."""
        asked = last(steps, "continued", key=key)
        since = asked.n if asked else 0
        return (by_itself or asked is not None) and not any(s.n > since for s in every(steps, "retry", key=key))

    def _check_time(self, inv: Investigation, steps: Steps) -> None:
        if self.used(inv, steps)["minutes"] >= inv.setup.limits.minutes:
            raise OutOfTime

    def _experiment(self, inv: Investigation, prompt: str) -> Experiment:
        return next((e for e in self.experiments(inv) if e.prompt == prompt), None) or self.store.create_experiment(
            ExperimentCreate(title=f"Agent: {(inv.question if prompt == inv.setup.prompt else prompt)[:80]}", prompt=prompt, load=inv.setup.load,
                             project_id=inv.project_id), inv.id)

    def _do_prompt(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> None:
        e = self._experiment(inv, inv.setup.prompt)
        if inv.experiment_id != e.id:
            self.store.update_investigation(inv.id, experiment_id=e.id)
        job = self._job(inv, steps, c, e, GenerateParams(prompt=e.prompt, generation=GenerationSettings(max_new_tokens=8, temperature=0)))
        if job is None:
            return
        r = self.load_result(job.job_id)
        top = r["next_token_top_k"]
        want = inv.setup.answer
        # A long answer is several tokens; the graph explains the first one.
        fits = lambda t: bool(t.strip()) and (t == want or want.strip().startswith(t.strip()))  # noqa: E731
        expected = next((t["token_id"] for t in top if t["token"] == want), None) or next((t["token_id"] for t in top if fits(t["token"])), None)
        done(job_id=job.job_id, ok=fits(top[0]["token"]), top=top[:5], expected_token_id=expected, output=r["output_text"],
             text=f"The model's most likely next word is {tpl.show(top[0]['token'])}.")

    def _do_tests(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> None:
        decided = last(steps, "decision", choice=c.n)
        if decided is None and inv.setup.unattended:  # the version that was chosen, so a plan changed since then does not run
            self.store.add_step(inv.id, "decision", {"choice": c.n, "kind": "round", "auto": True,
                                                     "approve": {a["plan_id"]: a["fingerprint"] for a in c.data["actions"]}})
            return None
        if decided is None:
            return self._wait(inv, {"kind": "round", "step": c.n, "plan_ids": [a["plan_id"] for a in c.data["actions"]]})
        for a in c.data["actions"]:
            plan_id, approved = a["plan_id"], decided.data["approve"]
            if last(steps, "result", "skipped", choice=c.n, plan_id=plan_id):
                continue
            try:
                plan = self.store.get_plan(plan_id)
            except NotFoundError:
                self.store.add_step(inv.id, "skipped", {"choice": c.n, "plan_id": plan_id, "why": "It was replaced by new suggestions."})
                return None
            if plan_id not in approved:
                if plan.status == "suggested":
                    self.plans.move(plan, "suggested", "dismissed", "It was already decided on.")
                self.store.add_step(inv.id, "skipped", {"choice": c.n, "plan_id": plan_id, "why": "You left it out."})
                return None
            return self._run_test(inv, steps, c, plan, approved[plan_id])
        done(text="The round is finished.")

    def _run_test(self, inv: Investigation, steps: Steps, c: InvestigationStep, plan: ExperimentPlan, fingerprint: str) -> None:
        """Tests of a round run one after another, each locked before its first job starts."""
        self.ping()
        skip = lambda why: self.store.add_step(inv.id, "skipped", {"choice": c.n, "plan_id": plan.id, "why": why})  # noqa: E731
        if plan.status == "suggested":
            (jobs, seconds), room = self._cost(plan), self._room(inv, steps)
            if room["tests"] < 1 or jobs > room["jobs"] or seconds > room["seconds"]:
                skip("It no longer fits within the limits.")
                return
            if plan.fingerprint != fingerprint:
                skip("It was changed after you approved it.")
                return
            plan = self.plans.approve(plan, fingerprint)
        if last(steps, "started", what="test", plan_id=plan.id) is None:
            if plan.status != "approved":
                skip("It was decided on elsewhere.")
                return
            self.store.add_step(inv.id, "started", {"choice": c.n, "what": "test", "plan_id": plan.id})
            return
        view = self.plans.view(plan)
        if view["state"] in ("queued", "running"):
            return self._check_time(inv, steps)
        if view["state"] == "failed":
            jobs = [j for x in [*view["job_ids"], *view["confirm_job_ids"]] if x and (j := self.plans._job(x)) is not None]
            codes = {j.error.code for j in jobs if j.status is JobStatus.failed and j.error}
            stopped = any(j.status is JobStatus.cancelled for j in jobs)
            lost = ErrorCode.worker_lost_job in codes or (not codes and not stopped)
            if lost or codes & {ErrorCode.out_of_memory, ErrorCode.does_not_fit}:
                if self._may_retry(steps, plan.id, lost):
                    self.store.add_step(inv.id, "retry", {"key": plan.id, "why": view["message"]})
                    again = self.plans.plan(plan.id)
                    if self.plans.view(again)["state"] == "failed":  # not when a result only could not be read for a moment
                        self.plans.approve(again, plan.fingerprint)
                    return
                hint = next((j.error.hint for j in jobs if j.error and j.error.hint), None)
                raise Paused(view["message"] or "A test did not finish.", hint or "Continue to run it again.", plan.id)
        self.store.add_step(inv.id, "result", {"choice": c.n, "plan_id": plan.id, "verdict": (view["verdict"] or {}).get("id"),
                                               "message": view["message"]})

    def _do_across(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> None:
        decided = last(steps, "decision", kind="prompts")
        if decided is None and inv.setup.other_prompts:
            self.store.add_step(inv.id, "decision", {"choice": c.n, "kind": "prompts", "auto": True, "prompts": inv.setup.other_prompts, "skip": False})
            return None
        if decided is None:
            room = self._room(inv, steps)["prompts"]
            return self._wait(inv, {"kind": "prompts", "step": c.n, "prompts": self.clean_prompts(inv.setup, c.data.get("prompts") or [])[:room],
                                    "min": verdicts.MIN_PROMPTS, "max": min(tpl.MAX_PROMPTS, room)})
        if decided.data.get("skip"):
            return done(text="You skipped the check on other prompts.")
        prompts, experiments = decided.data["prompts"], []
        for i, prompt in enumerate(prompts):
            e = self._experiment(inv, prompt)
            if last(steps, "graph_ready", prompt=prompt) is None:
                job = self._job(inv, steps, c, e, AttributeParams(prompt=prompt), slot=f"p{i}")
                if job:
                    self.load_result(job.job_id)
                    self.store.add_step(inv.id, "graph_ready", {"choice": c.n, "prompt": prompt, "job_id": job.job_id})
                return None
            experiments.append(e.id)
        try:
            self.plans.across(self.plans.plan(c.data["actions"][0]["plan_id"]), experiments)
            done(text=f"A check on {len(experiments)} prompts is prepared.")
        except ApiError as exc:
            if exc.error.code is ErrorCode.worker_unavailable:
                raise
            done(text=exc.error.message)

    @staticmethod
    def clean_prompts(setup: InvestigationSetup, prompts: list[str]) -> list[str]:
        """Different ones, without empty ones and the main prompt. A space at the end would change the next word."""
        return [p for p in dict.fromkeys(str(p).rstrip()[:2000] for p in prompts) if p.strip() and p != setup.prompt]

    def _do_describe(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> External | None:
        a = c.data["actions"][0]
        at = (inv.setup.load.transcoder_set_id, a["layer"], a["feature"])
        name = f"L{a['layer']}:{a['feature']}"
        if self._tries(steps, "describe") >= 2:
            return done(text=f"{name} could not be described.")
        started = last(steps, "started", what="collect", choice=c.n)
        if last(steps, "collected", choice=c.n) is None:
            if started is None:
                job_id = self.features.collect(*at)  # None when that was already done
                if job_id is None:
                    self.store.add_step(inv.id, "collected", {"choice": c.n, "seconds": 0})
                else:
                    self.store.add_step(inv.id, "started", {"choice": c.n, "what": "collect", "job_id": job_id})
                return None
            state = self.features.collected(*at, started.data["job_id"])
            if state["status"] in ("queued", "running"):
                return self._check_time(inv, steps)
            if state["status"] != "ready":
                return done(text=f"{name} could not be described: {(state.get('error') or {}).get('message', 'its texts were not collected')}")
            took = (datetime.now(timezone.utc) - started.created_at).total_seconds()
            self.store.add_step(inv.id, "collected", {"choice": c.n, "seconds": round(took, 1)})
            return None
        written = last(steps, "described", choice=c.n)
        self.store.add_step(inv.id, "asked", {"purpose": "describe", "system": "", "prompt": (
            f"The public example texts of {name}, to {'test its description' if written else 'describe it'}. Nothing of this investigation is sent.")})
        if written is None:
            return External(lambda: self.features.describe(*at),
                            lambda r: self.store.add_step(inv.id, "described", {"choice": c.n, "label": r["label"], "label_id": r["id"]}) and None)
        return External(lambda: self.features.test(*at, written.data["label_id"]),
                        lambda r: done(text=f"{name}: {written.data['label']} (test: {str(r['status']).replace('_', ' ')})"))

    # -- competing explanations (ADR-019) ----------------------------------------------------------
    def _compare(self, inv: Investigation, steps: Steps) -> None:
        """The fixed order of such an investigation. All tests that separate the explanations are run: stopping at the first good result would favour luck."""
        did = {a["do"] for c in every(steps, "choice") for a in c.data["actions"]}
        go = lambda do, text, why: self._save_choice(inv, [{"id": do.upper(), "text": text, "action": {"do": do}}], [do.upper()], "app", why)  # noqa: E731
        stop = lambda why: self._save_choice(inv, [], [], "app", why, [{"do": "finish"}])  # noqa: E731
        for do, text in (("prompt", "Run the prompt."), ("graph", "Build the attribution graph."), ("circuit", "Look for a circuit."), ("words", "Test each word."),
                         ("explain", "Choose the explanations.")):
            if do not in did:
                if do == "graph" and self._check_answer(inv, steps):
                    return None
                return go(do, text, "Every comparison starts with these steps.")
        if last(steps, "locked") is None:
            return stop(last(steps, "done", what="explain").data["text"])
        if "trials" not in did:
            return go("trials", "Run the tests that tell the explanations apart.", "Each explanation said what it expects before any of them ran.")
        limit = self._must_finish(inv, steps, [])
        verdict = self.rivals(steps)["verdict"]
        torn = [t["id"] for t in last(steps, "locked").data["reserve"] if t["of"] in rivals.needs_reserve(verdict)]
        if torn and "reserve" not in did and not limit:
            return go("reserve", "Run the test kept for this case.", "The results of one explanation contradict each other.")
        if verdict["kind"] == "favoured_here" and "elsewhere" not in did and not limit:
            return go("elsewhere", "Test it on other prompts.", "One explanation is left. The next step is to see whether it holds on other prompts.")
        return stop(limit or "All tests that could tell the explanations apart are done.")

    def _choices(self, inv: Investigation, steps: Steps) -> tuple[dict, dict, list[dict]]:
        found = last(steps, "done", what="circuit").data
        words = self.load_result(last(steps, "done", what="words").data["job_id"])
        circuit = self._load(found.get("job_id")) or {"features": [], "pathways": []}
        return words, circuit, rivals.candidates(words, circuit, inv.setup.other_prompts, inv.setup.prompt)

    def _do_explain(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> External | None:
        words, _, offered = self._choices(inv, steps)
        if len(words["words"]) != len(rivals.split(inv.setup.prompt)):
            return done(text="The model splits this prompt into other words than its spaces do, so words cannot be replaced one by one.")
        decided = last(steps, "decision", choice=c.n)
        if decided is None:
            given = [e.model_dump(mode="json") for e in inv.setup.explanations]
            if not given and inv.setup.unattended:
                given = [x["explanation"] for x in offered if x["proposed"]]
            if given:
                self.store.add_step(inv.id, "decision", {"choice": c.n, "kind": "explanations", "auto": True, "explanations": given})
                return None
            if inv.chooser == "claude" and last(steps, "advice", choice=c.n) is None and self._tries(steps, "explain") < 2:
                def then(answer: dict) -> None:
                    ids, reason = cl.read_explanations(answer["structured"], [x["explanation"]["id"] for x in offered])
                    self.store.add_step(inv.id, "advice", {"choice": c.n, "ids": ids, "reason": reason, "model": answer["model"], "usage": answer["usage"]})
                return self._ask(inv, "explain", cl.explanations_question(inv.question, inv.setup.prompt, inv.setup.answer, [x["explanation"] for x in offered]), then)
            advice = last(steps, "advice", choice=c.n)
            if advice is not None:
                offered = [{**x, "proposed": x["explanation"]["id"] in advice.data["ids"]} for x in offered]
            return self._wait(inv, {"kind": "explanations", "step": c.n, "candidates": offered, "max": rivals.MOST, "note": advice.data["reason"] if advice else None})
        chosen = self.numbered(decided.data["explanations"], words)
        if (why := self.not_rivals(chosen, words)) is not None:
            return done(text=why)
        token = last(steps, "done", what="graph").data["target_token_id"]
        tests, reserve = rivals.trials(chosen, words, inv.setup.prompt, inv.setup.other_prompts, token)
        self.store.add_step(inv.id, "locked", {"choice": c.n, "explanations": [e.model_dump(mode="json") for e in chosen], "tests": tests, "reserve": reserve})
        return done(text=f"{len(chosen)} explanations and {len(tests)} tests are locked, with what each explanation expects.")

    def last_job(self, inv: Investigation, what: str) -> str:
        return last(self.store.list_steps(inv.id), "done", what=what).data["job_id"]

    @staticmethod
    def numbered(explanations: list[dict], words: dict) -> list[Explanation]:
        out = []
        for i, e in enumerate(explanations):
            e = Explanation.model_validate({**e, "id": f"E{i + 1}"})
            out.append(e.model_copy(update={"text": rivals.text_of(e, words)}))
        return out

    @staticmethod
    def not_rivals(chosen: list[Explanation], words: dict) -> str | None:
        """Why these explanations cannot be compared, if so."""
        if not 2 <= len(chosen) <= rivals.MOST:
            return f"Choose 2 or {rivals.MOST} explanations."
        if any(i >= len(words["words"]) for e in chosen for i in e.words) or any(rivals.word_at(words, f.position) is None for e in chosen for f in e.features):
            return "An explanation names a word that this prompt does not have."
        if same := rivals.agree(chosen, words):
            text = {e.id: e.text for e in chosen}
            return "No test can tell these apart, because both can be true: " + "; ".join(f"{text[a]} / {text[b]}" for a, b in same) + "."
        return None

    def _do_trials(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> None:
        locked, e = last(steps, "locked").data, self.plans.experiment(inv.experiment_id)
        todo = locked["tests"]
        if c.data["actions"][0]["do"] == "reserve":
            torn = rivals.needs_reserve(self.rivals(steps)["verdict"])
            todo = [t for t in locked["reserve"] if t["of"] in torn]
        for t in todo:
            if last(steps, "trial", id=t["id"]) is not None:
                continue
            if last(steps, "starting", slot=f"{t['id']}.0") is None and self._must_finish(inv, steps, []):
                return done(text="A limit was reached before all tests ran.")
            results, jobs = [], []
            for i, params in enumerate(t["jobs"]):
                job = self._job(inv, steps, c, e, _params.validate_python(params), slot=f"{t['id']}.{i}", optional=True)
                if job is None:
                    return None
                jobs.append(job.job_id)
                if job.status is not JobStatus.succeeded:
                    said = {"answer": None, "measured": f"It could not be run: {job.error.message if job.error else 'it was stopped'}"}
                    break
                results.append(self.load_result(job.job_id))
            else:
                said = rivals.read(t, results)
            self.store.add_step(inv.id, "trial", {"choice": c.n, "id": t["id"], **said, "job_ids": jobs})
            return None
        done(text="These tests are finished.")

    def _do_elsewhere(self, inv: Investigation, steps: Steps, c: InvestigationStep, done: Callable) -> None:
        decided = last(steps, "decision", kind="prompts")
        if decided is None:
            if inv.setup.other_prompts:
                self.store.add_step(inv.id, "decision", {"choice": c.n, "kind": "prompts", "auto": True, "prompts": inv.setup.other_prompts, "skip": False})
                return None
            return self._wait(inv, {"kind": "prompts", "step": c.n, "prompts": [], "min": rivals.OTHERS, "max": tpl.MAX_PROMPTS})
        if decided.data.get("skip"):
            return done(text="You skipped the check on other prompts.")
        locked = last(steps, "locked").data
        best = self.rivals(steps)["verdict"]["favoured"]
        x = next(Explanation.model_validate(e) for e in locked["explanations"] if e["id"] == best)
        words = self.load_result(last(steps, "done", what="words").data["job_id"])
        params = rivals.elsewhere(x, inv.setup.prompt, decided.data["prompts"], words)
        if params is None:
            return done(text=f"It could not be tested on other prompts: this needs {rivals.OTHERS} prompts of the same form, with as many words and another word at that place.")
        job = self._job(inv, steps, c, self.plans.experiment(inv.experiment_id), _params.validate_python(params), optional=True)
        if job is None:
            return None
        if job.status is not JobStatus.succeeded:
            return done(text=f"The check on other prompts could not be run: {job.error.message if job.error else 'it was stopped'}")
        self.store.add_step(inv.id, "elsewhere", {"choice": c.n, "id": best, "rows": rivals.read_elsewhere(x, self.load_result(job.job_id)), "job_id": job.job_id})
        return done(text="It was tested on other prompts.")

    def rivals(self, steps: Steps) -> dict | None:
        """The explanations, the tests with their answers, and what follows. Read again from the raw results each time, not from what was noted then."""
        locked = last(steps, "locked")
        if locked is None:
            return None
        chosen = [Explanation.model_validate(e) for e in locked.data["explanations"]]
        tests, answers = [], {}
        for t in [*locked.data["tests"], *locked.data["reserve"]]:
            ran = last(steps, "trial", id=t["id"])
            if ran is not None:
                raw = [self._load(j) for j in ran.data["job_ids"]]
                answers[t["id"]] = rivals.read(t, raw) if len(raw) == len(t["jobs"]) and all(raw) else {k: ran.data[k] for k in ("answer", "measured")}
            if ran is not None or t["id"][0] == "X":
                tests.append({**{k: t[k] for k in ("id", "kind", "of", "text", "expects")}, "prompts": t.get("prompts") or [], "result": answers.get(t["id"]),
                              "as_noted": ran is None or answers[t["id"]]["answer"] == ran.data["answer"], "job_ids": ran.data["job_ids"] if ran else []})
        again = last(steps, "elsewhere")
        rows = None
        if again is not None:
            raw = self._load(again.data["job_id"])
            rows = rivals.read_elsewhere(next(e for e in chosen if e.id == again.data["id"]), raw) if raw else again.data["rows"]
        verdict = rivals.judge(chosen, locked.data["tests"], answers, {again.data["id"]: rows} if rows else None, locked.data["reserve"])
        return {"explanations": [e.model_dump(mode="json") for e in chosen], "tests": tests, "verdict": verdict, "elsewhere": rows}

    # -- the end ----------------------------------------------------------------------------------
    def _do_finish(self, inv: Investigation, steps: Steps, c: InvestigationStep) -> External | None:
        tests = self.tests(steps)
        if inv.chooser == "claude" and any(t["view"].get("verdict") for t in tests) and last(steps, "text", "no_text") is None:
            tries = self._tries(steps, "text")
            if tries >= 2 or self._room(inv, steps)["questions"] < 1:
                why = last(steps, "unusable", purpose="text")
                self.store.add_step(inv.id, "no_text", {"why": why.data["why"] if why else "The limit of questions to Claude was reached."})
                return None
            facts = self.facts(inv, steps, tests)

            def then(answer: dict) -> None:
                text = cl.read_text(answer["structured"], facts)
                self.store.add_step(inv.id, "text", {**text, "model": answer["model"], "usage": answer["usage"]})
            return self._ask(inv, "text", cl.text_question(facts, self._conclusion(inv, steps),
                                                           last(steps, "unusable", purpose="text") if tries else None), then)
        if last(steps, "finished") is None:
            self.store.add_step(inv.id, "finished", {})
        self.store.update_investigation(inv.id, status="finished", waiting=None, conclusion=self._conclusion(inv, steps),
                                        finished_at=datetime.now(timezone.utc))
        return None
