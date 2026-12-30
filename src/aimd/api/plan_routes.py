"""Suggested and approved experiments (ADR-009): saving, approving, running and reading them back.

Suggesting reads a saved graph and changes nothing. A test runs only when the user approves that one plan,
naming the version that was on screen; its specification is then locked. There is no "approve all".
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Callable, Iterator, Literal

from fastapi import FastAPI, Query, Response
from pydantic import BaseModel, Field

from aimd.api import plans as tpl
from aimd.api import verdicts
from aimd.api.errors import ApiError, not_found
from aimd.api.experiment_routes import file_labels
from aimd.api.intervention_routes import reserve_key
from aimd.api.plans import FeatureFacts
from aimd.api.report import build_plan_report, render_html, render_markdown
from aimd.contracts import (
    ActiveFeature,
    CircuitResult,
    ErrorCode,
    Experiment,
    ExperimentPlan,
    FeatureRef,
    FeatureSite,
    InterveneParams,
    JobInfo,
    JobStatus,
    JobType,
    PlanSpec,
    SuggestParams,
    SuggestResult,
    TokenProb,
)
from aimd.dictionary.store import DictionaryStore
from aimd.ports import ExperimentStore, NotFoundError, PlanConflict

log = logging.getLogger("aimd.api.plans")

PAGE = 200
MAX_SOURCES = 20  # prompts looked at to find whose circuit to put in
MAX_LISTED = 50  # prompts offered for a check on several prompts
WAITING = (JobStatus.queued, JobStatus.running)
HELD = "held"  # in place of a second run's job id: do not start it, its investigation was stopped (ADR-011)


def _bad(message: str, hint: str | None = None, status: int = 400) -> ApiError:
    return ApiError(status, ErrorCode.invalid_request, message, hint)


class SaveSuggestions(BaseModel):
    suggest_job_id: str


class Approve(BaseModel):
    fingerprint: str = Field(description="Of the version that was read; a changed plan is refused")


class PlanEdit(BaseModel):
    model_config = {"extra": "forbid"}

    min_change: float | None = Field(default=None, ge=0.01, le=0.95)
    control_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class Variant(BaseModel):
    kind: str = Field(pattern="^(amplify|other_words)$")


class Across(BaseModel):
    experiment_ids: list[str] = Field(description="Prompts of the same kind, chosen before anything is run on them")


def label_status(record: dict) -> str:
    if record.get("source") == "human":
        return "written by a person"
    review = (record.get("review") or {}).get("verdict")
    if review:
        return f"{review} by a person"
    check = (record.get("check") or {}).get("status")
    return f"written by Claude, check: {str(check).replace('_', ' ')}" if check else "written by Claude, not checked"


class PlanSupport:
    def __init__(self, store: ExperimentStore, fetch_result: Callable[[str], dict],
                 dictionary: Callable[[str], DictionaryStore | None], params_of: Callable[[str], InterveneParams | None],
                 refresh: Callable[[JobInfo], JobInfo], submit: Callable[[Experiment, InterveneParams], JobInfo],
                 check_room: Callable[[str, int], None] = lambda experiment_id, more: None,
                 model_check: Callable[[str], str | None] = lambda transcoder_set_id: None):
        self.store = store
        self.fetch_result = fetch_result
        self.dictionary = dictionary
        self.params_of = params_of
        self.refresh = refresh
        self.submit = submit
        self.check_room = check_room
        self.model_check = model_check
        self.lock = threading.Lock()  # suggestions are counted, then added

    # -- lookups -------------------------------------------------------------------------------
    def own(self, plan: ExperimentPlan) -> ExperimentPlan:
        if self.experiment(plan.experiment_id).from_file:
            raise _bad("This test came with a project file, so it can be read but not changed.", "Repeat its investigation instead.", 409)
        return plan

    def experiment(self, experiment_id: str) -> Experiment:
        try:
            return self.store.get_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None

    def plan(self, plan_id: str) -> ExperimentPlan:
        try:
            return self.store.get_plan(plan_id)
        except NotFoundError:
            raise not_found("planned experiment", plan_id) from None

    def _load(self, job_id: str) -> dict | None:
        try:
            return self.fetch_result(job_id)
        except ApiError:
            return None

    def _finished(self, experiment_id: str, kind: JobType) -> Iterator[tuple[JobInfo, dict]]:
        """Newest first, read one at a time as the caller needs them."""
        for j in reversed(self.store.list_jobs(experiment_id)):
            if j.job_type is kind and j.status is JobStatus.succeeded and (r := self._load(j.job_id)) is not None:
                yield j, r

    def file_facts(self, experiment_ids: list[str]) -> tpl.Facts:
        """The descriptions that came with a project file. They are not mixed with the ones of this installation (ADR-012)."""
        def saved(key: str) -> dict | None:
            try:
                return self.store.get_result(key)
            except NotFoundError:
                return None
        of = file_labels(saved, experiment_ids)

        def lookup(layer: int, feature: int) -> FeatureFacts:
            r = of(layer, feature) or {}
            return FeatureFacts(label=r.get("label"), label_status=label_status(r) if r.get("label") else None, broad=None, max_activation=None)
        return lookup

    def facts(self, set_id: str) -> tpl.Facts:
        d = self.dictionary(set_id)
        broad = None if d is None or (b := d.broad_features()) is None else set(b)
        seen: dict[tuple[int, int], FeatureFacts] = {}

        def lookup(layer: int, feature: int) -> FeatureFacts:
            if (layer, feature) not in seen:
                record = d.label(layer, feature) if d is not None else None
                stats = d.stats(layer, feature) if d is not None else None
                seen[layer, feature] = FeatureFacts(
                    label=(record or {}).get("label"), label_status=label_status(record) if record and record.get("label") else None,
                    broad=None if broad is None else (layer, feature) in broad,
                    max_activation=stats["max_activation"] if stats else None)
            return seen[layer, feature]
        return lookup

    # -- the suggest job -------------------------------------------------------------------------
    def prepare(self, experiment: Experiment, params: SuggestParams) -> SuggestParams:
        """Add what only the API knows: the words, the newest circuit, and another prompt with the same answer."""
        try:
            job = self.store.get_job(params.graph_job_id)
        except NotFoundError:
            raise not_found("graph", params.graph_job_id) from None
        if job.experiment_id != experiment.id or job.job_type is not JobType.attribute:
            raise _bad(f"Job {params.graph_job_id!r} is not a graph of this experiment.")
        graph = self.fetch_result(params.graph_job_id)
        targets = graph.get("logit_targets") or []
        token = params.target_token_id
        if token is None and targets:
            token = max(targets, key=lambda t: t["prob"])["token_id"]
        circuit_id, circuit = None, None
        for j, r in self._finished(experiment.id, JobType.circuit):
            if r["graph_job_id"] == params.graph_job_id and r["target"]["token_id"] == token and not r["excluded"]:
                circuit_id, circuit = j.job_id, r
                break
        other = self._same_answer(experiment, token) if circuit else None
        source = self._source(experiment, {t["token_id"]: t["prob"] for t in targets}) if circuit else None
        return params.model_copy(update={
            "input_tokens": list(graph.get("input_tokens") or []), "circuit_job_id": circuit_id,
            "circuit": [FeatureRef(layer=f["layer"], feature=f["feature"]) for f in circuit["features"]] if circuit else None,
            "other_experiment_id": other[0] if other else None, "other_graph_job_id": other[1] if other else None,
            "swap_experiment_id": source[0].id if source else None, "swap_circuit_job_id": source[1] if source else None,
            "swap_graph_job_id": source[2].graph_job_id if source else None,
            "swap_circuit": [ActiveFeature(layer=f.layer, position=f.position, feature=f.feature, activation=f.activation)
                             for f in source[2].features] if source else None})

    def _same_answer(self, experiment: Experiment, token: int | None) -> tuple[str, str] | None:
        """The newest other prompt on the same model and feature set whose most likely output is this token."""
        key, offset = (experiment.load.model_id, experiment.load.transcoder_set_id), 0
        while page := self.store.list_experiments(limit=PAGE, offset=offset):
            offset += len(page)
            for e in page:
                if e.from_file or e.prompt == experiment.prompt or (e.load.model_id, e.load.transcoder_set_id) != key or not e.input_token_ids:
                    continue
                newest = next(iter(self._finished(e.id, JobType.attribute)), None)
                if newest and newest[1].get("logit_targets") \
                        and max(newest[1]["logit_targets"], key=lambda t: t["prob"])["token_id"] == token:
                    return e.id, newest[0].job_id
        return None

    def _source(self, experiment: Experiment, here: dict[int, float]) -> tuple[Experiment, str, CircuitResult] | None:
        """Whose circuit to put in (the "swap" test): the one used least so far, so that not every swap uses the newest."""
        like = [x for x in self._like_prompts(experiment, here)
                if len(x[2].features) <= tpl.MAX_FEATURES and here.get(x[2].target.token_id, 0.0) <= 1 - tpl.MIN_CHANGE]
        if not like:
            return None
        used = Counter(p.spec.source_experiment_id for e in [experiment, *self._same_model(experiment)]
                       for p in self.store.list_plans(e.id)
                       # Undecided ones here are about to be replaced; one dismissed here should not come back.
                       if p.status != ("suggested" if e.id == experiment.id else "dismissed"))
        return min(like, key=lambda x: used[x[0].id])  # the newest of those

    def _like_prompts(self, experiment: Experiment, here: dict[int, float]) -> list[tuple[Experiment, str, CircuitResult]]:
        """Prompts of the same shape with a saved circuit for their answer, newest first, each with an answer of its own.

        Same shape: as many tokens, and at least half of them the same at the same place."""
        ids, out, answers = experiment.input_token_ids or [], [], {max(here, key=here.get)} if here else set()
        for e in self._same_model(experiment):
            theirs = e.input_token_ids or []
            if len(theirs) != len(ids) or 2 * sum(a == b for a, b in zip(ids, theirs)) < len(ids):
                continue
            job, circuit = next(((j, r) for j, r in self._finished(e.id, JobType.circuit) if not r["excluded"]), (None, None))
            graph = self._load(circuit["graph_job_id"]) if circuit else None
            if not graph or not graph.get("logit_targets") or not here:
                continue
            token = max(graph["logit_targets"], key=lambda t: t["prob"])["token_id"]
            if token == circuit["target"]["token_id"] and token not in answers and sum(f["net"] for f in circuit["features"]) > 0:
                answers.add(token)
                out.append((e, job.job_id, CircuitResult.model_validate(circuit)))
                if len(out) >= MAX_SOURCES:
                    break
        return out

    def _chosen_source(self, found: SuggestResult, here: dict[int, float]) -> tuple[Experiment, CircuitResult, float] | None:
        """The swap the search prepared, unless its prompt has been deleted since."""
        if not found.swap_experiment_id or not found.swap_circuit_job_id or not (r := self._load(found.swap_circuit_job_id)):
            return None
        try:
            source = self.store.get_experiment(found.swap_experiment_id)
        except NotFoundError:
            return None
        circuit = CircuitResult.model_validate(r)
        return source, circuit, here.get(circuit.target.token_id, 0.0)

    def _same_model(self, experiment: Experiment) -> Iterator[Experiment]:
        """Other prompts on the same model and feature set, newest first, each prompt once."""
        key, offset, seen = (experiment.load.model_id, experiment.load.transcoder_set_id), 0, {experiment.prompt}
        while page := self.store.list_experiments(limit=PAGE, offset=offset):
            offset += len(page)
            for e in page:
                if not e.from_file and (e.load.model_id, e.load.transcoder_set_id) == key and e.input_token_ids and e.prompt not in seen:
                    seen.add(e.prompt)
                    yield e

    # -- suggestions -----------------------------------------------------------------------------
    def _builder(self, experiment: Experiment, suggest_job_id: str) -> tpl.Builder:
        try:
            job = self.store.get_job(suggest_job_id)
        except NotFoundError:
            raise not_found("suggestion search", suggest_job_id) from None
        if job.experiment_id != experiment.id or job.job_type is not JobType.suggest:
            raise _bad(f"Job {suggest_job_id!r} is not a suggestion search of this experiment.")
        found = SuggestResult.model_validate(self.fetch_result(suggest_job_id))
        circuit = other = None
        if found.circuit_job_id and (r := self._load(found.circuit_job_id)):
            circuit = CircuitResult.model_validate(r)
        if found.other_experiment_id:
            try:
                other = self.store.get_experiment(found.other_experiment_id)
            except NotFoundError:
                pass
        return tpl.Builder(experiment, suggest_job_id, found, self.facts(experiment.load.transcoder_set_id), circuit, other)

    def _new(self, experiment_id: str, spec: PlanSpec, known: str | None = None) -> ExperimentPlan:
        spec = spec.model_copy(update={"model_check": self.model_check(self.experiment(experiment_id).load.transcoder_set_id)})
        return ExperimentPlan(id=str(uuid.uuid4()), experiment_id=experiment_id, created_at=datetime.now(timezone.utc),
                              status="known" if known else "suggested", spec=spec, fingerprint=tpl.fingerprint(spec),
                              test_key=tpl.test_key(spec), job_ids=[known] if known else [])

    def _already_run(self, experiment: Experiment, spec: PlanSpec,
                     history: list[tuple[str, InterveneParams, int | None]]) -> str | None:
        return next((job_id for job_id, params, token in history if tpl.same_test(spec, params, token)), None)

    def _history(self, experiment: Experiment) -> list[tuple[str, InterveneParams, int | None]]:
        out = []
        for j, r in self._finished(experiment.id, JobType.intervene):
            params = self.params_of(j.job_id)
            if params is not None and r.get("runs"):
                out.append((j.job_id, params, (r.get("target_token") or {}).get("token_id")))
        return out

    def save(self, experiment: Experiment, suggest_job_id: str) -> list[str]:
        """Turn a finished search into suggestions. Replaces the ones nobody decided on. Returns notes."""
        builder = self._builder(experiment, suggest_job_id)
        if builder.circuit is not None and (graph := self._load(builder.found.graph_job_id)):
            here = {t["token_id"]: t["prob"] for t in graph.get("logit_targets") or []}
            builder.swap = self._chosen_source(builder.found, here)
        specs = builder.build()
        history = self._history(experiment)
        with self.lock:
            decided = [p for p in self.store.list_plans(experiment.id) if p.status != "suggested"]
            taken = {p.test_key for p in decided}
            repeats, fresh = [], []
            for s in specs:
                old = self._already_run(experiment, s, history) if tpl.test_key(s) not in taken else None
                if old:
                    taken.add(tpl.test_key(s))
                    repeats.append(self._new(experiment.id, s, known=old))
                else:
                    fresh.append(s)
            chosen = [self._new(experiment.id, s) for s in tpl.choose(fresh, taken, tpl.MAX_NEW)]
            self.store.save_plans(experiment.id, [*chosen, *repeats], replace_suggested=True)
        if not chosen:
            builder.notes.append("Nothing new to suggest for this output token.")
        return builder.notes

    def variants(self, plan: ExperimentPlan, kind: str) -> list[str]:
        s = plan.spec
        if s.template not in ("needed", "unexpected"):
            raise _bad("Only a test that switches one feature off has these variants.")
        experiment = self.experiment(plan.experiment_id)
        builder = self._builder(experiment, s.suggest_job_id)
        f = s.features[0]
        c = next((c for c in builder.found.candidates if (c.layer, c.feature) == (f.layer, f.feature)
                  and f.position in {c.position, *(w.position for w in c.other_words)}), None)
        if c is None:
            raise _bad("The search this suggestion came from no longer lists that feature.", "Suggest experiments again.")
        if kind == "amplify":
            here = c if c.position == f.position else next(w for w in c.other_words if w.position == f.position)
            made = builder.amplify(c, f, here.activation, tpl.fair(here))
            if isinstance(made, str):
                raise _bad(made)
            specs = [made]
        else:
            specs = builder.other_words(c)
            if not specs:
                raise _bad(f"L{f.layer}:{f.feature} is active at only one word of this prompt.")
        history = self._history(experiment)
        with self.lock:
            existing = self.store.list_plans(experiment.id)
            taken = {p.test_key for p in existing}
            specs = [x for x in specs if tpl.test_key(x) not in taken]
            if not specs:
                raise _bad("Those experiments are already in the list.", status=409)
            new = [self._new(experiment.id, x, known=self._already_run(experiment, x, history)) for x in specs]
            room = tpl.MAX_OPEN - sum(p.status == "suggested" for p in existing)
            wanted = [p for p in new if p.status == "suggested"]
            if wanted and room <= 0:
                raise _bad(f"There are already {tpl.MAX_OPEN} suggestions waiting.", "Approve or dismiss one first.", 409)
            self.store.save_plans(experiment.id, [*[p for p in new if p.status == "known"], *wanted[:max(room, 0)]])
        left = len(wanted) - max(room, 0)
        return [f"{left} more words were left out: at most {tpl.MAX_OPEN} suggestions can wait at a time."] if left > 0 else []

    # -- several prompts (level 3) -----------------------------------------------------------------
    def _across_base(self, plan: ExperimentPlan) -> None:
        if plan.spec.template not in verdicts.REPEATABLE or (self.view(plan)["verdict"] or {}).get("id") != "supported":
            raise _bad("Only a supported test that switches one feature off can be checked on other prompts.", status=409)

    def prompts(self, plan: ExperimentPlan) -> list[dict]:
        """Prompts that can be picked. Whether the feature is in their graph is left out on purpose: the user should
        choose them for being the same kind of question."""
        self._across_base(plan)
        out = []
        for e in self._same_model(self.experiment(plan.experiment_id)):
            if (found := self._answer(e)) is not None:
                out.append({"experiment_id": e.id, "prompt": e.prompt, "answer": found[0].token, "prob": found[0].prob})
            if len(out) >= MAX_LISTED:
                break
        return out

    def _answer(self, experiment: Experiment) -> tuple[TokenProb, str, dict] | None:
        """The most likely output of the prompt's newest graph, with that graph."""
        job, graph = next(iter(self._finished(experiment.id, JobType.attribute)), (None, None))
        if job is None or not graph.get("logit_targets"):
            return None
        return TokenProb.model_validate(max(graph["logit_targets"], key=lambda t: t["prob"])), job.job_id, graph

    def _places(self, job_id: str, graph: dict, layer: int, feature: int) -> list[FeatureSite]:
        """Where a feature is in a graph, the nodes that are not shown included."""
        try:
            hidden = self.store.get_result(reserve_key(job_id)).get("nodes", [])
        except NotFoundError:
            hidden = []
        found = {n["position"] for n in [*(graph.get("nodes") or []), *hidden]
                 if n.get("kind") == "feature" and (n.get("layer"), n.get("feature")) == (layer, feature) and n["position"] >= 1}
        return [FeatureSite(layer=layer, position=p, feature=feature) for p in sorted(found)][:64]

    def across(self, plan: ExperimentPlan, ids: list[str]) -> None:
        self._across_base(plan)
        base = self.experiment(plan.experiment_id)
        if not verdicts.MIN_PROMPTS <= len(set(ids)) <= tpl.MAX_PROMPTS or len(set(ids)) != len(ids):
            raise _bad(f"Pick {verdicts.MIN_PROMPTS} to {tpl.MAX_PROMPTS} different prompts.")
        f, rows, seen = plan.spec.features[0], [], {base.prompt}
        for e in map(self.experiment, ids):
            if (e.load.model_id, e.load.transcoder_set_id) != (base.load.model_id, base.load.transcoder_set_id) or e.prompt in seen:
                raise _bad("Every prompt must be a different one, on the same model and feature set.")
            seen.add(e.prompt)
            found = self._answer(e)
            if found is None:
                raise _bad(f"{e.prompt!r} has no attribution graph yet.", "Build its graph first.")
            rows.append((e, found[0], self._places(found[1], found[2], f.layer, f.feature), found[1]))
        if not any(places for _, _, places, _ in rows):
            raise _bad(f"L{f.layer}:{f.feature} is in none of the {len(rows)} graphs of these prompts, so there is nothing to switch off. "
                       "It was not measured on them.")
        spec = tpl.across(plan.spec, rows)
        with self.lock:
            existing = self.store.list_plans(base.id)
            if tpl.test_key(spec) in {p.test_key for p in existing}:
                raise _bad("That check is already in the list.", status=409)
            if sum(p.status == "suggested" for p in existing) >= tpl.MAX_OPEN:
                raise _bad(f"There are already {tpl.MAX_OPEN} suggestions waiting.", "Approve or dismiss one first.", 409)
            self.store.save_plans(base.id, [self._new(base.id, spec)])

    # -- approval --------------------------------------------------------------------------------
    def approve(self, plan: ExperimentPlan, fingerprint: str) -> ExperimentPlan:
        """Lock the specification, then start its tests. Approving a plan whose tests failed starts those again."""
        experiments = [self.experiment(t.experiment_id) for t in plan.spec.tests]
        again = plan.status == "approved"
        if again and (plan.fingerprint != fingerprint or self.view(plan)["state"] != "failed"):
            raise _bad("This experiment has already been approved.", status=409)
        if not again:  # the second runs are part of what is approved, so there must be room for all of it
            for e, n in Counter(t.experiment_id for t in [*plan.spec.tests, *plan.spec.confirm]).items():
                self.check_room(e, n)
        with self.lock:
            if again:
                now = self.store.get_plan(plan.id)
                if (now.job_ids, now.confirm_job_ids) != (plan.job_ids, plan.confirm_job_ids):
                    raise _bad("This experiment has already been started again.", status=409)
                # Forget second runs that did not finish: ``view`` starts them again when they are due.
                keep = [j if j and (job := self._job(j)) and job.status not in (JobStatus.failed, JobStatus.cancelled) else ""
                        for j in plan.confirm_job_ids]
                plan = self.store.set_plan_jobs(plan.id, plan.job_ids, keep)
            else:
                try:
                    plan = self.store.move_plan(plan.id, "suggested", "approved", fingerprint)
                except PlanConflict:
                    raise _bad("This suggestion changed since it was shown, or was already decided on.",
                               "Read it again, then approve it.", 409) from None
            started: list[str] = []
            try:
                for i, (test, experiment) in enumerate(zip(plan.spec.tests, experiments)):
                    old = plan.job_ids[i] if i < len(plan.job_ids) else None
                    job = self._job(old) if old else None
                    if job is not None and (job.status is JobStatus.succeeded or job.status in WAITING):
                        started.append(job.job_id)
                        continue
                    started.append(self.submit(experiment, test.params).job_id)
                    plan = self.store.set_plan_jobs(plan.id, [*started, *plan.job_ids[len(started):]])
            except Exception:
                if not started and not again:  # nothing ran, so it is a suggestion again
                    self.store.move_plan(plan.id, "approved", "suggested")
                raise
        return self.store.get_plan(plan.id)

    def hold(self, plan: ExperimentPlan) -> None:
        """Do not start second runs that have not started. Running the experiment again by hand lifts this."""
        with self.lock:
            plan = self.store.get_plan(plan.id)
            ids = plan.confirm_job_ids or [""] * len(plan.spec.confirm)
            if plan.status == "approved" and "" in ids:
                self.store.set_plan_jobs(plan.id, plan.job_ids, [j or HELD for j in ids])

    def move(self, plan: ExperimentPlan, frm: str, to: str, refused: str) -> None:
        try:
            self.store.move_plan(plan.id, frm, to)
        except PlanConflict:
            raise _bad(refused, status=409) from None

    # -- reading back ----------------------------------------------------------------------------
    def _job(self, job_id: str) -> JobInfo | None:
        try:
            job = self.store.get_job(job_id)
        except NotFoundError:
            return None
        try:
            return self.refresh(job)
        except ApiError:
            return job  # worker unreachable: the last known status

    def _confirm(self, plan: ExperimentPlan, due: list[int]) -> ExperimentPlan:
        """Start the second runs that are due. They are part of what the user approved (ADR-010 decision 2).

        Called whenever the plan is read, so it needs no background process and survives a restart."""
        with self.lock:
            plan = self.store.get_plan(plan.id)
            ids = plan.confirm_job_ids or [""] * len(plan.spec.confirm)
            for i in due:
                if not ids[i]:
                    test = plan.spec.confirm[i]
                    ids[i] = self.submit(self.experiment(test.experiment_id), test.params).job_id
                    plan = self.store.set_plan_jobs(plan.id, plan.job_ids, ids)
        return plan

    def _finish(self, plan: ExperimentPlan, results: list[dict], out: dict) -> None:
        """All first tests are in: run the confirmations that are due, then fill in the outcome and the verdict."""
        spec, many = plan.spec, plan.spec.template == "across"
        out["state"] = "done"
        if plan.status != "approved" or not spec.confirm:  # run or approved before there were verdicts
            out["outcome"] = tpl.outcome(spec, results)
            return
        singles = [(verdicts.one_prompt(spec, t), [r]) for t, r in zip(spec.tests, results)] if many else [(spec, results)]
        due = [i for i, (s, r) in enumerate(singles) if verdicts.wants_confirmation(s, r)]
        if due and spec.template == "swap":
            due = list(range(len(spec.confirm)))  # half strength, then what it is compared with
        halves: list[dict | None] = [None] * len(spec.confirm)
        if due:
            try:
                plan = self._confirm(plan, due)
            except ApiError as exc:
                waiting = exc.error.code is ErrorCode.worker_unavailable
                out["state"] = "queued" if waiting else "failed"
                out["message"] = f"The second run could not start{' yet' if waiting else ''}: {exc.error.message}"
                return
            if any(plan.confirm_job_ids[i] == HELD for i in due):
                out["state"], out["message"] = "failed", "It was stopped before its second run."
                return
            out["confirm_job_ids"] = plan.confirm_job_ids
            jobs = [self._job(plan.confirm_job_ids[i]) for i in due]
            if self._unfinished(jobs, out):
                return
            for i, j in zip(due, jobs):
                halves[i] = self._load(j.job_id)
                if halves[i] is None:
                    out["state"], out["message"] = "failed", "A result of this experiment could not be read."
                    return
        if many:
            out["verdict"] = verdicts.cap(spec, verdicts.assess_across(spec, results, halves))
            out["outcome"] = tpl.outcome_across(spec, results, [m["says"] for m in out["verdict"]["prompts"]["moved"]], halves)
            if out["verdict"]["id"] == "supported":
                out["outcome"] |= {"evidence_level": 3, "evidence_label": out["verdict"]["conclusion"]}
        else:
            others = [r for r in halves[1:] if r is not None]
            out["outcome"] = tpl.outcome(spec, results, others)
            if halves[0] is not None:
                out["outcome"]["answer"]["half"] = tpl.answer_move(halves[0])["moved"]
            out["verdict"] = verdicts.cap(spec, verdicts.assess(spec, results, halves[0], others))
            out["outcome"]["evidence_label"] = verdicts.effect_label(out["outcome"], out["verdict"])

    @staticmethod
    def _unfinished(jobs: list[JobInfo | None], out: dict) -> bool:
        """Whether any of these jobs is waiting, running, failed or gone. Writes the state and why."""
        if any(j is not None and j.status in WAITING for j in jobs):
            out["state"] = "running" if any(j is not None and j.status is JobStatus.running for j in jobs) else "queued"
            if any(j is not None and j.message == "stopping" for j in jobs):
                out["message"] = "It is being stopped."
            return True
        lost = [j for j in jobs if j is None or j.status in (JobStatus.failed, JobStatus.cancelled)]
        if lost:
            first = next((j for j in lost if j is not None), None)
            out["state"] = "failed"
            if any(j is not None and j.status is JobStatus.cancelled for j in lost):
                out["message"] = "It was stopped."
            else:
                out["message"] = (first.error.message if first is not None and first.error else
                                  "A test of this experiment was deleted or never started.")
        return bool(lost)

    def view(self, plan: ExperimentPlan) -> dict:
        """The plan with its state (from its jobs) and, when finished, the prediction next to the result and the verdict."""
        out = {**plan.model_dump(mode="json"), "state": plan.status, "message": None, "outcome": None, "verdict": None}
        if plan.status not in ("approved", "known"):
            return out
        out["confirm_job_ids"] = ["" if j == HELD else j for j in plan.confirm_job_ids]
        jobs = [self._job(j) for j in plan.job_ids]
        jobs += [None] * (len(plan.spec.tests) - len(jobs))  # never started
        if not self._unfinished(jobs, out):
            results = [self._load(j.job_id) for j in jobs]
            if any(r is None for r in results):
                out["state"], out["message"] = "failed", "A result of this experiment could not be read."
            else:
                self._finish(plan, results, out)
        if out["state"] == "failed" and plan.status == "approved" and plan.spec.confirm:
            out["verdict"] = verdicts.failed_run(out["message"])
        return out

    def listing(self, experiment_id: str, notes: list[str] | None = None) -> dict:
        views = [self.view(p) for p in self.store.list_plans(experiment_id)]
        return {"plans": views, "tally": tpl.tally(views), "notes": notes or [], "max_open": tpl.MAX_OPEN}


def install_plan_routes(app: FastAPI, support: PlanSupport) -> None:
    @app.get("/api/experiments/{experiment_id}/plans")
    def list_plans(experiment_id: str) -> dict:
        """Suggested, approved, dismissed and already-run experiments, oldest first, with their results."""
        return support.listing(support.experiment(experiment_id).id)

    @app.post("/api/experiments/{experiment_id}/plans", status_code=201)
    def save_suggestions(experiment_id: str, body: SaveSuggestions) -> dict:
        """Write a finished ``suggest`` job out as suggestions. Runs nothing."""
        experiment = support.experiment(experiment_id)
        if experiment.from_file:
            raise _bad("This experiment came with a project file, so it can be read but not changed.", status=409)
        return support.listing(experiment.id, support.save(experiment, body.suggest_job_id))

    @app.patch("/api/plans/{plan_id}")
    def edit_plan(plan_id: str, body: PlanEdit) -> dict:
        plan = support.plan(plan_id)
        spec = tpl.edit(plan.spec, body.min_change, body.control_seed)
        if isinstance(spec, str):
            raise _bad(spec)
        try:
            support.own(plan)
            return support.view(support.store.edit_plan(plan_id, spec, tpl.fingerprint(spec), tpl.test_key(spec)))
        except PlanConflict:
            raise _bad("Only a suggestion can be changed. An approved experiment is locked.", status=409) from None

    @app.post("/api/plans/{plan_id}/approve", status_code=202)
    def approve(plan_id: str, body: Approve) -> dict:
        """The only way a planned experiment runs. One plan per call."""
        return support.view(support.approve(support.own(support.plan(plan_id)), body.fingerprint))

    @app.post("/api/plans/{plan_id}/dismiss")
    def dismiss(plan_id: str) -> dict:
        support.move(support.own(support.plan(plan_id)), "suggested", "dismissed",
                     "Only a suggestion can be dismissed. An approved experiment stays in the list, whatever its result.")
        return support.view(support.plan(plan_id))

    @app.post("/api/plans/{plan_id}/restore")
    def restore(plan_id: str) -> dict:
        plan = support.own(support.plan(plan_id))
        with support.lock:
            if sum(p.status == "suggested" for p in support.store.list_plans(plan.experiment_id)) >= tpl.MAX_OPEN:
                raise _bad(f"There are already {tpl.MAX_OPEN} suggestions waiting.", "Approve or dismiss one first.", 409)
            support.move(plan, "dismissed", "suggested", "Only a dismissed suggestion can be put back.")
        return support.view(support.plan(plan_id))

    @app.post("/api/plans/{plan_id}/variants", status_code=201)
    def variants(plan_id: str, body: Variant) -> dict:
        """More tests of the same feature, on request: a higher value, or its other words."""
        plan = support.own(support.plan(plan_id))
        return support.listing(plan.experiment_id, support.variants(plan, body.kind))

    @app.get("/api/plans/{plan_id}/prompts")
    def prompts(plan_id: str) -> dict:
        """Prompts a supported result can be checked on (level 3)."""
        return {"prompts": support.prompts(support.plan(plan_id)), "min": verdicts.MIN_PROMPTS, "max": tpl.MAX_PROMPTS}

    @app.post("/api/plans/{plan_id}/across", status_code=201)
    def across(plan_id: str, body: Across) -> dict:
        """Suggest the same test on prompts the user picked. It runs only after approval, like any other."""
        plan = support.own(support.plan(plan_id))
        support.across(plan, body.experiment_ids)
        return support.listing(plan.experiment_id)

    @app.get("/api/plans/{plan_id}/report")
    def plan_report(plan_id: str, fmt: Literal["html", "md"] = Query("html", alias="format")) -> Response:
        """The validation report of one approved experiment (PRD Phase 2.4)."""
        plan = support.plan(plan_id)
        if plan.status not in ("approved", "known"):
            raise _bad("Only an experiment that was run has a report.")
        report = build_plan_report(support.experiment(plan.experiment_id), support.view(plan), datetime.now(timezone.utc))
        body, media = (render_markdown(report), "text/markdown") if fmt == "md" else (render_html(report), "text/html")
        return Response(content=body.encode("utf-8"), media_type=f"{media}; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{report.filename_stem}.{fmt}"'})
