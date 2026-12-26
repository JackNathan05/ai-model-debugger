"""Suggested and approved experiments (ADR-009): saving, approving, running and reading them back.

Suggesting reads a saved graph and changes nothing. A test runs only when the user approves that one plan,
naming the version that was on screen; its specification is then locked. There is no "approve all".
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Callable, Iterator

from fastapi import FastAPI
from pydantic import BaseModel, Field

from aimd.api import plans as tpl
from aimd.api.errors import ApiError, not_found
from aimd.api.plans import FeatureFacts
from aimd.contracts import (
    CircuitResult,
    ErrorCode,
    Experiment,
    ExperimentPlan,
    FeatureRef,
    InterveneParams,
    JobInfo,
    JobStatus,
    JobType,
    PlanSpec,
    SuggestParams,
    SuggestResult,
)
from aimd.dictionary.store import DictionaryStore
from aimd.ports import ExperimentStore, NotFoundError, PlanConflict

log = logging.getLogger("aimd.api.plans")

PAGE = 200
WAITING = (JobStatus.queued, JobStatus.running)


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
                 refresh: Callable[[JobInfo], JobInfo], submit: Callable[[Experiment, InterveneParams], JobInfo]):
        self.store = store
        self.fetch_result = fetch_result
        self.dictionary = dictionary
        self.params_of = params_of
        self.refresh = refresh
        self.submit = submit
        self.lock = threading.Lock()  # suggestions are counted, then added

    # -- lookups -------------------------------------------------------------------------------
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
        return params.model_copy(update={
            "input_tokens": list(graph.get("input_tokens") or []), "circuit_job_id": circuit_id,
            "circuit": [FeatureRef(layer=f["layer"], feature=f["feature"]) for f in circuit["features"]] if circuit else None,
            "other_experiment_id": other[0] if other else None, "other_graph_job_id": other[1] if other else None})

    def _same_answer(self, experiment: Experiment, token: int | None) -> tuple[str, str] | None:
        """The newest other prompt on the same model and feature set whose most likely output is this token."""
        key, offset = (experiment.load.model_id, experiment.load.transcoder_set_id), 0
        while page := self.store.list_experiments(limit=PAGE, offset=offset):
            offset += len(page)
            for e in page:
                if e.prompt == experiment.prompt or (e.load.model_id, e.load.transcoder_set_id) != key or not e.input_token_ids:
                    continue
                newest = next(iter(self._finished(e.id, JobType.attribute)), None)
                if newest and newest[1].get("logit_targets") \
                        and max(newest[1]["logit_targets"], key=lambda t: t["prob"])["token_id"] == token:
                    return e.id, newest[0].job_id
        return None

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
            made = builder.amplify(c, f, here.activation, here.close_controls)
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

    # -- approval --------------------------------------------------------------------------------
    def approve(self, plan: ExperimentPlan, fingerprint: str) -> ExperimentPlan:
        """Lock the specification, then start its tests. Approving a plan whose tests failed starts those again."""
        experiments = [self.experiment(t.experiment_id) for t in plan.spec.tests]
        again = plan.status == "approved"
        if again and (plan.fingerprint != fingerprint or self.view(plan)["state"] != "failed"):
            raise _bad("This experiment has already been approved.", status=409)
        with self.lock:
            if again:
                jobs = self.store.get_plan(plan.id).job_ids
                if jobs != plan.job_ids:
                    raise _bad("This experiment has already been started again.", status=409)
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

    def view(self, plan: ExperimentPlan) -> dict:
        """The plan with its state (from its jobs) and, when finished, the prediction next to the result."""
        out = {**plan.model_dump(mode="json"), "state": plan.status, "message": None, "outcome": None}
        if plan.status not in ("approved", "known"):
            return out
        jobs = [self._job(j) for j in plan.job_ids]
        lost = [j for j in jobs if j is None or j.status in (JobStatus.failed, JobStatus.cancelled)]
        if any(j is not None and j.status in WAITING for j in jobs):
            out["state"] = "running" if any(j is not None and j.status is JobStatus.running for j in jobs) else "queued"
        elif lost or len(jobs) < len(plan.spec.tests):
            first = next((j for j in lost if j is not None), None)
            out["state"] = "failed"
            out["message"] = (first.error.message if first is not None and first.error else
                              "A test of this experiment was deleted, cancelled or never started.")
        else:
            results = [self._load(j.job_id) for j in jobs]
            if any(r is None for r in results):
                out["state"], out["message"] = "failed", "A result of this experiment could not be read."
            else:
                out["state"], out["outcome"] = "done", tpl.outcome(plan.spec, results)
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
        return support.listing(experiment.id, support.save(experiment, body.suggest_job_id))

    @app.patch("/api/plans/{plan_id}")
    def edit_plan(plan_id: str, body: PlanEdit) -> dict:
        plan = support.plan(plan_id)
        spec = tpl.edit(plan.spec, body.min_change, body.control_seed)
        if isinstance(spec, str):
            raise _bad(spec)
        try:
            return support.view(support.store.edit_plan(plan_id, spec, tpl.fingerprint(spec), tpl.test_key(spec)))
        except PlanConflict:
            raise _bad("Only a suggestion can be changed. An approved experiment is locked.", status=409) from None

    @app.post("/api/plans/{plan_id}/approve", status_code=202)
    def approve(plan_id: str, body: Approve) -> dict:
        """The only way a planned experiment runs. One plan per call."""
        return support.view(support.approve(support.plan(plan_id), body.fingerprint))

    @app.post("/api/plans/{plan_id}/dismiss")
    def dismiss(plan_id: str) -> dict:
        support.move(support.plan(plan_id), "suggested", "dismissed",
                     "Only a suggestion can be dismissed. An approved experiment stays in the list, whatever its result.")
        return support.view(support.plan(plan_id))

    @app.post("/api/plans/{plan_id}/restore")
    def restore(plan_id: str) -> dict:
        plan = support.plan(plan_id)
        with support.lock:
            if sum(p.status == "suggested" for p in support.store.list_plans(plan.experiment_id)) >= tpl.MAX_OPEN:
                raise _bad(f"There are already {tpl.MAX_OPEN} suggestions waiting.", "Approve or dismiss one first.", 409)
            support.move(plan, "dismissed", "suggested", "Only a dismissed suggestion can be put back.")
        return support.view(support.plan(plan_id))

    @app.post("/api/plans/{plan_id}/variants", status_code=201)
    def variants(plan_id: str, body: Variant) -> dict:
        """More tests of the same feature, on request: a higher value, or its other words."""
        plan = support.plan(plan_id)
        return support.listing(plan.experiment_id, support.variants(plan, body.kind))
