"""Investigations over HTTP (ADR-011): start, approve, decide, stop, continue, read and report."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, Query, Response
from pydantic import BaseModel, Field

from aimd.api import agent_claude as cl
from aimd.api import agent_report, verdicts
from aimd.api import plans as tpl
from aimd.api.agent import ENDED, Agent, every, last
from aimd.api.errors import ApiError, not_found
from aimd.api.report import render_html, render_markdown
from aimd.contracts import ErrorCode, Explanation, Investigation, InvestigationSetup
from aimd.ports import NotFoundError
from aimd.registry import RegistryError


class Start(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=2000)
    use_claude: bool = False
    consent: bool = Field(default=False, description="The user read what is sent to Claude and agreed (ADR-011 decision 10)")
    share_saved: bool = Field(default=False, description="Claude may also see prompts of the user's other experiments")
    project_id: str | None = None


class SetupApproval(InvestigationSetup):
    use_rule: bool = Field(default=False, description="Go on without Claude")


class Decision(BaseModel):
    """The answer to what an investigation waits for. ``step`` names the question, so an old click changes nothing."""

    model_config = {"extra": "forbid"}

    step: int
    approve: dict[str, str] | None = Field(default=None, description="round: plan id -> fingerprint of the version that was read")
    prompts: list[str] | None = None
    skip: bool = False
    answer: str | None = Field(default=None, max_length=2000)
    do: Literal["model", "expected", "stop"] | None = None
    explanations: list[Explanation] | None = Field(default=None, max_length=3, description="explanations: the two or three that compete")


def _bad(message: str, hint: str | None = None, status: int = 409) -> ApiError:
    return ApiError(status, ErrorCode.invalid_request, message, hint)


def install_agent_routes(app: FastAPI, agent: Agent) -> None:
    store = agent.store

    def get(investigation_id: str) -> Investigation:
        try:
            return store.get_investigation(investigation_id)
        except NotFoundError:
            raise not_found("investigation", investigation_id) from None

    def view(inv: Investigation) -> dict:
        steps = store.list_steps(inv.id)
        tests = agent.tests(steps)
        waiting = dict(inv.waiting) if inv.waiting else None
        if waiting and waiting["kind"] == "round":
            waiting["plans"] = []
            for plan_id in waiting["plan_ids"]:
                try:
                    waiting["plans"].append(agent.plans.view(store.get_plan(plan_id)))
                except NotFoundError:
                    pass  # replaced by new suggestions; the round goes on without it
        refs = agent.facts(inv, steps, tests).refs() if inv.setup else {}
        compact = [{**s.model_dump(mode="json"), "data": {k: v for k, v in s.data.items() if k != "known"}} for s in steps]
        return {**inv.model_dump(mode="json"), "waiting": waiting, "steps": compact, "tests": [{**t["view"], "ref": t["id"]} for t in tests],
                "used": agent.used(inv, steps), "refs": refs, "worker_down": inv.status == "running" and inv.id in agent.down,
                "asking": inv.id in agent.asking, "elsewhere": agent.elsewhere, "experiments": [{"id": e.id, "prompt": e.prompt} for e in agent.experiments(inv)],
                "unknowns": agent_report.unknowns(agent, inv, steps, tests) if inv.status in ENDED else [],
                "rivals": agent.rivals(steps), "earlier": agent_report.earlier(agent, inv) if inv.setup else [],
                "compared": agent_report.compare(agent, inv, tests), "repeated": agent_report.repeated_here(agent, inv) if inv.from_file else None}

    @app.get("/api/investigations")
    def listing() -> dict:
        return {"investigations": [i.model_dump(mode="json") for i in store.list_investigations()], "consent": cl.CONSENT,
                "claude_model": cl.MODEL}

    @app.post("/api/investigations", status_code=201)
    def start(body: Start) -> dict:
        if not body.question.strip():
            raise _bad("Type a question.", status=422)
        if body.use_claude and not body.consent:
            raise _bad("Nothing is sent to Claude before you agree.", "Agree to what is sent, or go on without Claude.", 400)
        try:
            return view(agent.create(body.question.strip(), "claude" if body.use_claude else "rule", body.share_saved and body.use_claude,
                                     cl.CONSENT if body.use_claude else None, project_id=body.project_id))
        except NotFoundError:
            raise not_found("project", body.project_id or "") from None

    @app.get("/api/investigations/{investigation_id}")
    def read(investigation_id: str) -> dict:
        return view(get(investigation_id))

    @app.post("/api/investigations/{investigation_id}/setup")
    def approve_setup(investigation_id: str, body: SetupApproval) -> dict:
        """Locks the setup and starts. It cannot be changed afterwards."""
        setup = InvestigationSetup.model_validate(body.model_dump(exclude={"use_rule"}))
        if not setup.prompt.strip() or not setup.answer.strip() or not setup.criterion.strip():
            raise _bad("Fill in the prompt, the answer to explain and what would count as an answer.", status=422)
        if setup.fits_question is None:
            raise _bad("Say whether finding what this answer depends on would answer your question.", status=422)
        setup.other_prompts = agent.clean_prompts(setup, setup.other_prompts)
        if setup.explanations and not setup.compare:
            raise _bad("Explanations are only given when they are compared.", status=422)
        if setup.other_prompts and not (setup.unattended or setup.compare):
            raise _bad("Other prompts are only given in advance when it runs without asking you.", status=422)
        most = min(tpl.MAX_PROMPTS, setup.limits.prompts - 1)
        if setup.other_prompts and not verdicts.MIN_PROMPTS <= len(setup.other_prompts) <= most:
            raise _bad(f"Give {verdicts.MIN_PROMPTS} to {most} other prompts, or none." if most >= verdicts.MIN_PROMPTS else
                       f"The limit of prompts must be at least {verdicts.MIN_PROMPTS + 1} for a check on other prompts.", status=422)
        try:
            agent.registry.resolve(setup.load.model_id, setup.load.transcoder_set_id)
        except RegistryError as exc:
            raise ApiError(400, ErrorCode.incompatible_assets, str(exc)) from None
        fit = agent.fits(setup.load) if setup.fits_question else None  # nothing runs after a no
        if fit is not None and not fit.fits:
            raise ApiError(409, ErrorCode.does_not_fit, f"This model needs about {fit.estimated_gb:.1f} GB, and {fit.available_gb:.1f} GB is available.",
                           " ".join(fit.suggestions) or None)
        with agent.lock(investigation_id):
            inv = get(investigation_id)
            by_hand = inv.status == "paused" and inv.setup is None  # Claude could not be reached
            if not by_hand and not (inv.status == "waiting" and inv.waiting["kind"] == "setup"):
                raise _bad("The setup is locked.", "Start a new investigation to change it.")
            agent.approve_setup(inv, setup, body.use_rule)
        return view(get(investigation_id))

    @app.post("/api/investigations/{investigation_id}/decide")
    def decide(investigation_id: str, body: Decision) -> dict:
        with agent.lock(investigation_id):
            inv = get(investigation_id)
            w = inv.waiting
            if inv.status != "waiting" or w["kind"] == "setup" or w["step"] != body.step:
                raise _bad("This was already decided.", "Reload the page.")
            if w["kind"] == "round":
                if body.approve is None or not set(body.approve) <= set(w["plan_ids"]):
                    raise _bad("Name the tests to run.", status=422)
                data = {"approve": body.approve}
            elif w["kind"] == "prompts":
                prompts = [] if body.skip else agent.clean_prompts(inv.setup, body.prompts or [])
                if not body.skip and not w["min"] <= len(prompts) <= w["max"]:
                    raise _bad(f"Give {w['min']} to {w['max']} different prompts, one per line, or skip this check.", status=422)
                data = {"prompts": prompts, "skip": body.skip}
            elif w["kind"] == "explanations":
                given = [e.model_dump(mode="json") for e in body.explanations or []]
                words = agent.load_result(agent.last_job(inv, "words"))
                if (why := agent.not_rivals(agent.numbered(given, words), words)) is not None:
                    raise _bad(why, status=422)
                data = {"explanations": given}
            elif w["kind"] == "question":
                if not (body.answer or "").strip():
                    raise _bad("Type an answer.", status=422)
                data = {"answer": body.answer.strip()}
            else:
                if body.do is None or (body.do == "expected" and w["expected_token_id"] is None):
                    raise _bad("That is not possible here.", status=422)
                data = {"do": body.do}
            agent.decide(inv, data)
        return view(get(investigation_id))

    @app.post("/api/investigations/{investigation_id}/continue")
    def resume(investigation_id: str) -> dict:
        get(investigation_id)
        if not agent.resume(investigation_id):
            raise _bad("Only a paused investigation can be continued.")
        return view(get(investigation_id))

    @app.post("/api/investigations/{investigation_id}/stop")
    def stop(investigation_id: str) -> dict:
        """Ends it for good. Its running job is stopped and its waiting ones are cancelled."""
        get(investigation_id)
        if not agent.stop(investigation_id):
            raise _bad("It has already ended.")
        return view(get(investigation_id))

    @app.post("/api/investigations/{investigation_id}/replay", status_code=201)
    def replay(investigation_id: str) -> dict:
        """The same setup and choices again, without Claude. Its tests are approved again, round by round."""
        old = get(investigation_id)
        if old.status not in ENDED or old.setup is None or not every(store.list_steps(old.id), "result", "trial"):
            raise _bad("Only an ended investigation with at least one test can be repeated.")
        try:
            agent.registry.resolve(old.setup.load.model_id, old.setup.load.transcoder_set_id)
        except RegistryError as exc:
            raise ApiError(400, ErrorCode.incompatible_assets, f"This installation does not have its model: {exc}") from None
        inv = agent.create(old.question, "replay", replay_of=old.id, project_id=old.project_id)
        locked = last(store.list_steps(old.id), "locked")
        same = [Explanation.model_validate({**e, "text": ""}) for e in locked.data["explanations"]] if locked else []
        agent.approve_setup(inv, old.setup.model_copy(update={"unattended": False, "other_prompts": old.setup.other_prompts if old.setup.compare else [], "explanations": same}))  # that approval was for one investigation
        return view(get(inv.id))

    @app.get("/api/investigations/{investigation_id}/replay-check")
    def replay_check(investigation_id: str) -> dict:
        """How this installation differs from the one that made the results, before anything is repeated (ADR-012 decision 7)."""
        inv = get(investigation_id)
        jobs = [j for j in agent.jobs(inv) if j.repro is not None]
        rows, note = [], None
        if jobs and inv.setup is not None:
            then = jobs[-1].repro
            try:
                model, tc = agent.registry.resolve(inv.setup.load.model_id, inv.setup.load.transcoder_set_id)
                rows += [("Model version", then.model_revision, model.revision), ("Features version", then.transcoder_revision, tc.revision)]
            except RegistryError as exc:
                note = f"This installation does not have its model: {exc}"
            try:
                caps = agent.ping()
                rows.append(("GPU", then.device_name, caps.device_name))
                now = caps.software.model_dump()
                rows += [(k.replace("_", " "), v or "not known", now[k] or "not known") for k, v in then.software.model_dump().items()]
            except ApiError:
                note = note or "The worker cannot be reached, so its software versions could not be compared."
        return {"rows": [{"what": a, "then": b, "now": c, "same": b == c} for a, b, c in rows], "note": note}

    @app.delete("/api/investigations/{investigation_id}", status_code=204)
    def delete(investigation_id: str) -> Response:
        """Removes the question, the steps and what was sent to Claude. Its experiments stay, and are deleted like any other."""
        with agent.lock(investigation_id):
            if get(investigation_id).status not in ENDED:
                raise _bad("Stop it first.")
            store.delete_investigation(investigation_id)
        return Response(status_code=204)

    @app.get("/api/investigations/{investigation_id}/report")
    def report(investigation_id: str, fmt: Literal["html", "md"] = Query("html", alias="format")) -> Response:
        inv = get(investigation_id)
        if inv.status not in ENDED:
            raise _bad("The report is ready when the investigation has ended.")
        built = agent_report.build_report(agent, inv, datetime.now(timezone.utc))
        body, media = (render_markdown(built), "text/markdown") if fmt == "md" else (render_html(built), "text/html")
        return Response(content=body.encode("utf-8"), media_type=f"{media}; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{built.filename_stem}.{fmt}"'})
