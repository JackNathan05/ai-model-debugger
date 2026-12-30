"""The research agent (ADR-011): the loop with the simple rule, limits, stop, restarts, Claude's choices and its text."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from aimd.api import agent as ag
from aimd.api import agent_claude as cl
from aimd.api import create_app as create_api
from aimd.contracts import ErrorCode, FeatureSite, JobError, JobStatus
from aimd.dictionary import label as llm
from aimd.registry import load_registry
from aimd.storage import SqlExperimentStore
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.server import create_app as create_worker

from test_circuits import PROMPT
from test_intervention import AppTransport, LOAD

OTHERS = [f"The capital of {c} is" for c in ("Spain", "Italy", "Japan", "Peru", "Egypt")]


class Claude:
    """Stands in for the real one: answers from a list, and keeps what it was sent."""

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def ask(self, client, *, system, prompt, schema, model, what, effort, max_tokens):
        self.sent.append((system, prompt, schema))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return {"structured": a(schema) if callable(a) else a, "model": model, "usage": {"input_tokens": 1, "output_tokens": 1}, "via": "test"}


class World:
    """An API with a pretend worker. The loop only runs when a test asks for it."""

    def __init__(self, path):
        self.path = path
        self.runtime = FakeRuntime(free_memory_gb=200.0, total_memory_gb=256.0)
        self.worker_app = create_worker(self.runtime)
        self.open()

    def open(self, background=False):
        self.store = SqlExperimentStore(f"sqlite:///{(self.path / 'app.db').as_posix()}", self.path / "results")
        self.worker = HttpWorkerClient("http://worker", transport=AppTransport(self.worker_app))
        start, ag.Agent.start = ag.Agent.start, ag.Agent.start if background else lambda self: None
        try:
            app = create_api(self.store, self.worker, load_registry(), dictionary_root=self.path / "dictionary", claude=lambda: None)
        finally:
            ag.Agent.start = start
        self.agent = app.state.agent
        if not background:
            self.agent.wake = lambda: None
        else:
            self.agent.wait_s = 0.02
        self.api = TestClient(app)

    def post(self, url, body=None, ok=True):
        r = self.api.post(f"/api/investigations{url}", json=body or {})
        assert r.is_success == ok, r.text
        return r.json()

    def read(self, i):
        return self.api.get(f"/api/investigations/{i}").json()

    def go(self, i, until=lambda v: False, most=2000):
        """Runs the loop until it waits, pauses or ends."""
        for _ in range(most):
            self.agent.tick(i)
            v = self.store.get_investigation(i)
            if v.status != "running" or until(self.store.list_steps(i)):
                return self.read(i)
            time.sleep(0.002)
        raise AssertionError("the investigation does not get anywhere")

    def start(self, answer=None, **limits):
        """Set up with the rule, and run until the first round waits."""
        i = self.post("", {"question": "Why does it say this?"})["id"]
        self.post(f"/{i}/setup", self.setup(answer, **limits))
        return i

    def setup(self, answer=None, **limits):
        return {"prompt": PROMPT, "answer": answer or self.top(), "load": LOAD, "criterion": "A feature the answer needs.", "limits": limits, "fits_question": True}

    def top(self):
        if not hasattr(self, "_top"):
            e = self.api.post("/api/experiments", json={"prompt": PROMPT, "load": LOAD}).json()["id"]
            j = self.api.post(f"/api/experiments/{e}/jobs", json={"params": {"kind": "generate", "prompt": PROMPT}}).json()["job_id"]
            while self.api.get(f"/api/jobs/{j}").json()["status"] != "succeeded":
                time.sleep(0.002)
            self._top = self.api.get(f"/api/jobs/{j}/result").json()["next_token_top_k"][0]["token"]
        return self._top

    def approve(self, v, n=None, ok=True):
        plans = v["waiting"]["plans"][:n]
        return self.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "approve": {p["id"]: p["fingerprint"] for p in plans}}, ok)

    def busy(self, i):
        inv = self.store.get_investigation(i)
        return [j for j in self.agent.jobs(inv) if self.agent.refresh(j).status in ag.BUSY]


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


def verdicts_as(w, monkeypatch, *ids):
    """The pretend model's results are not realistic, so these tests say what each finished test shows."""
    seen, real = {}, w.agent.plans.view

    def view(plan):
        v = real(plan)
        if v["state"] == "done":
            i = seen.setdefault(plan.id, len(seen))
            v["verdict"] = {**(v["verdict"] or {}), "id": ids[min(i, len(ids) - 1)], "label": ids[min(i, len(ids) - 1)], "reasons": ["r"], "checks": [],
                            "conclusion": "c", "rival": "x", "against_graph": None}
        return v
    monkeypatch.setattr(w.agent.plans, "view", view)


# --- the loop with the simple rule -------------------------------------------------------------------


def test_it_takes_the_first_steps_itself_and_waits_with_every_prediction_visible(w):
    i = w.start()
    v = w.go(i)
    assert v["status"] == "waiting" and v["waiting"]["kind"] == "round"
    assert [s["data"]["actions"][0]["do"] for s in v["steps"] if s["kind"] == "choice"] == ["prompt", "graph", "circuit", "suggest", "test"]
    plans = v["waiting"]["plans"]
    assert 1 <= len(plans) <= ag.ROUND and all(p["spec"]["prediction"]["text"] and p["state"] == "suggested" for p in plans)
    assert v["used"]["tests"] == 0 and v["used"]["jobs"] == 4 and v["used"]["questions"] == 0
    e = w.api.get(f"/api/experiments/{v['experiment_id']}").json()["experiment"]
    assert e["investigation_id"] == i and e["title"].startswith("Agent:")


def test_a_whole_investigation_ends_with_a_report_of_every_test(w, monkeypatch):
    verdicts_as(w, monkeypatch, "not_supported", "inconclusive", "not_supported", "invalid")
    v = w.go(w.start())
    w.approve(v, 3)
    v = w.go(v["id"])
    while v["status"] == "waiting":
        w.approve(v)
        v = w.go(v["id"])
    assert v["status"] == "finished" and v["conclusion"]["kind"] == "none"
    assert v["conclusion"]["ended"] == "The last 4 tests supported nothing." and v["conclusion"]["tests"] >= 4
    assert any("You left it out" in s["data"].get("why", "") for s in v["steps"] if s["kind"] == "skipped")
    r = w.api.get(f"/api/investigations/{v['id']}/report")
    assert r.status_code == 200 and all(f'id="{t["ref"]}"' in r.text for t in v["tests"])
    assert "What we do not know" in r.text and "Written by Claude" not in r.text
    assert w.api.get(f"/api/investigations/{v['id']}/report?format=md").status_code == 200


def test_a_supported_result_is_checked_on_prompts_the_user_approves(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    monkeypatch.setattr(w.agent.plans, "across", lambda plan, ids: carried.append(ids))
    carried = []
    v = w.go(w.start())
    w.approve(v)
    v = w.go(v["id"])
    assert v["waiting"]["kind"] == "prompts" and v["waiting"]["prompts"] == []
    step = v["waiting"]["step"]
    w.post(f"/{v['id']}/decide", {"step": step, "prompts": OTHERS[:4]}, ok=False)  # too few
    w.post(f"/{v['id']}/decide", {"step": step, "prompts": [*OTHERS, OTHERS[0], PROMPT, " "]})
    v = w.go(v["id"], until=lambda steps: carried)
    assert len(carried[0]) == 5 and v["used"]["prompts"] == 6


def test_skipping_that_check_ends_with_found_on_this_prompt_only(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    v = w.go(w.start())
    w.approve(v)
    v = w.go(v["id"])
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "skip": True})
    v = w.go(v["id"])
    assert v["status"] == "finished" and v["conclusion"]["kind"] == "found"
    assert any("holds on other prompts" in x for x in v["unknowns"])


def test_nothing_is_said_about_prompts_where_the_feature_could_not_be_switched_off(w, monkeypatch):
    """The fifth failure of "too strong" (ADR-013): "The result does not carry over to them", although nothing was measured there."""
    from aimd.api.plan_routes import PlanSupport
    verdicts_as(w, monkeypatch, "supported")
    monkeypatch.setattr(PlanSupport, "_places", lambda self, *a: [])
    v = w.go(w.start())
    w.approve(v)
    v = w.go(v["id"])
    while v["waiting"]:  # for more tests, or for the prompts of the next supported one
        if v["waiting"]["kind"] == "prompts":
            w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "prompts": OTHERS})
        else:
            w.approve(v)
        v = w.go(v["id"])
    said = next(x for x in v["unknowns"] if "holds on other prompts" in x)
    assert "it was not tested." in said and "is in none of the 5 graphs of these prompts" in said and said.endswith("It was not measured on them.")  # the feature: other tests may have used these prompts
    assert not any(x in w.api.get(f"/api/investigations/{v['id']}/report").text for x in ("carry over", "may not hold"))


def test_another_answer_than_expected_is_reported_first(w):
    v = w.go(w.start(answer=" Atlantis"))
    assert v["waiting"]["kind"] == "wrong_answer" and v["waiting"]["expected_token_id"] is None and v["used"]["jobs"] == 1
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "do": "expected"}, ok=False)
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "do": "stop"})
    v = w.go(v["id"])
    assert v["status"] == "finished" and v["conclusion"]["kind"] == "not_enough" and v["used"]["jobs"] == 1


def test_explaining_the_models_own_answer_instead_goes_on(w):
    v = w.go(w.start(answer=" Atlantis"))
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "do": "model"})
    assert w.go(v["id"])["waiting"]["kind"] == "round"


# --- limits ------------------------------------------------------------------------------------------


def test_a_test_is_only_offered_when_all_its_runs_fit(w):
    v = w.go(w.start(jobs=6))  # 4 are used by the first steps
    plans = v["waiting"]["plans"] if v["waiting"] else []
    assert sum(len(p["spec"]["tests"]) + len(p["spec"]["confirm"]) for p in plans) <= 2


def test_the_limit_of_tests_ends_it(w, monkeypatch):
    verdicts_as(w, monkeypatch, "partial")
    v = w.go(w.start(tests=1))
    assert len(v["waiting"]["plans"]) == 1
    w.approve(v)
    v = w.go(v["id"])
    assert v["status"] == "finished" and v["used"]["tests"] == 1 and "limit of 1 tests" in v["conclusion"]["ended"]


def rounds(v):
    return [len(s["data"]["actions"]) for s in v["steps"] if s["kind"] == "choice" and s["data"]["actions"][0]["do"] == "test"]


def test_the_last_test_is_kept_for_the_check_on_other_prompts(w, monkeypatch):
    """The Italy question: the supported test came among the last ones, and no test was left for the check."""
    verdicts_as(w, monkeypatch, "partial", "partial", "supported")
    carried = []
    monkeypatch.setattr(w.agent.plans, "across", lambda plan, ids: carried.append(ids))
    v = w.go(w.start(tests=4))
    assert len(v["waiting"]["plans"]) == 3
    w.approve(v)
    v = w.go(v["id"])
    assert v["used"]["tests"] == 3 and v["waiting"]["kind"] == "prompts"
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "prompts": OTHERS})
    w.go(v["id"], until=lambda steps: carried)
    assert len(carried[0]) == 5


def test_the_kept_test_is_used_when_there_is_nothing_to_check(w, monkeypatch):
    verdicts_as(w, monkeypatch, "partial")
    v = w.go(w.start(tests=4))
    while v["status"] == "waiting":
        w.approve(v)
        v = w.go(v["id"])
    assert rounds(v) == [3, 1] and v["used"]["tests"] == 4 and "limit of 4 tests" in v["conclusion"]["ended"]


def test_no_test_is_kept_when_that_check_is_impossible(w, monkeypatch):
    for limits in ({"prompts": 5}, {"jobs": 18}):  # the question itself uses 1 prompt; 4 jobs are used by the first steps
        v = w.go(w.start(tests=4, **limits))
        assert len(v["waiting"]["plans"]) == 4
    v = w.go(w.start(tests=8))
    assert len(v["waiting"]["plans"]) == ag.ROUND  # far from the limit nothing changes
    inv, steps = w.store.get_investigation(v["id"]), w.store.list_steps(v["id"])
    links = [p for p in w.store.list_plans(inv.experiment_id) if p.spec.template == "contributes"][:2]
    assert len(links) == 2
    monkeypatch.setattr(w.agent, "_room", lambda *a: {"tests": 2, "jobs": 60, "seconds": 3600, "prompts": 9, "questions": 0})
    options = [{"id": f"RUN{n}", "action": {"do": "test", "plan_id": p.id}} for n, p in enumerate(links)]
    assert len(w.agent._pick_tests(inv, steps, options, ["RUN0", "RUN1"])) == 2  # links between features are not checked on other prompts


def test_a_job_that_passes_the_time_limit_is_stopped_and_the_report_follows(w):
    i = w.start(minutes=1)
    w.runtime.delay_s = 5
    w.go(i, until=lambda steps: ag.last(steps, "started"))
    real = w.agent.used
    w.agent.used = lambda inv, steps: {**real(inv, steps), "minutes": 1.0}
    v = w.go(i)
    assert v["status"] == "finished" and "1 minutes of worker time" in v["conclusion"]["ended"]
    w.runtime.delay_s = 0
    wait_quiet(w, i)


def wait_quiet(w, i):
    end = time.monotonic() + 10
    while w.busy(i):
        w.agent._sweep(i)
        assert time.monotonic() < end, "a job is still running"
        time.sleep(0.01)


# --- stop and restart ---------------------------------------------------------------------------------


def test_stop_leaves_nothing_running_and_starts_nothing_later(w):
    v = w.go(w.start())
    w.approve(v)
    w.runtime.delay_s = 20
    w.go(v["id"], until=lambda steps: ag.last(steps, "started", what="test"))
    s = w.post(f"/{v['id']}/stop")
    assert s["status"] == "stopped" and s["conclusion"]["kind"] == "not_enough"
    w.runtime.delay_s = 0
    wait_quiet(w, v["id"])
    n = len(w.agent.jobs(w.store.get_investigation(v["id"])))
    for _ in range(5):
        w.read(v["id"])  # reading a plan is what starts second runs
        w.agent.tick(v["id"])
    assert len(w.agent.jobs(w.store.get_investigation(v["id"]))) == n
    w.post(f"/{v['id']}/stop", ok=False)
    w.post(f"/{v['id']}/continue", ok=False)


def test_a_test_that_was_stopped_does_not_count_as_finished(w, monkeypatch):
    v = w.go(w.start())
    w.approve(v)
    w.runtime.delay_s = 20
    w.go(v["id"], until=lambda steps: ag.last(steps, "started", what="test"))
    cancel = w.agent.cancel

    def and_wait(job_id):  # the job has really ended before the conclusion is written
        out = cancel(job_id)
        w.runtime.delay_s = 0
        wait_quiet(w, v["id"])
        return out

    monkeypatch.setattr(w.agent, "cancel", and_wait)
    end = w.post(f"/{v['id']}/stop")["conclusion"]
    assert (end["kind"], end["tests"], end["single"], end["verdicts"]) == ("not_enough", 0, 0, {})


def test_a_second_run_that_was_due_does_not_start_after_stop(w, monkeypatch):
    from aimd.api import verdicts

    monkeypatch.setattr(verdicts, "wants_confirmation", lambda spec, results: True)
    v = w.go(w.start())
    w.runtime.delay_s = 20  # so that nobody reads the plan after its first run and before the stop
    w.approve(v, 1)
    w.go(v["id"], until=lambda steps: ag.last(steps, "started", what="test"))
    plan = w.store.get_plan(v["waiting"]["plans"][0]["id"])
    while any(w.agent.refresh(w.store.get_job(j)).status in ag.BUSY for j in plan.job_ids):
        time.sleep(0.002)
    s = w.post(f"/{v['id']}/stop")
    assert s["tests"][0]["message"] == "It was stopped before its second run." and not any(s["tests"][0]["confirm_job_ids"])
    again = w.api.post(f"/api/plans/{plan.id}/approve", json={"fingerprint": plan.fingerprint})  # by hand it can still be finished
    assert again.status_code == 202 and any(again.json()["confirm_job_ids"])


def test_no_job_runs_twice_wherever_the_api_is_killed(w, monkeypatch):
    """Every write to the record is a place where it can die. Each time a new API goes on from the saved data."""
    class Killed(BaseException):
        pass

    def fragile(real, left):
        def add(*a, **kw):
            out = real(*a, **kw)
            left[0] -= 1
            if left[0] == 0:
                raise Killed
            return out
        return add

    i, kills = w.start(tests=3), 0
    for _ in range(70):
        w.open()
        left = [1]
        monkeypatch.setattr(w.store, "add_step", fragile(w.store.add_step, left))
        try:
            v = w.go(i)
        except Killed:
            kills += 1
            continue
        if v["status"] != "waiting":
            break
        if v["waiting"]["kind"] == "round":
            left[0] = 10**6
            w.approve(v)
        else:
            left[0] = 10**6
            w.post(f"/{i}/decide", {"step": v["waiting"]["step"], "skip": True})
    assert v["status"] == "finished" and kills > 15
    jobs = w.agent.jobs(w.store.get_investigation(i))
    assert [sum(j.job_type.value == k for j in jobs) for k in ("generate", "attribute", "circuit")] == [1, 1, 1]
    mine = [j for t in v["tests"] for j in [*t["job_ids"], *t["confirm_job_ids"]] if j]
    assert sorted(mine) == sorted(j.job_id for j in jobs if j.job_type.value == "intervene")


def test_a_job_started_just_before_a_crash_is_found_again(w, monkeypatch):
    i = w.start()
    real = w.store.add_step

    def add(inv, kind, data):
        if kind == "started":
            raise SystemExit
        return real(inv, kind, data)
    monkeypatch.setattr(w.store, "add_step", add)
    with pytest.raises(SystemExit):
        w.go(i)
    w.open()
    w.go(i)
    assert sum(j.job_type.value == "generate" for j in w.agent.jobs(w.store.get_investigation(i))) == 1


def until(true, seconds=20):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "nothing happened"
        time.sleep(0.02)


def test_two_copies_of_the_api_do_not_both_drive_it_and_a_restarted_one_goes_on(w):
    i = w.start()
    w.runtime.delay_s = 0.2
    w.open(background=True)  # was "running" in the saved data, so it goes on by itself
    first = w.agent
    until(lambda: ag.last(w.store.list_steps(i), "started"))
    w.open(background=True)
    until(lambda: w.agent.elsewhere)
    until(lambda: w.read(i)["status"] == "waiting")
    assert len(w.agent.jobs(w.store.get_investigation(i))) == 4
    assert [s.kind for s in w.store.list_steps(i)].count("choice") == 5
    until(lambda: first.thread is None and w.agent.thread is None)  # nothing left to do, so nothing keeps running


# --- failures ----------------------------------------------------------------------------------------


def fail_jobs(w, monkeypatch, kind, code, times):
    """The next jobs of this kind fail this way."""
    real, left = w.agent.refresh, [times]
    failed = {}

    def refresh(job):
        job = real(job)
        if job.job_type.value == kind and job.job_id not in failed and left[0] > 0 and job.status not in ag.BUSY:
            left[0] -= 1
            failed[job.job_id] = True
        if failed.get(job.job_id):
            return job.model_copy(update={"status": JobStatus.failed, "error": JobError(code=code, message="it broke", hint="do this")})
        failed.setdefault(job.job_id, False) if job.status not in ag.BUSY else None
        return job
    monkeypatch.setattr(w.agent, "refresh", refresh)


def test_a_job_lost_by_a_restarted_worker_runs_once_more_and_then_it_pauses(w, monkeypatch):
    fail_jobs(w, monkeypatch, "attribute", ErrorCode.worker_lost_job, 1)
    v = w.go(w.start())
    assert v["status"] == "waiting" and sum(s["kind"] == "retry" for s in v["steps"]) == 1


def test_it_pauses_after_the_second_loss_and_continue_tries_again(w, monkeypatch):
    fail_jobs(w, monkeypatch, "attribute", ErrorCode.worker_lost_job, 2)
    v = w.go(w.start())
    assert v["status"] == "paused" and v["message"] == "it broke"
    w.post(f"/{v['id']}/continue")
    assert w.go(v["id"])["status"] == "waiting"


def test_a_result_that_cannot_be_read_for_a_moment_does_not_stop_it(w, monkeypatch):
    v = w.go(w.start(tests=1))
    w.approve(v, 1)
    real, broken = w.agent.plans.view, []

    def view(plan, *args, **kw):
        out = real(plan, *args, **kw)
        if out["state"] == "done" and not broken:
            broken.append(plan.id)
            return {**out, "state": "failed", "verdict": None, "message": "A result of this experiment could not be read."}
        return out
    monkeypatch.setattr(w.agent.plans, "view", view)
    v = w.go(v["id"])
    assert broken and v["status"] != "paused" and [s["kind"] for s in v["steps"]].count("retry") == 1
    assert v["tests"][0]["verdict"] is not None


def test_out_of_memory_is_not_retried_by_itself(w, monkeypatch):
    fail_jobs(w, monkeypatch, "attribute", ErrorCode.out_of_memory, 1)
    v = w.go(w.start())
    assert v["status"] == "paused" and v["hint"] == "do this" and not any(s["kind"] == "retry" for s in v["steps"])


def test_an_unreachable_worker_is_waited_for_and_then_it_pauses(w, monkeypatch):
    from aimd.api.errors import worker_unavailable

    i = w.start()

    def down():
        raise worker_unavailable()
    w.go(i, until=lambda steps: ag.last(steps, "started"))
    ping = w.agent.ping
    w.agent.ping = down
    w.agent.tick(i)
    assert w.read(i)["status"] == "running" and w.read(i)["worker_down"]
    monkeypatch.setattr(ag, "WORKER_WAIT_S", 0)
    time.sleep(0.02)
    w.agent.tick(i)
    assert w.read(i)["status"] == "paused"
    w.agent.ping = ping
    w.post(f"/{i}/continue")
    assert w.go(i)["status"] == "waiting"


def test_an_old_click_or_an_unknown_test_changes_nothing(w):
    v = w.go(w.start())
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"] - 1, "approve": {}}, ok=False)
    w.post(f"/{v['id']}/decide", {"step": v["waiting"]["step"], "approve": {"other": "x"}}, ok=False)
    w.post(f"/{v['id']}/setup", w.setup(), ok=False)
    assert w.read(v["id"])["status"] == "waiting"


def test_a_plan_changed_after_it_was_approved_is_not_run(w):
    v = w.go(w.start())
    p = v["waiting"]["plans"][0]
    w.approve(v, 1)
    assert w.api.patch(f"/api/plans/{p['id']}", json={"min_change": 0.2}).status_code == 200
    v = w.go(v["id"], until=lambda steps: ag.last(steps, "skipped"))
    assert any("changed after you approved" in s["data"].get("why", "") for s in v["steps"])


def test_an_investigation_can_be_deleted_only_after_it_ended_and_its_experiment_stays(w):
    v = w.go(w.start())
    assert w.api.delete(f"/api/investigations/{v['id']}").status_code == 409
    w.post(f"/{v['id']}/stop")
    assert w.api.delete(f"/api/investigations/{v['id']}").status_code == 204
    assert w.api.get(f"/api/investigations/{v['id']}").status_code == 404
    assert w.api.get(f"/api/experiments/{v['experiment_id']}").status_code == 200


def test_replay_repeats_the_choices_without_claude_and_compares(w, monkeypatch):
    verdicts_as(w, monkeypatch, "not_supported")
    v = w.go(w.start(tests=2))
    w.approve(v, 1)
    v = w.go(v["id"])
    while v["status"] == "waiting":
        w.approve(v)
        v = w.go(v["id"])
    r = w.go(w.post(f"/{v['id']}/replay")["id"])
    while r["status"] == "waiting":
        w.approve(r)
        r = w.go(r["id"])
    assert r["status"] == "finished" and len(r["compared"]) == len(v["tests"]) and all(x["same"] for x in r["compared"])
    assert "Compared with the first run" in w.api.get(f"/api/investigations/{r['id']}/report").text


def test_the_same_test_is_recognised_when_another_gpu_rounds_differently(w):
    v = w.go(w.start())
    plan = next(p for p in w.agent.store.list_plans(v["experiment_id"]) if p.spec.tests[0].params.interventions)

    def held(value, feature=7):
        p = plan.model_copy(deep=True)
        first = p.spec.tests[0].params.interventions[0]
        p.spec.tests[0].params.interventions = [first, first.model_copy(update={"op": "set", "value": value, "feature": feature})]
        return p

    assert round(5.0004999, 3) != round(5.0005001, 3)
    assert ag.same_elsewhere(held(5.0004999), held(5.0005001))
    assert not ag.same_elsewhere(held(5.0), held(5.1))
    assert not ag.same_elsewhere(held(5.0), held(5.0, feature=8))
    other = held(5.0)  # the same change, but it measures another feature
    other.spec.tests[0].params.watch = [FeatureSite(layer=0, position=1, feature=99)]
    assert not ag.same_elsewhere(held(5.0), other)


# --- Claude ------------------------------------------------------------------------------------------


def proposal(w, **kw):
    return {"prompt": PROMPT, "answer": w.top(), "model": "M1", "criterion": "A feature the answer needs.", "note": "", **kw}


def pick(*starts, **kw):
    def answer(schema):
        ids = schema["properties"]["choices"]["items"]["enum"]
        chosen = [x for s in starts for x in ids if x.startswith(s)]
        return {"choices": chosen, "reason": "It could prove the idea wrong.", "open_question": "Is it needed?", "if_true": "It is.",
                "if_false": "It is not.", "text": "", "prompts": [], **kw}
    return answer


GOOD = {"answer": ["The test speaks for this feature [T1]."], "explanation": ["The model gave its answer [P1]."]}


def with_claude(w, monkeypatch, *answers, **start):
    c = Claude(proposal(w), *answers)
    monkeypatch.setattr(llm, "ask", c.ask)
    i = w.post("", {"question": "Why does it say this?", "use_claude": True, "consent": True, **start})["id"]
    v = w.go(i)
    assert v["waiting"]["kind"] == "setup"
    w.post(f"/{i}/setup", {k: v["waiting"]["setup"][k] for k in ("prompt", "answer", "load", "criterion", "limits")} | {"fits_question": True})
    return c, i


def test_nothing_is_sent_without_consent(w, monkeypatch):
    c = Claude()
    monkeypatch.setattr(llm, "ask", c.ask)
    w.post("", {"question": "Why does it say this?", "use_claude": True}, ok=False)
    w.go(w.start())
    assert c.sent == [] and w.api.get("/api/investigations").json()["investigations"][0]["chooser"] == "rule"


def test_claude_proposes_chooses_and_writes_and_everything_sent_is_saved(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    c, i = with_claude(w, monkeypatch, pick("RUN1"), pick("FINISH"), GOOD)
    v = w.go(i)
    assert v["waiting"]["kind"] == "round" and len(v["waiting"]["plans"]) >= 1
    choice = [s for s in v["steps"] if s["kind"] == "choice"][-1]["data"]
    assert choice["by"] == "claude" and choice["model"] == cl.MODEL and choice["if_false"] == "It is not."
    w.approve(v)
    v = w.go(i)
    assert v["status"] == "finished" and v["used"]["questions"] == 4
    asked = [s["data"]["prompt"] for s in v["steps"] if s["kind"] == "asked"]
    assert asked == [p for _, p, _ in c.sent] and [s for s in v["steps"] if s["kind"] == "consent"]
    r = w.api.get(f"/api/investigations/{i}/report").text
    assert "Written by Claude, not measured" in r and '<a href="#T1">T1: supported</a>' in r


def test_an_unusable_choice_is_asked_for_once_more_then_it_pauses(w, monkeypatch):
    bad = pick("RUN1", choices=["RUN99"])
    c, i = with_claude(w, monkeypatch, bad, pick("RUN1"))
    assert w.go(i)["waiting"]["kind"] == "round" and "could not be used" in c.sent[-1][1]
    c, i = with_claude(w, monkeypatch, bad, RuntimeError("the agent: the model declined to answer"), pick("RUN1"))
    assert w.go(i)["status"] == "paused"
    w.post(f"/{i}/continue")
    assert w.go(i)["status"] == "waiting"


def test_a_usage_limit_pauses_at_once(w, monkeypatch):
    c, i = with_claude(w, monkeypatch, RuntimeError("Claude Code failed: usage limit reached"))
    v = w.go(i)
    assert v["status"] == "paused" and "Claude could not be reached" in v["message"] and len(c.sent) == 2


def test_a_text_that_breaks_the_rules_twice_is_left_out_and_the_report_says_so(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    bad = {"answer": ["It fell by 30 points [T1]."], "explanation": []}
    c, i = with_claude(w, monkeypatch, pick("RUN1"), pick("FINISH"), bad, bad)
    w.approve(w.go(i))
    v = w.go(i)
    assert v["status"] == "finished" and any("left out" in x and "30" in x for x in v["unknowns"])
    assert "It fell by" not in w.api.get(f"/api/investigations/{i}/report").text


def test_claude_can_lower_the_conclusion_but_not_raise_it(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    c, i = with_claude(w, monkeypatch, pick("RUN1"), pick("NOT_ENOUGH"), GOOD)
    w.approve(w.go(i))
    assert w.go(i)["conclusion"]["kind"] == "not_enough"
    verdicts_as(w, monkeypatch, "not_supported")
    c, i = with_claude(w, monkeypatch, pick("RUN1"), pick("FINISH"), GOOD)
    w.approve(w.go(i))
    assert w.go(i)["conclusion"]["kind"] == "none"


def test_other_saved_prompts_are_not_sent_unless_allowed(w, monkeypatch):
    secret = "The capital of Secretland is"
    for allowed in (False, True):
        c, i = with_claude(w, monkeypatch, pick("NOT_ENOUGH"), share_saved=allowed)
        real = w.agent.plans.save

        def save(e, job_id):
            notes = real(e, job_id)
            p = w.store.list_plans(e.id)[0]
            other = w.api.post("/api/experiments", json={"prompt": secret, "load": LOAD}).json()["id"]
            spec = p.spec.model_copy(update={"hypothesis": f"Like {secret}", "source_experiment_id": other})
            w.store.edit_plan(p.id, spec, "f", "k")
            return notes
        monkeypatch.setattr(w.agent.plans, "save", save)
        w.go(i)
        monkeypatch.setattr(w.agent.plans, "save", real)
        assert any(secret in p for _, p, _ in c.sent) == allowed


def test_stop_works_while_claude_is_thinking(w, monkeypatch):
    gate, reached = threading.Event(), threading.Event()

    def slow(schema):
        reached.set()
        gate.wait(60)
        return pick("RUN1")(schema)
    c, i = with_claude(w, monkeypatch, slow)
    t = threading.Thread(target=lambda: w.go(i))
    t.start()
    assert reached.wait(60)
    assert w.post(f"/{i}/stop")["status"] == "stopped"
    gate.set()
    t.join(10)
    assert w.read(i)["status"] == "stopped" and w.read(i)["waiting"] is None


def test_a_check_that_finds_the_feature_nowhere_is_told_to_claude_and_stands_in_the_report(w, monkeypatch):
    from aimd.api.errors import ApiError

    verdicts_as(w, monkeypatch, "supported")

    def nowhere(plan, ids):
        raise ApiError(400, ErrorCode.invalid_request, "None of these prompts has this feature.")
    monkeypatch.setattr(w.agent.plans, "across", nowhere)
    c, i = with_claude(w, monkeypatch, lambda schema: pick()(schema) | {"choices": pick("RUN")(schema)["choices"][:4]},
                     lambda schema: pick()(schema) | {"choices": pick("PROMPTS")(schema)["choices"][:1], "prompts": OTHERS}, pick("FINISH"), GOOD)
    w.approve(w.go(i))
    v = w.go(i)
    assert v["waiting"]["kind"] == "prompts" and v["waiting"]["prompts"] == OTHERS
    w.post(f"/{i}/decide", {"step": v["waiting"]["step"], "prompts": OTHERS})
    v = w.go(i)
    assert v["status"] == "finished" and "Outcome: None of these prompts has this feature." in c.sent[-2][1]
    assert any("None of these prompts has this feature." in x for x in v["unknowns"])


def test_claude_can_ask_the_user_and_sees_the_answer(w, monkeypatch):
    c, i = with_claude(w, monkeypatch, pick("ASK", text="Which word matters?"), pick("NOT_ENOUGH"))
    v = w.go(i)
    assert v["waiting"] == {"kind": "question", "step": v["waiting"]["step"], "text": "Which word matters?"}
    w.post(f"/{i}/decide", {"step": v["waiting"]["step"], "answer": "The country."})
    w.go(i)
    assert "The user answered: The country." in c.sent[-1][1]


REFS = {"T1": "x", "P1": "y", "L3:45": "z"}


@pytest.mark.parametrize("text, why", [
    ("The feature matters [T1].", None),
    ("It is needed [T1, L3:45].", None),
    ('For "Room 12 is" it answers this way [P1].', None),
    ("The run at half strength agreed [T1].", None),
    ("It matters.", "no reference"),
    ("It fell a lot [T9].", "[T9]"),
    ("It fell by 31.2 points [T1].", "31.2"),
    ("Feature L3:45 matters [T1].", "number"),
    ("It lost ninety percent [T1].", "ninety"),
    ("Three features matter [T1].", "Three"),
])
def test_what_claude_may_write(text, why):
    got = cl.check_text([text], REFS, ["Room 12 is"])
    assert got is None if why is None else why in got


def test_every_sentence_needs_its_own_reference():
    assert cl.split_sentences(["It fell. [T1] It rose [T2]. Then nothing."]) == ["It fell [T1].", "It rose [T2].", "Then nothing."]


def test_the_words_of_the_conclusion_come_from_the_verdicts():
    def t(i, verdict, template="needed"):
        return {"id": f"T{i}", "view": {"verdict": {"id": verdict} if verdict else None, "spec": {"template": template}}}
    assert ag.conclude([])["kind"] == "not_enough"
    assert ag.conclude([t(1, "partial"), t(2, "invalid")])["kind"] == "lead"
    tried = ag.conclude([t(1, "supported"), t(2, "partial", "across")])
    assert tried["kind"] == "found" and "(T2) did not show that it holds there" in tried["text"]
    assert "It was not tested on other prompts." in ag.conclude([t(1, "supported")])["text"]
    assert ag.conclude([t(1, "supported"), t(2, "supported", "across")])["kind"] == "repeated"
    assert ag.conclude([t(i, "not_supported") for i in range(8)])["luck"] == 30


def test_the_conclusion_names_the_prompt_and_the_answer_not_the_question():
    from aimd.contracts import InvestigationSetup
    s = InvestigationSetup(prompt="The capital of Italy is", answer=" Rome", load=LOAD, criterion="x")

    def t(i, template, *features, verdict="supported"):
        return {"id": f"T{i}", "view": {"verdict": {"id": verdict}, "spec": {"template": template, "features": [
            {"layer": 22, "feature": f} for f in features]}}}
    found = ag.conclude([t(1, "needed", 5), t(2, "direct", 5), t(3, "together", 6, 7), t(4, "needed", 8, verdict="partial")], setup=s)["text"]
    assert found.startswith('On the prompt "The capital of Italy is", the answer " Rome" depends on L22:5 (T1; T2), and on L22:6 with L22:7 (T3). ')
    again = ag.conclude([t(1, "needed", 5), t(2, "across", 5)], setup=s)["text"]
    assert "depends on L22:5 (T1). On most of the other prompts chosen before the test, switching the same feature off also lowered" in again
    # A pair says nothing new when one of the two was already enough alone, and a test on other prompts names what it did not cover.
    pair = ag.conclude([t(1, "needed", 5), t(2, "together", 5, 6), t(3, "across", 5, verdict="not_supported")], setup=s)["text"]
    assert "depends on L22:5 (T1). T1, T2 were supported" in pair and "No such test was run for T2." in pair
    assert "adds no finding: it changed a feature that" in pair
    both = ag.conclude([t(1, "needed", 5), t(2, "needed", 6), t(3, "together", 5, 6)], setup=s)["text"]
    assert "T3 adds no finding: both of its features were already supported by themselves." in both and "it changed a feature" not in both
    for none in ([], [t(1, "needed", 5, verdict="not_supported")]):
        assert "depends on" not in ag.conclude(none, setup=s)["text"]


def test_a_question_that_the_tests_do_not_fit_is_not_answered(w):
    i = w.post("", {"question": "Why does it refuse?"})["id"]
    setup = w.setup()
    r = w.post(f"/{i}/setup", {k: v for k, v in setup.items() if k != "fits_question"}, ok=False)
    assert "answer your question" in str(r)
    w.agent.fits = lambda load: pytest.fail("nothing runs, so no worker is needed")
    w.post(f"/{i}/setup", setup | {"fits_question": False, "unattended": True, "other_prompts": OTHERS})
    v = w.go(i)
    assert v["status"] == "finished" and v["conclusion"]["kind"] == "not_enough" and v["used"]["jobs"] == 0 and v["tests"] == []
    assert v["conclusion"]["ended"].startswith("You said")
    assert "Would finding what this answer depends on answer the question?" in w.api.get(f"/api/investigations/{i}/report").text


def test_a_link_between_features_is_not_an_answer():
    def t(i, verdict, template):
        return {"id": f"T{i}", "view": {"verdict": {"id": verdict}, "spec": {"template": template}}}
    link = t(1, "supported", "contributes")
    alone = ag.conclude([link])
    assert alone["kind"] == "lead" and alone["text"].startswith("T1 was supported, but only for a link") and "partially" not in alone["text"]
    both = ag.conclude([link, t(2, "partial", "circuit"), t(3, "not_supported", "needed")])
    assert both["kind"] == "lead" and "T2 was partially supported" in both["text"]
    for template in ("needed", "together", "direct"):
        found = ag.conclude([link, t(2, "supported", template)])
        assert found["kind"] == "found" and found["text"].startswith("T2 was supported on this prompt.") and "T1 was also supported" in found["text"]


def test_a_link_test_that_also_moved_the_answer_is_a_hint():
    def t(i, verdict, template, feature, moved, fixed):
        return {"id": f"T{i}", "view": {"verdict": {"id": verdict}, "outcome": {"answer": {"before": 0.749, "moved": moved, "fixed": fixed}},
                                        "spec": {"template": template, "features": [{"layer": 25, "feature": feature}]}}}
    big = ag.conclude([t(1, "partial", "contributes", 88430, -0.491, -0.527)])
    assert big["kind"] == "lead" and "In T1, switching off L25:88430 also lowered the answer by 49.1 of its 74.9 points" in big["text"] and "not a finding" in big["text"]
    known = ag.conclude([t(1, "partial", "contributes", 5, -0.281, -0.3), t(2, "not_supported", "direct", 5, -0.281, -0.3)])["text"]
    assert "T2 ran the same change to test whether it acts directly: not supported." in known and "hint to test" not in known
    for quiet in ([t(1, "partial", "contributes", 5, -0.061, -0.01)],  # in one attention mode only
                  [t(1, "partial", "contributes", 5, -0.2, -0.2), t(2, "supported", "needed", 5, -0.2, -0.2)]):  # already a finding
        assert "also lowered" not in ag.conclude(quiet)["text"]


def test_a_fall_that_failed_only_on_acting_directly_is_in_the_conclusion():
    def t(i, verdict, template, feature, stays):
        parts = [{"part": "effect", "text": '" x" falls by at least 5 points', "met": True, "measured": "-8.2 points"},
                 {"part": "extra", "text": "At least half of the effect stays when the later features are held", "met": stays, "measured": "-3.6 points with them held"}]
        return {"id": f"T{i}", "view": {"verdict": {"id": verdict}, "outcome": {"parts": parts, "answer": {"before": 0.8, "moved": -0.082, "fixed": -0.095}},
                                        "spec": {"template": template, "features": [{"layer": 24, "feature": feature}]}}}
    text = ag.conclude([t(1, "not_supported", "direct", 7, False)])["text"]
    assert "when L24:7 was switched off, the answer fell by the predicted size" in text and "at least half of the effect stays" in text and "the verdict is not supported" in text
    assert "did not come true" not in ag.conclude([t(1, "not_supported", "direct", 7, False), t(2, "supported", "needed", 7, True)])["text"]  # already a finding


def test_the_schemas_use_only_what_structured_outputs_allow(w):
    f = cl.Facts("q", ag.InvestigationSetup.model_validate(w.setup()), [], None, None, None, [])
    for q in (cl.setup_question("q", ["a"]), cl.choice_question(f, [{"id": "FINISH", "text": "x"}]), cl.text_question(f, {"label": "a", "text": "b"})):
        s = json.dumps(q.schema)
        assert not any(k in s for k in ('"minimum"', '"maximum"', '"maxItems"', '"oneOf"', '"minLength"')) and q.schema["additionalProperties"] is False
        assert set(q.schema["required"]) == set(q.schema["properties"])


def test_claude_can_have_a_feature_described_and_only_public_texts_are_sent(w, monkeypatch):
    from types import SimpleNamespace

    states = iter(["running", "ready"])
    calls = []
    w.agent.features = SimpleNamespace(
        can_describe=lambda *at: True, cancel=lambda *a: None,
        collect=lambda *at: calls.append("collect") or "job",
        collected=lambda *at: {"status": next(states)},
        describe=lambda *at: calls.append("describe") or {"label": "Capital cities", "id": "l1"},
        test=lambda *at: calls.append(at[-1]) or {"status": "not_confirmed"})
    first = lambda schema: pick()(schema) | {"choices": pick("DESCRIBE")(schema)["choices"][:1]}  # noqa: E731
    c, i = with_claude(w, monkeypatch, first, pick("NOT_ENOUGH"), GOOD)
    v = w.go(i)
    assert v["status"] == "finished" and calls == ["collect", "describe", "l1"]
    assert any(s["kind"] == "done" and "Capital cities (test: not confirmed)" in s["data"]["text"] for s in v["steps"])
    assert v["used"]["questions"] == 1 + 1 + 2 + 1 + (len(c.sent) - 3)


def test_a_supported_direct_test_can_be_followed_up(w, monkeypatch):
    """The Italy question of the check with Claude: it wanted a description of the tested feature and other prompts, and got neither."""
    from types import SimpleNamespace

    w.agent.features = SimpleNamespace(can_describe=lambda *at: True, cancel=lambda *a: None)
    v = w.go(w.start())
    inv = w.store.get_investigation(v["id"])
    steps = w.store.list_steps(inv.id)
    plan = next(p for p in w.store.list_plans(inv.experiment_id) if p.spec.template == "direct")
    f = plan.spec.features[0]
    mine, describe = "PROMPTS_T1", f"DESCRIBE_{f.layer}_{f.feature}"

    def offered(verdict, chooser="claude"):
        test = {"id": "T1", "plan": plan, "view": {"verdict": {"id": verdict}, "spec": plan.spec.model_dump(mode="json")}}
        monkeypatch.setattr(w.agent, "open_plans", lambda *a: [])  # no test of this feature is open any more
        return {o["id"]: o["text"] for o in w.agent.options(inv.model_copy(update={"chooser": chooser}), steps, [test])}
    good = offered("supported")
    assert mine in good and "not whether it acts directly" in good[mine] and describe in good
    assert not any(k.startswith(("RAISE", "WORDS")) for k in good)
    assert mine in offered("supported", "rule") and describe not in offered("supported", "rule")
    weak, failed = offered("partial"), offered("not_supported")
    assert mine not in weak and describe in weak
    assert mine not in failed and describe not in failed


# --- running without asking (step 4) -----------------------------------------------------------------


def unattended(w, others=(), **limits):
    i = w.post("", {"question": "Why does it say this?"})["id"]
    return i, w.setup(**limits) | {"unattended": True, "other_prompts": list(others)}


def test_unattended_runs_to_the_report_without_waiting_and_locks_every_prediction(w, monkeypatch):
    verdicts_as(w, monkeypatch, "not_supported")
    i, setup = unattended(w, tests=3)
    w.post(f"/{i}/setup", setup)
    v = w.go(i)
    assert v["status"] == "finished" and 0 < v["used"]["tests"] <= 3
    decided = [s["data"] for s in v["steps"] if s["kind"] == "decision"]
    assert decided and all(d["auto"] and d["kind"] == "round" for d in decided)
    for t in v["tests"]:  # what ran is the version that was chosen, and it was approved before its first job started
        plan = w.store.get_plan(t["id"])
        assert any(d["approve"].get(plan.id) == plan.fingerprint for d in decided)
        assert all(plan.approved_at <= w.store.get_job(j).created_at for j in plan.job_ids)
    assert "All in advance" in w.api.get(f"/api/investigations/{i}/report").text


def test_unattended_asks_for_prompts_unless_they_were_given(w, monkeypatch):
    verdicts_as(w, monkeypatch, "supported")
    carried = []
    monkeypatch.setattr(w.agent.plans, "across", lambda plan, ids: carried.append(ids))
    i, setup = unattended(w)
    w.post(f"/{i}/setup", setup)
    assert w.go(i)["waiting"]["kind"] == "prompts" and not carried  # the app never makes up prompts
    i, setup = unattended(w, OTHERS)
    w.post(f"/{i}/setup", setup)
    v = w.go(i, until=lambda steps: carried)
    assert v["waiting"] is None and len(carried[0]) == 5 and v["used"]["prompts"] == 6


def test_unattended_still_asks_when_the_model_gives_another_answer(w):
    i, setup = unattended(w)
    w.post(f"/{i}/setup", setup | {"answer": " zebra"})
    v = w.go(i)
    assert v["waiting"]["kind"] == "wrong_answer" and not v["tests"]


def test_unattended_can_be_stopped_and_other_prompts_are_checked_first(w):
    i, setup = unattended(w, OTHERS[:3])
    w.post(f"/{i}/setup", setup, ok=False)  # too few
    w.post(f"/{i}/setup", setup | {"other_prompts": OTHERS, "unattended": False}, ok=False)
    w.post(f"/{i}/setup", setup | {"other_prompts": OTHERS, "limits": {"prompts": 5}}, ok=False)
    w.post(f"/{i}/setup", setup | {"other_prompts": []})
    w.go(i, until=lambda steps: any(s.kind == "started" and s.data["what"] == "test" for s in steps))
    v = w.post(f"/{i}/stop")
    assert v["status"] == "stopped"
    for _ in range(300):
        w.agent.tick(i)
        time.sleep(0.002)
    assert not w.busy(i) and len(w.read(i)["tests"]) == 1


def test_repeating_an_unattended_one_asks_again(w, monkeypatch):
    verdicts_as(w, monkeypatch, "not_supported")
    i, setup = unattended(w, tests=1)
    w.post(f"/{i}/setup", setup)
    assert w.go(i)["status"] == "finished"
    r = w.go(w.post(f"/{i}/replay")["id"])
    assert r["waiting"]["kind"] == "round" and not r["setup"]["unattended"]


def test_claude_cannot_ask_or_choose_to_run_unattended(w, monkeypatch):
    c = Claude(proposal(w), pick("NOT_ENOUGH"), GOOD)
    monkeypatch.setattr(llm, "ask", c.ask)
    i = w.post("", {"question": "Why does it say this?", "use_claude": True, "consent": True})["id"]
    v = w.go(i)
    given = v["waiting"]["setup"]
    assert given["unattended"] is False and given["other_prompts"] == []
    w.post(f"/{i}/setup", given | {"unattended": True, "fits_question": True})
    v = w.go(i)
    offered = [o["id"] for s in v["steps"] if s["kind"] == "choice" and s["data"]["by"] == "claude" for o in s["data"]["options"]]
    assert v["status"] == "finished" and "NOT_ENOUGH" in offered and "ASK" not in offered


def test_a_circuit_test_points_to_the_half_strength_run_of_the_same_circuit():
    from aimd.api.agent_report import half_elsewhere

    def t(i, template, half, *features):
        return {"id": f"T{i}", "view": {"outcome": {"answer": {"moved": -0.27, "half": half}}, "spec": {"template": template, "features": [
            {"layer": 26, "position": 13, "feature": f} for f in features]}}}
    first, same, other = t(1, "circuit", -0.105, 5, 6), t(2, "two_prompts", None, 6, 5), t(3, "two_prompts", None, 5, 7)
    assert half_elsewhere(same, [first, same, other]) == "The same change was made at half strength in T1: the answer moved -10.5 points, against -27.0 points here."
    assert half_elsewhere(other, [first, same, other]) is None
    assert half_elsewhere(t(4, "together", None, 5, 6), [first]) is None
