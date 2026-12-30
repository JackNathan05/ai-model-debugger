"""The project file and the setup file (ADR-012 decision 6): saving, and opening what someone else made.

A project file is a zip with JSON files, the report, and nothing else. An opened file is untrusted: only known names, sizes with a
limit, a checksum for each file, every value checked against the shapes the app writes, and new ids for everything, so that nothing
already here is replaced or pointed at. Before anything is saved, the whole project is opened in a throw-away database and all its
reports are built there. A file that fails anywhere is refused as a whole. Nothing in a file is ever run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import socket
import tempfile
import uuid
import zipfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Callable, Iterator, Literal, Union

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from aimd.api import plans as tpl
from aimd.api.agent import ENDED, Agent
from aimd.api.errors import ApiError
from aimd.api.experiment_routes import LABELS_SUFFIX, SETTINGS_SUFFIX
from aimd.api.graph_routes import RESERVE_SUFFIX
from aimd.api.intervention_routes import PARAMS_SUFFIX
from aimd.api.project_report import build_project_report, project_items
from aimd.api.report import render_html, render_markdown, slugify
from aimd.contracts import (
    RESULT_SCHEMA_VERSION,
    ErrorCode,
    Experiment,
    ExperimentPlan,
    Explanation,
    FeatureSite,
    FileOrigin,
    GraphNode,
    Investigation,
    InvestigationSetup,
    InvestigationStep,
    JobInfo,
    JobParams,
    JobResult,
    JobStatus,
    JobType,
    Note,
    Project,
    TokenProb,
)
from aimd.ports import NotFoundError, WorkerUnavailableError
from aimd.registry import Registry, RegistryError

FORMAT, SETUP_FORMAT, VERSION = "aimd.project", "aimd.investigation-setup", 1
MAX_FILE = 300_000_000  # the zip itself
MAX_CONTENTS = 600_000_000  # unpacked, without the activation captures
MAX_PART = 100_000_000  # one JSON file, unpacked
MAX_PARTS = 20_000
MAX_CAPTURE = 2_000_000_000
LEFT_OUT = "not included"
SIDES = {"intervene-params": PARAMS_SUFFIX, "settings": SETTINGS_SUFFIX, "graph-reserve": RESERVE_SUFFIX}
DONE = (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled)

_ID = r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_IS_ID = re.compile(rf"^(?:{_ID})$")
_IDS = re.compile(rf"(?<![0-9A-Za-z])(?:{_ID})(?![0-9A-Za-z])")
_NAME = re.compile(rf"^(?:manifest\.json|project\.json|notes\.json|report\.html|report\.md|(?P<kind>investigations|experiments|results|captures)/"
                   rf"(?P<id>{_ID})(?:\.(?P<side>{'|'.join(SIDES)}))?\.(?P<end>json|parquet))$")
_KEYS = re.compile(r"sk-ant-[\w-]{16,}|\bhf_[A-Za-z0-9]{24,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{32,}|-----BEGIN [A-Z ]*PRIVATE KEY")
_PATHS = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\)[^\s\"'<>|]+(?: [^\s\"'<>|]*[\\/][^\s\"'<>|]*)*|(?<![\w/:.])/(?:home|Users|root|mnt|tmp|var|opt|srv|workspace|data|usr)/[^\s\"'<>|]*")

_results: TypeAdapter = TypeAdapter(JobResult)
_params: TypeAdapter = TypeAdapter(JobParams)


class BadFile(Exception):
    """Why a file is refused, as the end of a sentence."""


def first_error(exc: ValidationError) -> str:
    e = exc.errors(include_url=False, include_input=False)[0]
    return f"{'.'.join(str(x) for x in e['loc'][:6]) or 'its contents'}: {e['msg']}"[:300]


# -- what the app writes into the record of an investigation, by kind ----------------------------------------


class _Shape(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Action(_Shape):
    do: Literal["prompt", "graph", "circuit", "suggest", "test", "vary", "across", "describe", "ask", "finish", "not_enough", "skip",
                "words", "explain", "trials", "reserve", "elsewhere"]
    plan_id: str = ""
    fingerprint: str = ""
    kind: Literal["amplify", "other_words"] | None = None
    layer: int = 0
    feature: int = 0


class _Option(_Shape):
    id: str
    text: str


class _Choice(_Shape):
    by: Literal["app", "rule", "claude", "you", "replay"]
    options: list[_Option]
    chosen: list[str]
    actions: list[_Action] = Field(min_length=1)
    reason: str
    open_question: str | None = None
    if_true: str | None = None
    if_false: str | None = None
    text: str | None = None
    prompts: list[str] | None = None
    model: str | None = None
    usage: dict | None = None


class _Consent(_Shape):
    text: str
    share_saved: bool


class _Asked(_Shape):
    purpose: str
    system: str
    prompt: str


class _Proposal(_Shape):
    setup: InvestigationSetup
    note: str
    model: str
    usage: dict | None


class _Starting(_Shape):
    choice: int
    slot: str
    known: list[str]


class _Started(_Shape):
    choice: int
    what: str
    slot: str = ""
    job_id: str = ""
    plan_id: str = ""


class _Done(_Shape):
    choice: int
    text: str
    what: str = ""
    job_id: str = ""
    ok: bool = False
    top: list[TokenProb] = Field(default=[], min_length=1)
    expected_token_id: int | None = None
    output: str = ""
    target_token_id: int | None = None
    new: int = 0


class _Decision(_Shape):
    choice: int
    kind: Literal["round", "prompts", "question", "wrong_answer", "explanations"]
    explanations: list[Explanation] = []
    auto: bool = False
    approve: dict[str, str] = {}
    prompts: list[str] = []
    skip: bool = False
    answer: str = ""
    do: Literal["model", "expected", "stop"] | None = None


class _Result(_Shape):
    choice: int
    plan_id: str
    verdict: str | None
    message: str | None


class _GraphReady(_Shape):
    choice: int
    prompt: str
    job_id: str


class _Text(_Shape):
    answer: list[str]
    explanation: list[str]
    model: str
    usage: dict | None


class _Collected(_Shape):
    choice: int
    seconds: float


class _Described(_Shape):
    choice: int
    label: str
    label_id: str


class _Paused(_Shape):
    message: str
    hint: str | None
    key: str | None


class _Continued(_Shape):
    key: str | None


class _Retry(_Shape):
    key: str
    why: str


class _Skipped(_Shape):
    choice: int
    plan_id: str
    why: str


class _Why(_Shape):
    why: str


class _Unusable(_Shape):
    asked: int | None
    purpose: str | None
    why: str
    structured: Any = None
    model: str | None = None
    usage: dict | None = None


class _Trial(_Shape):
    id: str
    kind: Literal["off", "rest", "swap", "held", "head"]
    of: str
    text: str
    jobs: list[JobParams] = Field(min_length=1, max_length=2)
    words: list[int]
    features: list[FeatureSite]
    whole: bool
    first: list[FeatureSite]
    prompts: list[str] = []
    expects: dict[str, bool | None]


class _Locked(_Shape):
    choice: int
    explanations: list[Explanation] = Field(min_length=2, max_length=3)
    tests: list[_Trial]
    reserve: list[_Trial]


class _TrialRan(_Shape):
    choice: int
    id: str
    answer: bool | None
    measured: str
    job_ids: list[str] = Field(min_length=1, max_length=2)


class _Row(_Shape):
    prompt: str
    holds: bool
    measured: str


class _Elsewhere(_Shape):
    choice: int
    id: str
    rows: list[_Row]
    job_id: str


class _Advice(_Shape):
    choice: int
    ids: list[str]
    reason: str
    model: str
    usage: dict | None


class _Nothing(_Shape):
    pass


STEPS: dict[str, type[BaseModel]] = {
    "consent": _Consent, "asked": _Asked, "proposal": _Proposal, "setup": InvestigationSetup, "choice": _Choice, "starting": _Starting,
    "started": _Started, "done": _Done, "decision": _Decision, "result": _Result, "graph_ready": _GraphReady, "text": _Text,
    "collected": _Collected, "described": _Described, "paused": _Paused, "continued": _Continued, "stopped": _Nothing, "finished": _Nothing,
    "out_of_time": _Nothing, "retry": _Retry, "skipped": _Skipped, "no_text": _Why, "unusable": _Unusable,
    "locked": _Locked, "trial": _TrialRan, "elsewhere": _Elsewhere, "advice": _Advice}
NEEDS = {("done", "prompt"): ("job_id", "ok", "top", "output"), ("done", "graph"): ("job_id", "target_token_id"), ("done", "circuit"): ("job_id",),
         ("done", "suggest"): ("job_id", "new"), ("started", "test"): ("plan_id",), ("done", "words"): ("job_id",)}
SCRUBBED = ("paused", "retry", "skipped", "unusable", "done", "result", "no_text", "trial")  # steps that can quote an error message


# -- the parts of a file ----------------------------------------------------------------------------------


class _Label(BaseModel):
    """A feature description with its test and review, as reports use it."""

    model_config = ConfigDict(extra="ignore")

    layer: int
    feature: int
    label: str = Field(max_length=2000)
    explanation: str | None = Field(default=None, max_length=20000)
    source: str | None = None
    model: str | None = None
    created_at: str | None = None
    check: dict | None = None
    review: dict | None = None


class _Labels(_Shape):
    labels: list[_Label]


class _ProjectPart(_Shape):
    project: Project


class _NotesPart(_Shape):
    notes: list[Note]


class _InvestigationPart(_Shape):
    investigation: Investigation
    steps: list[InvestigationStep]


class _ExperimentPart(_Shape):
    experiment: Experiment
    jobs: list[JobInfo]
    plans: list[ExperimentPlan]
    labels: list[_Label]


class _Reserve(_Shape):
    format: Literal["aimd.graph_reserve"]
    version: Literal[1]
    nodes: list[GraphNode]
    edges: list[Annotated[tuple[int, int, float], Field()]]


class _FileEntry(_Shape):
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class _Manifest(_Shape):
    format: str
    version: int
    app: str
    exported_at: datetime
    contents: str
    files: dict[str, _FileEntry]
    left_out: list[str]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def contents_checksum(files: dict[str, str]) -> str:
    """Of everything except the report, which shows it."""
    return _sha("\n".join(f"{sha}  {name}" for name, sha in sorted(files.items()) if not name.startswith("report.")).encode())


def _dump(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _parse(data: bytes, name: str) -> Any:
    def no(x: str) -> None:
        raise BadFile(f"{name} has a number that is not a number ({x})")
    try:
        return json.loads(data.decode("utf-8"), parse_constant=no)
    except (ValueError, RecursionError):
        raise BadFile(f"{name} cannot be read") from None


def _nameless(x: Any) -> Any:
    """Without the worker's name, which holds the computer's, and without places on its disk. Some results repeat both."""
    if isinstance(x, dict):
        return {k: LEFT_OUT if k in ("worker_id", "storage_ref") and v is not None else _nameless(v) if type(v) in (dict, list) else v for k, v in x.items()}
    return [_nameless(v) if type(v) in (dict, list) else v for v in x] if isinstance(x, list) else x


def _walk(x: Any) -> Iterator[Any]:
    todo = [x]
    while todo:
        x = todo.pop()
        yield x
        todo.extend(x.values() if isinstance(x, dict) else x if isinstance(x, list) else ())


# -- saving -----------------------------------------------------------------------------------------------


class _NoWorker:
    """Stands in while a file is checked: whatever would run something fails."""

    def __getattr__(self, name: str) -> Callable:
        def refuse(*args: Any, **kwargs: Any) -> Any:
            raise WorkerUnavailableError("a project file is being checked")
        return refuse


class ProjectFiles:
    def __init__(self, app: FastAPI, agent: Agent, saved: SimpleNamespace):
        self.app, self.agent, self.store, self.saved = app, agent, agent.store, saved
        app.state.project_files = self

    def _refuse(self, message: str, hint: str | None = None, status: int = 409) -> ApiError:
        return ApiError(status, ErrorCode.invalid_request, message, hint)

    def _collect(self, project: Project) -> SimpleNamespace:
        """Everything that goes into the file, before notes are left out."""
        invs, exps, _, notes = project_items(self.store, project.id)
        inside, left_out = {e.id for e in exps}, []
        plans = {e.id: [self.store.get_plan(v["id"]) for v in self.agent.plans.listing(e.id)["plans"]] for e in exps}  # reading finishes them

        def uses(p: ExperimentPlan) -> set[str]:
            return {t.experiment_id for t in [*p.spec.tests, *p.spec.confirm]} | ({p.spec.source_experiment_id} - {None})
        added, dropped = {}, 0
        for i, ps in plans.items():
            kept = []
            for p in ps:
                outside = uses(p) - inside
                if outside and p.status in ("suggested", "dismissed"):
                    dropped += 1  # it never ran, and would only bring prompts of other work along
                    continue
                for x in outside - set(added):
                    try:
                        added[x] = self.store.get_experiment(x)
                    except NotFoundError:
                        pass  # deleted since; the test keeps its own copy of what it did
                kept.append(p)
            plans[i] = kept
        if dropped:
            left_out.append(f"{dropped} suggested tests that never ran and use prompts from outside this project")
        everything = [*exps, *added.values()]
        jobs = {e.id: self.store.list_jobs(e.id) for e in everything}
        for js in jobs.values():
            self.saved.fetch_missing(js)
        mine = {project.id, *(i.id for i in invs), *inside, *(j.job_id for i in inside for j in jobs[i])}
        return SimpleNamespace(project=project, invs=invs, steps={i.id: self.store.list_steps(i.id) for i in invs}, exps=everything, added=list(added.values()),
                               jobs=jobs, plans=plans, notes=[n for n in notes if n.target_id in mine or n.project_id == project.id], left_out=left_out)

    def _why_not(self, c: SimpleNamespace) -> list[str]:
        out = [f"The investigation \"{i.question}\" has not ended. Finish or stop it first." for i in c.invs if i.status not in ENDED]
        if n := sum(j.status not in DONE for js in c.jobs.values() for j in js):
            out.append(f"{n} {'job is' if n == 1 else 'jobs are'} still waiting or running.")
        return out

    def _captures(self, c: SimpleNamespace) -> list[tuple[str, Path]]:
        return [(j.job_id, p) for js in c.jobs.values() for j in js if j.job_type is JobType.capture_activations
                for p in self.saved.worker_files(j, kinds=("activations",))[:1]]

    def listing(self, project: Project) -> dict:
        c = self._collect(project)
        texts = [_dump([s.model_dump(mode="json") for steps in c.steps.values() for s in steps]).decode(),
                 _dump([p.spec.model_dump(mode="json") for ps in c.plans.values() for p in ps]).decode()]
        prompts = list(dict.fromkeys(e.prompt for e in c.exps))
        others = {e.prompt for at in [None, *(p.id for p in self.store.list_projects())] for e in self.store.project_experiments(at)} - set(prompts)
        jobs = [j for js in c.jobs.values() for j in js]
        claude = sum(s.kind in ("text", "proposal", "choice") and "model" in s.data and bool(s.data["model"]) for steps in c.steps.values() for s in steps)
        captures = self._captures(c)
        return {
            "blocked": self._why_not(c), "questions": [i.question for i in c.invs], "prompts": prompts,
            "added": [e.prompt for e in c.added], "mentioned": sorted(p for p in others if any(json.dumps(p, ensure_ascii=False)[1:-1] in t for t in texts)),
            "findings": bool(project.findings), "notes": len(c.notes) + sum(bool(e.notes) for e in c.exps), "claude_texts": claude,
            "experiments": len(c.exps), "jobs": len(jobs), "without_settings": sum(self.saved.settings_of(j.job_id) is None for j in jobs),
            "captures": {"files": len(captures), "bytes": sum(p.stat().st_size for _, p in captures)},
            "left_out": [*c.left_out, "full graphs, which can be built again", "the name of your computer, folders, keys and passwords"]}

    def _scrub(self, text: str) -> str:
        """Error messages can name folders or this computer."""
        text = _KEYS.sub("[left out]", _PATHS.sub("[folder]", text))
        host = socket.gethostname()
        return re.sub(re.escape(host), "[computer]", text, flags=re.I) if len(host) > 2 else text

    def _scrub_all(self, x: Any) -> Any:
        if isinstance(x, str):
            return self._scrub(x)
        if isinstance(x, dict):
            return {k: self._scrub_all(v) for k, v in x.items()}
        return [self._scrub_all(v) for v in x] if isinstance(x, list) else x

    def _job(self, job: JobInfo) -> dict:
        d = job.model_dump(mode="json")
        d["result_ref"] = None
        d["message"], d["error"] = self._scrub_all(d["message"]), self._scrub_all(d["error"])
        return _nameless(d)

    def _parts(self, c: SimpleNamespace, with_notes: bool) -> Iterator[tuple[str, bytes]]:
        ids = {i.id for i in c.invs}
        yield "project.json", _dump({"project": c.project.model_dump(mode="json", exclude={"from_file"})})
        yield "notes.json", _dump({"notes": [n.model_dump(mode="json", exclude={"from_file"}) for n in c.notes] if with_notes else []})
        for i in c.invs:
            d = i.model_dump(mode="json", exclude={"project_id", "from_file", "waiting"})
            d["message"], d["hint"] = self._scrub_all(d["message"]), self._scrub_all(d["hint"])
            if d["replay_of"] not in ids:
                d["replay_of"] = None
            steps = [s.model_dump(mode="json") for s in c.steps[i.id]]
            for s in steps:
                if s["kind"] in SCRUBBED:
                    s["data"] = self._scrub_all(s["data"])
            yield f"investigations/{i.id}.json", _dump({"investigation": d, "steps": steps})
        for e in c.exps:
            d = e.model_dump(mode="json", exclude={"project_id", "from_file"} | (set() if with_notes else {"notes"}))
            if d["investigation_id"] not in ids:
                d["investigation_id"] = None
            plans, features = [p.model_dump(mode="json") for p in c.plans.get(e.id, [])], set()
            for p in plans:
                features |= {(x["layer"], x["feature"]) for x in _walk(p) if isinstance(x, dict) and "layer" in x and "feature" in x}
            for j in c.jobs[e.id]:
                for key, side in ((j.job_id, ""), *((f"{j.job_id}{suffix}", f".{name}") for name, suffix in SIDES.items())):
                    if (r := self.saved.saved(key)) is None:
                        continue
                    r = _nameless(r)
                    if side != ".graph-reserve":
                        features |= {(x["layer"], x["feature"]) for x in _walk(r) if isinstance(x, dict) and x.get("feature") is not None and "layer" in x}
                    yield f"results/{j.job_id}{side}.json", _dump(r)
            of = self.saved.labels_for(e)
            labels = [_Label.model_validate(r).model_dump(mode="json", exclude_none=True) for f in sorted(features) if (r := of(*f)) and r.get("label")]
            yield f"experiments/{e.id}.json", _dump({"experiment": d, "jobs": [self._job(j) for j in c.jobs[e.id]], "plans": plans, "labels": labels})

    def save(self, project: Project, notes: bool = True, captures: bool = False) -> tuple[str, str]:
        """Writes the file to a temporary place, which the caller deletes. Returns its path and a name for it."""
        c = self._collect(project)
        if why := self._why_not(c):
            raise self._refuse(" ".join(why))
        now, left_out = datetime.now(timezone.utc), [*c.left_out, "full graphs"]
        if not notes:
            left_out.append("notes")
        if not captures and self._captures(c):
            left_out.append("activation captures")
        fd, path = tempfile.mkstemp(prefix="aimd-project-", suffix=".zip")
        os.close(fd)
        try:
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                files: dict[str, dict] = {}

                def put(name: str, data: bytes) -> None:
                    if found := _KEYS.search(data.decode("utf-8")):
                        raise self._refuse(f"The project was not saved: something in it looks like a key or password (it starts with {found.group()[:6]!r}, in "
                                           f"{name}).", "Remove it from your notes, findings or prompts, then try again.")
                    if len(data) > MAX_PART:
                        raise self._refuse(f"The project was not saved: {name} is larger than {MAX_PART // 1_000_000} MB.")
                    z.writestr(name, data)
                    files[name] = {"size": len(data), "sha256": _sha(data)}
                for name, data in self._parts(c, notes):
                    put(name, data)
                for job_id, capture in self._captures(c) if captures else ():
                    name, h = f"captures/{job_id}.parquet", hashlib.sha256()
                    with capture.open("rb") as f:
                        while block := f.read(1 << 20):
                            h.update(block)
                    z.write(capture, name)
                    files[name] = {"size": capture.stat().st_size, "sha256": h.hexdigest()}
                contents = contents_checksum({k: v["sha256"] for k, v in files.items()})
                report = build_project_report(self.agent, self.saved, project, now, contents, notes)
                put("report.html", render_html(report).encode("utf-8"))
                put("report.md", render_markdown(report).encode("utf-8"))
                z.writestr("manifest.json", _dump({"format": FORMAT, "version": VERSION, "app": self.app.version, "exported_at": now.isoformat(),
                                                  "contents": contents, "files": files, "left_out": left_out}))
        except BaseException:
            os.unlink(path)
            raise
        return path, f"{slugify(project.title)}-{now.date().isoformat()}.aimd.zip"

    # -- opening ------------------------------------------------------------------------------------------

    def open(self, path: Path) -> dict:
        try:
            b = read(path)
        except BadFile as exc:
            raise self._refuse(f"This project file was not opened: {exc}.", "Nothing was saved. Ask for the file again.", 422) from None
        known = [p for p in self.store.list_projects() if p.from_file and p.from_file.contents == b.project.from_file.contents]
        changed = self._try(b)
        try:
            self.store.add_all(b.project, b.investigations, b.experiments, b.jobs, b.plans, b.notes, b.results)
        except OSError as exc:
            raise self._refuse(f"This project file was not opened: it could not be saved ({exc.strerror}).", "Nothing was kept.", 500) from None
        messages = []
        if known:
            messages.append(f"You opened this same file before, as \"{known[0].title}\". This is a second copy.")
        if changed:
            messages.append(f"{changed} {'conclusion' if changed == 1 else 'conclusions'} came out differently from what the file says, so the app's own is shown.")
        if b.captures:
            messages.append(f"{b.captures} activation {'capture stays' if b.captures == 1 else 'captures stay'} in the file. Other programs can read "
                            f"{'it' if b.captures == 1 else 'them'} (Parquet).")
        missing = sum(j.job_id not in b.results and j.status is JobStatus.succeeded for j in b.jobs)
        if missing:
            messages.append(f"{missing} finished {'job has' if missing == 1 else 'jobs have'} no result in this file.")
        return {"project": b.project.model_dump(mode="json"), "messages": messages}

    def _try(self, b: SimpleNamespace) -> int:
        """Opens the project in a throw-away database and builds everything the app can show of it, so that a file with odd values
        is refused now instead of breaking a page later. Works out the conclusions again, because only results count."""
        from aimd.api.app import create_app  # this module is part of it
        from aimd.storage import SqlExperimentStore

        folder = Path(tempfile.mkdtemp(prefix="aimd-check-"))
        store, changed = None, 0
        try:
            store = SqlExperimentStore(f"sqlite:///{(folder / 'check.db').as_posix()}", folder / "data" / "results")
            store.add_all(b.project, b.investigations, b.experiments, b.jobs, b.plans, b.notes, b.results)
            app = create_app(store, _NoWorker(), self.app.state.registry, dictionary_root=folder / "none", ui_dir=folder / "none", data_dir=folder / "data",
                             search=SimpleNamespace(), claude=lambda: None)
            agent, files = app.state.agent, app.state.project_files
            views = {r.path + min(r.methods or {"-"}): r.endpoint for r in app.routes if hasattr(r, "endpoint")}
            for n, (inv, steps) in enumerate(b.investigations):
                again = agent._conclusion(inv, steps)
                if again != inv.conclusion:
                    changed += inv.conclusion is not None and inv.conclusion.get("kind") != again["kind"]
                    inv = store.update_investigation(inv.id, conclusion=again)
                    b.investigations[n] = (inv, steps)
                views["/api/investigations/{investigation_id}GET"](inv.id)
            for e in b.experiments:
                files.saved.report(e, store.list_jobs(e.id))
            report = build_project_report(agent, files.saved, b.project, datetime.now(timezone.utc))
            render_html(report), render_markdown(report)
        except Exception as exc:
            raise self._refuse("This project file was not opened: something in it does not fit together "
                               f"({type(exc).__name__}: {self._scrub(str(exc))[:200]}).", "Nothing was saved. Ask for the file again.", 422) from exc
        finally:
            if store is not None:
                store.close()
            shutil.rmtree(folder, ignore_errors=True)
        return changed


def _member(z: zipfile.ZipFile, info: zipfile.ZipInfo, most: int) -> bytes:
    """Unpacks one file, and stops at its limit whatever its header says."""
    with z.open(info) as f:
        data = f.read(most + 1)
    if len(data) > most or len(data) != info.file_size:
        raise BadFile(f"{info.filename} is not as large as it says")
    return data


def read(path: Path) -> SimpleNamespace:
    """The checked contents of a project file, with new ids. Raises BadFile."""
    try:
        with zipfile.ZipFile(path) as z:
            return _read(z)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, OSError, OverflowError) as exc:
        if isinstance(exc, RecursionError):
            raise BadFile("it is nested too deeply") from None
        raise BadFile("it is not a readable zip file") from None
    except ValidationError as exc:
        raise BadFile(f"a value is not what it should be ({first_error(exc)})") from None


def _read(z: zipfile.ZipFile) -> SimpleNamespace:
    infos = z.infolist()
    if len(infos) > MAX_PARTS:
        raise BadFile(f"it holds more than {MAX_PARTS} files")
    names: dict[str, zipfile.ZipInfo] = {}
    for i in infos:
        if i.filename in names:
            raise BadFile(f"it holds {i.filename[:80]!r} twice")
        m = _NAME.match(i.filename)
        if m is None or i.filename.endswith("\n") or (m["kind"] == "captures") != (m["end"] == "parquet") or (m["side"] and m["kind"] != "results"):
            raise BadFile(f"it holds a file that does not belong there ({i.filename[:80]!r})")
        if i.flag_bits & 1 or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise BadFile("part of it is locked with a password or packed in an unknown way")
        if i.file_size > (MAX_CAPTURE if m["kind"] == "captures" else MAX_PART):
            raise BadFile(f"{i.filename} is too large")
        names[i.filename] = i
    if sum(i.file_size for n, i in names.items() if not n.startswith("captures/")) > MAX_CONTENTS:
        raise BadFile(f"it unpacks to more than {MAX_CONTENTS // 1_000_000} MB")
    if "manifest.json" not in names:
        raise BadFile("it is not a project file of this app")
    raw = _parse(_member(z, names["manifest.json"], 10_000_000), "manifest.json")
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise BadFile("it is not a project file of this app")
    if raw.get("version") != VERSION:
        raise BadFile("it was made by another version of the app. Update the app")
    manifest = _Manifest.model_validate(raw)
    if set(manifest.files) != set(names) - {"manifest.json"} or "project.json" not in names or "notes.json" not in names:
        raise BadFile("files are missing, or there are more than it lists")
    data: dict[str, bytes] = {}
    for name, entry in manifest.files.items():
        info = names[name]
        if info.file_size != entry.size:
            raise BadFile(f"{name} is damaged")
        if name.startswith("captures/"):  # checked, but never read as data
            h, n = hashlib.sha256(), 0
            with z.open(info) as f:
                while block := f.read(1 << 20):
                    h.update(block)
                    if (n := n + len(block)) > entry.size:
                        raise BadFile(f"{name} is not as large as it says")
            sha = h.hexdigest()
        else:
            body = _member(z, info, MAX_PART)
            sha = _sha(body)
            if not name.startswith("report."):  # the app writes its own report, and never shows theirs
                data[name] = body
        if sha != entry.sha256:
            raise BadFile(f"{name} is damaged")
    if contents_checksum({k: v.sha256 for k, v in manifest.files.items()}) != manifest.contents:
        raise BadFile("its checksum is wrong")
    return _build({name: _parse(body, name) for name, body in data.items()}, manifest, sum(n.startswith("captures/") for n in names))


def _declared(parts: dict[str, Any]) -> tuple[dict[str, str], set[str]]:
    """New ids for everything in the file, and the fingerprints, which look like ids and are not."""
    ids: dict[str, str] = {}
    prints: set[str] = set()

    def add(x: Any, plain: bool = False) -> None:
        if not isinstance(x, str) or not _IS_ID.match(x) or x in ids:
            raise BadFile("an id in it is wrong or used twice")
        ids[x] = uuid.uuid4().hex if plain else str(uuid.uuid4())
    try:
        add(parts["project.json"]["project"]["id"])
        for n in parts["notes.json"]["notes"]:
            add(n["id"])
        for name, p in parts.items():
            kind, _, rest = name.partition("/")
            if kind == "investigations":
                add(p["investigation"]["id"])
                if rest != f"{p['investigation']['id']}.json":
                    raise BadFile(f"{name} holds something else than its name says")
            elif kind == "experiments":
                add(p["experiment"]["id"])
                if rest != f"{p['experiment']['id']}.json":
                    raise BadFile(f"{name} holds something else than its name says")
                for j in p["jobs"]:
                    add(j["job_id"], plain=True)
                for x in p["plans"]:
                    add(x["id"])
                    prints |= {x["fingerprint"], x["test_key"]}
    except (KeyError, TypeError, AttributeError):
        raise BadFile("a part of it is missing") from None
    return ids, prints


def _renew(x: Any, ids: dict[str, str], prints: set[str], key: str = "") -> Any:
    """The same data with the new ids. What it says about things outside the file gets an id that leads nowhere."""
    if isinstance(x, str):
        if _IS_ID.match(x) and x not in ids and x not in prints and (key.endswith(("_id", "_ids")) or key == "known"):
            ids[x] = uuid.uuid4().hex
        return _IDS.sub(lambda m: ids.get(m.group(), m.group()), x) if len(x) >= 32 else x
    if isinstance(x, float) and not math.isfinite(x):
        raise BadFile("it holds a number that is too large")
    if isinstance(x, dict):
        return {_renew(k, ids, prints): _renew(v, ids, prints, k) for k, v in x.items()}
    return [v if type(v) is int else _renew(v, ids, prints, key) for v in x] if isinstance(x, list) else x


def _build(parts: dict[str, Any], manifest: _Manifest, captures: int) -> SimpleNamespace:
    ids, prints = _declared(parts)
    new = {name: _renew(p, ids, prints) for name, p in parts.items()}
    now = datetime.now(timezone.utc)
    if manifest.exported_at.tzinfo is None or manifest.exported_at > now + timedelta(days=2):
        raise BadFile("its date is wrong")
    project = _ProjectPart.model_validate(new["project.json"]).project.model_copy(update={
        "from_file": FileOrigin(contents=manifest.contents, exported_at=manifest.exported_at, opened_at=now)})
    experiments: list[Experiment] = []
    jobs: dict[str, JobInfo] = {}
    plans: list[ExperimentPlan] = []
    results: dict[str, dict] = {}
    for name, p in new.items():
        if name.startswith("experiments/"):
            e = _ExperimentPart.model_validate(p)
            experiments.append(e.experiment.model_copy(update={"project_id": project.id, "from_file": True}))
            for j in e.jobs:
                if j.experiment_id != e.experiment.id or j.status not in DONE:
                    raise BadFile("a job in it belongs to another experiment or has not ended")
                jobs[j.job_id] = j.model_copy(update={"result_ref": None})
            for x in e.plans:
                if x.experiment_id != e.experiment.id:
                    raise BadFile("a test in it belongs to another experiment")
                plans.append(x)
            if e.labels:
                results[f"{e.experiment.id}{LABELS_SUFFIX}"] = _Labels(labels=e.labels).model_dump(mode="json", exclude_none=True)
    # The fingerprint covers the ids inside a test, so it changes with them.
    again = {}
    for n, x in enumerate(plans):
        fp = tpl.fingerprint(x.spec)
        again[x.fingerprint] = fp
        plans[n] = x.model_copy(update={"fingerprint": fp, "test_key": tpl.test_key(x.spec)})
        if any(i in jobs and jobs[i].job_type is not JobType.intervene for i in [*x.job_ids, *x.confirm_job_ids]):
            raise BadFile("a test in it names a job of another kind")
        if len(x.job_ids) > len(x.spec.tests) or len(x.confirm_job_ids) > len(x.spec.confirm):
            raise BadFile("a test in it has more jobs than it can have")
    investigations: list[tuple[Investigation, list[InvestigationStep]]] = []
    own = {e.id for e in experiments}
    for name, p in new.items():
        if not name.startswith("investigations/"):
            continue
        part = _InvestigationPart.model_validate(p)
        inv = part.investigation
        if inv.status not in ENDED or (inv.experiment_id is not None and inv.experiment_id not in own):
            raise BadFile("an investigation in it has not ended or names an experiment that is not there")
        if [s.n for s in part.steps] != list(range(1, len(part.steps) + 1)):
            raise BadFile("steps of an investigation are missing")
        steps = [s.model_copy(update={"data": _step(s, again)}) for s in part.steps]
        investigations.append((inv.model_copy(update={"project_id": project.id, "from_file": True, "waiting": None}), steps))
    inv_ids = {i.id for i, _ in investigations}
    if any(e.investigation_id is not None and e.investigation_id not in inv_ids for e in experiments) or any(
            i.replay_of is not None and i.replay_of not in inv_ids for i, _ in investigations):
        raise BadFile("it names an investigation that is not there")
    for name in new:
        if name.startswith("results/"):
            m = _NAME.match(name)
            _add_result(results, jobs.get(ids.get(m["id"], "")), m["side"], new[name], name)
    notes = [n.model_copy(update={"from_file": True, "project_id": project.id if n.target in ("project", "feature") else None})
             for n in _NotesPart.model_validate(new["notes.json"]).notes]
    targets = {"project": {project.id}, "investigation": inv_ids, "experiment": own, "graph": {j.job_id for j in jobs.values() if j.job_type is JobType.attribute},
               "circuit": {j.job_id for j in jobs.values() if j.job_type is JobType.circuit}}
    if any(n.target_id not in targets[n.target] if n.target in targets else not re.fullmatch(r"[^/]{1,200}/\d{1,9}/\d{1,9}", n.target_id) for n in notes):
        raise BadFile("a note in it is about something that is not there")
    return SimpleNamespace(project=project, investigations=investigations, experiments=experiments, jobs=list(jobs.values()), plans=plans, notes=notes,
                           results=results, captures=captures)


def _step(s: InvestigationStep, prints: dict[str, str]) -> dict:
    if s.kind not in STEPS:
        raise BadFile(f"an investigation in it has a step this version does not know ({s.kind[:40]!r})")
    d = STEPS[s.kind].model_validate(s.data).model_dump(mode="json", exclude_unset=True)
    if any(k not in d for k in NEEDS.get((s.kind, d.get("what")), ())):
        raise BadFile("a step of an investigation is incomplete")
    if s.kind == "choice":
        for a in d["actions"]:
            if a["do"] in ("test", "vary", "across") and "plan_id" not in a or a["do"] == "describe" and not {"layer", "feature"} <= set(a):
                raise BadFile("a step of an investigation is incomplete")
            if "fingerprint" in a:
                a["fingerprint"] = prints.get(a["fingerprint"], a["fingerprint"])
    if s.kind == "decision" and "approve" in d:
        d["approve"] = {k: prints.get(v, v) for k, v in d["approve"].items()}
    return d


def _add_result(results: dict[str, dict], job: JobInfo | None, side: str | None, p: Any, name: str) -> None:
    if job is None or not isinstance(p, dict):
        raise BadFile(f"{name} belongs to no job in it")
    if side == "graph-reserve":
        r = _Reserve.model_validate(p)
        if job.job_type is not JobType.attribute or any(not (0 <= a < len(r.nodes) and 0 <= b < len(r.nodes)) for a, b, _ in r.edges):
            raise BadFile(f"{name} is wrong")
        out = r.model_dump(mode="json", exclude_unset=True)
    elif side is not None:
        if (side == "intervene-params") != (job.job_type is JobType.intervene):
            raise BadFile(f"{name} is of another kind than its job")
        if p.get("kind", job.job_type.value) != job.job_type.value:
            raise BadFile(f"{name} is of another kind than its job")
        out = _params.validate_python({**p, "kind": job.job_type.value}).model_dump(mode="json", exclude_unset=True)
    else:
        version = p.get("schema_version", RESULT_SCHEMA_VERSION)
        if type(version) is not int or not 1 <= version <= RESULT_SCHEMA_VERSION:
            raise BadFile("it was made by a newer version of the app. Update the app")
        if job.status is not JobStatus.succeeded or p.get("kind") != job.job_type.value:
            raise BadFile(f"{name} is of another kind than its job")
        out = {**({"schema_version": version} if "schema_version" in p else {}), **_results.validate_python({k: v for k, v in p.items() if k != "schema_version"}).model_dump(
            mode="json", exclude_unset=True)}  # as it was saved: fields that came later stay out
        out.pop("reserve", None)  # kept on its own, as graph-reserve
    results[f"{job.job_id}{SIDES[side] if side else ''}"] = _nameless(out)


# -- setup files ------------------------------------------------------------------------------------------


class _SetupFile(_Shape):
    format: Literal["aimd.investigation-setup"]
    version: Literal[1]
    question: str = Field(min_length=3, max_length=2000)
    setup: InvestigationSetup


def setup_file(inv: Investigation) -> tuple[str, bytes]:
    data = {"format": SETUP_FORMAT, "version": VERSION, "question": inv.question, "setup": inv.setup.model_dump(mode="json")}
    return f"setup-{slugify(inv.question)}.aimd.json", json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


def read_setup_file(data: dict, registry: Registry) -> tuple[str, dict, str]:
    """The question, the setup to fill in, and a note for the user. Running unattended has to be chosen again by whoever opens it."""
    f = _SetupFile.model_validate(data)
    try:
        registry.resolve(f.setup.load.model_id, f.setup.load.transcoder_set_id)
    except RegistryError as exc:
        raise BadFile(f"this installation does not have its model ({exc})") from None
    note = "Filled in from a setup file. Read it before you approve it."
    if f.setup.unattended:
        note += " It ran without asking there; here you choose that yourself."
    return f.question, f.setup.model_copy(update={"unattended": False, "fits_question": None}).model_dump(mode="json"), note
