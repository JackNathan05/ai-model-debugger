"""Projects, notes, comparing, project files and the Storage page over HTTP (ADR-012)."""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from aimd.api import project_file as pf
from aimd.api.agent import ENDED, Agent
from aimd.api.agent_report import repeated_here
from aimd.api.errors import ApiError, not_found
from aimd.api.project_report import build_project_report, compare
from aimd.api.report import render_html, render_markdown
from aimd.contracts import (
    ErrorCode,
    Experiment,
    Investigation,
    JobInfo,
    JobStatus,
    JobType,
    Note,
    NoteCreate,
    NoteTarget,
    Project,
    ProjectCreate,
    ProjectUpdate,
)
from aimd.ports import NotFoundError

NONE = "none"  # in a URL: what is in no project
BIG = {"graphs": (JobType.attribute, "Finding circuits and suggesting tests in these graphs needs the graph to be built again."),
       "activations": (JobType.capture_activations, "The activation view of these captures stops working until they are captured again.")}
FILE_TYPE = "application/zip"  # not a type a web page can send without the browser asking this API first


class Move(BaseModel):
    model_config = {"extra": "forbid"}

    project_id: str | None
    experiment_ids: list[str] = Field(default=[], max_length=1000)
    investigation_ids: list[str] = Field(default=[], max_length=1000)


class NoteText(BaseModel):
    model_config = {"extra": "forbid"}

    text: str = Field(min_length=1, max_length=20000)


class DeleteBig(BaseModel):
    model_config = {"extra": "forbid"}

    project_id: str | None
    kinds: list[Literal["graphs", "activations"]] = Field(min_length=1)


def _bad(message: str, hint: str | None = None, status: int = 409) -> ApiError:
    return ApiError(status, ErrorCode.invalid_request, message, hint)


def notes_of(store, exp: Experiment) -> list[Note]:
    """The notes on an experiment and on its graphs and circuits."""
    ids = {exp.id, *(j.job_id for j in store.list_jobs(exp.id))}
    return [n for n in store.list_notes() if n.target_id in ids]


def install_workspace_routes(app: FastAPI, agent: Agent, saved: SimpleNamespace, data_dir: Path | None) -> None:
    store = agent.store

    def get(project_id: str) -> Project:
        try:
            return store.get_project(project_id)
        except NotFoundError:
            raise not_found("project", project_id) from None

    def investigation(investigation_id: str) -> Investigation:
        try:
            return store.get_investigation(investigation_id)
        except NotFoundError:
            raise not_found("investigation", investigation_id) from None

    # -- projects ------------------------------------------------------------------------------
    @app.get("/api/projects")
    def projects() -> dict:
        counts, empty = store.project_counts(), {"investigations": 0, "experiments": 0}
        return {"projects": [{**p.model_dump(mode="json"), "counts": counts.get(p.id, empty)} for p in store.list_projects()],
                "none": counts.get(None, empty)}

    @app.post("/api/projects", status_code=201)
    def create(body: ProjectCreate) -> Project:
        if not body.title.strip():
            raise _bad("Give the project a title.", status=422)
        now = datetime.now(timezone.utc)
        return store.create_project(Project(**body.model_dump() | {"title": body.title.strip()}, id=str(uuid.uuid4()), created_at=now,
                                            findings_at=now if body.findings else None))

    @app.get("/api/projects/{project_id}")
    def detail(project_id: str) -> dict:
        """What is in a project, newest first. 'none' lists what is in no project."""
        project = None if project_id == NONE else get(project_id)
        at = project.id if project else None
        invs = store.project_investigations(at)
        return {"project": project.model_dump(mode="json") if project else None,
                "investigations": [{**i.model_dump(mode="json", exclude={"waiting"}),
                                    "repeated": repeated_here(agent, i) if i.from_file and i.status in ENDED else None} for i in reversed(invs)],
                "experiments": [e.model_dump(mode="json") for e in reversed(store.project_experiments(at))]}

    @app.patch("/api/projects/{project_id}")
    def update(project_id: str, body: ProjectUpdate) -> Project:
        project = get(project_id)
        changes = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None}
        if not changes:
            raise _bad("There is nothing to change.", status=422)
        if project.from_file and set(changes) - {"title"}:
            raise _bad("This project was opened from a file. Its question and findings can be read, not changed.", "Write a note instead.")
        if "title" in changes and not (title := changes["title"].strip()):
            raise _bad("Give the project a title.", status=422)
        elif "title" in changes:
            changes["title"] = title
        if changes.get("findings", project.findings) != project.findings:
            changes["findings_at"] = datetime.now(timezone.utc) if changes["findings"] else None
        return store.update_project(project_id, **changes)

    @app.delete("/api/projects/{project_id}")
    def delete(project_id: str, contents: bool = Query(False, description="Also delete what came with the opened project file")) -> dict:
        """What is in it stays, in no project. Only what came with a project file can be deleted along with it."""
        project, removed = get(project_id), 0
        if contents:
            if not project.from_file:
                raise _bad("Only a project opened from a file can be deleted with its contents.", "Delete the project; what is in it stays.")
            for inv in store.project_investigations(project_id):
                if inv.from_file:
                    store.delete_investigation(inv.id)
            for e in store.project_experiments(project_id):
                if e.from_file:
                    store.delete_experiment(e.id)
                    removed += 1
        store.delete_project(project_id)
        return {"deleted": True, "experiments_deleted": removed}

    @app.post("/api/projects/move")
    def move(body: Move) -> dict:
        try:
            store.move_to_project(body.project_id, body.experiment_ids, body.investigation_ids)
        except NotFoundError as exc:
            raise ApiError(404, ErrorCode.not_found, f"Nothing was moved: {exc.args[0]}.", "Reload the page.") from None
        except ValueError as exc:
            raise _bad(str(exc)) from None
        return {"moved": len(body.experiment_ids) + len(body.investigation_ids)}

    # -- notes ---------------------------------------------------------------------------------
    @app.get("/api/notes")
    def notes(target: NoteTarget, target_id: str, project_id: str | None = None) -> dict:
        if target == "feature" and project_id is None:
            return {"notes": []}  # a note on a feature belongs to one project, so it never shows up elsewhere
        return {"notes": store.list_notes(target, target_id, project_id if target == "feature" else None)}

    @app.post("/api/notes", status_code=201)
    def add_note(body: NoteCreate) -> Note:
        if not body.text.strip():
            raise _bad("Type a note.", status=422)
        project_id = None
        if body.target == "project":
            project_id = get(body.target_id).id
        elif body.target == "investigation":
            investigation(body.target_id)
        elif body.target == "experiment":
            try:
                store.get_experiment(body.target_id)
            except NotFoundError:
                raise not_found("experiment", body.target_id) from None
        elif body.target == "feature":
            if body.project_id is None:
                raise _bad("A note on a feature belongs to a project.", "Open a project first.", 422)
            project_id = get(body.project_id).id
            set_id, _, rest = body.target_id.partition("/")
            if not set_id or len(parts := rest.split("/")) != 2 or not all(p.isdecimal() for p in parts):
                raise _bad("That is not a feature.", status=422)
        else:
            try:
                job = store.get_job(body.target_id)
            except NotFoundError:
                raise not_found(body.target, body.target_id) from None
            if job.job_type is not (JobType.attribute if body.target == "graph" else JobType.circuit):
                raise _bad(f"That job is not a {body.target}.", status=422)
        now = datetime.now(timezone.utc)
        return store.add_note(Note(id=str(uuid.uuid4()), created_at=now, updated_at=now, text=body.text.strip(), target=body.target,
                                   target_id=body.target_id, project_id=project_id))

    def own_note(note_id: str) -> None:
        try:
            note = store.get_note(note_id)
        except NotFoundError:
            raise not_found("note", note_id) from None
        if note.from_file:
            raise _bad("This note came with the opened project file, so it cannot be changed.", "Write a note of your own.")

    @app.patch("/api/notes/{note_id}")
    def edit_note(note_id: str, body: NoteText) -> Note:
        own_note(note_id)
        if not body.text.strip():
            raise _bad("Type a note, or delete it.", status=422)
        return store.update_note(note_id, body.text.strip())

    @app.delete("/api/notes/{note_id}", status_code=204)
    def delete_note(note_id: str) -> Response:
        own_note(note_id)
        store.delete_note(note_id)
        return Response(status_code=204)

    # -- comparing and the report ---------------------------------------------------------------
    @app.get("/api/compare")
    def comparison(ids: str = Query(description="2 to 4 investigation ids, with commas")) -> dict:
        wanted = list(dict.fromkeys(i for i in ids.split(",") if i))
        if not 2 <= len(wanted) <= 4:
            raise _bad("Pick 2 to 4 investigations.", status=422)
        invs = [investigation(i) for i in wanted]
        if any(i.setup is None for i in invs):
            raise _bad("An investigation without an approved setup has nothing to compare.")
        return compare(agent, invs)

    @app.get("/api/projects/{project_id}/report")
    def report(project_id: str, fmt: Literal["html", "md"] = Query("html", alias="format")) -> Response:
        built = build_project_report(agent, saved, get(project_id), datetime.now(timezone.utc))
        body, media = (render_markdown(built), "text/markdown") if fmt == "md" else (render_html(built), "text/html")
        return Response(content=body.encode("utf-8"), media_type=f"{media}; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{built.filename_stem}.{fmt}"'})

    # -- project files --------------------------------------------------------------------------
    files = pf.ProjectFiles(app, agent, saved)

    @app.get("/api/projects/{project_id}/file/contents")
    def file_contents(project_id: str) -> dict:
        """What the project file would hold, to read before it is saved."""
        return files.listing(get(project_id))

    @app.get("/api/projects/{project_id}/file")
    def save_file(project_id: str, notes: bool = Query(True), captures: bool = Query(False)) -> FileResponse:
        path, name = files.save(get(project_id), notes, captures)
        return FileResponse(path, media_type=FILE_TYPE, filename=name, background=BackgroundTask(os.unlink, path))

    @app.post("/api/projects/open", status_code=201)
    async def open_file(request: Request) -> dict:
        """The body is the project file itself."""
        if request.headers.get("content-type", "").split(";")[0].strip() != FILE_TYPE:
            raise _bad(f"Send the project file as {FILE_TYPE}.", status=415)
        fd, name = tempfile.mkstemp(prefix="aimd-open-", suffix=".zip")
        try:
            with os.fdopen(fd, "wb") as f:
                size = 0
                async for chunk in request.stream():
                    if (size := size + len(chunk)) > pf.MAX_FILE:
                        raise _bad(f"This file is larger than {pf.MAX_FILE // 1_000_000} MB.", "It was not opened.", 413)
                    f.write(chunk)
            return await run_in_threadpool(files.open, Path(name))
        finally:
            Path(name).unlink(missing_ok=True)

    @app.get("/api/investigations/{investigation_id}/setup-file")
    def setup_file(investigation_id: str) -> Response:
        inv = investigation(investigation_id)
        if inv.setup is None:
            raise _bad("Its setup is not approved yet.")
        name, body = pf.setup_file(inv)
        return Response(content=body, media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/setup-file", status_code=201)
    def open_setup(body: dict, project_id: str | None = None) -> dict:
        """Starts an investigation that waits with the setup filled in. Nothing runs before the user approves it."""
        try:
            question, setup, note = pf.read_setup_file(body, agent.registry)
        except ValidationError as exc:
            raise _bad(f"This setup file cannot be used: {pf.first_error(exc)}.", status=422) from None
        except pf.BadFile as exc:
            raise _bad(f"This setup file cannot be used: {exc}.", status=422) from None
        if project_id is not None:
            get(project_id)
        inv = agent.create(question, "rule", project_id=project_id, waiting={"kind": "setup", "setup": setup, "note": note})
        return {"id": inv.id}

    # -- space ----------------------------------------------------------------------------------
    def owners() -> tuple[dict[str, str | None], list[tuple[Experiment, list[JobInfo]]]]:
        owner, items = {}, []
        for at in [None, *(p.id for p in store.list_projects())]:
            for e in store.project_experiments(at):
                jobs = store.list_jobs(e.id)
                items.append((e, jobs))
                owner |= {i: at for i in (e.id, *(j.job_id for j in jobs))}
        return owner, items

    @app.get("/api/storage")
    def storage() -> dict:
        """What takes up space on this computer. Files on a rented machine are not here; they go with the machine."""
        owner, items = owners()
        blank = lambda: {"results": 0, "graphs": 0, "activations": 0, "n_graphs": 0, "n_activations": 0}  # noqa: E731
        size: dict[str | None, dict] = {None: blank(), **{p.id: blank() for p in store.list_projects()}}
        other = {"bytes": 0, "files": 0}
        folders = [("results", Path(store.results_dir))] + ([(k, data_dir / k) for k in BIG] if data_dir else [])
        for kind, folder in folders:
            for f in folder.iterdir() if folder.is_dir() else ():
                try:
                    n = f.stat().st_size if f.is_file() else 0
                except OSError:
                    continue
                name = f.name.lstrip(".").split(".")[0]
                if name in owner:
                    size[owner[name]][kind] += n
                    if kind != "results":
                        size[owner[name]][f"n_{kind}"] += 1
                elif n:
                    other = {"bytes": other["bytes"] + n, "files": other["files"] + 1}
        free = shutil.disk_usage(store.results_dir).free
        titles = {p.id: p.title for p in store.list_projects()}
        rows = [{"project_id": k, "title": titles.get(k, "Not in a project"), **v} for k, v in size.items()]
        return {"projects": sorted(rows, key=lambda r: -(r["results"] + r["graphs"] + r["activations"])), "unknown": other, "free": free,
                "after": {k: text for k, (_, text) in BIG.items()}}

    @app.post("/api/storage/delete-big")
    def delete_big(body: DeleteBig) -> dict:
        """Deletes only files that can be made again. Results, reports and everything they show stay."""
        if body.project_id is not None:
            get(body.project_id)
        experiments = [(e, store.list_jobs(e.id)) for e in store.project_experiments(body.project_id)]
        if any(j.status in (JobStatus.queued, JobStatus.running) for _, jobs in experiments for j in jobs) or any(
                i.status == "running" for i in store.project_investigations(body.project_id)):
            raise _bad("Something in this project is still running, and may need these files.", "Wait until it is done, or stop it.")
        freed = deleted = 0
        for _, jobs in experiments:
            for j in jobs:
                for kind in body.kinds:
                    if j.job_type is BIG[kind][0]:
                        for path in saved.worker_files(j, kinds=(kind,)):
                            n = path.stat().st_size
                            try:
                                path.unlink()
                            except OSError as exc:
                                raise _bad(f"{deleted} files were deleted. One could not be: {exc.strerror}.", "Try again.", 500) from None
                            freed, deleted = freed + n, deleted + 1
        return {"deleted": deleted, "freed": freed}
