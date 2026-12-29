"""Experiment data control (ADR-005 decision 3, PRD §10.4): delete, report and export.

- ``DELETE /api/experiments/{id}`` removes the experiment, its job rows, the results stored under
  its job ids (with their side files) and the worker files named after its job ids in the data
  folder (activation captures, full graphs). Nothing outside the data folder is ever deleted.
- ``GET /api/experiments/{id}/report`` builds the report (aimd.api.report) from saved results.
- ``GET /api/experiments/{id}/export`` zips the experiment, its jobs, saved results and the report.

Report and export never submit jobs. They read saved results; a finished result that was
never opened is fetched from the worker once (read-only) and saved first.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Literal

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from aimd.api.errors import ApiError, not_found
from aimd.api.graph_routes import RESERVE_SUFFIX
from aimd.api.intervention_routes import PARAMS_SUFFIX
from aimd.api.report import Report, build_report, render_html, render_markdown
from aimd.contracts import ErrorCode, Experiment, JobInfo, JobStatus, JobType, Note
from aimd.dictionary.store import DictionaryStore
from aimd.ports import ExperimentStore, NotFoundError
from aimd.registry import Registry, RegistryError

log = logging.getLogger("aimd.api.experiments")

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
SETTINGS_SUFFIX = ".settings"  # what a job was started with; interventions keep theirs under PARAMS_SUFFIX
ACTIVE = (JobStatus.queued, JobStatus.running)
SIDE_FILES = {PARAMS_SUFFIX: "intervene-params.json", SETTINGS_SUFFIX: "settings.json", RESERVE_SUFFIX: "graph-reserve.json"}

LABELS_SUFFIX = ".labels"  # the feature descriptions an experiment from a project file came with, under its own id


def file_labels(saved: Callable[[str], dict | None], experiment_ids: Iterable[str]) -> Callable[[int, int], dict | None]:
    found = {(r["layer"], r["feature"]): r for i in experiment_ids for r in (saved(f"{i}{LABELS_SUFFIX}") or {}).get("labels", [])}
    return lambda layer, feature: found.get((layer, feature))


Refresh = Callable[[JobInfo], JobInfo]


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def install_experiment_routes(app: FastAPI, store: ExperimentStore, reg: Registry, refresh: Refresh,
                              data_dir: Path | None, dictionary_root: Path,
                              fetch_result: Callable[[str], dict] | None = None,
                              plans: Callable[[str], dict] | None = None,
                              notes: Callable[[Experiment], list[Note]] = lambda exp: []) -> SimpleNamespace:

    def get_experiment(experiment_id: str) -> Experiment:
        try:
            return store.get_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None

    def saved(key: str) -> dict | None:
        try:
            return store.get_result(key)
        except (NotFoundError, ValueError):
            return None

    def settings_of(job_id: str) -> dict | None:
        return saved(f"{job_id}{PARAMS_SUFFIX}") or saved(f"{job_id}{SETTINGS_SUFFIX}")

    def worker_files(job: JobInfo, kinds: tuple[str, ...] = ("activations", "graphs", "jobs")) -> list[Path]:
        """Files the worker wrote for this job, when they are in the local data folder."""
        if data_dir is None or not _SAFE_ID.match(job.job_id):
            return []
        candidates: list[Path] = []
        if "activations" in kinds:
            candidates.append(data_dir / "activations" / f"{job.job_id}.parquet")
        if "graphs" in kinds:
            candidates += [data_dir / "graphs" / f"{job.job_id}{end}" for end in (".pt", ".lengths.npy")]
        if "jobs" in kinds:  # the worker's own copy of the job, with its prompt and result
            candidates += [data_dir / folder / f"{job.job_id}{end}" for folder in ("worker_jobs", "worker_jobs_dry_run")
                           for end in (".json", ".result.json")]
        result = saved(job.job_id) if job.status is JobStatus.succeeded else None
        ref = (result or {}).get("storage_ref")
        if isinstance(ref, str) and job.job_id in Path(ref).name:
            kind = "activations" if ref.endswith(".parquet") else "graphs"
            if kind in kinds:
                candidates.append(Path(ref))
        out: list[Path] = []
        for p in candidates:
            if p.is_file() and _inside(p, data_dir) and all(p.resolve() != q.resolve() for q in out):
                out.append(p)
        return out

    def labels_for(exp: Experiment) -> Callable[[int, int], dict | None]:
        if exp.from_file:  # the descriptions that came with the project file, not the ones of this installation
            return file_labels(saved, [exp.id])
        try:
            tc = reg.transcoder_set(exp.load.transcoder_set_id)
            d = DictionaryStore.for_set(tc.id, tc.revision, dictionary_root)
        except (RegistryError, OSError):
            d = None
        if d is None:
            return lambda layer, feature: None

        def lookup(layer: int, feature: int) -> dict | None:
            try:
                return d.label(layer, feature)
            except (OSError, ValueError, KeyError):
                return None
        return lookup

    def fetch_missing(jobs: list[JobInfo]) -> None:
        """A finished job's result is saved by the API the first time it is opened. Fetch any
        that were never opened (read-only: nothing is run), so reports are complete. A worker
        that cannot be reached leaves them listed as not fetched."""
        if fetch_result is None:
            return
        for job in jobs:
            if job.status is JobStatus.succeeded and saved(job.job_id) is None:
                try:
                    fetch_result(job.job_id)
                except Exception:  # noqa: BLE001 - the report lists it as not fetched
                    pass

    def make_report(exp: Experiment, jobs: list[JobInfo], with_notes: bool = True) -> Report:
        fetch_missing(jobs)
        exp = exp if with_notes else exp.model_copy(update={"notes": None})
        return build_report(exp, jobs, saved, labels_for(exp), settings_of,
                            datetime.now(timezone.utc), plans(exp.id) if plans else None, notes(exp) if with_notes else [])

    # -- delete --------------------------------------------------------------------------------
    @app.delete("/api/experiments/{experiment_id}")
    def delete_experiment(experiment_id: str) -> dict:
        get_experiment(experiment_id)
        jobs = store.list_jobs(experiment_id)
        active: list[JobInfo] = []
        for job in jobs:
            if job.status in ACTIVE:
                try:
                    job = refresh(job)  # the stored status may be stale
                except ApiError:
                    pass  # worker unreachable: trust the stored status
            if job.status in ACTIVE:
                active.append(job)
        if active:
            kinds = ", ".join(f"{j.job_type.value} ({j.status.value})" for j in active)
            raise ApiError(
                409, ErrorCode.invalid_request,
                f"This experiment still has {len(active)} job(s) queued or running: {kinds}. It cannot be "
                "deleted until they finish, because the worker would still save results for it.",
                "Wait until the jobs finish, then delete the experiment again.",
            )
        files = [p for j in jobs for p in worker_files(j)]
        try:
            job_ids = store.delete_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None
        removed = 0
        for p in files:
            try:
                p.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError:
                log.exception("could not delete %s", p)
        return {"deleted": True, "experiment_id": experiment_id, "jobs_deleted": len(job_ids),
                "worker_files_deleted": removed}

    # -- report --------------------------------------------------------------------------------
    @app.get("/api/experiments/{experiment_id}/report")
    def experiment_report(experiment_id: str,
                          fmt: Literal["html", "md"] = Query("html", alias="format")) -> Response:
        exp = get_experiment(experiment_id)
        report = make_report(exp, store.list_jobs(experiment_id))
        if fmt == "md":
            body, media, ext = render_markdown(report), "text/markdown; charset=utf-8", "md"
        else:
            body, media, ext = render_html(report), "text/html; charset=utf-8", "html"
        return Response(content=body.encode("utf-8"), media_type=media, headers={
            "Content-Disposition": f'attachment; filename="{report.filename_stem}.{ext}"'})

    # -- export --------------------------------------------------------------------------------
    @app.get("/api/experiments/{experiment_id}/export")
    def experiment_export(experiment_id: str, activations: bool = Query(False)) -> FileResponse:
        exp = get_experiment(experiment_id)
        jobs = store.list_jobs(experiment_id)
        report = make_report(exp, jobs)
        skipped: list[str] = []
        fd, tmp_name = tempfile.mkstemp(prefix="aimd-export-", suffix=".zip")
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                names: list[str] = []

                def put(name: str, data: str | bytes) -> None:
                    zf.writestr(name, data)
                    names.append(name)

                for job in jobs:
                    folder = f"jobs/{job.job_id}" if _SAFE_ID.match(job.job_id) else f"jobs/job-{len(names)}"
                    put(f"{folder}/job.json", json.dumps(job.model_dump(mode="json"), indent=2, ensure_ascii=False))
                    result = saved(job.job_id)
                    if result is not None:
                        put(f"{folder}/result.json", json.dumps(result, ensure_ascii=False))
                    elif job.status is JobStatus.succeeded:
                        skipped.append(f"{job.job_id}: the result has not been fetched from the worker yet "
                                       "(open it in the app, then export again)")
                    for suffix, fname in SIDE_FILES.items():
                        side = saved(f"{job.job_id}{suffix}")
                        if side is not None:
                            put(f"{folder}/{fname}", json.dumps(side, ensure_ascii=False))
                    if job.job_type is JobType.capture_activations and job.status is JobStatus.succeeded:
                        if not activations:
                            skipped.append(f"{job.job_id}: activation capture left out (large); add "
                                           "?activations=true to include it")
                            continue
                        files = worker_files(job, kinds=("activations",))
                        if files:
                            zf.write(files[0], f"{folder}/activations.parquet")
                            names.append(f"{folder}/activations.parquet")
                        else:
                            skipped.append(f"{job.job_id}: the activation capture is not in this machine's data "
                                           "folder (the worker may run elsewhere, or the file was deleted)")
                if plans is not None and (planned := plans(exp.id))["plans"]:
                    put("plans.json", json.dumps(planned, indent=2, ensure_ascii=False))
                put("report.html", render_html(report))
                put("report.md", render_markdown(report))
                manifest = {
                    "format": "aimd.experiment-export",
                    "version": 1,
                    "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "experiment": exp.model_dump(mode="json"),
                    "research_record": {
                        "hypothesis": exp.hypothesis, "expected_result": exp.expected_result,
                        "observed_result": exp.observed_result,
                        "validation_status": exp.validation_status.value, "notes": exp.notes,
                    },
                    "jobs": [j.model_dump(mode="json") for j in jobs],
                    "note": "Each job folder has job.json (status and reproducibility metadata), result.json "
                            "when saved, and graph-reserve.json where it exists. The settings a job was started "
                            "with are in intervene-params.json or settings.json. Jobs other than interventions from "
                            "before 2026-12-27 did not save them; job.json's repro records what is known.",
                    "files": names + ["experiment.json"],
                    "skipped": skipped,
                }
                zf.writestr("experiment.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        except BaseException:
            os.unlink(tmp_name)
            raise
        return FileResponse(tmp_name, media_type="application/zip", filename=f"{report.filename_stem}.zip",
                            background=BackgroundTask(os.unlink, tmp_name))

    return SimpleNamespace(worker_files=worker_files, report=make_report, fetch_missing=fetch_missing, saved=saved, labels_for=labels_for,
                           settings_of=settings_of)
