"""SQL-backed ExperimentStore (SQLite by default, portable to PostgreSQL).

Schema: see aimd.storage.models. Tables are created with ``create_all`` at start-up;
Alembic migrations come later. Until then, columns added to existing tables are listed in
``_ADDED_COLUMNS`` and added with ``ALTER TABLE ... ADD COLUMN`` when missing (idempotent),
so a database created by an older version keeps its rows.

Design notes
- One short-lived Session per call (``sessionmaker``), so one store instance can be shared by
  FastAPI worker threads. SQLite connections use ``check_same_thread=False``.
- Every write runs in a single transaction; on any error it is rolled back, so a failed write
  never leaves partial data behind (PRD 10.2). On SQLite each transaction starts with
  ``BEGIN IMMEDIATE`` so read-check-write sequences (e.g. token-id immutability) are atomic
  across threads and processes. Foreign keys and WAL journal mode are enabled per connection.
- Job results (attribution graphs can be several MB) are JSON files in ``results_dir``,
  written atomically (temp file + ``os.replace``); the DB only holds the path (``result_ref``).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from aimd.contracts import (
    Experiment,
    ExperimentCreate,
    ExperimentPlan,
    ExperimentUpdate,
    Investigation,
    InvestigationStep,
    JobInfo,
    PlanSpec,
)
from aimd.ports import NotFoundError, PlanConflict
from aimd.storage.models import Base, ExperimentRow, InvestigationRow, InvestigationStepRow, JobRow, PlanRow

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


def _belongs_to(name: str, job_id: str) -> bool:
    """Whether a file in results_dir is stored under job_id: "<job_id>.json", a side file
    "<job_id>.<suffix>.json" (suffix without dots, e.g. graph-reserve), or a temp file left by an
    interrupted save_result (".<key>.<random>.tmp")."""
    if name == f"{job_id}.json":
        return True
    if name.startswith(f"{job_id}.") and name.endswith(".json"):
        middle = name[len(job_id) + 1:-len(".json")]
        return bool(middle) and "." not in middle
    if name.startswith(f".{job_id}.") and name.endswith(".tmp"):
        middle = name[len(job_id) + 2:-len(".tmp")]
        return bool(middle) and middle.count(".") <= 1
    return False

# Columns added after a table was first released: (table, column, DDL type and constraints).
# Each must be nullable or carry a default so existing rows stay valid.
_ADDED_COLUMNS: list[tuple[str, str, str]] = [
    ("experiments", "hypothesis", "TEXT"),
    ("experiments", "expected_result", "TEXT"),
    ("experiments", "observed_result", "TEXT"),
    ("experiments", "validation_status", "VARCHAR(16) NOT NULL DEFAULT 'untested'"),
    ("experiment_plans", "confirm_job_ids", "JSON"),
    ("experiments", "investigation_id", "VARCHAR(36)"),
]


def migrate_schema(engine: Engine) -> list[str]:
    """Add any missing columns from ``_ADDED_COLUMNS``. Idempotent; returns what was added."""
    added: list[str] = []
    with engine.begin() as conn:
        insp = inspect(conn)
        tables = set(insp.get_table_names())
        for table, column, ddl in _ADDED_COLUMNS:
            if table not in tables:
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            if column in existing:
                continue
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
            added.append(f"{table}.{column}")
    return added


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SqlExperimentStore:
    """ExperimentStore backed by SQLAlchemy plus a directory of JSON result files."""

    def __init__(self, db_url: str = "sqlite:///data/aimd.db", results_dir: str | Path = "data/results") -> None:
        url = make_url(db_url)
        self._is_sqlite = url.get_backend_name() == "sqlite"
        engine_kwargs: dict = {}
        if self._is_sqlite:
            database = url.database
            in_memory = not database or database == ":memory:" or "mode=memory" in str(url)
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
            if in_memory:
                engine_kwargs["poolclass"] = StaticPool
            elif not database.startswith("file:"):
                Path(database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        else:
            engine_kwargs["pool_pre_ping"] = True

        self._engine: Engine = create_engine(url, **engine_kwargs)
        if self._is_sqlite:
            self._install_sqlite_hooks(self._engine)

        Base.metadata.create_all(self._engine)
        migrate_schema(self._engine)
        self._sessions = sessionmaker(bind=self._engine, expire_on_commit=False)

        self._results_dir = Path(results_dir).expanduser().resolve()
        self._results_dir.mkdir(parents=True, exist_ok=True)

        self._clock_lock = threading.Lock()
        self._last_created: datetime | None = None

    # ------------------------------------------------------------------ infrastructure

    @staticmethod
    def _install_sqlite_hooks(engine: Engine) -> None:
        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_conn, _record):
            # Let SQLAlchemy (not pysqlite) control transactions, so BEGIN covers reads too.
            dbapi_conn.isolation_level = None
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()

        @event.listens_for(engine, "begin")
        def _on_begin(conn):
            conn.exec_driver_sql("BEGIN IMMEDIATE")

    @contextmanager
    def _tx(self) -> Iterator[Session]:
        """One session, one transaction: commit on success, roll back on any error."""
        with self._sessions() as session:
            with session.begin():
                yield session

    def close(self) -> None:
        """Release pooled connections (useful for tests and shutdown)."""
        self._engine.dispose()

    @property
    def results_dir(self) -> Path:
        return self._results_dir

    def _next_created_at(self) -> datetime:
        """Strictly increasing creation time within this process, so newest-first order is stable."""
        with self._clock_lock:
            now = _utcnow()
            if self._last_created is not None and now <= self._last_created:
                now = self._last_created + timedelta(microseconds=1)
            self._last_created = now
            return now

    # ------------------------------------------------------------------ conversion

    @staticmethod
    def _to_experiment(row: ExperimentRow) -> Experiment:
        return Experiment.model_validate(
            {
                "id": row.id,
                "title": row.title,
                "prompt": row.prompt,
                "load": row.load_config,
                "input_token_ids": row.input_token_ids,
                "created_at": row.created_at,
                "notes": row.notes,
                "hypothesis": row.hypothesis,
                "expected_result": row.expected_result,
                "observed_result": row.observed_result,
                "validation_status": row.validation_status or "untested",
                "investigation_id": row.investigation_id,
            }
        )

    @staticmethod
    def _to_job(row: JobRow) -> JobInfo:
        return JobInfo.model_validate(
            {
                "job_id": row.job_id,
                "experiment_id": row.experiment_id,
                "job_type": row.job_type,
                "status": row.status,
                "progress": row.progress,
                "message": row.message,
                "created_at": row.created_at,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
                "error": row.error,
                "result_ref": row.result_ref,
                "repro": row.repro,
            }
        )

    @staticmethod
    def _apply_job(row: JobRow, job: JobInfo) -> None:
        data = job.model_dump(mode="json")
        row.experiment_id = job.experiment_id
        row.job_type = data["job_type"]
        row.status = data["status"]
        row.progress = job.progress
        row.message = job.message
        row.created_at = job.created_at
        row.started_at = job.started_at
        row.finished_at = job.finished_at
        row.error = data["error"]
        # A JobInfo refreshed from the worker has no result_ref; keep the one we recorded.
        if job.result_ref is not None:
            row.result_ref = job.result_ref
        row.repro = data["repro"]

    @staticmethod
    def _get_experiment_row(session: Session, experiment_id: str) -> ExperimentRow:
        row = session.get(ExperimentRow, experiment_id)
        if row is None:
            raise NotFoundError(f"experiment {experiment_id!r} not found")
        return row

    # ------------------------------------------------------------------ experiments

    def create_experiment(self, data: ExperimentCreate, investigation_id: str | None = None) -> Experiment:
        row = ExperimentRow(
            id=str(uuid.uuid4()),
            title=data.title,
            prompt=data.prompt,
            load_config=data.load.model_dump(mode="json"),
            input_token_ids=None,
            notes=None,
            created_at=self._next_created_at(),
            hypothesis=data.hypothesis,
            expected_result=data.expected_result,
            observed_result=data.observed_result,
            validation_status=data.validation_status.value,
            investigation_id=investigation_id,
        )
        with self._tx() as session:
            session.add(row)
            session.flush()
            return self._to_experiment(row)

    def get_experiment(self, experiment_id: str) -> Experiment:
        with self._tx() as session:
            return self._to_experiment(self._get_experiment_row(session, experiment_id))

    def list_experiments(self, limit: int = 50, offset: int = 0) -> list[Experiment]:
        if limit < 0 or offset < 0:
            raise ValueError("limit and offset must be >= 0")
        stmt = (
            select(ExperimentRow)
            .order_by(ExperimentRow.created_at.desc(), ExperimentRow.id.desc())
            .limit(limit)
            .offset(offset)
        )
        with self._tx() as session:
            return [self._to_experiment(r) for r in session.scalars(stmt)]

    def set_input_token_ids(self, experiment_id: str, token_ids: list[int]) -> Experiment:
        ids = [int(t) for t in token_ids]
        with self._tx() as session:
            row = self._get_experiment_row(session, experiment_id)
            if row.input_token_ids is not None:
                if list(row.input_token_ids) != ids:
                    raise ValueError(
                        f"experiment {experiment_id!r} already has different input_token_ids; "
                        "token ids are immutable once set (ADR-001 obs. 6)"
                    )
                return self._to_experiment(row)
            row.input_token_ids = ids
            session.flush()
            return self._to_experiment(row)

    def update_experiment(self, experiment_id: str, update: ExperimentUpdate) -> Experiment:
        with self._tx() as session:
            row = self._get_experiment_row(session, experiment_id)
            for name, value in update.changes().items():
                setattr(row, name, value.value if name == "validation_status" else value)
            session.flush()
            return self._to_experiment(row)

    def update_notes(self, experiment_id: str, notes: str | None) -> Experiment:
        return self.update_experiment(experiment_id, ExperimentUpdate(notes=notes))

    def delete_experiment(self, experiment_id: str) -> list[str]:
        """Delete an experiment, its job rows and every result file keyed by its job ids
        ("<job_id>.json" and side files such as "<job_id>.graph-reserve.json"). Only files inside
        ``results_dir`` are touched. Returns the deleted job ids; raises NotFoundError."""
        with self._tx() as session:
            row = self._get_experiment_row(session, experiment_id)
            job_rows = list(session.scalars(select(JobRow).where(JobRow.experiment_id == experiment_id)))
            job_ids = [j.job_id for j in job_rows]
            # Ids of other experiments' jobs that extend one of these ids ("<id>.x"): their files
            # look like side files of ours and must be kept.
            others = [
                jid for jid in session.scalars(select(JobRow.job_id).where(JobRow.experiment_id != experiment_id))
                if any(jid.startswith(f"{j}.") for j in job_ids)
            ]
            for j in job_rows:
                session.delete(j)
            session.flush()
            session.delete(row)
        for path in self.result_files(job_ids, keep=others):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        return job_ids

    def result_files(self, job_ids: list[str], keep: list[str] | None = None) -> list[Path]:
        """Every file in ``results_dir`` stored under these job ids: the result, its side files
        ("<job_id>.<suffix>.json") and leftover temp files from interrupted writes. Files that
        also match a job id in ``keep`` are left out."""
        wanted = {j for j in job_ids if _SAFE_ID.match(j)}
        keep = keep or []
        if not wanted:
            return []
        out: list[Path] = []
        for path in self._results_dir.iterdir():
            if not path.is_file() or any(_belongs_to(path.name, k) for k in keep):
                continue
            if any(_belongs_to(path.name, j) for j in wanted):
                out.append(path)
        return sorted(out)

    # ------------------------------------------------------------------ jobs

    def save_job(self, job: JobInfo) -> JobInfo:
        for attempt in range(3):
            try:
                with self._tx() as session:
                    self._get_experiment_row(session, job.experiment_id)
                    row = session.get(JobRow, job.job_id)
                    if row is None:
                        row = JobRow(job_id=job.job_id)
                        self._apply_job(row, job)
                        session.add(row)
                    else:
                        self._apply_job(row, job)
                    session.flush()
                    return self._to_job(row)
            except IntegrityError:
                # Lost an insert race with another writer of the same job_id: retry as update.
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    def get_job(self, job_id: str) -> JobInfo:
        with self._tx() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                raise NotFoundError(f"job {job_id!r} not found")
            return self._to_job(row)

    def list_jobs(self, experiment_id: str) -> list[JobInfo]:
        stmt = (
            select(JobRow)
            .where(JobRow.experiment_id == experiment_id)
            .order_by(JobRow.created_at.asc(), JobRow.job_id.asc())
        )
        with self._tx() as session:  # unknown experiment -> [] (callers check via get_experiment)
            return [self._to_job(r) for r in session.scalars(stmt)]

    # ------------------------------------------------------------------ planned experiments

    @staticmethod
    def _to_plan(row: PlanRow) -> ExperimentPlan:
        return ExperimentPlan.model_validate({c.name: getattr(row, c.name) for c in PlanRow.__table__.columns})

    @staticmethod
    def _plan_row(session: Session, plan_id: str) -> PlanRow:
        row = session.get(PlanRow, plan_id)
        if row is None:
            raise NotFoundError(f"planned experiment {plan_id!r} not found")
        return row

    def save_plans(self, experiment_id: str, plans: list[ExperimentPlan],
                   replace_suggested: bool = False) -> list[ExperimentPlan]:
        with self._tx() as session:
            self._get_experiment_row(session, experiment_id)
            if replace_suggested:
                for row in session.scalars(select(PlanRow).where(
                        PlanRow.experiment_id == experiment_id, PlanRow.status == "suggested")):
                    session.delete(row)
            for p in plans:
                session.add(PlanRow(id=p.id, experiment_id=experiment_id, created_at=self._next_created_at(), status=p.status,
                                    spec=p.spec.model_dump(mode="json"), fingerprint=p.fingerprint, test_key=p.test_key,
                                    approved_at=p.approved_at, job_ids=list(p.job_ids)))
        return self.list_plans(experiment_id)

    def get_plan(self, plan_id: str) -> ExperimentPlan:
        with self._tx() as session:
            return self._to_plan(self._plan_row(session, plan_id))

    def list_plans(self, experiment_id: str) -> list[ExperimentPlan]:
        with self._tx() as session:
            return [self._to_plan(r) for r in session.scalars(
                select(PlanRow).where(PlanRow.experiment_id == experiment_id).order_by(PlanRow.created_at, PlanRow.id))]

    def edit_plan(self, plan_id: str, spec: PlanSpec, fingerprint: str, test_key: str) -> ExperimentPlan:
        with self._tx() as session:
            row = self._plan_row(session, plan_id)
            if row.status != "suggested":
                raise PlanConflict(f"plan is {row.status}")
            row.spec, row.fingerprint, row.test_key = spec.model_dump(mode="json"), fingerprint, test_key
            session.flush()
            return self._to_plan(row)

    def move_plan(self, plan_id: str, frm: str, to: str, fingerprint: str | None = None) -> ExperimentPlan:
        with self._tx() as session:
            row = self._plan_row(session, plan_id)
            if row.status != frm or (fingerprint is not None and row.fingerprint != fingerprint):
                raise PlanConflict(f"plan is {row.status}")
            row.status = to
            row.approved_at = _utcnow() if to == "approved" else None
            session.flush()
            return self._to_plan(row)

    def set_plan_jobs(self, plan_id: str, job_ids: list[str], confirm_job_ids: list[str] | None = None) -> ExperimentPlan:
        with self._tx() as session:
            row = self._plan_row(session, plan_id)
            row.job_ids = list(job_ids)
            if confirm_job_ids is not None:
                row.confirm_job_ids = list(confirm_job_ids)
            session.flush()
            return self._to_plan(row)

    # ------------------------------------------------------------------ investigations

    @staticmethod
    def _to_investigation(row: InvestigationRow) -> Investigation:
        return Investigation.model_validate({c.name: getattr(row, c.name) for c in InvestigationRow.__table__.columns})

    @staticmethod
    def _investigation_row(session: Session, investigation_id: str) -> InvestigationRow:
        row = session.get(InvestigationRow, investigation_id)
        if row is None:
            raise NotFoundError(f"investigation {investigation_id!r} not found")
        return row

    def create_investigation(self, inv: Investigation) -> Investigation:
        with self._tx() as session:
            session.add(InvestigationRow(**{**inv.model_dump(), "created_at": self._next_created_at(),
                                            "setup": inv.setup.model_dump(mode="json") if inv.setup else None}))
        return self.get_investigation(inv.id)

    def get_investigation(self, investigation_id: str) -> Investigation:
        with self._tx() as session:
            return self._to_investigation(self._investigation_row(session, investigation_id))

    def list_investigations(self, statuses: list[str] | None = None) -> list[Investigation]:
        stmt = select(InvestigationRow).order_by(InvestigationRow.created_at.desc(), InvestigationRow.id.desc())
        if statuses is not None:
            stmt = stmt.where(InvestigationRow.status.in_(statuses))
        with self._tx() as session:
            return [self._to_investigation(r) for r in session.scalars(stmt)]

    def update_investigation(self, investigation_id: str, **changes) -> Investigation:
        with self._tx() as session:
            row = self._investigation_row(session, investigation_id)
            for name, value in changes.items():
                setattr(row, name, value)
            session.flush()
            return self._to_investigation(row)

    def delete_investigation(self, investigation_id: str) -> None:
        with self._tx() as session:
            session.delete(self._investigation_row(session, investigation_id))

    def add_step(self, investigation_id: str, kind: str, data: dict) -> InvestigationStep:
        with self._tx() as session:
            self._investigation_row(session, investigation_id)
            last = session.scalar(select(func.max(InvestigationStepRow.n)).where(
                InvestigationStepRow.investigation_id == investigation_id))
            row = InvestigationStepRow(investigation_id=investigation_id, n=(last or 0) + 1, created_at=_utcnow(), kind=kind, data=data)
            session.add(row)
            session.flush()
            return InvestigationStep(n=row.n, created_at=row.created_at, kind=kind, data=data)

    def list_steps(self, investigation_id: str) -> list[InvestigationStep]:
        with self._tx() as session:
            return [InvestigationStep(n=r.n, created_at=r.created_at, kind=r.kind, data=r.data) for r in session.scalars(
                select(InvestigationStepRow).where(InvestigationStepRow.investigation_id == investigation_id)
                .order_by(InvestigationStepRow.n))]

    def investigation_experiments(self, investigation_id: str) -> list[Experiment]:
        with self._tx() as session:
            return [self._to_experiment(r) for r in session.scalars(
                select(ExperimentRow).where(ExperimentRow.investigation_id == investigation_id)
                .order_by(ExperimentRow.created_at, ExperimentRow.id))]

    # ------------------------------------------------------------------ results

    def _result_path(self, job_id: str) -> Path:
        if not _SAFE_ID.match(job_id):
            raise ValueError(f"unsafe job id for a result file name: {job_id!r}")
        return self._results_dir / f"{job_id}.json"

    def save_result(self, job_id: str, result: dict) -> str:
        path = self._result_path(job_id)
        # Serialize first: a non-serializable result fails before touching the disk.
        payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=f".{job_id}.", suffix=".tmp", dir=self._results_dir)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            self._replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise

        result_ref = str(path)
        with self._tx() as session:
            row = session.get(JobRow, job_id)
            if row is not None:
                row.result_ref = result_ref
        return result_ref

    @staticmethod
    def _replace(src: str, dst: Path) -> None:
        # On Windows os.replace can fail briefly while another thread has dst open for reading.
        for attempt in range(10):
            try:
                os.replace(src, dst)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05)

    def get_result(self, job_id: str) -> dict:
        try:
            path = self._result_path(job_id)
        except ValueError:
            raise NotFoundError(f"result for job {job_id!r} not found") from None
        for attempt in range(10):
            try:
                return json.loads(path.read_bytes().decode("utf-8"))
            except FileNotFoundError:
                raise NotFoundError(f"result for job {job_id!r} not found") from None
            except PermissionError:  # on Windows, while another thread is just replacing it
                if attempt == 9:
                    raise
                time.sleep(0.05)
        raise AssertionError("unreachable")
