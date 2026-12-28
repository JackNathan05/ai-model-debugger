"""SQLAlchemy ORM models for experiment storage.

Tables are created with ``Base.metadata.create_all`` for now; Alembic migrations come later,
so any change to these models must be additive until then. A column added to an existing
table must be nullable or have a ``server_default`` and be listed in
``aimd.storage.sql_store._ADDED_COLUMNS`` so databases created before it are upgraded.

All column types are portable (SQLite and PostgreSQL). Pydantic sub-models (LoadConfig,
JobError, ReproMetadata) are stored as JSON produced by ``model_dump(mode="json")``.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator):
    """Timezone-aware UTC datetime that survives SQLite (which drops tzinfo).

    Aware values are converted to UTC before storage; naive values are assumed to already be
    UTC. Values read back are always aware UTC datetimes.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        if dialect.name == "sqlite":
            return value.replace(tzinfo=None)
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


# JSON where Python None is stored as SQL NULL (not the JSON literal 'null').
NullableJSON = JSON(none_as_null=True)


class Base(DeclarativeBase):
    pass


class ExperimentRow(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    load_config: Mapped[dict] = mapped_column(JSON, nullable=False)
    input_token_ids: Mapped[list[int] | None] = mapped_column(NullableJSON, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    # PRD §9.5 experiment record (added after the first release; see _ADDED_COLUMNS).
    hypothesis: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_result: Mapped[str | None] = mapped_column(Text, nullable=True)
    observed_result: Mapped[str | None] = mapped_column(Text, nullable=True)
    validation_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="untested", server_default="untested"
    )
    investigation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)  # ADR-011
    project_id: Mapped[str | None] = mapped_column(String(36), nullable=True)  # ADR-012
    from_file: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")


class JobRow(Base):
    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    error: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)
    result_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    repro: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)

    __table_args__ = (Index("ix_jobs_experiment_created", "experiment_id", "created_at"),)


class PlanRow(Base):
    """A suggested, approved or dismissed experiment (ADR-009)."""

    __tablename__ = "experiment_plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    spec: Mapped[dict] = mapped_column(JSON, nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    test_key: Mapped[str] = mapped_column(String(64), nullable=False)
    approved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    job_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    confirm_job_ids: Mapped[list[str] | None] = mapped_column(NullableJSON, nullable=True)


class InvestigationRow(Base):
    """One question the agent works on (ADR-011)."""

    __tablename__ = "investigations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    chooser: Mapped[str] = mapped_column(String(16), nullable=False)
    share_saved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    waiting: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    hint: Mapped[str | None] = mapped_column(Text, nullable=True)
    setup: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    conclusion: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)
    replay_of: Mapped[str | None] = mapped_column(String(36), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    project_id: Mapped[str | None] = mapped_column(String(36), nullable=True)  # ADR-012
    from_file: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")


class InvestigationStepRow(Base):
    """The record of an investigation. Rows are only added, never changed."""

    __tablename__ = "investigation_steps"

    investigation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("investigations.id", ondelete="CASCADE"), primary_key=True
    )
    n: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    data: Mapped[dict] = mapped_column(JSON, nullable=False)


class ProjectRow(Base):
    """Investigations and experiments about one question (ADR-012). They name their project; deleting it frees them."""

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False, default="")
    findings: Mapped[str] = mapped_column(Text, nullable=False, default="")
    findings_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    from_file: Mapped[dict | None] = mapped_column(NullableJSON, nullable=True)


class NoteRow(Base):
    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    target: Mapped[str] = mapped_column(String(16), nullable=False)
    target_id: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    project_id: Mapped[str | None] = mapped_column(String(36), nullable=True)  # only for notes on a project or a feature
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    from_file: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class SchemaVersionRow(Base):
    """One row: the version of the database's structure (aimd.storage.sql_store.SCHEMA_VERSION)."""

    __tablename__ = "schema_version"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
