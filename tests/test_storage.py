import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aimd.contracts import (
    ErrorCode,
    ExperimentCreate,
    ExperimentUpdate,
    GenerationSettings,
    JobError,
    JobInfo,
    JobStatus,
    JobType,
    LoadConfig,
    OffloadMode,
    ValidationStatus,
    ReproMetadata,
    SoftwareVersions,
)
from aimd.ports import ExperimentStore, NotFoundError
from aimd.registry import DType
from aimd.storage import SqlExperimentStore
from aimd.storage import sql_store as sql_store_module

T0 = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)


@pytest.fixture
def paths(tmp_path: Path) -> tuple[str, Path]:
    return f"sqlite:///{(tmp_path / 'db' / 'aimd.db').as_posix()}", tmp_path / "results"


@pytest.fixture
def store(paths):
    s = SqlExperimentStore(db_url=paths[0], results_dir=paths[1])
    yield s
    s.close()


def _load() -> LoadConfig:
    return LoadConfig(
        model_id="gemma-2-2b",
        transcoder_set_id="gemma-scope-2b-transcoders",
        dtype=DType.bfloat16,
        lazy_encoder=True,
        lazy_decoder=False,
        offload=OffloadMode.cpu,
    )


def _create(store, prompt="The capital of France is", title=None):
    return store.create_experiment(ExperimentCreate(title=title, prompt=prompt, load=_load()))


def _job(experiment_id: str, job_id: str = "job-1", **kw) -> JobInfo:
    base = dict(
        job_id=job_id,
        experiment_id=experiment_id,
        job_type=JobType.attribute,
        status=JobStatus.queued,
        created_at=T0,
    )
    base.update(kw)
    return JobInfo(**base)


def _full_job(experiment_id: str) -> JobInfo:
    return _job(
        experiment_id,
        status=JobStatus.failed,
        progress=0.5,
        message="halfway",
        started_at=T0 + timedelta(seconds=1),
        finished_at=T0 + timedelta(seconds=2, microseconds=7),
        error=JobError(code=ErrorCode.out_of_memory, message="Ran out of GPU memory", hint="Try lazy_encoder"),
        result_ref=None,
        repro=ReproMetadata(
            model_id="gemma-2-2b",
            model_revision="abc123",
            transcoder_set_id="gemma-scope-2b-transcoders",
            transcoder_revision="def456",
            dtype=DType.bfloat16,
            lazy_encoder=True,
            lazy_decoder=False,
            offload=OffloadMode.cpu,
            seed=42,
            generation=GenerationSettings(max_new_tokens=8, temperature=0.7, top_p=0.9, seed=42),
            input_token_ids=[2, 651, 6037, 576, 6081, 603],
            tokenizer_repo="google/gemma-2-2b",
            software=SoftwareVersions(python="3.11.9", torch="2.4.0", cuda="12.1", circuit_tracer="0.1"),
            worker_id="local-pc",
            device_name="NVIDIA GeForce RTX 2060",
        ),
    )


# --------------------------------------------------------------------------- experiments


def test_protocol_and_folders_created(store, paths):
    assert isinstance(store, ExperimentStore)
    assert Path(paths[0].removeprefix("sqlite:///")).exists()
    assert paths[1].is_dir()


def test_sqlite_pragmas(store):
    with store._engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar().lower() == "wal"


def test_create_and_get_roundtrip(store):
    exp = _create(store, title="Paris")
    assert len(exp.id) == 36
    assert exp.created_at.tzinfo is not None and exp.created_at.utcoffset() == timedelta(0)
    assert exp.input_token_ids is None and exp.notes is None
    got = store.get_experiment(exp.id)
    assert got == exp
    assert got.load == _load()
    assert got.model_dump(mode="json") == exp.model_dump(mode="json")


def test_list_newest_first_and_pagination(store):
    created = [_create(store, prompt=f"p{i}") for i in range(5)]
    listed = store.list_experiments()
    assert [e.id for e in listed] == [e.id for e in reversed(created)]
    assert [e.prompt for e in store.list_experiments(limit=2)] == ["p4", "p3"]
    assert [e.prompt for e in store.list_experiments(limit=2, offset=2)] == ["p2", "p1"]
    assert [e.prompt for e in store.list_experiments(limit=2, offset=4)] == ["p0"]
    assert store.list_experiments(limit=10, offset=10) == []


def test_update_notes(store):
    exp = _create(store)
    assert store.update_notes(exp.id, "looks like a capital-city feature").notes == "looks like a capital-city feature"
    assert store.get_experiment(exp.id).notes == "looks like a capital-city feature"
    assert store.update_notes(exp.id, None).notes is None


def test_record_fields_default_and_create(store):
    exp = _create(store)
    assert (exp.hypothesis, exp.expected_result, exp.observed_result) == (None, None, None)
    assert exp.validation_status is ValidationStatus.untested
    exp2 = store.create_experiment(
        ExperimentCreate(prompt="p", load=_load(), hypothesis="h", expected_result="e",
                         observed_result="o", validation_status=ValidationStatus.inconclusive)
    )
    got = store.get_experiment(exp2.id)
    assert got == exp2
    assert (got.hypothesis, got.expected_result, got.observed_result) == ("h", "e", "o")
    assert got.validation_status is ValidationStatus.inconclusive


def test_update_experiment_partial(store):
    exp = _create(store, title="t0")
    store.update_notes(exp.id, "n")
    got = store.update_experiment(exp.id, ExperimentUpdate(hypothesis="h", validation_status="supported"))
    assert got.hypothesis == "h" and got.validation_status is ValidationStatus.supported
    assert got.notes == "n" and got.title == "t0" and got.expected_result is None
    got = store.update_experiment(exp.id, ExperimentUpdate(title=None, observed_result="o", hypothesis=None))
    assert got.title is None and got.observed_result == "o" and got.hypothesis is None
    assert got.notes == "n" and got.validation_status is ValidationStatus.supported
    assert store.get_experiment(exp.id) == got
    with pytest.raises(NotFoundError):
        store.update_experiment("nope", ExperimentUpdate(notes="x"))


def test_experiment_update_validation():
    with pytest.raises(ValueError):
        ExperimentUpdate()
    with pytest.raises(ValueError):
        ExperimentUpdate(validation_status=None)
    with pytest.raises(ValueError):
        ExperimentUpdate(validation_status="maybe")
    assert ExperimentUpdate(notes=None).changes() == {"notes": None}


_OLD_EXPERIMENTS_DDL = """
CREATE TABLE experiments (
    id VARCHAR(36) NOT NULL PRIMARY KEY,
    title TEXT,
    prompt TEXT NOT NULL,
    load_config JSON NOT NULL,
    input_token_ids JSON,
    notes TEXT,
    created_at DATETIME NOT NULL
)
"""


def test_migration_from_old_schema(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(_OLD_EXPERIMENTS_DDL)
    conn.execute("CREATE INDEX ix_experiments_created_at ON experiments (created_at)")
    conn.execute(
        "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("old-1", "old title", "The capital of France is", _load().model_dump_json(), "[1, 2]",
         "old notes", "2026-01-02 03:04:05.000000"),
    )
    conn.commit()
    conn.close()

    url = f"sqlite:///{db.as_posix()}"
    s = SqlExperimentStore(db_url=url, results_dir=tmp_path / "results")
    try:
        old = s.get_experiment("old-1")
        assert old.title == "old title" and old.notes == "old notes" and old.input_token_ids == [1, 2]
        assert old.prompt == "The capital of France is" and old.load == _load()
        assert old.hypothesis is None and old.validation_status is ValidationStatus.untested
        updated = s.update_experiment("old-1", ExperimentUpdate(hypothesis="h", validation_status="refuted"))
        assert updated.hypothesis == "h" and updated.notes == "old notes"
        new = _create(s)
        assert [e.id for e in s.list_experiments()] == [new.id, "old-1"]
        # Idempotent: running it again adds nothing.
        assert sql_store_module.migrate_schema(s._engine) == []
    finally:
        s.close()

    s2 = SqlExperimentStore(db_url=url, results_dir=tmp_path / "results")  # reopen: no ALTER errors
    try:
        assert s2.get_experiment("old-1").validation_status is ValidationStatus.refuted
    finally:
        s2.close()

    conn = sqlite3.connect(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)")}
    conn.close()
    assert {"hypothesis", "expected_result", "observed_result", "validation_status"} <= cols


def test_migrate_schema_on_fresh_db_is_noop(store):
    assert sql_store_module.migrate_schema(store._engine) == []


def test_not_found_paths(store):
    with pytest.raises(NotFoundError):
        store.get_experiment("nope")
    with pytest.raises(NotFoundError):
        store.update_notes("nope", "x")
    with pytest.raises(NotFoundError):
        store.set_input_token_ids("nope", [1])
    with pytest.raises(NotFoundError):
        store.get_job("nope")
    with pytest.raises(NotFoundError):
        store.get_result("nope")
    with pytest.raises(NotFoundError):
        store.get_result("../../etc/passwd")
    with pytest.raises(NotFoundError):
        store.save_job(_job("no-such-experiment"))
    with pytest.raises(NotFoundError):
        store.get_job("job-1")  # the failed save left nothing behind
    assert store.list_jobs("nope") == []


def test_token_ids_are_immutable(store):
    exp = _create(store)
    assert store.set_input_token_ids(exp.id, [2, 651, 6037]).input_token_ids == [2, 651, 6037]
    assert store.set_input_token_ids(exp.id, [2, 651, 6037]).input_token_ids == [2, 651, 6037]  # no-op
    with pytest.raises(ValueError):
        store.set_input_token_ids(exp.id, [2, 651])
    assert store.get_experiment(exp.id).input_token_ids == [2, 651, 6037]


# --------------------------------------------------------------------------- jobs


def test_job_exact_roundtrip(store):
    exp = _create(store)
    job = _full_job(exp.id)
    saved = store.save_job(job)
    assert saved == job
    got = store.get_job(job.job_id)
    assert got == job
    assert got.model_dump(mode="json") == job.model_dump(mode="json")
    assert got.repro == job.repro and got.error == job.error


def test_job_upsert(store):
    exp = _create(store)
    store.save_job(_job(exp.id))
    store.save_job(_job(exp.id, status=JobStatus.running, progress=0.3, started_at=T0 + timedelta(seconds=1)))
    got = store.get_job("job-1")
    assert got.status is JobStatus.running and got.progress == 0.3
    assert got.started_at == T0 + timedelta(seconds=1)
    assert len(store.list_jobs(exp.id)) == 1


def test_list_jobs_oldest_first(store):
    exp = _create(store)
    other = _create(store)
    store.save_job(_job(exp.id, "c", created_at=T0 + timedelta(seconds=2)))
    store.save_job(_job(exp.id, "a", created_at=T0))
    store.save_job(_job(exp.id, "b", created_at=T0 + timedelta(seconds=1)))
    store.save_job(_job(other.id, "z", created_at=T0))
    assert [j.job_id for j in store.list_jobs(exp.id)] == ["a", "b", "c"]
    assert [j.job_id for j in store.list_jobs(other.id)] == ["z"]


def test_non_utc_timestamps_normalised(store):
    exp = _create(store)
    plus2 = timezone(timedelta(hours=2))
    store.save_job(_job(exp.id, created_at=datetime(2026, 1, 2, 5, 0, tzinfo=plus2)))
    got = store.get_job("job-1").created_at
    assert got == datetime(2026, 1, 2, 3, 0, tzinfo=timezone.utc)
    assert got.utcoffset() == timedelta(0)


def test_failed_write_rolls_back(store, monkeypatch):
    exp = _create(store)
    store.save_job(_job(exp.id, message="original"))

    original_apply = SqlExperimentStore._apply_job

    def half_apply(row, job):
        original_apply(row, job)
        raise RuntimeError("crash mid-write")

    monkeypatch.setattr(SqlExperimentStore, "_apply_job", staticmethod(half_apply))
    with pytest.raises(RuntimeError):
        store.save_job(_job(exp.id, status=JobStatus.failed, message="corrupted"))
    with pytest.raises(RuntimeError):
        store.save_job(_job(exp.id, "job-2"))
    monkeypatch.undo()

    got = store.get_job("job-1")
    assert got.status is JobStatus.queued and got.message == "original"
    with pytest.raises(NotFoundError):
        store.get_job("job-2")
    assert store.get_experiment(exp.id) == exp


# --------------------------------------------------------------------------- results


def test_result_roundtrip_and_ref_recorded(store, paths):
    exp = _create(store)
    store.save_job(_job(exp.id))
    result = {
        "kind": "attribute",
        "input_tokens": ["<bos>", "The", " café"],
        "nodes": [{"id": f"f:L{i}:P1:{i * 7}", "activation": i / 3} for i in range(2000)],
        "edges": [],
    }
    ref = store.save_result("job-1", result)
    assert Path(ref) == paths[1].resolve() / "job-1.json"
    assert store.get_result("job-1") == result
    assert store.get_job("job-1").result_ref == ref
    # A later refresh from the worker (no result_ref) must not drop the recorded ref.
    store.save_job(_job(exp.id, status=JobStatus.succeeded))
    assert store.get_job("job-1").result_ref == ref


def test_result_for_unknown_job_still_written(store):
    ref = store.save_result("orphan", {"a": 1})
    assert Path(ref).exists() and store.get_result("orphan") == {"a": 1}


def test_result_write_is_atomic(store, monkeypatch):
    store.save_result("job-1", {"v": 1})

    with pytest.raises(TypeError):
        store.save_result("job-1", {"v": object()})  # not serialisable
    assert store.get_result("job-1") == {"v": 1}

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sql_store_module.os, "replace", boom)
    with pytest.raises(OSError):
        store.save_result("job-1", {"v": 2})
    monkeypatch.undo()

    assert store.get_result("job-1") == {"v": 1}
    assert sorted(p.name for p in store.results_dir.iterdir()) == ["job-1.json"]  # no temp files left

    store.save_result("job-1", {"v": 3})
    assert store.get_result("job-1") == {"v": 3}


def test_unsafe_result_id_rejected(store):
    with pytest.raises(ValueError):
        store.save_result("../evil", {})


# --------------------------------------------------------------------------- persistence / concurrency


def test_persistence_across_instances(paths):
    s1 = SqlExperimentStore(db_url=paths[0], results_dir=paths[1])
    exp = _create(s1)
    s1.set_input_token_ids(exp.id, [1, 2, 3])
    job = _full_job(exp.id)
    s1.save_job(job)
    s1.save_result(job.job_id, {"x": [1, 2]})
    s1.close()

    s2 = SqlExperimentStore(db_url=paths[0], results_dir=paths[1])
    try:
        got = s2.get_experiment(exp.id)
        assert got.input_token_ids == [1, 2, 3] and got.load == exp.load and got.created_at == exp.created_at
        stored_job = s2.get_job(job.job_id)
        assert stored_job.model_copy(update={"result_ref": None}) == job
        assert stored_job.result_ref is not None
        assert s2.get_result(job.job_id) == {"x": [1, 2]}
    finally:
        s2.close()


def test_concurrent_save_job(store):
    exp = _create(store)
    n_threads, per_thread = 8, 15
    errors: list[BaseException] = []
    barrier = threading.Barrier(n_threads)

    def worker(t: int):
        try:
            barrier.wait()
            for i in range(per_thread):
                store.save_job(_job(exp.id, f"t{t}-j{i}", created_at=T0 + timedelta(milliseconds=t * 100 + i)))
                # Every thread also hammers one shared job id (upsert race).
                store.save_job(_job(exp.id, "shared", status=JobStatus.running, progress=i / per_thread))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    jobs = store.list_jobs(exp.id)
    assert len(jobs) == n_threads * per_thread + 1
    assert store.get_job("shared").status is JobStatus.running


def test_concurrent_set_token_ids_only_one_wins(store):
    exp = _create(store)
    outcomes: list[str] = []
    lock = threading.Lock()

    def worker(t: int):
        try:
            store.set_input_token_ids(exp.id, [t, t + 1])
            res = "ok"
        except ValueError:
            res = "conflict"
        with lock:
            outcomes.append(res)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert outcomes.count("ok") == 1 and outcomes.count("conflict") == 5


def test_a_result_that_is_just_being_replaced_is_read_again(tmp_path, monkeypatch):
    """Windows refuses to open a file for a moment while another thread replaces it."""
    from pathlib import Path

    store = SqlExperimentStore(f"sqlite:///{(tmp_path / 'a.db').as_posix()}", tmp_path / "results")
    store.save_result("j1", {"x": 1})
    read, refused = Path.read_bytes, []

    def busy(self):
        if len(refused) < 2:
            refused.append(1)
            raise PermissionError(13, "Permission denied")
        return read(self)
    monkeypatch.setattr(Path, "read_bytes", busy)
    assert store.get_result("j1") == {"x": 1} and len(refused) == 2
