"""Experiment data control (ADR-005): the built UI served by the API, delete experiment, the
experiment report (HTML + Markdown) and the export bundle."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aimd.api import create_app as create_api
from aimd.api.report import CATEGORIES, LABEL_MARK, top_paths
from aimd.contracts import ErrorCode
from aimd.dictionary import set_dir
from aimd.registry import load_registry
from aimd.storage import SqlExperimentStore
from aimd.worker.client import HttpWorkerClient
from aimd.worker.fake_runtime import FakeRuntime
from aimd.worker.server import create_app as create_worker

from test_api import FakeWorker, MemoryStore, _assert_error, _create, _submit
from test_api import client, registry, store, worker  # noqa: F401  (fixtures)
from test_intervention import LOAD, PROMPT, AppTransport, _run, _wait

SET_ID = "qwen3-0.6b-plt-lowl0"
TAG_NAMES = [name for name, _ in CATEGORIES.values()]


# ---------------------------------------------------------------------------
# Serving the built UI
# ---------------------------------------------------------------------------


@pytest.fixture
def dist(tmp_path) -> Path:
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<!doctype html><title>AIMD</title><div id=root></div>", encoding="utf-8")
    (d / "assets" / "app.js").write_text("console.log('app')", encoding="utf-8")
    (d / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    return d


def test_ui_served_with_client_side_routes(dist, registry):  # noqa: F811
    c = TestClient(create_api(MemoryStore(), FakeWorker(), registry, ui_dir=dist))
    for path in ("/", "/experiments/abc", "/lab/x/y?mode=research"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "text/html" in r.headers["content-type"] and "<div id=root>" in r.text
    r = c.get("/assets/app.js")
    assert r.status_code == 200 and r.text == "console.log('app')"
    assert c.get("/favicon.svg").text == "<svg/>"
    # A path that escapes the build folder gets the page, never the file.
    r = c.get("/%2e%2e/secret.txt")
    assert "secret" not in r.text
    # Missing assets and unknown API paths keep the JSON 404; API routes keep priority.
    _assert_error(c.get("/assets/missing.js"), 404, ErrorCode.not_found)
    _assert_error(c.get("/api/nope"), 404, ErrorCode.not_found)
    _assert_error(c.post("/api/nope", json={}), 404, ErrorCode.not_found)
    _assert_error(c.get("/api"), 404, ErrorCode.not_found)
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.post("/experiments/abc").status_code == 404  # only GET falls back to the page


def test_ui_not_built_gives_a_hint(tmp_path, registry):  # noqa: F811
    c = TestClient(create_api(MemoryStore(), FakeWorker(), registry, ui_dir=tmp_path / "missing"))
    r = c.get("/")
    assert r.status_code == 200
    assert "npm --prefix frontend run build" in r.json()["hint"]
    _assert_error(c.get("/experiments/abc"), 404, ErrorCode.not_found)
    _assert_error(c.get("/api/nope"), 404, ErrorCode.not_found)


# ---------------------------------------------------------------------------
# End-to-end fixture: SQL store + HTTP worker client + fake runtime, one data folder
# ---------------------------------------------------------------------------


@pytest.fixture
def lab(tmp_path):
    data = tmp_path / "data"
    runtime = FakeRuntime(data_dir=data, free_memory_gb=200.0, total_memory_gb=256.0)
    worker_app = create_worker(runtime)
    sql = SqlExperimentStore(f"sqlite:///{(data / 'aimd.db').as_posix()}", data / "results")
    http = HttpWorkerClient("http://worker", transport=AppTransport(worker_app))
    api = TestClient(create_api(sql, http, dictionary_root=data / "dictionary", ui_dir=tmp_path / "no-ui"))
    api.sql, api.data, api.tmp = sql, data, tmp_path
    yield api
    worker_app.state.manager.stop()


def _exp(api, **extra) -> str:
    r = api.post("/api/experiments", json={"prompt": PROMPT, "load": LOAD, **extra})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _full_experiment(api, **extra) -> tuple[str, dict]:
    """An experiment with every job type run and fetched. Returns (id, {kind: (info, result)})."""
    exp = _exp(api, **extra)
    out = {}
    out["generate"] = _run(api, exp, {"kind": "generate", "prompt": PROMPT})
    out["capture"] = _run(api, exp, {"kind": "capture_activations", "prompt": PROMPT, "layers": [0, 1]})
    out["extract"] = _run(api, exp, {"kind": "extract_features", "prompt": PROMPT, "layers": [3, 4]})
    top = out["generate"][1]["next_token_top_k"][0]
    out["attribute"] = _run(api, exp, {"kind": "attribute", "prompt": PROMPT, "target_token_ids": [top["token_id"]]})
    feat = max(out["extract"][1]["features"], key=lambda f: f["activation"] if f["position"] else -1)
    iv = {"layer": feat["layer"], "position": feat["position"], "feature": feat["feature"], "op": "suppress"}
    out["intervene"] = _run(api, exp, {"kind": "intervene", "prompt": PROMPT, "modes": ["frozen", "free"],
                                       "controls": 3, "generation": {"max_new_tokens": 2},
                                       "interventions": [iv]})
    for kind, (info, res) in out.items():
        assert info["status"] == "succeeded" and res is not None, kind
    rep = api.post(f"/api/jobs/{out['intervene'][0]['job_id']}/reproduce")
    assert rep.status_code == 202, rep.text
    info = _wait(api, rep.json()["job_id"])
    out["reproduce"] = (info, api.get(f"/api/jobs/{info['job_id']}/result").json())
    return exp, out


def _write_label(api, layer: int, feature: int, label: str) -> None:
    d = set_dir(api.data / "dictionary", SET_ID, load_registry().transcoder_set(SET_ID).revision)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"transcoder_set_id": SET_ID}), encoding="utf-8")
    rec = {"layer": layer, "feature": feature, "label": label, "explanation": "x", "confidence": "high",
           "source": "llm", "model": "claude-test"}
    with (d / "labels.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


def test_delete_removes_jobs_and_files_and_nothing_else(lab):
    exp, out = _full_experiment(lab)
    other = _exp(lab)
    other_info, _ = _run(lab, other, {"kind": "generate", "prompt": PROMPT})
    results = lab.data / "results"
    job_ids = [info["job_id"] for info, _ in out.values()]
    cap_id = out["capture"][0]["job_id"]
    parquet = Path(out["capture"][1]["storage_ref"])
    assert parquet.is_file() and parquet.resolve().is_relative_to(lab.data.resolve())
    expected = [results / f"{j}.json" for j in job_ids] + [
        results / f"{out['attribute'][0]['job_id']}.graph-reserve.json",
        results / f"{out['intervene'][0]['job_id']}.intervene-params.json",
        parquet,
    ]
    assert all(p.is_file() for p in expected), [p for p in expected if not p.is_file()]

    # A capture whose saved storage_ref points outside the data folder: never deleted.
    outside = lab.tmp / "outside"
    outside.mkdir()
    decoy = outside / f"{cap_id}.parquet"
    decoy.write_bytes(b"keep me")
    saved = lab.sql.get_result(cap_id)
    lab.sql.save_result(cap_id, {**saved, "storage_ref": decoy.as_posix()})
    unrelated = lab.data / "notes.txt"
    unrelated.write_text("keep", encoding="utf-8")

    r = lab.delete(f"/api/experiments/{exp}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] is True and body["jobs_deleted"] == len(job_ids)
    assert body["worker_files_deleted"] == 1  # the parquet, found by job id in the data folder

    assert not any(p.exists() for p in expected)
    assert decoy.read_bytes() == b"keep me" and unrelated.exists()
    _assert_error(lab.get(f"/api/experiments/{exp}"), 404, ErrorCode.not_found)
    for j in job_ids:
        _assert_error(lab.get(f"/api/jobs/{j}"), 404, ErrorCode.not_found)
    assert exp not in [e["id"] for e in lab.get("/api/experiments").json()]
    # The other experiment is untouched.
    assert (results / f"{other_info['job_id']}.json").is_file()
    detail = lab.get(f"/api/experiments/{other}").json()
    assert [j["job_id"] for j in detail["jobs"]] == [other_info["job_id"]]
    assert lab.get(f"/api/jobs/{other_info['job_id']}/result").status_code == 200
    _assert_error(lab.delete(f"/api/experiments/{exp}"), 404, ErrorCode.not_found)


def test_delete_refused_while_a_job_is_queued_or_running(client, worker, store):  # noqa: F811
    exp = _create(client)
    job = _submit(client, exp["id"])
    err = _assert_error(client.delete(f"/api/experiments/{exp['id']}"), 409, ErrorCode.invalid_request)
    assert "queued or running" in err["message"] and "generate (queued)" in err["message"] and err["hint"]
    worker.run(job["job_id"])
    err = _assert_error(client.delete(f"/api/experiments/{exp['id']}"), 409, ErrorCode.invalid_request)
    assert "generate (running)" in err["message"]
    worker.available = False  # unreachable worker: the stored status decides
    _assert_error(client.delete(f"/api/experiments/{exp['id']}"), 409, ErrorCode.invalid_request)
    worker.available = True
    worker.finish(job["job_id"])  # finished on the worker, still "running" in storage: refreshed first
    r = client.delete(f"/api/experiments/{exp['id']}")
    assert r.status_code == 200, r.text
    assert exp["id"] not in store.experiments and job["job_id"] not in store.jobs
    _assert_error(client.delete("/api/experiments/nope"), 404, ErrorCode.not_found)


def test_store_delete_keeps_lookalike_files(tmp_path):
    from aimd.contracts import ExperimentCreate, JobInfo, JobStatus, JobType, LoadConfig
    from datetime import datetime, timezone

    sql = SqlExperimentStore(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}", tmp_path / "results")
    a = sql.create_experiment(ExperimentCreate(prompt="a", load=LoadConfig(**LOAD)))
    b = sql.create_experiment(ExperimentCreate(prompt="b", load=LoadConfig(**LOAD)))
    now = datetime.now(timezone.utc)
    for exp, jid in ((a, "abc"), (b, "abc.def"), (b, "abcd")):
        sql.save_job(JobInfo(job_id=jid, experiment_id=exp.id, job_type=JobType.generate,
                             status=JobStatus.succeeded, created_at=now))
        sql.save_result(jid, {"kind": "generate"})
    sql.save_result("abc.graph-reserve", {"x": 1})
    (tmp_path / "results" / ".abc.123xyz.tmp").write_text("partial")
    assert sql.delete_experiment(a.id) == ["abc"]
    left = sorted(p.name for p in (tmp_path / "results").iterdir())
    assert left == ["abc.def.json", "abcd.json"]
    assert [j.job_id for j in sql.list_jobs(b.id)] == ["abc.def", "abcd"]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def test_report_html_and_markdown(lab):
    title = "<b>Paris</b> & the capital"
    exp, out = _full_experiment(lab, title=title, hypothesis="A <img src=x onerror=alert(1)> feature drives it",
                                validation_status="inconclusive")
    lab.patch(f"/api/experiments/{exp}", json={"notes": "line one\n<script>alert('n')</script>"})
    feats = sorted(out["extract"][1]["features"], key=lambda f: -f["activation"])
    _write_label(lab, feats[0]["layer"], feats[0]["feature"], "capital <script>alert(1)</script> cities")
    n_jobs = len(lab.get(f"/api/experiments/{exp}").json()["jobs"])

    r = lab.get(f"/api/experiments/{exp}/report")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/html")
    created = lab.get(f"/api/experiments/{exp}").json()["experiment"]["created_at"][:10]
    assert r.headers["content-disposition"] == f'attachment; filename="b-paris-b-the-capital-{created}.html"'
    page = r.text
    # Self-contained, escaped.
    assert page.startswith("<!DOCTYPE html>") and "<style>" in page
    for bad in ("<script", "<img", "<link", "<b>Paris", "http://", "https://", "@import"):
        assert bad not in page, bad
    assert "&lt;b&gt;Paris&lt;/b&gt; &amp; the capital" in page
    assert "&lt;img src=x onerror=alert(1)&gt;" in page and "&lt;script&gt;" in page
    # Category tags, legend and limitations.
    for name in TAG_NAMES:
        assert f">{name}</span>" in page, name
    assert "Evidence level 3" in page and "approximations" in page
    # Contents.
    assert PROMPT in page
    assert "Model revision" in page and "Transcoder revision" in page
    assert out["generate"][1]["output_text"].strip() in page
    assert f"capital &lt;script&gt;alert(1)&lt;/script&gt; cities ({LABEL_MARK})" in page
    assert "Top paths to" in page and "Strongest direct inputs" in page
    assert "Attention fixed" in page and "Attention free" in page
    ev = out["intervene"][1]["evidence"]
    assert f"Evidence level {ev['level']}: {ev['label']}." in page
    assert "It does not show it is the only route" in page
    assert "Text generated with the intervention applied" in page
    assert f"re-ran job {out['intervene'][0]['job_id']} and matches it" in page
    assert "Inconclusive".lower() in page and "line one" in page

    md = lab.get(f"/api/experiments/{exp}/report", params={"format": "md"})
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    assert md.headers["content-disposition"].endswith(f'-{created}.md"')
    text = md.text
    for name in TAG_NAMES:
        assert f"`[{name}]`" in text, name
    assert "<script>" not in text.replace("```text\nline one\n<script>alert('n')</script>\n```", "")
    assert "\\<script\\>" in text and "\\<b\\>Paris\\</b\\>" in text
    assert "```text\nline one\n<script>alert('n')</script>\n```" in text  # notes kept verbatim in a code block

    _assert_error(lab.get(f"/api/experiments/{exp}/report", params={"format": "pdf"}), 422,
                  ErrorCode.invalid_request)
    _assert_error(lab.get("/api/experiments/nope/report"), 404, ErrorCode.not_found)
    assert len(lab.get(f"/api/experiments/{exp}").json()["jobs"]) == n_jobs  # nothing was run


def test_report_and_export_never_run_anything(client, worker, store):  # noqa: F811
    exp = _create(client, title="Old results")
    gen = _submit(client, exp["id"])
    worker.finish(gen["job_id"])
    assert client.get(f"/api/jobs/{gen['job_id']}/result").status_code == 200
    # An intervene result saved before ADR-004: no runs, applied, evidence or target token.
    from datetime import datetime, timezone
    from aimd.contracts import JobInfo, JobStatus, JobType

    legacy = {"job_id": "legacy-1"}
    store.save_job(JobInfo(job_id="legacy-1", experiment_id=exp["id"], job_type=JobType.intervene,
                           status=JobStatus.succeeded, created_at=datetime.now(timezone.utc)))
    old = {"kind": "intervene", "freeze_attention": True,
           "baseline_top_k": [{"token": " Paris", "token_id": 1, "prob": 0.9}, {"token": " Lyon", "token_id": 2, "prob": 0.05}],
           "modified_top_k": [{"token": " Lyon", "token_id": 2, "prob": 0.6}, {"token": " Paris", "token_id": 1, "prob": 0.2}],
           "kl_divergence": 1.234, "generated_text": None}
    store.save_result(legacy["job_id"], old)
    pending = _submit(client, exp["id"])  # still queued: no result
    finished_unfetched = _submit(client, exp["id"])
    worker.finish(finished_unfetched["job_id"])
    assert client.get(f"/api/jobs/{finished_unfetched['job_id']}").json()["status"] == "succeeded"

    submitted, result_calls = len(worker.submitted), worker.result_calls
    page = client.get(f"/api/experiments/{exp['id']}/report").text
    # A finished result never opened in the app is fetched once (read-only) and then saved.
    assert worker.result_calls == result_calls + 1
    md = client.get(f"/api/experiments/{exp['id']}/report?format=md").text
    z = client.get(f"/api/experiments/{exp['id']}/export")
    assert z.status_code == 200
    assert len(worker.submitted) == submitted  # nothing is run
    assert worker.result_calls == result_calls + 1

    assert "Evidence level not assessed" in page and "one run" in page
    assert "90.0% → 20.0%" in page and "-70.0 pp" in page
    assert "No feature extraction job has a saved result" in page
    assert "No attribution graph has a saved result" in page
    assert pending["job_id"] in page
    assert "Evidence level not assessed" in md
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert f"jobs/{finished_unfetched['job_id']}/result.json" in names


def test_report_for_an_empty_experiment(client):  # noqa: F811
    exp = _create(client, title=None)
    r = client.get(f"/api/experiments/{exp['id']}/report")
    assert r.status_code == 200
    assert 'filename="the-capital-of-france-is-' in r.headers["content-disposition"]
    assert "No job has finished yet" in r.text and "This experiment has no jobs" in r.text


def test_top_paths_ranks_by_weakest_link():
    incoming = {
        "l:1": [("f:a", 2.0), ("f:b", -0.5)],
        "f:a": [("t:0", 1.0), ("f:c", 3.0)],
        "f:c": [("t:1", 0.2)],
        "f:b": [("t:1", 4.0)],
    }
    paths = top_paths(incoming, "l:1", {})
    assert [[n for n, _ in p] for p, _ in paths] == [
        ["t:0", "f:a", "l:1"], ["t:1", "f:b", "l:1"], ["t:1", "f:c", "f:a", "l:1"]]
    assert [s for _, s in paths] == [1.0, 0.5, 0.2]
    assert paths[0][0][0] == ("t:0", 1.0) and paths[0][0][-1] == ("l:1", None)


def test_top_paths_leave_out_error_nodes():
    incoming = {"l:1": [("e:L5:P1", 9.0), ("f:a", 1.0)], "f:a": [("e:L2:P1", 8.0), ("t:0", 0.5)]}
    paths = top_paths(incoming, "l:1", {})
    assert [[n for n, _ in p] for p, _ in paths] == [["t:0", "f:a", "l:1"]]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_export_bundle(lab):
    exp, out = _full_experiment(lab, title="Export me", hypothesis="h1")
    r = lab.get(f"/api/experiments/{exp}/export")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"] and "export-me-" in r.headers["content-disposition"]
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(zf.namelist())
    assert {"experiment.json", "report.html", "report.md"} <= names
    for kind, (info, res) in out.items():
        j = info["job_id"]
        assert json.loads(zf.read(f"jobs/{j}/job.json"))["job_id"] == j
        assert json.loads(zf.read(f"jobs/{j}/result.json")) == res, kind
    assert f"jobs/{out['attribute'][0]['job_id']}/graph-reserve.json" in names
    params = json.loads(zf.read(f"jobs/{out['intervene'][0]['job_id']}/intervene-params.json"))
    assert params["kind"] == "intervene" and params["controls"] == 3
    assert not any(n.endswith(".parquet") for n in names)
    manifest = json.loads(zf.read("experiment.json"))
    assert manifest["experiment"]["id"] == exp and manifest["research_record"]["hypothesis"] == "h1"
    assert len(manifest["jobs"]) == len(out)
    assert any("activations=true" in s for s in manifest["skipped"])
    assert "Measured" in zf.read("report.html").decode("utf-8")

    r = lab.get(f"/api/experiments/{exp}/export", params={"activations": "true"})
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    cap = out["capture"][0]["job_id"]
    assert zf.read(f"jobs/{cap}/activations.parquet") == Path(out["capture"][1]["storage_ref"]).read_bytes()
    assert json.loads(zf.read("experiment.json"))["skipped"] == []
    _assert_error(lab.get("/api/experiments/nope/export"), 404, ErrorCode.not_found)


def test_opening_an_experiment_refreshes_unfinished_jobs(client, worker):  # noqa: F811
    exp = _create(client)
    job = _submit(client, exp["id"])
    worker.finish(job["job_id"])  # finished on the worker while nobody polled it
    jobs = client.get(f"/api/experiments/{exp['id']}").json()["jobs"]
    assert [j["status"] for j in jobs] == ["succeeded"]
    worker.available = False  # unreachable worker: the last known status, no error
    assert client.get(f"/api/experiments/{exp['id']}").status_code == 200


def test_cancel_a_queued_job_but_not_a_running_one(client, worker):  # noqa: F811
    exp = _create(client)
    queued = _submit(client, exp["id"])
    r = client.post(f"/api/jobs/{queued['job_id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    running = _submit(client, exp["id"])
    worker.run(running["job_id"])
    err = _assert_error(client.post(f"/api/jobs/{running['job_id']}/cancel"), 409, ErrorCode.invalid_request)
    assert "cannot be stopped" in err["message"] and err["hint"]
    worker.finish(running["job_id"])
    assert client.post(f"/api/jobs/{running['job_id']}/cancel").json()["status"] == "succeeded"
