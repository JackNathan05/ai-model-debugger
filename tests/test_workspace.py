"""Projects, notes, comparing, project files and the Storage page (ADR-012)."""

from __future__ import annotations

import hashlib
import io
import json
import re
import socket
import sqlite3
import zipfile

import pytest

from aimd.api import project_file as pf
from aimd.api.report import render_html
from aimd.dictionary import set_dir
from aimd.registry import load_registry
from aimd.storage import SqlExperimentStore
from aimd.storage import sql_store

from test_agent import OTHERS, World
from test_circuits import PROMPT
from test_intervention import LOAD

SET = LOAD["transcoder_set_id"]


@pytest.fixture
def w(tmp_path):
    return World(tmp_path / "a")


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    for x in "abc":
        (tmp_path / x).mkdir()


def project(w, title="Capitals", **more):
    r = w.api.post("/api/projects", json={"title": title, **more})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def note(w, target, target_id, text="An idea.", ok=True, **more):
    r = w.api.post("/api/notes", json={"target": target, "target_id": target_id, "text": text, **more})
    assert r.is_success == ok, r.text
    return r.json()


def investigate(w, p=None, **limits):
    """One investigation with the rule, up to its end."""
    i = w.post("", {"question": "Why does it say this?", "project_id": p})["id"]
    w.post(f"/{i}/setup", w.setup(**{"tests": 2, **limits}))
    while (v := w.go(i))["status"] == "waiting":
        if v["waiting"]["kind"] == "round":
            w.approve(v)
        else:
            w.post(f"/{i}/decide", {"step": v["waiting"]["step"], "prompts": OTHERS})
    assert v["status"] == "finished", v["message"]
    return v


def saved(w, p, **query):
    r = w.api.get(f"/api/projects/{p}/file", params=query)
    assert r.status_code == 200, r.text
    return r.content


def opened(w, data, ok=True):
    r = w.api.post("/api/projects/open", content=data, headers={"content-type": "application/zip"})
    assert r.is_success == ok, r.text
    return r.json()


def parts(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {i.filename: z.read(i) for i in z.infolist()}


def pack(files, manifest=None):
    """A file with correct checksums, so that only what is inside is wrong."""
    files = {k: v if isinstance(v, bytes) else json.dumps(v).encode() for k, v in files.items() if k != "manifest.json"}
    m = {"format": "aimd.project", "version": 1, "app": "0", "exported_at": "2026-12-27T00:00:00+00:00", "left_out": [],
         "files": {k: {"size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in files.items()}}
    m["contents"] = pf.contents_checksum({k: v["sha256"] for k, v in m["files"].items()})
    m |= manifest or {}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(m))
        for k, v in files.items():
            z.writestr(k, v)
    return out.getvalue()


def ordered(x):
    """Fields by name, but what is listed by id stays in its order, because the ids differ."""
    if isinstance(x, dict):
        return {k: ordered(x[k]) for k in (x if any(map(pf._IS_ID.match, x)) else sorted(x))}
    return [ordered(v) for v in x] if isinstance(x, list) else x


def plain(text):
    """Without what differs between two copies: ids (numbered as they appear), checksums, fingerprints and the time of the report."""
    text = text.decode() if isinstance(text, bytes) else text
    text = re.sub(r"Report generated.{0,60}?UTC|(Opened from|Part of) the project file with contents checksum.{0,30}?[0-9a-f]{64}", "", text, flags=re.S)
    seen = {}
    return pf._IDS.sub(lambda m: f"#{seen.setdefault(m.group(), len(seen))}", text)


# --- the database --------------------------------------------------------------------------------------


def test_an_older_database_is_copied_before_it_changes(tmp_path):
    db = tmp_path / "x.db"
    url = f"sqlite:///{db.as_posix()}"
    s = SqlExperimentStore(url, tmp_path / "r")
    assert s.copied_to is None  # new, so there was nothing to lose
    s.close()
    with sqlite3.connect(db) as c:
        c.execute("DROP TABLE schema_version")
        c.execute("DROP TABLE notes")
        c.execute("INSERT INTO experiments (id, prompt, load_config, created_at, validation_status, from_file) VALUES ('e', 'p', ?, '2026-01-01', 'untested', 0)",
                  (json.dumps(LOAD),))
    c.close()
    s = SqlExperimentStore(url, tmp_path / "r")
    assert s.get_experiment("e").prompt == "p" and s.list_notes() == []
    assert s.copied_to.name == "x-before-version-2.db"
    with sqlite3.connect(s.copied_to) as c:
        assert c.execute("SELECT prompt FROM experiments").fetchall() == [("p",)]
        assert "notes" not in {r[0] for r in c.execute("SELECT name FROM sqlite_master")}
    c.close()
    s.close()
    again = SqlExperimentStore(url, tmp_path / "r")
    assert again.copied_to is None and len(list(tmp_path.glob("*.db"))) == 2
    again.close()


def test_a_database_from_a_newer_version_is_left_alone(tmp_path):
    db = tmp_path / "x.db"
    SqlExperimentStore(f"sqlite:///{db.as_posix()}", tmp_path / "r").close()
    with sqlite3.connect(db) as c:
        c.execute("UPDATE schema_version SET version = 99")
    c.close()
    with pytest.raises(sql_store.NewerDatabase, match="newer version"):
        SqlExperimentStore(f"sqlite:///{db.as_posix()}", tmp_path / "r")


def test_every_kind_of_job_keeps_the_settings_it_was_started_with(w):
    v = investigate(w)
    kinds = set()
    for j in w.agent.jobs(w.store.get_investigation(v["id"])):
        kept = w.store.get_result(f"{j.job_id}{'.intervene-params' if j.job_type.value == 'intervene' else '.settings'}")
        assert kept["kind"] == j.job_type.value and kept["prompt"]
        kinds.add(j.job_type.value)
    assert kinds >= {"generate", "attribute", "suggest", "intervene"}


# --- projects and notes --------------------------------------------------------------------------------


def test_new_work_goes_into_the_project_and_an_investigation_moves_with_its_experiments(w):
    a, b = project(w), project(w, "Other")
    v = investigate(w, a)
    e = w.api.post("/api/experiments", json={"prompt": "By hand", "load": LOAD, "project_id": a}).json()["id"]
    d = w.api.get(f"/api/projects/{a}").json()
    assert [i["id"] for i in d["investigations"]] == [v["id"]] and len(d["experiments"]) == 1 + len(v["experiments"])
    own = v["experiments"][0]["id"]
    r = w.api.post("/api/projects/move", json={"project_id": b, "experiment_ids": [own]})
    assert r.status_code == 409 and "Move the investigation" in r.json()["error"]["message"]
    assert w.api.post("/api/projects/move", json={"project_id": b, "experiment_ids": [e], "investigation_ids": ["nope"]}).status_code == 404
    assert w.store.get_experiment(e).project_id == a  # all or nothing
    assert w.api.post("/api/projects/move", json={"project_id": b, "investigation_ids": [v["id"]]}).is_success
    assert w.store.get_experiment(own).project_id == b and w.store.get_experiment(e).project_id == a
    counts = {p["title"]: p["counts"] for p in w.api.get("/api/projects").json()["projects"]}
    assert counts["Other"] == {"investigations": 1, "experiments": len(v["experiments"])} and counts["Capitals"]["experiments"] == 1
    assert w.api.post("/api/experiments", json={"prompt": "x", "load": LOAD, "project_id": "gone"}).status_code == 404
    assert w.api.post("/api/investigations", json={"question": "Why?", "project_id": "gone"}).status_code == 404


def test_deleting_a_project_keeps_what_is_in_it(w):
    p = project(w)
    v = investigate(w, p)
    note(w, "project", p), note(w, "feature", f"{SET}/3/7", project_id=p), note(w, "investigation", v["id"])
    assert w.api.delete(f"/api/projects/{p}?contents=true").status_code == 409  # only for an opened file
    assert w.api.delete(f"/api/projects/{p}").is_success
    d = w.api.get("/api/projects/none").json()
    assert [i["id"] for i in d["investigations"]] == [v["id"]] and d["project"] is None
    assert [n.target for n in w.store.list_notes()] == ["investigation"]
    assert w.api.delete(f"/api/investigations/{v['id']}").is_success and w.store.list_notes() == []


def test_findings_keep_their_date_and_an_empty_change_is_refused(w):
    p = project(w, question="What does it use?")
    assert w.api.get(f"/api/projects/{p}").json()["project"]["findings_at"] is None
    r = w.api.patch(f"/api/projects/{p}", json={"findings": "It uses the word France."}).json()
    assert r["findings_at"] and r["question"] == "What does it use?"
    assert w.api.patch(f"/api/projects/{p}", json={"title": "New"}).json()["findings_at"] == r["findings_at"]
    for bad in ({}, {"title": "  "}, {"from_file": None}):
        assert w.api.patch(f"/api/projects/{p}", json=bad).status_code == 422


def test_notes_belong_to_one_thing_and_a_feature_note_to_one_project(w):
    a, b = project(w), project(w, "Other")
    v = investigate(w, a)
    jobs = w.agent.jobs(w.store.get_investigation(v["id"]))
    graph = next(j.job_id for j in jobs if j.job_type.value == "attribute")
    n = note(w, "graph", graph, "Look here.")
    note(w, "circuit", graph, ok=False), note(w, "feature", f"{SET}/3/7", ok=False), note(w, "feature", "x/y/z", ok=False, project_id=a)
    note(w, "graph", "nope", ok=False), note(w, "experiment", v["experiment_id"], "   ", ok=False)
    note(w, "feature", f"{SET}/3/7", "Only in a.", project_id=a)
    get = lambda **q: w.api.get("/api/notes", params=q).json()["notes"]  # noqa: E731
    assert len(get(target="feature", target_id=f"{SET}/3/7", project_id=a)) == 1
    assert get(target="feature", target_id=f"{SET}/3/7", project_id=b) == get(target="feature", target_id=f"{SET}/3/7") == []
    changed = w.api.patch(f"/api/notes/{n['id']}", json={"text": "Look there."}).json()
    assert changed["text"] == "Look there." and changed["updated_at"] > changed["created_at"]
    report = w.api.get(f"/api/experiments/{v['experiment_id']}/report?format=md").text
    assert "Your note on this graph" in report and "Look there" in report and "Not a measurement" in report
    assert w.api.delete(f"/api/experiments/{v['experiment_id']}").is_success
    assert [x.target for x in w.store.list_notes()] == ["feature"]


# --- comparing and the report -------------------------------------------------------------------------


def test_comparing_marks_the_same_features_and_what_differs(w):
    a, b = investigate(w), investigate(w, tests=1)
    r = w.api.get("/api/compare", params={"ids": f"{a['id']},{b['id']}"}).json()
    assert [i["id"] for i in r["investigations"]] == [a["id"], b["id"]] and r["differs"] == ["limits"]
    assert any("not a second proof" in n for n in r["notes"]) and any("not add up" in n for n in r["notes"])
    assert all(set(f["in"]) == {a["id"], b["id"]} for f in r["shared"])
    tested = lambda v: {(f["layer"], f["feature"]) for t in v["tests"] for f in t["spec"]["features"]}  # noqa: E731
    assert {(f["layer"], f["feature"]) for f in r["shared"]} == tested(a) & tested(b) != set()
    for ids in (a["id"], f"{a['id']},{a['id']}", ""):
        assert w.api.get("/api/compare", params={"ids": ids}).status_code == 422
    assert w.api.get("/api/compare", params={"ids": f"{a['id']},gone"}).status_code == 404


def test_the_project_report_lists_everything_and_warns_about_findings_without_support(w):
    p = project(w, question="What does it use?", findings="It clearly uses <b>France</b>.")
    v = investigate(w, p)
    w.post("", {"question": "One that waits for its setup", "project_id": p})
    html = w.api.get(f"/api/projects/{p}/report").text
    text = w.api.get(f"/api/projects/{p}/report?format=md").text
    supported = sum((t["verdict"] or {}).get("id") == "supported" for t in v["tests"])
    answered = v["conclusion"]["kind"] in ("found", "repeated")
    assert f"2 investigations: {int(answered)} with an answer, {int(not answered)} without an answer, 1 not ended" in text
    assert ("No test in this project was supported" in text) == (supported == 0)
    assert "Written by you, not by the app" in text and "<b>France" not in html and "&lt;b&gt;France" in html
    assert "<svg" in html and "One that waits for its setup" in html
    for t in v["tests"]:
        assert all(j in html for j in t["job_ids"])
    anchors = re.findall(r'id="([^"]+)"', html)
    assert len(anchors) == len(set(anchors)) and all(x in anchors for x in re.findall(r'href="#([^"]+)"', html))


# --- the project file ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """One project with everything in it, and its file."""
    path = tmp_path_factory.mktemp("made")
    w = World(path)
    d = set_dir(path / "dictionary", SET, load_registry().transcoder_set(SET).revision)
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"corpus": {"n_contexts": 1, "ctx_len": 2}}))
    p = project(w, question="What does it use?", findings="It uses the word France.")
    v = investigate(w, p)
    f = v["tests"][0]["spec"]["features"][0]
    (d / "labels.jsonl").write_text(json.dumps({"layer": f["layer"], "feature": f["feature"], "label": "names of countries", "explanation": "x",
                                                "source": "llm", "created_at": "2026-12-01T00:00:00+00:00"}) + "\n")
    e = w.api.post("/api/experiments", json={"prompt": "By hand it is", "load": LOAD, "project_id": p}).json()["id"]
    w.api.patch(f"/api/experiments/{e}", json={"notes": "An old note.", "hypothesis": "h"})
    for params in ({"kind": "generate"}, {"kind": "capture_activations"}, {"kind": "attribute"}):
        j = w.api.post(f"/api/experiments/{e}/jobs", json={"params": {"prompt": "By hand it is", **params}}).json()["job_id"]
        while w.api.get(f"/api/jobs/{j}").json()["status"] not in ("succeeded", "failed"):
            pass
    note(w, "project", p), note(w, "feature", f"{SET}/3/7", project_id=p), note(w, "investigation", v["id"]), note(w, "graph", j, "Its graph.")
    replay = w.api.post(f"/api/investigations/{v['id']}/replay").json()["id"]
    while (x := w.go(replay))["status"] == "waiting":
        w.approve(x) if x["waiting"]["kind"] == "round" else w.post(f"/{replay}/decide", {"step": x["waiting"]["step"], "skip": True})
    return w, p, v, saved(w, p)


def test_saved_opened_and_saved_again_is_the_same(made, tmp_path):
    w, p, v, data = made
    other = World(tmp_path / "b")
    r = opened(other, data)
    q = r["project"]["id"]
    assert q != p and r["project"]["from_file"]["contents"] == json.loads(parts(data)["manifest.json"])["contents"]
    again = saved(other, q)
    a, b = parts(data), parts(again)
    assert len(a) == len(b)
    groups = lambda x, kind: sorted(plain(json.dumps(ordered(json.loads(v)))) for k, v in x.items() if k.startswith(kind))  # noqa: E731
    for kind in ("results/", "investigations/", "notes"):
        for one, two in zip(groups(a, kind), groups(b, kind)):
            at = next((i for i, (x, y) in enumerate(zip(one, two)) if x != y), None)
            assert one == two, (kind, at, one[max(0, at - 150):at + 80], two[max(0, at - 150):at + 80])
    # The reports have the same numbers. Only who wrote things and what was repeated here is said differently.
    say = lambda t: re.sub(r"Written by you|Written by the maker of the opened project file|Your note|Note from the opened project file", "@", plain(t))  # noqa: E731
    for e in w.store.project_experiments(p):
        twin = next(x for x in other.store.project_experiments(q) if x.created_at == e.created_at)
        one, two = (x.api.get(f"/api/experiments/{i}/report?format=md").text for x, i in ((w, e.id), (other, twin.id)))
        assert say(one) == say(two)
    for i in w.store.project_investigations(p):
        twin = next(x for x in other.store.project_investigations(q) if x.created_at == i.created_at)
        assert twin.conclusion == i.conclusion
        one, two = (x.api.get(f"/api/investigations/{n}/report?format=md").text for x, n in ((w, i.id), (other, twin.id)))
        assert say(one) == say(two)
    assert "names of countries" in two  # its own description came along, though this installation has none
    third = opened(other, data)
    assert third["project"]["id"] != q and "opened this same file before" in third["messages"][0]


def test_no_computer_name_folder_or_key_is_in_the_file(made):
    w, p, v, data = made
    everything = b"\n".join(parts(data).values()).decode()
    assert str(w.path) not in everything and w.path.as_posix() not in everything and json.dumps(str(w.path))[1:-1] not in everything
    assert not any(x.encode() in v.lower() for x in (socket.gethostname().lower(), "fake-worker") for v in parts(data).values()), [
        (n, v[max(0, v.find(b"fake-worker") - 100):v.find(b"fake-worker") + 40]) for n, v in parts(data).items() if b"fake-worker" in v][:2]
    assert pf._nameless({"a": [{"repro": {"worker_id": "MyPC-gpu", "device_name": "L4"}}], "storage_ref": None}) == {
        "a": [{"repro": {"worker_id": pf.LEFT_OUT, "device_name": "L4"}}], "storage_ref": None}  # captures repeat it in their result
    jobs = [j for n, x in parts(data).items() if n.startswith("experiments/") for j in json.loads(x)["jobs"]]
    assert jobs and all(j["result_ref"] is None and (j["repro"] or {"worker_id": pf.LEFT_OUT})["worker_id"] == pf.LEFT_OUT for j in jobs)
    files = w.app.state.project_files if hasattr(w, "app") else None
    scrub = files._scrub if files else pf.ProjectFiles._scrub.__get__(object())
    text = scrub(f"Cannot open C:\\Users\\me\\My data\\x.pt or /home/me/x on {socket.gethostname()} with hf_{'a' * 30}. See https://x.org/a/b")
    assert text == "Cannot open [folder] or [folder] on [computer] with [left out]. See https://x.org/a/b"


def test_a_key_in_a_note_stops_the_file_and_notes_can_be_left_out(w):
    p = project(w)
    e = w.api.post("/api/experiments", json={"prompt": "Hello", "load": LOAD, "project_id": p}).json()["id"]
    w.api.patch(f"/api/experiments/{e}", json={"notes": "Old and private."})
    note(w, "project", p, f"My key is sk-ant-{'x' * 30}")
    r = w.api.get(f"/api/projects/{p}/file")
    assert r.status_code == 409 and "looks like a key" in r.json()["error"]["message"] and "xxxx" not in r.text
    everything = b"\n".join(parts(saved(w, p, notes=False)).values()).decode()
    assert "sk-ant" not in everything and "private" not in everything


def test_the_list_before_saving_names_what_is_inside_and_work_that_has_not_ended_blocks_it(made, w):
    m, p, v, _ = made
    r = m.api.get(f"/api/projects/{p}/file/contents").json()
    assert r["blocked"] == [] and r["findings"] and r["notes"] == 5 and set(r["prompts"]) >= {PROMPT, "By hand it is"} and r["without_settings"] == 0
    q = project(w)
    w.post("", {"question": "Still waiting", "project_id": q})
    r = w.api.get(f"/api/projects/{q}/file/contents").json()
    assert "Still waiting" in r["blocked"][0]
    assert w.api.get(f"/api/projects/{q}/file").status_code == 409


def test_a_test_that_used_another_project_brings_that_experiment_along(w, tmp_path):
    p = project(w)
    v = investigate(w)
    base = w.store.get_experiment(v["experiment_id"])
    # The user keeps the plan's experiment in the project, and one of its runs is on a prompt outside.
    e = w.api.post("/api/experiments", json={"prompt": "Outside", "load": LOAD}).json()["id"]
    plan = next(x for x in w.store.list_plans(base.id) if x.status == "approved")
    mine = w.store.create_experiment(base.model_copy(update={"project_id": p}))  # only prompt, load and project are read
    spec = plan.spec.model_copy(update={"tests": [plan.spec.tests[0].model_copy(update={"experiment_id": e})], "confirm": []})
    w.store.save_plans(mine.id, [plan.model_copy(update={"id": "0" * 32, "experiment_id": mine.id, "spec": spec, "confirm_job_ids": [], "job_ids": []}),
                                 plan.model_copy(update={"id": "1" * 32, "experiment_id": mine.id, "spec": spec, "confirm_job_ids": [], "job_ids": [],
                                                         "status": "suggested", "approved_at": None})])
    r = w.api.get(f"/api/projects/{p}/file/contents").json()
    assert r["added"] == ["Outside"] and any("1 suggested tests that never ran" in x for x in r["left_out"])
    q = opened(World(tmp_path / "b"), saved(w, p))["project"]["id"]
    assert q


def test_what_was_opened_can_be_read_but_not_changed(made, tmp_path):
    _, _, _, data = made
    o = World(tmp_path / "b")
    q = opened(o, data)["project"]["id"]
    d = o.api.get(f"/api/projects/{q}").json()
    e, i = d["experiments"][0], d["investigations"][-1]
    assert e["from_file"] and i["from_file"] and i["repeated"]["text"] == "Not repeated here"
    assert "Not repeated here" in o.api.get(f"/api/projects/{q}/report").text
    refused = [
        o.api.post(f"/api/experiments/{e['id']}/jobs", json={"params": {"kind": "generate", "prompt": e["prompt"]}}),
        o.api.patch(f"/api/experiments/{e['id']}", json={"hypothesis": "mine"}),
        o.api.patch(f"/api/projects/{q}", json={"findings": "mine"}),
        o.api.post("/api/projects/move", json={"project_id": None, "investigation_ids": [i["id"]]}),
        o.api.patch(f"/api/notes/{o.store.list_notes()[0].id}", json={"text": "mine"}),
        o.api.delete(f"/api/notes/{o.store.list_notes()[0].id}")]
    plan = next(p for x in o.store.project_experiments(q) for p in o.store.list_plans(x.id) if p.status == "suggested")
    refused += [o.api.post(f"/api/plans/{plan.id}/approve", json={"fingerprint": plan.fingerprint}), o.api.post(f"/api/plans/{plan.id}/dismiss")]
    assert [r.status_code for r in refused] == [409] * len(refused)
    note(o, "investigation", i["id"], "My own note is fine.")
    # Its results are never offered to the user's own tests.
    own = o.store.create_experiment(o.store.get_experiment(e["id"]).model_copy(update={"project_id": None}))
    assert not any(x.from_file for x in o.agent.plans._same_model(own))
    n = len(o.store.project_experiments(q))
    assert o.api.delete(f"/api/projects/{q}?contents=true").json()["experiments_deleted"] == n
    assert o.store.list_experiments() == [own] and not [f for f in o.store.results_dir.iterdir()]


def test_an_opened_investigation_is_repeated_and_compared_test_by_test(made, tmp_path):
    _, _, v, data = made
    o = World(tmp_path / "b")
    q = opened(o, data)["project"]["id"]
    old = next(i for i in o.store.project_investigations(q) if i.replay_of is None)
    check = o.api.get(f"/api/investigations/{old.id}/replay-check").json()
    assert check["note"] is None and all(r["same"] for r in check["rows"]) and {"GPU", "Model version", "torch"} <= {r["what"] for r in check["rows"]}
    i = o.post(f"/{old.id}/replay")["id"]
    while (x := o.go(i))["status"] == "waiting":
        o.approve(x) if x["waiting"]["kind"] == "round" else o.post(f"/{i}/decide", {"step": x["waiting"]["step"], "prompts": x["waiting"]["prompts"]})
    assert x["project_id"] == q and not x["from_file"]
    assert len(x["compared"]) == len(v["tests"]) and all(r["same"] and r["numbers"] and r["max_diff"] == 0 for r in x["compared"])
    assert o.read(old.id)["repeated"]["state"] == "same"
    # A test that does not exist here is named, and nothing else is run instead.
    test = o.store.get_plan(x["tests"][0]["id"])
    o.store._engine  # the stored verdict of this repeat stays; only its test is taken out of the comparison
    from aimd.api import agent_report
    mine = [t for t in o.agent.tests(o.store.list_steps(i)) if t["plan"].id != test.id]
    row = agent_report.compare(o.agent, o.store.get_investigation(i), mine)[0]
    assert row["same"] is None and row["numbers"] is None and row["now"].startswith("Could not be repeated")


# --- damaged and harmful files --------------------------------------------------------------------------


def edit(files, start, change):
    """Change the first JSON file whose name starts like this."""
    name = next(n for n in sorted(files) if n.startswith(start))
    x = json.loads(files[name])
    out = change(x)
    return {**files, name: json.dumps(x if out is None else out).encode()}


def _nested(depth):
    return b'{"notes":' + b"[" * depth + b"]" * depth + b"}"


def _raw(files, extra=(), flag=False, method=zipfile.ZIP_DEFLATED):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as z:
        for k, v in [*files.items(), *extra]:
            z.writestr(k, v)
    data = out.getvalue()
    if flag:  # say that the first file is encrypted
        at = data.index(b"PK\x01\x02") + 8
        data = data[:at] + b"\x01" + data[at + 1:]
    return data


def _result_of(files, kind):
    return next(n for n in sorted(files) if n.startswith("results/") and n.count(".") == 1 and json.loads(files[n])["kind"] == kind)[:-5]


def _step(kind, change):
    def apply(x):
        change(next(s for s in x["steps"] if s["kind"] == kind)["data"])
    return apply


HARMFUL = {
    "not a zip": lambda f: b"hello",
    "empty": lambda f: b"",
    "cut off": lambda f: pack(f)[:-3000],
    "damaged in the middle": lambda f: (d := pack(f))[: len(d) // 2] + bytes(200) + d[len(d) // 2 + 200:],
    "another kind of zip": lambda f: _raw({"a.txt": b"x"}),
    "path that leaves the folder": lambda f: _raw(f, [("../../evil.py", b"x")]),
    "absolute path": lambda f: pack({**f, "C:/Windows/evil.dll": b"x"}),
    "a program inside": lambda f: pack({**f, "results/run.exe": b"x"}),
    "the same name twice": lambda f: _raw(f, [("notes.json", b"{}")]),
    "locked with a password": lambda f: _raw(f, flag=True),
    "unknown packing": lambda f: _raw(f, method=zipfile.ZIP_LZMA),
    "a file that is not listed": lambda f: _raw(f, [(f"results/{'a' * 32}.json", b"{}")]),
    "a listed file that is missing": lambda f: _raw({k: v for k, v in f.items() if k != "notes.json"}),
    "changed after saving": lambda f: _raw({**f, "notes.json": f["notes.json"].replace(b"An idea.", b"An idee.")}),
    "wrong contents checksum": lambda f: pack(f, {"contents": "0" * 64}),
    "a newer format": lambda f: pack(f, {"version": 2}),
    "another format": lambda f: pack(f, {"format": "aimd.other"}),
    "nested too deeply": lambda f: pack({**f, "notes.json": _nested(100_000)}),
    "not JSON": lambda f: pack({**f, "notes.json": b"import os"}),
    "a number that is not a number": lambda f: pack({**f, "notes.json": b'{"notes": [NaN]}'}),
    "an endless number": lambda f: pack({**f, _result_of(f, "intervene") + ".json": re.sub(rb'"target_prob_after":[\d.e-]+', b'"target_prob_after":1e999',
                                                                                         f[_result_of(f, "intervene") + ".json"], count=1)}),
    "an id that is a path": lambda f: pack(edit(f, "experiments/", lambda x: x["jobs"][0].update(job_id="../../x"))),
    "the same id twice": lambda f: pack(edit(f, "experiments/", lambda x: x["jobs"].append(x["jobs"][0]))),
    "an unknown field": lambda f: pack(edit(f, "project.json", lambda x: x["project"].update(run="calc.exe") or x.update(run="calc.exe"))),
    "a job that still runs": lambda f: pack(edit(f, "experiments/", lambda x: x["jobs"][0].update(status="running"))),
    "a result of the wrong kind": lambda f: pack({**f, _result_of(f, "generate") + ".json": f[_result_of(f, "attribute") + ".json"]}),
    "a result with text for a number": lambda f: pack(edit(f, _result_of(f, "attribute") + ".json", lambda x: x["edges"][0].update(weight="<script>"))),
    "a hidden connection to nowhere": lambda f: pack(edit(f, next(n for n in sorted(f) if "reserve" in n), lambda x: x["edges"].append([10**6, 0, 1.0]))),
    "an unknown step": lambda f: pack(edit(f, "investigations/", lambda x: x["steps"][0].update(kind="run_command"))),
    "a missing step": lambda f: pack(edit(f, "investigations/", lambda x: x["steps"].pop(2) and None)),
    "a step without what it needs": lambda f: pack(edit(f, "investigations/", _step("done", lambda d: d.pop("top", None)))),
    "an investigation that still runs": lambda f: pack(edit(f, "investigations/", lambda x: x["investigation"].update(status="running"))),
    "a test of a feature that cannot be": lambda f: pack({k: v.replace(b'"layer":', b'"layer":-', 1) if k.startswith("experiments/") else v for k, v in f.items()}),
    "a note on nothing": lambda f: pack(edit(f, "notes.json", lambda x: next(n for n in x["notes"] if n["target"] == "graph").update(target_id="0" * 32))),
    "a note that is far too long": lambda f: pack(edit(f, "notes.json", lambda x: x["notes"][0].update(text="x" * 30000))),
    "a date in the far future": lambda f: pack(f, {"exported_at": "2999-01-01T00:00:00+00:00"}),
    "half a character": lambda f: pack({**f, "project.json": f["project.json"].replace(b"Capitals", b"\\ud800")}),
}


def _bomb(monkeypatch):
    monkeypatch.setattr(pf, "MAX_CONTENTS", 5_000_000)
    return pack({"project.json": b" " * 3_000_000, "notes.json": b" " * 3_000_000})


@pytest.fixture(scope="module")
def victim(tmp_path_factory):
    """An installation with something of its own, opened once for all harmful files."""
    path = tmp_path_factory.mktemp("victim")
    v = World(path)
    project(v, "Mine")
    v.api.post("/api/experiments", json={"prompt": "Mine", "load": LOAD})
    return v


def state(v):
    with sqlite3.connect(v.path / "app.db") as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        rows = {t: c.execute(f"SELECT * FROM {t}").fetchall() for t in tables}
    c.close()
    return rows, sorted(p.relative_to(v.path).as_posix() for p in v.path.rglob("*") if "app.db-" not in p.name)


@pytest.mark.parametrize("what", HARMFUL)
def test_a_damaged_or_harmful_file_is_refused_and_leaves_nothing(what, made, victim, tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "c"))
    before = state(victim)
    bad = HARMFUL[what](parts(made[3]))
    r = opened(victim, bad, ok=False)
    assert "was not opened" in r["error"]["message"], r
    assert state(victim) == before and list((tmp_path / "c").iterdir()) == []


def test_files_that_are_too_large_are_refused(made, victim, tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "c"))
    before = state(victim)
    assert "unpacks to more than" in opened(victim, _bomb(monkeypatch), ok=False)["error"]["message"]
    monkeypatch.setattr(pf, "MAX_PART", 1000)
    assert "too large" in opened(victim, made[3], ok=False)["error"]["message"]
    monkeypatch.setattr(pf, "MAX_FILE", 1000)
    r = victim.api.post("/api/projects/open", content=made[3], headers={"content-type": "application/zip"})
    assert r.status_code == 413
    r = victim.api.post("/api/projects/open", content=made[3], headers={"content-type": "text/plain"})
    assert r.status_code == 415  # what a web page could send without being asked
    assert state(victim) == before and list((tmp_path / "c").iterdir()) == []


def test_a_forged_conclusion_is_worked_out_again_and_markup_stays_text(made, tmp_path):
    _, _, v, data = made
    f = edit(parts(data), "investigations/", lambda x: x["investigation"]["conclusion"].update(kind="forged", label="<script>alert(1)</script>"))
    f = edit(f, "project.json", lambda x: x["project"].update(findings="<img src=x onerror=alert(1)>"))
    o = World(tmp_path / "b")
    r = opened(o, pack(f))
    assert any("came out differently" in m for m in r["messages"])
    html = o.api.get(f"/api/projects/{r['project']['id']}/report").text
    assert "<script" not in html and "<img" not in html and "&lt;img" in html


# --- setup files ----------------------------------------------------------------------------------------


def test_a_setup_file_fills_in_the_setup_and_still_waits_for_approval(w):
    v = investigate(w)
    r = w.api.get(f"/api/investigations/{v['id']}/setup-file")
    data = r.json()
    assert set(data) == {"format", "version", "question", "setup"} and "setup-why-does-it" in r.headers["content-disposition"]
    data["setup"] |= {"unattended": True, "other_prompts": OTHERS}
    n = len(w.store.list_experiments())
    i = w.api.post("/api/setup-file", json=data).json()["id"]
    x = w.go(i)
    assert x["status"] == "waiting" and x["waiting"]["kind"] == "setup" and x["setup"] is None and len(w.store.list_experiments()) == n
    assert x["waiting"]["setup"]["prompt"] == PROMPT and x["waiting"]["setup"]["unattended"] is False and "Read it" in x["waiting"]["note"]
    for change in ({"format": "x"}, {"question": ""}, {"extra": 1}, {"setup": {**data["setup"], "limits": {"tests": 999}}},
                   {"setup": {**data["setup"], "load": {**LOAD, "model_id": "someone/else"}}}):
        assert w.api.post("/api/setup-file", json={**data, **change}).status_code == 422


# --- space ----------------------------------------------------------------------------------------------


def test_storage_shows_what_takes_space_and_deletes_only_big_files(w):
    p = project(w)
    v = investigate(w, p)
    data = w.store.results_dir.parent
    jobs = w.agent.jobs(w.store.get_investigation(v["id"]))
    graph = next(j.job_id for j in jobs if j.job_type.value == "attribute")
    (data / "graphs").mkdir(exist_ok=True)
    (data / "graphs" / f"{graph}.pt").write_bytes(b"x" * 1000)
    (data / "graphs" / f"{'f' * 32}.pt").write_bytes(b"x" * 10)
    before = w.api.get(f"/api/projects/{p}/report?format=md").text
    s = w.api.get("/api/storage").json()
    mine = next(r for r in s["projects"] if r["project_id"] == p)
    assert (mine["graphs"], mine["n_graphs"], s["unknown"]) == (1000, 1, {"bytes": 10, "files": 1}) and mine["results"] > 0 and s["free"] > 0
    other = project(w, "Empty")
    assert w.api.post("/api/storage/delete-big", json={"project_id": other, "kinds": ["graphs"]}).json() == {"deleted": 0, "freed": 0}
    assert w.api.post("/api/storage/delete-big", json={"project_id": p, "kinds": ["results"]}).status_code == 422
    assert w.api.post("/api/storage/delete-big", json={"project_id": p, "kinds": ["graphs", "activations"]}).json() == {"deleted": 1, "freed": 1000}
    assert (data / "graphs" / f"{'f' * 32}.pt").exists()
    after = w.api.get(f"/api/projects/{p}/report?format=md").text
    assert re.sub("Report generated.*", "", before) == re.sub("Report generated.*", "", after)
