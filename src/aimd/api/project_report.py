"""Comparing investigations and the report of a project (ADR-012 decisions 3 and 4). Everything comes from saved verdicts and
results; Claude writes nothing here. Investigations without an answer are always in the report, with their number at the top."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

from aimd.api import agent_report
from aimd.api.agent import ENDED, Agent
from aimd.api.report import (
    CATEGORIES,
    LIMITATIONS,
    OBSERVED,
    Report,
    Section,
    add_notes,
    day,
    experiment_title,
    slugify,
    stamp,
    tok,
)
from aimd.contracts import Experiment, Investigation, JobInfo, Note, Project

ANSWERED = ("found", "repeated")  # conclusions that answer the question (aimd.api.agent.conclude)
SUPPORTED = ("supported", "partial")


# -- comparing ------------------------------------------------------------------------------------------


def _verdict(view: dict) -> str:
    v = view.get("verdict")
    return v["label"] if v else f"not finished ({view.get('message') or view['state']})"


def compare(agent: Agent, invs: list[Investigation]) -> dict:
    """Investigations next to each other. It marks what is the same and what differs, and adds nothing up."""
    out, features = [], {}
    for inv in invs:
        steps = agent.store.list_steps(inv.id)
        tests = agent.tests(steps)
        for t in tests:
            spec = t["view"]["spec"]
            for f in {(f["layer"], f["feature"]): f for f in spec["features"]}.values():
                key = (inv.setup.load.transcoder_set_id, f["layer"], f["feature"])
                row = features.setdefault(key, {"set": key[0], "layer": key[1], "feature": key[2], "label": f.get("label"), "in": {}})
                row["label"] = row["label"] or f.get("label")
                row["in"].setdefault(inv.id, []).append({
                    "test": t["id"], "hypothesis": spec["hypothesis"], "verdict": _verdict(t["view"]),
                    "verdict_id": (t["view"].get("verdict") or {}).get("id"), "with_others": len({(x["layer"], x["feature"]) for x in spec["features"]}) - 1})
        out.append({"id": inv.id, "question": inv.question, "status": inv.status, "created_at": inv.created_at, "from_file": inv.from_file,
                    "setup": inv.setup.model_dump(mode="json") if inv.setup else None, "conclusion": inv.conclusion,
                    "used": agent.used(inv, steps), "tests": [{"id": t["id"], "hypothesis": t["view"]["spec"]["hypothesis"],
                                                              "verdict": _verdict(t["view"])} for t in tests]})
    setups = [i.setup for i in invs if i.setup]
    parts = {"prompt": lambda s: s.prompt, "answer": lambda s: s.answer, "model": lambda s: s.load.model_id, "features": lambda s: s.load.transcoder_set_id,
             "settings": lambda s: s.load.model_dump(exclude={"model_id", "transcoder_set_id"}), "limits": lambda s: s.limits.model_dump(),
             "criterion": lambda s: s.criterion}
    differs = [k for k, of in parts.items() if any(of(s) != of(setups[0]) for s in setups[1:])]
    notes = ["This does not add up evidence. Read each verdict on its own."]
    prompts = [s.prompt for s in setups]
    if len(set(prompts)) < len(prompts):
        notes.append("Some of these use the same prompt. The same test on the same prompt gives the same numbers, so finding it twice is not a second proof.")
    if {"model", "features"} & set(differs):
        notes.append("They use different models or feature sets. The same number then stands for a different feature, so those are not matched.")
    if "criterion" in differs or "limits" in differs:
        notes.append("What counts as an answer, or the limits, differ. A missing result can mean that it was not looked for.")
    shared = sorted((f for f in features.values() if len(f["in"]) > 1), key=lambda f: (
        min(t["with_others"] for ts in f["in"].values() for t in ts), -len(f["in"]), f["layer"], f["feature"]))  # tested alone first
    return {"investigations": out, "differs": differs, "notes": notes, "shared": shared, "other_features": len(features) - len(shared)}


# -- the report -----------------------------------------------------------------------------------------


def _own_anchors(sections: list[Section], prefix: str) -> list[Section]:
    """Several investigations in one report all have a T1, so their links get a name of their own."""
    for s in sections:
        if s.anchor:
            s.anchor = f"{prefix}{s.anchor}"
        for b in s.blocks:
            if b.kind == "linked":
                b.data = [(text, f"{prefix}{link}" if link else None) for text, link in b.data]
        _own_anchors(s.children, prefix)
    return sections


def _place(n: Note, names: dict[str, str]) -> str:
    if n.target == "feature":
        _, layer, feature = n.target_id.rsplit("/", 2)
        return f" on feature L{layer}:{feature}"
    return " on this project" if n.target == "project" else f" on the {n.target} {names.get(n.target_id, n.target_id)}"


def project_items(store, project_id: str) -> tuple[list[Investigation], list[Experiment], dict[str, list[JobInfo]], list[Note]]:
    invs, exps = store.project_investigations(project_id), store.project_experiments(project_id)
    jobs = {e.id: store.list_jobs(e.id) for e in exps}
    ids = {project_id, *(i.id for i in invs), *jobs, *(j.job_id for js in jobs.values() for j in js)}
    return invs, exps, jobs, [n for n in store.list_notes() if n.project_id == project_id or n.target_id in ids]


def build_project_report(agent: Agent, saved: SimpleNamespace, project: Project, now: datetime, contents: str | None = None,
                         with_notes: bool = True) -> Report:
    """``contents``: the checksum of the project file this report is part of."""
    store = agent.store
    invs, exps, jobs, notes = project_items(store, project.id)
    notes = notes if with_notes else []
    inv_ids = {i.id for i in invs}
    by_hand = [e for e in exps if e.investigation_id not in inv_ids]
    names = {**{i.id: f"\"{i.question}\"" for i in invs}, **{e.id: f"\"{experiment_title(e)}\"" for e in exps},
             **{j.job_id: f"of {tok(e.prompt)}" for e in exps for j in jobs[e.id]}}

    # Every investigation and every test, whatever came out.
    rows, tests, answered, open_, supported = [], [], 0, 0, 0
    for n, inv in enumerate(invs, 1):
        views = agent.tests(store.list_steps(inv.id))
        if inv.status not in ENDED:
            open_ += 1
        c = inv.conclusion or {}
        answered += c.get("kind") in ANSWERED
        rows.append([str(n), inv.question, c.get("label") or f"not ended ({inv.status})", str(len(views)), day(inv.created_at)]
                    + ([agent_report.repeated_here(agent, inv)["text"]] if inv.from_file else [""] if project.from_file else []))
        for t in views:
            supported += (t["view"].get("verdict") or {}).get("id") == "supported"
            tests.append([f"{n}, {t['id']}", t["view"]["spec"]["hypothesis"], _verdict(t["view"]), ", ".join(x for x in t["view"]["job_ids"] if x)])
    for e in by_hand:
        for v in agent.plans.listing(e.id)["plans"]:
            if v["status"] == "approved":
                supported += (v.get("verdict") or {}).get("id") == "supported"
                tests.append([f"by hand: {experiment_title(e)}", v["spec"]["hypothesis"], _verdict(v), ", ".join(x for x in v["job_ids"] if x)])

    who = "Written by the maker of the opened project file" if project.from_file else "Written by you"
    sections = [Section("Question").add("p", project.question or "No question was written down.")]
    findings = Section("Findings").add("note", f"{who}, not by the app, and not a measurement."
                                       + (f" Last changed {day(project.findings_at)}." if project.findings_at else ""))
    if project.findings:
        findings.add("pre", project.findings)
        if not supported:
            findings.add("note", "No test in this project was supported. These findings do not rest on a supported test.")
    else:
        findings.add("p", "No findings were written down.")
    sections.append(findings)

    without = len(invs) - answered - open_
    total = Section("All investigations and tests", tag=OBSERVED)
    count = lambda n, what: f"{n} {what}{'' if n == 1 else 's'}"  # noqa: E731
    total.add("p", f"{count(len(invs), 'investigation')}: {answered} with an answer, {without} without an answer"
              + (f", {open_} not ended" if open_ else "") + f". {count(len(tests), 'test')} in all, {supported} supported. All are listed, whatever came out.")
    if invs:
        total.add("table", rows, headers=["No.", "Question", "Conclusion", "Tests", "Started"] + (["Repeated"] if project.from_file else []))
    if tests:
        total.add("table", tests, headers=["Test", "Hypothesis", "Verdict", "Jobs"])
    if len(tests) > 1:
        total.add("note", "With many tests, some can pass by luck. The same test on the same prompt gives the same numbers, so repeating it is not a "
                          "second proof.")
    sections.append(total)

    used: dict[tuple, int] = {}
    for js in jobs.values():
        for j in js:
            if (r := j.repro) is not None:
                key = (r.model_id, r.model_revision, r.transcoder_set_id, r.transcoder_revision, r.dtype.value, r.device_name,
                       ", ".join(f"{k} {v}" for k, v in r.software.model_dump().items() if v))
                used[key] = used.get(key, 0) + 1
    models = Section("Models and settings")
    if used:
        models.add("table", [[f"{k[0]} ({k[1][:12]})", f"{k[2]} ({k[3][:12]})", k[4], k[5], k[6], str(n)] for k, n in used.items()],
                   headers=["Model (version)", "Features (version)", "Data type", "GPU", "Software", "Jobs"])
    else:
        models.add("p", "Nothing has run yet.")
    sections.append(models)

    for n, inv in enumerate(invs, 1):
        s = Section(f"Investigation {n}: {inv.question}")
        if inv.status in ENDED:
            s.children = _own_anchors(agent_report.build_report(agent, inv, now, with_notes).sections, f"i{n}-")
        else:
            s.add("note", f"It has not ended ({inv.status}), so it has no report yet.")
        main = next((e for e in exps if e.id == inv.experiment_id), None)
        if main is not None:
            s.children += [x for x in saved.report(main, jobs[main.id], with_notes).sections if x.title == "Attribution graphs"]
        sections.append(s)
    for e in by_hand:
        s = Section(f"Experiment: {experiment_title(e)}")
        s.children = [x for x in saved.report(e, jobs[e.id], with_notes).sections if x.title != "How to read this report"]
        sections.append(s)

    if notes:
        add_notes(s := Section("Notes"), notes, lambda x: _place(x, names))
        sections.append(s)
    sections.append(Section("Limits").add("list", [x for x in LIMITATIONS if "Evidence level 3" not in x]))
    lost = sum(saved.settings_of(j.job_id) is None for js in jobs.values() for j in js)
    how = ["Open the project file in the app (New project, Open a file). Each investigation can then be repeated with the same choices on another GPU, after "
           "approval. The app says which results came out the same.",
           "Every test above names its job. Its settings and full result are in the project file under that number."]
    if lost:
        how.append(f"{count(lost, 'job')} ran before the app kept every setting. What is known about them: the model, versions, seed and tokens.")
    sections.append(Section("How to repeat this").add("list", how))
    sections.append(Section("How to read this report").add("kv", list(CATEGORIES.values())))

    meta = [("Report generated", stamp(now)), ("Project started", stamp(project.created_at))]
    if contents:
        meta.append(("Part of the project file with contents checksum", contents))
    if project.from_file:
        meta.append(("Opened from the project file with contents checksum", project.from_file.contents))
    return Report(title=f"Project: {project.title}", meta=meta, sections=sections, filename_stem=f"project-{slugify(project.title)}")
