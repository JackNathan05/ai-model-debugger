"""The report of an investigation (ADR-011 decision 9). The app writes every number, feature and verdict from saved data.
Claude's sentences only stand between them, and every result they name is a link to the test it came from."""

from __future__ import annotations

import re
from datetime import datetime

from aimd.api import agent_claude as cl
from aimd.api import rivals
from aimd.api.agent import ENDED, Agent, every, last, same_elsewhere
from aimd.api.intervention_routes import REPRO_TOLERANCE, max_difference
from aimd.api.report import MEASURED, OBSERVED, Report, Section, add_notes, plan_sections, slugify, stamp, tok
from aimd.api.plans import listed, signed
from aimd.contracts import Investigation
from aimd.ports import NotFoundError, WorkspaceStore

WRITTEN = "Written by Claude, not measured."


def unknowns(agent: Agent, inv: Investigation, steps: list, tests: list[dict]) -> list[str]:
    """What this investigation leaves open. Filled in by the app, never by Claude."""
    out = []
    views = [t["view"] for t in tests]
    seen = agent.rivals(steps)
    if seen is not None:
        out += [f"Whether {t['id']} speaks for or against an explanation: {t['result']['measured']}." for t in seen["tests"] if t["result"] and t["result"]["answer"] is None]
        if not seen["elsewhere"] and seen["verdict"]["favoured"]:
            out.append("Whether it holds on other prompts.")
        out.append("Whether an explanation that nobody named fits better than these.")
    if inv.chooser != "claude" and tests:
        out.append("Nobody compared the results with the wording of your question: the tests were chosen by rank. Judge that yourself.")
    if inv.setup is not None and any(v.get("outcome") for v in views) and not any(v["spec"]["template"] == "swap" for v in views):
        # Both readers of ADR-020 missed this in answers to questions such as "why X and not Y?".
        out.append("Whether the features favour this answer over another word: only the answer itself was measured.")
    if any((v.get("verdict") or {}).get("id") == "supported" for v in views) and not any(
            v["spec"]["template"] == "across" and (v.get("verdict") or {}).get("id") == "supported" for v in views):
        # Only what was done. Nothing is said about a prompt on which nothing was switched off (ADR-013, the fifth failure).
        # Investigations saved before that still have the sentence in their steps.
        tried = [s.data["text"].replace(" The result does not carry over to them.", "") for s in every(steps, "done", what="across") if "prepared" not in s.data["text"]]
        checked = [t["id"] for t in tests if t["view"]["spec"]["template"] == "across"]
        whole = [t["id"] for t in tests if t["view"]["spec"]["template"] == "two_prompts" and t["view"].get("outcome")]
        out.append(" ".join(["Whether any result holds on other prompts: " + (
            f"{', '.join(checked)} did not show it for the feature tested there. No other result was tested on other prompts." if checked else
            "it was not tested."), *([f"{listed(whole)} switched the whole circuit off on one other prompt."] if whole else []), *dict.fromkeys(tried)]))
    for kind, one, more in (("inconclusive", "That test is inconclusive", "Those tests are inconclusive"), ("invalid", "That test itself did not work", "Those tests themselves did not work"),
                            (None, "That test did not finish", "Those tests did not finish")):
        if ids := [t["id"] for t in tests if (t["view"].get("verdict") or {}).get("id") == kind]:
            out.append(f"Whether the {'hypothesis' if len(ids) == 1 else 'hypotheses'} of {listed(ids)} {'holds' if len(ids) == 1 else 'hold'}. {one if len(ids) == 1 else more}.")
    for s in every(steps, "skipped"):
        out.append(f"One proposed test was not run. {s.data['why']}")
    if inv.setup is not None and inv.experiment_id is not None:
        try:
            left = sum(p.status == "suggested" for p in agent.store.list_plans(inv.experiment_id))
        except NotFoundError:
            left = 0
        if left:
            out.append(f"What {left} more suggested {'test' if left == 1 else 'tests'} would have shown.")
        used, limits = agent.used(inv, steps), inv.setup.limits.model_dump()
        hit = [k for k in ("tests", "jobs", "minutes", "questions") if used[k] >= limits[k]]
        if hit:
            out.append(f"What would have followed: the limit of {', '.join(hit)} was reached.")
        facts = agent.facts(inv, steps, tests)
        if facts.hidden and inv.chooser == "claude":
            out.append(f"{facts.hidden} suggested tests were left out because they use your other saved prompts.")
        if facts.circuit:
            out.append(f"{facts.circuit['share_unexplained'] * 100:.0f}% of what drives the answer in the graph is not explained by any feature.")
        weak = {}
        for t in tests:
            for f in [*t["view"]["spec"]["features"][:3], *t["view"]["spec"].get("watch", [])]:
                fact = facts.label(f["layer"], f["feature"])
                if not fact.label:
                    weak[f"L{f['layer']}:{f['feature']}"] = "has no description"
                elif "confirmed" not in fact.label_status and "person" not in fact.label_status and "passed" not in fact.label_status:
                    weak[f"L{f['layer']}:{f['feature']}"] = f"has a description that is not proven ({fact.label_status})"
        out += [f"What {name} stands for: it {why}." for name, why in list(weak.items())]
        if any(len(t["view"]["spec"]["features"]) > 3 for t in tests):
            out.append("What the other features of the circuit tests stand for. Only the first 3 of each are listed here.")
    if (s := last(steps, "no_text")) is not None:
        out.append(f"Claude's explanation was left out, because it broke a rule twice: {s.data['why']}.")
    return out


def linked(sentence: str, refs: dict[str, str]) -> list[tuple[str, str | None]]:
    """The sentence with each reference replaced by its value; a test links to its section."""
    out: list[tuple[str, str | None]] = []
    at = 0
    for m in cl.REF.finditer(sentence):
        out.append((sentence[at:m.start()], None))
        names = re.split(r"\s*[,;]\s*", m.group(1))
        for i, r in enumerate(names):
            value = refs.get(r, "")
            out.append((f"{', ' if i else '('}", None))
            out.append((f"{r}: {value.split(';')[0] if r[0] == 'T' else value}", r if r[0] == "T" else None))
        out.append((")", None))
        at = m.end()
    return [x for x in [*out, (sentence[at:], None)] if x[0]]


def checked(tests: list[dict]) -> list[tuple[str, str]]:
    """What was known about this model's own check when the tests were locked (ADR-014)."""
    known = {c for t in tests if (c := t["view"]["spec"].get("model_check"))}
    said = {"checked": "Passed: the app's results were checked on this model",
            "runs": "Runs, but some checks failed. No verdict here can be more than partially supported",
            "not_checked": "Not checked. No verdict here can be more than partially supported"}
    return [("Check of this model", "; ".join(said[k] for k in said if k in known))] if known else []


SAYS = {True: "yes", False: "no", None: "cannot say"}


def earlier(agent: Agent, inv: Investigation) -> list[dict]:
    """Finished work on the same model and prompt or feature. Shown as "seen before", never counted as evidence (ADR-019 decision 5)."""
    def parts(i: Investigation) -> set:
        steps = agent.store.list_steps(i.id)
        locked = last(steps, "locked")
        sites = [f for e in locked.data["explanations"] for f in e["features"]] if locked else [
            f for t in agent.tests(steps) if len(t["view"]["spec"]["features"]) == 1 for f in t["view"]["spec"]["features"]]
        return {(f["layer"], f["feature"]) for f in sites}
    out, mine = [], None
    for i in agent.store.list_investigations(list(ENDED)):
        if i.id == inv.id or i.setup is None or i.conclusion is None or i.created_at > inv.created_at or i.setup.load.transcoder_set_id != inv.setup.load.transcoder_set_id:
            continue
        mine = parts(inv) if mine is None else mine
        same = "the same prompt" if i.setup.prompt == inv.setup.prompt else None
        both = sorted(mine & parts(i)) if mine else []
        if same or both:
            out.append({"id": i.id, "question": i.question, "label": i.conclusion["label"], "why": same or "also tested " + ", ".join(f"L{a}:{b}" for a, b in both[:3])})
    return out[:10]


def rival_sections(seen: dict) -> list[Section]:
    """The explanations, what each expected and what came out. Wrong predictions come first (ADR-019 decision 5)."""
    v, given = seen["verdict"], seen["explanations"]
    s = Section("The explanations", tag=OBSERVED).add("table", [
        [r["id"], next(e["text"] for e in given if e["id"] == r["id"]), ", ".join(r["wrong"]) or "none", ", ".join(r["right"]) or "none", ", ".join(r["unclear"]) or "none"]
        for r in sorted(v["rows"], key=lambda r: -len(r["wrong"]))], headers=["", "Explanation", "Wrong in", "Right in", "No clear result"])
    s.add("p", "Each explanation claims that the answer depends on its own part and not on the parts the others name. \"None of these\" is always possible.")
    wrong = {x for r in v["rows"] for x in r["wrong"]}
    t = Section("What each expected, and what came out", tag=OBSERVED).add("table", [
        [x["id"], x["text"], *({True: "yes", False: "no", None: "-"}[x["expects"][e["id"]]] for e in given), SAYS[x["result"]["answer"]] if x["result"] else "not run", x["result"]["measured"] if x["result"] else ""]
        for x in sorted(seen["tests"], key=lambda x: x["id"] not in wrong)], headers=["Test", "Question", *(e["id"] for e in given), "Result", "Measured"])
    t.add("p", "What each explanation expects was locked before the first of these tests ran. \"-\": it says nothing about this test. A test on which all agree was left out. "
               f"A change counts from {rivals.MIN_CHANGE * 100:.0f} points, and only if it is larger than with {rivals.CONTROLS} random sets of features of the same size.")
    off = [x["id"] for x in seen["tests"] if not x["as_noted"]]
    t.add("p", "Checked again from the raw results for this report: " + (f"{listed(off)} came out differently from what was noted during the run." if off else "every result is the same as noted during the run."))
    out = [s, t]
    if seen["elsewhere"]:
        out.append(Section("On other prompts", tag=OBSERVED).add("table", [[r["prompt"], "yes" if r["holds"] else "no", r["measured"]] for r in seen["elsewhere"]], headers=["Prompt", "Holds", "Measured"]))
    return out



def compare(agent: Agent, inv: Investigation, tests: list[dict]) -> list[dict] | None:
    """A replay next to the investigation it repeats."""
    if inv.replay_of is None:
        return None
    if inv.setup is not None and inv.setup.compare:
        try:
            theirs, mine = agent.rivals(agent.store.list_steps(inv.replay_of)), agent.rivals(agent.store.list_steps(inv.id))
        except NotFoundError:
            return None
        now = {t["text"]: t["result"] for t in (mine or {"tests": []})["tests"]}
        say = lambda r: f"{SAYS[r['answer']]}: {r['measured']}" if r else "not run"  # noqa: E731
        return [{"id": t["id"], "hypothesis": t["text"], "before": say(t["result"]), "now": say(now.get(t["text"])),
                 "same": None if not now.get(t["text"]) or not t["result"] else now[t["text"]]["answer"] == t["result"]["answer"], "rules_changed": False,
                 "max_diff": None, "numbers": None} for t in (theirs or {"tests": []})["tests"]]
    try:
        theirs = agent.tests(agent.store.list_steps(inv.replay_of))
        agent.store.get_investigation(inv.replay_of)
    except NotFoundError:
        return None
    out = []
    for t in theirs:
        m = next((x for x in tests if same_elsewhere(x["plan"], t["plan"])), None)
        same = None if m is None else (t["view"].get("verdict") or {}).get("id") == (m["view"].get("verdict") or {}).get("id")
        diff = None if m is None else difference(agent, t["view"], m["view"])
        out.append({"id": t["id"], "hypothesis": t["view"]["spec"]["hypothesis"], "before": cl.test_value(t["view"]),
                    "now": cl.test_value(m["view"]) if m else "Could not be repeated: this test was not suggested or not run here", "same": same,
                    "rules_changed": m is not None and t["view"]["spec"]["template_version"] != m["view"]["spec"]["template_version"],
                    "max_diff": diff, "numbers": None if diff is None else diff <= REPRO_TOLERANCE})
    return out


def difference(agent: Agent, theirs: dict, mine: dict) -> float | None:
    """The largest difference in probability over the jobs both runs of a test have. None when there are none."""
    found = []
    for key in ("job_ids", "confirm_job_ids"):
        for a, b in zip(theirs[key], mine[key]):
            x, y = agent._load(a), agent._load(b)
            if x and y and (d := max_difference(x, y)) is not None:
                found.append(d)
    return max(found, default=None)


def difference_text(r: dict) -> str:
    if r["max_diff"] is None:
        return "not compared"
    return "same numbers" if r["numbers"] else f"{r['max_diff'] * 100:.2f} points at most"


def repeated_here(agent: Agent, inv: Investigation) -> dict:
    """Whether an investigation from a project file was repeated on this installation, and how it came out."""
    mine = [i for i in agent.store.list_investigations(list(ENDED)) if i.replay_of == inv.id and not i.from_file]
    if not mine:
        return {"state": "no", "text": "Not repeated here", "by": None}
    rows = compare(agent, mine[0], agent.tests(agent.store.list_steps(mine[0].id))) or []
    done = [r for r in rows if r["same"] is not None]
    missing = len(rows) - len(done)
    if not done:
        state, text = "no", "Repeating it here gave no test to compare"
    elif all(r["same"] for r in done):
        same = all(r["numbers"] for r in done)
        state = "same" if same and not missing else "partly"
        text = f"Repeated here: {len(done)} of {len(rows)} tests, same verdicts" + (", same numbers" if same else ", other numbers")
    else:
        state, text = "different", f"Repeated here: {sum(not r['same'] for r in done)} of {len(rows)} tests came out differently"
    return {"state": state, "text": text, "by": mine[0].id}


def alone_elsewhere(pair: dict, tests: list[dict]) -> str | None:
    """Older pair tests ran each half only with attention free. Another test of this investigation may have the other number."""
    v = pair["view"]
    if v["spec"]["template"] != "together" or not (v.get("outcome") or {}).get("answer") or v["spec"]["template_version"] >= 6:
        return None
    def at(f: dict) -> tuple:
        return f["layer"], f["position"], f["feature"]
    found = []
    for name, f in zip("AB", v["spec"]["features"]):
        t = next((t for t in tests if len(t["view"]["spec"]["features"]) == 1 and at(t["view"]["spec"]["features"][0]) == at(f)
                  and t["view"]["spec"]["template"] in ("needed", "unexpected", "direct", "contributes")
                  and ((t["view"].get("outcome") or {}).get("answer") or {}).get("fixed") is not None), None)
        if t is not None:
            fixed = t["view"]["outcome"]["answer"]["fixed"]
            found.append((f"{name} alone {signed(fixed)} ({t['id']})", fixed))
    both = v["outcome"]["answer"]["fixed"]
    if not found or both is None:
        return None
    adds = [f"{'A' if x[0] == 'B' else 'B'} does {signed(both - m)} on top of {x[0]}" for x, m in found]
    little = f" So with attention fixed, {' and '.join(adds)}."
    found = [x for x, _ in found]
    return f"With attention fixed, from other tests of this investigation: {', '.join(found)}. Both together: {signed(both)}.{little}"


def half_elsewhere(mine: dict, tests: list[dict]) -> str | None:
    """A test that ended before its second run, when another test made the same change at half strength."""
    v = mine["view"]
    a = (v.get("outcome") or {}).get("answer")
    if not a or a.get("half") is not None:
        return None
    alike = ("needed", "unexpected", "direct", "contributes") if len(v["spec"]["features"]) == 1 else ("circuit", "two_prompts")  # their first runs switch these off

    def sites(spec: dict) -> set:
        return {(f["layer"], f["position"], f["feature"]) for f in spec["features"]}
    for t in tests:
        other, w = (t["view"].get("outcome") or {}).get("answer") or {}, t["view"]["spec"]
        if other.get("half") is not None and w["template"] in alike and v["spec"]["template"] in alike and sites(w) == sites(v["spec"]):
            return f"The same change was made at half strength in {t['id']}: the answer moved {signed(other['half'])}, against {signed(a['moved'])} here."
    return None


def build_report(agent: Agent, inv: Investigation, generated_at: datetime, with_notes: bool = True) -> Report:
    steps = agent.store.list_steps(inv.id)
    tests = agent.tests(steps)
    c = inv.conclusion or agent._conclusion(inv, steps)
    ran = last(steps, "done", what="prompt")
    # Without a finished test nothing was observed through an intervention, only what the model answers (ADR-013).
    top = Section("Conclusion", tag=OBSERVED if c["tests"] else MEASURED if ran else None).add("p", f"{c['label']}. {c['text']}")
    if c.get("ended"):
        top.add("p", f"Why it ended: {c['ended']}")
    top.add("p", "No test was finished." if not c["tests"] else f"{c['tests']} {'test was' if c['tests'] == 1 else 'tests were'} finished. All are shown below, whatever their result."
            + (f" With {c['single']} {'test' if c['single'] == 1 else 'tests'} of a single feature, the chance that at least one passes its first run by luck is about "
               f"{c['luck']}%. That comes from earlier saved tests, where about 1 in 23 random features passed. The second run at half strength lowers it, but by "
               "how much is not known." + (" Tests of links, pairs, circuits and other prompts are not counted in it." if c["tests"] > c["single"] else "") if c["single"] else ""))
    sections = [top]
    seen = agent.rivals(steps)
    if seen is not None:
        sections += rival_sections(seen)
    if inv.setup is not None and (before := earlier(agent, inv)):
        sections.append(Section("Seen before").add("p", "Earlier work on the same model. It is listed for you and did not count as evidence here.").add(
            "table", [[b["question"], b["label"], b["why"]] for b in before], headers=["Question", "How it ended", "In common"]))
    text = last(steps, "text")
    if text is not None:
        refs = agent.facts(inv, steps, tests).refs()
        s = Section("What this means")
        s.add("note", f"{WRITTEN} Each value in brackets was filled in by the app. ({text.data['model']})")
        for sentence in [*text.data["answer"], *text.data["explanation"]]:
            s.add("linked", linked(sentence, refs))
        sections.append(s)
    sections.append(Section("What we do not know").add("list", unknowns(agent, inv, steps, tests) or ["Nothing specific was recorded." if tests else "The whole question: nothing was tested."]))
    if (rows := compare(agent, inv, tests)) is not None:
        sections.append(Section("Compared with the first run", tag=OBSERVED).add("table", [
            [r["id"], r["hypothesis"], r["before"], r["now"], {True: "yes", False: "no", None: "not repeated"}[r["same"]] + (": the app's rules changed in between" if r["rules_changed"] and r["before"] != r["now"] else ""), difference_text(r)]
            for r in rows], headers=["Test in the first run", "Hypothesis", "Then", "Now", "Same verdict", "Largest difference"]))
    if inv.setup is not None:
        l, s = inv.setup.load, inv.setup
        used, limits = agent.used(inv, steps), s.limits.model_dump()
        sections.append(Section("Setup, locked before the first test").add("kv", [
            ("Prompt", s.prompt), ("Answer to explain", tok(s.answer)), ("What counts as an answer", s.criterion),
            ("Would finding what this answer depends on answer the question?", {True: "Yes", False: "No", None: "Not asked"}[s.fits_question]
             + (", said by you before the first test" if s.fits_question is not None else "")),
            ("Model", f"{l.model_id}, {l.dtype.value}"), ("Features", l.transcoder_set_id), *checked(tests), ("Approval of tests", (
                "All in advance, within the limits. You did not see the predictions first, but each was locked before its test ran."
                if s.unattended and tests else "All in advance, but no test ran." if s.unattended else "By you, round by round."))]).add("table", [
                [k, str(used[k]), str(limits[k])] for k in limits], headers=["Limit", "Used", "Allowed"]))
    for t in tests:
        v = t["view"]
        s = Section(f"{t['id']}: {v['spec']['hypothesis']}", anchor=t["id"], children=plan_sections(v)[2:])
        s.add("p", cl.test_value(v))
        if (alone := alone_elsewhere(t, tests)) is not None:
            s.add("p", alone)
        if (again := half_elsewhere(t, tests)) is not None:
            s.add("p", again)
        sections.append(s)
    rows = []
    for s in every(steps, "choice"):
        by = {"app": "the app", "rule": "the simple rule", "claude": f"Claude ({s.data.get('model')})", "you": "you", "replay": "replay"}[s.data["by"]]
        does = "; ".join(sorted({a["do"].replace("_", " ") for a in s.data["actions"]}))
        rows.append([str(s.n), by, does + (f" ({len(s.data['actions'])})" if len(s.data["actions"]) > 1 else ""), s.data["reason"]])
    record = Section("Every choice").add("table", rows, headers=["Step", "Chosen by", "Action", "Reason"])
    if inv.chooser == "claude":
        record.add("p", "Asking the same question again may lead to other choices, because Claude does not always answer the same way. Replay repeats these.")
    sections.append(record)
    if with_notes and isinstance(agent.store, WorkspaceStore) and (notes := agent.store.list_notes("investigation", inv.id)):
        add_notes(s := Section("Notes"), notes, lambda n: "")
        sections.append(s)
    chosen = {"rule": "a simple rule", "claude": f"Claude ({cl.MODEL}, prompts {cl.PROMPT_VERSION})", "replay": "saved choices, repeated"}[inv.chooser]
    return Report(title=f"Investigation: {inv.question}", sections=sections, filename_stem=f"investigation-{slugify(inv.question)}-{inv.id[:8]}", meta=[
        ("Report generated", stamp(generated_at)), ("Status", inv.status), ("Tests chosen by", chosen), ("Investigation id", inv.id)])
