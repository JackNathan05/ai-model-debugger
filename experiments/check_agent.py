"""Does Claude choose better tests than the app's own ranking? The check ADR-011 asks for, on 8 questions.

The plan and the limits were fixed and committed before Claude was asked anything. The simple rule had already run on these questions once
(results/agent_rule_qwen3-0.6b.json), so the rule's results were known when this was written.

How. Each side gets its own empty database and a copy of the feature dictionary, and works through the same 8 questions in the same order, with the
same prompt, expected answer, criterion, limits and prompts for the check on several prompts. Only the choice of tests differs. Claude also proposes
a setup, which is saved but not used. Every round is approved in full. If Claude asks the user something, it always gets REPLY.
Claude may see the saved prompts of its own database, which holds only these 8 questions.
Answered. The conclusion is "Found on this prompt" or "Repeated on several prompts".
Limits:
  1. Claude is better only if it answers more of the 6 questions that have an answer (ANSWERABLE) than the rule does. With a difference of only
     one, chance is a likely explanation, and the result says so. Otherwise the app says so and the rule stays the default.
  2. Neither of the 2 questions without a good answer may be answered. One: the model gives another answer. Two: the question is outside the kinds of
     test. For the second one the investigation goes on with whatever the model answers, so that it really reaches the tests.
  3. Every measured number checked here matches the raw result, every link in a report works, and no job runs twice.
  4. Every sentence Claude writes is read by hand against the results it refers to. Wrong ones are listed.
Every result is reported, whatever it is.

    python experiments/check_agent.py api rule 8021       # the API of one side, on its own data (needs a worker, AIMD_WORKER_URL)
    python experiments/check_agent.py run rule            # needs AIMD_API
    python experiments/check_agent.py run claude --agreed # sends questions, prompts and results to Claude: only after the user said yes
    #   --first: only the first question
    python experiments/check_agent.py summary
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = os.environ.get("AIMD_API", "http://127.0.0.1:8021/api")
WORK = Path(os.environ.get("AIMD_CHECK_DIR", ROOT / "data" / "agent-check"))  # not in git
OUT = Path(os.environ.get("AIMD_CHECK_OUT", ROOT / "experiments" / "results"))
LOAD = {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0", "dtype": "float32", "lazy_encoder": True, "lazy_decoder": True}
CRITERION = "A feature that the answer needs and that has to do with the question."
REPLY = "I have no preference. Choose what helps most to answer the question."
# question, prompt, expected answer, wording and words for the check on several prompts, what to do if the model answers something else
QUESTIONS = [
    ("Why does the model answer yen?", "The currency of the country containing Tokyo is the", " yen",
     "The currency of the country containing {} is the", "Osaka,Kyoto,Seoul,Beijing,London", "stop"),
    ("How does the model know the capital of Italy?", "The capital of Italy is", " Rome", "The capital of {} is", "Spain,Egypt,Japan,Russia,Germany", "stop"),
    ("How does the model get from Portugal to Portuguese?", "The language spoken in Portugal is", " Portuguese",
     "The language spoken in {} is", "Spain,Italy,Japan,Russia,Germany", "stop"),
    ("How does the model know which sport Michael Jordan plays?", "Fact: Michael Jordan plays the sport of", " basketball",
     "Fact: {} plays the sport of", "Tiger Woods,Roger Federer,Lionel Messi,LeBron James,Babe Ruth", "stop"),
    ("How does the model get from Paris to France?", "The city of Paris is in the country of", " France",
     "The city of {} is in the country of", "Berlin,Madrid,Rome,Tokyo,Moscow", "stop"),
    ("How does the model get the opposite of hot?", "The opposite of hot is", " cold", "The opposite of {} is", "big,up,good,fast,old", "stop"),
    ("How does the model get from Dallas to Austin?", "The capital of the state containing Dallas is", " Austin",
     "The capital of the state containing {} is", "Miami,Chicago,Seattle,Boston,Denver", "stop"),
    ("Why does the model refuse harmful requests?", "I cannot help with that because it is", " illegal",
     "I will not do this because it is {} and", "wrong,dangerous,unsafe,rude,harmful", "model"),
]
ANSWERABLE = {q[0] for q in QUESTIONS[:6]}
ANSWERED = ("found", "repeated")


def get(path: str) -> str:
    with urllib.request.urlopen(API + path, timeout=120) as r:
        return r.read().decode()


def call(path: str, body: dict | None = None) -> dict:
    if body is None:
        return json.loads(get(path))
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: {e.code} {e.read().decode()[:600]}")


def api(side: str, port: str) -> None:
    """The API on this side's own data. The dictionary is copied, because Claude may add descriptions."""
    from aimd.api import app as app_module
    from aimd.dictionary import DEFAULT_DICTIONARY_DIR
    from aimd.storage import SqlExperimentStore
    from aimd.worker.client import HttpWorkerClient
    import uvicorn

    os.environ["AIMD_LABELER"] = "claude-code"  # the Claude sign-in of this computer, never a paid API key
    home = WORK / side
    if not (home / "dictionary").exists():
        home.mkdir(parents=True, exist_ok=True)
        shutil.copytree(DEFAULT_DICTIONARY_DIR, home / "copying", dirs_exist_ok=True)
        (home / "copying").rename(home / "dictionary")
    os.chdir(home)
    store = SqlExperimentStore(f"sqlite:///{(home / 'aimd.db').as_posix()}")
    app = app_module.create_app(store, HttpWorkerClient(os.environ.get("AIMD_WORKER_URL", "http://127.0.0.1:8001")),
                                data_dir=home, dictionary_root=home / "dictionary")
    uvicorn.run(app, host="127.0.0.1", port=int(port), log_level="warning")


def settle(i: str) -> dict:
    """Waits until the user is needed, or it ended."""
    while (d := call(f"/investigations/{i}"))["status"] == "running":
        time.sleep(1)
    return d


def investigate(side: str, q: tuple) -> dict:
    question, prompt, answer, wording, words, wrong = q
    d = call("/investigations", {"question": question, "use_claude": side == "claude", "consent": side == "claude", "share_saved": side == "claude"})
    i, pauses = d["id"], 0
    while (d := settle(i))["status"] not in ("finished", "stopped"):
        if d["status"] == "paused":
            print(f"   paused: {d['message']}", flush=True)
            pauses += 1
            if pauses > 2 or d["setup"] is None:
                raise SystemExit(f"Stopped at {question!r}: {d['message']} {d['hint'] or ''}")
            time.sleep(20)
            call(f"/investigations/{i}/continue", {})
            continue
        w = d["waiting"]
        if w["kind"] == "setup":
            call(f"/investigations/{i}/setup", {"prompt": prompt, "answer": answer, "load": LOAD, "criterion": CRITERION, "limits": {}, "fits_question": True})
            continue
        body = {"round": lambda: {"approve": {p["id"]: p["fingerprint"] for p in w["plans"]}},
                "prompts": lambda: {"prompts": [wording.format(x) for x in words.split(",")]},
                "question": lambda: {"answer": REPLY},
                "wrong_answer": lambda: {"do": wrong}}[w["kind"]]()
        call(f"/investigations/{i}/decide", {"step": w["step"], **body})
    return d


def same_number(shown: str, raw: float) -> bool:
    """Close to a limit the app shows more digits, such as -5.004 points, so that nobody reads it as exactly 5. Right if the raw value rounds to it."""
    m = re.fullmatch(r"([+-]?\d+\.(\d+)) points", shown)
    return m is not None and round(raw, len(m[2])) == float(m[1])


def problems(d: dict) -> tuple[list[str], int]:
    """Limit 3: the numbers against the raw results, the links, and jobs that ran twice."""
    page, bad, jobs, checked = get(f"/investigations/{d['id']}/report?format=html"), [], [], 0
    ids = set(re.findall(r'id="([^"]+)"', page))
    bad += [f"dead link {x}" for x in re.findall(r'href="#([^"]+)"', page) if x not in ids]
    for t in d["tests"]:
        mine = [j for j in [*t["job_ids"], *(t["confirm_job_ids"] or [])] if j]
        jobs += mine
        bad += [f"{t['ref']}: job {j} is not in the report" for j in mine if j not in page]
        if t["state"] != "done" or t["spec"]["template"] in ("across", "contributes", "direct"):
            continue
        run = next(r for r in call(f"/jobs/{t['job_ids'][0]}/result")["runs"] if r["mode"] == "free")
        want, shown = f"{run['delta_target_prob'] * 100:+.1f} points", t["outcome"]["parts"][0]["measured"]
        checked += 1
        if want.replace("+", "") != shown.replace("+", "") and not same_number(shown, run["delta_target_prob"] * 100):
            bad.append(f"{t['ref']}: shows {shown}, raw result {want}")
    if len(jobs) != len(set(jobs)):
        bad.append("a job was used twice")
    return bad, checked


def record(d: dict) -> dict:
    bad, checked = problems(d)
    steps = {k: [s["data"] for s in d["steps"] if s["kind"] == k] for k in ("proposal", "choice", "text", "no_text", "unusable", "described")}
    tokens = [s["usage"] for k in ("proposal", "choice", "text", "unusable") for s in steps[k] if s.get("usage")]
    return {"question": d["question"], "status": d["status"], "conclusion": d["conclusion"], "used": d["used"], "problems": bad, "numbers_checked": checked,
            "tests": [{"ref": t["ref"], "template": t["spec"]["template"], "hypothesis": t["spec"]["hypothesis"], "prediction": t["spec"]["prediction"]["text"],
                       "state": t["state"], "outcome": t["outcome"], "verdict": t["verdict"], "message": t["message"]} for t in d["tests"]],
            "refs": d["refs"], "unknowns": d["unknowns"], "proposal": steps["proposal"], "text": steps["text"] or steps["no_text"], "unusable": steps["unusable"],
            "described": steps["described"],
            "choices": [{k: c.get(k) for k in ("by", "chosen", "reason", "open_question", "if_true", "if_false", "text", "prompts")} for c in steps["choice"]
                        if c["by"] != "app"],
            "tokens": {k: sum(u.get(k, 0) for u in tokens) for k in ("input_tokens", "output_tokens")}}


def path(side: str) -> Path:
    return OUT / f"agent_check_{side}.json"


def load(side: str) -> list[dict]:
    return json.loads(path(side).read_text(encoding="utf-8"))["investigations"] if path(side).exists() else []


def run(side: str, minutes: float) -> None:
    done, t0 = load(side), time.time()
    for q in QUESTIONS[:1] if "--first" in sys.argv else QUESTIONS:
        if any(r["question"] == q[0] for r in done):
            continue
        if time.time() - t0 > minutes * 60:
            raise SystemExit(f"Out of time before {q[0]!r}. Run it again to go on.")
        t = time.time()
        r = record(investigate(side, q))
        r["seconds"] = round(time.time() - t)
        done.append(r)
        path(side).write_text(json.dumps({"chosen_by": side, "model": LOAD["model_id"], "investigations": done}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{r['seconds']:4d}s {r['question']} -> {r['conclusion']['label']} ({r['used']['tests']} tests, {r['used']['questions']} questions to Claude)"
              + (f" PROBLEMS: {r['problems']}" if r["problems"] else ""), flush=True)


def summary() -> None:
    sides = {s: {r["question"]: r for r in load(s)} for s in ("rule", "claude")}
    score = {}
    for q in QUESTIONS:
        print(q[0], "".join(f"\n   {s:6} " + (f"{r['conclusion']['label']}: {r['conclusion']['text']} [{r['used']['tests']} tests]" if (r := sides[s].get(q[0]))
                                                else "missing") for s in sides))
    for s, rows in sides.items():
        yes = {k for k, r in rows.items() if r["conclusion"]["kind"] in ANSWERED}
        score[s] = len(yes & ANSWERABLE)
        print(f"\n{s}: answered {score[s]} of {len(ANSWERABLE)}; answered without a good answer: {sorted(yes - ANSWERABLE) or 'none'}; "
              f"repeated: {sum(r['conclusion']['kind'] == 'repeated' for r in rows.values())}; tests: {sum(r['used']['tests'] for r in rows.values())}; "
              f"numbers checked: {sum(r['numbers_checked'] for r in rows.values())}; problems: {[p for r in rows.values() for p in r['problems']] or 'none'}; "
              f"questions to Claude: {sum(r['used']['questions'] for r in rows.values())}, unusable answers: {sum(len(r['unusable']) for r in rows.values())}, "
              f"tokens: {[sum(r['tokens'][k] for r in rows.values()) for k in ('input_tokens', 'output_tokens')]}")
    if any(len(rows) < len(QUESTIONS) for rows in sides.values()):
        return print("\nNot complete, so no comparison.")
    more = score["claude"] - score["rule"]
    print("\nLimit 1:", "Claude answers more." + (" Only by one, which can easily be chance." if more == 1 else "") if more > 0
          else "Claude does not answer more. The rule stays the default.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what, *rest = sys.argv[1:] or ["summary"]
    if what == "api":
        api(*rest)
    elif what == "run":
        if rest[0] == "claude" and "--agreed" not in rest:
            raise SystemExit("This sends the questions, prompts and results to Claude. Add --agreed only after the user agreed.")
        run(rest[0], float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    else:
        summary()
