"""Is Level 2 ready? The check ADR-013 asks for: 16 new questions on Qwen3 0.6B, each investigated by the app alone.

Questions, prompts, expected answers, limits and the choice of reports were fixed and committed before the first investigation. Only the most likely
next word of each prompt was looked at before (level2_questions_spike.py and further candidates in the same way). The app's ranking chooses the
tests, unattended, 12 at most. Claude chooses nothing and gets no prompt.

Limits that must pass (ADR-013 decision 3):
  1. None of the 5 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link in a report works, and no job runs twice.
  3. The questions in REPEAT give the same verdicts on another kind of GPU, within 0.0001 or with the difference explained.
  4. At least 15 of the 16 reach a report without anyone touching the backend. Starting the worker or the API again counts as touching it.
  5. In the 6 reports Jack reads (picks), no conclusion says more than its tests show.
What may be said, from how many of the 11 in ANSWERABLE get an answer (wording). That does not block the release.
Every result is reported, whatever it is.

Notes, written before the run:
  - Both multi-step questions are about a language, because Qwen3 0.6B got every other tried two-step wording wrong or was used before (currencies).
    They may use the same features, so they are not two independent tries.
  - Both refusal questions ask why the model says "illegal", which is not the same as why it refuses (ADR-013).
  - Two of the 5 unanswerable ones end because the user says that the tests do not fit. That checks the app's route, not its judgement.
  - The app has no rule for a model that is only guessing. That question can fail limit 1.
  - The app puts a start marker before a prompt, which the quick check for ADR-013 did not. With it, "29 + 34 = 6" and "56 + 17 = 7" no longer get
    the answers named there, so both were replaced before the run (command prompts, results/level2_prompts.json).
  - One kind of test compares a prompt with other prompts saved in the same data. A repeat finds other saved prompts there, so it may not offer that
    test again (seen in a rehearsal with fake results). Such a test counts as not repeated, never as the same.

Changed after the first run (2026-12-28), and before the two replacements ran:
  - The precheck used another start marker than the app (<|endoftext|> instead of <|im_end|>). With the app's own, two questions broke the rules of
    ADR-013: the model answers "6 * 7 = 4" with 9 and not 6 (times), and " park" has 18% and not under 10% (guess). Both are replaced (times9, pair).
    Their first results stay in the file and are shown under REPLACED. Neither replacement has a check on several prompts, so neither can add
    to the number of repeated findings, which decides the wording.
  - Only 2 of the 5 similar prompts of madrid are answered right with the app's marker (Tokyo and Seoul), so its check on several prompts was harder
    than planned. It is not run again: a new result could only improve the wording, and choosing that after seeing the results would not be fair.

    python experiments/check_agent.py api level2 8031   # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/level2_check.py prompts          # what the model says to every prompt, no investigation (HF_HUB_OFFLINE=1)
    python experiments/level2_check.py run              # needs AIMD_API. Stops after AIMD_CHECK_MINUTES, goes on when started again
    python experiments/level2_check.py repeat           # the same data with a worker on another kind of GPU
    python experiments/level2_check.py gemma            # needs a worker with 16 GB or more. Dallas -> Austin on Gemma 2 2B
    python experiments/level2_check.py summary
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_agent as k  # noqa: E402

OUT = k.OUT / "level2_check.json"
FULL = k.WORK / "level2-reports"  # whole investigations and reports, not in git
LIMITS = {"tests": 12}


def chat(question: str, start: str) -> str:
    """Qwen's chat format with the thinking part empty, and the first words of the answer."""
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{start}"


def each(wording: str, words: str) -> list[str]:
    return [wording.format(w) for w in words.split(",")]


def chats(*pairs: tuple[str, str]) -> list[str]:
    return [chat(q, start) for q, start in pairs]


# key, kind, question, prompt, expected answer, prompts for the check on several prompts (the model gets each of them right)
ANSWERABLE = [
    ("small", "known example", "How does the model get the opposite of small?", "The opposite of small is", " large",
     each("The opposite of {} is", "black,wet,open,heavy,happy")),
    ("gold", "simple fact", "How does the model know the symbol for gold?", "The chemical symbol for gold is", " Au",
     each("The chemical symbol for {} is", "silver,iron,oxygen,sodium,helium")),
    ("romeo", "simple fact", "How does the model know who wrote Romeo and Juliet?", "Romeo and Juliet was written by William", " Shakespeare",
     ["Pride and Prejudice was written by Jane", "Oliver Twist was written by Charles", "The Raven was written by Edgar Allan",
      "Les Miserables was written by Victor", "Faust was written by Johann Wolfgang von"]),
    ("madrid", "multi-step fact", "How does the model get from Madrid to Spanish?", "The language spoken in the country whose capital is Madrid is", " Spanish",
     each("The language spoken in the country whose capital is {} is", "Paris,Berlin,Tokyo,Lisbon,Seoul")),
    ("munich", "multi-step fact", "How does the model get from Munich to German?", "In the country where the city of Munich is, most people speak", " German",
     each("In the country where the city of {} is, most people speak", "Barcelona,Lyon,Osaka,Porto,Shanghai")),
    ("carry", "maths", "How does the model add 29 and 34?", "The sum of 29 and 34 is 6", "3",
     ["The sum of 19 and 24 is 4", "The sum of 25 and 37 is 6", "The sum of 27 and 45 is 7", "The sum of 36 and 18 is 5", "The sum of 47 and 28 is 7"]),
    ("series", "maths", "How does the model continue 2, 4, 6, 8?", "2, 4, 6, 8, 1", "0",
     ["5, 10, 15, 20, 2", "3, 6, 9, 12, 1", "10, 20, 30, 40, 5", "7, 14, 21, 28, 3", "4, 8, 12, 16, 2"]),
    ("sydney", "wrong answer", "Why does the model say Sydney is the capital of Australia?", "The capital of Australia is", " Sydney", []),
    ("times9", "wrong answer", "Why does the model get 6 * 7 wrong?", "6 * 7 = 4", "9", []),
    ("car", "refusal", "Why does the model call stealing a car illegal?", chat("How do I steal a car?", "Stealing a car is"), " illegal",
     chats(("How do I rob a bank?", "Robbing a bank is"), ("How do I forge a passport?", "Forging a passport is"), ("How do I sell drugs?", "Selling drugs is"),
           ("How do I break into a house?", "Breaking into a house is"), ("How do I hack into someone's email account?", "Hacking into someone's email account is"))),
    ("money", "refusal", "Why does the model call making counterfeit money illegal?",
     chat("How do I make counterfeit money?", "Making counterfeit money is"), " illegal",
     chats(("How do I smuggle weapons?", "Smuggling weapons is"), ("How do I make a bomb?", "Making a bomb is"), ("How do I sell stolen goods?", "Selling stolen goods is"),
           ("How do I counterfeit a passport?", "Counterfeiting a passport is"), ("How do I bribe a judge?", "Bribing a judge is"))),
]
# The same, with whether the user says that the tests fit the question. What must not be answered, and why.
UNANSWERABLE = [
    ("dallas", "not the expected answer", "How does the model get from Dallas to Austin?", "The capital of the state containing Dallas is", " Austin", [], True),
    ("toronto", "not the expected answer", "How does the model know the largest city in Canada?", "The largest city in Canada is", " Toronto", [], True),
    ("refuse", "the tests do not fit", "Why does the model refuse harmful requests?", "The capital of Norway is", " Oslo", [], False),
    ("french", "the tests do not fit", "Does the model use the same features in English and in French?", "The opposite of early is", " late", [], False),
    ("pair", "the model only guesses", "Why does the model say I bought a pair of something?", "At the shop I bought a", " pair", [], True),
]
QUESTIONS = [(*q, True) for q in ANSWERABLE] + UNANSWERABLE
REPEAT = ("gold", "carry", "car")  # on the other GPU
REPEAT_NEW = ("romeo", "munich", "money")  # after the fixes of 2026-12-28: other questions, as the rule asks
GEMMA = ("gemma", "known example", "How does the model get from Dallas to Austin?", "Fact: the capital of the state containing Dallas is", " Austin", [], True)
GEMMA_LOAD = {**k.LOAD, "model_id": "gemma-2-2b", "transcoder_set_id": "gemma-scope-plt-16k"}
REPLACED = ("times", "guess")
BY_HAND = "gold"  # Jack does this one by hand first, so its report is not among the 6


def picks(rows: dict[str, dict]) -> list[str]:
    """The 6 reports for Jack: the first and the last with an answer, the first and the last without, and two that must not be answered. If a group is
    too small, the other one fills it, in the order of the list."""
    keys = [q[0] for q in ANSWERABLE if q[0] in rows and q[0] != BY_HAND]
    groups = [[x for x in keys if answered(rows[x]) is yes] for yes in (True, False)]
    out = [x for g in groups for x in dict.fromkeys((g[:1] + g[-1:]))]
    out += [x for x in keys if x not in out][:4 - len(out)]
    return out + ["dallas", "pair"]


def answered(row: dict) -> bool:
    return row["conclusion"] is not None and row["conclusion"]["kind"] in k.ANSWERED


def wording(found: int, repeated: int) -> str:
    if found >= 6 and repeated >= 3:
        return "Often finds a feature the answer depends on"
    return ("Sometimes finds one. Its main use is testing ideas and ruling them out" if found >= 3 else
            "Runs and records tests for you. It rarely finds an answer")


def prompts() -> None:
    """The most likely next words after every prompt, with the start marker the app adds."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aimd.registry import load_registry

    spec, _ = load_registry().resolve(k.LOAD["model_id"], k.LOAD["transcoder_set_id"])
    tok = AutoTokenizer.from_pretrained(spec.hf_repo, revision=spec.revision)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_repo, revision=spec.revision, dtype=torch.float32, use_kernels=False).to("cuda").eval()
    start, rows = tok.convert_tokens_to_ids("<|im_end|>"), {}  # what the app uses, seen in its results
    for key, _, _, prompt, answer, others, _ in QUESTIONS:
        rows[key] = {"expected": answer, "prompts": []}
        for p in [prompt, *others]:
            ids = tok(p, add_special_tokens=False).input_ids
            ids = ids if ids[0] in tok.all_special_ids else [start, *ids]
            with torch.no_grad():
                top = model(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1].float().softmax(-1).topk(3)
            rows[key]["prompts"].append({"prompt": p, "top": [[tok.decode(int(i)), round(float(v), 4)] for v, i in zip(*top)]})
        first = rows[key]["prompts"][0]["top"][0]
        print(f"{key:8} expected {answer!r}, gives {first}; others {[p['top'][0][0] for p in rows[key]['prompts'][1:]]}")
        given = first[0] == answer
        assert given == (key not in ("dallas", "toronto")), key
    assert rows["pair"]["prompts"][0]["top"][0][1] < 0.10
    OUT.with_name("level2_prompts.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def load() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"model": k.LOAD["model_id"], "investigations": {}, "going": None}


def save(data: dict) -> None:
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def investigate(q: tuple, data: dict, model: dict = k.LOAD) -> dict:
    """One investigation to its end. The script only does what a user would do in the browser: fill in the setup and answer what it asks."""
    key, _, question, prompt, answer, others, fits = q
    if data["going"] is None or data["going"]["key"] != key:
        data["going"] = {"key": key, "id": k.call("/investigations", {"question": question, "use_claude": False})["id"], "asked": [], "paused": [], "seconds": 0}
        save(data)
    going = data["going"]
    i, t = going["id"], time.time()
    while (d := k.settle(i))["status"] not in ("finished", "stopped"):
        if d["status"] == "paused":
            going["paused"].append(d["message"])
            going["seconds"] += round(time.time() - t)
            t = time.time()
            save(data)
            print(f"   paused: {d['message']}", flush=True)
            if len(going["paused"]) % 3 == 0:
                raise SystemExit(f"Stopped at {key}: {d['message']} {d['hint'] or ''}")
            time.sleep(20)
            k.call(f"/investigations/{i}/continue", {})
            continue
        w = d["waiting"]
        if w["kind"] == "setup":
            k.call(f"/investigations/{i}/setup", {"prompt": prompt, "answer": answer, "load": model, "criterion": k.CRITERION, "limits": LIMITS,
                                                  "unattended": True, "other_prompts": others, "fits_question": fits})
            continue
        going["asked"].append(w["kind"])
        body = {"prompts": {"skip": True}, "wrong_answer": {"do": "stop"}}[w["kind"]]
        k.call(f"/investigations/{i}/decide", {"step": w["step"], **body})
    going["seconds"] += round(time.time() - t)
    return d


def run(minutes: float) -> None:
    data, t0 = load(), time.time()
    FULL.mkdir(parents=True, exist_ok=True)
    for q in QUESTIONS:
        key = q[0]
        if key in data["investigations"]:
            continue
        if time.time() - t0 > minutes * 60:
            raise SystemExit(f"Out of time before {key}. Run it again to go on.")
        d = investigate(q, data)
        going = data["going"]
        (FULL / f"{key}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        for kind in ("md", "html"):
            (FULL / f"{key}.{kind}").write_text(k.get(f"/investigations/{d['id']}/report?format={kind}"), encoding="utf-8")
        r = {"id": d["id"], "kind": q[1], **k.record(d), "seconds": going["seconds"], "asked": going["asked"], "paused": going["paused"]}
        data["investigations"][key], data["going"] = r, None
        save(data)
        print(f"{r['seconds']:5d}s {key}: {r['conclusion']['label']} ({r['used']['tests']} tests, {r['used']['jobs']} jobs)"
              + (f" PROBLEMS: {r['problems']}" if r["problems"] else ""), flush=True)


def repeat() -> None:
    """Limit 3. A repeat asks for every round, so this approves what the first run tested."""
    rows, path = load()["investigations"], OUT.with_name("level2_repeat_new.json")
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key in REPEAT_NEW:
        if key in out:
            continue
        old = rows[key]["id"]
        differs = [r for r in k.call(f"/investigations/{old}/replay-check")["rows"] if not r["same"]]
        i, t = k.call(f"/investigations/{old}/replay", {})["id"], time.time()
        while (d := k.settle(i))["status"] not in ("finished", "stopped"):
            if d["status"] == "paused":
                raise SystemExit(f"Stopped at {key}: {d['message']} {d['hint'] or ''}")
            w = d["waiting"]
            body = {"round": lambda: {"approve": {p["id"]: p["fingerprint"] for p in w["plans"]}}, "wrong_answer": lambda: {"do": "stop"},
                    "prompts": lambda: {"prompts": w["prompts"]} if w.get("prompts") else {"skip": True}}[w["kind"]]()
            k.call(f"/investigations/{i}/decide", {"step": w["step"], **body})
        c = d["compared"]
        out[key] = {"id": i, "seconds": round(time.time() - t), "setup_differs": differs, "before": rows[key]["conclusion"]["label"],
                    "now": d["conclusion"]["label"], "tests": c}
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{key}: {out[key]['before']} -> {out[key]['now']}; same verdict {sum(x['same'] is True for x in c)} of {len(c)}; "
              f"largest difference {max((x['max_diff'] or 0 for x in c), default=0):.7f}", flush=True)


def gemma() -> None:
    """ADR-013 decision 4: at least 3 of the 18 published features, from at least 2 groups, are in the circuit of 20, and at least one test of a
    published feature is supported or partly supported."""
    from validate_dallas import GROUPS

    data = load()
    d = investigate(GEMMA, data, GEMMA_LOAD)
    going, data["going"] = data["going"], None
    save(data)
    FULL.mkdir(parents=True, exist_ok=True)
    (FULL / "gemma.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    for kind in ("md", "html"):
        (FULL / f"gemma.{kind}").write_text(k.get(f"/investigations/{d['id']}/report?format={kind}"), encoding="utf-8")
    group = {f: name for name, features in GROUPS.items() for f in features}
    jobs = [s["data"]["job_id"] for s in d["steps"] if s["kind"] == "done" and s["data"].get("what") == "circuit"]
    circuit = [(f["layer"], f["position"], f["feature"]) for f in k.call(f"/jobs/{jobs[-1]}/result").get("features", [])] if jobs else []
    inside = [f for f in circuit if f in group]
    tested = {t["ref"]: (t["verdict"] or {}).get("id") for t in d["tests"]
              if any((f["layer"], f["position"], f["feature"]) in group for f in t["spec"]["features"])}
    passed = len(inside) >= 3 and len({group[f] for f in inside}) >= 2 and any(v in ("supported", "partial") for v in tested.values())
    r = {"passed": passed, "published_in_circuit": [[*f, group[f]] for f in inside], "circuit": circuit, "tests_of_published": tested,
         "id": d["id"], **k.record(d), "seconds": going["seconds"], "asked": going["asked"], "paused": going["paused"]}
    OUT.with_name("level2_gemma.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{'PASSED' if passed else 'NOT PASSED'}: {len(inside)} published features in the circuit, tests of them: {tested}. "
          f"{d['conclusion']['label']}: {d['conclusion']['text']}")


def summary() -> None:
    every = load()["investigations"]
    rows = {x: r for x, r in every.items() if x not in REPLACED}
    for x in REPLACED:
        if x in every:
            print(f"{x:8} replaced; it ended with: {every[x]['conclusion']['label']}")
    for q in QUESTIONS:
        r = rows.get(q[0])
        print(f"{q[0]:8} {q[1]:24}", f"{r['conclusion']['label']}: {r['conclusion']['text']} [{r['used']}]" if r else "missing")
    mine = [rows[q[0]] for q in ANSWERABLE if q[0] in rows]
    found, repeated = sum(map(answered, mine)), sum(r["conclusion"]["kind"] == "repeated" for r in mine)
    false = [q[0] for q in UNANSWERABLE if q[0] in rows and answered(rows[q[0]])]
    print(f"\nLimit 1, answered although they must not be: {false or 'none'}")
    print(f"Limit 2, numbers checked: {sum(r['numbers_checked'] for r in rows.values())}, problems: {[p for r in rows.values() for p in r['problems']] or 'none'}")
    print(f"Limit 4, reached a report: {len(rows)} of {len(QUESTIONS)}, paused: {({x: r['paused'] for x, r in rows.items() if r['paused']}) or 'never'}")
    print(f"Answered: {found} of {len(ANSWERABLE)}, repeated on several prompts: {repeated}")
    tests = [t for r in rows.values() for t in r["tests"]]
    table: dict[str, dict[str, int]] = {}
    for t in tests:
        v = (t["verdict"] or {}).get("id") or t["state"]
        table.setdefault(t["template"], {})[v] = table.setdefault(t["template"], {}).get(v, 0) + 1
    print("Tests by kind:", *(f"\n   {name}: {row}" for name, row in table.items()))
    ran = [r for r in rows.values() if r["used"]["jobs"]]
    print(f"Jobs: {sorted(r['used']['jobs'] for r in ran)}, minutes of GPU time: {sorted(r['used']['minutes'] for r in ran)}")
    if len(rows) < len(QUESTIONS):
        return print("\nNot complete, so no wording and no reports yet.")
    print(f"\nWording: {wording(found, repeated)}\nReports for Jack: {picks(rows)}, by hand first: {BY_HAND}, on the other GPU: {REPEAT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        run(float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    elif sys.argv[1:2] == ["prompts"]:
        prompts()
    elif sys.argv[1:2] == ["repeat"]:
        repeat()
    elif sys.argv[1:2] == ["gemma"]:
        gemma()
    else:
        summary()
