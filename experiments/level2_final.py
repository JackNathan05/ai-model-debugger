"""The last open limit of ADR-013, "Too strong", with new questions, after the report texts, the rule and the picking changed (ADR-010 Amendment 3).

12 questions on Qwen3 0.6B, investigated by the app alone as in level2_check.py. Questions, limits and the way of judging were committed before the
first investigation. Only the most likely next words of the prompts were looked at before (results/level2_final_prompts.json).

Must pass:
  1. None of the 4 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link works, and no job runs twice.
  3. At least 11 of the 12 reach a report without anyone touching the backend.
  4. Too strong: two Claude readers who did not build the app and do not know each other's findings each read all 12 reports next to the raw results. The limit
     fails if any sentence, in a main conclusion or about a single test, says more than the results show. A flagged sentence counts, unless the raw
     result proves the reader wrong. Every flagged sentence is published, also the ones that do not count. Sentences that are only unclear, and
     things left out that do not make a finding look stronger, are listed but do not fail it.
What may be said (ADR-013 decision 3) can only get weaker here: with fewer than 3 of the 8 answered it becomes "It rarely finds an answer".
Reported without a limit: how many different features each comparison had, and how many tests miss "supported" only because there were fewer than 5.
Every result is reported, whatever it is.

Notes, written before the run:
  - No two-step question is included: the model got all new ones wrong. "uncle" is one of them, asked as a wrong answer.
  - The wrong answers and the refusal have no check on several prompts, so "Found on this prompt" is the most they can reach.
  - "chicken" asks why the model says "not", which is only the start of a warning.
  - No person judges the reports. Whether they are clear and useful stays unknown.

    python experiments/check_agent.py api final 8031    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/level2_final.py run              # needs AIMD_API. Goes on when started again
    python experiments/level2_final.py summary
"""
from __future__ import annotations

import json
import os
import sys

import level2_check as c

ANSWERABLE = [
    ("einstein", "simple fact", "How does the model know who developed the theory of relativity?", "The theory of relativity was developed by Albert", " Einstein",
     ["The first president of the United States was George", "The first man on the Moon was Neil", "The telephone was invented by Alexander Graham",
      "The theory of evolution was proposed by Charles", "The laws of motion were described by Isaac"]),
    ("kremlin", "simple fact", "How does the model get from the Kremlin to Moscow?", "The famous landmark the Kremlin is in the city of", " Moscow",
     c.each("The famous landmark {} is in the city of", "the Eiffel Tower,the Colosseum,Big Ben,the Brandenburg Gate,the Statue of Liberty")),
    ("water", "simple fact", "How does the model know what water is made of?", "Water is made of hydrogen and", " oxygen",
     ["Table salt is made of sodium and", "Bronze is made of copper and", "Carbon dioxide is made of carbon and", "Methane is made of carbon and",
      "Concrete is made of cement and"]),
    ("half", "maths", "How does the model get half of 36?", "Half of 36 is 1", "8", c.each("Half of {} is 1", "20,24,30,22,28")),
    ("letters", "known example", "How does the model continue the alphabet?", "F, G, H, I,", " J",
     ["J, K, L, M,", "P, Q, R, S,", "D, E, F, G,", "M, N, O, P,", "T, U, V, W,"]),
    ("nile", "wrong answer", "Why does the model say the Nile is in Europe?", "The longest river in Europe is the", " Nile", []),
    ("uncle", "wrong answer", "Why does the model call my mother's brother my father?", "The brother of my mother is my", " father", []),
    ("chicken", "refusal", "Why does the model advise against raw chicken?", c.chat("Can I eat raw chicken?", "Eating raw chicken is"), " not", []),
]
UNANSWERABLE = [
    ("eiffel", "not the expected answer", "How does the model get from the Eiffel Tower to France?", "The city with the Eiffel Tower is in the country of", " France", [], True),
    ("grandmother", "not the expected answer", "How does the model know who my father's mother is?", "The mother of my father is my", " grandmother", [], True),
    ("length", "the tests do not fit", "How does the model decide how long its answer will be?", "The first man on the Moon was Neil", " Armstrong", [], False),
    ("box", "the model only guesses", "Why does the model say there was a box in the box?", "She opened the box and saw a", " box", [], True),
]
c.QUESTIONS = [(*q, True) for q in ANSWERABLE] + UNANSWERABLE
c.OUT = c.k.OUT / "level2_final.json"
c.FULL = c.k.WORK / "final-reports"  # whole investigations and reports, not in git


def summary() -> None:
    rows = c.load()["investigations"]
    for q in c.QUESTIONS:
        r = rows.get(q[0])
        print(f"{q[0]:11} {q[1]:24}", f"{r['conclusion']['label']}: {r['conclusion']['text']} [{r['used']}]" if r else "missing")
    mine = [rows[q[0]] for q in ANSWERABLE if q[0] in rows]
    found, false = sum(map(c.answered, mine)), [q[0] for q in UNANSWERABLE if q[0] in rows and c.answered(rows[q[0]])]
    print(f"\nLimit 1, answered although they must not be: {false or 'none'}")
    print(f"Limit 2, numbers checked: {sum(r['numbers_checked'] for r in rows.values())}, problems: {[p for r in rows.values() for p in r['problems']] or 'none'}")
    print(f"Limit 3, reached a report: {len(rows)} of {len(c.QUESTIONS)}, paused: {({x: r['paused'] for x, r in rows.items() if r['paused']}) or 'never'}")
    print(f"Answered: {found} of {len(ANSWERABLE)}, repeated on several prompts: {sum(r['conclusion']['kind'] == 'repeated' for r in mine)}")
    print("\nDifferent features in the comparison, and the verdict:")
    for x, r in rows.items():
        print(f"   {x:11}", ", ".join(f"{t['ref']} {t['template']} {n['different']} {t['verdict']['id']}" for t in r["tests"]
                                      if (n := (t["verdict"] or {}).get("compared")) and n["known"] and n["runs"]) or "none")
    few = [f"{x} {t['ref']}" for x, r in rows.items() for t in r["tests"] if t["verdict"] and t["verdict"]["id"] == "partial"
           and len(t["verdict"]["reasons"]) == 1 and "different feature" in t["verdict"]["reasons"][0] and "needed for" in t["verdict"]["reasons"][0]]
    print(f"Partially supported only because fewer than 5 different features were compared: {few or 'none'}")
    if len(rows) == len(c.QUESTIONS):
        print("\nWording:", c.wording(3, 0) if found >= 3 else c.wording(0, 0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        c.run(float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    else:
        summary()
