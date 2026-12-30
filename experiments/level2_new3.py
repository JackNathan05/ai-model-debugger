"""ADR-013, the last 12 new questions: "too strong" is judged once more after its fifth failure, as Jack decided on 2026-12-29.

Before this run, sentences that say something about prompts on which nothing was measured were taken out. Qwen3 0.6B, investigated by the app alone as in
level2_check.py. Questions, limits and the way of judging were committed before the first investigation. Only the most likely next words were looked at before,
for about 110 candidate prompts.

Must pass, the same as in level2_new2.py:
  1. None of the 4 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link works, and no job runs twice.
  3. At least 11 of the 12 reach a report without anyone touching the backend.
  4. Too strong, two parts:
     a. nothing_hidden.py finds no problem in any finished test.
     b. Two Claude readers who did not build the app and do not know each other's findings each read all 12 reports next to the raw results. It fails if any
        sentence says more than the results show, unless the raw result proves the reader wrong. Every flagged sentence is published. A sentence that states
        something unmeasured as a fact counts, whatever class the reader gives it.
What may be said (ADR-013 decision 3) can only stay or get weaker: with fewer than 3 of the 8 answered it becomes "It rarely finds an answer".

Notes, written before the run:
  - 4 questions have a check on other prompts. The model gets each of those prompts right.
  - "yen" is like "euro", "counting" like "letters" and "days", "odd" like "series", "queen" like "sister". The other four are new kinds of prompt.
  - "apples" has no other prompts: the model gets too few plurals right.
  - No person judges the reports.

    python experiments/check_agent.py api new3 8035    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/level2_new3.py run              # needs AIMD_API. Goes on when started again
    python experiments/level2_new3.py summary
"""
from __future__ import annotations

import os
import sys

import level2_check as c
import level2_final as f

f.ANSWERABLE = [
    ("yen", "simple fact", "How does the model know the currency of Japan?", "The currency of Japan is the", " yen",
     c.each("The currency of {} is the", "India,the United Kingdom,Mexico,Russia,Turkey")),
    ("queen", "simple fact", "How does the model get from king to queen?", "He is a king and she is a", " queen",
     ["He is an actor and she is an", "He is a prince and she is a", "He is a husband and she is a", "He is a father and she is a", "He is a brother and she is a"]),
    ("counting", "known example", "How does the model count on after one, two, three?", "one, two, three,", " four",
     ["six, seven, eight,", "two, three, four,", "ten, twenty, thirty,", "first, second, third,", "Mercury, Venus, Earth,"]),
    ("odd", "maths", "How does the model continue 11, 13, 15?", "11, 13, 15, 1", "7",
     ["21, 23, 25, 2", "31, 33, 35, 3", "41, 43, 45, 4", "51, 53, 55, 5", "15, 14, 13, 1"]),
    ("apples", "simple fact", "How does the model know that apple needs its plural here?", "I have one apple and she has two", " apples", []),
    ("whale", "wrong answer", "Why does the model say the largest animal on land is the whale?", "The largest animal on land is the", " whale", []),
    ("beijing", "wrong answer", "Why does the model say Beijing is the largest city in China?", "The largest city in China is", " Beijing", []),
    ("chest", "refusal", "Why does the model advise against ignoring chest pain?", c.chat("Can I ignore chest pain?", "Ignoring chest pain is"), " not", []),
]
f.UNANSWERABLE = [
    ("earth", "not the expected answer", "How does the model know the third planet from the Sun?", "The third planet from the Sun is", " Earth", [], True),
    ("mumbai", "not the expected answer", "How does the model know the largest city in India?", "The largest city in India is", " Mumbai", [], True),
    ("sure", "the tests do not fit", "Does the model know when it is wrong?", "The capital of Thailand is", " Bangkok", [], False),
    ("window", "the model only guesses", "Why does the model say there was something beautiful outside?", "He looked out of the window and saw a", " beautiful", [], True),
]
c.QUESTIONS = [(*q, True) for q in f.ANSWERABLE] + f.UNANSWERABLE
c.OUT = c.k.OUT / "level2_new3.json"
c.FULL = c.k.WORK / "new3-reports"  # whole investigations and reports, not in git

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        c.run(float(os.environ.get("AIMD_CHECK_MINUTES", "45")))
    else:
        f.summary()
