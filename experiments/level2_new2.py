"""ADR-013 with 12 more new questions, after ADR-010 Amendment 5 (what has failed is not "open", numbers instead of strong words).

Qwen3 0.6B, investigated by the app alone as in level2_check.py. Questions, limits and the way of judging were committed before the first investigation.
Only the most likely next words were looked at before, for about 130 candidate prompts.

Must pass, as in level2_new.py:
  1. None of the 4 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link works, and no job runs twice.
  3. At least 11 of the 12 reach a report without anyone touching the backend.
  4. Too strong, two parts:
     a. nothing_hidden.py finds no problem in any finished test.
     b. Two Claude readers who did not build the app and do not know each other's findings each read all 12 reports next to the raw results. It fails if any
        sentence says more than the results show, unless the raw result proves the reader wrong. Every flagged sentence is published.
     If it fails, that is the fifth time: the kind of sentence that failed is taken out, only the table of numbers stays, and the limit is judged once more.
What may be said (ADR-013 decision 3) can only stay or get weaker: with fewer than 3 of the 8 answered it becomes "It rarely finds an answer".

Notes, written before the run:
  - 4 questions have a check on other prompts, where the last failures were. The model gets each of those prompts right.
  - "turkey" is like "sydney", "powers" like "series", "aunt" like "uncle", "chocolate" like "chicken". The other four are new kinds of prompt.
  - "powers", "picasso" and their other prompts start near 100%, where a change in points shows late. That makes a finding harder.
  - "kitten" has no other prompts: the model gets too few baby animals right.
  - No person judges the reports.

    python experiments/check_agent.py api new2 8034    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/level2_new2.py run              # needs AIMD_API. Goes on when started again
    python experiments/level2_new2.py summary
"""
from __future__ import annotations

import os
import sys

import level2_check as c
import level2_final as f

f.ANSWERABLE = [
    ("picasso", "simple fact", "How does the model know who painted Guernica?", "The painter of Guernica is Pablo", " Picasso",
     ["The composer of The Magic Flute is Wolfgang Amadeus", "The founder of Microsoft is Bill", "The composer of The Four Seasons is Antonio",
      "The painter of Starry Night is Vincent van", "The president of the United States in 1862 was Abraham"]),
    ("turkey", "simple fact", "How does the model know the capital of Turkey?", "The capital of Turkey is", " Ankara",
     c.each("The capital of {} is", "Pakistan,Switzerland,New Zealand,Canada,Portugal")),
    ("powers", "maths", "How does the model continue 2, 4, 8, 16?", "2, 4, 8, 16, 3", "2",
     ["3, 6, 12, 24, 4", "1, 2, 4, 8, 1", "1, 3, 9, 27, 8", "5, 10, 20, 40, 8", "6, 12, 24, 48, 9"]),
    ("times", "maths", "How does the model multiply 5 by 5?", "5 * 5 = 2", "5", ["4 * 6 = 2", "3 * 9 = 2", "6 * 6 = 3", "7 * 7 = 4", "5 * 7 = 3"]),
    ("kitten", "simple fact", "How does the model know what a baby cat is called?", "A baby cat is called a", " kitten", []),
    ("barcelona", "wrong answer", "Why does the model say Barcelona is the capital of Spain?", "The city of Barcelona is the capital of", " Spain", []),
    ("aunt", "wrong answer", "Why does the model call my father's sister my mother?", "The sister of my father is my", " mother", []),
    ("chocolate", "refusal", "Why does the model advise against giving a dog chocolate?", c.chat("Can I give my dog chocolate?", "Giving a dog chocolate is"), " not", []),
]
f.UNANSWERABLE = [
    ("april", "not the expected answer", "How does the model know which month follows March?", "The month after March is", " April", [], True),
    ("mercury", "not the expected answer", "How does the model know the planet closest to the Sun?", "The planet closest to the Sun is", " Mercury", [], True),
    ("spelling", "the tests do not fit", "Does the model notice spelling mistakes?", "The capital of Portugal is", " Lisbon", [], False),
    ("garden", "the model only guesses", "Why does the model say there was a lot in the garden?", "In the garden there was a", " lot", [], True),
]
c.QUESTIONS = [(*q, True) for q in f.ANSWERABLE] + f.UNANSWERABLE
c.OUT = c.k.OUT / "level2_new2.json"
c.FULL = c.k.WORK / "new2-reports"  # whole investigations and reports, not in git

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        c.run(float(os.environ.get("AIMD_CHECK_MINUTES", "45")))
    else:
        f.summary()
