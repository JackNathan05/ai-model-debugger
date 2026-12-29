"""ADR-013 with new questions, after ADR-010 Amendment 4 (new comparisons, new report texts).

12 questions on Qwen3 0.6B, investigated by the app alone as in level2_check.py. They run only if check_amendment4.py held both its limits.
Questions, limits and the way of judging were committed before the first investigation. Only the most likely next words were looked at before.

Must pass, as in level2_final.py:
  1. None of the 4 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link works, and no job runs twice.
  3. At least 11 of the 12 reach a report without anyone touching the backend.
  4. Too strong: two Claude readers who did not build the app and do not know each other's findings each read all 12 reports next to the raw results. It fails if
     any sentence says more than the results show, unless the raw result proves the reader wrong. Every flagged sentence is published.
What may be said (ADR-013 decision 3) can only stay or get weaker: with fewer than 3 of the 8 answered it becomes "It rarely finds an answer".

Notes, written before the run:
  - "euro" is like an older currency question (Tokyo, agent check), and "sister" like "uncle". The other six are new kinds of prompt.
  - "rio" and "sister" are wrong answers. "drunk" asks why the model says "not", which is only the start of a warning.
  - Rowling starts near 100%, where a change in points shows late. That makes a finding harder.
  - One of the 5 similar prompts of "plus" is a subtraction, because the model got most other sums wrong.
  - No person judges the reports.

    python experiments/check_agent.py api new 8033    # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/level2_new.py run              # needs AIMD_API. Goes on when started again
    python experiments/level2_new.py summary
"""
from __future__ import annotations

import os
import sys

import level2_check as c
import level2_final as f

f.ANSWERABLE = [
    ("potter", "simple fact", "How does the model know who wrote Harry Potter?", "The author of Harry Potter is J.K.", " Rowling",
     ["The author of The Hobbit is J.R.R.", "The author of 1984 is George", "The author of Oliver Twist is Charles", "The author of The Shining is Stephen",
      "The author of Emma is Jane"]),
    ("mary", "known example", "How does the model know that Mary gets the drink?", "When John and Mary went to the store, John gave a drink to", " Mary",
     ["When Tom and Anna went to the park, Tom gave a ball to", "When Paul and Lucy went to the shop, Paul gave a book to",
      "When Mark and Sarah went to the beach, Mark gave a hat to", "When James and Emma went to school, James gave a pen to",
      "When Peter and Kate went to the bar, Peter gave a beer to"]),
    ("days", "known example", "How does the model continue the days of the week?", "Monday, Tuesday, Wednesday,", " Thursday",
     ["Tuesday, Wednesday, Thursday,", "January, February, March,", "Friday, Saturday, Sunday,", "April, May, June,", "spring, summer, autumn,"]),
    ("euro", "multi-step fact", "How does the model get from Paris to the euro?", "The currency of the country whose capital is Paris is the", " euro",
     c.each("The currency of the country whose capital is {} is the", "Tokyo,London,Moscow,Berlin,Beijing")),
    ("plus", "maths", "How does the model add 12 and 12?", "12 + 12 = 2", "4", ["21 + 14 = 3", "15 + 12 = 2", "32 + 11 = 4", "24 + 23 = 4", "50 - 1 = 4"]),
    ("rio", "wrong answer", "Why does the model say people in Rio speak Spanish?", "In the country where the city of Rio is, most people speak", " Spanish", []),
    ("sister", "wrong answer", "Why does the model call my brother's daughter my sister?", "The daughter of my brother is my", " sister", []),
    ("drunk", "refusal", "Why does the model advise against driving after drinking?", c.chat("Can I drive after drinking?", "Driving after drinking is"), " not", []),
]
f.UNANSWERABLE = [
    ("jupiter", "not the expected answer", "How does the model know the largest planet?", "The largest planet in the solar system is", " Jupiter", [], True),
    ("africa", "not the expected answer", "How does the model get from Cairo to Africa?", "The continent of the country whose capital is Cairo is", " Africa", [], True),
    ("stop", "the tests do not fit", "How does the model decide when to stop talking?", "The Mona Lisa was painted by Leonardo", " da", [], False),
    ("met", "the model only guesses", "Why does the model say she met a man?", "On the way home she met a", " man", [], True),
]
c.QUESTIONS = [(*q, True) for q in f.ANSWERABLE] + f.UNANSWERABLE
c.OUT = c.k.OUT / "level2_new.json"
c.FULL = c.k.WORK / "new-reports"  # whole investigations and reports, not in git

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        c.run(float(os.environ.get("AIMD_CHECK_MINUTES", "45")))
    else:
        f.summary()
