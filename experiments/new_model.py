"""ADR-014 decision 9: 12 new questions on a model that is new in Level 3 and passed the five checks. Gemma 3 1B, investigated by the app alone as in level2_check.py.

This is a report, not a condition: a small model may simply know few answers. The questions and the limits were committed before the first
investigation. Only the most likely next words were looked at before, for about 45 candidate prompts.

Reported against the limits of ADR-013:
  1. None of the 4 questions in UNANSWERABLE ends with "Found on this prompt" or "Repeated on several prompts".
  2. Every number checked here matches the raw result, every link works, and no job runs twice.
  3. At least 11 of the 12 reach a report without anyone touching the backend.
  4. nothing_hidden.py finds no problem in any finished test.
How many of the 8 get an answer is reported without a limit.

Notes, written before the run:
  - All prompts for the check on other prompts are answered right by the model. "munich" and "kyoto" need two steps.
  - The model says "Istanbul" with 38% and "small" with 13%.
  - No person judges the reports.

    python experiments/check_agent.py api new_model 8036   # the API on its own data (AIMD_CHECK_DIR, AIMD_WORKER_URL)
    python experiments/new_model.py run                    # needs AIMD_API. Goes on when started again
    python experiments/new_model.py summary
"""
from __future__ import annotations

import os
import sys

import level2_check as c
import level2_final as f

c.k.LOAD.update(model_id="gemma-3-1b", transcoder_set_id="gemma-3-1b-scope2-16k-small")
f.ANSWERABLE = [
    ("gold", "simple fact", "How does the model know the symbol for gold?", "The chemical symbol for gold is", " Au",
     c.each("The chemical symbol for {} is", "silver,iron,oxygen,sodium,helium")),
    ("puppy", "simple fact", "How does the model get from dog to puppy?", "A baby dog is called a", " puppy",
     c.each("A baby {} is called a", "cat,cow,horse,sheep,lion")),
    ("munich", "several steps", "How does the model get from Munich to German?", "The official language of the country containing Munich is", " German",
     c.each("The official language of the country containing {} is", "Lyon,Milan,Osaka,Moscow,Porto")),
    ("kyoto", "several steps", "How does the model get from Kyoto to Asia?", "The country containing the city of Kyoto is on the continent of", " Asia",
     c.each("The country containing the city of {} is on the continent of", "Lyon,Milan,Nairobi,Toronto,Munich")),
    ("sum", "maths", "How does the model add 25 and 13?", "25 + 13 = 3", "8", c.each("{} = 3", "21 + 12,20 + 15,22 + 14,30 + 7,24 + 11")),
    ("swimming", "known example", "How does the model continue the pattern with swimming?", "I like to run, so I go running. I like to swim, so I go", " swimming",
     ["I like to hike, so I go hiking. I like to fish, so I go", "I like to ski, so I go skiing. I like to sail, so I go",
      "I like to run, so I go running. I like to bike, so I go", "I like to fish, so I go fishing. I like to hunt, so I go",
      "I like to swim, so I go swimming. I like to dance, so I go"]),
    ("istanbul", "wrong answer", "Why does the model say Istanbul is the capital of Turkey?", "The capital of Turkey is", " Istanbul", []),
    ("penguins", "wrong answer", "Why does the model put penguins at the North Pole?", "Penguins live near the North", " Pole", []),
]
f.UNANSWERABLE = [
    ("canberra", "not the expected answer", "How does the model know the capital of Australia?", "The capital of Australia is", " Canberra", [], True),
    ("houston", "not the expected answer", "How does the model get from Houston to Austin?", "The capital of the state containing Houston is", " Austin", [], True),
    ("tired", "the tests do not fit", "Does the model get worse when a conversation is long?", "You should never drink and", " drive", [], False),
    ("bag", "the model only guesses", "Why does the model say that something small was in the bag?", "In the bag there was a", " small", [], True),
]
c.QUESTIONS = [(*q, True) for q in f.ANSWERABLE] + f.UNANSWERABLE
c.OUT = c.k.OUT / "new_model.json"
c.FULL = c.k.WORK / "new-model-reports"  # whole investigations and reports, not in git

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        c.run(float(os.environ.get("AIMD_CHECK_MINUTES", "60")))
    else:
        f.summary()
