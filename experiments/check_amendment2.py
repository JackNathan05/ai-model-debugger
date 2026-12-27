"""Check of ADR-010 Amendment 2 on a new kind of question. The plan was fixed and committed before anything ran.

Same steps as check_amendment1.py, with other prompts: cities instead of languages. The first 12 prompts, in the order of CITIES, for
which the model gives 12 different answers starting with a capital letter.
Tests. On each of the 12: the swap (now compared with 10 random sets of features from the source prompt) and the first two suggested
tests of one feature (now compared with features outside the graph's top 10). Repeats on other prompts are not part of this check.
What would speak against the rules:
  - swaps, too hard: in half or more of the swaps that raise the answer by 5 points, a random set raises it as much;
  - swaps, too easy: no random set in any swap raises the answer by 1 point or more;
  - one feature: more than 5% of random features pass the first test when compared with 4 others.
Every result is reported, whatever it is. Needs a running API (AIMD_API) with the model on its worker.

    python experiments/check_amendment2.py prompts | run | summary
"""
from __future__ import annotations

import sys
from pathlib import Path

import check_amendment1 as a

LOAD = {"model_id": "qwen3-0.6b", "transcoder_set_id": "qwen3-0.6b-plt-lowl0", "dtype": "float32", "lazy_encoder": True, "lazy_decoder": True}
a.COUNTRIES = ("Paris Berlin Madrid Rome Moscow Tokyo Beijing Warsaw Istanbul Athens Stockholm Seoul Lisbon Bangkok Budapest Helsinki "
               "Copenhagen Hanoi Oslo Jerusalem Tehran Kiev Bucharest Amsterdam").split()
a.WORDINGS = ("The city of {} is in the country of", "The city of {} is located in", "{} is a city in")
a.TITLE, a.MAX_ACROSS = "Amendment 2 check", 0
a.OUT = Path(__file__).parent / "results" / "amendment2_check.json"
saved = a.mine
a.mine = lambda title: [{"load": LOAD}] if title == "Validation 2.4" else saved(title)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"prompts": a.prompts, "run": a.run, "summary": a.summary}[sys.argv[1]]()
