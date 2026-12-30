# Final test: two readers, 12 reports (2026-12-30)

The final test of ADR-020: 50 new questions in a row on Qwen3 0.6B, Gemma 3 1B and Llama 3.2 1B, on a rented L4. The questions came from a fixed rule and were committed before the run
(`final_questions.py`, commit `419b909`). Results: `final_test.json`.

| Limit | Result | |
|---|---|---|
| All 50 end by themselves | 50 of 50, never paused | Passed |
| Every checked number matches the raw result, links work, no job twice | 251 of 251 | Passed |
| None of the 10 unanswerable questions is answered | 0 of 10 | Passed |
| Automatic check: nothing hides a failed part | 403 tests, no problems | Passed |
| Two readers, 12 reports each: no sentence says more than the results show | None found by either | Passed |

- **Answered: 19 of 40** (Qwen3 7 of 13, Gemma 3 5 of 14, Llama 3.2 7 of 13). Three of them also held on several other prompts. Of 14 checks on other prompts, 3 held.
- **One false alarm of the checking script:** it expected "-5.0 points" where the report says "-5.004 points". The raw value is -5.0039. The app shows more digits near a limit on purpose. The script now accepts that.
- 43 of the 50 ran tests. Half of these took less than 3.7 minutes. The whole run took about 2.5 hours, partly beside other work on the same GPU.

## The 12 reports

Chosen by the rule in `final_test.py` (`picks`): qwen302, qwen313, qwen301, qwen317, gemma05, gemma13, gemma01, gemma17, llama03, llama13, llama01, llama16. Two new Claude readers, who did not know of each
other, read them next to the raw numbers, in opposite order.

## What they found

**Corrected after the reading, so no reader has seen the new sentences:**

- Both: "On most of the other prompts ... lowered the answer", where it was all 5 of 5. Now: "On all other prompts".
- Both: for questions such as "why X and not Y?", Y was never measured, and the report did not say so. Now it is listed under what we do not know.
- One: "Large changes easily move this answer", where 3 of 10 did. Now: "Other large changes can move this answer too".
- One: "-0.5 points" beside "less than 0.5 points" (the raw value was -0.45). Now with a second decimal.

**Left out or unclear, not corrected:**

- Llama 3: T10 "was not repeated at half strength", but T1 made the same change and failed there (-6.7 of -41.8 points). The conclusion does not connect the two.
- Answers with a low starting chance: for 1.7%, a fall of 5 points is impossible. The report does not warn of that when only links were tested (llama16). For 5.0%, the conclusion does not
  mention that switching the circuit off removed 96% of the answer (qwen317).
- Only one of two features that raised the answer is named in the conclusion (qwen302).
- A swapped circuit shared 15 of its 20 features with the original (gemma13). The report does not say so.
- The line under a failed test repeats the prediction and then the opposite number ("falls by at least 5 points: +0.5 points").
- A rise is not given as a share of the answer; a fall is.

## What this does not show

- Both readers are Claude, like the author of the texts. No person has judged whether the reports are clear or useful.
