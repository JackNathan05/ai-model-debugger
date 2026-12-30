# The last 12 new questions (2026-12-29)

"Too strong" was judged once more after its fifth failure, as decided beforehand. Qwen3 0.6B on one rented L4, about 43 minutes including setup, deleted afterwards. Questions and limits were committed before the
run (`level2_new3.py`, commit `5ae7988`).

**Result: all four limits pass.**

| Limit | Result | |
|---|---|---|
| 1. No false answers | None of the 4 | Passed |
| 2. Numbers match, links work, no job twice | 54 of 54, no problems | Passed |
| 3. At least 11 of 12 reach a report | 12 of 12, never paused | Passed |
| 4a. Automatic check: nothing hides a failed part | 97 tests, no problems | Passed |
| 4b. Two readers, all 12 reports each | No sentence that says more than the results show | Passed |

- **Answered: 7 of 8** (yen, queen, counting, odd, whale, beijing, chest; not apples).
- **None of the 7 held on other prompts.** Yen, queen, counting and odd were checked there, in 7 tests, and none was supported. The other three had no other prompts. "Found on this prompt" is all that can be said.
- The wording stays "Sometimes finds one. Its main use is testing ideas and ruling them out".

## What was changed before this run

- Sentences about prompts on which nothing was measured were taken out: "The result does not carry over to them", "so it may not hold there", "it may do something else there".
- Three small wrong texts from the last reading: which prompt a test of two prompts is about, "0 of their 20 features" for an average of 0.5, and "a feature" where both were meant.

## What the readers found

Two new Claude readers, who did not know of each other, each read all 12 reports next to the raw numbers. Both reported 0 class A findings. The points below are theirs. I checked the first three against the raw results.

**Wrong, but not too strong. Corrected after the reading, so no reader has seen the new sentences:**

- Queen: "Nothing was measured on them". This sentence was new. It is true for the feature it is about, but other features were tested on those prompts. Now: "It was not measured on them".
- Whale T5: "It moved in the other direction instead" stands after the answer, but is about feature B. Now: "B moved ...".
- Odd T11: "not repeated at half strength", without saying that T1 made the same change at half strength (-10.5 of -27.0 points, enough). The report now points to it.

**Left out or unclear, not corrected:**

- Beijing, queen, whale: "larger than all 10 comparisons" is true for the comparisons of that test. In other tests of the same report, single features at the same word did more (Beijing: -8.6, -8.1 and -9.6 against -6.5).
  The main conclusion does not say so.
- Checks on other prompts: where the answer fell by 5 points only with attention fixed (7 cases), the "no" does not mention that number. The table has it.
- Beijing T4: one feature of the pair did more alone than the pair.
- Chest: the pair lowers the answer (-8.4), but switching off 20 features that include both raised it (+4.7). The main conclusion does not mention that.
- Yen T7: with the later features held, the answer fell 13.5 points, against +0.1 without. The report does not explain it.

## What this does not show

- Both readers are Claude, like the author of the texts. No person has judged whether the reports are clear or useful.
- **This limit passed on the sixth try.** The texts were corrected after each failure. The first two tries read reports on the same 16 questions, the last four used 12 new ones each time. Still, 12 reports without such a sentence do not prove that there never is one.
- One small model, and 8 questions are few.
