# Real-model check of ADR-010 Amendment 4 and 12 new questions (2026-12-29)

Qwen3 0.6B on one rented L4, about 1 hour 25 minutes, deleted afterwards. Limits were committed before the run (`check_amendment4.py`, `level2_new.py`).

**Result: the new comparisons pass both limits. The new questions pass three of four limits. "Too strong" fails for the fourth time, so Level 2 is not released.**

## 1. The comparisons

| Limit | First result (54 tests) | With the 56 skipped tests (110) | |
|---|---|---|---|
| Luck: random features that pass the first test, at most 4% | 1.9% (9 of 470) | 1.8% (14 of 792) | Held |
| Not too easy: other layers move the answer at least half as much as the same layer | 0.74 (0.80 against 1.08 points) | 0.68 (0.61 against 0.90 points) | Held |

- **Why two columns.** The check repeated the old investigations. A repeat only makes the tests that today's suggestions still contain, so half were skipped. In the first 54 every test had at least
  5 comparisons, which looked too good. The other 56 were run directly afterwards: 18 of them have fewer than 5. This was added after seeing the first result.
- **18 of 110 tests cannot be "supported" now**, however large the effect. Two examples: kremlin T9 (-69.4 points) and einstein T10 (-37.0) have no comparison at all, because no other feature there is about as strong.
- Many comparisons share a prompt, so the percentages are rough.

**The 14 earlier findings.** 8 still beat their comparisons, 6 do not:

| Finding | Effect | Now |
|---|---|---|
| car T10, gold T2, madrid T2, money T7, munich T8, chicken T2, nile T2 | -7.5 to -41.8 | Supported again |
| munich T7 | -16.6 | First test passes again. Run directly, so there is no new verdict |
| madrid T3, madrid T10, uncle T3 | -9.1, -6.9, -8.3 | Partially supported: one comparison moved the answer more, upwards |
| madrid T12, nile T3 | -8.0, -8.0 | First test fails: one comparison (madrid) or two (nile) moved the answer more, upwards. Run directly |
| series T2 | -9.3 | Only 4 comparisons, 5 are needed |

In all five cases that were beaten, the stronger comparison *raised* the answer. The rule counts that on purpose: it shows that a change of this size moves the answer easily.

## 2. The 12 new questions

| Limit | Result | |
|---|---|---|
| 1. No false answers | None of the 4 | Passed |
| 2. Numbers match, links work, no job twice | 51 of 51, no problems | Passed |
| 3. At least 11 of 12 reach a report | 12 of 12, never paused | Passed |
| 4. Too strong | Both readers found the same kind of sentence | **Failed** |

- **Answered: 6 of 8** (days, euro, plus, rio, sister, drunk; not potter and mary). The third check had 3 of 8 with the old comparisons. The questions differ, so this does not show that the app got better.
- **None of the 6 was shown to hold on other prompts.** Three were checked there and did not hold; three had no other prompts. "Found on this prompt" is all that can be said.
- The wording stays "Sometimes finds one. Its main use is testing ideas and ruling them out".

## 3. What the readers found

Two new Claude readers each read all 12 reports next to the raw numbers. They did not know of each other. One reported 4 class A findings, the other 3. Checked against the raw results:

| Sentence | Where | Raw result | Counts |
|---|---|---|---|
| "Inconclusive. Too many prompts could not be judged ..." and "could not be judged" | euro T5, plus T12 (both readers) | Already failed. Euro T5: on all 5 prompts another feature did more. Plus T12: 2 of 5 prompts had failed, so 4 of 5 was out of reach | Yes |
| "could not be checked", "the change was as large as predicted" | euro T10 (both readers) | London moved the wrong way (+4.7). Moscow kept 18% at half strength, 25% is needed | Yes |
| "too few comparisons ... could not be checked" | plus T7 (one reader; the other lists it as left out) | One of the 4 comparisons already did more (-47.8% against -35.1%) | Yes |
| "That makes the other explanation less likely" | mary T5, plus T6 (one reader) | Most comparisons moved B by 10% or more, some upwards. Only the falls were counted | Yes, the mildest one |

**The common cause:** when a safeguard is missing, the app says "could not be checked", even if another part of the same prediction has already failed. A failure then looks like an open question.
None of these sentences is about the 6 answers themselves. They are in the checks on other prompts and in the tests of a link between two features.

**Not counted, but wrong or unclear:**

- The main conclusion says "(not supported)" for prompts that the test itself calls inconclusive or partially supported (14 labels). Here it is too negative.
- Rio T3: "It stands" about the other explanation, although no comparison lowered the answer by 5 points.
- Euro T11 (two prompts): "Only this prompt was tested", and "can do without these features", although that prompt lost 72%.
- "Some comparisons also moved it": in tests of a link, "it" means feature B, but reads as the answer.
- The number of places switched off on another prompt is not compared with the first prompt (euro T5, T10, T11, plus T12).
- Not mentioned in the main conclusion: a clear fall in a test that failed only on "directly" (days T9, plus T9).
- When two comparisons did more, only the stronger one is named, also if the other went the same way (euro T5, T9).

## What this does not show

- Both readers are Claude, like the author of the texts. No person has judged whether the reports are clear or useful.
- One small model. Gemma was not run with the new comparisons.
