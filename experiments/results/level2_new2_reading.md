# 12 new questions after ADR-010 Amendment 5 (2026-12-29)

Qwen3 0.6B on one rented L4, about 35 minutes including setup, deleted afterwards. Questions and limits were committed before the run (`level2_new2.py`, commit `c37b24b`).

**Result: three of four limits pass. "Too strong" fails for the fifth time, on one sentence in one report. Level 2 is not released.**

| Limit | Result | |
|---|---|---|
| 1. No false answers | None of the 4 | Passed |
| 2. Numbers match, links work, no job twice | 49 of 49, no problems | Passed |
| 3. At least 11 of 12 reach a report | 12 of 12, never paused | Passed |
| 4a. Automatic check: nothing hides a failed part | 75 tests, no problems | Passed |
| 4b. Two readers, all 12 reports each | One sentence claims something that was not measured | **Failed** |

- **Answered: 6 of 8** (turkey, times, kitten, barcelona, aunt, chocolate; not picasso and powers).
- **Turkey was repeated on other prompts.** In the two earlier sets of 12 new questions none was; in the first 16 questions munich and money were, under older, looser rules. Here, switching L19:77691 off lowered the right capital as predicted on 4 of 5 other prompts.
- The wording stays "Sometimes finds one. Its main use is testing ideas and ruling them out".

## The sentence that failed

In "What we do not know" of the report "times":

> Whether any result holds on other prompts: it was not tested. None of these prompts has this feature in its graph, so there is nothing to switch off. **The result does not carry over to them.**

- The feature is indeed in none of the 5 other saved graphs (checked for L24:68076 and L19:12801). But nothing was switched off there, so nobody measured that the result does not hold.
- Both readers reported it. One put it in class A, the other in class B ("states an untested thing as a fact"). The limit says that one sentence is enough unless the raw result proves the reader wrong. It does not, so the limit fails.
- **Where it comes from:** an error message of the app (`plan_routes.py`), copied into the report. It appears when a supported feature is missing from the graphs of all other prompts. None of the older saved
  reports contains it, so the earlier readings could not find it.
- It is too negative and does not touch any of the 6 answers. The kind of error Amendment 5 corrected did not come back.

## Other points of the readers (not counted)

Wrong or misleading:

- Times T9 (two prompts): "The prediction did not come true on this prompt". It came true here; the part about the other prompt failed. "Not tested on other prompts" also leaves this test out.
- Powers T1: "on average, 0 of their 20 features are at the same word". The average is 0.5, so "fewer than 1".
- Kitten: "a feature that was already supported by itself, together with another one". Both were already supported.

Left out or unclear:

- Turkey: Lisbon is marked "no" at -10.3 points. The reason (half strength keeps only 18%) is given in T12, not in the main conclusion. Only 3 comparisons ran there.
- Chocolate T7, the only finding about that answer, beat its closest comparison by 0.01 point (-8.21 against +8.20). The main conclusion does not say so.
- Times T9: the same change failed at half strength in T1. T9 only says "not repeated".
- Main conclusions sometimes give only one attention mode although the two fall on different sides of 5 points (times T6, turkey T6).
- Powers and picasso: some features used as comparisons lowered the answer more than every tested single feature. The report does not name them as leads.
- "100% of it" where 0.1 to 0.4% is left.
- "Not supported" often names only one of two failed parts below the table. The table shows both.

## What this does not show

- Both readers are Claude, like the author of the texts. No person has judged whether the reports are clear or useful.
- One small model, and 8 questions are few.
- The most likely next words of the prompts were looked at before the questions were chosen.
