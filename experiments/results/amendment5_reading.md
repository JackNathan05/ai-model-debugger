# Trial of ADR-010 Amendment 5 on saved reports (2026-12-29)

34 saved investigations on Qwen3 0.6B (22 repeats, 12 new questions) were judged again as if their tests had been approved under the new rule. No model runs. The saved ones keep their verdicts.

**Result: the automatic check finds nothing hidden, and four new Claude readers found no sentence that says too much. The limit "Too strong" is still open: it is judged on new questions (ADR-013).**

## Verdicts

- 196 finished tests. 4 verdicts change, all expected: euro T5 and plus T12 (inconclusive), euro T10 and money T8 (partially supported) are now "not supported".
- No main conclusion changes its kind ("found", "lead", ...).
- `experiments/nothing_hidden.py` recalculates from the raw results what has failed, without the app's own rules. Problems: 0. It does find the error in results judged by the old rule (`tests/test_verdicts.py`).

## Readers

Four readers, each with other reports, so **every report was read once, not twice**. Each compared all sentences with the raw numbers.

| Reader | Reports | Says too much (A) |
|---|---|---|
| A | euro, days, rio, drunk, gold, chicken | 0 |
| B | plus, mary, met, potter, money, nile | 0 |
| C | 11 others | 0 |
| D | 11 others | 0 |

Corrected after their smaller points (B and C):

- Several prompts: the fall with attention fixed was left out of each row.
- "Compared with the first run": it now says when the app's rules changed in between, and that the test numbers are those of the first run.
- "Every saved choice was repeated" was false when some were not possible. Now: "Every saved choice that was possible here was repeated."

Not corrected (true, but something is unclear or missing):

- A supported test does not say when a feature in *another* test of the same report moved the answer more (car T9, munich T4).
- An outright "not supported" test is not named in the main conclusion, and the circuit can do less than one of its own members without a remark (drunk T1, chicken T1).
- On other prompts the feature is sometimes not at the word that mattered on the first prompt (gold T3, days T10). Only the token numbers show it.
- "The answer itself" in a swap is the other prompt's answer (sydney T2). "What we do not know" leaves out other prompts when nothing was supported.
- An answer at almost 100% can hide a feature that matters; there is no warning for it, only for a low start (potter).
- Two tests with the same change are both listed with the same number (euro T1 and T11).

## What this does not show

- These are the reports whose errors led to the new rule. That they are clean now says little about new ones.
- Writer and readers are both Claude. No person has judged the reports.
