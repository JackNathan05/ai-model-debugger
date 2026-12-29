# ADR-010 Amendment 4: reading the rebuilt reports (2026-12-29)

**Result: passed in the fourth round.** Two new Claude readers per half found no sentence that says more than the results show.

## How

- The 30 saved Qwen reports (18 from the first check, 12 from the third) were made again with the new texts. No model ran and nothing was rented.
- No verdict changed: finished tests keep the rules they were approved under.
- Four new readers per round, each half read by two. They got the reports, the raw numbers and a task text, not the history of the project or the earlier rounds.
- Classes: **A** = false, or says more than the results show. **B** = wrong or misleading, but not in favour of a finding. **C** = unclear or left out. Only A fails the round.
- 22 reports have finished tests, 8 have none. For those 8 there were no raw numbers to compare with.

## Rounds

| Round | Result | Main A findings, all corrected |
|---|---|---|
| 1 | Failed | Pairs counted as "at the tested word" wrongly; "together are needed" though one of the two raises the answer; "robust" with thin comparisons; comparisons that did nothing counted as beaten |
| 2 | Failed | The main conclusion named only one failed check and left out that half strength failed too (10 reports); comparisons that moved almost nothing counted as useful; "needed" on other prompts without sizes |
| 3 | Failed, one borderline sentence | Munich T9: "with every check held", although fewer than 4 different features were compared on 2 of the prompts |
| 4 | **Passed** | None, by any of the four readers |

The readers recalculated most numbers. They found some wrong counts and labels, which were corrected, but no wrong effect size.

## What this does not show

- The texts were corrected on these same 30 reports. Whether they also hold on new questions is not known. That needs the real-model check.
- The readers are Claude, like the author of the texts. No person has judged whether the reports are clear or useful.
- The 30 reports hold old tests with the old, weak comparisons. The new comparisons have only run on small test models, not on Qwen.
- Some statements could not be checked from the raw files: shares "not explained", "fires on over 1% of all text", which features were left out, "about 1 in 23".

## Left as it is (class B and C in round 4)

Not changed, because every change of the texts would need another reading:

- "The rest of the output hardly changed" (level 0) also stands where the answer moved by 2 to 5 points. "Stayed below the cut-off" would be right.
- "Goes against the graph" is said when only the run with attention free does.
- "T8 ran the same change ...: not supported" (carry) can be read as if the fall was not confirmed. Only "directly" failed.
- The main conclusion does not say when all comparisons on a prompt used one single feature (Munich, Osaka), or that they were 2 of the 4 at the tested word instead of 2 of 10 (uncle).
- Checks on other prompts give token numbers, not words, and do not say how active the feature was there.
- A partially supported pair does not say in the main conclusion that one of the two did the work alone.
- The line under a test title prints the prediction next to the measured number, which reads oddly when it failed.
- No warning for answers that start near 100%, where a change shows late.
