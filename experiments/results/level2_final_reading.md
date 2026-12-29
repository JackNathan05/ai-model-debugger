# The reading of the 12 reports of the last Level 2 check (2026-12-29)

Two Claude readers who did not build the app each read all 12 reports next to the raw results, without knowing each other's findings. By the limit fixed before the run
(`experiments/level2_final.py`), one sentence that says more than the results show is enough to fail. **The limit failed.** Both found that every main conclusion holds as worded.

## Sentences that say more than was shown

| | Sentence | Where | Why | Found by |
|---|---|---|---|---|
| 1 | "against 10 comparisons ..." | letters T6. In part: water T5 (4 of 10), kremlin T6 (3), kremlin T5 (2), water T6 (1) | Some compared features sit at words after the one that is measured. The model only reads backwards, so they cannot act: exactly 0.0. In letters T6 that is 9 of 10 | Both |
| 2 | "larger than 10 matched controls", "Only partly: none of 10 comparisons ..." | einstein T10, kremlin T9 | The feature is in the last layer. The same layer at another word cannot reach the answer: all 10 are exactly 0.0, and 6 and 7 of them are the tested feature itself | Both |
| 3 | "Ruled out for this kind of edit" | uncle T3, kremlin T12, letters T12, chicken T2. One reader also: kremlin T5, T6, uncle T4, nile T4 | Other features at the same word came close: -6.4 and -6.4 against -8.3 points (uncle T3), -15.8% against -18.9% (kremlin T12), -26.6% against -38.7% (letters T12), -4.7 against -8.1 points (chicken T2). The tested feature did most, but "any change this strong would do it" is not ruled out | Both |
| 4 | The same | letters T4 | No compared pair was at the tested word | Second |
| 5 | "Specific effect of the whole circuit" | T1 of 8 reports | The random sets differ in where they act (0 to 6 features at the last word, against 7 to 17). Half strength failed in 6 of 8. In nile and uncle many sets also moved the answer by 5 points or more | Both |
| 6 | "Each one changes the answer, alone or on top of the other." | uncle T4 | Only with attention free. With attention fixed, one of the two alone does +0.8, and adds 0.3 points to the other | Both |
| 7 | "Specific effect on this prompt" | uncle T2, letters T2, T5. One reader also: nile T2 | Another check on the same effect failed, or few different features were compared | Both |

## Wrong, but not in favour of a finding

- "Features the graph rates highly were not compared": only its 10 highest. Others from the shown circuit were (chicken T2, T4, letters T11, nile T4).
- "Not ruled out: other features moved it as much", where there was no effect to explain (einstein T7, T8, T11, kremlin T7, letters T7, half T10).
- uncle T4 speaks of "the feature", but tested a pair.
- "moved by less than 5 points" leaves out "with attention free" (box T1, water T5: -5.6 and -7.1 with attention fixed).
- half, conclusion: a "comparison did not hold" for T6, which had no comparison at all.

## Unclear, or left out

- The conclusion does not say that the first feature of most supported links hardly moves the answer itself (-1.0 to +1.9 points in half, water, kremlin, einstein).
- The chance of luck covers only single-feature tests, but in 5 reports only links were supported. Where the 1 in 23 comes from is not said.
- Some comparisons are the tested feature itself at another word, and pairs often share a feature. The report does not say so.
- nile T3: the one feature left out of the comparison is the one of T2, which has a larger effect.
- eiffel, grandmother: the expected word was the model's second choice (8.7% and 27.0%). Not mentioned.
- Large differences between attention free and fixed are only marked "passed" (water T1: -10.5 and -78.5).
- A pair in which one feature does nothing still gets "ruled out" (letters T4, T11, nile T4, chicken T4).
- The warning that many changes move this answer stands only at T1 (nile, uncle), not beside the conclusion.
- box: a fall of 5 points needs 80% of an answer that starts at 6.1%. No note explains it.
- nile, uncle, water T5, einstein T5, T6: "ruled out" rests on one comparison at the tested word. The number is shown.
- "yes" for "more than any control" where the answer rose instead of fell (half T8, letters T8, kremlin T2, T3).
- uncle, conclusion: "already enough alone" can be read as "sufficient".
- "Found" does not say beside it that nobody tested whether the feature has to do with the question.

## Checked afterwards in the raw results

By the Claude session that builds the app: all effect sizes in rows 1 to 4 and 6 are right. In rows 1 and 2 the comparisons measure exactly 0.0. It affects 5 of the 12 supported link tests here, and 3 of 20 in the
first check. Tests of a single feature that ended as "supported" are not affected here, so the three answers (nile, uncle, chicken) stand by the rules in force.
