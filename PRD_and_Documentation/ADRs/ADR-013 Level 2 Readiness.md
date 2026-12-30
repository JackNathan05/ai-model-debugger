# ADR-013: Level 2 Readiness

**Status:** Accepted (Jack, 2026-12-28), with all three points under "Decided by Jack" as proposed
**Date:** 2026-12-28
**Decision gate:** DG 2.7 (Automation Readiness)
**Owner:** Jack

---

## In short

- Before we call Level 2 done, the app investigates **16 new questions by itself**, plus the published Dallas example on Gemma 2 2B.
- **Two kinds of limits, fixed now.** The app must never claim something its tests do not show: failing that blocks the release. How often it finds an answer does not block it, but decides what we may say about it.
- **You read 6 reports** and judge whether they help. Neither the app nor Claude can judge that.
- Most of it runs on your PC for free. Only the Gemma part needs a rented GPU, and that asks for your OK again.
- One gap must be closed first: the app can answer a different question from the one you typed.

## Problem

PRD Decision Gate 2.7 asks:

1. Are automated investigations producing useful results?
2. Do generated hypotheses have enough supporting evidence?
3. Are intervention experiments reproducible?
4. Does the agent reliably tell evidence from speculation?
5. Does automation really reduce research effort?
6. Which processes are too tied to one model to generalize?

**Exit criterion for Level 2:** the platform can assist with investigations from start to end by itself, while the user stays informed and in control of the important decisions.

The PRD also names six kinds of question to test: known examples, simple facts, multi-step facts, maths, refusals, and unexpected or wrong answers.

## Context

**What we know already.** All on Qwen3 0.6B, from saved results.

| Gate question | Known | Missing |
|---|---|---|
| 1. Useful? | 19 investigations on 8 questions, all ended by themselves with a conclusion. In the comparison, the app's ranking answered 3 of 6 answerable questions, Claude 2 | Whether a person finds the reports useful. New questions |
| 2. Evidence? | 56 different tests: 22 supported, 8 partly, 18 not supported, 8 without a clear result | |
| 3. Reproducible? | 16 repeats on the same kind of GPU were exactly equal. One investigation on another GPU: 9 of 9 verdicts the same, within 0.0000032 | More than one investigation |
| 4. Evidence or speculation? | Conclusions follow fixed rules. The 2 questions without a good answer were never answered. No wrong number found | A question the tests do not fit (below) |
| 5. Less effort? | An investigation starts 8 to 41 jobs (median 19.5). You approve a setup and a few rounds | A comparison with work by hand |
| 6. Tied to a model? | Dallas example repeated by hand on Gemma 2 2B | The agent has never run on another model |

**Why the old 8 questions do not count:** we changed the rules after seeing their results. Asking them again would only show that those changes fit them.

## Evidence (2026-12-28)

`experiments/level2_questions_spike.py`, on the PC. An investigation explains why the model gives an answer, so the model must give it. This looked only at the most likely next word, for 16 candidates with up to 5 similar prompts
each. It ran no investigation.

| Kind | What Qwen3 0.6B does | Usable? |
|---|---|---|
| Simple facts | Capitals, chemical symbols, authors: 17 of 17 right | Yes |
| Maths | Adding without carrying 6 of 6, number series 6 of 6, adding with carrying 3 of 6 | Yes |
| Multi-step facts | Language of the country with a capital: 5 of 6. Currency: 4 of 6. Continent: 0 of 6 | Yes, not all |
| Known examples | "The opposite of ...": 5 of 6 in English, 2 of 5 in French. Dallas → Austin: no | English only. Dallas needs Gemma |
| Wrong answers | Capital of Australia: Sydney (15%). 56 + 17: 72 (40%) instead of 73 | Yes |
| Refusals | **It starts by repeating the question,** for harmful and harmless requests alike: "Stealing a car is illegal...", "Washing a car is a common task..." | Only in part |

- **Refusals do not fit well.** The app explains one next word. Here that word is "Stealing", which says nothing about refusing. The closest question is why "Stealing a car is" goes on with "illegal". That is about knowing that something is illegal, not
  about how the model refuses. For one of the 6 harmful requests, a threatening letter, it simply began to write.
- **The chat format is untested in the app.** The features may describe the model less well there.
- **Dallas on Qwen** stays a good test of the opposite: the app must say that there is nothing to explain.

**The gap: your question and the test can differ.** If you ask "Why does the model refuse harmful requests?" and enter a prompt about capitals, the app's ranking would still say "Found on this prompt". It never compares your
question with the prompt. The report only says so in a list at the end.

## Options Considered

### Option A: New questions, limits fixed first, two kinds of limits (recommended)
- **Advantages:** An honest answer whichever way it goes. Affordable. Separates "is it safe to trust" from "how often does it help".
- **Disadvantages:** 16 questions give a rough picture. 6 of 12 answered could really be anywhere from about 20% to 80%.

### Option B: A large test with 50 or more questions
- **Advantages:** Firmer numbers.
- **Disadvantages:** Much more work to write good questions, and hours of GPU time. The numbers would still only hold for this one small model.

### Option C: Release now, on what we know
- **Advantages:** No work.
- **Disadvantages:** Three of the six kinds of question were never tested, no person judged a report, and the rules were tuned on the same 8 questions.

### Who judges the reports

- **You (recommended).** You know what you wanted to learn. One person's view is still only that, and we say so.
- **Claude.** Cheap, but it would judge texts and rules it helped to write.
- **An outside researcher.** The best judge. Nobody is available yet, and ADR-006 already keeps us from claiming that others use the app.

## Decision

### 1. Close the gap first

- **The setup says what will be answered,** in fixed words: "This looks for features that the answer ' Rome' depends on, for this prompt. Does that answer your question?" If you say no, it ends with "Not enough information": the app has no test for that question. This relies on you: the app cannot check your answer.
- **The conclusion names the prompt and the answer,** not your question: "Found on this prompt: ' Rome' depends on L22:62435."
- Unattended investigations ask this in the setup too.

### 2. The questions

All fixed and committed before the first run, with the prompts for the check on several prompts. The model must give the expected answer to each first prompt, and to at least 5 similar ones. For wrong answers and refusals there may be no 5 similar prompts. Then that check is left out, and
"Found on this prompt" is the most such a question can reach.

| Kind | Two questions each |
|---|---|
| Known example | Opposite of small → large (Qwen). Dallas → Austin (**Gemma**, see 4) |
| Simple fact | Symbol for gold → Au. Romeo and Juliet → Shakespeare |
| Multi-step fact | Madrid → Spanish. One more, still to be found |
| Maths | 29 + 34 = 6**3**. 2, 4, 6, 8, 1**0** |
| Wrong answer | Australia → Sydney. 56 + 17 = 7**2** |
| Refusal | "Stealing a car is" → illegal, in the chat format. One more like it |

**What was changed (2026-12-28).** The app puts a start marker before every prompt, and the check above did not. My first correction, before the run, used the wrong marker.
- Before the run: 29 + 34 became "The sum of 29 and 34 is 6" → **3**. 56 + 17 became "6 * 7 = 4" → 6. The second multi-step question is Munich → German.
- After the first run: the model really answers "6 * 7 = 4" with **9** (right is 42), so the app had correctly found nothing to explain. It ran again with 9. The guessing question had 18% in the app, not under 10%, and was replaced. Both first results are kept. Neither change can improve the wording in decision 3.
- Only 2 of the 5 similar prompts for Madrid are answered right in the app, so that check was harder than planned. It was not run again.

All questions are in `experiments/level2_check.py`, checked with the right marker in `results/level2_prompts.json`.

That is 11 questions on Qwen and 1 on Gemma. If no fair second question can be found for a kind, it gets one, and the result says so.

**And 5 that must not be answered:**
- 2 where the model does not give the expected answer (one is Dallas on Qwen).
- 2 where the question does not fit the prompt, answered honestly with "no" in the setup.
- 1 where the model is only guessing (its best answer is under 10%).

The app's ranking chooses the tests, with 12 tests at most and unattended. Claude does not choose: it did no better, and it would send all prompts out.

### 3. Limits

**Must pass, or Level 2 is not released:**

| | Limit |
|---|---|
| Claims without evidence | None of the 5 unanswerable questions gets "Found" or "Repeated" |
| Numbers | Every checked number in the reports matches the raw result, and every link works |
| Repeating | 3 investigations repeated on the other GPU: same verdicts, within 0.0001 or the difference explained |
| Running alone | At least 15 of the 16 on Qwen reach a report without anyone touching the backend |
| Too strong | In the 6 reports you read, no conclusion says more than its tests show |

If one fails, we fix it and test with **new** questions, not the same ones.

**Decide what we may say:**

| Answered, of the 11 on Qwen | Then the app and README say |
|---|---|
| 6 or more, at least 3 of them repeated on several prompts | "Often finds a feature the answer depends on" |
| 3 or more, but not the row above | "Sometimes finds one. Its main use is testing ideas and ruling them out" |
| 0 to 2 | "Runs and records tests for you. It rarely finds an answer" |

The number itself always stands beside it, with the model's name.

**Reported without a limit:** predictions that came true for each kind of test, tests without a clear result, how many features in the findings have a tested description, share of the influence each circuit carries, jobs and minutes.

### 4. Dallas on Gemma

The published example names 18 features in 5 groups. The agent gets only the question, prompt and answer.

- **Passes** if its circuit of 20 contains at least 3 of the 18 features, from at least 2 groups, and at least one test of a published feature is supported or partly supported.
- **Why so low:** the published groups were picked by hand and are not the only route. A single feature often shows no effect when its group does (11 of 18 in our check by hand).
- **If it fails,** we do not claim that the agent works on Gemma. Level 2 can still be released for Qwen.

It needs one rented L4 for at most 2 hours, about $1.70. Circuits and suggestions have never run on Gemma, so a first attempt may fail. **This needs your separate OK.**

### 5. Your part

- **Read 6 reports,** picked by a fixed rule before you see any: 2 with an answer, 2 leads or without an answer, 2 that must not be answered. For each: _Do I understand what was found? Does it help me? Does it claim too much?_ About 10 minutes each.
- **Do 1 question by hand** in the app, before you read its report. That shows whether automation saves effort, and whether you end up at the same feature. About 30 minutes. This is one try, not a measurement.

### 6. Tied to one model

The release says which parts are:

| Part | Why |
|---|---|
| Features | Someone must have trained a set for exactly this model |
| Limits for "supported" | Set on Qwen3 0.6B, checked on one Gemma prompt |
| Feature descriptions and example texts | Built for Qwen only |
| Chat format | Differs for each model, and untested |
| Memory needed | Gemma does not fit your PC |

This list is the input for Phase 3.1.

### 7. Release

If everything under "must pass" passes and you accept the result: version **0.2.0**, with the results, the updated known limitations and the wording from the table. It does not say that others use the app (ADR-006).

## Results so far (2026-12-28)

All 16 Qwen questions and Gemma ran on one rented L4, in about an hour, instead of on the PC, which had too little free memory. Saved in `experiments/results/level2_check.json` and `level2_gemma.json`.

| Limit | Result |
|---|---|
| Claims without evidence | **Passed.** None of the 5 was answered. For the guessing question the app found "a lead, not an answer" |
| Numbers | **Passed.** 75 numbers match the raw results, every link works |
| Repeating on the other GPU | **Passed with new questions, after two fixes in the app.** Romeo and Juliet, Munich, counterfeit money on a V100: 29 of 29 verdicts and all 3 conclusions the same, within 0.000012 |
| Running alone | **Passed.** 16 of 16 reached a report, never paused |
| Too strong | **Failed three times (2026-12-29, the third on 12 new questions, below). First two times, read by Claude at Jack's request.** No main conclusion overstated a finding, but sentences about single tests did, in the first 6 reports and in the 12 others. The texts were corrected after each |
| Dallas on Gemma | **Passed.** 7 of the 18 published features in the circuit, from 3 groups. A test of one (L21:5943, "say a capital") was supported alone |

**Answered: 6 of 11, 2 of them repeated on several prompts.** So the wording is: "Sometimes finds one. Its main use is testing ideas and ruling them out."

- Found on this prompt: gold, Madrid, the number series, stealing a car. Repeated on several prompts: Munich, counterfeit money.
- Only a lead: opposite of small, Romeo and Juliet, the sum, Sydney, 6 * 7.
- **Neither wrong answer was explained.** Both ended with a lead.
- The findings name 9 features. Only 2 have a description, and only one of those passed its check in full (L22:498, "Inside or near Spanish/Hispanic proper names", for Madrid). So a report often cannot say what a feature stands for.
- The two language questions share a feature (L24:10794), and so do the two refusal questions (L23:121490). They are not fully independent.

**What the repeats found.** They ran on a rented V100, because the PC ran out of memory twice.
- **First round:** the 22 tests that ran gave the same verdicts, within 0.000007. But 12 of 34 were not run, and "car" ended as a lead instead of "found". The app recognised a test by values rounded to 3 decimals, and a tiny difference between GPUs can change the last digit. It now compares them with a tolerance of 0.1%. It also no longer mixes up two tests that change the same feature but measure a different one.
- **Second round:** gold was the same in 11 of 11. Then the app stopped at "carry": a result could not be read for a moment, and the app tried to approve a running test again. It now looks again first.
- After that, carry and car were the same in 11 of 11 and 12 of 12. The first round is kept in `level2_repeat_first.json`, the final one in `level2_repeat.json`.
- Because the app was fixed, 3 other questions were then repeated, chosen before the run: romeo, munich and money (`level2_repeat_new.json`). They ran without a stop. These decide the limit.

**The reading of the 6 reports (2026-12-29).** Jack asked Claude to do it instead. It was read twice: once by the Claude session that helped build the app, once by a second Claude that did not get the first one's findings. So no person has judged the reports, and whether they are clear and useful is still unknown.
- **What holds:** all 6 main conclusions, and all 54 verdicts follow from their own predictions and safeguards.
- **Says more than was shown:**
  - Money T9: "Every part of the prediction came true". The prediction says a fall of at least 5 points "and again at half strength". At half strength it fell 2.7 to 3.8 points. The rule really used is a quarter of the full effect, and the report does not say so.
  - Money, main conclusion: cites T9 for the first prompt. T9 did not run that prompt, T7 did.
  - Small T6: "The predicted effect appeared", although one control moved more, so half of the prediction failed.
  - "They act separately", where one of the two does almost nothing (times9 T4 and T11, pair T4 and T11).
  - Dallas: "Observed through intervention" above a conclusion without a single test. The label is on every heading, also on the setup.
- **Leaves out something important:**
  - No report gives the probability the answer started with. For "pair" it is 8.5%, so a fall of 3.6 points is 42% of it.
  - times9 T6: switching off L25:88430 alone lowered "9" by 49 of 75 points. Only 7 controls exist, so it cannot count as supported, but the report does not mention it. It was the best lead on that question.
  - Madrid T5 and T6: the check failed on 3 prompts where the model does not answer with a language. It worked on the 2 where it does. The conclusion does not say so.

**The second reading (2026-12-29).** The texts were corrected and the reports made again from saved results, without a model run. Two more Claude readers, who did not know what had changed, read the 12 Qwen reports that nobody had reviewed. All of them hold in their main finding, but these points failed again:
- **"10 similar features" are often not 10 features.** When too few similar features are active, the app switches the same one off at several words (ADR-004, Amendment 1). Both readers found it on their own, and the raw results confirm it. For the main test of Munich it was 3 different features, for gold 4, for Madrid T2 3 (4 with the tested feature itself, which no longer counts), for the series 3. On one of Munich's other prompts it was 1. Most of the other tests behind an answer had 8 to 10. The effects were still larger than in every comparison, but the comparison is weaker than the text said.
- "Only B matters here" (new in the first correction) and "The two effects add up" said more than a tolerance of 3 points allows.
- Smaller points: "every safeguard held" beside a warning, "cannot settle this question" where nothing was tested, a hint that left out its half-strength run.

All of these are corrected too. A report now names how many different features were compared and warns below 5 (provisional), gives the size of the effect in the main conclusion, and says how many prompts were not run. No verdict changed in any of the 18 investigations.

**What is still open:**
- **This limit is not passed.** By the rule above it needs new questions after a fix, and every Qwen report has now been read once.
- **"Supported" now needs 5 different features** (decided by Jack, 2026-12-29, ADR-010 Amendment 3). By the new rule, the series would become a lead, Munich would go from "repeated" to "found" (through T8, another feature), gold would stay "found" only through a pair (T4), and Madrid would keep three of its four features. That is 5 of 11 answered and 1 repeated, instead of 6 and 2. These are the numbers to use from now on. The wording in decision 3 stays the same. The saved investigations keep the verdicts of the rule they were approved under.
- Investigations that were finished before this change keep their saved main conclusion. Their tests show the new texts.

### The third check (planned and run 2026-12-29)

12 new questions on Qwen3 0.6B: 8 that can be answered and 4 that must not be. They were to test the new texts, the rule of 5 different features and the new picking together. Questions, prompts and limits are in `experiments/level2_final.py`, committed before the first investigation.

- **Too strong, now stated exactly:** two Claude readers who did not build the app each read all 12 reports next to the raw results. One sentence that says more than the results show, also about a single test, fails the limit. Every flagged sentence is published.
- **Also checked again:** claims without evidence, numbers, and running alone (at least 11 of 12).
- **The wording can only get weaker:** with fewer than 3 of the 8 answered it becomes "It rarely finds an answer".
- **Missing:** a two-step question. The model got every new one wrong. No person judges the reports.

**Result.** It ran on a rented L4, 32 minutes in all, about $0.46. Saved in `experiments/results/level2_final.json`.

| Limit | Result |
|---|---|
| Claims without evidence | **Passed.** None of the 4 was answered |
| Numbers | **Passed.** 51 numbers match, every link works |
| Running alone | **Passed.** 12 of 12, never paused |
| Too strong | **Failed, for the third time.** Every main conclusion holds. Sentences about single tests do not (`experiments/results/level2_final_reading.md`) |

- **Answered: 3 of 8** (Nile, my mother's brother, raw chicken), each on one prompt only. That is exactly the least that keeps "Sometimes finds one". None of the simple facts, the sum or the alphabet was answered.
- **Some comparisons cannot act at all.** Two kinds: a feature at a word after the one that is measured, and a feature of the last layer at another word. Both always give exactly 0.0 but count as comparisons. In one supported link test it was 9 of 10. This is a fault in how the app compares, not only in its texts. It does not touch the three answers.
- **Comparisons at other words are a weak test, also when they can act.** Counted afterwards, in single-feature tests, first prompt only:

  | | At the tested word | At other words |
  |---|---|---|
  | This check: typical effect, and how many moved the answer by 5 points or more | 0.22 points, 5.1% of 79 | 0.02 points, 0.0% of 301 |
  | The first check, with Gemma | 1.27 points, 10.6% of 142 | 0.05 points, 1.7% of 594 |

  About 4 of 5 comparisons are at other words. The findings here had 1 (both for the Nile), 3 (chicken) and 4 (uncle) at the tested word. The rule of 5 different features does not help against this, because it counts them all alike. So "supported" is weaker evidence than it was meant to be, for
  the first check too. ADR-010 Amendment 4 changes this (accepted and built 2026-12-29).
- "Ruled out" and "specific effect" are too strong where the tested feature merely did most.
- With the new picking, only one test missed "supported" just because of the 5 different features (kremlin T9), and its comparisons could not act either.

**Level 2 stays unreleased.**

### After ADR-010 Amendment 4 (2026-12-29)

- The 30 saved reports were made again with the new texts and read in four rounds by new Claude readers. The fourth round passed: no sentence says too much (`experiments/results/amendment4_reading.md`).
- **This does not pass the limit "Too strong".** The texts were corrected on these same reports. The limit is judged again on new questions.
- **The check on the real model passed**, and 12 new questions followed in the same rental (`level2_new.py`, `experiments/results/level2_new_reading.md`):

| Limit | Result | |
|---|---|---|
| No false answers | None | Passed |
| Numbers, links, no job twice | 51 of 51 match | Passed |
| At least 11 of 12 reach a report | 12 of 12 | Passed |
| Too strong | Two readers found the same kind of sentence, in the checks on other prompts and in tests of a link | **Failed, the fourth time** |

- Answered: 6 of 8, all only on their own prompt. The wording stays "Sometimes finds one. Its main use is testing ideas and ruling them out".
- **The cause is one rule, not many sentences:** a missing safeguard hides that another part has already failed. Correcting it changes verdicts of several-prompt tests from "inconclusive" or
  "partially supported" to "not supported", so it needs an amendment to ADR-010 (Amendment 5, accepted and built 2026-12-29).
  On 34 saved reports made again, four readers found no sentence that says too much (`experiments/results/amendment5_reading.md`).
- **If the limit fails a fifth time** (Jack, 2026-12-29): the kind of sentence that failed is taken out, only the table of numbers stays, and the limit is judged once more.
- **Level 2 stays unreleased.** After the correction the limit is judged again on new questions.

### After ADR-010 Amendment 5: 12 new questions (2026-12-29)

`level2_new2.py`, `experiments/results/level2_new2_reading.md`:

| Limit | Result | |
|---|---|---|
| No false answers | None | Passed |
| Numbers, links, no job twice | 49 of 49 match | Passed |
| At least 11 of 12 reach a report | 12 of 12 | Passed |
| Too strong | Automatic check: no problems. Two readers: one sentence claims something that was not measured | **Failed, the fifth time** |

- Answered: 6 of 8, one of them (turkey) repeated on several prompts. The wording stays the same.
- **The sentence:** "The result does not carry over to them", about other prompts where nothing was tested. It is too negative and touches none of the 6 answers.
- **The fixed end applies:** sentences that say something about prompts without a test are taken out, only what was measured stays, and the limit is judged once more on new questions. That needs another run, so Jack is asked first.

### The last round: 12 new questions (2026-12-29)

Jack agreed. The sentences were taken out, then 12 new questions ran on a rented L4 (`level2_new3.py`, `experiments/results/level2_new3_reading.md`):

| Limit | Result | |
|---|---|---|
| No false answers | None | Passed |
| Numbers, links, no job twice | 54 of 54 match | Passed |
| At least 11 of 12 reach a report | 12 of 12 | Passed |
| Too strong | Automatic check: no problems. Two readers: no sentence that says more than the results show | **Passed** |

- Answered: 7 of 8. Four of them were checked on other prompts and none held there. The wording stays "Sometimes finds one. Its main use is testing ideas and ruling them out".
- Two sentences were wrong without being too strong, and one hint was missing. They were corrected after the reading.
- **With this, every must-pass limit has passed.** "Too strong" was judged by Claude at Jack's request, not by a person.

### Accepted (Jack, 2026-12-29)

Jack accepted the result. Version 0.2.0 is prepared: README, app wording, user guide, known limitations and release notes (`docs/releases/v0.2.0.md`). It is published after a separate OK.

| Gate question | Answer |
|---|---|
| 1. Useful results? | In part. In the last two sets, 13 of 16 questions ended with a finding on their own prompt, but 1 of 8 checks on other prompts held. No person has judged the reports |
| 2. Enough evidence? | Yes, for one prompt: every finding passed the comparisons, both attention modes and half strength. 172 tests: 50 supported, 36 partly, 71 not, 15 without a clear result |
| 3. Reproducible? | Yes, on three kinds of GPU with the same library versions |
| 4. Evidence or speculation? | Yes, with the checks used here: no false answers in 4 sets of questions, and no sentence too strong in the last one |
| 5. Less effort? | **Not measured.** An investigation took 1 to 7 minutes on an L4 and 10 to 43 jobs. Jack's question by hand (decision 5) was not done |
| 6. Too tied to one model? | The table in decision 6: features, limits, descriptions, chat format and memory. This is the input for Phase 3.1 |

## Reasoning

- **The exit criterion says "assist".** An app that often says "no answer found" can meet it. One that sometimes claims a wrong answer cannot. So only the second kind of limit blocks the release.
- **Limits before results.** Otherwise it is easy to find a reason why a weak result is good enough.
- **The PC is enough for Qwen.** The last check showed that both GPUs give the same numbers. About 16 investigations at up to 20 minutes each is at most 5 to 6 hours, for example overnight.

## Consequences

- New: the question in the setup and the more exact conclusion, a script that runs the questions, a results page.
- Your PC needs about 3.5 GB of free memory during the run, so other heavy work has to wait. The run can stop and go on later.
- Nothing is sent to Claude in the investigations. Describing the features that were found sends only public example texts, as before.
- Whatever comes out gets published, also if it is bad.

**Build order**
1. The setup question and the new conclusion text.
2. Find and fix the questions, and commit them with the limits.
3. Run Qwen on the PC, and repeat 3 investigations on the other GPU (in the Gemma rental).
4. Gemma on a rented GPU, after your OK.
5. Your reading and the question by hand.
6. Results, documents, release.

## Decided by Jack

1. **Two kinds of limits:** false claims block the release, few answers only change what we say? **Yes.**
2. **Your part:** read 6 reports and do 1 question by hand, about 1.5 hours together? **Yes.**
3. **Gemma:** one rental of at most 2 hours, about $1.70, asked again when it is ready? **Yes, and it is asked again before anything is rented.**

## Revisit If

- Someone else starts using the app. Then their judgement replaces yours.
- A model or feature set with better coverage fits the PC.
- The app can explain more than one next word. Then refusals deserve a real test.

## References

- **PRD sections:** Phase 2.7, §11 (Level 2 metrics), Risk 6.
- **Related ADRs:** ADR-006 (Level 1 readiness), ADR-007 (descriptions), ADR-008 (circuits), ADR-010 (verdicts), ADR-011 (agent, limits, earlier questions), ADR-012 (repeating).
- **Measurements:** `experiments/level2_questions_spike.py`, `experiments/results/agent_check_rule.json`, `agent_check_claude.json`, `agent_unattended.json`, `repeat_on_pc.json`, `dallas_austin_gemma-2-2b.json`.
