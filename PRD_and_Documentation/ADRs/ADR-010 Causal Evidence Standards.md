# ADR-010: Causal Evidence Standards

**Status:** Accepted (Jack, 2026-12-26). Amendment 1 accepted (Jack, 2026-12-26). Amendment 2 accepted (Jack, 2026-12-26), built, checked on the real model 2026-12-27. Amendment 3 accepted (Jack, 2026-12-29), built, checked on new questions 2026-12-29 (ADR-013). Amendment 4 accepted (Jack, 2026-12-29), built, its comparisons passed the check on the real model 2026-12-29. Its texts failed on new questions (ADR-013). Amendment 5 accepted (Jack, 2026-12-29), built, not yet checked on new questions
**Date:** 2026-12-26
**Decision gate:** DG 2.4 (Causal Evidence Standards)
**Owner:** Jack

---

## Problem

PRD Decision Gate 2.4 asks:

1. What evidence is enough to call a hypothesis supported?
2. Which metrics are used?
3. How are interactions between features tested?
4. How are confounding effects identified?
5. How are intervention artifacts detected?
6. When does the system report inconclusive results?
7. Are several independent interventions needed before assigning confidence?

Required outcome: a documented validation framework. The PRD adds that automated scores must never imply
stronger evidence than the experiments provide.

## Context

**What exists:** suggested experiments with a prediction locked before the run, 10 matched controls, both
attention modes, evidence levels 0 to 3, and a part-by-part comparison of prediction and result (ADR-004, ADR-009).

**What is missing:** a verdict. The app shows which parts came true, but never says what that means for the
hypothesis. It also runs one test per idea and has no test of interactions.

**The condition in ADR-006 is met:** the Gemma 2 2B run is done and the thresholds held (ADR-004).

## Evidence (2026-12-26)

From `experiments/validation_spike.py`, on saved results only. No model was run. There are 51 distinct tests: 36 on
Gemma 2 2B and 15 on Qwen3 0.6B. They were picked by hand, so the rates are not what suggested tests will show.

1. **The draft rules give the right answer where one is published.** On the Dallas example:

   | Group switched off | Change in " Austin" | First test | Published |
   |---|---|---|---|
   | Say a capital | -29 points | passes | strong effect |
   | Texas | -21 points | passes | strong effect |
   | Say Austin | -8 points | passes | promotes Austin |
   | capital | -9 points | falls, but no controls exist | strong effect |
   | state | -1 point | does not fall | "largely ineffective" |

2. **Luck is a small but real problem.** Treating each control as if it were the tested feature, 6 of 260
   (about 1 in 40) would have passed the first test. At that rate, 10 useless ideas give about a 1 in 5 chance of at
   least one pass. Some controls are shared between tests, so this is a rough figure.
3. **A second set of 10 controls is often impossible.** Of the 20 most influential features in each of nine graphs,
   147 of 180 have 10 close controls, but only 91 have 20.
4. **Features do not simply add up.**

   | Group | Switched off together | Sum of its features switched off alone |
   |---|---|---|
   | Say a capital | -29 points | -38 points: they overlap |
   | Texas | -21 points | -20 points: they add |
   | capital | -9 points | -10 points: they add |

   No single Texas feature moved the answer more than 6 points. "This feature alone does little" does not mean "its
   group does little".
5. **The attention mode can change the answer.** Of 20 tests that reached 5 points in either mode, 2 reached it in only one.
   None moved in opposite directions. In a separate Dallas test ("capital" set to -2 times its value), the top answer
   changed only with attention fixed.
6. **An evidence level can mislead about a prediction.** L7:691 reached level 2 while " Austin" fell by only 1 point,
   because level 2 also accepts a change in the rest of the output (KL).
7. **The graph can point the wrong way.** On Gemma, the strongest input moved the answer opposite to the graph on 2 of 5
   prompts, both times by about 3 points or less.

## Options Considered

### Q1 and Q7: What "supported" needs

#### Option A: One passed test (today's level 2)
- **Advantages:** Fast. Nothing new to run.
- **Disadvantages:** About 1 in 40 random features would pass. One setting of one edit decides everything.

#### Option B: One passed test, then a confirmation at half strength (recommended)
- **Advantages:** Works for every feature, including those with few controls. Shows whether the effect grows with the size of
  the edit, or appears only when a feature is switched off completely. The second run is short.
- **Disadvantages:** Not fully independent: same prompt, same feature. A true effect with a sharp threshold could fail it.

#### Option C: Several different prompts
- **Advantages:** The strongest evidence, and the only kind that says anything beyond one prompt.
- **Disadvantages:** Needs prompts that ask the same thing, written by the user. A feature may sit at another word there. Too
  slow to require for every idea.

### Confidence: how the verdict is shown

#### Option A: A percentage
- **Disadvantages:** Nothing we have can justify "87% confident". This is what the PRD warns about.

#### Option B: Five fixed verdicts, each with its reasons (recommended)
- **Advantages:** Every verdict can be traced to written rules. The same results always give the same verdict.
- **Disadvantages:** Less nuanced. Near a cut-off, a small difference changes the word.

#### Option C: Claude judges the result
- **Disadvantages:** Can read weak evidence as strong (PRD Risk 6), varies between runs, and would send the prompt out.

## Decision

### 1. Five verdicts

They answer the locked hypothesis, always "on this prompt". Rules are checked from top to bottom, and the first match wins.

| Verdict | When |
|---|---|
| **Invalid experiment** | A run failed; the feature was not active, so nothing was switched off; or the unchanged run does not match the graph's (answer probability differs by over 1 point) |
| **Inconclusive** | The effect reaches the predicted size in only one attention mode; or the answer starts too low to fall that far; or a main part of the prediction could not be measured |
| **Not supported** | The effect is smaller than predicted, or goes the other way |
| **Partially supported** | The effect has the predicted size and direction, but at least one safeguard fails: a control did as much, fewer than 10 controls exist, a value is out of range, the controls match only loosely, or the confirmation failed |
| **Supported by intervention** | Every part of the prediction came true, against all 10 controls, and the confirmation passed |

- **"Supported" is never "proven".** The app always adds what was tested: "on this prompt, against 10 similar features,
  confirmed at half strength".
- **"Not supported" for one feature** always adds "alone. Its group may still matter" (finding 4).
- **Whole circuits:** their controls match only loosely (ADR-004 Amendment 2), so today a circuit can reach at most
  "partially supported". That is stricter than the current level 2.
- **The verdict belongs to the app and cannot be edited.** The user can add a note that disagrees. The research record's own
  status stays the user's.

### 2. Confirmation

After a first test passes, the same features are set to half their normal value. It passes if the answer moves the
predicted way by at least a quarter of the full effect. Both runs are part of the plan the user approves, so there is still
one click and nothing unapproved runs. If the first test fails, the confirmation is skipped.

### 3. Metrics

- **Decides the verdict:** the change in the answer's probability with attention free, in points. For "A contributes to B",
  the change in B.
- **Shown next to it:** the change with attention fixed, the largest control, the change in the rest of the output (KL), and the
  new top answers.
- **Amends ADR-004:** level 2 will require the 5-point change. A KL change alone gives level 1 at most (finding 6).

### 4. Interactions

A new template, "A and B together": switch off A, B, and both, then compare "both" with the sum.

| Result | Reported as |
|---|---|
| Within 3 points of the sum | Compatible with adding up. If one of them alone moves the answer by less than 3 points: "Cannot be told" (changed 2026-12-29, was "They act separately") |
| Smaller than the sum | They overlap |
| Larger than the sum | Together they do more than apart, for example because each covers for the other |

Pairs only. It is suggested when both features feed the same later feature or answer.

### 5. Confounds and artifacts

Each check appears in the report as passed, failed or not possible.

| Check | Catches |
|---|---|
| 10 matched controls | "Any edit this strong would do it" |
| Both attention modes | Effects that exist only with part of the model held still |
| Half strength | Effects that appear only at an extreme setting |
| Value inside the feature's normal range | States the model never reaches |
| 3 or more controls also reach 5 points | A fragile prompt, where many edits change the answer. A warning, not a failure |
| Feature fires on over 1% of text | A general effect rather than one about this prompt. A warning |
| Unchanged run matches the graph | A different model, setting or prompt |

The rival explanation written before the run is shown with whether these checks ruled it out.

### 6. Can the features reproduce the behaviour?

A second new template, "swap": switch off a circuit and put in the matching features from another prompt, at their normal
value there. Prediction: the other prompt's answer rises by at least 5 points. In the Dallas example, swapping Texas for
California gave Sacramento (28% with attention free, 36% fixed), but with values doubled and one group reversed. **Whether it works at normal values is not
known** and is checked first. At most "partially supported", because we have no tested way to choose its controls.

### 7. Results that contradict the graph

When the answer moves 1 point or more against the graph, the result is flagged "goes against the graph", whatever the
verdict. The report lists these first.

### 8. Many tests at once

The tally shows every verdict, for example "2 supported, 1 partial, 6 not supported, 1 inconclusive". Next to it: "in
our saved data, about 1 in 40 random features passed the first test by luck".

### 9. Beyond one prompt

"Robust" (level 3) needs the user to supply at least 5 prompts that ask the same kind of question, with the same
hypothesis supported in at least 4. It is built last, and nothing else in this phase depends on it.

### 10. The validation report

One per experiment, in the PRD's order: hypothesis, graph, settings, expected result, observed result, comparison,
limitations and conclusion. The conclusion is a fixed sentence for each verdict, not written by Claude.

**These numbers are provisional:** a quarter of the effect, 3 points for interactions, 3 controls for "fragile", and 4 of 5 prompts.
No data sets them yet.

## Reasoning

- **Half strength over more controls:** more controls would guard better against luck, but half of the
  important features do not have them. A rule that most ideas can never meet would teach users to ignore it.
- **Fixed rules over a score:** the PRD's main worry is confidence the evidence does not earn. A word with its reasons can be
  checked. A percentage cannot.
- **Strict on circuits:** they passed every first test so far, which may mean the loose comparison is too easy.

## Consequences

- Fewer results will be called "supported" than reach level 2 today. All four circuits tested on Qwen would be "partially
  supported".
- Tests that pass take longer because of the confirmation. How much has not been measured.
- Saved tests from before this decision get no verdict, because no confirmation was run.
- New: verdict rules, two templates, and a report page per experiment. No new kind of GPU job is expected.

**Suggested build order:** verdict rules checked against the Dallas results; confirmation; report and tally; interactions;
swap, after a check on the real model; several prompts.

## Details settled during the build (2026-12-26)

- **Pairs need both features (new rule).** Trying the pair test showed that "A and B together" could be supported when A did
  all the work. Now, if one of them changes less than 3 points alone and on top of the other, the verdict is at most
  "partially supported".
- **The second run is skipped when a safeguard has already failed,** because it can no longer change the verdict. It starts
  when the app next reads the experiment, so if the app is closed, it waits.
- **"Direct" and "two prompts":** when the main effect is there but the extra part fails, the verdict is "not supported",
  because the extra part is what the hypothesis claims.
- **Raised features:** when the normal range of a raised feature is not known, the verdict is at most "partially supported".
- **Half strength** means halfway from the normal value to the tested one, also for raised and swapped features.
- **Swap** is only offered between prompts with as many tokens and at least half of them the same, when both have a saved circuit.
- **Several prompts:** the 5 or more prompts are in addition to the one that gave the idea. A prompt whose graph lacks the
  feature counts as "not supported". The app does not show which prompts lack it while you pick.
- **Values seen on real text (corrected).** A value the model reached on one of the prompts now counts as seen. Before, holding a
  feature at its own normal value could fail this check, because the corpus sample misses rare high values.

## Check on the real model (2026-12-26, Qwen3 0.6B on a rented L4)

87 experiments on 10 prompts: the four Level 1 prompts and seven of the form "The capital of X is" (France is in both). They are
not independent, and one small model is not many. Data: `experiments/results/verdicts_qwen3-0.6b.json`.

| Test | Run | Supported | Partial | Not supported | Inconclusive |
|---|---|---|---|---|---|
| Is one feature needed? | 22 | 8 | 1 | 12 | 1 |
| Two together | 11 | 2 | 7 | 1 | 1 |
| Does A affect B? | 22 | 21 | 1 | 0 | 0 |
| Direct or through others? | 14 | 5 | 2 | 7 | 0 |
| Whole circuit | 7 | 0 | 7 | 0 | 0 |
| Swap in another circuit | 7 | 0 | 6 | 1 | 0 |
| Several prompts | 4 | 0 | 4 | 0 | 0 |

1. **No experiment was invalid.** The unchanged run matched the graph every time, also for graphs built on another GPU.
2. **Swap works.** Another prompt's circuit raised that prompt's answer by 14 to 87 points on six of seven prompts, and by 4.6 on Egypt.
3. **The pair rule was needed.** In 8 of 11 pairs one feature changed almost nothing.
4. **Half strength suits single features, not swaps.** 40 of 50 second runs passed. The 10 failures are all 6 swaps, 3 of the 7
   circuits and 1 "A affects B". Swapped circuits act more like a switch: half of one does little.
5. **"Robust across prompts" was out of reach.** In all four checks the answer fell by at least 5 points on all six other prompts, but
   most of those prompts had fewer than 10 similar features to compare with. Three of the four checks are the same feature.
6. **The graph was often wrong about direction:** 15 of 87 results went at least 1 point against it.

Findings 4 and 5 suggest changing the rules for swaps and for several prompts. Neither is changed here.

## Amendment 1 (accepted by Jack, 2026-12-26): rules for several prompts and for swaps

**Built and checked on the real model** (results at the end of this amendment). The check above showed two rules that good results cannot pass. This changes only those two.

### A. Several prompts: fewer comparisons on each prompt

**Problem.** Every prompt needs 10 similar features to compare with. Most prompts had 4 to 9, so "supported" was out of reach,
although the answer fell by 9 to 33 points on every prompt.

**Evidence** (`experiments/control_luck.py`, 74 saved single-feature tests, 730 controls). How often a random feature passes the first test:

| Compared with | 3 others | 4 | 5 | 6 | 8 | 9 |
|---|---|---|---|---|---|---|
| Passes by luck | 3.8% | 3.7% | 3.6% | 3.6% | 3.6% | 3.7% |

The number of comparisons hardly matters. What stops random features is the 5-point change: only 4.0% of them reach it.

| Option | For | Against |
|---|---|---|
| 1. Keep 10 on every prompt | Nothing changes | "Supported" stays almost impossible |
| **2. At least 4 on each prompt, and it must beat all of them (recommended)** | Matches the evidence. Every prompt still has its own comparison | Fewer comparisons on some prompts |
| 3. Count all prompts' comparisons together | Easy to reach 10 | One prompt with many comparisons could hide one with none |

**Proposed rule.** On each extra prompt: 4 or more similar features, with a larger effect than all of them, plus everything required today (5 points, both
attention modes, half strength). The first prompt still needs all 10. Still 5 or more prompts, and 4 in 5 must be supported.
The verdict states how many comparisons each prompt had.

**What it would have done.** All four checks would have become "supported": one on 6 of 6 prompts, three on 5 of 6.

**Weak point.** I chose 4 after seeing these results, and 4 is the lowest number that occurred. With 5, three of the four would still fail.
So these four checks cannot count as evidence for the rule.

### B. Swaps: compare with other circuits instead of half strength

**Problem.** All six swaps that worked failed at half strength. They kept between 0% and 24% of their effect, and 25% is needed. Swapping half of a
circuit leaves the model with half of each answer, so this says little about whether the full swap is real.

**What is missing** is a comparison. Today nothing rules out "putting in any circuit would do this".

| Option | For | Against |
|---|---|---|
| 1. Keep half strength | Nothing changes | Fails every swap, so it cannot tell good from bad |
| 2. Only drop it | Simple | Leaves no safeguard against the other explanation |
| **3. Put in the circuits of other prompts instead (recommended)** | Tests the other explanation directly, with edits of the same kind | Needs more saved prompts of the same shape. Slower |

**Proposed rule.** To test whether the France circuit brings out "Paris" on the Germany prompt, also put in the circuits of Japan, Spain, Italy
and so on, and measure "Paris" each time. The right circuit must raise it more than every other one.

| Other circuits available | Highest verdict |
|---|---|
| 10 | Supported, the same number as for single features |
| 3 to 9 | Partially supported |
| Fewer than 3 | Partially supported, marked "no comparison possible" |

The half-strength run still happens and is shown, but does not count.

**What it would have done.** Not known: the other circuits were not tried. All six would stay "partially supported" in any case, because at
most five other circuits were available.

### C. Correct the note about luck

The app says about 1 in 40 random features pass by luck. With the larger sample it is about 1 in 27 (3.7%). The note would say that.

### How it would be introduced

- **Only new experiments use the new rules.** Finished ones keep their verdict, because their predictions were locked under the old rules.
- **Check before relying on it:** repeat both tests on a new kind of question, for example "The language spoken in X is", with the
  rules fixed beforehand. For swaps this includes one example with 10 other circuits, so 12 prompts.
- **Revisit** the number 4 if a feature with no real role passes on several prompts.

### Details settled during the build

- **Old verdicts:** all 87 finished experiments were read again with the new code, and every verdict is the same.
- **When the comparisons run:** after the first test passes, together with the half-strength run. A swap that already failed costs nothing extra.
- **Which circuits:** the newest prompts of the same shape with a saved circuit. Each needs an answer of its own, so two prompts
  that both say "Paris" count once.
- **Only a rise counts:** another circuit that lowers the answer does not count against the swap.
- **A circuit that does as much** makes the verdict "partially supported", as for single features.
- **One broken comparison** (its unchanged run does not match the graph) makes the experiment invalid.
- **Evidence levels (ADR-004) are unchanged:** they look at one run only, so a supported swap can still show level 1.

### Check on the real model (2026-12-26, Qwen3 0.6B on a rented L4)

The plan, with what would count against the rules, was committed before anything ran (`experiments/check_amendment1.py`, commit
`81b4196`). 12 prompts of the form "The language spoken in X is", 39 experiments. Data: `experiments/results/amendment1_check.json`.

| Test | Run | Supported | Partial | Not supported | Inconclusive |
|---|---|---|---|---|---|
| Swap in another circuit, against 10 others | 12 | 12 | 0 | 0 | 0 |
| Is one feature needed? | 24 | 8 | 6 | 4 | 6 |
| Several prompts (10 each) | 3 | 3 | 0 | 0 | 0 |

A fourth repeat could not run: that feature is in none of the other prompts' graphs, so the result does not carry over.

1. **Swaps passed, but the comparison is too easy.** The right circuit raised its answer by 30 to 87 points. None of the 120 other
   circuits moved it by more than 0.3 points. The set limit (half of the swaps matched by another circuit) was never close. But a
   circuit for "Korean" has no reason to raise "Portuguese", so passing this says little. 11 of the 12 swaps also use the same
   Portuguese circuit, because the app takes the newest prompt.
2. **Several prompts: supported, 8 of 10 each.** These are two features, not three: two of the checks repeat the same one. One had only 4 or 5
   similar features on every prompt, so under the old rule it could not have been supported.
3. **The set limit for luck was exceeded.** At most 5% of random features were to pass the first test against 4 others. It was 6.5%.
   Against 9 others it was 6.3%, so asking for more comparisons would not have helped.
4. **A likely reason, found afterwards:** 9 of the 16 random features that fell by 5 points or more are features that this same check suggested
   and tested, several of them supported. The "random" features include ones that really matter. For the same reason a real feature can miss "supported":
   five of the six partial results were beaten by a single comparison, each time one of the two features supported in point 2.
5. **Over several prompts luck looks rarer.** 20 random features happened to be measured on 5 or more prompts. None fell by 5 points on 4 in 5
   of them. The strongest known features were each measured on fewer than 5 prompts as comparisons, so they are not among the 20.
6. **Half strength** left a swap with 0 to 6 of its 30 to 87 points, as before.

Over all saved tests (105 tests, 1,036 controls) 4.4% of random features pass the first test, so the note in the app now says about 1 in 23.

**What this means.** The number 4 stays as accepted, but this check does not confirm it: its own limit was missed. The swap rule works as
written, but needs a harder comparison before "supported" means much for a swap.

## Amendment 2 (accepted 2026-12-26): fairer comparisons

**Built, and checked on the real model on 2026-12-27 (results at the end).** The check of Amendment 1 showed two weak comparisons: the one for swaps is too easy, and the one for single
features sometimes compares with features that matter themselves. The figures below come from saved results and graphs
(`experiments/control_choice.py`).

### A. Single features: leave the graph's own top 10 out of the comparison

**Problem.** The comparison asks "would any similar feature do this?". Some of the similar features are ones the graph also rates as
important for this answer. Losing to one of those does not show that the tested feature does nothing.

**Evidence.** 82 tests with a saved graph, 800 comparisons:

- 41 comparisons lowered the answer by 5 points or more. 20 of them are in the graph's top 10, which holds only 32 of the 800.
- 48 tested features lowered the answer by 5 points or more. 10 of them lost to a comparison, 7 of those only to features in the top 10.

| Left out | Comparisons left | Random features that pass against 4 | Effects of 5 points that beat all comparisons |
|---|---|---|---|
| Nothing (today) | 800 | 5.0% | 38 of 48 |
| **Top 10** | 768 | 2.6% | 45 of 48 |
| Top 20 | 743 | 2.4% | 45 of 48 |
| Top 50 | 693 | 2.2% | 45 of 48 |
| Top 100 | 624 | 1.3% | 48 of 48 |

| Option | For | Against |
|---|---|---|
| 1. Keep them all | Strictest | Real effects fail because of other real effects |
| **2. Leave out the top 10 (recommended)** | Halves the luck rate and removes few comparisons. Decided by the graph before the test, never by results | Leans on the graph, which is an estimate |
| 3. Leave out the top 100 | Lowest luck rate | Nothing ever fails the comparison, so it stops being a test |
| 4. Allow one comparison to win | Simple | Also forgives a random feature that wins |

**Proposed rule.** Features among the 10 with the most influence on this answer in this prompt's graph are not used as comparisons. Others
take their place where they exist. The numbers needed stay 10, and 4 on each further prompt. The check says how many were left out. It applies to
tests of one feature, pairs and "direct", not to "does A affect B" (its effect is not on the answer) or whole circuits.

**Weak points.**
- It makes "supported" easier to reach: 7 more of these 48 would beat their comparisons.
- The question becomes narrower: "does it do more than similar features the graph does not rate highly?" It no longer shows that the
  feature matters more than its strongest neighbours. The verdict text has to say so.
- I chose 10 after seeing this table. Top 10, 20 and 50 give nearly the same result, so the exact number matters little here.
- All of this is one small model.

### B. Swaps: compare with other features from the same source prompt

**Problem.** Today a "Portuguese" circuit is compared with circuits for Korean, Greek and so on. Those have no reason to raise "Portuguese".
None of 120 moved it by more than 0.3 points, so passing is almost certain.

**The better question:** is it this circuit, or would any features taken from the Portugal prompt bring out "Portuguese"?

| Option | For | Against |
|---|---|---|
| 1. Keep other prompts' circuits | Built | Too easy. Needs 12 prompts |
| **2. Sets of other active features from the source prompt (recommended)** | Features that really occur with "Portugal", put in the same way. Needs only one other prompt | Matches the circuit only loosely |
| 3. The circuit with parts left out | Shows which parts matter | Answers another question |

**Proposed rule.** Instead of other prompts' circuits, put in 10 random sets of other active features from the source prompt. Each set has as many features as the
circuit, in the same layers and with similar values, and may include features the graph rates highly. The circuit must raise the answer more
than every set. This prompt's own circuit is switched off each time, as in the swap itself.

**Can it be done?** Yes. For all 19 prompts with a saved circuit, 10 sets could be built from the saved graph. In each, 78% to 88% of the values
are within half of the one they replace, and all are in the same layer. Together the sets add up to 60% to 127% of the circuit's activation. The sets are chosen
before approval, so they are locked with the prediction. A swap takes as many jobs as before (12).

**Highest verdict: "partially supported".** Whole circuits already have this limit, because their comparison sets match only loosely. These sets are made the
same way, so the same limit should hold. This takes back the "supported" that Amendment 1 allowed for new swaps.

**Weak point.** How often such a set raises the answer is not known. If none ever does, this comparison is too easy as well.

### C. Smaller change: vary the source prompt

The app always takes the newest prompt, so 11 of 12 swaps used the same circuit. It now takes the prompt that has been used least as a source.

### As built

- The worker works out the top 10 from the prompt's saved graph when the test runs. If that file is gone, the test stops and says so.
- Each result lists the features that were left out. The verdict only mentions them if the run itself reports them.

### Check on the real model (2026-12-27)

36 new experiments on 12 prompts of a new kind ("The city of Paris is in the country of"), Qwen3 0.6B on a rented GPU. The plan and its limits were
committed before the run (`experiments/check_amendment2.py`). All results are in `experiments/results/amendment2_check.json`.

| Limit set beforehand | Result | |
|---|---|---|
| At most 5% of random features pass the first test against 4 others | 1.9% (1.7% against 9), from 240 comparisons. Before Amendment 2: 6.5% | Held |
| Swap not too hard: a random set does as well in fewer than half of the swaps | 0 of 9 swaps | Held |
| Swap not too easy: at least one random set raises the answer by 1 point | 10 of 90 sets, but all in one swap (Tokyo) | Held, only just |

- **One feature:** 14 of 24 supported, 3 partially, 3 not supported, 4 inconclusive.
- **Swaps:** 9 of 12 partially supported (the highest they can get), 2 inconclusive, 1 not supported.
- **The swap comparison is still weak.** No set reached 5 points. In the Tokyo swap all 10 sets raised the answer by a similar 2 to 4 points. The
  likely reason is that this prompt's own circuit is switched off each time, not the sets themselves. That was not tested. So keeping swaps at
  "partially supported" is right.
- **The same feature often came first:** L22:8703 was tested on 11 of the 12 prompts, so the 24 tests are not independent.
- If 10 sets cannot be built, the swap still runs, without a comparison, and is "partially supported" at most.
- Checked without the model, on all 19 prompts with a saved circuit: each got 10 sets, the number of comparisons shown matched what
  the worker finds, and the swaps used 18 different source prompts. All 195 saved plans keep their verdict.

### How it is introduced

- **Only new experiments use the new rules.** Finished ones keep their verdict, including the 12 supported swaps.
- **Check before relying on it,** on a third kind of question, with the limits fixed now:
  - single features: at most 4% of the comparisons left may pass the first test against 4 others;
  - swaps: if no set raises the answer by 5 points in any of 12 swaps, the comparison counts as too easy;
  - if a set beats the circuit in half or more of the swaps, a swap says nothing about the circuit, and the test should be dropped.
- **The luck note** keeps today's figure (1 in 23) until that check gives a new one.
- **Cost:** a check of about the same size as the last one. It needs the real model, so a rented GPU or enough free memory on the PC.

## Amendment 3 (accepted by Jack, 2026-12-29): enough different features

**Problem.** "10 similar features" could be the same few features. When too few are active at the tested word, the worker adds the same
features at other words (ADR-004 Amendment 1). In the Level 2 check, 3 or 4 different features stood behind several findings.

**Rule.** "Supported" needs comparisons with at least **5 different** features. For two features together, 5 different pairs. In a check on several
prompts, each further prompt needs 4, because only 4 comparisons are required there (Amendment 1). With fewer, a test is "partially
supported" at most. The number 5 is provisional.

**Picking** (accepted by Jack, 2026-12-29). The worker still starts with similar features at the tested word. At other words it now takes features
it has not compared yet, and only then the same ones again. The tested feature itself at another word does not count as a different feature.
How many more tests reach 5 this way is not known: that needs a run of the real model.

**How it is introduced.** Only new experiments use the rule (`template_version` 5). Finished ones keep their verdict and show a warning.

**Effect on the saved Level 2 investigations,** judged again without a model run (`experiments/results/level2_minimum.json`): 7 tests go from
supported to partially supported. The series becomes a lead, and Munich goes from "repeated" to "found".

**Known limits:**
- The app cannot say before the run whether there are enough different features. A test may turn out "partially supported" for this reason alone.
- Evidence level 2 (ADR-004) still counts comparisons, not different features.
- Repeating an older investigation uses the new rule, and compares with other features, so a verdict can differ. The change of the answer itself is not affected.

## Amendment 4 (accepted by Jack 2026-12-29): comparisons that can really win, and texts that only give numbers

**Built 2026-12-29, not checked on the real model yet** (see "As built"). The third Level 2 check failed on "claims too much" (ADR-013). One cause is in the texts, the other in the comparisons.
Figures: `experiments/control_words.py`, from saved results and graphs, without a model run (`experiments/results/control_words.txt`).

### In short

- Compare a feature only with others **at the same word**. Take them from the same layer and up to 2 layers up or down, with a similar strength.
- "Supported" needs at least 5 of those. Comparisons at other words no longer count.
- The report gives numbers instead of "ruled out" and "specific effect".
- Fewer things will probably be "supported". What is left means more.

### A. Which features to compare with

**Problem.** Today about 4 of 5 comparisons are at another word than the tested one. In 260 saved tests of one feature:

| Comparison | Number | Typical effect | Moved the answer by 5 points or more |
|---|---|---|---|
| At the tested word | 559 | 1.01 points | 10.7% |
| At another word | 1999 | 0.07 points | 1.8% |

So a feature mostly has to beat changes that do nothing. That makes luck more likely. If a random comparison feature at the tested word is treated as if it were the tested one, it passes the first test this often:

| Its comparisons at the tested word | Passes by luck |
|---|---|
| 0 or 1 | 8.9% of 247 |
| 2 or 3 | 7.4% of 188 |
| 4 or more | 2.4% of 124 |

Of the 14 findings of one feature on Qwen in the two checks, 9 had 0 to 2 comparisons there, 3 had 3 or 4, and only 2 (car, money) had 5 or more. By the proposed count, all 14 would have had at least 6 to compare with. Whether they beat them is unknown.

**Why not simply demand 5 in the same layer?** There are too few. For the 3 strongest features of layers 14 to 26 at the last word of 20 prompts:

| Where to look, at the tested word | Typical number | 5 or more | 10 or more |
|---|---|---|---|
| Same layer, activation within 50% (today's match) | 2 | 6% | 0% |
| Same layer, strength within 50% | 2 | 6% | 0% |
| 1 layer up or down, strength within 50% | 7 | 88% | 26% |
| **2 layers up or down, strength within 50%** | 12 | 97% | 75% |

"Strength" is the activation times the length of the feature's output direction: how much switching it off changes the model's internal state. Across layers the activation alone cannot be compared.

| Option | For | Against |
|---|---|---|
| 1. Leave it, only explain it | No work | "Supported" stays weak evidence |
| 2. Same layer only, at least 5 | Closest match | Only 6% of features could ever be supported |
| **3. Same word, up to 2 layers away, at least 5 (recommended)** | Every comparison can act. Enough features nearly always | A feature 2 layers away is less alike. How strong these comparisons are was never measured |
| 4. Same word, any layer | Always enough | Early and late layers do very different work |

**Proposed rule.**
- 10 comparisons are run, nearest layer first, each with a different feature. If there are fewer, all of them. **At least 5** are needed for "supported", and 4 on each further prompt, as today.
- Never used: the tested feature itself, the graph's 10 highest (Amendment 2), and anything that cannot reach what is measured.
- **"Does A affect B":** comparisons at A's word, and only in layers before B's.
- **Two features:** each half of a pair is replaced at its own word. No pair shares a feature with another.
- Beating all comparisons stays necessary. No extra margin is asked for, but the report always names the closest one.
- Whole circuits and swaps keep their random sets and stay at "partially supported" at most.
- This replaces the 5 different features of Amendment 3, and the matching rule for level 2 in ADR-004.

### B. What the report says

| Today | Proposed |
|---|---|
| "Ruled out for this kind of edit: none of 10 similar features moved it as much." | "It did more than each of 10 similar features at the same word. The closest one: -6.4 points, against -8.3." |
| "Specific effect on this prompt: larger than 10 matched controls" | "Larger than all 10 comparisons on this prompt" |
| The same label where another check on the effect failed | The label names the failed check |
| "Specific effect of the whole circuit" | "Larger than 10 random sets of features, which are only loosely alike" |
| "Each one changes the answer, alone or on top of the other." | The two numbers, with attention free and with attention fixed |

"Ruled out" disappears from the app. The smaller points from the reading are corrected too (`experiments/results/level2_final_reading.md`), among them: that the expected word was the model's second choice, and that a supported link does not show an effect on the answer.

### C. How it would be introduced

- Only new tests use it. Finished ones keep their verdict and get a line that says how many comparisons were at the tested word.
- **Texts first, for free:** the 30 saved Qwen reports are made again and read by new Claude readers, until two of them find no sentence that says too much. Only then is a GPU rented.
- **Then one check on the real model,** with the limits fixed now:
  - at most 4% of random features pass the first test (the same limit as in Amendment 2);
  - the comparisons are not too easy: typically they move the answer at least half as much as those from the same layer at the same word, in the same tests. A fixed number would not work: that
    typical effect was 1.27 points in the first check and 0.22 in the third;
  - the 14 earlier findings are tested again. How many still hold is reported, without a limit;
  - then new questions, with the limits of ADR-013. What we say about the app follows from those.
- **Cost:** probably one rental of 1 to 2 hours, about $0.85 to $1.70. It is asked again before anything is rented.

### Weak points

- **The app may drop to "It rarely finds an answer".** It is at the lowest number for "Sometimes" now.
- I chose 2 layers after seeing the table. With 1 layer, 88% would still have 5.
- Strength measures how large a change is, not whether it points in a similar direction.
- Luck in groups: the 124 comparisons with 4 or more at the word come from few prompts, so 2.4% is a rough number.
- Repeating older investigations uses the new comparisons, so their verdicts will differ more often.
- All of this is one small model. Gemma's strengths were not measured.

### Decided by Jack (2026-12-29)

1. **Comparisons:** option 3, at the same word, up to 2 layers away, at least 5? **Yes.**
2. **Texts:** numbers instead of "ruled out" and "specific effect"? **Yes.**
3. **Order:** free reading rounds first, then one rental, which is asked about again? **Yes.**

### As built

- **Strength** needs the length of each feature's output direction. It is saved next to a new graph (`<id>.lengths.npy`). For an older graph it is read once from the feature set.
- **Cannot reach:** the last layer at any word before the last one, and for "does A affect B" everything not in a layer before B or after B's word.
- **A result that beat its comparisons but moved the wrong way** no longer counts that part as "came true".
- **"Do they add up"** also runs each feature alone with attention fixed, so the report can give both numbers.
- **Pairs, slightly stricter than accepted:** each of the two must *lower* the answer by 3 points, alone or on top of the other. A feature that raises it no longer counts as needed. This came
  up while reading the reports (gold T4) and applies to new tests only.
- **Repeats** of one older test use the comparisons it had. Replaying a whole investigation makes new tests, with the new comparisons. Plans approved before keep their rules and their verdict (`template_version` 6 is the new one).
- **Too few or loose comparisons:** the text about the other explanation then says that they say little about it.
- **Reading the 30 rebuilt reports:** failed in rounds 1 to 3, corrected each time, **passed in round 4**: none of four new Claude readers found a sentence that says too much. No verdict changed.
  Smaller points that were left are listed in `experiments/results/amendment4_reading.md`. The texts were corrected on these same reports, so only new questions can show whether they hold in general.

### Checked on the real model (2026-12-29)

Everything is in `experiments/results/level2_new_reading.md`.

- **Luck: held.** 1.8% of random features pass the first test (at most 4%).
- **Not too easy: held.** Comparisons from other layers move the answer 0.68 times as much as those from the same layer (at least 0.5).
- **The 14 earlier findings:** 8 still beat their comparisons. 5 are beaten by a comparison that *raises* the answer more, and 1 has only 4 comparisons.
- **The price:** 18 of 110 tests have fewer than 5 comparisons and cannot be "supported", however large the effect (kremlin T9: -69.4 points, no comparison).
- The first run looked at only 54 of the 110 tests, because a repeat skips tests that are no longer suggested. The other 56 were added after seeing that. Both limits hold either way.
- **The texts failed on new questions:** when one safeguard is missing, a prediction that has already failed is still called "could not be judged". See ADR-013.

## Amendment 5 (accepted 2026-12-29): what has already failed is not "open"

**Accepted by Jack with all three decisions, and built.** The new questions failed on "Too strong" (`experiments/results/level2_new_reading.md`). Figures: `experiments/hidden_failures.py`, from saved results, without a
model run (`experiments/results/hidden_failures.txt`).

### In short

- **One rule:** something is only "open" if nothing that was measured has already ruled it out.
- It affects checks on several prompts, and tests with too few comparisons.
- Verdicts can only get weaker. On the saved results 4 of 18 checks on several prompts change, all to "not supported". No answer of an investigation depends on them.
- Some sentences are replaced by numbers.

### A. Checks on several prompts

**Problem.** Such a check predicts that a feature is needed on at least 4 of 5 prompts. Today a prompt that ends as "inconclusive" or "partially supported" counts as if it could still say yes. Mostly it cannot:
on euro T5 another feature did more on all 5 prompts, and the report says "too many prompts could not be judged".

**Proposed.** Every prompt gets one of three answers:

| Answer | When |
|---|---|
| Yes | Supported on this prompt, as today |
| **No** | Something measured rules it out: it fell too little, a comparison did as much, less than a quarter was left at half strength, a value was out of range, or it fell enough in only one attention mode |
| Open | None of these, but something is missing: too few comparisons, the answer starts too low to fall that far, or the run did not work |

| Verdict of the check | When |
|---|---|
| Supported | At least 4 of 5 say yes |
| Not supported | Even if every open prompt said yes, it would not be enough |
| Inconclusive | Otherwise |

"Partially supported" no longer exists for these checks. The report gives the reason for each prompt, all of them if there are several.

**Measured on the 18 saved checks:**

| Today | Proposed | Number |
|---|---|---|
| Supported | Supported | 2 |
| Not supported | Not supported | 12 |
| Inconclusive | Not supported | 2 (euro T5, plus T12) |
| Partially supported | Not supported | 2 (euro T10, money T8) |

Of 76 prompts that ran, 27 say yes, 43 no and 6 are open.

**What about a prompt where only the attention modes disagree?** In a test on one prompt that stays "inconclusive". Here it is a no, because it cannot become a yes. It decides little: leaving it open gives the same 18 verdicts.

### B. Too few comparisons, but one already won

**Problem.** Plus T7 says "too few comparisons, could not be checked", although one of its 4 comparisons did more than the tested feature. More comparisons cannot repair that.

**Proposed.** The part "more than with any of the comparisons" is then a **no**, and the check "Compared with other features" **failed**. The text gives both facts: how many there were, and that one did more.
The verdict stays "partially supported" for a test on one prompt, as for every other failed comparison. The run at half strength is then skipped, which saves a little time. Seen in 5 places on the saved results.

### C. What the report says

| Today | Proposed |
|---|---|
| "That makes the other explanation less likely, but does not exclude it." (49 times) | "This does not exclude the other explanation." |
| "3 of the 6 also moved it the same way by the predicted size" | "3 of the 6 moved it the same way by the predicted size, and 2 the other way." In 7 of the 49 places at least half did one or the other |
| "It stands." when the stronger comparison went the other way | "Not settled: 1 of 10 did more, but the other way. 0 of 10 lowered it by the predicted size." |
| The main conclusion calls each prompt that did not say yes "(not supported)" | "yes", "no" or "open", the same word as in the test |
| Only the strongest comparison is named | All that did as much or more, with their numbers |
| "Some comparisons also moved **it**" in a test of a link | "moved B" |
| Two prompts: "Only this prompt was tested", "the other prompt can do without these features" | What was measured on both, and how many places were switched off on each |
| Switched off at another word than on the first prompt: said in some reports | Said in all of them |
| A clear fall that failed only on "directly" is missing from the main conclusion | It is named there, with the verdict |

### D. What I do not propose

- **To count only comparisons that move the answer the same way.** Five of the 14 earlier findings were lost to a comparison that *raised* the answer. Counting only falls would bring them back, but loosening a rule right after it cost findings
  is the wrong order. If we want it, it needs its own check with limits fixed first.
- **To ask for fewer than 5 comparisons.** 18 of 110 tests cannot be "supported" because of it. That stays a known limit.

### E. How it would be introduced

- Only new tests use the new rule (`template_version` 7). Finished ones keep their verdict.
- **An automatic check first.** A test goes through every saved report and fails if something is called open, missing or "could not be checked" while a measured part has already failed. The readers found this kind of error, but a
  program can find all of them.
- **Then reading, for free.** The saved investigations, with the 12 new ones, are made again under the new rule as a trial and read by new Claude readers, until two of them find no sentence that says too much.
- **Then 12 new questions** with the limits of ADR-013. On your PC they need about 4 GB of free memory (0.9 GB was free on 2026-12-29). Otherwise it is one more rental of about an hour. I ask before that.

**If it fails a fifth time.** Until now each failure led to better sentences and a new try. I propose a fixed end: where the readers then still find a sentence that says too much, that kind of sentence is taken out and only the
table of numbers stays. Then the limit is judged once more.

### Weak points

- This is the fifth amendment. The rules get longer, and every new sentence can be wrong in a new way. That is why C mostly removes words.
- "Not supported" for several prompts will be more common. It means "this check did not show that it holds", not "it does not hold". The report keeps saying so.
- The figures come from 18 checks on one small model.
- Both the texts and the readers are Claude. No person has judged the reports yet.

### Built (2026-12-29)

- `template_version` 7. The automatic check is `experiments/nothing_hidden.py`; it also runs in the tests on 1,500 made-up results.
- **34 saved reports were made again as a trial.** The 4 expected verdicts change and no main conclusion changes its kind. Four new Claude readers found no sentence that says too much. Each report was read once
  (`experiments/results/amendment5_reading.md`).
- **One case the text above did not name:** a test on one prompt where the attention modes disagree *and* another part has failed (for example "acts mostly directly") is "not supported", not "inconclusive". It
  follows from the same rule. None of the saved tests is such a case.
- **Instead of "It stands"** the report says "Not excluded: 2 of its 10 comparisons ...", or "Not settled, because what did as much went the other way: ...".
- **12 new questions (2026-12-29):** the error this amendment corrects did not come back (75 tests, no problems). "Too strong" still failed, on another sentence: "The result does not carry over to them", about
  prompts where nothing was tested (`experiments/results/level2_new2_reading.md`). That is the fifth failure, so the fixed end applies.
- **The last round (2026-12-29):** that kind of sentence was taken out, and "too strong" passed on 12 new questions (`experiments/results/level2_new3_reading.md`).

### Decisions (Jack, 2026-12-29: yes to all)

1. **The rule (A and B):** nothing is "open" once a measured part has failed? I recommend yes.
2. **The texts (C):** numbers instead of "less likely" and "it stands"? I recommend yes.
3. **A fixed end:** after a fifth failure, take out the kind of sentence that fails and keep only the numbers? I recommend yes.

## Revisit If

- The confirmation rejects effects known to be real, or never rejects anything.
- Better controls for whole circuits are found.
- "Inconclusive" and "partially supported" cover nearly everything, so the verdicts stop being useful.
- Phase 2.5 lets an agent run many tests. Then the correction for luck must become a rule, not a note.

## References

- **PRD sections:** Phase 2.4, Risk 6, §9.5.
- **Related ADRs:** ADR-004 (thresholds, levels), ADR-006 (gates), ADR-008 (circuits), ADR-009 (locked predictions).
- **Measurements:** `experiments/validation_spike.py`, [Level 1 Validation](../Research/Level%201%20Validation.md).
