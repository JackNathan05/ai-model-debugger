# ADR-011: Research Agent Architecture

**Status:** Accepted (Jack, 2026-12-27), with all three points under "Decided by Jack" as proposed
**Date:** 2026-12-27
**Decision gate:** DG 2.5 (Agent Architecture)
**Owner:** Jack

---

## In short

- You ask a question in plain words. The agent proposes a setup, you approve it, and it works through the steps the app
  already has: prompt, graph, circuit, suggested tests, verdicts, report.
- **The app is in charge, and Claude only chooses.** At each step the app lists what is possible, and Claude picks from
  that list and says why. It cannot invent a feature, a test or a number.
- Every investigation has fixed limits, can be stopped at any moment, and shows each step.
- All 4 steps of the build order are built and were run on the real model. See "What is built" near the end.

## Problem

PRD Decision Gate 2.5 asks:

1. One orchestrator or specialized agents?
2. Which tools can it use?
3. How is its state kept?
4. How are failed experiments retried?
5. What needs approval?
6. How does it avoid going in circles?
7. Should it run experiments in parallel?

Required outcome: a defined architecture with explicit tool permissions, execution limits and reproducibility requirements.

## Context

**What exists.** Every step the PRD lists for the agent already works by hand: running a prompt, graphs, circuits (ADR-008), suggested
tests with locked predictions (ADR-009), verdicts by fixed rules (ADR-010) and reports. Since 2026-12-27 a running job can be
stopped, one experiment is limited to 200 jobs, and the queue survives a worker restart (ADR-005 Amendment 1).

**What is missing.** Nothing decides what to do next, reads a question in plain words, or ties several experiments to one question.

**The two main risks**
- **Convincing but wrong conclusions** (PRD Risk 6). An agent runs many tests, some pass by luck, and Claude can explain any of them well.
- **Runaway use** of the GPU or of Claude.

Damage is not a main risk. A test changes the model only while it runs, and saves its result.

**Constraints**
- One GPU, so one job at a time.
- Claude is reached in two ways today: the Claude Code program with your own sign-in, or the Anthropic API. Both can return an answer
  in a fixed format. The agent should work with either.
- **So far only public example texts are sent to Claude (ADR-007), never your prompts.** An agent cannot work without the prompt.

## Evidence (2026-12-27)

From `experiments/agent_spike.py`, on saved data only. No model was run and nothing was sent anywhere.

**How the 126 finished experiments ended** (22 prompts, Qwen3 0.6B):

| Kind of test | Finished | Supported | Partially | Not supported | Inconclusive | Jobs for one, median (most) |
|---|---|---|---|---|---|---|
| Feature needed for the answer | 46 | 16 | 7 | 16 | 7 | 1 (2) |
| A contributes to B | 22 | 21 | 1 | 0 | 0 | 2 (2) |
| Swap | 19 | 12 | 6 | 1 | 0 | 12 (12) |
| Direct or not | 14 | 5 | 2 | 7 | 0 | 2 (3) |
| A and B together | 11 | 2 | 7 | 1 | 1 | 3 (4) |
| Circuit needed for the answer | 7 | 0 | 7 | 0 | 0 | 2 (2) |
| Several prompts | 7 | 3 | 4 | 0 | 0 | 12 (19) |
| **All** | **126** | **59** | **34** | **25** | **8** | |

1. **Fewer than half were supported (59 of 126).** An honest agent will often report "not supported" or "partly". Most of these tests were run to
   check our own rules, so this is not a forecast. The 12 supported swaps used a comparison that turned out too easy.
2. **The number of tests says little about the cost.** One test took from 1 to 19 jobs, so the limits must also count jobs.
3. **Luck adds up.** About 1 in 23 random features passes the first test (ADR-010). Over 8 such tests, the chance that at least one does is
   about 30%. The second run lowers this, but by how much is not known.
4. **GPU time is short.** The median intervention job took 4 seconds and the longest under 7 minutes. This mixes the PC and faster rented GPUs. On the
   PC, single-feature tests took 28 to 82 seconds (ADR-009).
5. **One finished experiment is small enough to show Claude:** about 5,300 characters of raw data (median), but up to 60,000. It needs a summary with a size limit.

**Not known:** whether Claude chooses better tests than the app's own ranking. Checking that sends prompts to Claude, so it waits for your decision.

## Options Considered

### Q1: Who is in charge?

#### Option A: The app runs the loop, and Claude picks from a list (recommended)
At each step the app sends a summary and the possible next actions, each with an ID. Claude returns one ID and its reason.
- **Advantages:** Claude cannot do anything that is not on the list. Works with both ways of reaching Claude. Each step is saved, so it can stop and
  continue. The loop can be tested without Claude.
- **Disadvantages:** Claude can only do what we thought of. We write the loop ourselves.

#### Option B: Claude runs the loop and calls tools
- **Advantages:** The usual way to build an agent. More flexible.
- **Disadvantages:** Limits and approvals must be guarded around every tool. The two ways of reaching Claude need different code. The conversation becomes part of the state, which
  makes continuing after a restart harder.

#### Option C: Claude Managed Agents (Anthropic runs the loop)
- **Advantages:** No loop to build. Made for long tasks.
- **Disadvantages:** In beta. Needs an API key, so your Claude sign-in would not work. The session, with your prompts and results, is kept at Anthropic until deleted.
  Its main strength, a cloud computer for files and commands, is not needed here.

#### Option D: Several specialized agents (planner, tester, critic)
- **Advantages:** A second reader could catch weak reasoning.
- **Disadvantages:** More cost and more ways to fail. There is one GPU and one line of work. The critic's job is already done by fixed rules (ADR-010).

### Q5: What needs your approval?

#### Option A: Every test, as today
- **Advantages:** Safest. No change to ADR-009.
- **Disadvantages:** You must stay at the screen. The agent saves little work.

#### Option B: One round of tests at a time (recommended as the default)
The agent proposes up to 4 tests with their predictions. You see all of them, remove any you do not want, and approve the rest with one click.
- **Advantages:** You still see every prediction before it runs. Few clicks.
- **Disadvantages:** It waits for you between rounds. It changes ADR-009, which has no "approve all".

#### Option C: The whole investigation, within its limits (recommended as a choice)
- **Advantages:** Can run while you are away. This is what the three safety fixes were for.
- **Disadvantages:** You see the predictions only afterwards, though they are still locked before each run. The PRD leaves the wider question, "which
  investigations can run without user approval", to Level 3 (DG 3.6). This would answer it early, for one investigation within fixed limits.

## Decision

### 1. Architecture

One orchestrator, part of the API. The app runs the loop and Claude picks from a list (Option A).

```text
question → setup (approve) → [ look at results → choose → run ] repeated → conclusion → report
```

- **A simple rule can replace Claude.** With "always take the highest-ranked test", the same loop works without Claude. It is used for testing, as a fallback
  if you do not want to send anything, and to measure whether Claude adds anything.
- **Model:** Claude Opus 5.6 at medium effort. The model that answered is saved with each step. Feature descriptions keep using their present model.

### 2. Setup

Claude turns the question into a proposal, which you can edit:
- the prompt, and the answer to explain (for example: "The capital of the state containing Dallas is", answer " Austin")
- model and settings, chosen from those that fit your GPU
- what would count as an answer to the question, written down before any test
- the limits

After approval these are locked. The agent cannot change them. If they turn out wrong, it says so and stops, and you start a new investigation.
If the model does not give the expected answer, the agent reports that first and asks how to go on.

### 3. What it can do

| Group | Actions | Permission |
|---|---|---|
| **Look** | Read saved graphs, circuits, features and their descriptions, earlier tests | Free |
| **Measure** (GPU, changes nothing in the model) | Run an approved prompt, build its graph, find a circuit, get suggested tests | Covered by the approved setup |
| **Describe** | Ask Claude for a feature description and test it, on public texts | Covered by the setup, at most 10 features |
| **Test** (changes model activity) | Run a suggested test, its half-strength run, the "raise it" and "other words" versions, or a check on several prompts | Needs approval, by round or for the investigation |
| **More prompts** | Propose other prompts for a check on several prompts | You always approve the prompts |
| **Talk** | Ask you a question; finish; say there is not enough information | Free |
| **Never** | Change a locked setup, limit, prediction or verdict; delete anything; confirm or correct a description as if it were a person; rent a GPU; load another model; read files; use the web | Not on the list at all |

Tests come only from the existing templates. Claude cannot write one of its own.

### 4. Limits

| Limit for one investigation | Default |
|---|---|
| Tests | 8 |
| GPU jobs | 60 |
| GPU time | 60 minutes |
| Prompts | 10 |
| Questions to Claude | 25, each at most about 20,000 tokens |

- You can change them in the setup, not while it runs. Reaching a limit ends the work with a report of what is known and what is still open.
- A test is only offered if all its runs still fit.
- **The last test is kept free** _(added 2026-12-27, Jack)_ if a test in the round could lead to a check on other prompts. If it does not, the next round may use it.
- **Cost of Claude:** with the API, about **$3** at today's list price if all 25 questions are used at full size (estimate, counting
  2,000 tokens per answer including Claude's thinking). Usually less. With your Claude
  sign-in it uses your plan instead.
- The 200 jobs per experiment stay as a second safety net.
- These numbers are a first guess, not measured.

### 5. State

Two new tables: `investigations` (question, setup, limits, status, conclusion) and `investigation_steps`, which only grows.

- Each step saves what Claude was shown, the list of choices, the choice and its reason, the model that answered, its usage, and the jobs it started.
- A choice is saved **before** it is carried out. After a restart, the agent first checks whether that action already started, so nothing runs twice.
- An investigation can be running, waiting for you, paused, stopped or finished. **Stop** also stops the running job and cancels the waiting ones.
- Everything it does is an ordinary experiment, visible in the normal screens and marked as started by the agent.

### 6. Failures and retries

| What happened | What the agent does |
|---|---|
| The worker cannot be reached | Waits up to 10 minutes, then pauses |
| The worker restarted during a job | Runs that job once more. If it happens again, pauses |
| Out of GPU memory, or does not fit | Does not retry. Pauses and shows the app's advice |
| Verdict "invalid experiment" | Does not repeat the same test. Counts it, and says so in the report |
| Claude's answer is unusable, or it declines | Asks once more, then pauses |
| Claude cannot be reached or a usage limit is hit | Pauses. You can continue later |
| **A prediction did not come true** | **Never retried. That is a result** |

### 7. Avoiding circles

- A test that has been run is never offered again. The app already recognises the same test, also when you ran it by hand.
- Each choice must name the open question it answers and what each outcome would change. This is saved and shown.
- At most 3 tests for one feature, and 1 circuit per prompt and answer.
- The agent must finish when no listed test could change the conclusion. The app makes it finish after 4 finished tests in a row without a "supported" or "partially supported".

### 8. Luck becomes a rule (required by ADR-010)

- The report always says how many tests were run and shows all of them, including the failed ones.
- **"Found on this prompt":** a test on the answer itself was supported. A supported link between two features ("A raises B") is only a lead
  (made stricter by Jack, 2026-12-27, after the check on the real model). The report adds the chance that at least one of that many tests passes by luck, for example "about 30% for
  8 single-feature tests, before the second run".
- **"Repeated":** only if the check on several prompts is also supported. Only this may be the main conclusion without a warning.
- Anything else is "a lead" or "no answer found". The app picks these words from the verdicts. Claude cannot.

### 9. An honest report

The PRD forbids invented results. The app enforces this, instead of asking Claude to behave:

- The app writes all numbers, features, verdicts and evidence levels itself, from saved data.
- Claude writes only the text between them. It refers to results by ID, for example [T3], and the app fills in the value with a link.
- **A text is rejected** if it contains a number, a feature or a result ID that is not in the data, or if a claim has no reference. Claude gets one more try. After that the
  part is left out, and the report says so.
- Claude's text is always marked "Written by Claude, not measured".
- Every report has a section "What we do not know", filled by the app from open questions, failed runs, unused limits and known weaknesses, such as descriptions that failed their test.
- **What this cannot catch:** a sentence with correct references but a wrong conclusion. That is why the main conclusion comes from the app's rules.

### 10. What is sent to Claude

- **New:** your question, the prompts of this investigation, the model's answers, a summary of the graph, feature descriptions and test results. Nothing from other experiments
  unless you allow it.
- The app says this and asks for your OK at the start of every investigation, before the question itself is sent.
- Each step shows the exact text that was sent.
- Opus 5.6 normally requires Anthropic to keep API data for 30 days. With a Claude sign-in, the terms of your plan apply.
- Example texts from the web can contain instructions. They are passed as data, and Claude can still only pick from the list.

### 11. Parallel work

No. There is one GPU, and each result should inform the next choice. Within a round, tests run one after another.

### 12. Reproducibility

- The setup, all choices and the versions of prompts, templates and models are saved.
- **Replay** runs the same saved choices again, without Claude, and compares the results.
- Asking the same question again may lead to other choices, because Claude does not always answer the same way. The report says so.

## Reasoning

- **Picking from a list** gives up some freedom but makes the most important PRD rules true by design: nothing invented, nothing unapproved, nothing unrecorded. We can measure
  later whether the list is too narrow.
- **The hard parts already exist.** Predictions, comparisons and verdicts are fixed rules. The agent adds the choice of what to test and the explanation, which are the parts where a mistake
  is visible and cheap.
- **Approval by round** keeps you looking at predictions before results, which was the purpose of ADR-009. The other protections do not depend on approval.

## Consequences

- **Changes ADR-009 decision 2** ("There is no approve all"), but only inside an investigation. Everywhere else it stays.
- **Changes ADR-007's limit** that only public texts go to Claude, but only for investigations and only after your OK.
- New: an investigation screen with the question, setup, live steps and Stop; two tables; the loop; a report.
- The agent can only be as good as the 7 kinds of test. Questions outside them, such as "why does it refuse?", will often end in "not enough information".
- It starts on Qwen3 0.6B, where everything has been checked.

**Build order**
1. Tables, the loop with the simple rule, limits, stop and continue. No Claude.
2. Investigation screen, approval by round, report.
3. Claude: setup, choosing, text, and the check on its text.
4. Running unattended.

**Before step 4:** a stop on a real GPU works, and ADR-010 Amendment 2 is checked on the real model. The agent relies on both.

**Check before calling it done** (limits fixed now, with the real model):
- 8 investigations, of which 2 have no good answer: one where the model gives a wrong answer, and one outside the kinds of test.
- Every number in the 8 reports matches the saved data, and every result has a link.
- Both without a good answer end in "not enough information" or "no answer found", not in a conclusion.
- One investigation is stopped and one is interrupted by a restart. Both leave nothing running, and no job runs twice.
- The same 8 with the simple rule instead of Claude. If Claude does not answer more of them, the app says so and uses the rule by default.

## Decided by Jack (2026-12-27)

1. **Sending prompts to Claude:** yes, for investigations only. The app asks before each one.
2. **Approval:** by round as the default. Running a whole investigation without approval becomes a choice, after the two real-model checks above.
3. **Limits:** 8 tests, 60 jobs, 60 minutes, 10 prompts and 25 questions to Claude.

## What is built (2026-12-27)

Steps 1 to 3 of the build order. Before the run on the real model (below), they were tested with a pretend model and a pretend Claude, which includes stopping the API after nearly every
saved step: no job ran twice.

- **The first steps are fixed.** The app runs the prompt, graph, circuit and suggestions itself, so Claude is only asked once there is a real choice.
- **Setup without Claude:** you fill in the prompt and answer yourself.
- **Two copies of the app on the same data:** only one drives the investigations.
- **After Stop,** a second run that was still due does not start by itself.
- **Checking numbers in Claude's text:** no digits and no number words at all outside a reference. This is stricter than decided, and simpler to check.

**Step 4, running unattended (2026-12-27)**
- **You choose it in the setup,** for one investigation. Approval by round stays preselected. Repeating an investigation goes back to approval by round.
- **What stays the same:** the limits, Stop, and the locked predictions. The app saves which version of each test was chosen before it runs, and a test that changed since then does not run.
- **Other prompts:** you can give 5 to 9 in the setup. Without them, it waits for you once a supported result could be checked on other prompts. It never uses prompts you did not approve.
- **It also waits** if the model does not give the answer you wanted to explain, and it pauses on the failures in decision 6.
- **Claude cannot turn it on,** and cannot ask you questions while it is on.
- The record and the report say that the tests were approved in advance.

**Not done yet**
- **Known gap:** if the API stops in the instant between the worker accepting a job and the API saving it, that job can run a second time.

## Checked on the real model (2026-12-27)

Qwen3 0.6B on a rented GPU. The app's own ranking chose the tests, and Claude was not used. Everything is in `experiments/results/agent_rule_qwen3-0.6b.json`.

| Question about | Tests | Conclusion |
|---|---|---|
| Tokyo → yen | 8 | Found on this prompt. Two checks on 5 other prompts did not confirm it |
| Italy → Rome | 8 | Found on this prompt |
| Portugal → Portuguese | 8 | Found on this prompt, only links between features |
| Michael Jordan → basketball | 8 | Found on this prompt, only links between features |
| Paris → France | 5 | Repeated on several prompts |
| hot → cold | 4 | No answer found |
| Dallas → Austin | 0 | Not enough information: the model gives another answer |
| Refusing harmful requests | 0 | Not enough information: the model gives another answer |

- **Reports:** the main measured change of all 25 tests that report one in points matches the raw results. The other tests were not compared this way. Every link inside the reports works.
- **Stop:** a running test ended 0.8 seconds after Stop, and nothing new started in the next 15 seconds.
- **Restart:** the API was stopped during a test and started again. The investigation went on by itself, and no job ran twice.
- **Not really tested:** a question outside the kinds of test. The refusal question ended earlier, because the model did not give the expected answer.
- **Found: "Found on this prompt" can say too much.** For Portugal and Michael Jordan, only tests of the kind "feature A raises feature B" were supported. No single feature was shown
  to be needed for the answer. Such a result does not answer the question. Jack decided on the same day that it only counts as "A lead, not an answer". The table shows the
  conclusions from before that change: with the new rule these two become leads, and the other six stay the same.
- **Fixed:** the conclusion said "not repeated on other prompts" even when a check on other prompts had been run and failed. It now says which check did not confirm it.

## Check with Claude (2026-12-27)

`experiments/check_agent.py` holds the plan, fixed before Claude is asked anything. The rule and Claude each start with an empty database and get the same questions, prompts,
criterion and limits. Only the choice of tests differs.

- **Claude is better** only if it answers more of the 6 questions that have an answer. A lead of one can be chance.
- **The 2 questions without a good answer** must stay unanswered. The refusal question now goes on with the answer the model gives, so it reaches the tests.
- Numbers, links and double jobs are checked again, and every sentence Claude writes is read against its results.
- One run of 8 questions is a small check: it can show that Claude is not clearly better, but not how much better it is.

**Result: Claude does not answer more, so the app's ranking stays the default.** The start screen says so.

| Question about | App's ranking | Claude |
|---|---|---|
| Tokyo → yen | Found on this prompt (8 tests) | Found on this prompt (6) |
| Italy → Rome | Found on this prompt (8) | Not enough information (6) |
| Portugal → Portuguese | A lead (8) | A lead (6) |
| Michael Jordan → basketball | A lead (8) | A lead (6) |
| Paris → France | Repeated on several prompts (5) | Repeated on several prompts (7) |
| hot → cold | No answer found (4) | No answer found (4) |
| Dallas → Austin (the model answers wrongly) | Not enough information (0) | Not enough information (0) |
| Refusing harmful requests (outside the tests) | A lead (8) | Not enough information (0) |
| **Answered, of the 6 that have an answer** | **3** | **2** |

- **The difference is one question.** For Italy, both found the same supported feature. Claude judged that this did not answer the question, because nothing showed what the feature stands
  for. So Claude was stricter there, not less able to find it.
- **Refusals:** Claude saw before any test that the prompt could not answer the question, and said why. The ranking spent 8 tests on it.
- **The limits held on both sides:** no answer to the 2 questions without a good one, all 48 checked numbers match, no dead links, no double jobs.
- **Claude's text:** all 62 sentences were read against the results by Claude Code, not by a person. None was wrong. One was incomplete: for Italy it gave one of the two
  reasons why the circuit was only partially supported.
- **Use:** 39 questions to Claude, none with an unusable answer, about 152,000 tokens in and 19,000 out.
- **Fixed:** a new feature description was not seen by the test planner and the reports until the app was restarted. In this check, that affected the report on Paris.
- **Missing from the list, added afterwards (Jack, 2026-12-27):** for Italy, Claude wanted to describe a tested feature and check it on other prompts. The app offered neither.
  A supported "acts mostly directly" test can now be checked on other prompts too, by the ranking as well. That check only tests whether the answer needs the feature there. Claude can now also have
  a feature described after a test of it was supported or partially supported. The 8 questions have not been run again with this.

## Unattended on the real model (2026-12-27)

Qwen3 0.6B on a rented GPU, tests chosen by the app's ranking, nothing sent to Claude. Each setup had 5 other prompts. Everything is in `experiments/results/agent_unattended.json`.

| Question about | Test limit | Tests | Conclusion |
|---|---|---|---|
| Italy → Rome | 8 (default) | 8 | Found on this prompt |
| Paris → France | 8 (default) | 5 | Repeated on several prompts (5 of 5) |
| Italy → Rome, again | 12 | 9 | Repeated on several prompts (5 of 5) |

- **Nothing was asked after the setup.** All 3 ran to a report. All 62 test jobs were created after the approval of their test was saved, and none ran twice. The 12 checked numbers match
  the raw results, and no link is dead.
- **Approving in advance changed no result:** all 21 tests that the same questions had before, with approval by round, gave the same numbers and verdicts.
- **First check on other prompts after an "acts mostly directly" test:** the feature L22:62435 is needed for the capitals of Spain, Egypt, Japan, Russia and Germany (8.7 to 21.8 points).
  It was compared with only 4 to 9 similar features there, instead of 10. Nothing shows yet what the feature stands for.
- **Found: the default limit can be too small.** For Italy, the supported test was among the last of the 8, so no test was left for the check on other prompts. That is why it was run
  again with 12. The higher limit was chosen after seeing the first result, so the third row shows that the step works, not how often the agent finds an answer.
- **Fixed afterwards (Jack, 2026-12-27):** the last test of the limit is now kept free (decision 4). Applied to the saved first Italy run, the second round has 3 tests instead of 4, with the
  supported one among them, so the 8th is left for the check. This was tested on the saved run and with the pretend model, not in a new run on the real model.

## Revisit If

- Claude's reasons often ask for something that is not on the list. Then add actions, or try Option B.
- Investigations usually hit a limit before they answer the question.
- Claude does no better than the simple rule.
- More than one GPU is available (parallel work).
- The several-prompts check is reached so rarely that nothing is ever "repeated".

## References

- **PRD sections:** Phase 2.5, Risk 6, §10.5.
- **Related ADRs:** ADR-005 Amendment 1 (stop, limit, queue), ADR-006 (gates), ADR-007 (what is sent to Claude), ADR-008 (circuits), ADR-009 (locked predictions, approval), ADR-010 (verdicts, luck).
- **Measurements:** `experiments/agent_spike.py`.
- **Claude:** [Opus 5.6](https://platform.claude.com/docs/en/models/opus-5-6/overview), [Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview), [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
