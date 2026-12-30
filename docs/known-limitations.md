# Known Limitations

What AI Model Debugger cannot do yet, or does only approximately, as of version 0.8.0 (Level 3, PRD Phase 3.7).
Each item says where the limitation is recorded, what it means for you, and, where there is one,
what would lift it. Nothing here is a bug report; these are known, accepted boundaries.

Sources are the decision records (ADRs) in
[PRD_and_Documentation/ADRs](../PRD_and_Documentation/ADRs/), the research notes in
[PRD_and_Documentation/Research](../PRD_and_Documentation/Research/), and the code.

ADR links used below:
[ADR-001](../PRD_and_Documentation/ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md) (models and execution) ·
[ADR-002](../PRD_and_Documentation/ADRs/ADR-002%20Feature%20Representation%20Strategy.md) (features) ·
[ADR-003](../PRD_and_Documentation/ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md) (attribution graphs) ·
[ADR-004](../PRD_and_Documentation/ADRs/ADR-004%20Intervention%20Semantics%20and%20Evidence.md) (interventions and evidence) ·
[ADR-005](../PRD_and_Documentation/ADRs/ADR-005%20Product%20Architecture%20and%20Modes.md) (product architecture and modes)

---

## 1. Scientific limitations

### 1.1 Transcoders only approximate the MLPs; error nodes hold what they miss

**Source:** ADR-002 (decision 4, "What the features don't explain is shown"; Option B disadvantages),
ADR-003 (Context, "Nodes").

Features come from per-layer transcoders, which are trained to imitate each MLP layer with a
sparse set of readable features. They don't imitate it perfectly. The difference between the real
MLP output and the transcoder's reconstruction is shown in every attribution graph as a grey
diamond **error node** at each layer and token. Per-layer transcoders leave larger error nodes than
cross-layer ones would.

- **What it means for you:** a graph is never the whole story. A large error node at a layer means
  much of that layer's computation is not described by any feature you can click. The app shows how
  much of what drives the outputs features explain (the replacement score): 38% to 41% on five
  prompts with Qwen3 0.6B. Graphs built before 2026-12-24 have no score until they are built again.
- **Our own set misses more than the published one** (Gemma 3 270M: replacement score 0.54 instead of 0.67), and in its first layer 90% of the features never fire (2026-12-30).
- **Features depend on the training.** When we trained the same three layers twice, only 8% to 11% of the features came back. For published sets we could not measure this. So a feature is a useful
  handle for a test, not proof that the model has this part.
- **What would lift it:** feature sets that miss less. A published set of cross-layer features did not (2.1).

### 1.2 Attribution edges are linear estimates, computed with attention frozen

**Source:** ADR-003 (Context, "A linearised local replacement model"; decision 2 and 6),
[DG-1.4 Early Intervention Evidence](../PRD_and_Documentation/Research/DG-1.4%20Early%20Intervention%20Evidence.md).

Every edge weight is circuit-tracer's estimate of a **direct effect** in a linearised replacement
model: attention patterns and LayerNorm scales are frozen at their values for this prompt, and
the MLPs are replaced by transcoders. It is not a measurement on the real model. Weights can be
compared only within one graph, not across graphs or prompts. Graphs explain only the **next
token after the prompt**, not later tokens of a generated continuation (ADR-003 decision 7).

- **What it means for you:** treat a strong edge as a hypothesis. The UI marks it "estimate" for
  that reason. The measured effect can be very different: zeroing the top 5 features by
  attribution moved p(" Paris") from 0.887 to 0.112 with attention frozen but only to 0.335 with
  attention free (DG-1.4).
- **What would lift it:** nothing removes this in Level 1. Test the edges you care about with an
  intervention (section 1.3). ADR-003 says to revisit the method if interventions regularly
  contradict strong edges.

### 1.3 Most verdicts are about one prompt only

**Source:** ADR-010; `src/aimd/api/verdicts.py`.

- **What it means for you:** "Supported" means "on this prompt". It never says a feature *is* the cause, or the only
  route (ADR-004, "Overlapping pathways").
- **Several prompts:** a supported test of one feature can be repeated on 5 to 10 prompts you pick. You choose them, so the
  result depends on whether they really ask the same kind of question. Circuits and pairs cannot be repeated this way.
- **Whole circuits** reach "partially supported" at most, because their comparison sets match only loosely.
- **Swapping in another prompt's circuit** is compared with 10 random sets of other active features from that same prompt. They match
  the circuit only loosely, so it is "partially supported" at most (ADR-010 Amendment 2). This comparison is still weak:
  in 9 swaps on the real model, none of the 90 random sets raised the answer by 5 points.
- **Older swaps marked "supported"** were compared with the circuits of 10 other prompts. That was too easy: in 12 swaps, none of
  the 120 other circuits moved the answer by more than 0.3 points.
- **Several prompts:** each extra prompt needs 4 similar features to compare with. A check on new prompts did not confirm that number:
  6.5% of random features passed the first test, above the limit of 5% set beforehand. After the change in the next point it was 1.9%, on 12 other prompts.
- **Many comparisons in tests approved before 2026-12-29 were easy to beat.** About 4 of 5 were switched off at another word than the tested one,
  and there they hardly ever move the answer. The report shows how many were at the tested word. Those tests keep their verdict.
- **The strongest effects may have nothing to compare with.** New tests compare only at the tested word, in the same layer or up to 2 layers away, with a
  similar strength (ADR-010 Amendment 4). On Qwen3 0.6B, 1.8% of random features passed the first test, but 18 of 110 tests had fewer than 5 comparisons.
  Those cannot be "supported", even at -69 points. "Similar" is about how large the change is, not about what the feature stands for.
- **"Not supported" on several prompts means "not shown".** A prompt counts as "no" as soon as anything measured rules it out: also when the answer fell enough but one comparison did as much, or it fell enough in
  only one attention mode (ADR-010 Amendment 5). Tests on several prompts approved before that keep their verdict, which can be "inconclusive" or "partially supported" where the new rules say "not supported".
- **Comparison features can matter themselves.** The 10 features the graph rates highest are therefore left out of the comparison.
  So "supported" does not show that a feature matters more than its strongest neighbours, and it relies on the graph's estimate.
  Others that matter can still be in the comparison, and then a real effect can end as "partially supported".
- **Provisional cut-offs:** 5 comparisons at the tested word, 2 layers up or down, strength within 50%, a quarter of the effect at half strength, 3 points for "compatible with adding up", 3 controls for "fragile
  prompt" and 4 of 5 prompts are first guesses, not measured.
- **Older results** have no verdict, and keep the evidence level they were saved with.
- **What would lift it:** many more tested examples, and better comparison sets for circuits.

### 1.4 Evidence thresholds were set on one small model and checked on one published example

**Source:** ADR-004 decision 7 ("Thresholds are provisional"); constants `DELTA_THRESHOLD = 0.05`,
`KL_THRESHOLD = 0.01`, `CONTROLS_REQUIRED = 10` in `src/aimd/api/intervention_routes.py`.

The cut-offs (target probability change 0.05, KL 0.01, beat all comparisons) were set from
runs on Qwen3 0.6B. On 2026-12-26 they were checked on Gemma 2 2B with the published Dallas → Austin
example and sorted its known effects correctly ([Level 1 Validation](../PRD_and_Documentation/Research/Level%201%20Validation.md)).
That is one prompt.

- **What it means for you:** a result just above or below a threshold is borderline. Read the
  numbers and the reasons each result gives, not just the level.
- A single feature often scores level 0 even when its group matters (11 of 18 in that check).
- **What would lift it:** checks on more prompts with known answers.

### 1.5 Comparisons may come from neighbouring layers, and in older results from other tokens

**Source:** ADR-010 Amendment 4 (2026-12-29); before that ADR-004 Amendment 1 (2026-12-15).

For level 2, an effect must beat at least 5 similar features at the same token. These transcoders are sparse (a median of 9 active
features per layer and token on the Tokyo prompt), so the same layer alone rarely has 5. Up to 2 layers above or below are therefore used
too, nearest first, with a similar strength (activation times the length of the feature's output direction, within ±50%).

- **What it means for you:** a feature 2 layers away is less alike than one in the same layer. If fewer than 5 can be found, the result
  cannot reach level 2 and `controls_note` says why. Results from before 2026-12-29 used the same layer, but mostly other tokens,
  where a change often does nothing.
- **What would lift it:** a feature set with more active features per token.

### 1.6 Feature descriptions are suggestions, and their test is coarse

**Source:** ADR-002 decision 4; ADR-007; `src/aimd/dictionary/evidence.py`; [feature-dictionary.md](feature-dictionary.md).

Descriptions are generated by Claude from a feature's top example texts in a public corpus
(`NeelNanda/pile-10k`). Each carries a confidence of low, medium or high, which is Claude's own
judgement, not a measured accuracy. Since Phase 2.1 a description can be tested on texts it was not
written from, but only when you ask, and the test has limits: it can't tell two similar descriptions
apart, it uses Claude to judge Claude, and a status can change with the choice of test texts (about
1 time in 5 on 30 features), so read the score too. Features that matter most in graphs are often
broad and score lower.

- **What it means for you:** a description is a starting point. The example texts and numbers
  next to it are the evidence. The app warns about features that fire on more than 1% of tokens
  (likely to mean several things) or fewer than 5 times (too little evidence).
- **Search by meaning** only finds features that already have a description, 36 so far, and can
  show unrelated ones for vague questions.
- **What would lift it:** testing on more texts per feature, and interventions, which test
  what a feature does and not only where it fires.

### 1.7 Most work so far is on Qwen3 0.6B

**Source:** ADR-001 (decision 1–2, Amendment 1);
[Level 1 Validation](../PRD_and_Documentation/Research/Level%201%20Validation.md).

The proof of concept, the circuits, the suggested experiments and the feature descriptions all come from
**Qwen3 0.6B**, the *development* model, chosen because it fits a 6 GB GPU. It does not answer the Dallas
prompt, so its worked example is Tokyo → yen.

On 2026-12-26 the manual workflow and the published Dallas → Texas → Austin example ran on **Gemma 2 2B**
on a rented GPU, and matched the published numbers within 2 points.

- **What it means for you:** the match shows the app runs this published method correctly on one prompt.
  It is not independent proof of the published explanation. One of its six interventions ("capital") only
  changes the answer when attention is held fixed. Development-model results must still not be presented as
  reproducing it (PRD §15).
- **One investigation by the app itself ran on Gemma** (2026-12-28, Dallas → Austin). Its circuit held 7 of the 18 published features, and a test of one of them was supported.
  Nothing more was tried there: no other question, no newer rules (ADR-010 Amendments 4 and 5), no feature dictionary.
- **Since 2026-12-30** five models have passed the app's own checks, and the final test ran on three of them (1.11). Circuits alone, planted changes and feature descriptions were
  still tried on one or two models only.
- **What would lift it:** more published examples and more questions on the other models.

### 1.8 Results are per prompt

**Source:** ADR-004 Option B ("a single prompt still does not generalise"), decision 7;
PoC Demo caveats.

Every graph, intervention and evidence level describes one prompt. Feature groups for
interventions are often chosen by hand from the graph, and other groupings can give different
numbers (PoC Demo caveats). Interventions apply only at prompt tokens, never at generated tokens
(ADR-004 decision 4).

- **What it means for you:** a finding on one prompt is a case study. To argue for a general
  mechanism you need to repeat it on many prompts. The app can repeat a supported test of one feature on 5 to 10 prompts (section 1.3), not a circuit or a pair.
- **What would lift it:** the same check for circuits and pairs, on more prompts.

---

### 1.9 Circuits carry a small share, and few have been tested

**Source:** ADR-008; ADR-004 Amendment 2.

- **Small share:** 20 features carry 9% to 17% of the influence features can explain, on graphs where
  features cannot explain about 60% of the output.
- **Not the best possible set:** features are ranked one by one, so another set of 20 can carry slightly more.
- **Weaker controls:** a whole circuit is compared with random sets that match it only loosely. The result shows how closely.
- **Tests so far:** in the last two sets of questions, 18 circuits were tested on Qwen3 0.6B: 16 "partially supported", the most a circuit can reach, 1 not supported and 1 without
  a clear result. No alternative circuit has been tested, so another set might pass too.
- **Small circuits are not enough by themselves.** 18 circuits were tested alone on Qwen3 0.6B (2026-12-30, `experiments/results/well_tested.json`): 10 were needed, none was
  enough. With every other feature off, the answer is gone. The 200 highest-ranked features bring back nothing, 500 bring back at least half in 11 of 18, and 1,000 do in all 18,
  out of 2,649 to 4,096 in the graph. So no circuit was "well tested", and at the sizes the app shows, probably none will be. None of 20 random sets was either.
- **What it means for you:** treat a circuit as a list of candidates to test, not as an explanation. Passing the test
  shows its features are needed for that answer, not that they are the whole mechanism.
- **What would lift it:** tests on many more prompts and models or feature sets with higher
  replacement scores.

### 1.10 Suggested experiments are guesses, and most tests of one feature fail

**Source:** ADR-009.

- **Guesses:** suggestions come from the attribution graph, which is an estimate. A test of a single feature will
  probably fail.
- **Passing by chance:** the more ideas you test, the more pass by luck. The panel counts failures with passes, but
  does not correct the evidence levels for it.
- **How often they come true:** in the last two sets of questions on Qwen3 0.6B, 11 of 57 single features, 9 of 30 "direct" tests, 6 of 26 pairs and 23 of 31
  "A affects B" tests were supported. In the final test on three models (2026-12-30): 20 of 140 single features, 7 of 60 "direct" tests, 3 of 65 pairs and 51 of 78 "A affects B" tests.
- **"Direct" has a gap:** at most 19 later features are held at their normal values. Routes the graph does not show stay open.
- **Few sufficiency tests:** whether features are enough to cause an answer is only tested by swapping a whole circuit between
  two prompts of the same shape.
- **What would lift it:** many more finished experiments.

### 1.11 What the app finds by itself seldom holds on other prompts, and Claude did not do better than the app's ranking

**Source:** ADR-011; ADR-013; `experiments/results/level2_new2_reading.md` and `level2_new3_reading.md`; `agent_check_rule.json`, `agent_check_claude.json`, `agent_unattended.json`.

- **How often it finds an answer:** in the final test (2026-12-30, 50 new questions, chosen by a fixed rule), 19 of 40 ended with "found" or better: 7 of 13 on Qwen3 0.6B, 5 of 14 on Gemma 3 1B,
  7 of 13 on Llama 3.2 1B. None of the 10 that must not be answered was. Of 14 checks on other prompts only 3 held, so a finding is usually about one prompt.
- **Earlier sets looked better:** 13 of 16 on Qwen3 0.6B and 6 of 8 on Gemma 3 1B. Those questions were picked by hand and few. Expect about half.
- **What a found feature stands for is often unknown.** Most have no description, and the app does not test whether the feature has to do with the meaning of your question.
- **No person has judged the reports.** Claude read them next to the raw results. The limit "no sentence says more than the results show" passed on the sixth try, after corrections. Whether
  the reports are clear and useful, and whether the app saves work, was not measured.
- **Features that did more can go unmentioned.** "Larger than all comparisons" is about the comparisons of that test. Another test in the same report may show a stronger feature.
- **Questions about refusing or behaviour do not fit well.** The app explains one next word, not a decision.
- **With Claude or the ranking:** 8 questions on Qwen3 0.6B, once with each. Of the 6 that have an answer, the app's ranking answered 3 and Claude 2. Neither claimed an
  answer to the other 2. This is a small check: it does not show that Claude is worse.
- **It only knows this app's kinds of test.** Questions outside them, such as "why does it refuse?", will often end in "not enough information".
- **Claude's text can still be wrong.** The app checks that every sentence points to a real result and contains no number of its own. It cannot
  check that the sentence follows from that result. The conclusion itself comes from fixed rules.
- **Changed since that check:** a supported "acts mostly directly" test can now be checked on other prompts, and Claude can have a tested feature described. Whether
  this leads to more answers has not been measured.
- **Running without asking you** was used for all the questions above, with the app's ranking. Never with Claude.
- **A result can still come too late to be checked on other prompts.** The app keeps the last test free for that check, but if nothing was supported by then, it uses that test for
  something else. You can raise the limit of 8 tests in the setup.
- **What would lift it:** more questions, other models, and people who judge the reports.

### 1.12 Competing explanations are only compared with each other

**Source:** [ADR-019](../PRD_and_Documentation/ADRs/ADR-019%20Autonomous%20Research.md); `src/aimd/api/rivals.py`.

- **"Favoured" is not "true".** It means: better than the one or two others that were named, by tests on which they disagree. An explanation nobody named may fit better still.
- **The explanations are read as exclusive.** "It depends on this word" also claims that the other named words are not needed. If two causes work together, the result is
  "none of these" or "the results contradict each other".
- **It often cannot decide.** In 20 models with a planted rule, no wrong explanation was favoured, but the right one only 2 times (2026-12-30, `experiments/results/planted.json`). Replacing the right word changed the
  answer in all 20, but switching off its features did in only 3. The features were made before the rule was trained in. So expect less from the features when a model was trained further.
- **Changing a word changes the text.** If the new word does not fit, the model may answer differently for that reason alone. Other prompts of the same form help.
- **Not built:** Claude as a second reader of the result, and questions about several models at once.

### 1.13 Comparing models and versions shows likeness, not sameness

**Source:** [ADR-017](../PRD_and_Documentation/ADRs/ADR-017%20Cross-Model%20Comparison.md), [ADR-018](../PRD_and_Documentation/ADRs/ADR-018%20Model%20Monitoring.md).

- **"No match found"** is about these two feature sets and these texts. It does not mean that the other model lacks something. Even two feature sets for one model share only part of their features.
- **No two features of different models could be shown to do the same.** In a comparison of Qwen3 0.6B, Gemma 3 1B and Llama 3.2 1B on 20 easy prompts, 23% to 35% of the features had a partner that fires alike,
  about as many as between two feature sets of one model (28%). Of 218 such pairs, 0 had the same tested role (2026-12-30, `experiments/results/compare_facts.json`). Most features do not fire
  on most prompts of the same kind, and one feature alone seldom changes an answer. This does not show that the models work differently.
- **"Which words matter" depends on the feature set.** It switches off what the graph finds at a word, not the word itself.
- **An alarm is a change, not a fault.** That a feature changed on the same prompt as the answer does not make it the cause.
- **The features were made for the old version.** If they fit the new one clearly worse, the app calls every change uncertain.
- **A change can be missed.** In a check with 10 different changes that we planted in Qwen3 0.6B, 8 were among the first 10 alarms and 2 raised no alarm (2026-12-30). A model against itself, or rounded
  to half precision, raised none in 20 lists.
- **Not live:** both comparisons are commands that you start. The app can compare a new version, but not yet run its other tests on it.

## 2. Models and hardware

### 2.1 Only models of described families can be used, and only with a feature set

**Source:** [ADR-014](../PRD_and_Documentation/ADRs/ADR-014%20Model%20Abstraction.md); `config/models.yaml`; `src/aimd/families.py`.

The registry lists Qwen3 0.6B, Llama 3.2 1B, Gemma 3 270M and 1B, and Gemma 2 2B. Any other model or feature set is rejected before a job runs.

- **What it means for you:** you can't load your own model from the screen. A developer can add one ([architecture.md](architecture.md#9-adding-a-model)); it must pass five checks first.
- **"Checked" says that the app computes the model correctly** and that luck seldom passes as a result. It does not say that the features explain the model well.
- **Only features that belong to one layer.** Sets that write to several layers at once (cross-layer) are refused. A published one explained no more than the per-layer set on
  10 prompts with Gemma 2 2B (69.5% against 69.6%).
- **What would lift it:** training a feature set for the model you want (ADR-015), which was tried only for one small model.

### 2.2 Qwen3 0.6B needs lazy transcoder loading on a 6 GB GPU

**Source:** ADR-001 decision 2, Pending Evidence, observations 1 and 7.

The Qwen3 0.6B transcoders are 18.8 GB (163,840 features × 28 layers). Held in memory they need
about 22 GB, so on a 6 GB card the encoders and decoders must be read from disk on demand ("lazy"
loading). The UI turns both on by default (`frontend/src/logic.ts`). The first download from
Hugging Face is about 20 GB ([user-guide.md](user-guide.md)).

- **What it means for you:** it works, but disk reads dominate some steps, notably the
  "attention fixed" intervention pass (about 25 s) and the first load. An SSD helps. On Windows
  the NVIDIA driver can spill GPU memory into system RAM, which makes a run very slow instead of
  failing (ADR-001 observation 2).
- **Main memory:** loading the model takes about 2 GB of free RAM at its peak on top of the worker's own 1 GB. With
  less, Windows starts swapping. Testing a circuit of 20 features takes 2 to 5 minutes.
- **What would lift it:** a GPU with more memory; ADR-001 also suggests an SSD-resident transcoder
  cache.

### 2.3 Gemma 2 2B does not fit the RTX 2060 and needs a rented 16–24 GB GPU

**Source:** ADR-001 (Context, decision 3, Pending Evidence, "Revisit If");
`experiments/results/gemma_run.log`; [cloud-worker.md](cloud-worker.md).

Gemma 2 2B with its transcoders is estimated at about 9 GB in fp16 before activations. With CPU
offload on the RTX 2060 it crashed while loading, twice.

- **The fit check** was too optimistic for Gemma and is corrected: it now estimates 14.8 to 15.0 GB, and 14.5 GB were measured on the L4 (2026-12-30).
- **What it means for you:** the reference model can only be used through a worker on a rented
  GPU of 16–24 GB, which costs money per session. Batch the runs (cloud-worker.md).
- **What would lift it:** a local GPU with at least 16 GB.

### 2.4 Llama 3.2 1B and the Gemma models need a license

**Source:** `gated: true` in `config/models.yaml`; `config/model_checks.json`.

Llama 3.2 1B and all Gemma models require accepting a license on Hugging Face and logging in with your own token.

- **What it means for you:** expect a gated-model error until you have access.
- **Llama 3.2 1B passed the five checks** (2026-12-30) and needs 7.6 GB of GPU memory, so it does not fit a 6 GB GPU. In the final test it answered 7 of 13 questions (1.11).

### 2.5 Attention heads are tested only one feature at a time

**Source:** ADR-001 decision 5; [ADR-016](../PRD_and_Documentation/ADRs/ADR-016%20Advanced%20Circuits.md) decision 4.

The activation inspector shows what the attention block as a whole writes, not which head attends where. The test "Attention heads" shows which heads carry one
feature's effect to the answer, and holds the strongest ones fixed in the real model.

- **What it means for you:** a head can only be found this way if it carries a feature that you ask about. Why a head attends to a word is not explained.

### 2.6 One GPU worker at a time, one job at a time

**Source:** ADR-001 decision 3; ADR-005 decisions 2 and 6; `src/aimd/worker/service.py`.

The API talks to a single worker address. The worker keeps one model loaded and runs jobs one at
a time from an in-memory queue. A job that asks for a different model or settings makes the
worker unload and reload.

- **What it means for you:** a long job (an attribution graph, an intervention with controls)
  blocks the next one. Switching between models costs a full reload each time.
- **What would lift it:** ADR-005 says to revisit this when more than one GPU worker is needed at
  the same time (a real job queue).

---

## 3. Product limitations

### 3.1 Single user, no accounts, SQLite

**Source:** ADR-005 decisions 3–4 and "Revisit If"; ADR-012.

Everything lives in a SQLite file on the machine that runs the API. There are no accounts. You share a
project by sending a project file. Two people cannot work in one project at the same time, and two changed
copies cannot be merged.

- **What it means for you:** run one instance per person. Don't put the API on a network others
  can reach; nothing restricts who can read or delete experiments.
- **Opened files:** a checksum shows that a file is undamaged, not that its results are true. Repeat its
  investigations to check them. Repeating on another kind of GPU has been checked with one
  investigation on an L4 and an RTX 2060 (9 tests) and three on an L4 and a V100 (29 tests), all with the same verdicts and the same library versions. Other library versions were not tried.
- **Full graphs are not in a project file.** Finding circuits or tests in an opened experiment needs the graph again.
- **What would lift it:** a second person who needs the same project at the same time (ADR-005: accounts,
  PostgreSQL, a durable queue).

### 3.2 Stopping a job and restarting the worker have limits

**Source:** ADR-005 Amendment 1; `stoppable` in `src/aimd/worker/runtime.py`; `JobFolder` and
`JobManager` in `src/aimd/worker/service.py`; `_check_room` in `src/aimd/api/app.py`.

**Stop** ends a running job at its next check, normally within a second or two. Loading a model can't
be interrupted: the job stops when loading is done. Queued jobs and finished results survive a restart
of the worker. The job that was running does not: it is marked failed and is not repeated by itself,
because it may be what stopped the worker. One experiment can start at most 200 jobs.

- **Tested on a real GPU:** once, on Qwen3 0.6B (2026-12-27): a running test ended 0.8 seconds after Stop.
  Stopping while a graph is built was not tried there. Both were tested with the real graph and intervention
  code on a very small model on the processor (stopped at many points; the model gave exactly the same
  numbers afterwards), and in the app with the pretend model.
- **What it means for you:** after a restart, run only the interrupted job again. If an experiment
  reaches its limit, continue in a new one or raise `AIMD_MAX_JOBS_PER_EXPERIMENT`. On a rented GPU the
  saved queue is deleted with the machine.
- **What would lift it:** several workers at once would need a shared queue (ADR-005 defers
  Redis/Celery to Phase 2.6).

### 3.3 Delete can't remove files on a remote worker

**Source:** `src/aimd/api/experiment_routes.py` (`worker_files`, `delete_experiment`);
[api-spec.md](api-spec.md#experiment-data-delete-report-export-adr-005-decision-3-prd-104-105).

Deleting an experiment removes its database rows and saved results, and the worker's files for it
(activation captures, full graphs) **only when they are inside the API's local data folder**
(`AIMD_DATA_DIR`). An experiment with a queued or running job can't be deleted.

- **What it means for you:** with a worker on a rented GPU, its activation Parquet files and
  `.pt` graphs stay on that machine. Delete them there, or delete the rented volume. The same
  applies to exports: activation captures can be included only when the file is local.

### 3.4 The report only includes saved results

**Source:** ADR-005 ("Built by the API from saved results only"); `src/aimd/api/report.py`
(`LIMITATIONS`); `src/aimd/api/experiment_routes.py`.

The report and the export are built from what the experiment saved. Nothing is re-run. Before
building one, the API tries to fetch any finished results it has not saved yet; if the worker
can't be reached (or has restarted), those jobs are listed as "not fetched" and left out.

- **What it means for you:** a report never claims more than the experiment produced, but it can
  be incomplete if the worker went away before results were opened. Open each result in the app
  before exporting if in doubt.

### 3.5 Descriptions and investigations with Claude send data to Anthropic

**Source:** `src/aimd/api/dictionary_routes.py` (module note); `src/aimd/dictionary/label.py`;
[feature-dictionary.md](feature-dictionary.md).

**Describe with Claude** (and the bulk labelling command) sends the feature's top example texts
from the public Pile-10k corpus to Anthropic, through the Claude Code CLI or the Anthropic API
(`AIMD_LABELER`). Your prompts are not sent. Each call takes 10–60 s (ADR-005) and counts against your Claude
plan or API usage.

**Investigations with Claude** (ADR-011) send more: your question, the prompts of that investigation, the model's answers, a summary of the graph,
feature descriptions and test results. The app asks before each investigation and shows the exact text afterwards. Prompts of your other
experiments are only sent if you allow it. Nothing else in the app sends data off the machine.

- **What it means for you:** if you can't send any data to an external service, don't use either; every
  other feature works without them, and investigations also run without Claude.

### 3.6 Desktop-first; phones are not supported

**Source:** ADR-005 ("Responsive layout").

The interface is designed for widths of 1280 px and up and is usable down to 1024 px. Below that
the experiment list becomes a menu and panels stack.

- **What it means for you:** use a desktop or laptop browser. Phones are not a target.

### 3.7 The worker has no authentication

**Source:** `src/aimd/worker/server.py` (no authentication on any route);
`docker/worker/Dockerfile` (`CMD` binds `0.0.0.0:8001`).

Anyone who can reach the worker's port can submit jobs and read results. Locally it listens on
`127.0.0.1` by default. The Docker image listens on all interfaces.

- **What it means for you:** on a rented GPU, don't expose port 8001 to the internet. Reach it
  through a private network or a tunnel.

---

## 4. Performance

Typical job times on the development setup: Qwen3 0.6B, fp32, lazy transcoders, RTX 2060 (6 GB).
A short prompt (about 12 tokens) such as the Tokyo → yen example. Times grow with prompt length
and, for graphs, with the number of active features.

| Step | Typical time | Notes and sources |
|---|---|---|
| First model load | ~70 s | Reads the transcoders from disk. ADR-001 measured 161 s with a cold disk cache. Later jobs reuse the loaded model |
| Generate | ~3 s | |
| Capture activations | ~1 s | |
| Feature extraction | ~28 s | All layers |
| Attribution graph | ~35 s warm, up to 1–3 min | ADR-001: 33 s for 11 tokens; ADR-005 and the user guide: 1–3 min |
| Intervention, both attention modes + 10 controls | ~40–90 s | The "attention fixed" pass is about 25 s on its own (ADR-004). DG-1.4 update: 60–85 s for one feature. Capturing changed features costs more the earlier the intervened layer |
| Reproduce an intervention | ~30 s | |
| Describe a feature with Claude | 10–60 s | Not GPU work (ADR-005) |
| Build the feature dictionary | ~40 min, ~300 MB | One-off, per transcoder set ([feature-dictionary.md](feature-dictionary.md)) |
| Peak GPU memory | ~4 GB | ADR-001: 4.12 GB for the full pipeline |

- **What it means for you:** most steps finish within a couple of minutes, and the UI shows
  progress while they run. Because the worker runs one job at a time (section 2.6), queue long jobs
  deliberately.
- These numbers are for the development model. Gemma 2 2B on a rented L4 took about 27 s per prompt for
  the whole workflow, with a 14.3 GB peak.

A fuller benchmark table, produced by `experiments/validate_level1.py` through the public API,
will be in `experiments/results/level1_validation_qwen3-0.6b.json`.
