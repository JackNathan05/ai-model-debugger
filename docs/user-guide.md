# User Guide

This guide covers running AI Model Debugger and a first investigation with it. It walks
through a worked example: how Qwen3 0.6B answers *"Fact: the currency of the country
containing Tokyo is the"* with " yen".

You don't need to read any code. Every step below happens in the browser.

## 1. Start it

You need Python 3.11, Node 22 and an NVIDIA GPU with at least 6 GB of memory. Without a GPU,
see "Trying it without a GPU" below. Install once, from the repository folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r docker/worker/requirements.txt
pip install -e ".[dev]"
npm --prefix frontend ci
npm --prefix frontend run build      # builds the web interface the API serves
```

Then start two programs, each in its own terminal:

```bash
python -m aimd.worker --host 127.0.0.1 --port 8001   # runs the model on the GPU
python -m aimd.api --host 127.0.0.1 --port 8000      # stores experiments, serves the interface
```

Open **http://localhost:8000**. The dot at the top right turns green ("GPU worker online") when
the worker is reachable.

The first run downloads the model and its transcoders from Hugging Face, about 20 GB. After
that they load from disk.

**Using a rented GPU instead:** run the published worker image on the rented machine, then
point the API at it. See [cloud-worker.md](cloud-worker.md).

**Trying it without a GPU:** `npm --prefix frontend run dev:mock` opens the interface at
http://localhost:5173 with made-up data. Every screen works, but the numbers are not from a
real model.

## 2. The screen

- **Left:** the open project with its investigations and experiments, newest first, and a search box. Click one
  to reopen it exactly as you left it. See section 5 for projects.
- **Investigations** (button on the left): let the app work on a question. See section 4.
- **Right:** the open experiment, top to bottom:
  1. **Prompt & Output**: the prompt, settings and the model's answer.
  2. **Activation inspector**: which features fire at each token and layer.
  3. **Feature explorer**: one feature in detail: example texts, how often it fires, a
     description.
  4. **Attribution graph**: which features push the model toward a chosen output token.
  5. **Intervention laboratory**: change features and measure what happens.
  6. **Research record** and **Notes**: your hypothesis, what the evidence showed, and your own notes.
  7. **This experiment**: download a report, export the data, or delete the experiment.

Every **?** explains the term next to it.

### Exploration and Research modes

The switch at the top right changes how much detail the screen shows. Both modes show the same
experiment, the same results and the same numbers. Switching never re-runs anything, and your
selection stays where it was.

- **Exploration** (the default on a first visit):
  - Features are shown by their Claude-written name, when they have one, with a plain
    strength word (strong / moderate / weak) next to the number.
  - The graph starts with only its strongest connections.
  - Interventions offer Suppress, with the recommended settings.
  - Results lead with a plain summary.
  - A **What next?** strip at the top ticks off the 8 steps of an investigation; click a step
    to jump to it.
  - Advanced controls are under **More options**.
- **Research**: every ID, number, setting and table, expanded.

Some things are shown in both modes, because they say how far a result can be trusted:
- Evidence levels and their caveats.
- Out-of-range warnings.
- The "Claude-written, not verified" mark on descriptions.
- A coloured tag on each panel saying what kind of evidence it holds:
  - *Measured*
  - *Extracted feature (transcoder)*
  - *Estimated attribution*
  - *Generated description (Claude)*
  - *Observed through intervention*

## 3. Walkthrough: Tokyo → yen

The question: does the model go through "Japan" on the way from "Tokyo" to "yen", even
though "Japan" is never written in the prompt?

1. **Load a model and submit a prompt.** Click **+ New experiment**. Keep the model
   *Qwen3 0.6B* and the transcoder set *qwen3-0.6b-plt-lowl0*. The memory check shows whether
   they fit your GPU. Type the prompt, give it a title, and click **Run**. The output shows
   " yen" as the most likely next token, at about 51%.
2. **Inspect the internal features.** In the activation inspector, click **Capture
   activations** (a few seconds), then pick the token " Tokyo" (position 9). The feature
   explorer lists the features active there, strongest first. Click one to see it in detail.
3. **Build an attribution graph.** In the attribution graph panel, choose " yen" as the
   target and click **Build attribution graph**. It takes 1–3 minutes on an RTX 2060. The graph shows
   features as nodes, with the output token at the top. Thicker edges mean larger estimated
   contributions.
4. **Investigate a feature.** Click a node, for example L16:139039 at " Tokyo". Its example
   texts are about Japan and Tokyo. **Describe with Claude** writes a short description from
   those examples. It is marked as Claude-written: a suggestion, not a fact. **Test** checks it on
   texts it was not written from, and you can confirm, correct or reject it.
5. **Intervene.** In the feature's **Intervene** section, choose **Suppress** and **Add to
   group**. Scale, set and patch are under **More options**, or in Research mode. Do the same for L17:109547 and L16:121007 at " Tokyo", and L21:136683 at the last
   token. In the intervention laboratory, click **Run the group**. It takes about a minute
   and a half.
6. **Compare the results.** " yen" drops from 51% to about 17% with attention fixed, and to
   about 23% with attention free. If the effect is larger than all its
   comparisons (up to 10 similar features at the same word), the result gets **Evidence 2**. Tick two runs in
   the history to compare them side by side.
7. **Save the experiment.** Everything is saved as you go. In the research record, write
   your hypothesis ("Tokyo → Japan → yen") and set its status. **Supported** becomes
   available once an intervention reaches evidence level 2.

## 4. Reading the results

- **Measured vs estimated:**
  - The output probabilities and activations are *measured*: read directly from the model.
  - Features are *extracted* by the transcoder, an approximation of the model's layer.
  - Attribution edges are *estimates* of influence.
  - Only interventions *test* a claim.
  - Reports tag every section with which of these it is.
- **Attention fixed and attention free:**
  - *Fixed* keeps the attention patterns from the original run, so it mostly measures the
    direct effect.
  - *Free* lets the rest of the model react.
  - When the free effect is smaller, other parts of the model are compensating.
- **Evidence levels:**

  | Level | Meaning |
  |---|---|
  | 0 | No measurable effect |
  | 1 | Changes the output on this prompt |
  | 2 | Larger than all its comparisons (at least 5 similar features at the same word), and not against the direction the graph predicts |
  | 3 | Robust across many prompts (not assessed yet) |

  Each result also says why it got its level. A result marked **out of range** pushed a feature
  far beyond any value it reaches in normal text, so treat it with care.
- **Reproduce** re-runs a saved intervention with exactly the same settings and checks that
  the numbers match.

### Circuits

A **candidate circuit** is a small set of features that carries much of the influence on one output token.
Build an attribution graph first, then use the **Circuits** panel below it:

1. Choose the output token and click **Find circuit**. It takes a few seconds and does not use the GPU.
2. Read the three numbers at the top. A circuit usually carries only 9% to 17% of what features can
   explain, and features cannot explain about 60% of the output at all.
3. Click a box to see it in the graph. **Show in graph** highlights the whole circuit.
4. **Find an alternative** looks for another circuit that uses none of the same features.
5. **Test this circuit** switches all its features off in the real model and compares the effect with 10 random
   sets. Only evidence level 2 makes it a *tested* circuit, and even then it is not the only one.
6. **Compare with other circuits** shows which features two circuits share, and which repeat across prompts.

**Stronger tests** ask more than "is it needed?". Each runs on the real model:

| Test | Question | Limit, fixed in advance |
|---|---|---|
| Alone | Is the circuit enough? Every other active feature is switched off | It keeps at least half of what all features give the answer, and more than each of 10 random sets |
| Other prompts | Does it hold on 5 or more prompts of the same kind? | On at least 4 of 5 |
| Together | Do two groups do more, or less, together than apart? | A difference of at least 3 points, larger than with 10 random pairs |
| Attention heads | Which heads carry a feature's effect to the answer? | A head counts only if holding it changes the effect, not because the graph names it |

A circuit that is needed **and** enough here, and on most other prompts, is called "well tested". That is the highest word, and it is not proof that it is the whole mechanism.
Do not expect to reach it: of 18 circuits in our check none was enough alone, and it took 500 to 1,000 features to bring the answer back.

### Suggested experiments

The **Suggested experiments** panel, below Circuits, reads the attribution graph and proposes tests. Suggesting
does not use the GPU, and nothing runs until you approve it.

1. Choose the output token and click **Suggest experiments**. Find a circuit first if you want one tested as a whole.
2. Read a card: what it claims, what it predicts, and the other explanation. **Details and settings** shows why it was
   suggested, what will run, and the smallest change that counts. You can change that before you approve.
3. Click **Approve and run**, one experiment at a time. The prediction is locked from then on. Or **Dismiss** it.
4. If the first test passes, the app repeats it at half strength by itself. That second run is part of what you approved.
   When a whole circuit is swapped in, the app also puts in 10 random sets of other features from the same prompt, to compare.
5. When it finishes, the card shows a verdict, the reasons for it, and each part of the prediction next to what was measured.
   **Checks** shows every safeguard. **Report** downloads one page about this experiment.

| Verdict | What it means |
|---|---|
| Supported by intervention | Everything predicted came true, the effect was larger than with each of 5 to 10 similar features at the same word, and the second run agreed. The features the graph rates highest are not among those compared |
| Partially supported | The effect is there, but a safeguard did not hold. Switching off or swapping in a whole circuit cannot get further than this yet |
| Not supported | The effect was too small or went the other way |
| Inconclusive | The test cannot settle it |
| Invalid experiment | The test itself did not work |

Verdicts come from fixed rules. None of them is proof, and each is only about the prompts that were tested.

**Expect most tests of a single feature to fail.** That is a result too: it means the graph's guess did not hold up.
The panel counts failures along with passes, because the more ideas you test, the more pass by chance.

**Suggest raising it** and **Suggest its other words** add more tests of the same feature.

**Check on other prompts** appears on a supported test that switches off one feature, also if that test was about acting directly on the answer. The check only shows whether the feature is needed there. Pick 5 to 10 other prompts that ask the same kind of
question. Each needs an attribution graph on the same model. The result counts as robust when at least 4 of 5 support it.
Each of those prompts needs at least 4 similar features to compare with.

### Investigations

**Is it this, or that?** In the setup you can let two or three explanations compete: a word of the prompt, a feature, a route, or a general habit. Each claims that the answer depends on
its own part and not on what the others name. You choose them from what the app can test. It then locks what each one expects, and runs only tests on which they disagree. An explanation is
favoured if none of its predictions failed, at least two different kinds came true, and one of the others was wrong. It must also hold on 4 of 5 other prompts, or the app says "here only".
"None of these" is always possible. Give 5 or more other prompts of the same form, with one word changed: they also show what the model does when that word is different.

Click **Investigations** to let the app work on a question by itself, within limits you set.

1. Type your question. Choose who picks the tests: the app's ranking (nothing is sent anywhere) or Claude (you see what is sent and must agree).
2. Check the setup: the prompt, the answer to explain, what would count as an answer, the limits, and who approves the tests. Approving locks it.
3. The app runs the prompt, graph and circuit. Then it proposes up to 4 tests at a time, and keeps the last one of your limit free for step 4 if it may be needed. Untick what you do not want and approve the rest.
4. If a test of one feature is supported, it asks for 5 to 9 other prompts, to see whether the result holds there. You can skip this.
5. At the end you get a conclusion, a list of what is still unknown, and a report.

**Running without asking you:** in the setup, choose to approve all tests now. The app then skips step 3's question, and you see the predictions afterwards. It still
waits for you in two cases: the model does not give the answer you expected, or a supported result needs other prompts to be checked. To avoid the second one, give 5 to 9
other prompts in the setup. It pauses if something fails, for example when the worker cannot be reached for 10 minutes.

**Stop** ends it at any time and stops the running job. You can close the browser: it goes on until it needs you. After a restart it continues by itself.
**Every step** shows each choice, its reason, and the exact text sent to Claude. **Repeat the same tests** runs them again without Claude.

| Conclusion | What it means |
|---|---|
| Repeated on several prompts | A test was supported, also on most of the other prompts |
| Found on this prompt | A test on the answer itself was supported here. It says nothing about other prompts |
| A lead, not an answer | Only partly supported, or only a link between two features was supported |
| No answer found | No test supported anything |
| Not enough information | It ended early, or the app has no test for this question |

These words come from fixed rules, not from Claude. The app sometimes finds an answer. Its main use is testing ideas and ruling them out.
Of 16 new questions on Qwen3 0.6B, 13 ended with "Found on this prompt" or better, but only 1 of 8 checks on other prompts held.

### Comparing models and versions

Both comparisons start with a command, because they load several large models one after another. The results appear in the app.

- **Compare models** (button on the left): do several models answer the same prompts in the same way? The page shows their answers, which words matter to each, and which features have a partner in
  the other model. Two features with the same firing are "fires alike". If switching off each one also changes the answer on 4 of 5 prompts, they have the "same role on these prompts".
  "No match found" does not mean that the other model lacks a feature.
- **Versions** (button on the left): did a new version of a model change inside? Write a watch list of at least 20 prompts. A feature gives an alarm if it changed too regularly to be chance, and by
  at least 10%. You can mark an alarm as expected or not important, or start an investigation from it.

```bash
python -m aimd.compare experiments/facts.json work_folder
python -m aimd.watch my_list.json qwen3-0.6b-plt-lowl0 --new path/to/new_version
```

- **Feature sets** (button on the left): how well each set of features copies its model, all measured on the same texts.

## 5. Projects

A project collects the work on one question. Choose it at the top left. New work goes into the project that is open.

- **New project:** give it a title and a question. Later, write your findings on the **Project page**.
- **Sort into projects:** move older work out of "Not in a project". The experiments of an investigation move with it. Deleting a project does not delete its work.
- **Notes:** on a project, investigation, experiment, graph, feature or circuit. A note is never evidence and is never sent to Claude.
- **Compare:** pick 2 to 4 investigations on the project page. The app shows their setups, conclusions and the features they tested side by side. It does not add up evidence.
- **Project report:** your findings and every investigation, also those without an answer. To get a PDF, print it from your browser.

### Sharing a project

1. On the project page, choose to save the project as a file. The app lists what will be inside, such as your prompts, questions, findings and texts from Claude. You can leave out the notes.
2. Send the file yourself. The app uploads nothing.
3. The other person clicks **Open a file**. The project can then be read, but not changed.
4. **Repeat the same tests** checks an investigation on their own GPU. The app shows for each test whether the numbers are the same. Until then it says "Not repeated here".

Open only files from people you trust. The app checks every file and runs nothing in it, but it cannot know whether the results in it are true.

**Save the setup as a file** saves only the question, prompt and limits of an investigation, without results.

### Storage

**Storage** shows how much space each project uses. **Delete the big files** removes full graphs and activation captures, after asking. Results and reports stay. The app never deletes anything by itself.

## 6. Reports, export and deleting

At the bottom of an open experiment:

- **Download report:** one web page with the prompt, output, features, graphs, interventions
  and research record. It is built from saved results only; nothing is re-run. Open it in a
  browser and print to PDF if you need a PDF. **Markdown** gives the same report as text.
- **Export all data (.zip):** every saved result as JSON, plus the report, for your own
  analysis.
- **Delete experiment:** removes the experiment and its files from this computer, after
  asking. This cannot be undone.

Experiments are stored in the API's data folder on your computer. Nothing is uploaded
anywhere. The exceptions are **Describe with Claude** and **Test**, which send example texts
(public corpus text, not your prompts) and the description to Anthropic, and
**investigations with Claude**, which send your question, prompts and results after you agree.

## 7. When something goes wrong

| What you see | What to do |
|---|---|
| "GPU worker offline" | Start the worker (step 1), or check the worker address the API uses. |
| "Does not fit in GPU memory" | Choose lazy loading for the transcoders, or a smaller model. |
| A run fails partway | The message says why. Earlier results are unaffected; run it again. |
| "Describe with Claude" is unavailable | Sign in with `claude` on the machine that runs the API, or set up an Anthropic API key. See [feature-dictionary.md](feature-dictionary.md). |
| The page at :8000 says to build the interface | Run `npm --prefix frontend run build`, then reload. |

**A run takes too long, or was a mistake.** Click **Stop**. It works for waiting and running jobs, normally within a
second or two; while a model is loading, it stops once loading is done. The model stays loaded.

**The worker was restarted.** Waiting jobs continue by themselves. The job that was running is marked failed: run it again.

**"Job limit reached".** One experiment can start 200 jobs. Continue in a new experiment.

## Further reading

- [Known limitations](known-limitations.md): what the tool can't do yet, and how far its results
  can be trusted.
- [Architecture](architecture.md): how the interface, API and GPU worker fit together, for
  developers.
