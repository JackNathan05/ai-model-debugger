# ADR-012: Research Workspace and Data

**Status:** Accepted (Jack, 2026-12-27), with all three points under "Decided by Jack" as proposed
**Date:** 2026-12-27
**Decision gate:** DG 2.6 (Research Data and Collaboration)
**Owner:** Jack

---

## In short

- A **project** collects investigations and experiments about one question, with your notes and your own findings.
- Everything stays private on your computer. **You share a project by sending one file.** No accounts, and no online sharing.
- Someone else can open that file, read everything, and repeat the tests on their own GPU. The app then says which results came out the same.
- Results never change once saved. The app never deletes anything by itself, and shows what takes up space.
- Notes are yours: marked as notes, never counted as evidence, never sent to Claude.
- All 6 steps of the build order are built, and all five checks passed. See "What is built" near the end.

## Problem

PRD Decision Gate 2.6 asks:

1. Are projects private or shareable?
2. Is multi-user collaboration required?
3. How is experiment data versioned?
4. How long is activation data kept?
5. How do reports refer to the underlying data?
6. Can experiments be exported and reproduced on another installation?

Required outcome: a durable research data model and project management strategy.

## Context

**What exists**

| PRD asks for | Today |
|---|---|
| Save projects, organize experiments | One flat list of experiments and one of investigations |
| Compare investigation results | Only a repeated investigation against its original |
| Annotate features and circuits, notes on graphs | One notes field per experiment. Features can be described and reviewed (ADR-007), which is not the same as a note |
| Share configurations | No |
| Export reports | Yes, for an experiment, a test and an investigation (web page or text) |
| Reproduce | One intervention, or one investigation with the same choices. Not an experiment as a whole |

**What is missing for sharing**
- An experiment can be exported as a zip, but **nothing can read that zip back in**. An investigation cannot be exported at all, only its report.
- **Only interventions save the settings they were started with.** Other jobs save the model, versions and tokens, but not every setting.

**Constraints**
- One person uses each installation (ADR-005). There is no login, so the app must stay on your own computer.
- Nobody except Jack has used the app yet (ADR-006).

## Evidence (2026-12-27)

From the saved data on the development PC: 58 experiments, 741 jobs, 195 suggested tests. No model was run.

**Space used**

| What | Size | Needed for |
|---|---|---|
| Full graphs, 34 files | **1,415 MB** (half of them over 34 MB each) | Finding circuits and suggesting tests. Can be built again |
| Activation captures | 76 MB | The activation view. Can be captured again |
| All other results | 62 MB | Every number shown in the app and in reports |

1. **The results are small.** Zipped, one experiment is 0.33 MB (median) and 0.87 MB at most. All 58 together are about 17 MB.
2. **The big files can be left out of a shared project,** and are the only ones worth cleaning up.
3. **The flat list does not work any more.** The 58 experiments use only 33 different prompts, 10 have the same title, and none has a note.
4. **Tests reach across experiments.** 7 of the 126 approved tests use a prompt from another experiment, so a project file must bring those along.
5. **Repeating gives the same numbers.** On the same kind of GPU, all 16 saved repeats were exactly equal. Between the PC (RTX 2060) and the rented GPU (L4), 3 identical edits differed
   by at most 0.0000033 in probability, far below our tolerance of 0.0001. That is a small sample, on the same software versions.
   (`experiments/portability_spike.py`)

**Not known:** whether graphs, and so the suggested tests, come out the same on another GPU, and whether results hold with other software versions.

## Options Considered

### Q1 and Q2: Sharing

#### Option A: Private, shared as a file (recommended)
- **Advantages:** Nothing leaves your computer unless you send it. No login, server or cost. Works for a colleague, a paper or a backup.
- **Disadvantages:** Two people cannot work on one project at the same time. Copies can drift apart.

#### Option B: A shared server with accounts
- **Advantages:** Real teamwork.
- **Disadvantages:** Logins, permissions, a bigger database and hosting, all for users who do not exist yet. Prompts would leave your computer.

#### Option C: Publish projects online
- **Advantages:** Easy to read for anyone with the link.
- **Disadvantages:** Easy to publish a prompt by accident. The report can already be put online by hand.

### How things are organized

#### Option A: Projects as folders (recommended)
An investigation or experiment is in one project or in none. The experiments of an investigation move with it.
- **Advantages:** Easy to understand. It is always clear what a project file contains.
- **Disadvantages:** An experiment cannot be in two projects.

#### Option B: Tags
- **Advantages:** Flexible.
- **Disadvantages:** No place for a question, findings or a report. It is less clear what gets shared.

### Q4: Keeping data

#### Option A: Keep everything, and show what takes up space (recommended)
You can delete the big files of a project with one click. All results and reports stay.
- **Advantages:** No surprises. Frees almost all the space, because the big files are 96% of it.
- **Disadvantages:** You must do it yourself. Finding circuits or tests in an old graph then needs the graph again.

#### Option B: Delete big files after some time
- **Advantages:** No work.
- **Disadvantages:** Data disappears without you asking. Building a graph again costs GPU time.

## Decision

### 1. Projects

A project has a title, a question, your notes, **your findings** (in your own words) and its investigations and experiments.

- New work goes into the project that is open. Existing work stays under "Not in a project" until you move it.
- The list on the left shows one project at a time and gets a search box. The experiments of an investigation are shown under it.
- Deleting a project does not delete what is in it. That returns to "Not in a project".

### 2. Notes

- You can add notes to a project, an investigation, an experiment, a graph, a feature and a circuit. Each has a date and can be edited.
- A note on a feature belongs to one project, so an idea from one project does not turn up as a fact in another.
- **A note is never evidence.** It does not change a verdict, a conclusion or a feature description. Reports mark it "Your note". It is never sent to Claude.

### 3. Comparing investigations

You pick 2 to 4 investigations. The app shows next to each other: question, setup, conclusion, tests used, and the features they tested.

- **What it marks:** the same feature tested in more than one, with the verdict in each, and setups that differ in model, features, limits or what counts as an answer.
- Everything comes from saved verdicts. Claude writes nothing here.
- **It does not add up evidence.** The same test on the same prompt gives the same numbers, so repeating it is not a second proof. The app says this when the prompts are the same.

### 4. Project report

One report with: question, your findings, a table of **all** investigations and tests, models and settings, then each investigation in full, notes, limits, and how to repeat it.

- **Investigations without an answer are always included,** with a count at the top. This is the protection against showing only the successes.
- Your findings are marked as written by you. If you wrote findings and nothing in the project was supported, the report says so beside them.
- The report gets a picture of each graph's main paths. Today they are only a table.
- PDF: print the web page from your browser. No separate PDF export.

### 5. Data that does not change

- **Results are never overwritten.** Running something again makes a new job. This is already so.
- **All jobs save the settings they were started with,** not only interventions. For older jobs, the app says what is missing.
- A project file has a format number and a checksum for every file in it. The database gets a version number, and the app makes a copy of it before changing its structure.
- Notes and findings keep only the latest text and its date.
- **References:** every number in a report leads to a test and its job number, as now. The report also names the project file's checksum when it is part of one, so you can see that both belong together.

### 6. The project file

One zip with the project, its investigations with every step, its experiments, tests, results, feature descriptions that were used, notes and the report.

- **Before it is saved, the app lists what is inside:** your prompts, questions, notes, findings, and texts from Claude. You can leave out the notes.
- **Left out:** the big files (you can add the activation captures), names of your computer and folders, and any key or password.
- If a test uses an experiment outside the project, that experiment is added and the list says so.

**Opening one**
- It becomes a new project marked "From a file". Its results can be read, but not changed. Nothing you already have is replaced, even if it is the same project.
- The file is treated as untrusted: size limits, only known files, checksums, every value checked, and nothing in it is run. A bad file is refused as a whole.
- **A checksum shows that a file is undamaged, not that its results are true.** Until you repeat them, they are marked "Not repeated here".

**Setup file.** You can also save only the setup of an investigation (question, prompt, answer, model, limits, other prompts), without results. Opening it fills in the setup screen. You still approve it.

### 7. Repeating on another installation

- An opened investigation can be repeated with the same choices, on your own GPU and with your approval, like today.
- The app compares each test: same verdict, and the largest difference in probability. Within 0.0001 it says "same numbers". Otherwise it shows the difference.
- If the graph comes out differently and a test does not exist here, it says "could not be repeated" and does not pick another one.
- Different model revisions or software versions are shown before you start.

### 8. Space

A "Storage" page shows the size of each project's results, graphs and captures. "Delete the big files" asks first and says what no longer works afterwards. Files on a rented machine are not
included: they are deleted with the machine.

## Reasoning

- **A file is enough for now.** The PRD wants shareable configurations and reproducible work. It does not ask for people working at the same time, and there is no second user yet.
- **Small results make this possible.** A project file is usually a few MB, because the big files can be rebuilt.
- **The main risk is not technical.** A tidy project report looks more certain than its tests are. So failures are always included, notes are never evidence, and comparing does not add up.

## Consequences

- Closes the open questions on accounts and shared projects from ADR-005: not now.
- Known limitation 3.1 stays (one user), but "no project workspaces" goes away.
- New: tables for projects and notes, a project screen, a compare screen, a Storage page, opening of project files.
- Two people who both change a project get two projects. There is no merging.
- Opening files is the first time the app reads data from others, so it needs its own careful tests.

**Build order**
1. Save the settings of every job. Database version and copy. (First, because work done before this cannot be repeated fully.)
2. Projects, search, and moving existing work.
3. Notes.
4. Comparing, and the project report with graph pictures.
5. Project file and setup file: saving, opening, repeating.
6. Storage page.

**Check before calling it done** (limits fixed now):
- A copy of the present database with its 58 experiments opens in the new version, and every report has the same numbers as before.
- A project is saved, opened in an empty installation and saved again. All results, tests and reports are equal.
- At least 20 damaged or harmful files are refused, and each leaves nothing behind.
- One investigation made on the rented GPU is opened and repeated on the PC. Every test is either within 0.0001, or its difference is shown and explained. No GPU needs to be rented for this.
- No key, computer name or folder path is in a project file.

## Decided by Jack (2026-12-27)

1. **Sharing:** by file only, without accounts or an online server.
2. **Your findings and prompts in the project file:** always included, after the app lists them. Only the notes are optional.
3. **Old data:** nothing is deleted automatically. The app only offers to delete big files.

## What is built (2026-12-27)

Projects, search, notes, comparing, the project report, project files, setup files, the check before repeating, and the Storage page.

**Results of the checks**

| Check | Result |
|---|---|
| The present database opens in the new version, reports unchanged | **Passed.** 58 experiments, 741 jobs, 253 reports. No number changed. What did change: a new "Settings" column, a caption for the new picture, and the GPU instead of the computer's name |
| Saved, opened in an empty installation, saved again | **Passed.** The 3 investigations from the rented GPU (4.1 MB), and all 58 experiments (17.6 MB): results and reports are equal |
| At least 20 harmful files refused | **Passed.** 37 harmful files, and files that are too large. Nothing is left behind |
| One investigation from the rented GPU repeated on the PC | **Passed.** All 9 tests exist on the PC too and give the same verdict. The largest difference in probability is 0.0000032, on 35 jobs. It took 20.4 minutes of GPU time, against 2.8 on the L4 (`experiments/results/repeat_on_pc.json`) |
| No key, computer name or folder path in a project file | **Passed** on both files above |

**What this does and does not show:** the graph led to the same 9 tests on an L4 and an RTX 2060, with the same model and library versions. It is one investigation on Qwen3 0.6B. Other library versions and other models were not tried.

**What the check on real data found:** the saved activation results contained the computer's name a second time, inside the result. The tests with made-up data had missed it. It is now removed wherever it appears.

**An older fault, found by the tests:** when a running test ended quickly after Stop, the conclusion could count it as finished and say "No answer found" instead of "Not enough information". Fixed, with a test.

**Details that were not decided above**
- An opened file is first tried out in a temporary installation. Only if everything works there is it added.
- The limits are 300 MB for a file, 600 MB unpacked, 100 MB for one part and 20,000 parts.
- Opening or saving takes about 10 to 15 seconds for 3 investigations, and about a minute for all 58 experiments.
- Features tested alone come first in a comparison. Features tested only as part of a group come after them.

## Revisit If

- A second person needs to work in the same project at the same time.
- The app is hosted for others. Then accounts come first.
- Results on another GPU often differ by more than 0.0001, or graphs give other tests.
- Project files get larger than about 100 MB.
- People need one experiment in several projects.

## References

- **PRD sections:** Phase 2.6, §9.5, §10.2 to §10.5, Risk 6.
- **Related ADRs:** ADR-004 (reproducing), ADR-005 (one user, storage), ADR-006 (gates), ADR-007 (descriptions and reviews), ADR-009 (locked predictions), ADR-010 (verdicts), ADR-011 (investigations, repeating).
- **Measurements:** `experiments/portability_spike.py`, and the saved data on the development PC.
