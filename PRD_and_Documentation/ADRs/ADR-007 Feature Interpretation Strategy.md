# ADR-007: Feature Interpretation Strategy

**Status:** Accepted (2026-12-24, Jack)
**Date:** 2026-12-24
**Decision gate:** DG 2.1 (Feature Interpretation Strategy)
**Owner:** Jack

---

## Problem

PRD Decision Gate 2.1 asks:

1. Which LLM will generate feature descriptions?
2. Will descriptions use a single feature's examples or relationships with surrounding features?
3. How will confidence be calculated?
4. How will feature descriptions be versioned?
5. Will users be able to correct labels?
6. How will contradictory interpretations be handled?

Required outcome: a standard process with evidence tracking and human review.

## Context

**What exists:** Claude writes a label, an explanation and a low/medium/high confidence from a
feature's 10 strongest corpus texts. Seven labels are saved. Each records its model, prompt
version, date and the examples used.

**What is missing:**
- **Nothing checks a description.** The confidence is Claude's own opinion.
- **Only the strongest texts are stored.** A description that fits the top 10 can be wrong for the
  weaker firings, or too loose to rule anything out.

**Measured on the Qwen3 0.6B dictionary (2026-12-24, 189,000 corpus tokens):**

| Fact | Number | Consequence |
|---|---|---|
| Features that fired at least once | 3.2 million | They can't all be described. Describe on request |
| Fired fewer than 5 times | 44% | Too little evidence to describe. Flagged "rare" |
| Fire on over 1% of tokens | 0.04% (1,284) | Likely to mean several things. Flagged "broad" |

The Jordan → basketball feature that contradicted its graph in the Level 1 validation
(L23:90418) is one of the "broad" ones.

## Options Considered

### Q3: Confidence

#### Option A: Keep Claude's own rating
- **Advantages:** Free, already there.
- **Disadvantages:** Never checked against anything.

#### Option B: Test the description on unseen texts (recommended)
Give a separate Claude call only the description and 20 texts, some where the feature fires and
some where it doesn't, and score how well it tells them apart.
- **Advantages:** A measured number. The texts it gets wrong are the inconsistent examples the
  PRD asks for.
- **Disadvantages:** One more Claude call per feature, and a corpus pass on the GPU to find the
  texts. It measures whether the description predicts firing, not whether the feature
  *causes* anything.

#### Option C: Have Claude simulate the exact activation on every token
- **Disadvantages:** Many more output tokens, for detail we don't need yet.

### Natural-language search

#### Option A: Keep text matching
- **Disadvantages:** "Geographic locations" doesn't find "major city names".

#### Option B: A small embedding model on this PC (recommended)
- **Advantages:** Searches stay on the machine and cost nothing.
- **Disadvantages:** One more download. Only finds features that already have a description.

#### Option C: Send each search to Claude with the list of labels
- **Disadvantages:** Slow, uses the plan on every search, and grows with the number of labels.

## Decision

1. **LLM:** Claude Opus 5.5 at low effort, as now. The model that answered is saved with each label.
2. **Evidence per feature:** its own examples, in four groups: strong firings (at least 40% of the
   feature's maximum), medium firings (10-40%), random silent tokens, and tokens with the same text
   where it stays silent. Firings under 10% are counted and shown, but not used for testing: they
   are mostly unrelated to the feature (see Evidence). Related features are shown
   to the user but not given to Claude, so a wrong neighbouring label can't spread.
   - "Suppressing examples" don't apply: these features are never negative.
3. **Confidence is measured** by the unseen-text test (Option B). Texts used to write the
   description are never used to test it. Claude's own rating is kept, as "Claude's guess".
4. **Status**, worked out from the test, on up to 10 texts per group:

   | Status | Rule (provisional) |
   |---|---|
   | Untested | No test has been run |
   | Too few texts | Fewer than 5 unseen strong firings |
   | Supported | Predicts at least 80% of strong and 50% of medium firings, and wrongly picks at most 20% of silent tokens |
   | Partly supported | Misses "Supported", but its balanced accuracy is at least 0.65. The panel says what failed: "strong firings only" or "too loose" |
   | Not supported | Below that. Shown as "could not be interpreted reliably" |

   These cut-offs were chosen after seeing six features, so they are a starting point, not a
   validated threshold. Raw scores are always shown next to the status.
5. **Versions:** append-only, as now. A new description, a test result or a correction each adds a
   record. Nothing is overwritten.
6. **Users can confirm, correct or reject a label.** Their version is shown first and marked as
   written by a person. It can be tested the same way. Claude's version stays in the history.
7. **Contradictions stay visible.** If two descriptions of a feature disagree, both are shown with
   their scores. The app never merges them or silently picks one.
8. **Search:** a local embedding model over labels and explanations (Option B). Each hit shows its
   status and examples.
9. **No label is treated as fact.** Even "supported" means "predicts firing on this corpus".

## Evidence (2026-12-24, Qwen3 0.6B, RTX 2060)

**Collecting firings** (`experiments/feature_profile_spike.py`): one pass over all 3,000 corpus
texts took 47 s for 7 features at once, plus 36 s to load the model. Every firing count and maximum
matched the dictionary. That is fast enough for an on-request job. Loading the model took free
system memory from 3.0 GB to 0.04 GB for a moment, so 3 GB free is the bare minimum.

**Testing descriptions** (`experiments/label_check_spike.py`): two rounds.

*Round 1* split firings by rank (top and bottom third). Descriptions scored 0.60-0.75 and unrelated
ones 0.50. The misses showed the grouping was wrong: the "weak" firings were mostly at 0.2-4% of
the maximum, on words like "relates" for a Japanese-word feature. 19-64% of a feature's firings are
under 10% of its maximum.

*Round 2* used strength bands and texts not seen in round 1. Balanced accuracy, 0.50 = guessing:

| Feature | Claude's guess | Strong | Medium | Wrongly picked | Own | Similar feature's | Unrelated | Status by the rule above |
|---|---|---|---|---|---|---|---|---|
| L24:148858 URL scheme | high | 5/5 | 0/5 | 0/10 | 0.75 | - | 0.50 | Partly (strong only) |
| L16:121007 romanized Japanese | high | 4/5 | 2/5 | 0/10 | 0.80 | 0.75 | 0.50 | Partly |
| L18:33190 major cities | high | 5/5 | 4/5 | 3/10 | 0.80 | - | 0.50 | Partly (too loose) |
| L17:109547 Japanese words | high | 1/5 | 1/5 | 0/10 | 0.60 | 0.60 | 0.50 | Not supported |
| L23:102211 currency phrases | medium | 2/5 | 0/5 | 0/10 | 0.60 | 0.60 | 0.50 | Not supported |
| L20:60979 currency terms | medium | 0/1 | 1/5 | 0/10 | 0.58 | 0.58 | 0.50 | Too few texts |

**What this supports:**
- The test tells a description from an unrelated one: all 12 unrelated runs scored exactly 0.50.
- Claude's own rating is not a safe confidence. L17:109547 is rated "high" and predicted 2 of 10
  firings. It also fires on "Metal Gear" and "Korean", which its description leaves out.
- Descriptions written from the top 10 texts are too narrow. They predicted 17 of 26 strong
  firings and 8 of 30 medium ones. This is the reason to give Claude medium firings and
  same-token silent texts when it writes the description.

**What it does not support:**
- **It can't tell close descriptions apart.** On the four features that have a similar partner, the
  partner's description scored almost the same (mean 0.63 against 0.65). A good score means "about
  the right topic", not "exactly right".
- None of the six descriptions reaches "Supported".
- The sample is small: six features, 5 texts per group, one judgement each.
- Whether the richer evidence produces better descriptions has not been tested.

### After building it: do richer texts give better descriptions?

`experiments/describe_compare.py`, through the app on the RTX 2060. Each feature's saved description
(written from its 10 strongest texts) and a new one (written from strong, medium and silent texts)
were each tested on texts that description was not written from.

| Feature | Old score | New score | New status |
|---|---|---|---|
| L17:109547 | 0.63 | 0.82 | Partly supported |
| L23:102211 | 0.58 | 0.86 | Supported |
| L24:148858 | 0.68 | 0.95 | Supported |
| L16:121007 | 0.70 | 0.80 | Partly supported |
| L18:33190 | 0.82 | 0.79 | Partly supported |
| L20:60979 | too few texts | too few texts | Too few texts to test |

Four of the five testable features scored higher; the average went from 0.68 to 0.85. The gain is
mostly in medium firings found. This is a small sample with one run each, and the two descriptions of
a feature were tested on different texts, so small differences mean nothing.

L17:109547 shows what the old method missed. Its strongest texts are all Japanese words, and Claude
labelled it that way with high confidence. It also fires on patent boilerplate, which only shows in
its medium texts. The new description names both and is flagged as possibly meaning several things.

Collecting one feature's firings took 33–48 s, plus about 30 s to load the model the first time.

### Search by meaning

all-MiniLM-L6-v2 on the CPU, over the six described features and 14 questions: the right features
scored 0.36 to 0.64, unrelated ones 0.27 or less. "Geographic locations" finds the city-name feature
(0.55); "cooking recipes" finds nothing. Matches under 0.30 are hidden, a provisional limit. A search
takes about 5 ms after 0.6 s to load the model.

### Thirty more features

`experiments/describe_batch.py`. The rule was fixed before any result: 15 features with the strongest
edges in the saved graphs of five prompts, and 15 picked at random. All have at least 100 firings and
15 strong texts, which only about 2% of the dictionary's features can meet, so this says nothing
about rare features.

| | Supported | Partly supported | Not supported | Average score |
|---|---|---|---|---|
| From graphs (15) | 6 | 7 | 2 | 0.77 |
| Random (15) | 12 | 3 | 0 | 0.89 |
| All (30) | 18 | 10 | 2 | 0.83 |

- **A flaw in the test, found and fixed.** Six graph features fire somewhere in every text, so the
  first run had no silent texts for them and a vague description could not lose points. "Token whose
  continuation is near-certain" came out as Supported. The test now uses silent tokens within such
  texts and refuses to run with fewer than 5. Those six were described and tested again; that feature
  is now Not supported (0.53). The void tests are kept and marked in `checks.jsonl`.
- **The features that matter most in graphs are the hardest to describe.** Several are broad ones
  about how predictable the next word is.
- **Claude's own confidence points the right way:** high averaged 0.94, medium 0.86, low 0.71. So
  does its "several meanings" flag: 0.70 with it, 0.87 without.
- **A status is less firm than it looks.** Redrawing the test texts at random keeps the same status
  80% of the time. Near a cut-off, one or two texts decide it: 0.90 can be Partly supported and 0.82
  Supported. The score is the better guide.
- **The cut-offs stay as they are, still provisional.** They separate clear cases, and tuning them
  on the same features would prove nothing.
- **Search, with 36 described features:** most unrelated questions stay under 0.30, but
  "punctuation" wrongly matches several features at up to 0.41.

## Consequences

- A new worker job collects a feature's firings, on the same queue as other GPU jobs.
- Each tested feature costs two Claude calls instead of one.
- The feature panel gains the test result, the texts the description got wrong, and the
  confirm / correct / reject buttons.
- Only public corpus text goes to Anthropic, as before (PRD §10.6). ADR-011 (2026-12-27) allows more inside an investigation, after the user agrees.

## Revisit If

- More features show that the richer evidence does not give better descriptions after all.
- Statuses near a cut-off cause trouble in practice: then test on more texts per group.
- Gemma runs: Neuronpedia already has labels for Gemma Scope, which would be a useful comparison.
- Phase 2.2 shows that a feature's neighbours in the graph are needed to describe it.

## References

- **PRD sections:** Phase 2.1, §10.5, §10.6.
- **Related ADRs:** ADR-002 (features, label provenance), ADR-006 (what Phase 2.1 must fix).
