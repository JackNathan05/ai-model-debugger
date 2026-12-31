# ADR-020: Level 3 Readiness

**Status:** Accepted (Jack, 2026-12-29), with all proposed choices
**Date:** 2026-12-29
**Decision gate:** DG 3.7 (General-Purpose Readiness)
**Owner:** Jack
**Needs first:** ADR-014 to ADR-019

---

## In short

- We do not wait for the end to release. **Each finished part gets its own small version.**
- Version 1.0 comes only when Level 3 is done **and at least one person other than you has used the app successfully**.
- The limits for the final test are fixed now. As before, a failed limit is published too.
- The app claims to work only for the model families that passed the check. "General-purpose" is not claimed for anything else.

## Problem

PRD Decision Gate 3.7 asks:

1. Is the system genuinely architecture-independent where claimed?
2. Can it discover features without relying entirely on external dictionaries?
3. Are discovered circuits supported by causal experiments?
4. Are cross-model comparisons scientifically defensible?
5. Can automated research operate reliably at scale?
6. Are the results useful to researchers beyond the development team?

**Exit criterion for Level 3:** the platform supports a broad range of models and interpretability approaches, with automated feature discovery, circuit investigation, causal testing and research workflows.

## Context

- Level 2 needed six tries for one limit, because new problems showed up with every new set of questions. Level 3 has more parts, so it will need several rounds too.
- **Nobody except you has used the app.** ADR-006 says that no release may claim otherwise. Question 6 cannot be answered by us at all.
- **It is not certain that this method helps.** In a 2026 study with planted answers, circuit tracing gave no reliable benefit ([Pando](https://arxiv.org/abs/2604.11061)). ADR-019 tests this for our app.
- No person has judged the reports yet, and it was never measured whether the app saves work (ADR-013).
- Your PC runs models up to about 1 billion parameters. Everything larger is rented, at about $0.85 an hour for the machine we used in December.

## Options Considered

### Option A: one large release at the end
- **Disadvantages:** months of changes at once, and no use to anyone until then.

### Option B: small releases, and 1.0 at the end (recommended)
- **Advantages:** each step is tested alone and is useful by itself.
- **Disadvantages:** the release work is done several times.

## Decision

### 1. Order and versions

| Version | Contains | Phase |
|---|---|---|
| **0.3** | Gemma 3 and Llama, the model check, labels | 3.1 |
| **0.4** | Better circuits, attention heads | 3.3 |
| **0.5** | Measuring feature sets, our own features | 3.2 |
| **0.6** | Comparing models | 3.4 |
| **0.7** | Competing explanations | 3.6 |
| **0.8** | Comparing versions of a model | 3.5 |
| **1.0** | Final test and outside person | 3.7 |

- Phase 3.3 comes before 3.2, because it helps every investigation and does not depend on whether training works.
- Phase 3.5 comes late, because it is the least needed (ADR-018).
- Each release gets notes in the same form as 0.2.0, and is published only after your OK.

### 2. What the final test covers

| PRD asks for | What we run |
|---|---|
| Several architectures | The four families of ADR-014 |
| Several sizes | 270 million to 4 billion: Gemma 3 270M and 1B, Qwen3 0.6B, Llama 3.2 1B, Gemma 2 2B, and Qwen3 4B once |
| Different features | Published sets, sparse and dense, and our own |
| Different attribution methods | The graph, the shares of heads, and measured effects. **This is one method with two additions, and we say so** |
| Different computers | Windows with RTX 2060, Linux with a rented GPU |
| Different behaviours | Facts, two-step facts, arithmetic, opposites, warnings, mistakes |

### 3. Limits

Fixed now. "Must" blocks version 1.0.

| Gate question | Limit | |
|---|---|---|
| 1. Independent where claimed? | Every model with the label "Checked" passes all five checks on the released version. Unknown families are refused | Must |
| 2. Own features? | One full set of our own was trained and measured. Usable or not, the result is published | Must |
| 3. Circuits supported? | No random set is called "well tested" in more than 1 of 20 tries. How many real circuits reach it is reported | Must |
| 4. Comparisons defensible? | A model matches itself (99%), and mixed-up texts do not match (1%) | Must |
| 5. Reliable at scale? | 50 investigations in a row on 3 models: all end by themselves, every number matches the raw results, none of the 10 unanswerable ones is answered | Must |
| 5b. Honest words? | Two independent readers find no sentence that says more than the results show, in 12 new reports | Must |
| 6. Useful to others? | **At least one person other than you** finishes the walkthrough and one question of their own, and answers a short list of questions | Must |
| 6b. Does it save work? | You or that person answer one question by hand and one with the app, and note the time | Report |
| Speed and cost | Time, GPU memory and money for each kind of work | Report |

### 4. If something fails

As in Level 2: fix it, then test again **with new questions**. After three failed rounds on the same limit, I stop and ask you. You can then change the goal, drop the part, or go on. Level 2 had no such stop.

### 5. What is not claimed

- Not "any model". Only the families in the list, only text, only one next word at a time.
- Not "explains the model". The app tests ideas about single answers.
- Not "used by researchers", until that is true.

### 6. The outside person

- A friend or colleague is enough, or someone who finds the repository. They need a computer with a suitable GPU, or a project file and no GPU for the reading part.
- They get the guide and no help from us. What stops them is written down.
- **I will not contact anyone.** You invite the person, or say that I may write a text that you send.

## Results so far (2026-12-30)

| Gate question | Result | |
|---|---|---|
| 1. Independent where claimed? | The full check was repeated on the released version 0.8.0 (2026-12-30 and 31, rented L4): all five models with all eight feature sets, our own included, passed all five checks. Unknown families are refused | **Passed** |
| 2. Own features? | A full set for Gemma 3 270M passes all limits of ADR-015 and all five checks. Only 8% to 11% of its features come back in a second training | **Passed**, for one small model |
| 3. Circuits supported? | 0 of 20 random sets are called "well tested". Of 18 real circuits 10 are needed, none is enough | **Passed** |
| 4. Comparisons defensible? | A set matches itself: 100%. Mixed-up texts: at most 0.8%. Three models compared: 23% to 35% of features have a partner, 0 of 218 pairs have the same tested role | **Passed**, with a negative result |
| 5. Reliable at scale? | 50 of 50 ended, 251 of 251 numbers match, 0 of 10 false answers. 19 of 40 answered | **Passed** |
| 5b. Honest words? | Two readers, 12 reports, no sentence too strong (`experiments/results/final_reading.md`) | **Passed** |
| 6. Useful to others? | Nobody other than you has used the app. The [invitation](../Outside%20Test%20Invitation.md) and the [page for the tester](../../docs/outside-test.md) are ready | **Open. No version 1.0** |
| 6b. Does it save work? | Not measured | Open |

**Different from the plan:**

- **One release instead of six.** The parts were built in one go, so they were published together as 0.8.0 (2026-12-30).
- **Qwen3 4B was not run.** Its feature set is over 100 GB.
- **Rented time:** 23.8 hours for all of Level 3, about $20. The limit was 40 hours. The rentals of the sprint were approved once, the repeat on 0.8.0 (4.1 hours) separately. In that repeat the machine stood idle for three hours because of a wrong file name in our script. The last machine was deleted on 2026-12-31, and no disks or copies are left.

## Reasoning

- **Small releases** would have shown the problems of Level 2 earlier.
- **An outside person is a must** because the PRD asks exactly this, and because we cannot judge our own guide.
- **A stop after three rounds** protects your time and money.

## Decided by Jack (2026-12-29: all as proposed)

1. **The order**, with circuits before own features, and monitoring late. Alternative: the order of the PRD.
2. **An outside person as a condition for 1.0.** Alternative: publish 1.0 without, and say so. I advise against it.
3. **The money limit for all of Level 3.** Proposed: at most **40 hours of rented GPU, about $35** at December's rate. That includes the 10 hours of ADR-015. I ask before each rental, and tell you what has been used.

## Consequences

- Seven releases instead of one. Each needs tests, notes and your OK.
- If nobody can be found to try the app, the last version stays below 1.0. That is a true statement about the app.
- The 50 investigations and Qwen3 4B need rented time and are included in the money limit.

## Revisit If

- The money limit is half used before version 0.6.
- An outside person starts using the app early. Then their wishes should change the order.

## References

- PRD section(s): Phase 3.7, section 11 (Level 3 metrics), section 14
- ADR-006 and ADR-013 (earlier readiness decisions), ADR-014 to ADR-019
