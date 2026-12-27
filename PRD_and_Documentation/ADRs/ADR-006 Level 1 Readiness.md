# ADR-006: Level 1 Product Readiness

**Status:** Accepted (2026-12-24, Jack)
**Date:** 2026-12-24
**Decision gate:** DG 1.6 (Level 1 Product Readiness)
**Owner:** Jack

---

## Problem

Before Level 2 begins, PRD Decision Gate 1.6 asks:

1. Is the platform reliable enough for repeated experiments?
2. Are graph outputs scientifically useful?
3. Can users independently understand and operate the interface?
4. Are interventions reproducible?
5. Are the core interfaces stable enough for automation?
6. Which limitations must be addressed before automated research is introduced?

## Context

Two sources of evidence, both on Qwen3 0.6B and one PC (RTX 2060):

- **The validation run** ([Level 1 Validation](../Research/Level%201%20Validation.md)): four
  prompts through the whole workflow, plus determinism and failure-isolation checks. All passed.
- **The saved experiment database** (read 2026-12-24): 96 jobs in 24 experiments. This includes
  the validation run, and leaves out anything in deleted experiments.

**Not available:** the Gemma 2 2B reference run (deferred 2026-12-24), any run on a rented GPU,
and any use by someone other than Jack.

## Answers

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Reliable enough? | **Yes, for one user on one PC** | 92 of 96 saved jobs succeeded. The 3 failures were correct refusals with plain messages (not enough GPU memory, a two-token target, layer 999). One old job is still marked queued |
| 2 | Graphs useful? | **Yes for forming hypotheses, not as proof** | The predicted direction agreed with the measured one in 12 of 15 saved interventions. Most of those features were picked because the graph ranked them highly, so this is not an unbiased rate. Nothing has been compared with a published result |
| 3 | Usable independently? | **Not known** | Help text, two modes and a user guide exist. Nobody except Jack has tried them |
| 4 | Reproducible? | **Yes, on the same machine** | 7 of 7 saved reproductions matched. Not tested across different GPUs |
| 5 | Interfaces stable? | **Mostly** | Every workflow step works through the public API, which is how the validation script runs. Saved results carry no format version |
| 6 | What must be fixed first? | See the decision below | [known-limitations.md](../../docs/known-limitations.md) |

## Options Considered

### Option A: Hold Level 2 until the Gemma run and a user test are done
- **Advantages:** Level 2 starts on a scientifically checked base.
- **Disadvantages:** Blocks work that doesn't depend on either. Phase 2.1 describes features from
  corpus examples and doesn't use the evidence thresholds.

### Option B: Start Level 2 now, and tie each gap to the phase that needs it (recommended)
- **Advantages:** Work continues, and no gap can be skipped silently.
- **Disadvantages:** Phases 2.1 to 2.3 are built on one small model. Some of that work may need
  adjusting once Gemma runs.

### Option C: Start Level 2 with no conditions
- **Disadvantages:** Automation would repeat unchecked thresholds many times over, and make weak
  findings look well supported.

## Decision

**Option B.** Level 1 is ready for manual investigations on Qwen3 0.6B. Each gap must be closed
before the phase that relies on it:

| Before | Must be done | Why |
|---|---|---|
| **Phase 2.1** (feature interpretation) | The labelling prompt takes the model name from the registry instead of always saying "Qwen3 0.6B" | Labels for any other model would be wrong from the start |
| | A format version in every saved result | Automation will read old results, and must know what it is reading |
| **Finishing 2.1** | A warning on features that fire on a large share of tokens | These often mean several things, and 2.1 must flag them anyway |
| **Phase 2.2** (circuit discovery) | Show circuit-tracer's replacement and completeness scores | A circuit from a graph that explains little of the model should not be trusted |
| **Phase 2.4** (causal validation) | The Gemma 2 2B reference run, and a check of the ADR-004 thresholds against it | 2.4 classifies findings automatically using those thresholds |
| **Phase 2.5** (research agent) | A way to stop a running job, a limit on jobs per investigation, and a queue that survives a worker restart | An agent runs unattended. **Done 2026-12-27** (ADR-005 Amendment 1); a stop on a real GPU is still to be checked |
| **Any claim that others can use it** | One person other than Jack completes the user-guide walkthrough unaided | Question 3 has no evidence yet |

**Release:** publish Level 1 as **v0.1.0**, described as validated on Qwen3 0.6B only, with the
Gemma run, rented GPUs and independent use listed as untested. Publishing needs Jack's go-ahead.

**Exit criterion:** met for Qwen3 0.6B. The scientific-validation items in Phase 1.6 stay
unticked until the Gemma run.

## Consequences

- Phase 2.1 starts with two small fixes: the model name in the prompt, and the format version.
- No document or report may say the project reproduces Dallas → Austin (ADR-001, PRD §15).
- The Gemma run has a deadline by phase, not by date: before Phase 2.4.

## Update (2026-12-26): the Gemma run is done

The Gemma 2 2B reference run and the threshold check are complete, so the condition for Phase 2.4 is met.
The run matched the published example ([Level 1 Validation](../Research/Level%201%20Validation.md)). Still
open: the v0.1.0 release, and a walkthrough by someone other than Jack.

## Update (2026-12-27): released, Phase 1.6 closed

v0.1.0 is published. Jack closed Phase 1.6 without a recorded walkthrough by another person. The rule in the table still holds:
no document or release may claim that others can use the app until someone has done that walkthrough.

## Revisit If

- The Gemma run contradicts the evidence thresholds or the graph directions.
- A user test shows people can't complete the walkthrough.
- Phase 2.1 needs a second model earlier than planned.

## References

- **PRD sections:** Phase 1.6 (validation, DG 1.6, exit criteria), Level 2 phases.
- **Related ADRs:** ADR-001, ADR-002, ADR-003, ADR-004, ADR-005.
- **Gemma run:** [gcp-gemma-runbook.md](../../docs/gcp-gemma-runbook.md)
