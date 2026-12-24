# ADR-008: Circuit Definition and Discovery

**Status:** Proposed (draft, 2026-12-24). One measurement is outstanding: the real-model test below
**Date:** 2026-12-24
**Decision gate:** DG 2.2 (Circuit Definition and Discovery)
**Owner:** Jack

---

## Problem

PRD Decision Gate 2.2 asks:

1. What qualifies as a circuit?
2. Are circuits defined by attribution thresholds, graph topology, functional behavior, or a combination?
3. How are multiple pathways contributing to one output handled?
4. How does graph simplification work?
5. Which discovery methods are computationally practical?
6. How is circuit importance measured?

Required outcome: a documented circuit definition and a repeatable discovery method.

## Context

- An attribution graph has 2,500 to 3,800 features per prompt here. The app shows up to 200.
- Edges are linear estimates of direct effects with attention frozen (ADR-003). Only an
  intervention shows a causal effect (ADR-004).
- The worker saves every full graph, so discovery can run on it without loading the model.

**Influence** below means circuit-tracer's measure: the share of what drives the output that passes
through a node, following edge weights by size and ignoring sign.

## Evidence so far (2026-12-24, Qwen3 0.6B)

`experiments/circuit_spike.py` (table, findings 1 to 3) and `experiments/circuit_overlap.py` (findings 4
to 8), on the newest saved graph of five prompts, for the most likely output.

| Output | Replacement | Completeness | 1 best path | 1,000 best paths | 20 features | 200 features |
|---|---|---|---|---|---|---|
| " basketball" | 0.38 | 0.84 | 1.6% | 16% | 9% | 29% |
| " the" (Dallas prompt) | 0.39 | 0.83 | 1.7% | 22% | 13% | 32% |
| " yen" | 0.41 | 0.85 | 2.8% | 20% | 12% | 32% |
| " Spanish" | 0.40 | 0.84 | 3.1% | 20% | 12% | 32% |
| " Paris" | 0.38 | 0.84 | 3.7% | 26% | 17% | 51% |

The last four columns are shares of the influence that features can trace back to the input words.
They include the 4% to 8% that goes straight from a word to the output, through no feature. The
feature sets are the ones with the highest throughput (decision 6).

1. **Most of the influence is unexplained.** About 60% passes through error nodes.
2. **The strongest single paths are not circuits.** On four of five prompts the top three all go
   straight from a word to the output. Even 1,000 paths carry only 16% to 26%.
3. **No small set of features explains an output.** Twenty features carry 9% to 17%, against 4% to 8%
   for twenty random ones, most of which is the direct word-to-output part.
4. **Ranking by influence and by throughput mostly agree** (14 to 19 of the top 20 are the same).
   Ranking by best paths differs more (2 to 11 the same as influence).
5. **Features at the same word group together.** Among the top 50, connection patterns are far more
   alike at the same word (0.29 to 0.46) than at different words (0.03 to 0.07).
6. **Different prompts share few features:** 0 to 4 of the top 20.
7. **Broad features crowd some circuits:** 15 of the top 20 for the Dallas prompt fire on over 1% of
   all text, against 1 for the Paris prompt.
8. **It is repeatable and fast.** Eight saved graphs of the same prompt and output gave the same top
   20 in the same order. Each prompt took under 2 seconds on the CPU once the graph was read.

### Outstanding: do these sets matter in the real model?

`experiments/circuit_causal.py` is written but has not run: this PC had 2.1 GB of memory free and
loading the model needs about 3 GB. It switches off 10 features chosen by influence, throughput, best
paths, or plain activation, and compares each with 10 runs on matched random features. If throughput
does not beat activation, decision 6 below should change.

## Options Considered

### Q1 and Q2: What a circuit is

#### Option A: The strongest paths
- **Advantages:** Easy to read as a story.
- **Disadvantages:** Carry almost nothing, and the strongest ones skip the features (finding 2).

#### Option B: Everything above an attribution threshold
- **Advantages:** Simple. This is what pruning already does.
- **Disadvantages:** Up to 200 features, with no claim about whether any of them matter.

#### Option C: Only sets proven by intervention
- **Advantages:** The strictest meaning of the word.
- **Disadvantages:** Nothing can be called anything until a slow test has run.

#### Option D: Attribution proposes, topology organises, intervention decides (recommended)
- **Advantages:** Fast candidates, honest names, and it reuses ADR-004's evidence levels.
- **Disadvantages:** Two words to learn: "candidate circuit" and "tested circuit".

### Q4: Simplification

#### Option A: Drop weak nodes and rescale the rest to 100%
- **Disadvantages:** Hides how much was dropped.

#### Option B: Group similar features and always show what is left out (recommended)
- **Advantages:** Fewer boxes without pretending they are the whole story.
- **Disadvantages:** Groups depend on a similarity cut-off.

## Decision (proposed)

1. **Definition:** a **candidate circuit** explains one output token on one prompt. It is a small set
   of features (20 by default, adjustable), the edges between them, the input words and the output.
   It becomes a **tested circuit** only when switching its features off in the real model reaches
   evidence level 2: a larger effect than matched random features (ADR-004). It is never called "the"
   circuit.
2. **What is always shown with it:** the share of the explained influence it carries, the share the
   features cannot explain, and the graph's replacement score.
3. **Several pathways:** all are listed, ranked by share, including direct word-to-output ones and
   ones that push the output down. After the first circuit, "find alternatives" looks for the best
   one that uses none of its features. Nothing is hidden or merged silently.
4. **Simplification:** features at the same word with similar connections (cosine at least 0.5,
   provisional) become one box that can be opened to its members. Shares are never rescaled.
   Clicking any box shows it in the original graph.
5. **Method:** computed by the worker from the saved full graph, on the CPU, without loading the
   model. Ties break by layer, word, then feature number, so the same graph gives the same circuit.
6. **Importance:** **throughput**, a feature's influence on the output times the share of its own
   input that traces back to the words through features. It favours features the graph can actually
   explain. Causal effect is reported separately, never blended in.
7. **Broad features** stay in but are marked, with a switch to leave them out. Switching changes the
   share, which stays visible.
8. **Comparison:** by feature (same layer and number) across prompts, output tokens and layers.
   Features shared by several prompts are listed as repeated patterns. Comparing model versions or
   feature sets is left for later: feature numbers mean different things there, and only one
   feature set per model is supported today.

## Consequences

- Every new graph saves its replacement and completeness scores, and the app and report show them.
  Graphs built earlier say "not measured" until they are built again.
- A new worker job reads saved graphs. Testing a circuit uses the existing intervention job.
- With this model and feature set, a circuit will usually carry a small share. The app has to say so
  plainly.

## Revisit If

- The outstanding real-model test shows that another ranking picks features that matter more.
- Gemma 2 2B or cross-layer transcoders give clearly higher replacement scores.
- The 0.5 grouping cut-off joins features whose descriptions disagree.

## References

- **PRD sections:** Phase 2.2.
- **Related ADRs:** ADR-003 (graphs), ADR-004 (evidence levels), ADR-006 (scores required before 2.2).
- circuit-tracer 0.5.5, `graph.py`: `compute_graph_scores`, `compute_node_influence`, `prune_graph`.
