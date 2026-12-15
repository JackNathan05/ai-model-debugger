# PoC Demo: Tokyo → yen

**Date:** 2026-12-15 · **Model:** Qwen3 0.6B + `qwen3-0.6b-plt-lowl0` per-layer transcoders (fp32, lazy encoder/decoder), RTX 2060 · **Decision:** [ADR-001 Amendment 1](../ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)

## Choosing the prompt

Qwen3 0.6B doesn't answer the Dallas prompt, so we tried two-hop prompts with the same shape. Each prompt was run through the product's `generate` job; the percentages are the probability of the next token.

| Prompt | Top next token |
|---|---|
| Fact: the capital of the state containing Dallas is | " the" 21% ✗ |
| Fact: the capital of the state containing Chicago is | " the" 27% ✗ |
| Fact: the capital of the country containing Barcelona / Kyoto / Munich is | " the" 22–27% ✗ |
| Fact: the language spoken in the country whose capital is Madrid is | " Spanish" 38% ✓ |
| **Fact: the currency of the country containing Tokyo is the** | **" yen" 51% ✓** |
| Fact: Michael Jordan plays the sport of | " basketball" 83% (one hop) |
| The opposite of "small" is " | "large" 59% (not a fact lookup) |

We chose **Tokyo → yen**. It needs a hidden middle step (Tokyo → Japan → yen), like Dallas → Texas → Austin, and the model gets it right with a clear margin.

## What the attribution graph shows

The graph was built for the target " yen". The prompt has 12 tokens, and position 9 is " Tokyo". The features below are the ones with the most attribution leaving them. Each feature's meaning is read from its top corpus examples (Pile-10k), not from labels.

- **Japan features at " Tokyo" (position 9):**
  - L16:139039 fires on "Japan" and "Tokyo"
  - L17:109547, L7:49300 and L9:144712 fire on Japanese names
  - L16:121007 is a related Japan feature
- **"Japanese" features at the last token (position 11):**
  - L21:136683 fires on Japanese text and names
  - L23:147945 and L20:18824 are similar
- **Currency features at the last token:**
  - L20:60979, L22:39111 and L21:52670 fire on currency names (NZD, pound, USD)
  - L23:102211 fires on "digital currency" and "coin"
  - These are the strongest inputs to the " yen" output.

The graph is consistent with this reading: "Tokyo" leads to Japan, Japan is carried to the last token, and that combines with "a currency is asked for" to give " yen". The graph alone is only an estimate. The interventions below test it.

## Interventions (real model runs)

Each row sets the listed features to 0 at their positions. "Frozen attention" is circuit-tracer's default. The baseline is " yen" 51%.

| Intervention | " yen" after | New top tokens | KL |
|---|---|---|---|
| Suppress Japan features at " Tokyo" | **11%** | " US" 8%, " same" 7%, " dollar" 3% | 0.55 |
| Suppress "Japanese" features at the last token | 25% | " US" 6%, " same" 5% | 0.20 |
| Suppress both | 11% | " US" 8%, " same" 7% | 0.58 |
| Suppress both, attention not frozen | 17% | " same" 8%, " US" 7% | 0.37 |
| Suppress currency features at the last token | **5%** | " same" 9%, " main" 7% | 1.04 |

**Result:** the pathway is established experimentally. Removing the Japan representation at " Tokyo" cuts " yen" by 80%, and the model falls back to a generic currency (" US", " dollar"). Removing the currency features stops it naming any currency at all. That matches the published Dallas finding: suppressing the hidden middle step ("Texas" there, "Japan" here) changes the answer.

## Caveats

- This is one prompt on one small model. Feature meanings come from corpus examples, not validated labels.
- The four Japan features at " Tokyo" were chosen by hand from the graph, so other groupings could give different numbers.
- Suppression with frozen attention mainly tests direct paths. The unfrozen run gives a smaller effect (17%, against 11% frozen) in the same direction.
