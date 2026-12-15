// Small "?" tooltips for technical terms (PRD Phase 1.5: tooltips for technical terminology).

export const GLOSSARY = {
  transcoder:
    "A transcoder is a small helper network trained to imitate one MLP layer of the model using a large set of sparse, more interpretable 'features'. A transcoder set has one per layer and must be trained for the exact model you pick.",
  gated:
    "Gated models require accepting the publisher's license on Hugging Face. The worker needs a Hugging Face token with access before it can download them.",
  dtype:
    "The number format the weights are loaded in. float32 is the most precise and uses the most memory; float16 halves memory but can overflow on models trained in another format.",
  lazy:
    "Lazy loading keeps the transcoder encoder/decoder weights on disk and reads them only when needed. Much less GPU memory, somewhat slower.",
  fitCheck:
    "Before running, the backend estimates how much GPU memory this setup needs (model weights + resident transcoder weights + working memory) and compares it with what the worker has free. It is an estimate, not a measurement.",
  temperature:
    "Controls randomness. 0 always picks the most likely next token (deterministic); higher values sample more freely.",
  seed: "Fixed random seed so a sampled run can be reproduced exactly.",
  maxNewTokens: "The maximum number of tokens the model may generate after your prompt.",
  tokens:
    "The model reads text as tokens: words or pieces of words. The number is each token's position, which later views (features, attribution) refer to. A middle dot marks a space.",
  topK:
    "The model's probability for each candidate next token right after your prompt (softmax of the final-position logits). These are measured outputs of the model, not estimates.",
  activations:
    "Activations are the numbers the model computes inside itself for each token, read directly from one forward pass (measured, not estimated). Residual stream: the running summary of each token that every layer reads from and adds to. MLP input/output: what each layer's feed-forward block reads and what it writes back. Attention output: what the attention block writes back after mixing in information from earlier tokens. The norm is the overall size of that vector; the top dimensions are its largest individual entries.",
  features:
    "A feature is one learned direction in the transcoder's dictionary: a pattern the model represents, such as 'a city name' or 'French'. The transcoder turns each layer's MLP input into a few active features; the number is how strongly each one fires on that token.",
  featureDescription:
    "A plain-language guess at what a feature detects, written by an external LLM (Claude) from the feature's strongest example texts on a public corpus. It is a hypothesis: check it against the examples. Gemma Scope features also have public Neuronpedia dashboards.",
  researchRecord:
    "Write down what you expect before you test it, then what actually happened. The status records whether the evidence supported the hypothesis. Saved with the experiment.",
  attribution:
    "An attribution graph traces which features led to the model's next-token prediction. The transcoders stand in for the MLPs, so each feature's direct effect on later features and on the outputs can be computed. Edge weights are estimates from that replacement model: a strong edge suggests a causal link but does not prove one. The graph is pruned to the nodes and edges with the most influence on the outputs; on screen it then shows at most 200 features, ranked by influence, and the 3,000 edges with the largest weights. Expanding a node can load connections that were left out.",
  errorNodes:
    "Error nodes stand for what a layer's transcoder fails to reconstruct at that token: computation no feature explains. Large error contributions mean the features tell only part of the story.",
  intervention:
    "An intervention changes one feature's activation (for example switches it off) and runs the model again on the same prompt. If the output changes, the feature really influences it: this is a causal test, unlike attribution, which only estimates influence. The feature is changed only at the tokens you choose.",
  freezeAttention:
    "When on, attention patterns are kept exactly as in the original run, so the change can only travel forward through the MLPs and the residual stream. This isolates the feature's direct effects. When off, attention may also react to the change, which can amplify or dampen it.",
  klDivergence:
    "KL divergence measures how different two probability distributions are; here, the model's next-token predictions before and after the intervention. 0 means identical; around 0.1 is a noticeable shift; above 1 the predictions are very different. It covers every possible next token, not only the ones listed.",
  repro: "Everything needed to reproduce this result exactly: model and transcoder revisions, settings, token ids and software versions.",
} as const;

export type GlossaryTerm = keyof typeof GLOSSARY;

export function Help({ term }: { term: GlossaryTerm }) {
  const text = GLOSSARY[term];
  return (
    <span className="help" tabIndex={0} role="note" aria-label={text}>
      ?<span className="help-bubble" role="tooltip">{text}</span>
    </span>
  );
}
