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
  meaningSearch:
    "Compares the meaning of your words with every feature description, using a small language model on this computer. Nothing is sent anywhere. Only features that have a description can be found, and a match is only as good as that description, so check its test and example texts.",
  graphScores:
    "Measured on the full graph, before pruning. Replacement score: of all the influence that reaches the outputs, the share that can be traced back to the input tokens through features alone. Completeness score: how much of each node's input comes from features or tokens, averaged by influence; it gives partial credit. The rest comes from error nodes. A low score means the graph, and any pathway in it, may leave out what matters.",
  descriptionTest:
    "Claude gets only the description and up to 40 texts it was not written from: some where the feature fires strongly or at medium strength, some where it stays silent. It has to say where the feature fires. Supported: it finds at least 80% of strong and 50% of medium firings and wrongly picks at most 20% of the silent texts. These limits are provisional. The test can't tell two similar descriptions apart, and it says nothing about what the feature causes.",
  researchRecord:
    "Write down what you expect before you test it, then what actually happened. The status records whether the evidence supported the hypothesis. Saved with the experiment.",
  attribution:
    "An attribution graph traces which features led to the model's next-token prediction. The transcoders stand in for the MLPs, so each feature's direct effect on later features and on the outputs can be computed. Edge weights are estimates from that replacement model: a strong edge suggests a causal link but does not prove one. The graph is pruned to the nodes and edges with the most influence on the outputs; on screen it then shows at most 200 features, ranked by influence, and the 3,000 edges with the largest weights. Expanding a node can load connections that were left out.",
  circuit:
    "A small set of features that, in this graph, carries more of the influence on one output token than others do. It is a candidate: an estimate from the graph, one of several possible sets, and never the only explanation. It counts as tested only when switching all its features off reaches evidence level 2.",
  circuitShare:
    "Of all the influence that can be followed from the input words to this output through features, the share that stays inside this circuit, counting what goes straight from a word to the output. Features outside the circuit carry the rest.",
  circuitTest:
    "Switches off every feature of the circuit at once and runs the model again. For comparison, 10 other runs each switch off the same number of random active features, in the same layers where possible and with similar strength where possible. The circuit must change the output more than all 10.",
  enoughTest:
    "Switches off every active feature except this circuit's, and looks how much of the answer is left. It passes if at least half of what all features give is left (counted in log-odds), and more than with each of 10 random sets of the same size. The part of the model that features miss stays on.",
  wellTested:
    "The highest level a circuit can reach here: the answer needs it, and it is enough alone, on its own prompt and on at least 4 of 5 other prompts of the same kind. On the other prompts the same features are used wherever they are active.",
  interaction:
    "Switches off A, B, and both. If the effects simply add up, there is no interaction. One is only reported if the difference is at least 3 points and larger than in 10 similar pairs.",
  headShares:
    "Features at one word can only reach a later word through attention. The table splits the graph's connection by the first head it goes through. Then the feature is switched off again with one head kept as normal: if the effect gets smaller, that head carries part of it.",
  suggestedExperiment:
    "Each suggestion comes from a fixed template filled in from the graph, not from an AI model. It says what it expects, what else could explain the result, and what would run. How strongly the graph suggests it only sets the order: it is never evidence.",
  lockedPrediction:
    "You can change these until you approve. Then the prediction and settings are locked, so a result can only be compared with what was predicted before it was known. The seed decides which similar features are picked to compare with.",
  verdict:
    "A verdict comes from fixed, written rules, not from an AI model or a score, and it cannot be edited. Supported: everything predicted came true, the effect was larger than with each of 5 to 10 similar features at the same word, and a second run at half strength left at least a quarter of it. Partially supported: the effect is there, but a safeguard did not hold. Not supported: the effect was too small or went the other way. Inconclusive: the test cannot settle it. Invalid: the test itself did not work. No verdict is proof, and each one is only about the prompts that were tested.",
  broadFeature:
    "Fires on over 1% of all text, so it often says little about this prompt in particular.",
  errorNodes:
    "Error nodes stand for what a layer's transcoder fails to reconstruct at that token: computation no feature explains. Large error contributions mean the features tell only part of the story.",
  intervention:
    "An intervention changes one feature's activation (for example switches it off) and runs the model again on the same prompt. If the output changes, the feature contributes to it on this prompt: this is a causal test, unlike attribution, which only estimates influence. The feature is changed only at the tokens you choose.",
  freezeAttention:
    "Attention fixed holds every attention pattern at its value from the original run, so attention cannot react to the change. LayerNorms and MLPs still run as normal. This matches how the attribution graph treats attention.",
  attentionModes:
    "Attention fixed: every attention pattern is held at its value from the original run; LayerNorms and MLPs still run. This is how the attribution graph sees the model. Attention free: the model runs normally, so attention can react to the change, as in real use. Running both shows how much the rest of the model makes up for (or adds to) the change. Fixed takes about 25 s on the dev GPU, free about 1 s.",
  evidence:
    "How much a result shows, on this one prompt. 0: no measurable effect (the measured token moves less than 5 points and KL is below 0.01). 1: it changes the output. 2: the measured token moves at least 5 points, not against the direction the attribution graph predicts, and more than in every comparison (at least 5 similar features at the same word). 3: supported on at least 4 of 5 other prompts you picked. Values outside the feature's usual range count as level 1 at most.",
  matchedControls:
    "The same kind of change applied to up to 10 other features at the same word, in the same layer or up to 2 layers away. They are picked at random among those with a similar strength (activation times the length of the feature's output direction, within 50%). Even if this feature moves the output more than all of them, another change this strong could still do the same. They run with attention free and a recorded seed. Older runs compared at other words too, where a change often does little.",
  targetToken:
    "The next token whose probability change is measured and judged for evidence. By default the model's most likely next token.",
  patch:
    "Patching copies this feature's activation from another token (of this prompt, or of another experiment's prompt on the same model and transcoders) onto the chosen tokens. Only this feature changes; everything else stays as in this prompt.",
  outOfRange:
    "The usual range is from 0 to the largest activation this feature reaches on the reference text used for the feature dictionary. Values outside it are allowed, but the model never sees them normally, so the result counts as weaker evidence.",
  reproduce:
    "Runs the saved intervention again with exactly the same settings and token ids, and checks that the probabilities come out the same (within 0.0001).",
  combined:
    "Several changes applied together in one run, for example suppressing all the features that seem to carry one idea. Stage them with \"Add to group\" in a feature's Intervene section.",
  klDivergence:
    "KL divergence measures how different two probability distributions are; here, the model's next-token predictions before and after the intervention. 0 means identical; around 0.1 is a noticeable shift; above 1 the predictions are very different. It covers every possible next token, not only the ones listed.",
  "experiment-report":
    "The report is one web page (or Markdown file) built from this experiment's saved results; nothing is re-run. Each section is tagged with what kind of evidence it is: measured by the model, extracted by the transcoder, an estimated attribution, a Claude-written description, or observed through an intervention. The export is a zip of every saved result as JSON, for your own analysis.",
  modes:
    "Exploration Mode shows feature names first, plain words for strength, a step-by-step guide, and keeps advanced controls and detailed tables behind \"More options\". Research Mode shows every control, identifier and number. Both show the same experiment with the same numbers: switching changes only the presentation and never re-runs anything. Evidence levels, out-of-range warnings, the Claude-written marking and the category of each number are shown in both. Your choice is remembered in this browser.",
  workflow:
    "The 8 steps of an investigation: 1 choose a model, 2 run a prompt, 3 look at its features, 4 build the attribution graph, 5 pick a feature and read what it seems to detect, 6 intervene on it (for example suppress it and re-run), 7 compare the results and their evidence level, 8 record your hypothesis and what you observed. Exploration Mode shows them as a \"What next?\" strip that points at the next step.",
  categories:
    "Every number says what kind of evidence it is. Measured: read directly from the model on this prompt. Extracted feature (transcoder): a transcoder feature and its activation, which describe an approximation of the model. Estimated attribution: attribution-graph weights, a linear estimate, not a validated causal effect. Generated description (Claude): written by Claude from example texts, not verified. Observed through intervention: what changed when a feature was changed and the model was run again. The downloadable report uses the same names.",
  strength:
    "Exploration Mode says how strongly a feature fires in words: strong (at least 50% of the reference), moderate (20 to 50%), weak (below 20%). The reference is the strongest this feature fires on the dictionary's reference text when that is known, otherwise the strongest feature in the list. The exact number is always shown next to it.",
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
