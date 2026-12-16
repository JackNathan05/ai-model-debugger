// What kind of claim a number or statement is (PRD §10.5). The names and descriptions match the downloadable
// experiment report (src/aimd/api/report.py, CATEGORIES), so the screen and the report use the same words.
// Shown in both modes (ADR-005: simplifying the presentation must not simplify the claim).

export type Category = "measured" | "extracted" | "estimated" | "generated" | "observed";

export const CATEGORIES: Record<Category, { name: string; description: string }> = {
  measured: {
    name: "Measured",
    description: "Read directly from the model on this prompt: output text, output probabilities and activations.",
  },
  extracted: {
    name: "Extracted feature (transcoder)",
    description:
      "A feature of the pretrained transcoder and its activation on this prompt. Transcoders approximate the model's MLP layers, so features describe an approximation of the model.",
  },
  estimated: {
    name: "Estimated attribution",
    description:
      "Attribution-graph weights: a linear estimate of how much one node influences another, computed from transcoders. Not a validated causal effect.",
  },
  generated: {
    name: "Generated description (Claude)",
    description: "A feature description written by Claude from example texts. Claude-written, not verified.",
  },
  observed: {
    name: "Observed through intervention",
    description: "What changed when a feature was changed and the model was run again on this prompt.",
  },
};

/** The marking on every Claude-written feature description (same text as the report). */
export const LABEL_MARK = "Claude-written, not verified";
