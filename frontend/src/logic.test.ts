import { describe, expect, it } from "vitest";
import {
  defaultLoad,
  defaultModelId,
  displayToken,
  explainFit,
  generationProblem,
  reconcileTranscoder,
  runBlockReason,
  sortNewestFirst,
  transcodersFor,
  type RunGateInput,
} from "./logic";
import { MOCK_REGISTRY, mockFitCheck, mockTokenize } from "./mock";
import type { FitCheckResponse, ModelSpec } from "./types";

const { models, transcoder_sets: sets } = MOCK_REGISTRY;

describe("transcoder filtering", () => {
  it("only returns sets trained for the chosen model", () => {
    expect(transcodersFor(sets, "qwen3-0.6b").map((t) => t.id)).toEqual(["qwen3-0.6b-plt-lowl0"]);
    expect(transcodersFor(sets, "gemma-2-2b").map((t) => t.id)).toEqual(["gemma-scope-plt-16k"]);
    expect(transcodersFor(sets, "unknown")).toEqual([]);
  });

  it("keeps a compatible selection and replaces an incompatible one", () => {
    expect(reconcileTranscoder(sets, "qwen3-0.6b", "qwen3-0.6b-plt-lowl0")).toBe("qwen3-0.6b-plt-lowl0");
    expect(reconcileTranscoder(sets, "llama-3.2-1b", "qwen3-0.6b-plt-lowl0")).toBe("llama-3.2-1b-plt");
    expect(reconcileTranscoder(sets, "unknown", "qwen3-0.6b-plt-lowl0")).toBe("");
  });
});

describe("defaults", () => {
  it("defaults to the non-gated development model (qwen3-0.6b)", () => {
    expect(defaultModelId(models)).toBe("qwen3-0.6b");
    // Order must not matter: llama is also "development" but gated.
    expect(defaultModelId([...models].reverse())).toBe("qwen3-0.6b");
  });

  it("falls back sensibly", () => {
    const onlyRef = models.filter((m) => m.role === "reference");
    expect(defaultModelId(onlyRef)).toBe("gemma-2-2b");
    const gatedDev = models.filter((m) => m.id === "llama-3.2-1b") as ModelSpec[];
    expect(defaultModelId(gatedDev)).toBe("llama-3.2-1b");
    expect(defaultModelId([])).toBe("");
  });

  it("default load is float32 with both lazy flags", () => {
    expect(defaultLoad("m", "t")).toEqual({
      model_id: "m",
      transcoder_set_id: "t",
      dtype: "float32",
      lazy_encoder: true,
      lazy_decoder: true,
      offload: "none",
    });
  });
});

describe("fit-check estimate (port of aimd.fitcheck)", () => {
  const fc = (over: Partial<ReturnType<typeof defaultLoad>>, model = "qwen3-0.6b", tc = "qwen3-0.6b-plt-lowl0") => {
    const r = mockFitCheck({ load: { ...defaultLoad(model, tc), ...over }, job_type: "generate" });
    if (r instanceof Response) throw new Error("unexpected error response");
    return r;
  };

  it("qwen3 float32 + lazy fits on the 8 GB mock worker", () => {
    const r = fc({});
    expect(r.fits).toBe(true);
    // 751,632,384 params * 4 bytes = 2.8 GiB
    expect(r.breakdown.model_weights_gb).toBeCloseTo(2.8, 2);
    expect(r.estimated_gb).toBeLessThan(r.available_gb);
    expect(r.suggestions).toEqual([]);
  });

  it("resident (non-lazy) transcoders do not fit and get suggestions", () => {
    const r = fc({ lazy_encoder: false, lazy_decoder: false });
    expect(r.fits).toBe(false);
    expect(r.headroom_gb).toBeLessThan(0);
    expect(r.suggestions.length).toBeGreaterThan(0);
  });

  it("gemma 2 2b does not fit in either number format, and gated is warned", () => {
    const r = fc({}, "gemma-2-2b", "gemma-scope-plt-16k");
    expect(r.fits).toBe(false);
    expect(r.breakdown.model_weights_gb).toBeCloseTo(11.94, 1); // with the copy of the output matrix that is really loaded
    expect(r.suggestions.some((s) => s.startsWith("use float16"))).toBe(false);
    expect(r.warnings.some((w) => w.includes("gated"))).toBe(true);
    expect(fc({ dtype: "float16" }, "gemma-2-2b", "gemma-scope-plt-16k").fits).toBe(false);
  });
});

describe("run gate", () => {
  const fits: FitCheckResponse = {
    fits: true,
    estimated_gb: 3.5,
    available_gb: 6.48,
    headroom_gb: 2.98,
    breakdown: { cuda_context_gb: 0.4, model_weights_gb: 2.8, transcoder_resident_gb: 0.05, workspace_gb: 0.25 },
    warnings: [],
    suggestions: [],
  };
  const tooBig: FitCheckResponse = { ...fits, fits: false, estimated_gb: 10, headroom_gb: -3.52, suggestions: ["use float16 (estimated 5.1 GB)"] };
  const ok: RunGateInput = {
    modelId: "qwen3-0.6b",
    transcoderSetId: "qwen3-0.6b-plt-lowl0",
    prompt: "Hello",
    workerOk: true,
    fit: fits,
    fitPending: false,
    fitError: null,
    running: false,
  };

  it("allows running when everything is in order", () => {
    expect(runBlockReason(ok)).toBeNull();
  });

  it("blocks with a plain-language reason when it does not fit", () => {
    const r = runBlockReason({ ...ok, fit: tooBig });
    expect(r).toMatch(/Does not fit/);
    expect(r).toContain("10.00 GB");
    expect(r).toContain("6.48 GB");
    expect(r).toContain("use float16");
  });

  it("blocks for other reasons", () => {
    expect(runBlockReason({ ...ok, prompt: "   " })).toMatch(/prompt/i);
    expect(runBlockReason({ ...ok, transcoderSetId: "" })).toMatch(/no compatible transcoder/i);
    expect(runBlockReason({ ...ok, workerOk: false })).toMatch(/worker is not reachable/i);
    expect(runBlockReason({ ...ok, fit: null, fitPending: true })).toMatch(/Checking/);
    expect(runBlockReason({ ...ok, fit: null, fitError: "boom" })).toMatch(/boom/);
    expect(runBlockReason({ ...ok, running: true })).toMatch(/in progress/);
  });

  it("explains fit in GB", () => {
    expect(explainFit(fits)).toMatch(/^Fits: needs about 3.50 GB/);
  });
});

describe("misc helpers", () => {
  it("validates generation settings like contracts.GenerationSettings", () => {
    expect(generationProblem({ max_new_tokens: 16, temperature: 0, seed: 0 })).toBeNull();
    expect(generationProblem({ max_new_tokens: 0, temperature: 0, seed: 0 })).toMatch(/Max new tokens/);
    expect(generationProblem({ max_new_tokens: 4096, temperature: 0, seed: 0 })).toMatch(/Max new tokens/);
    expect(generationProblem({ max_new_tokens: NaN, temperature: 0, seed: 0 })).toMatch(/Max new tokens/);
    expect(generationProblem({ max_new_tokens: 16, temperature: -1, seed: 0 })).toMatch(/Temperature/);
    expect(generationProblem({ max_new_tokens: 16, temperature: 0, seed: 1.5 })).toMatch(/Seed/);
  });

  it("makes token whitespace visible", () => {
    expect(displayToken(" Paris")).toBe("·Paris");
    expect(displayToken("\n")).toBe("↵");
    expect(displayToken("")).toBe("∅");
  });

  it("sorts newest first", () => {
    const items = [{ created_at: "2026-01-01T00:00:00Z" }, { created_at: "2026-03-01T00:00:00+02:00" }, { created_at: "2026-02-01T00:00:00Z" }];
    expect(sortNewestFirst(items).map((i) => i.created_at.slice(0, 7))).toEqual(["2026-03", "2026-02", "2026-01"]);
  });

  it("mock tokenizer round-trips the prompt", () => {
    const p = 'The opposite of "large" is';
    expect(mockTokenize(p).join("")).toBe(p);
  });
});
