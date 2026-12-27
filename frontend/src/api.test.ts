import { describe, expect, it } from "vitest";
import { ApiError, STOP_JOB, createApi, errorFromResponse, type FetchLike } from "./api";
import { mockFetch, resetMock } from "./mock";
import type { JobInfo, LoadConfig } from "./types";

const LOAD: LoadConfig = {
  model_id: "qwen3-0.6b",
  transcoder_set_id: "qwen3-0.6b-plt-lowl0",
  dtype: "float32",
  lazy_encoder: true,
  lazy_decoder: true,
  offload: "none",
};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** Records calls and answers from a queue. */
function scripted(responses: Array<Response | Error>) {
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  const fetchImpl: FetchLike = async (url, init) => {
    calls.push({ url, init });
    const next = responses.shift();
    if (!next) throw new Error(`unexpected request ${url}`);
    if (next instanceof Error) throw next;
    return next;
  };
  return { calls, fetchImpl };
}

const job = (status: JobInfo["status"], extra: Partial<JobInfo> = {}): JobInfo => ({
  job_id: "j1",
  experiment_id: "e1",
  job_type: "generate",
  status,
  progress: 0,
  created_at: "2026-12-14T10:00:00Z",
  ...extra,
});

describe("request building", () => {
  it("sends JSON bodies to /api paths", async () => {
    const { calls, fetchImpl } = scripted([json(202, job("queued"))]);
    const api = createApi(fetchImpl);
    await api.submitJob("e 1", { kind: "generate", prompt: "hi", generation: { max_new_tokens: 4, temperature: 0, top_p: 1, seed: 0 } });
    expect(calls[0]!.url).toBe("/api/experiments/e%201/jobs");
    expect(calls[0]!.init?.method).toBe("POST");
    expect(JSON.parse(calls[0]!.init?.body as string)).toEqual({
      params: { kind: "generate", prompt: "hi", generation: { max_new_tokens: 4, temperature: 0, top_p: 1, seed: 0 } },
    });
    expect((calls[0]!.init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("adds limit/offset to the experiment list query", async () => {
    const { calls, fetchImpl } = scripted([json(200, []), json(200, [])]);
    const api = createApi(fetchImpl);
    await api.listExperiments({ limit: 10, offset: 20 });
    await api.listExperiments();
    expect(calls[0]!.url).toBe("/api/experiments?limit=10&offset=20");
    expect(calls[1]!.url).toBe("/api/experiments");
  });
});

describe("error handling", () => {
  it("parses the spec's {error: {code, message, hint}} body", async () => {
    const e = await errorFromResponse(
      json(400, { error: { code: "incompatible_assets", message: "Wrong set.", hint: "Pick another." } }),
    );
    expect(e).toBeInstanceOf(ApiError);
    expect(e.code).toBe("incompatible_assets");
    expect(e.message).toBe("Wrong set.");
    expect(e.hint).toBe("Pick another.");
    expect(e.status).toBe(400);
  });

  it("turns FastAPI validation errors into invalid_request", async () => {
    const e = await errorFromResponse(json(422, { detail: [{ loc: ["body", "prompt"], msg: "Field required" }] }));
    expect(e.code).toBe("invalid_request");
    expect(e.message).toContain("body.prompt: Field required");
  });

  it("treats an empty 5xx (dev proxy, backend down) as unreachable", async () => {
    const e = await errorFromResponse(new Response("", { status: 500 }));
    expect(e.code).toBe("network");
    expect(e.hint).toMatch(/dev:mock/);
  });

  it("maps a thrown fetch to a network ApiError", async () => {
    const api = createApi(scripted([new TypeError("Failed to fetch")]).fetchImpl);
    await expect(api.health()).rejects.toMatchObject({ code: "network" });
  });

  it("throws ApiError on a non-2xx", async () => {
    const api = createApi(scripted([json(503, { error: { code: "worker_unavailable", message: "No worker." } })]).fetchImpl);
    await expect(api.fitCheck({ load: LOAD, job_type: "generate" })).rejects.toMatchObject({
      code: "worker_unavailable",
      message: "No worker.",
      hint: null,
    });
  });
});

describe("pollJob / runGenerate", () => {
  it("polls until a terminal status and reports every update", async () => {
    const { calls, fetchImpl } = scripted([
      json(200, job("queued")),
      json(200, job("running", { progress: 0.5 })),
      json(200, job("succeeded", { progress: 1 })),
    ]);
    const api = createApi(fetchImpl);
    const seen: string[] = [];
    const final = await api.pollJob("j1", { intervalMs: 0, onUpdate: (j) => seen.push(j.status) });
    expect(final.status).toBe("succeeded");
    expect(seen).toEqual(["queued", "running", "succeeded"]);
    expect(calls.every((c) => c.url === "/api/jobs/j1")).toBe(true);
  });

  it("stops polling when aborted", async () => {
    const ctl = new AbortController();
    const api = createApi(async () => json(200, job("running")));
    const p = api.pollJob("j1", { intervalMs: 50, signal: ctl.signal });
    ctl.abort();
    await expect(p).rejects.toMatchObject({ code: "aborted" });
  });

  it("stops the job on the worker only when asked to, also while it is being sent", async () => {
    for (const [reason, cancelled] of [[STOP_JOB, true], [undefined, false]] as const) {
      for (const at of ["sending", "waiting"]) {
        const ctl = new AbortController();
        const calls: string[] = [];
        const api = createApi(async (input, init) => {
          calls.push(`${init?.method} ${String(input)}`);
          if (init?.method === "POST" && String(input).endsWith("/jobs")) {
            if (at === "sending") ctl.abort(reason);
            return json(202, job("queued"));
          }
          if (at === "waiting") ctl.abort(reason);
          return json(200, job("running"));
        });
        await expect(api.runCapture("e1", "p", { intervalMs: 0, signal: ctl.signal })).rejects.toMatchObject({ code: "aborted" });
        expect(calls.includes("POST /api/jobs/j1/cancel")).toBe(cancelled);
      }
    }
  });

  it("surfaces a failed job's own error", async () => {
    const failed = job("failed", { error: { code: "does_not_fit", message: "Too big.", hint: "use float16" } });
    const api = createApi(
      scripted([json(201, { id: "e1", prompt: "p", load: LOAD, created_at: "2026-12-14T10:00:00Z" }), json(202, job("queued")), json(200, failed)])
        .fetchImpl,
    );
    await expect(
      api.runGenerate({ prompt: "p", load: LOAD }, { max_new_tokens: 4, temperature: 0, top_p: 1, seed: 0 }, { intervalMs: 0 }),
    ).rejects.toMatchObject({ code: "does_not_fit", hint: "use float16" });
  });

  it("runs the full flow end to end against the mock backend", async () => {
    resetMock();
    const fast: FetchLike = (u, i) => mockFetch(u, i, { latencyMs: 0 });
    const api = createApi(fast);
    const before = await api.listExperiments();
    const statuses = new Set<string>();
    const out = await api.runGenerate(
      { prompt: "The capital of France is", load: LOAD },
      { max_new_tokens: 8, temperature: 0, top_p: 1, seed: 0 },
      { intervalMs: 100, onJob: (j) => statuses.add(j.status) },
    );
    expect(statuses.has("succeeded")).toBe(true);
    expect(out.result.input_tokens.join("")).toBe("The capital of France is");
    expect(out.result.next_token_top_k[0]!.token).toBe(" Paris");
    expect(out.job.repro?.input_token_ids).toHaveLength(out.result.input_tokens.length);
    const after = await api.listExperiments();
    expect(after).toHaveLength(before.length + 1);
    expect(after[0]!.id).toBe(out.experiment.id); // newest first
    const detail = await api.getExperiment(out.experiment.id);
    expect(detail.experiment.input_token_ids).toEqual(out.job.repro?.input_token_ids);
  }, 10_000);

  it("deletes a finished experiment, and builds download links", async () => {
    resetMock();
    const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
    const out = await api.runGenerate({ prompt: "The capital of France is", load: LOAD }, { max_new_tokens: 4, temperature: 0, top_p: 1, seed: 0 }, { intervalMs: 50 });
    const id = out.experiment.id;
    expect(api.reportUrl(id, "md")).toBe(`/api/experiments/${id}/report?format=md`);
    expect(api.exportUrl(id)).toBe(`/api/experiments/${id}/export`);
    await api.deleteExperiment(id);
    expect((await api.listExperiments()).some((e) => e.id === id)).toBe(false);
    await expect(api.getExperiment(id)).rejects.toBeInstanceOf(ApiError);
  }, 10_000);

  it("mock rejects an incompatible transcoder set with incompatible_assets", async () => {
    const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
    await expect(
      api.createExperiment({ prompt: "x", load: { ...LOAD, transcoder_set_id: "gemma-scope-plt-16k" } }),
    ).rejects.toMatchObject({ code: "incompatible_assets", status: 400 });
  });
});
