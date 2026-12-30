import { beforeEach, describe, expect, it } from "vitest";
import { createApi } from "./api";
import { mockFetch, resetMock } from "./mock";
import { compareProblem, differenceText, fileKind, projectTree, readProject, sizeText, writeProject, withLinks } from "./workspace";
import type { Experiment, Investigation, InvestigationSetup, LoadConfig } from "./types";

const exp = (id: string, prompt: string, investigation_id: string | null = null) => ({ id, prompt, investigation_id }) as Experiment;
const inv = (id: string, question: string) => ({ id, question, conclusion: null }) as unknown as Investigation;

describe("the list of a project", () => {
  const d = {
    investigations: [inv("i1", "How does it get to Austin?"), inv("i2", "Why Paris?")],
    experiments: [exp("a", "The capital of Texas is", "i1"), exp("b", "The capital of Ohio is", "i1"), exp("c", "One plus one is"), exp("d", "Left over", "deleted")],
  };

  it("puts the experiments of an investigation under it, and every other one below", () => {
    const t = projectTree(d);
    expect(t.investigations.map((x) => x.experiments.length)).toEqual([2, 0]);
    expect(t.experiments.map((e) => e.id)).toEqual(["c", "d"]);
  });

  it("finds an investigation by its question or by one of its prompts", () => {
    expect(projectTree(d, "austin").investigations[0]!.experiments).toHaveLength(2);
    const t = projectTree(d, "OHIO capital");
    expect([t.investigations.length, t.investigations[0]!.experiments.map((e) => e.id), t.experiments]).toEqual([1, ["b"], []]);
    expect(projectTree(d, "nothing like it")).toEqual({ investigations: [], experiments: [] });
  });
});

describe("words for numbers", () => {
  it("shows sizes", () => {
    expect([0, 900, 2_500_000, 76_000_000, 1_415_000_000].map(sizeText)).toEqual(["0", "1 KB", "2.5 MB", "76 MB", "1.4 GB"]);
  });

  it("never calls different numbers the same", () => {
    expect(differenceText({ max_diff: 0.00000331, numbers: true })).toBe("same numbers");
    expect(differenceText({ max_diff: 0.0231, numbers: false })).toBe("at most 2.31 percentage points");
    expect(differenceText({ max_diff: 0.00012, numbers: false })).toBe("at most 0.01 percentage points");
    expect(differenceText({ max_diff: null, numbers: null })).toBe("not compared");
  });
});

it("compares 2 to 4 investigations that have a setup", () => {
  const ok = { setup: {} as InvestigationSetup };
  expect(compareProblem([ok, ok])).toBeNull();
  expect(compareProblem([ok])).toContain("2 to 4");
  expect(compareProblem([ok, ok, ok, ok, ok])).toContain("2 to 4");
  expect(compareProblem([ok, { setup: null }])).toContain("no approved setup");
});

it("tells a project file from a setup file by what is in it", () => {
  const b = (s: string) => new TextEncoder().encode(s);
  expect([fileKind(b("PK\u0003\u0004")), fileKind(b("\uFEFF {\"format\"")), fileKind(b("hello")), fileKind(b(""))]).toEqual(["project", "setup", null, null]);
});

it("remembers the open project, also where the browser refuses to", () => {
  const m = new Map<string, string>();
  const s = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) };
  writeProject(s, "p1");
  expect(readProject(s)).toBe("p1");
  writeProject(s, null);
  expect([readProject(s), readProject(null)]).toEqual([null, null]);
  const broken = { getItem: () => { throw new Error("no"); }, setItem: () => { throw new Error("no"); } };
  expect(() => writeProject(broken, "p")).not.toThrow();
  expect(readProject(broken)).toBeNull();
});

describe("projects and notes over the API", () => {
  const api = createApi((u, i) => mockFetch(u, i, { latencyMs: 0 }));
  const LOAD: LoadConfig = { model_id: "qwen3-0.6b", transcoder_set_id: "qwen3-0.6b-transcoders-lowl0", dtype: "float32", lazy_encoder: true, lazy_decoder: true, offload: "none" };
  beforeEach(() => resetMock());

  it("puts new work in the open project, and deleting the project keeps it", async () => {
    const models = await api.models();
    const load = { ...LOAD, model_id: models.models[0]!.id, transcoder_set_id: models.transcoder_sets.find((t) => t.model_id === models.models[0]!.id)!.id };
    const p = await api.createProject({ title: "Capitals" });
    const e = await api.createExperiment({ prompt: "x", load, project_id: p.id });
    expect((await api.getProject(p.id)).experiments.map((x) => x.id)).toEqual([e.id]);
    await api.moveToProject(null, [e.id], []);
    expect((await api.getProject(p.id)).experiments).toEqual([]);
    await api.moveToProject(p.id, [e.id], []);
    await api.deleteProject(p.id, false);
    expect((await api.getProject(null)).experiments.map((x) => x.id)).toContain(e.id);
  });

  it("adds, changes and deletes a note", async () => {
    const p = await api.createProject({ title: "Capitals" });
    const n = await api.addNote({ target: "project", target_id: p.id, text: "An idea" });
    await api.editNote(n.id, "A better idea");
    expect((await api.listNotes("project", p.id)).map((x) => x.text)).toEqual(["A better idea"]);
    await api.deleteNote(n.id);
    expect(await api.listNotes("project", p.id)).toEqual([]);
  });

  it("sends a project file as it is, and shows why it was refused", async () => {
    const seen: RequestInit[] = [];
    const refusing = createApi(async (_u, i) => {
      seen.push(i!);
      return new Response(JSON.stringify({ error: { code: "invalid_request", message: "This project file was not opened: it is damaged.", hint: null } }), { status: 422 });
    });
    const file = new Blob(["PK"]);
    await expect(refusing.openProjectFile(file)).rejects.toThrow("it is damaged");
    expect(seen[0]!.body).toBe(file);
    expect(seen[0]!.headers).toMatchObject({ "Content-Type": "application/zip" });
  });
});

describe("links in notes", () => {
  it("links web addresses only", () => {
    expect(withLinks("See https://arxiv.org/abs/1. And javascript:alert(1)")).toEqual([
      { text: "See ", href: null }, { text: "https://arxiv.org/abs/1", href: "https://arxiv.org/abs/1" }, { text: ". And javascript:alert(1)", href: null }]);
  });
});
