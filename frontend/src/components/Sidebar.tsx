import { useRef, useState } from "react";
import type { Experiment, ModelSpec, ProjectDetail, ProjectList } from "../types";
import { STATUS_WORDS } from "../investigations";
import { projectTree } from "../workspace";

export type View = "experiment" | "investigations" | "project" | "storage" | "quality" | "versions" | "models";

interface Props {
  projects: ProjectList | null;
  /** null = what is in no project. */
  projectId: string | null;
  detail: ProjectDetail | null;
  models: ModelSpec[];
  loading: boolean;
  error: string | null;
  view: View;
  selectedId: string | null;
  investigationId: string | null;
  /** True while a run is in progress: opening something else is blocked. */
  disabled?: boolean;
  onProject: (id: string | null) => void;
  onNewProject: (title: string) => void;
  onOpenFile: (file: File) => void;
  onView: (view: View) => void;
  onSelect: (id: string) => void;
  onSelectInvestigation: (id: string) => void;
  onNew: () => void;
  onRefresh: () => void;
}

function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** One project at a time, with a search in it (ADR-012). */
export function Sidebar(p: Props) {
  const { detail, disabled, view } = p;
  const [query, setQuery] = useState("");
  const [naming, setNaming] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const name = (id: string) => p.models.find((m) => m.id === id)?.display_name ?? id;
  const count = (c: { investigations: number; experiments: number } | undefined) => (c ? ` (${c.experiments})` : "");
  const tree = detail && projectTree(detail, query);
  const total = detail ? detail.investigations.length + detail.experiments.length : 0;

  const item = (e: Experiment) => (
    <button type="button" className={`exp-item${e.id === p.selectedId && view === "experiment" ? " selected" : ""}`} onClick={() => p.onSelect(e.id)} disabled={disabled}
      aria-current={e.id === p.selectedId && view === "experiment" ? "true" : undefined}>
      <span className="exp-title">{e.title || e.prompt}</span>
      <span className="exp-meta">{name(e.load.model_id)} &middot; {when(e.created_at)}</span>
    </button>
  );
  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <h2>Project</h2>
        <button type="button" className="link-btn" onClick={p.onRefresh} disabled={p.loading} title="Reload the list">{p.loading ? "Loading..." : "Refresh"}</button>
      </div>
      <select className="project-pick" value={p.projectId ?? ""} onChange={(e) => { setQuery(""); p.onProject(e.target.value || null); }} disabled={disabled} aria-label="Project">
        <option value="">Not in a project{count(p.projects?.none)}</option>
        {p.projects?.projects.map((x) => <option key={x.id} value={x.id}>{x.title}{count(x.counts)}{x.from_file ? " · from a file" : ""}</option>)}
      </select>
      {naming === null ? (
        <div className="sidebar-links">
          <button type="button" className="link-btn" onClick={() => setNaming("")} disabled={disabled}>New project</button>
          <button type="button" className="link-btn" onClick={() => file.current?.click()} disabled={disabled} title="A project file (.zip) or a setup file (.json)">Open a file</button>
          <button type="button" className="link-btn" onClick={() => p.onView("storage")} disabled={disabled} aria-current={view === "storage" ? "page" : undefined}>Storage</button>
          <button type="button" className="link-btn" onClick={() => p.onView("quality")} disabled={disabled} aria-current={view === "quality" ? "page" : undefined}>Feature sets</button>
          <button type="button" className="link-btn" onClick={() => p.onView("versions")} disabled={disabled} aria-current={view === "versions" ? "page" : undefined}>Versions</button>
          <button type="button" className="link-btn" onClick={() => p.onView("models")} disabled={disabled} aria-current={view === "models" ? "page" : undefined}>Compare models</button>
          <input ref={file} type="file" accept=".zip,.json" hidden aria-label="Project file or setup file"
            onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) p.onOpenFile(f); }} />
        </div>
      ) : (
        <form className="sidebar-links" onSubmit={(e) => { e.preventDefault(); if (naming.trim()) { p.onNewProject(naming.trim()); setNaming(null); } }}>
          <input type="text" autoFocus value={naming} maxLength={200} onChange={(e) => setNaming(e.target.value)} placeholder="Title of the project" aria-label="Title of the new project" />
          <button type="submit" className="btn btn-small" disabled={!naming.trim()}>Create</button>
          <button type="button" className="link-btn" onClick={() => setNaming(null)}>Cancel</button>
        </form>
      )}
      <button type="button" className="btn btn-secondary new-btn" onClick={() => p.onView("project")} disabled={disabled} aria-current={view === "project" ? "page" : undefined}>
        {p.projectId ? "Project page" : "Sort into projects"}
      </button>
      <button type="button" className="btn btn-secondary new-btn" onClick={p.onNew} disabled={disabled}>+ New experiment</button>
      <button type="button" className="btn btn-secondary new-btn" onClick={() => p.onView("investigations")} disabled={disabled} aria-current={view === "investigations" ? "page" : undefined}>Investigations</button>
      {total > 0 && <input type="search" className="sidebar-search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search in this list" aria-label="Search in this list" />}
      {p.error && <p className="muted small">Could not load the list: {p.error}</p>}
      {detail && total === 0 && <p className="muted small">{p.projectId ? "Nothing in this project yet. What you start now goes into it." : "No experiments yet. Run a prompt to create one."}</p>}
      {tree && total > 0 && tree.investigations.length + tree.experiments.length === 0 && <p className="muted small">Nothing matches. This searches questions, titles and prompts.</p>}
      <ul className="exp-list">
        {tree?.investigations.map(({ investigation: i, experiments }) => (
          <li key={i.id}>
            <button type="button" className={`exp-item${i.id === p.investigationId && view === "investigations" ? " selected" : ""}`} onClick={() => p.onSelectInvestigation(i.id)} disabled={disabled}>
              <span className="exp-title">{i.question}</span>
              <span className="exp-meta">Investigation &middot; {i.conclusion?.label ?? STATUS_WORDS[i.status]}</span>
            </button>
            {experiments.length > 0 && (
              <details className="exp-children" open={query !== "" || experiments.some((e) => e.id === p.selectedId) || undefined}>
                <summary className="exp-meta">{experiments.length} {experiments.length === 1 ? "experiment" : "experiments"}</summary>
                <ul className="exp-list">{experiments.map((e) => <li key={e.id}>{item(e)}</li>)}</ul>
              </details>
            )}
          </li>
        ))}
        {tree?.experiments.map((e) => <li key={e.id}>{item(e)}</li>)}
      </ul>
    </aside>
  );
}
