"""Experiment report (ADR-005 "Experiment report", PRD §1.5 and §10.5).

Built only from what the experiment saved: the experiment row, its job rows and the stored result
files (plus Claude-written labels from the feature dictionary). Nothing is run, and the worker is
never contacted, so the report cannot claim anything the experiment did not produce.

Every section that states numbers is tagged with its PRD §10.5 category. The report is built once
as a small document tree (``Report``) and rendered to a self-contained HTML file (inline CSS, no
external requests, prints cleanly) or to Markdown. All user and model text is escaped by the
renderers; builders only ever produce plain strings.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable

from aimd.api.paths_picture import PathPicture, draw
from aimd.api.plans import compared_label
from aimd.api.plans import signed as plan_points
from aimd.api.readings import reading
from aimd.contracts import Experiment, JobInfo, JobStatus, JobType, Note

# ---------------------------------------------------------------------------
# Categories (PRD §10.5)
# ---------------------------------------------------------------------------

MEASURED = "measured"
EXTRACTED = "extracted"
ESTIMATED = "estimated"
GENERATED = "generated"
OBSERVED = "observed"

CATEGORIES: dict[str, tuple[str, str]] = {
    MEASURED: ("Measured",
               "Read directly from the model on this prompt: output text, output probabilities and activations."),
    EXTRACTED: ("Extracted feature (transcoder)",
                "A feature of the pretrained transcoder and its activation on this prompt. Transcoders approximate "
                "the model's MLP layers, so features describe an approximation of the model."),
    ESTIMATED: ("Estimated attribution",
                "Attribution-graph weights: a linear estimate of how much one node influences another, computed "
                "from transcoders. Not a validated causal effect."),
    GENERATED: ("Generated description (Claude)",
                "A feature description written by Claude from example texts. Claude-written, not verified."),
    OBSERVED: ("Observed through intervention",
               "What changed when a feature was changed and the model was run again on this prompt."),
}

LABEL_MARK = "Claude-written, not verified"
HUMAN_LABEL_MARK = "written by a person, not verified"
INTERVENTION_CAVEAT = (
    "An effect shows this feature contributes to the output on this prompt. It does not show it is the only "
    "route, or that the model has a single mechanism."
)
LIMITATIONS = [
    "Evidence level 3 (a robust effect across a set of prompts) is not assessed: every result here is for one "
    "prompt.",
    "Attribution graphs are approximations built from transcoders: they leave out what the transcoders miss "
    "(error nodes) and their weights are estimates, not measured effects.",
    "Feature descriptions are written by Claude from example texts and have not been verified.",
    "Evidence thresholds are provisional (ADR-004) and were calibrated on one small model.",
    "This report lists only what the experiment saved; nothing was re-run to produce it.",
]

MAX_FEATURES = 10
MAX_TOP_TOKENS = 10
MAX_GRAPH_TARGETS = 3
MAX_NODES = 5
MAX_PATHS = 5
MAX_CIRCUIT_PATHWAYS = 8
MAX_APPLIED = 10
MAX_CHANGED = 5
MAX_REASONS = 12

# ---------------------------------------------------------------------------
# Document tree
# ---------------------------------------------------------------------------


@dataclass
class Block:
    """One piece of content. kind: p (paragraph), note, kv (key/value rows), table, list, pre, linked: (text, link) pairs,
    where a link is the anchor of a section of the same report or None, or picture: a drawing (aimd.api.paths_picture)."""

    kind: str
    data: Any
    tag: str | None = None  # a CATEGORIES key, when this block differs from its section's tag
    headers: list[str] | None = None  # tables only


@dataclass
class Section:
    title: str
    tag: str | None = None
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)
    anchor: str | None = None  # so that a "linked" block can point at it

    def add(self, kind: str, data: Any, tag: str | None = None, headers: list[str] | None = None) -> "Section":
        self.blocks.append(Block(kind, data, tag, headers))
        return self


@dataclass
class Report:
    title: str
    meta: list[tuple[str, str]]
    sections: list[Section]
    filename_stem: str


LabelLookup = Callable[[int, int], "dict | None"]
SavedResult = Callable[[str], "dict | None"]

# ---------------------------------------------------------------------------
# Formatting helpers (plain strings; escaping happens in the renderers)
# ---------------------------------------------------------------------------


def tok(s: Any) -> str:
    """A token shown with quotes so leading spaces are visible."""
    text = str(s).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f"'{text}'"


def pct(p: Any) -> str:
    try:
        return f"{float(p) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def pp(d: Any) -> str:
    try:
        return f"{float(d) * 100:+.1f} pp"
    except (TypeError, ValueError):
        return "n/a"


def num(x: Any, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def signed(x: Any, digits: int = 3) -> str:
    try:
        return f"{float(x):+.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def day(dt: datetime | None) -> str:
    return dt.date().isoformat() if dt else "n/a"


def stamp(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d %H:%M UTC") if dt else "n/a"


def slugify(text: str, max_len: int = 60) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:max_len].strip("-") or "experiment"


def experiment_title(exp: Experiment) -> str:
    if exp.title and exp.title.strip():
        return exp.title.strip()
    prompt = " ".join(exp.prompt.split())
    return prompt if len(prompt) <= 60 else prompt[:57] + "..."


def filename_stem(exp: Experiment) -> str:
    return f"{slugify(experiment_title(exp))}-{day(exp.created_at)}"


def _label_text(rec: dict | None) -> str | None:
    if not rec or not rec.get("label"):
        return None
    return str(rec["label"])


def _label_mark(rec: dict | None) -> str:
    return HUMAN_LABEL_MARK if rec and rec.get("source") == "human" else LABEL_MARK


def _token_at(tokens: list[str], pos: Any) -> str:
    try:
        return tok(tokens[int(pos)])
    except (TypeError, ValueError, IndexError):
        return "?"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


class _Builder:
    def __init__(self, exp: Experiment, jobs: list[JobInfo], saved: SavedResult, label_of: LabelLookup,
                 params_of: SavedResult, plans: dict | None = None, notes: list[Note] = ()):
        self.plans = plans
        self.notes = notes
        self.exp = exp
        self.jobs = jobs
        self.saved = saved
        self.label_of = label_of
        self.params_of = params_of
        self.results: dict[str, dict | None] = {}
        self.input_tokens: list[str] = []
        self.labels_used = False

    def result(self, job: JobInfo) -> dict | None:
        if job.job_id not in self.results:
            self.results[job.job_id] = self.saved(job.job_id) if job.status is JobStatus.succeeded else None
        return self.results[job.job_id]

    def finished(self, job_type: JobType) -> list[tuple[JobInfo, dict]]:
        out = []
        for j in self.jobs:
            if j.job_type is job_type and j.status is JobStatus.succeeded:
                r = self.result(j)
                if r is not None:
                    out.append((j, r))
        return out

    def label(self, layer: Any, feature: Any) -> str | None:
        try:
            text = _label_text(self.label_of(int(layer), int(feature)))
        except (TypeError, ValueError):
            return None
        if text:
            self.labels_used = True
        return text

    def label_mark(self, layer: Any, feature: Any) -> str:
        return _label_mark(self.label_of(int(layer), int(feature)))

    def feature_name(self, layer: Any, feature: Any, position: Any = None, with_label: bool = True) -> str:
        name = f"L{layer}:{feature}"
        if position is not None:
            name += f" at {_token_at(self.input_tokens, position)} (token {position})"
        lab = self.label(layer, feature) if with_label else None
        return f"{name} [{lab}]" if lab else name

    # -- sections ---------------------------------------------------------------------------
    def build(self, generated_at: datetime) -> Report:
        for _, r in self.finished(JobType.generate) + self.finished(JobType.extract_features) + \
                self.finished(JobType.attribute) + self.finished(JobType.intervene):
            if r.get("input_tokens"):
                self.input_tokens = list(r["input_tokens"])
                break
        title = experiment_title(self.exp)
        meta = [
            ("Report generated", stamp(generated_at)),
            ("Experiment created", stamp(self.exp.created_at)),
            ("Experiment id", self.exp.id),
        ]
        sections = [
            self.legend(),
            self.setup(),
            self.output(),
            self.features(),
            self.graphs(),
            self.circuits(),
            self.planned(),
            self.interventions(),
            self.record(),
            self.job_list(),
        ]
        return Report(title=title, meta=meta, sections=sections, filename_stem=filename_stem(self.exp))

    def legend(self) -> Section:
        s = Section("How to read this report")
        s.add("p", "Each section is tagged with the kind of claim it makes (PRD §10.5):")
        s.add("kv", [(CATEGORIES[k][0], CATEGORIES[k][1]) for k in CATEGORIES])
        s.add("p", "Limitations:")
        s.add("list", list(LIMITATIONS))
        return s

    def setup(self) -> Section:
        exp = self.exp
        s = Section("Prompt and configuration")
        s.add("pre", exp.prompt)
        load = exp.load
        rows = [("Model", load.model_id), ("Transcoder set", load.transcoder_set_id),
                ("Data type", load.dtype.value), ("Offload", load.offload.value),
                ("Lazy encoder / decoder", f"{load.lazy_encoder} / {load.lazy_decoder}")]
        repro = next((j.repro for j in self.jobs if j.status is JobStatus.succeeded and j.repro is not None), None)
        if repro is None:
            s.add("kv", rows)
            s.add("note", "No job has finished yet, so the exact model and transcoder revisions are not known.")
            return s
        sw = repro.software
        software = ", ".join(f"{k} {v}" for k, v in sw.model_dump().items() if v)
        rows += [
            ("Model revision", repro.model_revision),
            ("Transcoder revision", repro.transcoder_revision),
            ("Tokenizer", repro.tokenizer_repo),
            ("Input tokens", f"{len(repro.input_token_ids)} token ids: {repro.input_token_ids[:64]}"
                             + (" ..." if len(repro.input_token_ids) > 64 else "")),
            ("GPU", repro.device_name),  # not the worker's name: that is the computer's, and reports are shared
            ("Software", software or "n/a"),
        ]
        if repro.seed is not None:
            rows.append(("Seed", str(repro.seed)))
        s.add("kv", rows)
        revisions = {(j.repro.model_revision, j.repro.transcoder_revision)
                     for j in self.jobs if j.repro is not None}
        if len(revisions) > 1:
            s.add("note", "Jobs in this experiment ran with different model or transcoder revisions; each job's "
                          "revisions are in the exported job files.")
        s.add("p", "To reproduce: create an experiment with the same prompt, model, transcoder set and settings at "
                   "these revisions; the token ids above are sent with every job.")
        return s

    def output(self) -> Section:
        s = Section("Model output", tag=MEASURED)
        runs = self.finished(JobType.generate)
        if not runs:
            s.add("note", "No generate job has a saved result.")
            return s
        job, r = runs[-1]
        s.add("p", "Output text:")
        s.add("pre", str(r.get("output_text", "")))
        gen = job.repro.generation if job.repro is not None else None
        if gen is not None:
            s.add("kv", [("Generation", f"up to {gen.max_new_tokens} tokens, temperature {gen.temperature}, "
                                        f"top-p {gen.top_p}, seed {gen.seed}"),
                         ("Job", f"{job.job_id}, finished {stamp(job.finished_at)}")])
        top = list(r.get("next_token_top_k") or [])[:MAX_TOP_TOKENS]
        if top:
            s.add("p", "Most likely next tokens after the prompt:")
            s.add("table", [[str(i + 1), tok(t.get("token")), pct(t.get("prob"))] for i, t in enumerate(top)],
                  headers=["Rank", "Token", "Probability"])
        if len(runs) > 1:
            s.add("note", f"{len(runs)} generate jobs were saved; this is the newest.")
        return s

    def features(self) -> Section:
        s = Section("Top features", tag=EXTRACTED)
        runs = self.finished(JobType.extract_features)
        if not runs:
            s.add("note", "No feature extraction job has a saved result.")
            return s
        job, r = runs[-1]
        tokens = list(r.get("input_tokens") or self.input_tokens)
        feats = sorted(r.get("features") or [], key=lambda f: -float(f.get("activation", 0.0)))
        rows, any_label = [], False
        for f in feats[:MAX_FEATURES]:
            lab = self.label(f.get("layer"), f.get("feature"))
            any_label = any_label or bool(lab)
            rows.append([f"L{f.get('layer')}:{f.get('feature')}", f"{_token_at(tokens, f.get('position'))} "
                         f"({f.get('position')})", num(f.get("activation")),
                         f"{lab} ({self.label_mark(f['layer'], f['feature'])})" if lab else "not described yet"])
        s.add("p", f"The {len(rows)} strongest of {len(feats)} active features (all layers and tokens), "
                   f"from job {job.job_id}.")
        s.add("table", rows, headers=["Feature", "Token (position)", "Activation", "Description"])
        if any_label:
            s.add("note", "Descriptions are Claude-written, not verified, unless marked as written by a person.", tag=GENERATED)
        return s

    # -- graphs -----------------------------------------------------------------------------
    def graphs(self) -> Section:
        s = Section("Attribution graphs", tag=ESTIMATED)
        runs = self.finished(JobType.attribute)
        if not runs:
            s.add("note", "No attribution graph has a saved result.")
            return s
        s.add("p", "Paths are ranked by their weakest connection (the smallest absolute edge weight on the path) "
                   "and run through features and input tokens only; error nodes (what the transcoders miss) are "
                   "left out of paths but listed among the direct inputs. "
                   "Edge weights are estimated attributions, not measured effects.")
        self.labels_used = False
        for i, (job, r) in enumerate(runs, 1):
            s.children.append(self.graph(i, job, r))
        if self.labels_used:
            s.add("note", "Feature descriptions in [brackets] are Claude-written, not verified, unless a person wrote or corrected them.", tag=GENERATED)
        return s

    def graph(self, i: int, job: JobInfo, r: dict) -> Section:
        targets = list(r.get("logit_targets") or [])
        names = ", ".join(tok(t.get("token")) for t in targets[:MAX_GRAPH_TARGETS]) or "no target"
        g = Section(f"Graph {i}: explains {names}", tag=ESTIMATED)
        pruning = r.get("pruning") or {}
        tokens = list(r.get("input_tokens") or self.input_tokens)
        saved_tokens, self.input_tokens = self.input_tokens, tokens
        nodes = {n["id"]: n for n in r.get("nodes") or [] if "id" in n}
        incoming: dict[str, list[tuple[str, float]]] = {}
        for e in r.get("edges") or []:
            try:
                incoming.setdefault(e["target"], []).append((e["source"], float(e["weight"])))
            except (KeyError, TypeError, ValueError):
                continue
        for lst in incoming.values():
            lst.sort(key=lambda x: -abs(x[1]))
        g.add("kv", [("Job", f"{job.job_id}, finished {stamp(job.finished_at)}"),
                     ("Targets", "chosen by the user" if pruning.get("target_mode") == "chosen"
                      else "the most likely next tokens (automatic)"),
                     ("Size", f"{len(nodes)} nodes and {len(r.get('edges') or [])} edges shown, from "
                              f"{r.get('n_active_features', 'n/a')} active features"),
                     ("Explained by features", f"{pct(pruning['replacement_score'])} of the influence on the targets "
                      f"(replacement score); {pct(pruning['completeness_score'])} of each node's inputs on average, "
                      "weighted by influence (completeness score)"
                      if isinstance(pruning.get("replacement_score"), (int, float))
                      and isinstance(pruning.get("completeness_score"), (int, float))
                      else "not measured (graph built before these scores were saved)")])
        for t in targets[:MAX_GRAPH_TARGETS]:
            logit = f"l:{t.get('token_id')}"
            g.add("p", f"Target {tok(t.get('token'))}: model probability {pct(t.get('prob'))}.", tag=MEASURED)
            direct = incoming.get(logit, [])[:MAX_NODES]
            if direct:
                g.add("table", [[self.node_name(nodes, src), signed(w)] for src, w in direct],
                      headers=[f"Strongest direct inputs to {tok(t.get('token'))}", "Edge weight"])
            else:
                g.add("note", f"No edges into {tok(t.get('token'))} were saved with this graph.")
            paths = top_paths(incoming, logit, nodes)[:MAX_PATHS]
            if paths:
                g.add("picture", self.picture(nodes, [p for p, _ in paths], tok(t.get("token"))))
                g.add("table", [[str(k + 1), self.path_text(nodes, p), num(b)] for k, (p, b) in enumerate(paths)],
                      headers=["#", f"Top paths to {tok(t.get('token'))} (edge weights on the arrows)", "Weakest link"])
        if len(targets) > MAX_GRAPH_TARGETS:
            g.add("note", f"This graph explains {len(targets)} tokens; the first {MAX_GRAPH_TARGETS} are shown.")
        self.input_tokens = saved_tokens
        return g

    def node_name(self, nodes: dict[str, dict], node_id: str) -> str:
        n = nodes.get(node_id) or {}
        kind = n.get("kind") or node_id.split(":", 1)[0]
        if kind in ("feature", "f"):
            if n:
                return self.feature_name(n.get("layer"), n.get("feature"), n.get("position"))
            m = re.match(r"f:L(\d+):P(\d+):(\d+)$", node_id)
            return self.feature_name(m[1], m[3], m[2]) if m else node_id
        if kind in ("token", "t"):
            pos = n.get("position")
            return f"input {tok(n['label']) if n.get('label') is not None else _token_at(self.input_tokens, pos)} " \
                   f"(token {pos})"
        if kind in ("error", "e"):
            return f"error at layer {n.get('layer')}, token {n.get('position')} (what the transcoder misses)"
        if kind in ("logit", "l"):
            return f"output {tok(n['label'])}" if n.get("label") is not None else f"output token {node_id[2:]}"
        return node_id

    def picture(self, nodes: dict[str, dict], paths: list[list[tuple[str, float | None]]], target: str) -> PathPicture:
        pic = PathPicture(f"The main paths to {target}, from the words of the prompt (bottom) to the output (top)")
        for path in paths:
            for (a, w), (b, _) in zip(path, path[1:]):
                pic.edges[a, b] = w
            for node_id, _ in path:
                n = nodes.get(node_id) or {}
                kind = {"f": "feature", "t": "token", "l": "logit"}.get(k := n.get("kind") or node_id.split(":", 1)[0], k)
                at = _token_at(self.input_tokens, n.get("position"))
                if kind == "feature" and n.get("layer") is not None:
                    pic.nodes[node_id] = (int(n["layer"]), n.get("position") or 0, f"L{n['layer']}:{n.get('feature')} at {at}",
                                          self.label(n.get("layer"), n.get("feature")) or "")
                elif kind == "logit":
                    pic.nodes[node_id] = (PathPicture.TOP, len(self.input_tokens), f"output {target}", "")
                else:
                    pic.nodes[node_id] = (PathPicture.BOTTOM, n.get("position") or 0, f"input {at}", "")
        return pic

    def path_text(self, nodes: dict[str, dict], path: list[tuple[str, float | None]]) -> str:
        out = ""
        for node_id, w in path:  # w: weight of the edge to the next node
            out += self.node_name(nodes, node_id)
            if w is not None:
                out += f" ({signed(w)}) → "
        return out

    # -- circuits ---------------------------------------------------------------------------
    def circuits(self) -> Section:
        s = Section("Candidate circuits", tag=ESTIMATED)
        runs = self.finished(JobType.circuit)
        if not runs:
            s.add("note", "No circuit has a saved result.")
            return s
        s.add("p", "A candidate circuit is a small set of features that carries more of the graph's influence on one "
                   "output token than others do. It is an estimate read off the attribution graph, not proof that the "
                   "model works this way, and other sets of features can carry influence too. It counts as tested only "
                   "when switching it off reaches evidence level 2.")
        levels: dict[str, int] = {}
        for _, r in self.finished(JobType.intervene):
            if r.get("circuit_job_id") and r.get("evidence"):
                key = r["circuit_job_id"]
                levels[key] = max(int(r["evidence"].get("level", 0)), levels.get(key, 0))
        self.labels_used = False
        for i, (job, r) in enumerate(runs, 1):
            s.children.append(self.circuit(i, job, r, levels.get(job.job_id)))
        if self.labels_used:
            s.add("note", "Feature descriptions in [brackets] are Claude-written, not verified, unless a person wrote or corrected them.", tag=GENERATED)
        strong = [(j, r) for kind in (JobType.interact, JobType.heads) for j, r in self.finished(kind)]
        if strong:
            more = Section("Parts of circuits, tested in the model", tag=OBSERVED)
            for j, r in strong:
                more.add("p", f"{self._parts(r)} {reading(r)['text']} (job {j.job_id})")
            s.children.append(more)
        return s

    def _parts(self, r: dict) -> str:
        """Which features a test of two groups, or of attention heads, is about."""
        def names(sites: list[dict]) -> str:
            return ", ".join(self.feature_name(f["layer"], f["feature"], f["position"]) for f in sites)

        return (f"A: {names(r['a'])}. B: {names(r['b'])}." if r["kind"] == "interact" else
                f"Attention heads that carry {names([r['feature']])} to {tok(r['target']['token'])}.")

    def stronger(self, circuit_job_id: str) -> Section | None:
        """Enough alone, and well tested (ADR-016): the newest result of each."""
        found = [(name, [(j, r) for j, r in self.finished(kind) if r.get("circuit_job_id") == circuit_job_id])
                 for name, kind in (("Enough alone?", JobType.alone), ("On several prompts?", JobType.elsewhere))]
        if not any(runs for _, runs in found):
            return None
        s = Section("Stronger tests", tag=OBSERVED)
        for name, runs in found:
            if runs:
                j, r = runs[-1]
                said = reading(r)
                s.add("p", f"{name} {said['text']} (job {j.job_id})")
                if said.get("prompts"):
                    s.add("table", [[p["prompt"], "yes" if p["needed"] else "no", "yes" if p["enough"] else "no", p["text"]] for p in said["prompts"]],
                          headers=["Prompt", "Needed", "Enough alone", "Measured"])
        return s

    def circuit(self, i: int, job: JobInfo, r: dict, level: int | None) -> Section:
        target = tok(r["target"]["token"])
        c = Section(f"Circuit {i}: explains {target}" + (" (alternative)" if r.get("excluded") else ""), tag=ESTIMATED)
        feats = {f["id"]: f for f in r["features"]}
        tested = ("not tested" if level is None else f"tested: evidence level {level}"
                  + ("" if level >= 2 else ", so it is still only a candidate"))
        c.add("kv", [
            ("Job", f"{job.job_id}, finished {stamp(job.finished_at)}, from graph {r['graph_job_id']}"),
            ("Status", tested),
            ("Carries", f"{pct(r['share_carried'])} of the influence features can explain, including "
                        f"{pct(r['share_direct'])} that goes straight from the words to the output"),
            ("Features cannot explain", f"{pct(r['share_unexplained'])} of everything that drives the output"),
            ("Replacement score of the graph", pct(r.get("replacement_score"))),
            ("Settings", f"{len(feats)} features; broad features {'left out' if r.get('exclude_broad') else 'included'}"
                         + (f"; {len(r['excluded'])} features of earlier circuits left out" if r.get("excluded") else "")),
        ])
        c.add("table", [[self.feature_name(f["layer"], f["feature"], f["position"]) + (" (broad)" if f.get("broad") else ""),
                         pct(f["importance"]), "raises" if f["net"] >= 0 else "lowers"] for f in feats.values()],
              headers=["Feature (token)", "Share of explained influence through it", f"Net effect on {target}"])
        if (strong := self.stronger(job.job_id)) is not None:
            c.children.append(strong)
        shared = [g for g in r.get("groups") or [] if len(g["members"]) > 1]
        if shared:
            c.add("p", "Features at one word with similar connections:")
            c.add("list", [f"{_token_at(r['input_tokens'], g['position'])}: "
                           + ", ".join(f"L{feats[m]['layer']}:{feats[m]['feature']}" for m in g["members"])
                           + f" (together {pct(g['importance'])})" for g in shared])

        def step(node_id: str) -> str:
            if node_id.startswith("t:"):
                return f"input {_token_at(r['input_tokens'], node_id[3:])} (token {node_id[3:]})"
            return target if node_id.startswith("l:") else self.node_name({}, node_id)

        c.add("table", [[" → ".join(step(n) for n in p["nodes"]), pct(p["share"]),
                         "raises" if p["sign"] > 0 else "lowers", "yes" if p["in_circuit"] else "no"]
                        for p in (r.get("pathways") or [])[:MAX_CIRCUIT_PATHWAYS]],
              headers=["Strongest pathways", "Share", "Effect", "Through circuit features"])
        return c

    # -- planned experiments ------------------------------------------------------------------
    def planned(self) -> Section:
        s = Section("Planned experiments", tag=OBSERVED)
        rows = [p for p in (self.plans or {}).get("plans", []) if p["status"] in ("approved", "known")]
        if not rows:
            s.add("note", "No suggested experiment was approved.")
            return s
        t = self.plans["tally"]
        if not t["approved"]:
            s.add("p", "No suggested experiment was approved. The tests below had already been run by hand.")
        else:
            s.add("p", f"{t['approved']} suggested experiments were approved and {t['finished']} have finished. In {t['all_met']} of "
                       f"those, every part of the prediction came true. {t['level_2']} of the {t['about_output']} about the output "
                       "reached evidence level 2. Every approved experiment is listed, whatever its result. When many ideas are "
                       "tested, some pass by chance.")
        names = {**VERDICT_LABELS}
        if t.get("verdicts"):
            s.add("p", "Verdicts: " + ", ".join(f"{n} {names[k].lower()}" for k, n in t["verdicts"].items()) + f". {LUCK}")
        against = [f"{p['spec']['hypothesis']} {p['verdict']['against_graph']}" for p in rows
                   if (p.get("verdict") or {}).get("against_graph")]
        if against:
            s.add("p", "Results that go against the graph:")
            s.add("list", against)
        for i, p in enumerate(rows, 1):
            s.children.append(self.plan(i, p))
        return s

    def plan(self, i: int, p: dict) -> Section:
        v = p.get("verdict")
        s = Section(f"Experiment {i}: {p['spec']['hypothesis']}", tag=OBSERVED)
        s.add("p", f"Verdict: {v['label']}." if v else "No verdict.")
        for part in plan_sections(p):
            s.blocks += [Block("p", f"{part.title}:"), *part.blocks]
        return s

    # -- interventions ----------------------------------------------------------------------
    def interventions(self) -> Section:
        s = Section("Interventions", tag=OBSERVED)
        runs = self.finished(JobType.intervene)
        if not runs:
            s.add("note", "No intervention has a saved result.")
            return s
        s.add("p", "Each intervention changed transcoder features and ran the model again on the same prompt. "
                   "\"Attention fixed\" keeps the original attention patterns; \"attention free\" lets them "
                   "respond to the change.")
        for i, (job, r) in enumerate(runs, 1):
            s.children.append(self.intervention(i, job, r))
        return s

    def intervention(self, i: int, job: JobInfo, r: dict) -> Section:
        tokens = self.input_tokens
        applied = r.get("applied")
        echo = r.get("interventions") or []
        target_tok = (r.get("target_token") or {}).get("token")
        what = []
        for a in (applied or [{"intervention": iv} for iv in echo])[:3]:
            iv = a.get("intervention") or {}
            what.append(f"{iv.get('op') or 'set'} L{iv.get('layer')}:{iv.get('feature')}")
        n_iv = len(applied or echo)
        title = f"Intervention {i}: " + ", ".join(what) + (f" and {n_iv - 3} more" if n_iv > 3 else "")
        if r.get("circuit_job_id"):
            title = f"Intervention {i}: a whole circuit switched off ({n_iv} features)"
        sec = Section(title, tag=OBSERVED)
        sec.add("kv", [("Job", f"{job.job_id}, finished {stamp(job.finished_at)}")]
                + ([("Measured token", f"{tok(target_tok)} (baseline {pct(r['target_token'].get('prob'))})")]
                   if target_tok is not None else []))

        # What was changed
        rows = []
        for a in (applied or [])[:MAX_APPLIED]:
            iv = a.get("intervention") or {}
            ref = a.get("reference_max")
            flag = "OUT OF RANGE" if a.get("out_of_range") else "in range"
            rows.append([self.op_text(iv), self.feature_name(iv.get("layer"), iv.get("feature"), iv.get("position")),
                         f"{num(a.get('original_activation'))} → {num(iv.get('value'))}",
                         f"{flag} (corpus max {num(ref)})" if ref is not None else flag])
        if rows:
            sec.add("table", rows, headers=["Change", "Feature (token)", "Activation before → target", "Range"])
        elif echo:
            sec.add("table", [[self.op_text(iv), self.feature_name(iv.get("layer"), iv.get("feature"),
                                                                    iv.get("position")), num(iv.get("value"))]
                              for iv in echo[:MAX_APPLIED]], headers=["Change", "Feature (token)", "Target value"])
        if n_iv > MAX_APPLIED:
            sec.add("note", f"{n_iv} features were changed; the first {MAX_APPLIED} are listed.")
        if r.get("out_of_range"):
            sec.add("note", "Out of range: at least one target value is outside the range this feature reaches on "
                            "real text (negative, or above its corpus maximum), so the evidence is capped at "
                            "level 1.")

        # Runs: before → after for each attention mode
        run_list = r.get("runs")
        if not run_list:  # results saved before ADR-004: one legacy run
            base, mod = r.get("baseline_top_k") or [], r.get("modified_top_k") or []
            top = base[0] if base else {}
            after = next((t for t in mod if t.get("token_id") == top.get("token_id")), None)
            run_list = [{"mode": "frozen" if r.get("freeze_attention", True) else "free",
                         "baseline_top_k": base, "modified_top_k": mod, "kl_divergence": r.get("kl_divergence"),
                         "target_prob_before": top.get("prob"),
                         "target_prob_after": after.get("prob") if after else None,
                         "delta_target_prob": (float(after["prob"]) - float(top["prob"])) if after and top else None,
                         "generated_text": r.get("generated_text")}]
            if target_tok is None and top:
                target_tok = top.get("token")
            sec.add("note", "This result was saved before both attention modes were measured; it has one run.")
        mode_names = {"frozen": "Attention fixed", "free": "Attention free"}
        table = []
        for run in run_list:
            b = (run.get("baseline_top_k") or [{}])[0]
            m = (run.get("modified_top_k") or [{}])[0]
            table.append([mode_names.get(run.get("mode"), str(run.get("mode"))),
                          f"{pct(run.get('target_prob_before'))} → {pct(run.get('target_prob_after'))}",
                          pp(run.get("delta_target_prob")), num(run.get("kl_divergence")),
                          f"{tok(b.get('token'))} → {tok(m.get('token'))}" if b and m else "n/a"])
        sec.add("table", table, headers=["Mode", f"p({tok(target_tok) if target_tok is not None else 'top token'})"
                                                 " before → after", "Change", "KL divergence",
                                         "Top token before → after"])
        for run in run_list:
            if run.get("generated_text"):
                sec.add("p", f"Text generated with the intervention applied "
                             f"({mode_names.get(run.get('mode'), run.get('mode'))}):")
                sec.add("pre", str(run["generated_text"]))
        free = next((x for x in run_list if x.get("mode") == "free"), None)
        changed = (free or run_list[0]).get("changed_features") or []
        if changed:
            sec.add("table", [[self.feature_name(c.get("layer"), c.get("feature"), c.get("position")),
                               f"{num(c.get('before'))} → {num(c.get('after'))}"] for c in changed[:MAX_CHANGED]],
                    headers=["Downstream features that changed most", "Activation before → after"])

        # Evidence
        ev = r.get("evidence")
        if ev:
            sec.add("p", f"Evidence level {ev.get('level')}: {compared_label(r) if ev.get('level') == 2 else ev.get('label')}.")
            reasons = list(ev.get("reasons") or [])[:MAX_REASONS]
            if reasons:
                sec.add("list", reasons)
            controls = r.get("controls")
            if controls is not None:
                beaten = ev.get("controls_beaten")
                ran = (f"{len(controls)} ran" + (f"; the change was larger than {beaten} of them"
                                                  if beaten is not None else "")) if controls else "none ran"
                q = r.get("control_quality")
                if q:
                    ran += (f". Each control switched off {n_iv} random other active features: "
                            f"{pct(q['within_half'])} have an activation within 50% of the one they replace, "
                            f"{pct(q['same_layer'])} are in the same layer")
                sec.add("kv", [("Random sets" if r.get("circuit_job_id") else "Comparisons", ran)]
                        + ([("Note", str(r["controls_note"]))] if r.get("controls_note") else []))
            direction = {"agrees": "agrees with the attribution graph's prediction",
                         "disagrees": "is opposite to the attribution graph's prediction",
                         "not_in_graph": "could not be compared: the intervened features have no edge to the token "
                                         "in the graph",
                         "no_graph": "not checked: no saved graph explains this token"}.get(ev.get("graph_direction"))
            if direction:
                sec.add("p", f"Direction of the change: {direction}.", tag=ESTIMATED)
        else:
            sec.add("note", "Evidence level not assessed: this result was saved before evidence levels were added.")
        sec.add("note", INTERVENTION_CAVEAT)

        # Reproduction
        rep = r.get("reproduction")
        params = self.params_of(job.job_id) or {}
        if rep:
            verdict = "matches" if rep.get("matches") else "does NOT match"
            sec.add("p", f"Reproduction: this run re-ran job {rep.get('of_job_id')} and {verdict} it (largest "
                         f"difference {num(rep.get('max_abs_diff'), 6)}, tolerance {rep.get('tolerance')}).")
        elif params.get("reproduces_job_id"):
            sec.add("note", f"This run re-ran job {params['reproduces_job_id']}, but the comparison was not saved.")
        return sec

    @staticmethod
    def op_text(iv: dict) -> str:
        op = iv.get("op")
        if op == "scale":
            return f"scale x{iv.get('scale')}"
        if op == "patch":
            src = iv.get("source") or {}
            where = f"experiment {src['experiment_id']}" if src.get("experiment_id") else "this prompt"
            return f"patch from token {src.get('position')} of {where}"
        if op in ("suppress", "set"):
            return op
        return "set (legacy)"

    # -- research record and jobs -----------------------------------------------------------
    def record(self) -> Section:
        exp = self.exp
        s = Section("Research record")
        s.add("p", "Written by the researcher; not a measurement.")
        s.add("kv", [("Hypothesis", exp.hypothesis or "not recorded"),
                     ("Expected result", exp.expected_result or "not recorded"),
                     ("Observed result", exp.observed_result or "not recorded"),
                     ("Status", exp.validation_status.value)])
        if exp.notes:
            s.add("p", "Notes:")
            s.add("pre", exp.notes)
        add_notes(s, self.notes)
        return s

    def job_list(self) -> Section:
        s = Section("Jobs")
        if not self.jobs:
            s.add("note", "This experiment has no jobs.")
            return s
        rows = []
        for j in self.jobs:
            saved = "saved" if self.result(j) is not None else ("not fetched" if j.status is JobStatus.succeeded
                                                                else "none")
            rows.append([j.job_id, j.job_type.value, j.status.value, stamp(j.finished_at), saved, "saved" if self.params_of(j.job_id) else "not saved"])
        s.add("table", rows, headers=["Job", "Type", "Status", "Finished", "Result", "Settings"])
        if any(r[5] == "not saved" for r in rows):
            s.add("note", "Jobs whose settings are \"not saved\" ran before the app kept them. What is known about them: the model, versions, seed and "
                          "tokens, and what the result itself says.")
        if any(j.status is JobStatus.succeeded and self.result(j) is None for j in self.jobs):
            s.add("note", "Results marked \"not fetched\" have not been opened in the app yet, so they are not in "
                          "this report. Open them, then download the report again.")
        return s


def add_notes(s: Section, notes: Iterable[Note], about: Callable[[Note], str] = lambda n: "" if n.target == "experiment" else f" on this {n.target}") -> None:
    """The user's notes. Marked as such, because a note is never evidence (ADR-012 decision 2)."""
    for n in notes:
        s.add("p", f"{'Note from the opened project file' if n.from_file else 'Your note'}{about(n)}, {day(n.updated_at)}. Not a measurement.")
        s.add("pre", n.text)


VERDICT_LABELS = {"supported": "Supported by intervention", "partial": "Partially supported", "not_supported": "Not supported",
                  "inconclusive": "Inconclusive", "invalid": "Invalid experiment"}
LUCK = "In our saved data, about 1 in 23 random features passed the first test by luck, before the second run was added."
CHECK_WORDS = {"passed": "passed", "failed": "failed", "partly": "partly", "warning": "warning", "skipped": "skipped", "not_possible": "not possible"}


def _other_reason(spec: dict, out: dict | None) -> str:
    """When the result shows that the reason given beforehand is not what happened."""
    if out and spec["template"] == "direct" and out["parts"][0]["met"] is False:
        return "The answer did not fall as much as predicted to begin with, so this test cannot say whether the feature acts mostly directly."
    if out and out["parts"] and out["parts"][0]["met"] is False and spec["template"] != "across":
        moved = float(out["parts"][0]["measured"].split()[0].rstrip("%"))
        if moved * (-1 if spec["prediction"]["direction"] == "down" else 1) <= -1:
            return f"{'B' if spec['template'] == 'contributes' else 'It'} moved in the other direction instead."
    if out and (out.get("interaction") or {}).get("label") == "They pull in opposite directions":
        return "The two work against each other."
    return ""


def plan_sections(p: dict) -> list[Section]:
    """One planned experiment in the order the PRD asks for: hypothesis, graph, settings, expected and observed result,
    comparison, limitations, conclusion."""
    spec, out, v = p["spec"], p["outcome"], p.get("verdict")
    known = p["status"] == "known"
    when = ("The test had already been run before this prediction was written, so it does not count." if known
            else f"Locked {p['approved_at'][:16].replace('T', ' ')} UTC, before the test ran.")

    def names(features: list[dict]) -> str:
        return ", ".join(f"L{f['layer']}:{f['feature']}" + (", at every word where the graph of each prompt has it" if spec["template"] == "across" else
                                                            f" at {tok(f['word'])} (token {f['position']})") + (f" ({f['label']}; {f['label_status']})" if f.get("label") else "")
                         for f in features)

    hypothesis = Section("Hypothesis").add("p", spec["hypothesis"])
    graph = Section("Original graph", tag=ESTIMATED).add("kv", [
        ("Graph job", spec["graph_job_id"]),
        ("Why it was suggested (an estimate, not evidence)", spec["why_suggested"]["text"])], tag=ESTIMATED)
    runs = [[t["name"], str(t["params"]["controls"]) if t["params"]["controls"] else "none", j or "not started"]
            for t, j in zip(spec["tests"], [*p["job_ids"], *[""] * len(spec["tests"])])]
    runs += [[t["name"], "none", j or "not needed"]
             for t, j in zip(spec.get("confirm") or [], [*(p.get("confirm_job_ids") or []), *[""] * len(spec.get("confirm") or [])])]
    settings = Section("Intervention details").add("kv", [("Features (tokens are counted from 0)", names(spec["features"]))] + (
        [("Watched", names(spec["watch"]))] if spec["watch"] else []))
    settings.add("table", runs, headers=["Run", "Comparisons asked for", "Job"])
    old = (" Under the rules this test was approved with, one similar feature, or the tested one itself, could be used several times, at different words."
           if spec["prediction"]["beats_controls"] and spec["template_version"] < 6 and not spec["tests"][0]["params"]["circuit_job_id"] else "")
    expected = Section("Expected result").add("kv", [
        ("Prediction", f"{spec['prediction']['text']} {when}{old}"), ("A possible reason if it fails, written before the test", spec["if_not"]), ("Other explanation", spec["rival"])])

    observed = Section("Observed result", tag=OBSERVED)
    comparison = Section("Comparison", tag=OBSERVED)
    if out is None:
        observed.add("note", f"Status: {p['state']}." + (f" {p['message']}" if p.get("message") else ""))
    else:
        said = {True: "yes", False: "no", None: "open" if spec["template"] == "across" else "could not be checked"}
        observed.add("table", [[x["text"], x["measured"], said[x["met"]]] for x in out["parts"]],
                     headers=["Predicted", "Measured", "Came true"])
        if a := out.get("answer"):
            lost = -a["moved"] / a["before"] * 100 if a["before"] > 0 else 0
            share = "" if a["moved"] > -0.0005 or not lost else f", which is {lost:.0f}% of it" if lost >= 1 else ", which is less than 1% of it"
            observed.add("p", f"The answer {tok(spec['target']['token'])} had {pct(a['before'])} before the change. It moved {plan_points(a['moved'])}{share}"
                         + (f" ({plan_points(a['fixed'])} with attention fixed)" if a["fixed"] is not None else "") + ".")
        if out.get("interaction"):
            observed.add("p", f"{out['interaction']['label']}. {out['interaction']['text']}")
        if other := _other_reason(spec, out):
            observed.add("p", other)
        if out["evidence_level"] is not None:
            observed.add("p", f"Effect on the output, by fixed cut-offs: level {out['evidence_level']}. {(out['evidence_label'] or '').rstrip('.')}.")
    if v and v["against_graph"]:
        comparison.add("note", v["against_graph"])
    if v and v["checks"]:
        comparison.add("table", [[c["name"], CHECK_WORDS[c["status"]], c["text"]] for c in v["checks"]], headers=["Check", "Result", "Details"])
    comparison.add("kv", [("What this says about the other explanation", v["rival"] if v else spec["rival_ruled_out"])])
    limits = Section("Limitations").add("list", [
        *(n for n in spec["checks"]["notes"] if not n.startswith("It also shows whether")), "The cut-offs behind the verdict are provisional (ADR-010).",
        *(["Only the listed prompts were tested.",
           "Each prompt was tested with the answer that is shown for it. Where that is another kind of answer than on the first prompt, the "
           "result says little about the question."] if spec["template"] == "across" else ["Only these two prompts were tested."] if spec["template"] == "two_prompts" else ["Only this prompt was tested."]),
        *(["\"Again at half strength\" in the prediction means at least a quarter of the full effect, not the full size again."]
          if "again at half strength" in spec["prediction"]["text"] else [])])
    end = Section("Conclusion", tag=OBSERVED)
    if v:
        end.add("p", f"{v['label']}. {v['conclusion']}").add("list", v["reasons"])
    else:
        end.add("p", "No verdict: " + ("the prediction was written after the test." if known else "the experiment has not finished, or it "
                                       "was approved before verdicts existed."))
    return [hypothesis, graph, settings, expected, observed, comparison, limits, end]


def build_plan_report(exp: Experiment, plan: dict, generated_at: datetime) -> Report:
    """The validation report of one experiment (ADR-010 decision 10)."""
    return Report(title=f"Validation: {plan['spec']['hypothesis']}", meta=[
        ("Report generated", stamp(generated_at)), ("Prompt", exp.prompt), ("Model", exp.load.model_id),
        ("Features", exp.load.transcoder_set_id), ("Experiment id", exp.id)],
        sections=plan_sections(plan), filename_stem=f"{filename_stem(exp)}-validation-{plan['id'][:8]}")


def _is_error(node_id: str, nodes: dict[str, dict]) -> bool:
    n = nodes.get(node_id) or {}
    return (n.get("kind") or node_id.split(":", 1)[0]) in ("error", "e")


def top_paths(incoming: dict[str, list[tuple[str, float]]], target: str, nodes: dict[str, dict],
              beam: int = 50, fan_in: int = 10, max_depth: int = 8) -> list[tuple[list[tuple[str, float | None]], float]]:
    """Strongest paths into ``target``, found backwards with a beam search. A path's strength is
    its weakest edge (smallest |weight|). Returns [(path, strength)], strongest first; a path is
    [(node_id, weight of the edge leaving it or None for the target)], source first.

    Error nodes (what the transcoders miss) are left out: they are sources with no meaning of
    their own, and they would otherwise start most paths. Their size shows in the direct inputs."""
    incoming = {h: [(s, w) for s, w in ins if not _is_error(s, nodes)] for h, ins in incoming.items()}
    beams: list[tuple[list[tuple[str, float]], float]] = [([], float("inf"))]
    heads = [target]
    done: list[tuple[list[tuple[str, float]], float]] = []
    for _ in range(max_depth):
        nxt: list[tuple[list[tuple[str, float]], float, str]] = []
        for (edges, strength), head in zip(beams, heads):
            ins = incoming.get(head, [])[:fan_in]
            seen = {head} | {s for s, _ in edges}
            ins = [(s, w) for s, w in ins if s not in seen]
            if not ins:
                if edges:
                    done.append((edges, strength))
                continue
            for src, w in ins:
                nxt.append(([(src, w)] + edges, min(strength, abs(w)), src))
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[1])
        nxt = nxt[:beam]
        beams = [(e, s) for e, s, _ in nxt]
        heads = [h for _, _, h in nxt]
    else:
        done.extend(b for b in beams if b[0])
    done.sort(key=lambda x: -x[1])
    out = []
    seen_paths = set()
    for edges, strength in done:
        key = tuple(s for s, _ in edges)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        out.append(([(s, w) for s, w in edges] + [(target, None)], strength))
    return out


def build_report(exp: Experiment, jobs: list[JobInfo], saved: SavedResult, label_of: LabelLookup,
                 params_of: SavedResult, generated_at: datetime, plans: dict | None = None, notes: list[Note] = ()) -> Report:
    return _Builder(exp, jobs, saved, label_of, params_of, plans, notes).build(generated_at)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { font: 14px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #1d2330;
       margin: 0; background: #fff; }
main { max-width: 960px; margin: 0 auto; padding: 32px 24px 48px; }
h1 { font-size: 24px; margin: 0 0 8px; }
h2 { font-size: 18px; margin: 32px 0 8px; padding-bottom: 4px; border-bottom: 2px solid #d9dde5; }
h3 { font-size: 15px; margin: 20px 0 6px; }
.meta { color: #5a6272; margin: 0 0 8px; }
.meta span { display: inline-block; margin-right: 18px; overflow-wrap: anywhere; max-width: 100%; }
.tag { display: inline-block; font-size: 11px; font-weight: 600; line-height: 1.6; padding: 0 8px;
       border-radius: 9px; border: 1px solid; vertical-align: middle; margin-left: 6px; white-space: nowrap; }
.tag-measured { color: #0b5a2a; background: #e4f5ea; border-color: #9fd3b0; }
.tag-extracted { color: #234a8a; background: #e6eefb; border-color: #a9c0ea; }
.tag-estimated { color: #7a4a00; background: #fdf1dc; border-color: #ebc78a; }
.tag-generated { color: #6b2c7a; background: #f6e8fa; border-color: #d6aee2; }
.tag-observed { color: #8a1f2b; background: #fbe7e9; border-color: #e6a8b0; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 13px; }
th, td { border: 1px solid #d9dde5; padding: 4px 8px; text-align: left; vertical-align: top;
         overflow-wrap: anywhere; }
th { background: #f3f5f8; font-weight: 600; }
table.kv th { width: 28%; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f7f9; border: 1px solid #e1e4ea;
      border-radius: 4px; padding: 8px 10px; font: 13px/1.45 Consolas, "Courier New", monospace; margin: 6px 0; }
.note { border-left: 3px solid #b8bfcc; background: #f6f7f9; padding: 6px 10px; margin: 8px 0; color: #3b4352; }
ul { margin: 4px 0 12px; padding-left: 22px; }
figure { margin: 8px 0 12px; }
figure svg { max-width: 100%; height: auto; border: 1px solid #e1e4ea; border-radius: 4px; }
figcaption { color: #5a6272; font-size: 12px; }
section.sub { margin-left: 4px; padding-left: 12px; border-left: 2px solid #eef0f4; }
footer { margin-top: 40px; color: #5a6272; font-size: 12px; }
@media print {
  body { font-size: 11pt; }
  main { max-width: none; padding: 0; }
  h2 { break-after: avoid; }
  h3 { break-after: avoid; }
  table, pre, .note, figure { break-inside: avoid; }
  .tag, th, pre, .note { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
}
"""


def _e(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _tag_html(tag: str | None) -> str:
    if not tag:
        return ""
    return f'<span class="tag tag-{tag}">{_e(CATEGORIES[tag][0])}</span>'


def _block_html(b: Block, section_tag: str | None) -> str:
    tag = _tag_html(b.tag) if b.tag and b.tag != section_tag else ""
    if b.kind == "p":
        return f"<p>{_e(b.data)}{tag}</p>"
    if b.kind == "linked":
        inside = "".join('<a href="#{}">{}</a>'.format(_e(link), _e(x)) if link else _e(x) for x, link in b.data)
        return f"<p>{inside}{tag}</p>"
    if b.kind == "note":
        return f'<div class="note">{_e(b.data)}{tag}</div>'
    if b.kind == "pre":
        return f"<pre>{_e(b.data)}</pre>{tag}"
    if b.kind == "list":
        return f"<ul>{''.join(f'<li>{_e(x)}</li>' for x in b.data)}</ul>{tag}"
    if b.kind == "kv":
        rows = "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in b.data)
        return f'{tag}<table class="kv"><tbody>{rows}</tbody></table>'
    if b.kind == "table":
        head = "".join(f"<th>{_e(h)}</th>" for h in (b.headers or []))
        rows = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in b.data)
        return f"{tag}<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
    if b.kind == "picture":
        return f'<figure>{draw(b.data)}<figcaption>{_e(b.data.title)}{tag}</figcaption></figure>'
    raise ValueError(f"unknown block kind {b.kind!r}")


def _section_html(s: Section, level: int) -> str:
    h = f"h{min(level, 4)}"
    at = f' id="{_e(s.anchor)}"' if s.anchor else ""
    parts = [f"<{h}{at}>{_e(s.title)}{_tag_html(s.tag)}</{h}>"]
    parts += [_block_html(b, s.tag) for b in s.blocks]
    parts += [_section_html(c, level + 1) for c in s.children]
    cls = ' class="sub"' if level > 2 else ""
    return f"<section{cls}>{''.join(parts)}</section>"


def render_html(report: Report) -> str:
    meta = "".join(f"<span><strong>{_e(k)}:</strong> {_e(v)}</span>" for k, v in report.meta)
    body = "".join(_section_html(s, 2) for s in report.sections)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(report.title)}: report</title><style>{_CSS}</style></head>"
        f"<body><main><h1>{_e(report.title)}</h1><p class=\"meta\">{meta}</p>{body}"
        "<footer>Made by AI Model Debugger from saved results only. Nothing was re-run to produce this report."
        "</footer></main></body></html>\n"
    )


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#!~])")


def _m(s: Any) -> str:
    """Escape text for Markdown: no markup, links or raw HTML survive, and it stays on one line."""
    text = " ".join(str(s).splitlines())
    return _MD_SPECIAL.sub(r"\\\1", text)


def _md_tag(tag: str | None) -> str:
    return f" `[{CATEGORIES[tag][0]}]`" if tag else ""


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def _block_md(b: Block, section_tag: str | None) -> str:
    tag = _md_tag(b.tag) if b.tag and b.tag != section_tag else ""
    if b.kind == "p":
        return f"{_m(b.data)}{tag}"
    if b.kind == "linked":
        return "".join(f"[{_m(x)}](#{link})" if link else _m(x) for x, link in b.data) + tag
    if b.kind == "note":
        return f"> {_m(b.data)}{tag}"
    if b.kind == "pre":
        return _fence(str(b.data)) + (f"\n{tag.strip()}" if tag else "")
    if b.kind == "list":
        return "\n".join(f"- {_m(x)}" for x in b.data) + (f"\n\n{tag.strip()}" if tag else "")
    if b.kind == "kv":
        return (f"{tag.strip()}\n\n" if tag else "") + "\n".join(f"- **{_m(k)}:** {_m(v)}" for k, v in b.data)
    if b.kind == "table":
        headers = b.headers or [""] * (len(b.data[0]) if b.data else 1)
        lines = ["| " + " | ".join(_m(h) for h in headers) + " |", "|" + "---|" * len(headers)]
        lines += ["| " + " | ".join(_m(c) for c in row) + " |" for row in b.data]
        return (f"{tag.strip()}\n\n" if tag else "") + "\n".join(lines)
    if b.kind == "picture":
        return f"_{_m(b.data.title)}: the web page version of this report has a picture._"
    raise ValueError(f"unknown block kind {b.kind!r}")


def _section_md(s: Section, level: int) -> str:
    at = f'<a id="{s.anchor}"></a>\n\n' if s.anchor else ""
    parts = [f"{at}{'#' * min(level, 6)} {_m(s.title)}{_md_tag(s.tag)}"]
    parts += [_block_md(b, s.tag) for b in s.blocks]
    parts += [_section_md(c, level + 1) for c in s.children]
    return "\n\n".join(parts)


def render_markdown(report: Report) -> str:
    meta = "\n".join(f"- **{_m(k)}:** {_m(v)}" for k, v in report.meta)
    body = "\n\n".join(_section_md(s, 2) for s in report.sections)
    return (f"# {_m(report.title)}\n\n{meta}\n\n{body}\n\n---\n\n"
            "Made by AI Model Debugger from saved results only. Nothing was re-run to produce this report.\n")
