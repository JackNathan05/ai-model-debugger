"""Fake runtime: same interface as TorchRuntime, no torch, deterministic results.

Used with WORKER_DRY_RUN=1 for API/UI development and by the tests. Results are
well-formed contracts.*Result models derived from the prompt / token ids, so the same
request always gives the same answer.

Test hooks (prompt substrings): "__oom__" fails with out_of_memory, "__boom__" with internal,
"__fail_in_intervention__" fails an intervene job while its intervention is applied.
"""

from __future__ import annotations

import math
import platform
import random
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from aimd import activations as act
from aimd import fitcheck
from aimd.contracts import (
    ActivationChange,
    ActiveFeature,
    AloneParams,
    AloneResult,
    AloneRun,
    AttributeParams,
    AttributeResult,
    CaptureActivationsParams,
    CaptureActivationsResult,
    CircuitParams,
    CollectFiringsParams,
    CollectFiringsResult,
    ControlRun,
    ElsewhereParams,
    ElsewhereResult,
    ErrorCode,
    ExtractFeaturesParams,
    ExtractFeaturesResult,
    FeatureFirings,
    FeatureSite,
    GenerateParams,
    GenerateResult,
    GraphEdge,
    GraphNode,
    HeadHold,
    HeadShare,
    HeadsParams,
    HeadsResult,
    InteractParams,
    InteractResult,
    InteractRun,
    InterveneParams,
    InterveneResult,
    InterventionRun,
    JobRequest,
    JobType,
    LoadConfig,
    PromptTest,
    ReproMetadata,
    SoftwareVersions,
    SuggestParams,
    TokenProb,
    SwapGroupResult,
    SwapProb,
    SwapsParams,
    SwapsResult,
    WordEffect,
    WordsParams,
    WordsResult,
    WorkerCapabilities,
)
from aimd.registry import Registry, load_registry
from aimd.worker.odds import extra, share_kept, words_of
from aimd.worker import JobFailure, ProgressFn, RunOutcome, resolve_load
from aimd.worker import interventions as ivx
from aimd.worker.circuits import CircuitGraph, find_circuit
from aimd.worker.suggest import ActiveFeatures, rated_highest, suggest

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
BOS_ID = 0
VOCAB = [" Paris", " the", " a", " London", " France", " Berlin", " capital", " city", ".", ","]
TOP_K = 10


def _h(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def _vocab_id(word: str, vocab_size: int) -> int:
    return 1 + _h("tok", word) % (vocab_size - 1)


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


class FakeRuntime:
    def __init__(
        self,
        registry: Registry | None = None,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        worker_id: str = "fake-worker",
        address: str = "localhost:8001",
        free_memory_gb: float = 22.0,
        total_memory_gb: float = 24.0,
        delay_s: float = 0.0,
    ):
        self.registry = registry or load_registry()
        self.data_dir = Path(data_dir)
        self.worker_id = worker_id
        self.address = address
        self.free_memory_gb = free_memory_gb
        self.total_memory_gb = total_memory_gb
        self.delay_s = delay_s
        self.loaded: LoadConfig | None = None
        self.load_count = 0
        self.graphs: dict[str, tuple[list[int], AttributeResult]] = {}  # by job id, for circuit jobs
        self.last_tokens: list[int] | None = None  # for tests: ids the last job actually ran on
        self._hooks: list[float] = []  # logit shifts of interventions in progress (see _hooked)

    # ------------------------------------------------------------------ capabilities
    def _software(self) -> SoftwareVersions:
        return SoftwareVersions(python=platform.python_version(), torch="none (dry run)")

    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            worker_id=self.worker_id,
            address=self.address,
            device_name="Fake GPU (dry run)",
            compute_capability=(8, 9),
            total_memory_gb=self.total_memory_gb,
            free_memory_gb=self.free_memory_gb,
            host_ram_gb=64.0,
            native_bf16=True,
            loaded_model_id=self.loaded.model_id if self.loaded else None,
            loaded_transcoder_set_id=self.loaded.transcoder_set_id if self.loaded else None,
            cached_assets=[m.id for m in self.registry.models] + [t.id for t in self.registry.transcoder_sets],
            software=self._software(),
        )

    # ------------------------------------------------------------------ helpers
    def _ensure_loaded(self, request: JobRequest) -> None:
        if self.loaded == request.load:
            return
        self.loaded = None
        fc = fitcheck.check(self.registry, request.load, self.capabilities(), JobType(request.params.kind))
        if not fc.fits:
            raise JobFailure(
                ErrorCode.does_not_fit,
                f"This configuration needs about {fc.estimated_gb} GB of GPU memory but only "
                f"{fc.available_gb} GB is available on this worker.",
                "; ".join(fc.suggestions) or None,
            )
        self.loaded = request.load
        self.load_count += 1

    def _tokenize(self, request: JobRequest, vocab_size: int) -> tuple[list[int], list[str]]:
        if request.input_token_ids is not None:
            ids = list(request.input_token_ids)
            strs = [self._tok_str(i) for i in ids]
            return ids, strs
        words = request.params.prompt.split()
        words = [w if i == 0 else " " + w for i, w in enumerate(words)]
        return [BOS_ID] + [_vocab_id(w, vocab_size) for w in words], ["<|bos|>"] + words

    @staticmethod
    def _tok_str(token_id: int) -> str:
        return "<|bos|>" if token_id == BOS_ID else f"<{token_id}>"

    def _next_token_dist(self, ids: list[int], vocab_size: int, k: int = TOP_K, shift: int = 0) -> list[TokenProb]:
        logits = [5.0 - i * 0.7 + ((_h("l", *ids, i, shift) % 100) / 200.0) for i in range(len(VOCAB))]
        probs = _softmax(logits)
        out = [TokenProb(token=w, token_id=_vocab_id(w, vocab_size), prob=round(p * 0.9, 6))
               for w, p in zip(VOCAB, probs)]
        return sorted(out, key=lambda t: -t.prob)[:k]

    # ------------------------------------------------------------------ run
    def run(self, job_id: str, request: JobRequest, progress: ProgressFn) -> RunOutcome:
        model, tc = resolve_load(self.registry, request.load)
        if isinstance(request.params, (CircuitParams, SuggestParams)):  # like the real one: never loads the model
            p = request.params
            result, ids = self._circuit(p) if isinstance(p, CircuitParams) else self._suggest(p, tc.width)
            progress(1.0, "done")
            return RunOutcome(result, self._repro(request, ids, 0, None), "dry run (fake results)")
        progress(0.05, "loading model")
        self._ensure_loaded(request)
        if isinstance(request.params, CollectFiringsParams):
            progress(1.0, "done")
            return RunOutcome(self._collect_firings(request.params), self._repro(request, [], 0, None),
                              "dry run (fake results)")
        prompt = request.params.prompt
        if "__oom__" in prompt:
            raise JobFailure(ErrorCode.out_of_memory, "The GPU ran out of memory (simulated).",
                             "Use float16 or enable lazy_encoder.")
        if "__boom__" in prompt:
            raise RuntimeError("simulated internal failure")

        ids, strs = self._tokenize(request, model.vocab_size)
        if not ids:
            raise JobFailure(ErrorCode.invalid_request, "The prompt is empty.")
        bad = [t for t in ids if not 0 <= t < model.vocab_size]
        if bad:
            raise JobFailure(ErrorCode.invalid_request, f"Token ids out of range for {model.id}: {bad[:5]}")
        self.last_tokens = ids
        progress(0.3, "running")
        if self.delay_s:
            until = time.monotonic() + self.delay_s
            while (left := until - time.monotonic()) > 0:
                time.sleep(min(left, 0.05))
                if (check := getattr(progress, "check", None)) is not None:
                    check()  # a pretend job can be stopped too

        p = request.params
        seed = 0
        generation = None
        if isinstance(p, GenerateParams):
            seed, generation = p.generation.seed, p.generation
            result = self._generate(ids, strs, p, model.vocab_size)
        elif isinstance(p, CaptureActivationsParams):
            result = self._capture(job_id, ids, strs, p, model, request)
        elif isinstance(p, ExtractFeaturesParams):
            result = self._extract(ids, strs, p, model, tc)
        elif isinstance(p, AttributeParams):
            result = self._attribute(ids, strs, p, model, tc)
            self.graphs[job_id] = (ids, result)
        elif isinstance(p, InterveneParams):
            if p.generation is not None:
                seed, generation = p.generation.seed, p.generation
            result = self._intervene(ids, p, model, tc)
        elif isinstance(p, (AloneParams, InteractParams, HeadsParams, ElsewhereParams)):
            result = self._advanced(ids, p, model, tc)
        elif isinstance(p, WordsParams):
            result = self._words(ids, p, model)
        elif isinstance(p, SwapsParams):
            result = self._swaps(p, model)
        else:  # pragma: no cover
            raise JobFailure(ErrorCode.invalid_request, f"Unknown job kind {p.kind!r}")

        repro = self._repro(request, ids, seed, generation)
        progress(1.0, "done")
        return RunOutcome(result, repro, "dry run (fake results)")

    @staticmethod
    def _collect_firings(p: CollectFiringsParams) -> CollectFiringsResult:
        """Each feature fires on about 1 in 20 tokens. Never saved by the API: it won't match a real dictionary."""
        return CollectFiringsResult(n_contexts=len(p.contexts), features=[
            FeatureFirings(layer=r.layer, feature=r.feature, firings=[
                (c, pos, 0.5 + _h("fire", r.layer, r.feature, c, pos) % 100 / 10)
                for c, toks in enumerate(p.contexts) for pos in range(1, len(toks))
                if _h("on", r.layer, r.feature, c, pos) % 20 == 0]) for r in p.features])

    def _circuit(self, p: CircuitParams):
        g, ids = self._circuit_graph(p.graph_job_id)
        return find_circuit(g, p), ids

    def _suggest(self, p: SuggestParams, width: int):
        g, ids = self._circuit_graph(p.graph_job_id)

        def active(tokens: list[int], extra: list[tuple[tuple[int, int, int], float]]) -> ActiveFeatures:
            sites = [((layer, pos, f), v) for layer in range(1 + int(g.features[:, 0].max())) for pos in range(1, len(tokens))
                     for f, v in self._active(tokens, layer, pos, width).items()] + extra
            return ActiveFeatures(np.array([s for s, _ in sites]), np.array([v for _, v in sites]))

        other = self.graphs.get(p.other_graph_job_id or "")
        # The fake graph's features are made up apart from the fake model's active ones, so they are added here.
        # In the other prompt, every second feature of the circuit fires at the last word.
        mine = [((int(a), int(b), int(c)), float(v)) for (a, b, c), v in zip(g.features, g.activations)]
        theirs = [((r.layer, len(other[0]) - 1, r.feature), 1.0) for r in (p.circuit or [])[::2]] if other else []
        source = self.graphs.get(p.swap_graph_job_id or "")
        return suggest(g, active(ids, mine), p, active(other[0], theirs) if other else None,
                       active(source[0], []) if source else None), ids

    def _circuit_graph(self, graph_job_id: str) -> tuple[CircuitGraph, list[int]]:
        """The fake graph (shown and hidden nodes) in the form the real engines read."""
        if graph_job_id not in self.graphs:
            raise JobFailure(ErrorCode.not_found, "This worker no longer has the saved graph file.", "Build the graph again.")
        ids, r = self.graphs[graph_job_id]
        hidden = r.reserve or {"nodes": [], "edges": []}
        nodes = {n.id: n for n in [*r.nodes, *(GraphNode(**n) for n in hidden["nodes"])]}
        feats = [n for n in nodes.values() if n.kind == "feature"]
        n_layers = 1 + max(n.layer for n in feats)
        n_err, n_out = n_layers * len(ids), len(r.logit_targets)
        n = len(feats) + n_err + len(ids) + n_out
        at = {f.id: i for i, f in enumerate(feats)}
        at |= {f"e:L{i // len(ids)}:P{i % len(ids)}": len(feats) + i for i in range(n_err)}
        at |= {f"t:P{i}": len(feats) + n_err + i for i in range(len(ids))}
        at |= {f"l:{t.token_id}": n - n_out + i for i, t in enumerate(r.logit_targets)}
        a = np.zeros((n, n), dtype=np.float32)
        names = [x["id"] for x in hidden["nodes"]]
        for s, t, w in [*((e.source, e.target, e.weight) for e in r.edges),
                        *((names[s], names[t], w) for s, t, w in hidden["edges"])]:
            # The made-up hidden edges ignore layer order; a real graph only has edges to later layers.
            if nodes[s].kind != "feature" or nodes[t].kind != "feature" or nodes[s].layer < nodes[t].layer:
                a[at[t], at[s]] = w
        return CircuitGraph(adjacency=a, features=np.array([(f.layer, f.position, f.feature) for f in feats]),
                         activations=np.array([f.activation for f in feats]), n_errors=n_err, n_pos=len(ids),
                         targets=r.logit_targets, replacement_score=r.pruning["replacement_score"],
                         completeness_score=r.pruning["completeness_score"]), ids

    def _repro(self, request: JobRequest, ids: list[int], seed: int, generation) -> ReproMetadata:
        model, tc = resolve_load(self.registry, request.load)
        load = request.load
        return ReproMetadata(
            model_id=model.id, model_revision=model.revision,
            transcoder_set_id=tc.id, transcoder_revision=tc.revision,
            dtype=load.dtype, lazy_encoder=load.lazy_encoder, lazy_decoder=load.lazy_decoder,
            offload=load.offload, seed=seed, generation=generation,
            input_token_ids=ids, tokenizer_repo=model.hf_repo,
            software=self._software(), worker_id=self.worker_id, device_name="Fake GPU (dry run)",
        )

    def _generate(self, ids, strs, p: GenerateParams, vocab_size) -> GenerateResult:
        n = min(p.generation.max_new_tokens, 8)
        out_ids, text, seq = [], "", list(ids)
        for step in range(n):
            tok = self._next_token_dist(seq, vocab_size, k=1, shift=p.generation.seed if p.generation.temperature else 0)[0]
            out_ids.append(tok.token_id)
            text += tok.token
            seq.append(tok.token_id)
        return GenerateResult(input_tokens=strs, output_text=text, output_token_ids=out_ids,
                              next_token_top_k=self._next_token_dist(ids, vocab_size))

    def _capture(self, job_id, ids, strs, p: CaptureActivationsParams, model, request) -> CaptureActivationsResult:
        layers = list(range(model.n_layers)) if p.layers is None else sorted(set(p.layers))
        for layer in layers:
            if not 0 <= layer < model.n_layers:
                raise JobFailure(ErrorCode.invalid_request, f"layer {layer} out of range 0..{model.n_layers - 1}")
        rng = np.random.default_rng(_h("cap", *ids) % (2**32))
        dim = 16  # small fake width keeps dry-run files tiny
        cap = act.Capture(token_ids=ids, token_strs=strs)
        for c in p.components:
            if c is act.ActivationComponent.logits:
                cap.tensors[(c, act.LOGITS_LAYER)] = rng.standard_normal((len(ids), dim), dtype=np.float32)
            else:
                for layer in layers:
                    cap.tensors[(c, layer)] = rng.standard_normal((len(ids), dim), dtype=np.float32)
        path = self.data_dir / "activations" / f"{job_id}.parquet"
        act.write(path, cap, metadata={"dry_run": True, "model_id": model.id})
        return CaptureActivationsResult(storage_ref=path.as_posix(), index=act.index(path))

    def _extract(self, ids, strs, p: ExtractFeaturesParams, model, tc) -> ExtractFeaturesResult:
        layers = list(range(model.n_layers)) if p.layers is None else sorted(set(p.layers))
        k = min(p.top_k_per_position, 4)
        feats = []
        for layer in layers:
            for pos, t in enumerate(ids):
                for j in range(k):
                    f = _h("f", layer, t, j) % tc.width
                    feats.append(ActiveFeature(layer=layer, position=pos, feature=f,
                                               activation=round(10.0 / (j + 1) + (_h("a", layer, t) % 100) / 100, 4)))
        return ExtractFeaturesResult(input_tokens=strs, features=feats)

    def _targets(self, p: AttributeParams, vocab: int) -> list[TokenProb] | None:
        """Same rules as the real runtime (resolve_targets): ids in range, typed tokens one word each."""
        if not p.target_tokens and not p.target_token_ids:
            return None
        words = {_vocab_id(w, vocab): w for w in VOCAB}
        chosen: list[tuple[int, str]] = []
        for t in p.target_token_ids or []:
            if not 0 <= t < vocab:
                raise JobFailure(ErrorCode.invalid_request,
                                 f"Output token id {t} is outside this model's vocabulary (0 to {vocab - 1}).")
            chosen.append((t, words.get(t, self._tok_str(t))))
        for s in p.target_tokens or []:
            if not s:
                raise JobFailure(ErrorCode.invalid_request, "An output token to explain is empty.")
            parts = s.split()
            if len(parts) != 1:
                raise JobFailure(
                    ErrorCode.invalid_request,
                    f"{s!r} is not a single token for this model: it splits into {len(parts)} tokens. "
                    "A graph explains one next token at a time.",
                    "Pick one of the model's top predictions, or type a single token. Most words need a "
                    "leading space, for example ' Austin' rather than 'Austin'.",
                )
            chosen.append((_vocab_id(s, vocab), s))
        uniq = list(dict.fromkeys(chosen))
        if len(uniq) > 10:
            raise JobFailure(ErrorCode.invalid_request,
                             f"{len(uniq)} output tokens were chosen; at most 10 can be explained in one graph.")
        probs = _softmax([-i for i in range(len(uniq))])
        return [TokenProb(token=w, token_id=t, prob=round(q * 0.2, 6)) for (t, w), q in zip(uniq, probs)]

    def _attribute(self, ids, strs, p: AttributeParams, model, tc) -> AttributeResult:
        vocab = model.vocab_size
        chosen = self._targets(p, vocab)
        targets = chosen if chosen is not None else self._next_token_dist(ids, vocab, k=min(p.max_n_logits, 3))
        n_pos = len(ids)
        rnd = random.Random(_h("attr", *ids))
        nodes: list[GraphNode] = [GraphNode(id=f"t:P{i}", kind="token", position=i, label=s)
                                  for i, s in enumerate(strs)]
        feat_nodes = []
        layers = sorted(rnd.sample(range(model.n_layers), k=min(6, model.n_layers)))
        for layer in layers:
            for pos in sorted({rnd.randrange(n_pos), n_pos - 1}):
                f = rnd.randrange(tc.width)
                node = GraphNode(id=f"f:L{layer}:P{pos}:{f}", kind="feature", layer=layer, position=pos,
                                 feature=f, activation=round(rnd.uniform(0.5, 20.0), 4))
                feat_nodes.append(node)
        err = GraphNode(id=f"e:L{layers[-1]}:P{n_pos - 1}", kind="error", layer=layers[-1], position=n_pos - 1)
        logit_nodes = [GraphNode(id=f"l:{t.token_id}", kind="logit", position=n_pos - 1, label=t.token)
                       for t in targets]
        nodes += feat_nodes + [err] + logit_nodes
        edges: list[GraphEdge] = []
        for fn in feat_nodes:
            edges.append(GraphEdge(source=f"t:P{fn.position}", target=fn.id, weight=round(rnd.uniform(0.1, 2), 4)))
        for a, b in zip(feat_nodes, feat_nodes[1:]):
            if a.layer < b.layer:
                edges.append(GraphEdge(source=a.id, target=b.id, weight=round(rnd.uniform(-1, 2), 4)))
        for ln in logit_nodes:
            for src in feat_nodes[-3:] + [err]:
                edges.append(GraphEdge(source=src.id, target=ln.id, weight=round(rnd.uniform(-0.5, 3), 4)))

        # Reserve: hidden features and weak edges, as the real runtime keeps for "Expand".
        shown_pairs = {(e.source, e.target) for e in edges}
        hidden_feats = []
        for j in range(12):
            layer, pos = rnd.choice(layers), rnd.randrange(n_pos)
            f = rnd.randrange(tc.width)
            nid = f"f:L{layer}:P{pos}:{f}"
            if all(n.id != nid for n in nodes) and all(n.id != nid for n in hidden_feats):
                hidden_feats.append(GraphNode(id=nid, kind="feature", layer=layer, position=pos, feature=f,
                                              activation=round(rnd.uniform(0.1, 3.0), 4)))
        r_nodes = nodes + hidden_feats
        pos_of = {n.id: i for i, n in enumerate(r_nodes)}
        r_edges: list[list] = []
        for hf in hidden_feats:
            for tgt in rnd.sample(feat_nodes + logit_nodes, k=min(3, len(feat_nodes + logit_nodes))):
                if (hf.id, tgt.id) not in shown_pairs:
                    r_edges.append([pos_of[hf.id], pos_of[tgt.id], round(rnd.uniform(-0.3, 0.3), 4)])
            r_edges.append([pos_of[f"t:P{hf.position}"], pos_of[hf.id], round(rnd.uniform(0.05, 0.4), 4)])
        used = sorted({i for e in r_edges for i in e[:2]})
        remap = {i: j for j, i in enumerate(used)}
        reserve = {
            "format": "aimd.graph_reserve", "version": 1,
            "nodes": [r_nodes[i].model_dump(mode="json", exclude_none=True) for i in used],
            "edges": [[remap[s], remap[t], w] for s, t, w in r_edges],
        }
        return AttributeResult(
            input_tokens=strs, logit_targets=targets, nodes=nodes, edges=edges,
            n_active_features=1000 + len(ids) * 37,
            pruning={"method": "fake (dry run)", "max_feature_nodes": p.max_feature_nodes,
                     "n_feature_nodes_kept": len(feat_nodes), "n_edges_kept": len(edges),
                     "replacement_score": 0.4, "completeness_score": 0.8,
                     "target_mode": "chosen" if chosen is not None else "auto",
                     "reserve_rule": "fake: a few hidden features with weak edges",
                     "n_reserve_edges": len(reserve["edges"]), "n_reserve_nodes": len(reserve["nodes"])},
            storage_ref=None, reserve=reserve,
        )

    # ------------------------------------------------------------------ interventions (ADR-004)
    # A toy model with the real runtime's structure: every (layer, position) has N_ACTIVE active
    # features with deterministic activations (position 0 is zeroed, as circuit-tracer does), each
    # feature has a fixed weight on the top-1 token's logit (1 in 16 is "strong"), and the effect
    # of an intervention is sum(weight x (target - original)), damped in the free mode.
    N_ACTIVE = 64
    FREE_DAMPING = 0.6

    def _active(self, ids: list[int], layer: int, pos: int, width: int) -> dict[int, float]:
        if pos == 0 or pos >= len(ids):
            return {}
        out: dict[int, float] = {}
        for j in range(self.N_ACTIVE):
            f = _h("af", layer, ids[pos], j) % width
            out[f] = round(0.1 + (_h("av", layer, ids[pos], j) % 1200) / 100.0, 4)
        return out

    def _act(self, ids, layer, pos, f, width) -> float:
        return self._active(ids, layer, pos, width).get(f, 0.0)

    def _dist(self, ids: list[int], vocab: int, effect: float = 0.0) -> dict[int, float]:
        """Full next-token distribution (VOCAB tokens; the remaining 0.1 is spread elsewhere)."""
        logits = [5.0 - i * 0.7 + ((_h("l", *ids, i, 0) % 100) / 200.0) for i in range(len(VOCAB))]
        top = max(range(len(VOCAB)), key=lambda i: logits[i])
        effect += sum(self._hooks)  # every active "hook" shifts the logits, like a real forward hook
        logits = [x + effect * (1.0 if i == top else -0.2) for i, x in enumerate(logits)]
        return {_vocab_id(w, vocab): q * 0.9 for w, q in zip(VOCAB, _softmax(logits))}

    def _effect(self, ids, ivs, width, freeze: bool) -> float:
        e = sum(fake_weight(l, f) * (v - self._act(ids, l, pos, f, width)) for l, pos, f, v in ivs)
        return e if freeze else e * self.FREE_DAMPING

    @staticmethod
    def _top(dist: dict[int, float], vocab: int, k: int = TOP_K) -> list[TokenProb]:
        words = {_vocab_id(w, vocab): w for w in VOCAB}
        best = sorted(dist.items(), key=lambda kv: -kv[1])[:k]
        return [TokenProb(token=words[t], token_id=t, prob=round(q, 6)) for t, q in best]

    @staticmethod
    def _kl(p: dict[int, float], q: dict[int, float]) -> float:
        return max(sum(a * math.log(a / max(q.get(t, 0.0), 1e-12)) for t, a in p.items() if a > 0), 0.0)

    def _changes(self, ids, ivs, width, n_layers, effect) -> list:
        min_l = min(l for l, _, _, _ in ivs)
        min_p = min(pos for _, pos, _, _ in ivs)
        hit = {(l, pos, f) for l, pos, f, _ in ivs}
        entries = []
        for layer in range(min_l, n_layers):
            for pos in range(min_p, len(ids)):
                for f, before in list(self._active(ids, layer, pos, width).items())[:8]:
                    if (layer, pos, f) in hit:
                        continue
                    g = ((_h("chg", layer, pos, f) % 1000) / 1000.0 - 0.5)
                    after = max(before * (1 + effect * g), 0.0)
                    entries.append((abs(after - before), layer, pos, f, before, after))
        return ivx.top_changes(entries)

    @contextmanager
    def _hooked(self, effect: float):
        """Mimics the real runtime's context-managed hooks: gone when the block exits, error or not."""
        self._hooks.append(effect)
        try:
            yield
        finally:
            self._hooks.pop()

    def _words(self, ids, p: WordsParams, model) -> WordsResult:
        """Later words matter more, in made-up numbers."""
        base = self._dist(ids, model.vocab_size)
        tid = p.target_token_id if p.target_token_id is not None else max(base, key=base.get)
        words = {_vocab_id(w, model.vocab_size): w for w in VOCAB}
        now = round(base.get(tid, 0.0), 6)
        rows = [WordEffect(text=text, positions=at, n_features=p.per_piece * len(at), features=[FeatureSite(layer=1 + j % 5, position=pos, feature=_h("word", pos, j) % 1000) for pos in at for j in range(p.per_piece)], moved=dict.fromkeys(("frozen", "free"), -round(now * 0.8 * (i + 1) / len(ids), 6)))
                for i, (text, at) in enumerate(words_of([f" {self._tok_str(t)}" for t in ids], 1))]
        return WordsResult(target=TokenProb(token=words.get(tid, self._tok_str(tid)), token_id=tid, prob=now), words=rows, per_piece=p.per_piece, graph_job_id=p.graph_job_id)

    def _swaps(self, p: SwapsParams, model) -> SwapsResult:
        def ids_of(text: str) -> list[int]:
            return [BOS_ID] + [_vocab_id(w if i == 0 else f" {w}", model.vocab_size) for i, w in enumerate(text.split())]

        out = []
        words = {_vocab_id(w, model.vocab_size): w for w in VOCAB}
        for g in p.groups:
            base = self._dist(ids_of(g.prompt), model.vocab_size)
            tid = p.target_token_id if p.target_token_id is not None else max(base, key=base.get)
            rows = [SwapProb(prompt=t, prob=round(self._dist(ids_of(t), model.vocab_size).get(tid, 0.0), 6)) for t in [g.prompt, *g.others]]
            out.append(SwapGroupResult(prompt=g.prompt, target=TokenProb(token=words.get(tid, self._tok_str(tid)), token_id=tid, prob=rows[0].prob), prob=rows[0].prob, others=rows[1:]))
        return SwapsResult(groups=out)

    def _advanced(self, ids, p, model, tc):
        """The stronger circuit tests (ADR-016) with made-up but repeatable numbers."""
        vocab = model.vocab_size
        base = self._dist(ids, vocab)
        tid = p.target_token_id if p.target_token_id is not None else max(base, key=base.get)
        words = {_vocab_id(w, vocab): w for w in VOCAB}
        now = round(base.get(tid, 0.0), 6)
        target = TokenProb(token=words.get(tid, self._tok_str(tid)), token_id=tid, prob=now)

        def off(sites, frozen=False) -> float:
            ivs = [(f.layer, f.position, f.feature, 0.0) for f in sites]
            return round(self._dist(ids, vocab, self._effect(ids, ivs, tc.width, frozen)).get(tid, 0.0), 6)

        def alone(q, there: TokenProb) -> AloneResult:
            runs = []
            for mode in q.modes:
                empty, kept = there.prob * 0.1, there.prob * (0.6 if len(q.features) >= 10 else 0.2)
                others = [there.prob * (0.1 + 0.005 * i) for i in range(q.controls)] if mode == "free" else []
                share = lambda x: share_kept(there.prob, empty, x)  # noqa: E731
                runs.append(AloneRun(mode=mode, prob_full=there.prob, prob_empty=empty, prob_alone=kept, share=share(kept), control_probs=others,
                                     control_shares=[share(x) for x in others]))
            return AloneResult(target=there, features=q.features, n_active=len(ids) * 40, runs=runs, circuit_job_id=q.circuit_job_id)

        if isinstance(p, AloneParams):
            return alone(p, target)
        if isinstance(p, ElsewhereParams):
            rows = []
            for prompt in [p.prompt, *p.others]:
                moved = off(p.features) - now
                q = AloneParams(prompt=prompt, features=p.features, controls=p.controls, circuit_job_id=p.circuit_job_id)
                rows.append(PromptTest(prompt=prompt, target=target, n_features=len(p.features), moved={"frozen": moved, "free": moved}, half=moved / 2,
                                       random_moved=[-0.001 * i for i in range(p.controls)], alone=alone(q, target)))
            return ElsewhereResult(target=target, features=p.features, prompts=rows, circuit_job_id=p.circuit_job_id)
        if isinstance(p, InteractParams):
            def run(mode, a, b, both) -> InteractRun:
                lo, points = extra(now, a, b, both)
                return InteractRun(mode=mode, prob_before=now, prob_a=a, prob_b=b, prob_both=both, extra_log_odds=lo, extra_points=points)

            runs = [run(m, off(p.a, m == "frozen"), off(p.b, m == "frozen"), off([*p.a, *p.b], m == "frozen")) for m in p.modes]
            return InteractResult(target=target, a=p.a, b=p.b, runs=runs, controls=[run("free", now * 0.99, now * 0.99, now * 0.98) for _ in range(p.controls)])
        n_heads = 16
        shares = [HeadShare(layer=la, head=h, amount=((la * 7 + h * 3) % 11 - 4) / 100 / (1 + la), to_position=len(ids) - 1, attention=0.2)
                  for la in range(p.feature.layer + 1, model.n_layers) for h in range(n_heads)]
        shares.sort(key=lambda h: -abs(h.amount))
        moved = off([p.feature]) - now
        tested = [*shares[:p.top], *shares[p.top:p.top + p.controls]]
        holds = [HeadHold(layer=h.layer, head=h.head, random=i >= p.top, moved_attention_held=moved, moved_output_held=moved * (0.6 if i == 0 else 1)) for i, h in enumerate(tested)]
        return HeadsResult(target=target, feature=p.feature, activation=self._act(ids, p.feature.layer, p.feature.position, p.feature.feature, tc.width),
                           total=sum(h.amount for h in shares), straight=0.0, heads=shares[:20], n_heads=len(shares), rest=sum(h.amount for h in shares[20:]), moved=moved, holds=holds)

    def _intervene(self, ids, p: InterveneParams, model, tc) -> InterveneResult:
        vocab, width, n_layers = model.vocab_size, tc.width, model.n_layers
        ivx.validate(p, len(ids), n_layers, width, vocab)
        base = self._dist(ids, vocab)
        applied = ivx.resolve(p, lambda l, pos, f: self._act(ids, l, pos, f, width),
                              lambda src, l, pos, f: self._act(src, l, pos, f, width))
        ivs = ivx.as_tuples(applied)
        tid = p.target_token_id if p.target_token_id is not None else max(base, key=base.get)
        words = {_vocab_id(w, vocab): w for w in VOCAB}
        before = base.get(tid, 0.0)
        target = TokenProb(token=words.get(tid, self._tok_str(tid)), token_id=tid, prob=round(before, 6))

        def watched(effect: float) -> list[ActivationChange]:
            """A made-up reaction: each watched feature moves with the output."""
            now = [(w, self._act(ids, w.layer, w.position, w.feature, width)) for w in p.watch]
            return [ActivationChange(layer=w.layer, position=w.position, feature=w.feature, before=v,
                                     after=max(v * (1 + effect), 0.0)) for w, v in now]

        runs = []
        for mr in ivx.modes_to_run(p):
            t0 = time.perf_counter()
            effect = self._effect(ids, ivs, width, mr.freeze_attention)
            with self._hooked(effect):
                if "__fail_in_intervention__" in p.prompt:
                    raise RuntimeError("simulated failure while the intervention was applied")
                mod = self._dist(ids, vocab)
            text = None
            if mr.generate and p.generation is not None:
                text = "".join(t.token for t in self._top(mod, vocab)[: min(p.generation.max_new_tokens, 4)])
            after = mod.get(tid, 0.0)
            runs.append(InterventionRun(
                mode=mr.mode, baseline_top_k=self._top(base, vocab), modified_top_k=self._top(mod, vocab),
                kl_divergence=round(self._kl(base, mod), 6), target_prob_before=round(before, 6),
                target_prob_after=round(after, 6), delta_target_prob=round(after - before, 6), generated_text=text,
                changed_features=self._changes(ids, ivs, width, n_layers, effect) if p.capture_changes else [],
                watched=watched(effect),
                seconds=round(time.perf_counter() - t0, 4)))

        controls, note, quality, skipped = None, None, None, None
        if p.controls > 0:
            def active(layer: int, pos: int) -> dict[int, float]:
                return self._active(ids, layer, pos, width)

            if p.control_match == "loose":
                plans, quality, note = ivx.pick_circuit_controls(
                    applied, active, p.controls, p.control_seed, positions=range(1, len(ids)), layers=range(n_layers))
            elif p.control_match == "word":  # every fake decoder vector is as long as the next
                avoid = rated_highest(self._circuit_graph(p.control_graph_job_id)[0], p.target_token_id) if p.control_graph_job_id else ()
                plans, skipped, note = ivx.pick_word_controls(
                    applied, active, p.controls, p.control_seed, lambda _, fs: dict.fromkeys(fs, 1.0),
                    ivx.reaches(n_layers, len(ids), p.watch[0] if p.watch else None), avoid)
                skipped = skipped if avoid else None
            else:
                avoid = rated_highest(self._circuit_graph(p.control_graph_job_id)[0], p.target_token_id) if p.control_graph_job_id else ()
                plans, note = ivx.pick_controls(applied, active, p.controls, p.control_seed,
                                                positions=range(1, len(ids)), avoid=avoid)
                if avoid:
                    skipped = ivx.left_out(applied, active, range(1, len(ids)), avoid)
            controls = []
            for plan in plans:
                effect = self._effect(ids, plan.tuples(), width, False)
                with self._hooked(effect):
                    cd = self._dist(ids, vocab)
                controls.append(ControlRun(interventions=plan.interventions,
                                           original_activations=plan.original_activations,
                                           watched=watched(effect),
                                           delta_target_prob=round(cd.get(tid, 0.0) - before, 6),
                                           kl_divergence=round(self._kl(base, cd), 6)))
        first = runs[0]
        return InterveneResult(
            freeze_attention=first.mode == "frozen", baseline_top_k=first.baseline_top_k,
            modified_top_k=first.modified_top_k, kl_divergence=first.kl_divergence,
            generated_text=first.generated_text, interventions=list(p.interventions), generation=p.generation,
            target_token=target, runs=runs, applied=applied, controls=controls, controls_note=note, controls_left_out=skipped,
            control_match=p.control_match, control_quality=quality, circuit_job_id=p.circuit_job_id)


def fake_weight(layer: int, feature: int) -> float:
    """The fake model's weight of a feature on the top-1 token's logit: 1 in 16 features is strong."""
    h = _h("w", layer, feature)
    if h % 16 == 0:
        return 0.4 + (h >> 8) % 100 / 250.0
    return ((h >> 8) % 200 - 100) / 5000.0
