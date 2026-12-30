"""Real runtime: circuit-tracer ReplacementModel on the TransformerLens backend.

Holds ONE resident model + transcoder set keyed by LoadConfig and reloads only when the
LoadConfig changes (ADR-001 obs. 7). Every job tokenizes exactly once: either the
experiment's canonical `input_token_ids` or `model.ensure_tokenized(prompt)`; the same 1-D
token tensor is passed to model(), attribute() and feature_intervention() (ADR-001 obs. 6).
Model weights are never modified: interventions are hooks on a forward pass.
"""

from __future__ import annotations

import gc
import importlib.metadata as md
import logging
import platform
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from aimd import activations as act
from aimd import fitcheck
from aimd.families import family
from aimd.contracts import (
    ActiveFeature,
    AloneParams,
    AttributeParams,
    AttributeResult,
    ElsewhereParams,
    CaptureActivationsParams,
    CaptureActivationsResult,
    CircuitParams,
    SuggestParams,
    SuggestResult,
    CircuitResult,
    CollectFiringsParams,
    CollectFiringsResult,
    ErrorCode,
    ExtractFeaturesParams,
    ExtractFeaturesResult,
    FeatureFirings,
    GenerateParams,
    GenerateResult,
    GraphEdge,
    GraphNode,
    HeadsParams,
    InteractParams,
    InterveneParams,
    InterveneResult,
    JobRequest,
    JobType,
    LoadConfig,
    OffloadMode,
    ReproMetadata,
    SoftwareVersions,
    TokenProb,
    SwapsParams,
    WordsParams,
    WorkerCapabilities,
)
from aimd.registry import DType, Registry, load_registry
from aimd.worker import JobFailure, JobStopped, ProgressFn, RunOutcome, resolve_load
from aimd.worker.circuits import CircuitGraph, find_circuit
from aimd.worker.suggest import ActiveFeatures, rated_highest, suggest
from aimd.worker.torch_intervene import decoder_lengths
from aimd.worker.lean_load import LOCAL, keep_readers, load_replacement_model, load_transcoders

log = logging.getLogger("aimd.worker.runtime")

GB = 1024**3
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
TORCH_DTYPES = {DType.float32: torch.float32, DType.float16: torch.float16, DType.bfloat16: torch.bfloat16}
TOP_K = 10

# Graph pruning defaults (readable graph for the UI).
NODE_THRESHOLD = 0.8
EDGE_THRESHOLD = 0.98
MAX_FEATURE_NODES_SHOWN = 200
MAX_EDGES_SHOWN = 3000
# Reserve: edges hidden from the displayed graph that "Expand inputs/outputs" can still load
# (served by the API, GET /api/jobs/{id}/graph/neighbours). It holds every edge that survived
# prune_graph but was cut by the caps above, plus each surviving node's strongest
# RESERVE_EDGES_PER_NODE incoming and outgoing edges from the full (unpruned) adjacency matrix,
# at most MAX_RESERVE_EDGES edges in all (about 25 bytes each as JSON).
RESERVE_EDGES_PER_NODE = 10
MAX_RESERVE_EDGES = 50_000
MAX_TARGETS = 10


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _is_gated_error(exc: BaseException) -> bool:
    seen = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        name = type(e).__name__
        text = str(e).lower()
        if name in {"GatedRepoError"} or "gated repo" in text or "access to model" in text \
                or "401" in text and "unauthorized" in text or "403" in text and "forbidden" in text:
            return True
        e = e.__cause__ or e.__context__
    return False


def pinned_transcoder_ref(tc) -> str:
    """circuit-tracer reference that pins the transcoder repo to the registry revision.

    circuit-tracer parses `repo@revision` and passes the revision to hf_hub_download /
    snapshot_download, so the exact registry commit is loaded, not whatever `main` is today.
    """
    if getattr(tc, "folder", None):
        return f"{LOCAL}{tc.folder}"
    path = f"{tc.hf_repo}/{tc.subfolder}" if tc.subfolder else tc.hf_repo
    return f"{path}@{tc.revision}"


def pinned_model_kwargs(model_spec) -> dict:
    """Extra HookedTransformer.from_pretrained kwargs that pin the model to its registry revision.

    `revision` flows into AutoConfig.from_pretrained and AutoModelForCausalLM.from_pretrained.
    TransformerLens loads the tokenizer without forwarding it, so the caller loads the tokenizer
    at the same revision and passes it in explicitly.
    """
    return {"revision": model_spec.revision}


def always_start(model) -> None:
    """A text that begins with a marker of its own, such as a chat text, gets the start marker too. circuit-tracer adds it only to texts without any
    marker, and without it these models answer quite differently (seen on Gemma 2 2B, 2026-12-30)."""
    library, tok = model.ensure_tokenized, model.tokenizer

    def ensure_tokenized(prompt):
        if isinstance(prompt, str):
            ids = tok(prompt, add_special_tokens=False).input_ids
            prompt = ids if ids[:1] == [tok.bos_token_id] else [tok.bos_token_id, *ids]
        return library(prompt)

    model.ensure_tokenized = ensure_tokenized


def load_pinned_tokenizer(model_spec):
    from transformers import AutoTokenizer

    kwargs = {}
    if family(model_spec.architecture).start_marker:
        kwargs["add_bos_token"] = True
    return AutoTokenizer.from_pretrained(model_spec.hf_repo, revision=model_spec.revision, **kwargs)


def resolve_targets(tokenizer, d_vocab: int, p: AttributeParams) -> list[int] | None:
    """Output token ids the graph should explain, or None for circuit-tracer's automatic choice.

    circuit-tracer 0.5.5 accepts strings (each must encode to exactly one token with
    add_special_tokens=False) or a tensor of vocabulary ids. We resolve strings here, with the same
    rule, so a bad target fails at once with a clear message instead of after loading the graph,
    and pass circuit-tracer a single tensor of ids (picked ids and typed tokens together).
    """
    if not p.target_tokens and not p.target_token_ids:
        return None
    ids: list[int] = []
    for t in p.target_token_ids or []:
        if not 0 <= int(t) < d_vocab:
            raise JobFailure(ErrorCode.invalid_request,
                             f"Output token id {t} is outside this model's vocabulary (0 to {d_vocab - 1}).")
        ids.append(int(t))
    for s in p.target_tokens or []:
        if not s:
            raise JobFailure(ErrorCode.invalid_request, "An output token to explain is empty.",
                             "Type the token, or pick one of the model's top predictions.")
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) != 1:
            pieces = ", ".join(repr(tokenizer.decode([i])) for i in enc[:6])
            raise JobFailure(
                ErrorCode.invalid_request,
                f"{s!r} is not a single token for this model: it splits into {len(enc)} tokens ({pieces}). "
                "A graph explains one next token at a time.",
                "Pick one of the model's top predictions, or type a single token. Most words need a leading "
                "space, for example ' Austin' rather than 'Austin'. To explain a longer answer, pick its first token.",
            )
        ids.append(int(enc[0]))
    ids = list(dict.fromkeys(ids))  # keep order, drop repeats
    if len(ids) > MAX_TARGETS:
        raise JobFailure(ErrorCode.invalid_request,
                         f"{len(ids)} output tokens were chosen; at most {MAX_TARGETS} can be explained in one graph.")
    return ids


def encoder_threshold(activation_function, idx: torch.Tensor, device) -> torch.Tensor | float:
    """The level each chosen feature's pre-activation must pass to count: 0 for ReLU, the feature's
    own threshold for JumpReLU. TopK depends on every other feature, so rows alone can't decide it."""
    if activation_function is torch.nn.functional.relu or isinstance(activation_function, torch.nn.ReLU):
        return 0.0
    threshold = getattr(activation_function, "threshold", None)
    if threshold is None:
        raise JobFailure(ErrorCode.invalid_request,
                         "Firings can't be collected for this transcoder type; only ReLU and JumpReLU are supported.")
    t = threshold.detach()
    return (t if t.dim() == 0 or t.numel() == 1 else t[idx.to(t.device)]).to(device)


def build_reserve(A: torch.Tensor, prune_nodes: torch.Tensor, prune_edges: torch.Tensor,
                  shown_edges: torch.Tensor, per_node: int = RESERVE_EDGES_PER_NODE,
                  max_edges: int = MAX_RESERVE_EDGES) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pick the hidden edges to keep for later expansion. Returns (target, source, weight) tensors.

    A[t, s] is the direct effect of node s on node t (circuit-tracer's layout). Candidates are the
    edges that survived pruning (prune_edges, between prune_nodes) and each surviving node's
    strongest `per_node` incoming and outgoing non-zero edges in the full matrix, minus the shown
    edges. If more than `max_edges`, the per-node edges win, then the strongest by |weight|.
    """
    n = A.shape[0]
    absA = A.abs()
    nonzero = absA > 0
    surviving = prune_edges & prune_nodes[:, None] & prune_nodes[None, :] & nonzero
    per_node_mask = torch.zeros((n, n), dtype=torch.bool)
    idx = torch.nonzero(prune_nodes).flatten()
    k = min(per_node, n)
    if idx.numel() and k:
        _, cols = absA[idx].topk(k, dim=1)  # strongest inputs of each surviving node
        per_node_mask[idx[:, None].expand_as(cols), cols] = True
        _, rows = absA[:, idx].topk(k, dim=0)  # strongest outputs of each surviving node
        per_node_mask[rows, idx[None, :].expand_as(rows)] = True
    per_node_mask &= nonzero
    cand = (surviving | per_node_mask) & ~shown_edges
    tgt, src = torch.nonzero(cand, as_tuple=True)
    w = A[tgt, src]
    if w.numel() > max_edges:
        score = w.abs() + per_node_mask[tgt, src].float() * (float(absA.max()) + 1.0)
        top = torch.argsort(score, descending=True)[:max_edges]
        tgt, src, w = tgt[top], src[top], w[top]
    return tgt, src, w


def lengths_path(graph_path: Path) -> Path:
    """Beside a saved graph: the decoder lengths of its active features, in their order (ADR-010 Amendment 4)."""
    return graph_path.with_suffix(".lengths.npy")


def graph_lengths(graph, transcoders) -> np.ndarray:
    sites = graph.active_features.cpu().numpy()
    out = np.zeros(len(sites), dtype=np.float32)
    for layer in np.unique(sites[:, 0]).tolist():
        at = np.flatnonzero(sites[:, 0] == layer)
        found = decoder_lengths(transcoders[layer], np.unique(sites[at, 2]).tolist())
        out[at] = [found[f] for f in sites[at, 2].tolist()]
    return out


def circuit_graph(graph) -> CircuitGraph:
    """A saved circuit-tracer graph in the form circuit discovery reads."""
    from circuit_tracer.graph import compute_graph_scores

    replacement, completeness = compute_graph_scores(graph)
    return CircuitGraph(
        adjacency=graph.adjacency_matrix.float().cpu().numpy(),
        features=graph.active_features[graph.selected_features].cpu().numpy(),
        activations=graph.activation_values[graph.selected_features].float().cpu().numpy(),
        n_errors=int(graph.cfg.n_layers) * int(graph.n_pos), n_pos=int(graph.n_pos),
        targets=[TokenProb(token=t.token_str, token_id=int(t.vocab_idx), prob=float(q))
                 for t, q in zip(graph.logit_targets, graph.logit_probabilities.tolist())],
        replacement_score=round(replacement, 4), completeness_score=round(completeness, 4))


@contextmanager
def stoppable(progress: ProgressFn):
    """Check for a stop request before every module of the model, and before every batch of an attribution graph (which
    runs backwards through the model, without calling its modules). Only between operations, never in the middle of one."""
    check = getattr(progress, "check", None)
    if check is None:
        yield
        return
    from circuit_tracer.attribution.context_transformerlens import AttributionContext

    batch = AttributionContext.compute_batch

    def compute_batch(self, *args, **kwargs):
        check()
        return batch(self, *args, **kwargs)

    hook = torch.nn.modules.module.register_module_forward_pre_hook(lambda *_: check())
    AttributionContext.compute_batch = compute_batch
    try:
        yield
    finally:
        AttributionContext.compute_batch = batch
        hook.remove()


class TorchRuntime:
    def __init__(
        self,
        registry: Registry | None = None,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        worker_id: str | None = None,
        address: str = "localhost:8001",
        cap_to_free_memory: bool = True,
        save_full_graph: bool = True,
    ):
        self.registry = registry or load_registry()
        self.data_dir = Path(data_dir)
        self._rated: tuple[tuple[str, int | None], set[tuple[int, int, int]]] | None = None  # the last graph's top features
        self.worker_id = worker_id or f"{socket.gethostname()}-gpu"
        self.address = address
        self.save_full_graph = save_full_graph
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._load: LoadConfig | None = None
        self.keep_readers = False  # for measurements on a large GPU: much faster, same numbers
        self._lock = threading.Lock()
        self._cache_scan: tuple[float, list[str]] | None = None
        if self.device.type == "cuda" and cap_to_free_memory:
            # ADR-001 obs. 2: on Windows the driver silently spills into system RAM. Cap the
            # allocator at the dedicated VRAM that was free at start-up so we OOM instead.
            free, total = torch.cuda.mem_get_info()
            frac = max(0.1, min(1.0, free * 0.97 / total))
            torch.cuda.set_per_process_memory_fraction(frac)
            log.info("capped CUDA allocator at %.2f GB (%.0f%% of %.2f GB)", frac * total / GB, frac * 100, total / GB)

    # ------------------------------------------------------------------ capabilities
    def software(self) -> SoftwareVersions:
        return SoftwareVersions(
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=_version("transformers"),
            transformer_lens=_version("transformer-lens") or _version("transformer_lens"),
            circuit_tracer=_version("circuit-tracer") or _version("circuit_tracer"),
        )

    def device_name(self) -> str:
        return torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"

    def _cached_assets(self) -> list[str]:
        """Registry ids whose pinned revision is in the local Hugging Face cache (cached 60 s)."""
        now = time.monotonic()
        if self._cache_scan and now - self._cache_scan[0] < 60:
            return self._cache_scan[1]
        try:
            from huggingface_hub import scan_cache_dir

            revs: dict[str, set[str]] = {}
            for repo in scan_cache_dir().repos:
                if repo.repo_type == "model":
                    revs[repo.repo_id] = {r.commit_hash for r in repo.revisions}
        except Exception:  # no cache dir yet, permission problems...
            revs = {}
        ids = [m.id for m in self.registry.models if m.revision in revs.get(m.hf_repo, set())]
        ids += [t.id for t in self.registry.transcoder_sets if t.folder or t.revision in revs.get(t.hf_repo, set())]
        self._cache_scan = (now, ids)
        return ids

    def capabilities(self) -> WorkerCapabilities:
        try:
            import psutil

            host_ram = psutil.virtual_memory().total / GB
        except Exception:
            host_ram = 0.0
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()  # dedicated VRAM (ADR-001 obs. 2)
            cc = torch.cuda.get_device_capability(0)
            held = torch.cuda.memory_reserved() if self._model is not None else 0
            spare = held - torch.cuda.memory_allocated() if self._model is not None else 0
        else:
            free = total = held = spare = 0
            cc = None
        return WorkerCapabilities(
            worker_id=self.worker_id,
            address=self.address,
            device_name=self.device_name(),
            compute_capability=cc,
            total_memory_gb=round(total / GB, 3),
            free_memory_gb=round(free / GB, 3),
            host_ram_gb=round(host_ram, 3),
            native_bf16=bool(cc and cc >= (8, 0)),
            loaded_model_id=self._load.model_id if self._load else None,
            loaded_transcoder_set_id=self._load.transcoder_set_id if self._load else None,
            loaded_config=self._load,
            loaded_memory_gb=round(held / GB, 3),
            reusable_memory_gb=round(max(spare, 0) / GB, 3),
            cached_assets=self._cached_assets(),
            software=self.software(),
        )

    # ------------------------------------------------------------------ loading
    def unload(self) -> None:
        self._model = None
        self._load = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_loaded(self, load: LoadConfig, job_type: JobType, progress: ProgressFn):
        if self._model is not None and self._load == load:
            return self._model
        model_spec, tc = resolve_load(self.registry, load)
        self.unload()
        fc = fitcheck.check(self.registry, load, self.capabilities(), job_type)
        if not fc.fits:
            raise JobFailure(
                ErrorCode.does_not_fit,
                f"{model_spec.display_name} with {tc.id} ({load.dtype.value}) needs about {fc.estimated_gb} GB "
                f"of GPU memory, but only {fc.available_gb} GB is available on {self.device_name()}.",
                "; ".join(fc.suggestions) or None,
            )
        progress(0.02, f"loading {model_spec.display_name} + {tc.id}")
        from circuit_tracer import ReplacementModel

        t0 = time.perf_counter()
        try:
            # Pin every download to the registry's immutable commit (PRD 10.4): model config and
            # weights via `revision`, tokenizer loaded at the same revision, transcoders via repo@rev.
            if family(model_spec.architecture).lean:
                model = load_replacement_model(
                    model_spec.hf_repo, model_spec.revision, pinned_transcoder_ref(tc),
                    tokenizer=load_pinned_tokenizer(model_spec), device=self.device, dtype=TORCH_DTYPES[load.dtype],
                    lazy_encoder=load.lazy_encoder, lazy_decoder=load.lazy_decoder,
                )
            else:
                dtype = TORCH_DTYPES[load.dtype]
                transcoders, _ = load_transcoders(pinned_transcoder_ref(tc), device=self.device, dtype=dtype,
                                                  lazy_encoder=load.lazy_encoder, lazy_decoder=load.lazy_decoder)
                model = ReplacementModel.from_pretrained_and_transcoders(
                    model_spec.hf_repo, transcoders, backend="transformerlens", device=self.device, dtype=dtype,
                    tokenizer=load_pinned_tokenizer(model_spec),
                    **pinned_model_kwargs(model_spec),
                )
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            self.unload()
            if _is_gated_error(e) or model_spec.gated and ("401" in str(e) or "403" in str(e)):
                raise JobFailure(
                    ErrorCode.gated_model_no_access,
                    f"{model_spec.display_name} is gated on Hugging Face and this worker has no access.",
                    f"Accept the license at https://huggingface.co/{model_spec.hf_repo} and set HF_TOKEN "
                    "(or run `huggingface-cli login`) on the worker.",
                ) from e
            raise
        model.eval()
        if family(model_spec.architecture).start_marker:
            always_start(model)
        if self.keep_readers:
            keep_readers(model)
        self._model, self._load = model, load
        log.info("loaded %s + %s in %.1fs", model_spec.id, tc.id, time.perf_counter() - t0)
        return model

    # ------------------------------------------------------------------ run
    def run(self, job_id: str, request: JobRequest, progress: ProgressFn) -> RunOutcome:
        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            stopped = False
            try:
                with stoppable(progress):
                    outcome = self._run(job_id, request, progress)
            except JobStopped:
                stopped = True  # left first, so that the tensors of the stopped work are freed
            except torch.cuda.OutOfMemoryError as e:
                self.unload()
                raise JobFailure(
                    ErrorCode.out_of_memory,
                    "The GPU ran out of memory while running this job. The model was unloaded.",
                    "Use float16, enable lazy_encoder/lazy_decoder, lower the attribution batch_size or "
                    "max_feature_nodes, use a shorter prompt, or run on a larger GPU.",
                ) from e
            if stopped:
                self._after_stop()
                raise JobStopped
            secs = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / GB if self.device.type == "cuda" else 0.0
            outcome.message = f"{secs:.1f}s, peak GPU {peak:.2f} GB"
            return outcome

    def _after_stop(self) -> None:
        """The model stays loaded, without anything the stopped job had attached to it."""
        if self._model is not None:
            self._model.reset_hooks()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _tokens(self, model, request: JobRequest, vocab_size: int) -> torch.Tensor:
        if request.input_token_ids is not None:
            ids = list(request.input_token_ids)
            if not ids:
                raise JobFailure(ErrorCode.invalid_request, "input_token_ids is empty.")
            bad = [t for t in ids if not 0 <= t < vocab_size]
            if bad:
                raise JobFailure(ErrorCode.invalid_request, f"Token ids out of vocabulary range: {bad[:5]}")
            return torch.tensor(ids, dtype=torch.long, device=model.cfg.device)
        if not request.params.prompt:
            raise JobFailure(ErrorCode.invalid_request, "The prompt is empty.")
        return model.ensure_tokenized(request.params.prompt).to(model.cfg.device)

    def _run(self, job_id: str, request: JobRequest, progress: ProgressFn) -> RunOutcome:
        p = request.params
        job_type = JobType(p.kind)
        if isinstance(p, CircuitParams):  # reads a saved graph on the CPU; the model stays as it is
            result, ids = self._circuit(p, request.input_token_ids, progress)
            progress(1.0, "done")
            return RunOutcome(result, self._repro(request, ids))
        if isinstance(p, SuggestParams):  # the same
            result, ids = self._suggest(p, request.input_token_ids, progress, request.load)
            progress(1.0, "done")
            return RunOutcome(result, self._repro(request, ids))
        _, tc = resolve_load(self.registry, request.load)
        model = self._ensure_loaded(request.load, job_type, progress)
        if isinstance(p, CollectFiringsParams):
            tokens = torch.empty(0, dtype=torch.long)  # no prompt: it runs on the texts in the request
        else:
            tokens = self._tokens(model, request, model.cfg.d_vocab)
        ids = [int(t) for t in tokens.tolist()]
        strs = [model.tokenizer.decode([t]) for t in ids]

        seed, generation = 0, None
        if isinstance(p, GenerateParams):
            seed, generation = p.generation.seed, p.generation
        elif isinstance(p, InterveneParams) and p.generation is not None:
            seed, generation = p.generation.seed, p.generation
        torch.manual_seed(seed)

        repro = self._repro(request, ids, seed, generation)
        progress(0.1, f"running {job_type.value}")
        if isinstance(p, GenerateParams):
            result = self._generate(model, tokens, strs, p)
        elif isinstance(p, CaptureActivationsParams):
            result = self._capture(model, job_id, tokens, p, repro)
        elif isinstance(p, ExtractFeaturesParams):
            result = self._extract(model, tokens, strs, p)
        elif isinstance(p, AttributeParams):
            result = self._attribute(model, job_id, tokens, strs, p, request.load, progress)
        elif isinstance(p, InterveneParams):
            result = self._intervene(model, tokens, p, tc.width)
        elif isinstance(p, CollectFiringsParams):
            result = self._collect_firings(model, p, tc.width, progress)
        elif isinstance(p, (AloneParams, InteractParams, HeadsParams, ElsewhereParams)):
            from aimd.worker import advanced

            work = {"alone": advanced.alone, "interact": advanced.interact, "heads": advanced.heads, "elsewhere": advanced.elsewhere}[p.kind]
            try:
                result = work(model, tokens, p, tc.width, progress)
            finally:
                model.reset_hooks()
        elif isinstance(p, WordsParams):
            from aimd.worker import advanced

            graph = circuit_graph(self._saved_graph(p.graph_job_id, ids, progress)[0])
            result = advanced.words(model, tokens, p, tc.width, graph, strs, progress)
        elif isinstance(p, SwapsParams):
            from aimd.worker import advanced

            result = advanced.swaps(model, p, progress)
        else:  # pragma: no cover
            raise JobFailure(ErrorCode.invalid_request, f"Unknown job kind {p.kind!r}")
        progress(1.0, "done")
        return RunOutcome(result, repro)

    def _repro(self, request: JobRequest, ids: list[int], seed: int = 0, generation=None) -> ReproMetadata:
        model_spec, tc = resolve_load(self.registry, request.load)
        return ReproMetadata(
            model_id=model_spec.id, model_revision=model_spec.revision,
            transcoder_set_id=tc.id, transcoder_revision=tc.revision,
            dtype=request.load.dtype, lazy_encoder=request.load.lazy_encoder,
            lazy_decoder=request.load.lazy_decoder, offload=request.load.offload,
            seed=seed, generation=generation, input_token_ids=ids, tokenizer_repo=model_spec.hf_repo,
            software=self.software(), worker_id=self.worker_id, device_name=self.device_name(),
        )

    # ------------------------------------------------------------------ helpers
    def _top_k(self, model, probs: torch.Tensor, k: int = TOP_K) -> list[TokenProb]:
        p, idx = probs.float().topk(k)
        return [TokenProb(token=model.tokenizer.decode([int(i)]), token_id=int(i), prob=float(q))
                for q, i in zip(p.tolist(), idx.tolist())]

    @staticmethod
    def _last_probs(logits: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 3:
            logits = logits[0]
        return torch.softmax(logits[-1].float(), dim=-1)

    # ------------------------------------------------------------------ jobs
    @torch.no_grad()
    def _generate(self, model, tokens, strs, p: GenerateParams) -> GenerateResult:
        g = p.generation
        top_k = self._top_k(model, self._last_probs(model(tokens.unsqueeze(0))))
        kwargs = dict(max_new_tokens=g.max_new_tokens, do_sample=g.temperature > 0, verbose=False,
                      return_type="tokens", stop_at_eos=True)
        if g.temperature > 0:
            kwargs.update(temperature=g.temperature, top_p=g.top_p if g.top_p < 1.0 else None)
        torch.manual_seed(g.seed)
        out = model.generate(tokens.unsqueeze(0), **kwargs)
        new_ids = [int(t) for t in out[0, tokens.shape[0]:].tolist()]
        return GenerateResult(input_tokens=strs, output_text=model.tokenizer.decode(new_ids),
                              output_token_ids=new_ids, next_token_top_k=top_k)

    def _capture(self, model, job_id, tokens, p: CaptureActivationsParams, repro) -> CaptureActivationsResult:
        try:
            cap = act.capture(model, tokens, components=p.components, layers=p.layers)
        except ValueError as e:
            raise JobFailure(ErrorCode.invalid_request, str(e)) from e
        path = self.data_dir / "activations" / f"{job_id}.parquet"
        act.write(path, cap, metadata=repro.model_dump(mode="json"))
        return CaptureActivationsResult(storage_ref=path.as_posix(), index=act.index(path))

    def _extract(self, model, tokens, strs, p: ExtractFeaturesParams) -> ExtractFeaturesResult:
        n_layers = model.cfg.n_layers
        layers = list(range(n_layers)) if p.layers is None else sorted(set(p.layers))
        for layer in layers:
            if not 0 <= layer < n_layers:
                raise JobFailure(ErrorCode.invalid_request, f"layer {layer} out of range 0..{n_layers - 1}")
        _, acts = model.get_activations(tokens, sparse=True)
        acts = acts.coalesce().cpu()
        idx, vals = acts.indices(), acts.values().float()
        wanted = torch.zeros(n_layers, dtype=torch.bool)
        wanted[layers] = True
        keep = wanted[idx[0]] & (vals != 0)
        idx, vals = idx[:, keep], vals[keep]
        n_pos = tokens.shape[0]
        group = idx[0] * n_pos + idx[1]
        order = torch.argsort(vals, descending=True)  # by activation
        order = order[torch.argsort(group[order], stable=True)]  # then grouped by (layer, pos)
        feats: list[ActiveFeature] = []
        counts: dict[int, int] = {}
        for i in order.tolist():
            gkey = int(group[i])
            if counts.get(gkey, 0) >= p.top_k_per_position:
                continue
            counts[gkey] = counts.get(gkey, 0) + 1
            feats.append(ActiveFeature(layer=int(idx[0, i]), position=int(idx[1, i]),
                                       feature=int(idx[2, i]), activation=float(vals[i])))
        return ExtractFeaturesResult(input_tokens=strs, features=feats)

    @torch.inference_mode()
    def _collect_firings(self, model, p: CollectFiringsParams, width: int,
                         progress: ProgressFn) -> CollectFiringsResult:
        """One pass of the model over the texts, applying only the chosen features' encoder rows."""
        if len({len(c) for c in p.contexts}) != 1 or not p.contexts[0]:
            raise JobFailure(ErrorCode.invalid_request, "The texts must all have the same number of tokens.")
        ctx = torch.tensor(p.contexts, dtype=torch.long)
        if int(ctx.min()) < 0 or int(ctx.max()) >= model.cfg.d_vocab:
            raise JobFailure(ErrorCode.invalid_request, "The texts contain token ids outside the model's vocabulary.")
        want: dict[int, list[int]] = {}
        for ref in p.features:
            if ref.layer >= model.cfg.n_layers or ref.feature >= width:
                raise JobFailure(ErrorCode.invalid_request, f"Feature L{ref.layer}:{ref.feature} does not exist.")
            if ref.feature not in want.setdefault(ref.layer, []):
                want[ref.layer].append(ref.feature)

        progress(0.12, "reading the features' encoder weights")
        rows = {}
        for layer, feats in want.items():
            tc = model.transcoders[layer]
            idx = torch.tensor(feats)
            W = tc.W_enc  # a lazy encoder reads the whole matrix here; keep only the rows
            w = W[idx.to(W.device)].detach().clone().to(self.device)
            del W
            b = tc.b_enc[idx.to(tc.b_enc.device)].detach().to(self.device)
            rows[layer] = (w, b, encoder_threshold(tc.activation_function, idx, self.device))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        found: dict[tuple[int, int], list[tuple[int, int, float]]] = {(la, f): [] for la, fs in want.items() for f in fs}
        n = len(ctx)
        for start in range(0, n, p.batch_size):
            out = {}

            def hook_for(layer):
                w, b, threshold = rows[layer]

                def hook(x, hook):  # noqa: ARG001
                    a = torch.nn.functional.linear(x.to(w.dtype), w, b)
                    a = a * (a > threshold)
                    a[:, model.zero_positions] = 0  # first tokens, as in the dictionary
                    out[layer] = a
                return hook

            model.run_with_hooks(
                ctx[start:start + p.batch_size].to(self.device),
                fwd_hooks=[(f"blocks.{la}.{model.feature_input_hook}", hook_for(la)) for la in want],
                stop_at_layer=max(want) + 1)
            for layer, a in out.items():
                at = a.nonzero()
                vals = a[tuple(at.T)].float().tolist()
                for (c, pos, k), v in zip(at.tolist(), vals):
                    found[(layer, want[layer][k])].append((start + c, pos, v))
            done = min(n, start + p.batch_size)
            progress(0.15 + 0.84 * done / n, f"read {done} of {n} example texts")
        return CollectFiringsResult(n_contexts=n, features=[
            FeatureFirings(layer=la, feature=f, firings=fs) for (la, f), fs in found.items()])

    def _attribute(self, model, job_id, tokens, strs, p: AttributeParams, load: LoadConfig,
                   progress: ProgressFn) -> AttributeResult:
        from circuit_tracer import attribute
        from circuit_tracer.graph import prune_graph

        target_ids = resolve_targets(model.tokenizer, int(model.cfg.d_vocab), p)
        progress(0.15, "computing attribution graph")
        graph = attribute(
            tokens, model,
            attribution_targets=torch.tensor(target_ids, dtype=torch.long) if target_ids else None,
            max_n_logits=p.max_n_logits, desired_logit_prob=p.desired_logit_prob,
            batch_size=p.batch_size, max_feature_nodes=p.max_feature_nodes,
            offload=None if load.offload is OffloadMode.none else load.offload.value,
            verbose=False,
        )
        if graph.input_tokens.tolist() != tokens.tolist():
            raise JobFailure(ErrorCode.internal, "Attribution graph tokens differ from the job's tokens.")
        progress(0.85, "pruning graph")
        # Move everything to CPU for pruning / serialisation; frees GPU memory early.
        graph.to("cpu")
        graph.selected_features = graph.selected_features.cpu()
        graph.activation_values = graph.activation_values.cpu()
        graph.input_tokens = graph.input_tokens.cpu()
        graph.adjacency_matrix = graph.adjacency_matrix.float()
        graph.logit_probabilities = graph.logit_probabilities.float()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        storage_ref = None
        if self.save_full_graph:
            gpath = self.data_dir / "graphs" / f"{job_id}.pt"
            gpath.parent.mkdir(parents=True, exist_ok=True)
            graph.to_pt(str(gpath))
            np.save(lengths_path(gpath), graph_lengths(graph, model.transcoders))
            storage_ref = gpath.as_posix()

        result = self._graph_to_result(graph, strs, storage_ref, prune_graph)
        result.pruning["target_mode"] = "chosen" if target_ids else "auto"
        return result

    def _saved_graph(self, graph_job_id: str, token_ids: list[int] | None, progress: ProgressFn):
        """The full graph of an attribute job and its token ids."""
        path = self.data_dir / "graphs" / f"{graph_job_id}.pt"
        if not path.is_file():
            raise JobFailure(ErrorCode.not_found, "This worker does not have the saved graph file.",
                             "Build the graph again, then retry.")
        from circuit_tracer.graph import Graph

        progress(0.1, "reading the saved graph")
        graph = Graph.from_pt(str(path))
        ids = [int(t) for t in graph.input_tokens.tolist()]
        if token_ids is not None and ids != list(token_ids):
            raise JobFailure(ErrorCode.invalid_request, "The saved graph was built from different tokens than this experiment.",
                             "Build the graph again, then retry.")
        return graph, ids

    def _circuit(self, p: CircuitParams, token_ids: list[int] | None,
                 progress: ProgressFn) -> tuple[CircuitResult, list[int]]:
        graph, ids = self._saved_graph(p.graph_job_id, token_ids, progress)
        progress(0.5, "looking for the circuit")
        return find_circuit(circuit_graph(graph), p), ids

    def _suggest(self, p: SuggestParams, token_ids: list[int] | None,
                 progress: ProgressFn, load: LoadConfig) -> tuple[SuggestResult, list[int]]:
        def active(graph, graph_job_id: str) -> ActiveFeatures:
            return ActiveFeatures(graph.active_features.cpu().numpy(), graph.activation_values.float().cpu().numpy(),
                                  self._lengths(graph, graph_job_id, load))

        def read(graph_job_id: str | None, what: str) -> ActiveFeatures | None:
            if not graph_job_id or not (path := self.data_dir / "graphs" / f"{graph_job_id}.pt").is_file():
                return None
            from circuit_tracer.graph import Graph

            progress(0.05, f"reading {what}")
            return active(Graph.from_pt(str(path)), graph_job_id)  # its large matrix is dropped before the next graph is read

        other = read(p.other_graph_job_id, "the other prompt's graph")
        source = read(p.swap_graph_job_id, "the graph of a prompt of the same shape")
        graph, ids = self._saved_graph(p.graph_job_id, token_ids, progress)
        progress(0.5, "looking for experiments to suggest")
        return suggest(circuit_graph(graph), active(graph, p.graph_job_id), p, other, source), ids

    def _lengths(self, graph, graph_job_id: str, load: LoadConfig) -> np.ndarray:
        """Saved with the graph. For a graph from before that, read once from the feature set's files, without the model."""
        path = lengths_path(self.data_dir / "graphs" / f"{graph_job_id}.pt")
        if not path.is_file():
            _, tc = resolve_load(self.registry, load)
            transcoders, _ = load_transcoders(pinned_transcoder_ref(tc), device=torch.device("cpu"), dtype=torch.float32,
                                              lazy_encoder=True, lazy_decoder=True)
            np.save(path, graph_lengths(graph, transcoders))
        return np.load(path)

    @staticmethod
    def _graph_to_result(graph, strs, storage_ref, prune_graph) -> AttributeResult:
        n_pos = int(graph.n_pos)
        n_layers = int(graph.cfg.n_layers)
        n_feat = int(graph.selected_features.shape[0])
        n_err = n_layers * n_pos
        n_logits = len(graph.logit_targets)
        A = graph.adjacency_matrix
        n_total = A.shape[0]

        # How much of the model the full graph explains (ADR-003 follow-up, required by ADR-006).
        from circuit_tracer.graph import compute_graph_scores

        replacement, completeness = compute_graph_scores(graph)
        pr = prune_graph(graph, node_threshold=NODE_THRESHOLD, edge_threshold=EDGE_THRESHOLD)
        node_mask = pr.node_mask.clone()
        # Cap feature nodes for readability: keep the most influential (lowest cumulative score).
        feat_kept = torch.nonzero(node_mask[:n_feat]).flatten()
        n_feat_after_prune = int(feat_kept.numel())
        if feat_kept.numel() > MAX_FEATURE_NODES_SHOWN:
            order = torch.argsort(pr.cumulative_scores[feat_kept])
            drop = feat_kept[order[MAX_FEATURE_NODES_SHOWN:]]
            node_mask[drop] = False
        edge_mask = pr.edge_mask & node_mask[:, None] & node_mask[None, :]
        tgt, src = torch.nonzero(edge_mask, as_tuple=True)
        w = A[tgt, src]
        n_edges_after_prune = int(w.numel())
        if w.numel() > MAX_EDGES_SHOWN:
            top = torch.argsort(w.abs(), descending=True)[:MAX_EDGES_SHOWN]
            tgt, src, w = tgt[top], src[top], w[top]

        locs = graph.active_features[graph.selected_features]  # (n_feat, 3): layer, pos, feature
        # activation_values covers ALL active features; index it through selected_features
        # (as circuit_tracer.utils.create_graph_files does).
        acts = graph.activation_values[graph.selected_features]

        def node(i: int) -> GraphNode:
            if i < n_feat:
                layer, pos, f = (int(x) for x in locs[i])
                return GraphNode(id=f"f:L{layer}:P{pos}:{f}", kind="feature", layer=layer, position=pos,
                                 feature=f, activation=float(acts[i]))
            if i < n_feat + n_err:
                layer, pos = divmod(i - n_feat, n_pos)
                return GraphNode(id=f"e:L{layer}:P{pos}", kind="error", layer=layer, position=pos)
            if i < n_feat + n_err + n_pos:
                pos = i - n_feat - n_err
                return GraphNode(id=f"t:P{pos}", kind="token", position=pos, label=strs[pos])
            lt = graph.logit_targets[i - (n_total - n_logits)]
            return GraphNode(id=f"l:{lt.vocab_idx}", kind="logit", position=n_pos - 1, label=lt.token_str)

        kept = torch.nonzero(node_mask).flatten().tolist()
        nodes_by_idx = {i: node(i) for i in kept}
        edges = [GraphEdge(source=nodes_by_idx[s].id, target=nodes_by_idx[t].id, weight=float(x))
                 for t, s, x in zip(tgt.tolist(), src.tolist(), w.tolist())]

        # Reserve of hidden edges for "Expand inputs/outputs" (see RESERVE_EDGES_PER_NODE).
        shown = torch.zeros_like(edge_mask)
        shown[tgt, src] = True
        r_tgt, r_src, r_w = build_reserve(A, pr.node_mask | node_mask, pr.edge_mask, shown)
        r_idx = sorted(set(r_tgt.tolist()) | set(r_src.tolist()))
        r_pos = {i: j for j, i in enumerate(r_idx)}
        reserve = {
            "format": "aimd.graph_reserve",
            "version": 1,
            "nodes": [(nodes_by_idx.get(i) or node(i)).model_dump(mode="json", exclude_none=True) for i in r_idx],
            # [source index, target index, weight] into "nodes"
            "edges": [[r_pos[s], r_pos[t], round(float(x), 6)]
                      for t, s, x in zip(r_tgt.tolist(), r_src.tolist(), r_w.tolist())],
        }
        logit_targets = [TokenProb(token=lt.token_str, token_id=int(lt.vocab_idx), prob=float(pv))
                         for lt, pv in zip(graph.logit_targets, graph.logit_probabilities.tolist())]
        pruning = {
            "method": "circuit_tracer.graph.prune_graph, then top-N cap",
            "node_threshold": NODE_THRESHOLD,
            "edge_threshold": EDGE_THRESHOLD,
            "max_feature_nodes_shown": MAX_FEATURE_NODES_SHOWN,
            "max_edges_shown": MAX_EDGES_SHOWN,
            "feature_rank": "cumulative node influence on logit targets",
            "edge_rank": "|attribution estimate|",
            "replacement_score": round(replacement, 4),
            "completeness_score": round(completeness, 4),
            "n_selected_features": n_feat,
            "n_feature_nodes_after_prune": n_feat_after_prune,
            "n_feature_nodes_kept": sum(1 for i in kept if i < n_feat),
            "n_error_nodes_kept": sum(1 for i in kept if n_feat <= i < n_feat + n_err),
            "n_edges_after_prune": n_edges_after_prune,
            "n_edges_kept": len(edges),
            "n_nodes_full": n_total,
            "n_edges_full": int((A != 0).sum()),
            "edge_weight": "estimated direct attribution (not a validated causal effect)",
            "reserve_rule": "hidden edges that survived pruning, plus each surviving node's strongest "
                            f"{RESERVE_EDGES_PER_NODE} incoming and outgoing edges in the full graph; "
                            f"at most {MAX_RESERVE_EDGES} edges",
            "reserve_edges_per_node": RESERVE_EDGES_PER_NODE,
            "max_reserve_edges": MAX_RESERVE_EDGES,
            "n_reserve_edges": len(reserve["edges"]),
            "n_reserve_nodes": len(reserve["nodes"]),
        }
        return AttributeResult(
            input_tokens=strs, logit_targets=logit_targets, nodes=list(nodes_by_idx.values()), edges=edges,
            n_active_features=int(graph.active_features.shape[0]), pruning=pruning, storage_ref=storage_ref,
            reserve=reserve,
        )

    def _intervene(self, model, tokens, p: InterveneParams, width: int) -> InterveneResult:
        from aimd.worker.torch_intervene import intervene

        avoid = set()
        if p.controls and p.control_graph_job_id:
            key = (p.control_graph_job_id, p.target_token_id)
            if self._rated is None or self._rated[0] != key:  # tests of one graph usually follow each other
                graph, _ = self._saved_graph(p.control_graph_job_id, [int(t) for t in tokens.tolist()], lambda *_: None)
                self._rated = (key, rated_highest(circuit_graph(graph), p.target_token_id))
            avoid = self._rated[1]
        return intervene(model, tokens, p, width, avoid)
