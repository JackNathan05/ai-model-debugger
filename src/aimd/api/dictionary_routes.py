"""Feature dictionary endpoints: example contexts, statistics and labels (PRD Phase 1.2).

The dictionary is built offline (python -m aimd.dictionary.build_examples) and read here with
pyarrow only. Describing a feature and testing a description call Claude; they are the only
endpoints that send data off the machine, and only when a user asks for it.

Testing (ADR-007) needs every firing of the feature, which a worker job collects on request. That
job belongs to no experiment, so it is tracked here in memory: if the API restarts meanwhile, the
user starts it again.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal

import pyarrow.parquet as pq
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field, ValidationError, field_validator

from aimd.api.errors import ApiError, worker_unavailable
from aimd.contracts import (
    CollectFiringsParams,
    CollectFiringsResult,
    ErrorCode,
    FeatureRef,
    JobRequest,
    JobStatus,
    LoadConfig,
)
from aimd.dictionary import DEFAULT_DICTIONARY_DIR, evidence
from aimd.dictionary.search import DescriptionSearch, SearchUnavailable
from aimd.dictionary.store import DictionaryStore, context_tokens
from aimd.ports import NotFoundError, WorkerClient, WorkerRequestError, WorkerUnavailableError
from aimd.registry import DType, Registry, RegistryError

# (store, layer, feature) -> label record. Injected so tests never call the real API.
Labeler = Callable[[DictionaryStore, int, int], dict[str, Any]]


# (store, layer, feature, label id) -> test record.
Checker = Callable[[DictionaryStore, int, int, str], dict[str, Any]]

SIGN_IN_HINT = ("Sign in to Claude Code (`claude`) on the machine that runs the API, or run `ant auth login` / "
                "set ANTHROPIC_API_KEY, then try again.")


class DescriptionCreate(BaseModel):
    """A description written by a person, on its own or correcting another one."""

    label: str = Field(max_length=200)
    explanation: str = Field(default="", max_length=2000)
    corrects: str | None = None

    @field_validator("label")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("the description is empty")
        return v.strip()


class ReviewCreate(BaseModel):
    verdict: Literal["confirmed", "rejected", "cleared"]
    note: str | None = Field(default=None, max_length=2000)


def _default_checker(store: DictionaryStore, layer: int, feature: int, label_id: str) -> dict[str, Any]:
    from aimd.dictionary.label import check_description

    return check_description(store, layer, feature, label_id)


def _with_wrong_texts(store: DictionaryStore, check: dict[str, Any] | None) -> dict[str, Any] | None:
    """A test as the UI shows it: the texts it got wrong, with their tokens, instead of every text."""
    if check is None:
        return None
    tokens = context_tokens(store.dir)
    wrong = [{**i, "tokens": tokens[i["context"]]} for i in check.get("items", [])
             if i["picked"] != (i["kind"] in ("strong", "medium"))]
    return {**{k: v for k, v in check.items() if k != "items"}, "wrong": wrong}


def _default_labeler(store: DictionaryStore, layer: int, feature: int) -> dict[str, Any]:
    from aimd.dictionary.label import label_feature

    return label_feature(store, layer, feature)


def install_dictionary_routes(app: FastAPI, reg: Registry, root: Path | None,
                              labeler: Labeler | None, worker: WorkerClient,
                              checker: Checker | None = None,
                              search: DescriptionSearch | None = None) -> SimpleNamespace:
    root = Path(root) if root is not None else DEFAULT_DICTIONARY_DIR
    label_fn = labeler or _default_labeler
    check_fn = checker or _default_checker
    search = search or DescriptionSearch()  # loads its model on the first search
    collecting: dict[tuple[str, int, int], str] = {}  # feature -> worker job id
    collect_lock = threading.Lock()
    stores: dict[str, DictionaryStore] = {}

    def store_for(set_id: str) -> DictionaryStore:
        try:
            tc = reg.transcoder_set(set_id)
        except RegistryError:
            raise ApiError(404, ErrorCode.not_found, f"Unknown transcoder set '{set_id}'.") from None
        if set_id not in stores:
            s = DictionaryStore.for_set(tc.id, tc.revision, root)
            if s is None:
                raise ApiError(
                    404, ErrorCode.not_found,
                    f"No feature dictionary has been built for '{set_id}' at revision {tc.revision[:12]}.",
                    f"Run: python -m aimd.dictionary.build_examples --transcoder-set {set_id}",
                )
            stores[set_id] = s
        return stores[set_id]

    @app.get("/api/dictionary/{set_id}")
    def dictionary_info(set_id: str) -> dict:
        s = store_for(set_id)
        m = s.manifest()
        return {
            "transcoder_set_id": set_id,
            "layers": s.layers(),
            "n_labels": len(s.all_labels()),
            "corpus": m.get("corpus"),
            "top_k": m.get("top_k"),
            "model_revision": m.get("model_revision"),
            "transcoder_revision": m.get("transcoder_revision"),
            "created_at": m.get("created_at"),
        }

    @app.get("/api/dictionary/{set_id}/features/{layer}/{feature}")
    def dictionary_feature(set_id: str, layer: int, feature: int,
                           examples: int = Query(10, ge=0, le=50)) -> dict:
        s = store_for(set_id)
        out = s.feature(layer, feature, examples)
        if out is None:
            raise ApiError(
                404, ErrorCode.not_found,
                f"L{layer}:{feature} never fired on the dictionary corpus, so there are no examples.",
                "It may fire only on rare text; the prompt's own activations are still valid.",
            )
        firings = evidence.load(s, layer, feature)
        out["firings"] = evidence.summary(s, firings) if firings else None
        out["descriptions"] = [{**d, "check": _with_wrong_texts(s, d["check"])}
                               for d in s.descriptions(layer, feature)]
        # The current description with its full test, not the short form that lists of labels carry.
        current = (out["label"] or {}).get("id")
        out["label"] = next((d for d in out["descriptions"] if d["id"] == current), None)
        return out

    @app.get("/api/dictionary/{set_id}/features/{layer}/{feature}/related")
    def related_features(set_id: str, layer: int, feature: int) -> list[dict]:
        return store_for(set_id).related(layer, feature)

    # -- collecting every firing (a GPU job) ----------------------------------------------
    def firings_status(set_id: str, s: DictionaryStore, layer: int, feature: int) -> dict:
        """ready | none | queued | running | failed, saving the worker's result when it is done."""
        key = (set_id, layer, feature)
        if evidence.load(s, layer, feature):
            return {"status": "ready"}
        job_id = collecting.get(key)
        if job_id is None:
            return {"status": "none"}

        def failed(message: str, hint: str | None = None) -> dict:
            collecting.pop(key, None)
            return {"status": "failed", "error": {"message": message, "hint": hint}}

        try:
            job = worker.status(job_id)
            if job.status in (JobStatus.queued, JobStatus.running):
                return {"status": job.status.value, "progress": job.progress, "message": job.message}
            if job.status is not JobStatus.succeeded:
                return failed(job.error.message if job.error else "The job was cancelled.",
                              job.error.hint if job.error else None)
            result = CollectFiringsResult.model_validate(worker.result(job_id))
        except NotFoundError:
            return failed("The worker no longer has this job, most likely because it was restarted.", "Start it again.")
        except WorkerUnavailableError as exc:
            raise worker_unavailable(str(exc) or None) from None
        except ValidationError:
            return failed("The worker returned a result in an unexpected format.",
                          "Check that the worker and API are the same version.")
        firings = next((f.firings for f in result.features if (f.layer, f.feature) == (layer, feature)), [])
        try:
            evidence.save(s, layer, feature, firings, {
                "job_id": job_id, "finished_at": str(job.finished_at),
                "repro": job.repro.model_dump(mode="json") if job.repro else None})
        except ValueError as exc:
            return failed(f"The result was not saved because it does not match the dictionary: {exc}.",
                          "Check that the worker runs the same model and transcoder revisions, not a dry run.")
        collecting.pop(key, None)
        return {"status": "ready"}

    @app.get("/api/dictionary/{set_id}/features/{layer}/{feature}/firings")
    def get_firings_status(set_id: str, layer: int, feature: int) -> dict:
        s = store_for(set_id)
        with collect_lock:
            return firings_status(set_id, s, layer, feature)

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/firings", status_code=202)
    def collect_firings(set_id: str, layer: int, feature: int) -> dict:
        """Start finding every firing of the feature, unless that is done or already running."""
        s = store_for(set_id)
        if s.stats(layer, feature) is None:
            raise ApiError(404, ErrorCode.not_found, f"L{layer}:{feature} never fired on the dictionary corpus.")
        with collect_lock:
            now = firings_status(set_id, s, layer, feature)
            if now["status"] in ("ready", "queued", "running"):
                return now
            tc = reg.transcoder_set(set_id)
            contexts = pq.read_table(s.dir / "contexts.parquet", columns=["context", "token_ids"]).sort_by("context")
            try:
                # The dictionary was built in float32. Reuse the loaded setup when it matches, so
                # nothing is reloaded; otherwise load the smallest one.
                loaded = worker.capabilities().loaded_config
                same = loaded is not None and loaded.transcoder_set_id == set_id and loaded.dtype is DType.float32
                job = worker.submit(JobRequest(
                    experiment_id="dictionary",
                    load=loaded if same else LoadConfig(model_id=tc.model_id, transcoder_set_id=set_id,
                                                        lazy_encoder=True, lazy_decoder=True),
                    params=CollectFiringsParams(features=[FeatureRef(layer=layer, feature=feature)],
                                                contexts=contexts.column("token_ids").to_pylist())))
            except WorkerUnavailableError as exc:
                raise worker_unavailable(str(exc) or None) from None
            except WorkerRequestError as exc:
                raise ApiError(exc.status_code, exc.error.code, exc.error.message, exc.error.hint) from None
            collecting[(set_id, layer, feature)] = job.job_id
            return {"status": job.status.value, "progress": job.progress, "message": job.message}

    # -- descriptions: a person's versions, reviews and tests ------------------------------
    def description(s: DictionaryStore, layer: int, feature: int, label_id: str) -> dict:
        for d in s.descriptions(layer, feature):
            if d["id"] == label_id:
                return {**d, "check": _with_wrong_texts(s, d["check"])}
        raise ApiError(404, ErrorCode.not_found, f"L{layer}:{feature} has no description '{label_id}'.")

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/descriptions", status_code=201)
    def write_description(set_id: str, layer: int, feature: int, body: DescriptionCreate) -> dict:
        s = store_for(set_id)
        if s.stats(layer, feature) is None:
            raise ApiError(404, ErrorCode.not_found, f"L{layer}:{feature} never fired on the dictionary corpus.")
        if body.corrects is not None:
            description(s, layer, feature, body.corrects)
        rec = s.append_label({"layer": layer, "feature": feature, "label": body.label,
                              "explanation": body.explanation.strip(), "source": "human", "corrects": body.corrects})
        return description(s, layer, feature, rec["id"])

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/descriptions/{label_id}/review")
    def review_description(set_id: str, layer: int, feature: int, label_id: str, body: ReviewCreate) -> dict:
        s = store_for(set_id)
        description(s, layer, feature, label_id)
        s.append_review({"label_id": label_id, "layer": layer, "feature": feature,
                         "verdict": body.verdict, "note": body.note})
        return description(s, layer, feature, label_id)

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/descriptions/{label_id}/test")
    def test_description(set_id: str, layer: int, feature: int, label_id: str) -> dict:
        """Ask Claude to predict, from the description alone, where the feature fires on unseen texts."""
        s = store_for(set_id)
        description(s, layer, feature, label_id)
        if not evidence.load(s, layer, feature):
            raise ApiError(409, ErrorCode.invalid_request, "This feature's firings have not been collected yet.",
                           "Collect them first; it takes about a minute on the GPU.")
        ask_claude(lambda: check_fn(s, layer, feature, label_id))
        return description(s, layer, feature, label_id)

    def ask_claude(call: Callable[[], dict]) -> dict:
        from aimd.dictionary.label import LabelerUnavailable

        try:
            return call()
        except LabelerUnavailable as exc:
            raise ApiError(503, ErrorCode.labeler_unavailable, str(exc), SIGN_IN_HINT) from None

    @app.get("/api/dictionary/{set_id}/labels")
    def dictionary_labels(set_id: str, q: str | None = Query(None, max_length=200),
                          limit: int = Query(200, ge=1, le=5000)) -> list[dict]:
        s = store_for(set_id)
        return s.search_labels(q, limit) if q else s.all_labels()[:limit]

    @app.get("/api/dictionary/{set_id}/search")
    def search_features(set_id: str, q: str = Query(min_length=1, max_length=200),
                        limit: int = Query(10, ge=1, le=50)) -> dict:
        """Described features whose description is close in meaning to ``q``, with their evidence."""
        s = store_for(set_id)
        if not q.strip():
            raise ApiError(400, ErrorCode.invalid_request, "Type what to look for.")
        try:
            found = search(s, q.strip(), limit)
        except SearchUnavailable as exc:
            raise ApiError(503, ErrorCode.search_unavailable, f"Search is not set up: {exc}.",
                           'Run: pip install -e ".[search]", then python -m aimd.dictionary.search --download '
                           "(90 MB, once).") from None
        hits = [{"score": round(score, 3), **s.feature(d["layer"], d["feature"], 3)} for score, d in found
                if s.stats(d["layer"], d["feature"])]
        return {"described": len(s.all_labels()), "hits": hits}

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/label")
    def dictionary_label_feature(set_id: str, layer: int, feature: int) -> dict:
        s = store_for(set_id)
        if s.stats(layer, feature) is None:
            raise ApiError(404, ErrorCode.not_found,
                           f"L{layer}:{feature} has no examples to describe.")
        return ask_claude(lambda: label_fn(s, layer, feature))

    # -- for the research agent (ADR-011): the same steps, without a click for each --------------
    def can_describe(set_id: str, layer: int, feature: int) -> bool:
        try:
            s = store_for(set_id)
        except ApiError:
            return False  # no dictionary for this feature set
        return s.stats(layer, feature) is not None and not (s.label(layer, feature) or {}).get("label")

    def collect(set_id: str, layer: int, feature: int) -> str | None:
        """Start collecting its firings. The worker's job id, or None when they are already there."""
        if collect_firings(set_id, layer, feature)["status"] == "ready":
            return None
        return collecting[(set_id, layer, feature)]

    def collected(set_id: str, layer: int, feature: int, job_id: str) -> dict:
        """The state of that job, also after the API was restarted."""
        with collect_lock:
            collecting.setdefault((set_id, layer, feature), job_id)
            return firings_status(set_id, store_for(set_id), layer, feature)

    def test(set_id: str, layer: int, feature: int, label_id: str) -> dict:
        return check_fn(store_for(set_id), layer, feature, label_id)

    def cancel(job_id: str) -> None:
        try:
            worker.cancel(job_id)
        except (NotFoundError, WorkerUnavailableError, WorkerRequestError):
            pass

    return SimpleNamespace(can_describe=can_describe, collect=collect, collected=collected, cancel=cancel, test=test,
                           describe=lambda set_id, layer, feature: label_fn(store_for(set_id), layer, feature))
