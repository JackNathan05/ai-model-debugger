"""Feature dictionary endpoints: example contexts, statistics and labels (PRD Phase 1.2).

The dictionary is built offline (python -m aimd.dictionary.build_examples) and read here with
pyarrow only. Labelling calls Claude; it is the one endpoint that sends data off the machine,
and only when a user asks for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Query

from aimd.api.errors import ApiError
from aimd.contracts import ErrorCode
from aimd.dictionary import DEFAULT_DICTIONARY_DIR
from aimd.dictionary.store import DictionaryStore
from aimd.registry import Registry, RegistryError

# (store, layer, feature) -> label record. Injected so tests never call the real API.
Labeler = Callable[[DictionaryStore, int, int], dict[str, Any]]


def _default_labeler(store: DictionaryStore, layer: int, feature: int) -> dict[str, Any]:
    from aimd.dictionary.label import label_feature

    return label_feature(store, layer, feature)


def install_dictionary_routes(app: FastAPI, reg: Registry, root: Path | None,
                              labeler: Labeler | None) -> None:
    root = Path(root) if root is not None else DEFAULT_DICTIONARY_DIR
    label_fn = labeler or _default_labeler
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
        return out

    @app.get("/api/dictionary/{set_id}/labels")
    def dictionary_labels(set_id: str, q: str | None = Query(None, max_length=200),
                          limit: int = Query(200, ge=1, le=5000)) -> list[dict]:
        s = store_for(set_id)
        return s.search_labels(q, limit) if q else s.all_labels()[:limit]

    @app.post("/api/dictionary/{set_id}/features/{layer}/{feature}/label")
    def dictionary_label_feature(set_id: str, layer: int, feature: int) -> dict:
        from aimd.dictionary.label import LabelerUnavailable

        s = store_for(set_id)
        if s.stats(layer, feature) is None:
            raise ApiError(404, ErrorCode.not_found,
                           f"L{layer}:{feature} has no examples to describe.")
        try:
            return label_fn(s, layer, feature)
        except LabelerUnavailable as exc:
            raise ApiError(503, ErrorCode.labeler_unavailable, str(exc),
                           "Sign in to Claude Code (`claude`) on the machine that runs the API, or run `ant auth login` / set ANTHROPIC_API_KEY, then try again.") from None
