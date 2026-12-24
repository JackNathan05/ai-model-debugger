"""Read side of the feature dictionary: stats, top example contexts and labels for one feature.

Needs only pyarrow, so the API can serve it without loading torch or the model. Layout is
documented in aimd.dictionary.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from aimd.dictionary import DEFAULT_DICTIONARY_DIR

LABELS_FILE = "labels.jsonl"

# Reasons to doubt any description of a feature, from how often it fires on the corpus.
# Measured on the Qwen3 0.6B dictionary (2026-12-24): 0.04% of features fire on over 1% of
# tokens; 44% fire fewer than 5 times.
BROAD_FREQUENCY = 0.01
MIN_FIRINGS = 5


class DictionaryStore:
    """One built dictionary directory (one transcoder set at one revision)."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self._lock = threading.Lock()
        self._labels: dict[tuple[int, int], dict[str, Any]] | None = None

    # -- discovery ---------------------------------------------------------------------------
    @classmethod
    def for_set(cls, transcoder_set_id: str, revision: str,
                root: Path = DEFAULT_DICTIONARY_DIR) -> "DictionaryStore | None":
        d = Path(root) / transcoder_set_id / revision[:12]
        return cls(d) if (d / "manifest.json").exists() else None

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.dir / "manifest.json").read_text())

    def corpus_tokens(self) -> int:
        """Corpus tokens a feature could fire on (the prefix token of each context never counts)."""
        corpus = self.manifest()["corpus"]
        return int(corpus["n_contexts"]) * (int(corpus["ctx_len"]) - 1)

    def layers(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in self.dir.glob("layer_*.parquet"))

    # -- per-feature reads -------------------------------------------------------------------
    def stats(self, layer: int, feature: int) -> dict[str, float] | None:
        path = self.dir / f"stats_{layer}.parquet"
        if not path.exists():
            return None
        t = pq.read_table(path, filters=[("feature", "=", feature)])
        if t.num_rows == 0:
            return None
        row = t.to_pylist()[0]
        return {"max_activation": float(row["max_activation"]), "frequency": float(row["frequency"])}

    def examples(self, layer: int, feature: int, limit: int = 10) -> list[dict[str, Any]]:
        path = self.dir / f"layer_{layer}.parquet"
        if not path.exists():
            return []
        t = pq.read_table(path, filters=[("feature", "=", feature)])
        t = t.sort_by([("rank", "ascending")]).slice(0, limit)
        tokens = _context_tokens(self.dir)
        out = []
        for row in t.to_pylist():
            ctx = int(row["context"])
            out.append({
                "context": ctx,
                "position": int(row["position"]) - 1,
                "activation": float(row["activation"]),
                # The prefix token (position 0) is never an example and reads as noise: drop it
                # and shift the position to match.
                "tokens": tokens[ctx][1:],
            })
        return out

    def feature(self, layer: int, feature: int, n_examples: int = 10) -> dict[str, Any] | None:
        stats = self.stats(layer, feature)
        if stats is None:
            return None
        return {
            "layer": layer,
            "feature": feature,
            **stats,
            "flags": self.flags(stats["frequency"]),
            "examples": self.examples(layer, feature, n_examples),
            "label": self.label(layer, feature),
        }

    def flags(self, frequency: float) -> list[str]:
        """"broad": fires on so many tokens that it may mean several things.
        "rare": fired too few times on the corpus to support a description."""
        if frequency >= BROAD_FREQUENCY:
            return ["broad"]
        if round(frequency * self.corpus_tokens()) < MIN_FIRINGS:
            return ["rare"]
        return []

    # -- labels ------------------------------------------------------------------------------
    def _load_labels(self) -> dict[tuple[int, int], dict[str, Any]]:
        if self._labels is None:
            labels: dict[tuple[int, int], dict[str, Any]] = {}
            path = self.dir / LABELS_FILE
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        labels[(rec["layer"], rec["feature"])] = rec  # later lines win
            self._labels = labels
        return self._labels

    def label(self, layer: int, feature: int) -> dict[str, Any] | None:
        with self._lock:
            return self._load_labels().get((layer, feature))

    def all_labels(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._load_labels().values())

    def search_labels(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Case-insensitive match on label text and explanation (PRD 1.2: search by description)."""
        q = query.strip().lower()
        if not q:
            return []
        hits = [r for r in self.all_labels()
                if q in r.get("label", "").lower() or q in r.get("explanation", "").lower()]
        return hits[:limit]

    def append_label(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        with self._lock:
            with (self.dir / LABELS_FILE).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._load_labels()[(rec["layer"], rec["feature"])] = rec
        return rec


@lru_cache(maxsize=4)
def _context_tokens(directory: Path) -> list[list[str]]:
    t = pq.read_table(directory / "contexts.parquet", columns=["context", "tokens"])
    t = t.sort_by("context")
    ids = t.column("context").to_pylist()
    if ids != list(range(len(ids))):
        raise ValueError(f"{directory}/contexts.parquet: context ids are not 0..n-1")
    return t.column("tokens").to_pylist()


def top_features(store: DictionaryStore, layer: int, n: int) -> list[int]:
    """Most strongly activating features in a layer, for bulk labelling."""
    t = pq.read_table(store.dir / f"stats_{layer}.parquet")
    order = pc.sort_indices(t, sort_keys=[("max_activation", "descending")])
    return t.take(order).column("feature").slice(0, n).to_pylist()
