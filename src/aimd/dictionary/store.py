"""Read side of the feature dictionary: stats, top example contexts and labels for one feature.

Needs only pyarrow, so the API can serve it without loading torch or the model. Layout is
documented in aimd.dictionary.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from aimd.dictionary import DEFAULT_DICTIONARY_DIR

LABELS_FILE = "labels.jsonl"
CHECKS_FILE = "checks.jsonl"
REVIEWS_FILE = "reviews.jsonl"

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
        self._cache: _Records | None = None
        self._read: tuple[int, ...] = ()  # the size of each record file when it was read
        self._broad: list[tuple[int, int]] | None = None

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

    def broad_features(self) -> list[tuple[int, int]] | None:
        """(layer, feature) of every broad feature, or None when there are no statistics to tell."""
        if self._broad is None:
            paths = sorted(self.dir.glob("stats_*.parquet"))
            if not paths:
                return None
            self._broad = [(int(p.stem.split("_")[1]), f) for p in paths for f in pq.read_table(
                p, columns=["feature"], filters=[("frequency", ">=", BROAD_FREQUENCY)])["feature"].to_pylist()]
        return self._broad

    def examples(self, layer: int, feature: int, limit: int = 10) -> list[dict[str, Any]]:
        path = self.dir / f"layer_{layer}.parquet"
        if not path.exists():
            return []
        t = pq.read_table(path, filters=[("feature", "=", feature)])
        t = t.sort_by([("rank", "ascending")]).slice(0, limit)
        tokens = context_tokens(self.dir)
        out = []
        for row in t.to_pylist():
            ctx = int(row["context"])
            out.append({
                "context": ctx,
                "position": int(row["position"]) - 1,
                "activation": float(row["activation"]),
                "tokens": tokens[ctx],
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

    # -- descriptions, tests and reviews (ADR-007) -------------------------------------------
    # Three append-only files. Nothing is ever changed or removed: a new description, a test
    # result or a review adds a line, and what counts today is worked out from all of them.
    def _records(self) -> "_Records":
        # Another store object may have added lines, and lines are only ever added, so the sizes tell.
        paths = [self.dir / name for name in (LABELS_FILE, CHECKS_FILE, REVIEWS_FILE)]
        sizes = tuple(p.stat().st_size if p.exists() else 0 for p in paths)
        if self._cache is None or sizes != self._read:
            self._cache, self._read = _Records(self.dir), sizes
        return self._cache

    def label(self, layer: int, feature: int) -> dict[str, Any] | None:
        """The description to show first, or None. One a person wrote or confirmed comes before
        Claude's, then the newest. Rejected ones are never used as the feature's name."""
        with self._lock:
            return self._records().current((layer, feature))

    def descriptions(self, layer: int, feature: int) -> list[dict[str, Any]]:
        """Every description of a feature, newest first, with its latest review and full latest test."""
        with self._lock:
            r = self._records()
            return [r.view(d, full=True) for d in reversed(r.labels.get((layer, feature), []))]

    def all_labels(self) -> list[dict[str, Any]]:
        with self._lock:
            r = self._records()
            return [cur for key in r.labels if (cur := r.current(key)) is not None]

    def search_labels(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Case-insensitive match on label text and explanation (PRD 1.2: search by description)."""
        q = query.strip().lower()
        if not q:
            return []
        hits = [r for r in self.all_labels()
                if q in r.get("label", "").lower() or q in r.get("explanation", "").lower()]
        return hits[:limit]

    def append_label(self, record: dict[str, Any]) -> dict[str, Any]:
        return self._append(LABELS_FILE, record)

    def append_check(self, record: dict[str, Any]) -> dict[str, Any]:
        """A test of one description; ``label_id`` says which."""
        return self._append(CHECKS_FILE, record)

    def append_review(self, record: dict[str, Any]) -> dict[str, Any]:
        """A person's verdict on one description: confirmed, rejected or cleared."""
        return self._append(REVIEWS_FILE, record)

    def _append(self, name: str, record: dict[str, Any]) -> dict[str, Any]:
        rec = {"id": uuid.uuid4().hex[:12],
               "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        with self._lock:
            with (self.dir / name).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")  # read again when needed
        return rec

    # -- related features --------------------------------------------------------------------
    def related(self, layer: int, feature: int, limit: int = 8) -> list[dict[str, Any]]:
        """Features in any layer whose strongest examples include the same tokens of the same texts.
        A measured overlap, not a causal link."""
        mine = {(e["context"], e["position"] + 1) for e in self.examples(layer, feature)}
        if not mine:
            return []
        contexts = sorted({c for c, _ in mine})
        shared: dict[tuple[int, int], int] = {}
        for la in self.layers():
            t = pq.read_table(self.dir / f"layer_{la}.parquet", columns=["feature", "context", "position"],
                              filters=[("context", "in", contexts)])
            for f, c, p in zip(*(t.column(k).to_pylist() for k in ("feature", "context", "position"))):
                if (c, p) in mine and (la, f) != (layer, feature):
                    shared[(la, f)] = shared.get((la, f), 0) + 1
        top = sorted(((n, key) for key, n in shared.items() if n >= 2),
                     key=lambda x: (-x[0], abs(x[1][0] - layer), x[1]))[:limit]
        return [{"layer": la, "feature": f, "shared_examples": n, "of": len(mine), "label": self.label(la, f)}
                for n, (la, f) in top]


class _Records:
    """The three record files, joined. Guarded by the store's lock."""

    def __init__(self, directory: Path):
        self.labels: dict[tuple[int, int], list[dict[str, Any]]] = {}  # oldest first
        self.checks: dict[str, dict[str, Any]] = {}  # label id -> latest test
        self.reviews: dict[str, dict[str, Any]] = {}  # label id -> latest review
        for name in (LABELS_FILE, CHECKS_FILE, REVIEWS_FILE):
            path = directory / name
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        # Descriptions saved before 2026-12-24 have no id: derive a stable one.
                        rec.setdefault("id", hashlib.sha1(line.strip().encode()).hexdigest()[:12])
                        self.add(name, rec)

    def add(self, name: str, rec: dict[str, Any]) -> None:
        if name == LABELS_FILE:
            self.labels.setdefault((rec["layer"], rec["feature"]), []).append(rec)
        elif name == CHECKS_FILE:
            self.checks[rec["label_id"]] = rec
        else:
            self.reviews[rec["label_id"]] = rec

    def verdict(self, rec: dict[str, Any]) -> str | None:
        v = self.reviews.get(rec["id"], {}).get("verdict")
        return None if v == "cleared" else v

    def current(self, key: tuple[int, int]) -> dict[str, Any] | None:
        usable = [d for d in self.labels.get(key, []) if self.verdict(d) != "rejected"]
        by_person = [d for d in usable if d.get("source") == "human" or self.verdict(d) == "confirmed"]
        if by_person:
            def when(d: dict[str, Any]) -> str:
                confirmed = self.reviews[d["id"]]["created_at"] if self.verdict(d) == "confirmed" else ""
                return max(d.get("created_at", ""), confirmed)
            best = max(enumerate(by_person), key=lambda x: (when(x[1]), x[0]))[1]
            return self.view(best)
        return self.view(usable[-1]) if usable else None

    def view(self, rec: dict[str, Any], full: bool = False) -> dict[str, Any]:
        check = self.checks.get(rec["id"])
        if check is not None and not full:
            check = {k: check[k] for k in ("id", "status", "reasons", "balanced_accuracy", "created_at") if k in check}
        review = self.reviews.get(rec["id"]) if self.verdict(rec) else None
        return {**rec, "check": check, "review": review}


@lru_cache(maxsize=4)
def context_tokens(directory: Path) -> list[list[str]]:
    """Each text's tokens without the prefix token (position 0), which is never an example and
    reads as noise. Positions given out by this package count from the token after it."""
    t = pq.read_table(directory / "contexts.parquet", columns=["context", "tokens"])
    t = t.sort_by("context")
    ids = t.column("context").to_pylist()
    if ids != list(range(len(ids))):
        raise ValueError(f"{directory}/contexts.parquet: context ids are not 0..n-1")
    return [row[1:] for row in t.column("tokens").to_pylist()]


def top_features(store: DictionaryStore, layer: int, n: int) -> list[int]:
    """Most strongly activating features in a layer, for bulk labelling."""
    t = pq.read_table(store.dir / f"stats_{layer}.parquet")
    order = pc.sort_indices(t, sort_keys=[("max_activation", "descending")])
    return t.take(order).column("feature").slice(0, n).to_pylist()
