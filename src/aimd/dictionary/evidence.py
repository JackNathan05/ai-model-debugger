"""Where a feature fires on the corpus, and how a description is tested against it (ADR-007).

A feature's 10 strongest texts are in the dictionary. Everything here needs all of its firings,
which a worker job collects (``collect_firings``) and ``save`` stores as one small file per feature.

Firings are grouped by strength, as a share of the feature's own maximum:
  strong   at least 40%
  medium   10% to 40%
  faint    under 10%: counted, never used as evidence. On the features measured on 2026-12-24
           these were 19-64% of all firings and mostly unrelated to the feature.

Needs only pyarrow, so the API can use it without torch.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from aimd.dictionary.store import DictionaryStore, context_tokens

STRONG, MEDIUM = 0.4, 0.1
PER_GROUP = 10  # test texts per group
MIN_STRONG = 5  # fewer unseen strong texts than this, or fewer silent ones: no test
GROUPS = ("strong", "medium", "random", "same_token")

# Provisional cut-offs (ADR-007): chosen after seeing six features, not validated.
CUTOFFS = {"strong": 0.8, "medium": 0.5, "wrongly_picked": 0.2, "partly_accuracy": 0.65}


# -- stored firings ---------------------------------------------------------------------------
def _path(store: DictionaryStore, layer: int, feature: int) -> Path:
    return store.dir / "firings" / f"L{layer}_{feature}.parquet"


def save(store: DictionaryStore, layer: int, feature: int, firings: list, meta: dict[str, Any]) -> None:
    """``firings``: (context, position with the prefix token, activation), as the worker returns them.
    Raises ValueError when they don't match the dictionary, e.g. another model or a dry-run worker."""
    stats = store.stats(layer, feature)
    if stats is None:
        raise ValueError(f"L{layer}:{feature} is not in the dictionary")
    expected = round(stats["frequency"] * store.corpus_tokens())
    top = max((a for _, _, a in firings), default=0.0)
    if abs(len(firings) - expected) > 2 + 0.02 * expected or abs(top - stats["max_activation"]) > 0.01 * stats["max_activation"]:
        raise ValueError(
            f"the worker found {len(firings)} firings with maximum {top:.2f}, but the dictionary has "
            f"{expected} with maximum {stats['max_activation']:.2f}")
    path = _path(store, layer, feature)
    path.parent.mkdir(exist_ok=True)
    t = pa.table({"context": pa.array([c for c, _, _ in firings], pa.int32()),
                  "position": pa.array([p for _, p, _ in firings], pa.int16()),
                  "activation": pa.array([a for _, _, a in firings], pa.float32())})
    tmp = path.with_suffix(".tmp")
    pq.write_table(t.replace_schema_metadata({"aimd": json.dumps(meta)}), tmp, compression="zstd")
    tmp.replace(path)


def load(store: DictionaryStore, layer: int, feature: int) -> list[tuple[int, int, float]] | None:
    """(context, position without the prefix token, activation), or None if never collected."""
    path = _path(store, layer, feature)
    if not path.exists():
        return None
    t = pq.read_table(path)
    return list(zip(t.column("context").to_pylist(), [p - 1 for p in t.column("position").to_pylist()],
                    t.column("activation").to_pylist()))


def band(activation: float, top: float) -> str:
    return "strong" if activation >= STRONG * top else "medium" if activation >= MEDIUM * top else "faint"


def summary(store: DictionaryStore, firings: list) -> dict[str, Any]:
    """What the feature panel shows: counts by strength, the tokens it fires on, some medium texts."""
    tokens = context_tokens(store.dir)
    top = max(a for _, _, a in firings)
    bands = {"strong": 0, "medium": 0, "faint": 0}
    words: dict[str, list[float]] = defaultdict(list)
    medium = []
    for c, p, a in firings:
        b = band(a, top)
        bands[b] += 1
        if b != "faint":
            words[tokens[c][p]].append(a)
        if b == "medium":
            medium.append((c, p, a))
    ranked = sorted(words.items(), key=lambda kv: (-len(kv[1]), -max(kv[1])))[:12]
    shown = random.Random(0).sample(medium, min(5, len(medium)))
    return {
        "count": len(firings),
        "bands": bands,
        "tokens": [{"token": w, "count": len(v), "max_activation": max(v)} for w, v in ranked],
        "distinct_tokens": len(words),
        "medium_examples": [example(tokens, c, p, a) for c, p, a in sorted(shown, key=lambda h: -h[2])],
    }


def example(tokens: list[list[str]], context: int, position: int, activation: float) -> dict[str, Any]:
    return {"context": context, "position": position, "activation": activation, "tokens": tokens[context]}


# -- choosing texts ---------------------------------------------------------------------------
class _Picker:
    """Picks texts so that no text is used twice, in any group."""

    def __init__(self, tokens: list[list[str]], firings: list, exclude: set[int], rng: random.Random):
        self.tokens, self.rng = tokens, rng
        self.taken = set(exclude)
        self.top = max(a for _, _, a in firings)
        self.act = {(c, p): a for c, p, a in firings}
        self.fires_in = {c for c, _, _ in firings}
        self.groups: dict[str, list] = {"strong": [], "medium": [], "faint": []}
        for c, p, a in firings:
            self.groups[band(a, self.top)].append((c, p))
        self.items: list[dict[str, Any]] = []

    def n_texts(self, kind: str) -> int:
        return len({c for c, _ in self.groups[kind]} - self.taken)

    def take(self, kind: str, pool: list[tuple[int, int]], n: int) -> None:
        for c, p in self.rng.sample(pool, len(pool)):
            if n <= 0:
                return
            if c not in self.taken:
                self.taken.add(c)
                self.items.append({"kind": kind, "context": c, "position": p,
                                   "activation": round(self.act.get((c, p), 0.0), 3)})
                n -= 1

    def take_firings(self, kind: str, n: int) -> None:
        self.take(kind, self.groups[kind], n)

    def take_silent(self, n_random: int, n_same_token: int) -> None:
        """Tokens where the feature is silent: a random one, and one whose text it does fire on
        elsewhere, which only a precise description can rule out. Texts where it never fires come
        first. A broad feature may fire somewhere in every text; then its silent tokens are used."""
        words = {self.tokens[c][p] for k in ("strong", "medium") for c, p in self.groups[k]}
        texts = range(len(self.tokens))
        pools = [[c for c in texts if c not in self.fires_in], [c for c in texts if c in self.fires_in]]
        for kind, n in (("same_token", n_same_token), ("random", n_random)):
            for pool in pools:
                left = n - sum(i["kind"] == kind for i in self.items)
                if left <= 0:
                    break
                if kind == "same_token":
                    spots = [(c, p) for c in pool for p, t in enumerate(self.tokens[c])
                             if t in words and p >= 3 and (c, p) not in self.act]
                else:
                    spots = [(c, self.rng.randrange(min(8, len(self.tokens[c]) // 2), len(self.tokens[c]))) for c in pool]
                    spots = [s for s in spots if s not in self.act]
                self.take(kind, spots, left)


def writing_items(store: DictionaryStore, firings: list, seed: int) -> list[dict[str, Any]]:
    """Texts to write a description from. At least half of the strong and medium texts are left
    for testing it. The seed changes on every new description, so "describe again" sees other texts."""
    pick = _Picker(context_tokens(store.dir), firings, set(), random.Random(seed))
    pick.take_firings("strong", min(8, max(pick.n_texts("strong") // 2, min(3, pick.n_texts("strong")))))
    pick.take_firings("medium", min(5, pick.n_texts("medium") // 2))
    pick.take_silent(0, 5)
    return pick.items


def test_items(store: DictionaryStore, firings: list, used: set[int], seed: int) -> list[dict[str, Any]]:
    """Shuffled texts to test a description on, leaving out the ones it was written from."""
    rng = random.Random(seed)
    pick = _Picker(context_tokens(store.dir), firings, used, rng)
    pick.take_firings("strong", PER_GROUP)
    pick.take_firings("medium", PER_GROUP)
    pick.take_silent(PER_GROUP, PER_GROUP)
    rng.shuffle(pick.items)
    return pick.items


test_items.__test__ = False  # not a pytest test


# -- scoring ----------------------------------------------------------------------------------
def score(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Groups, balanced accuracy and status from items that carry ``picked`` (what Claude said)."""
    groups = {}
    for kind in GROUPS:
        of_kind = [i for i in items if i["kind"] == kind]
        groups[kind] = {"picked": sum(bool(i["picked"]) for i in of_kind), "total": len(of_kind)}

    def rate(*kinds: str) -> float:
        total = sum(groups[k]["total"] for k in kinds)
        return sum(groups[k]["picked"] for k in kinds) / total if total else 0.0

    wrongly = rate("random", "same_token")
    accuracy = round((rate("strong", "medium") + 1 - wrongly) / 2, 3)
    reasons = []
    if rate("strong") < CUTOFFS["strong"]:
        reasons.append("misses_strong")
    if groups["medium"]["total"] and rate("medium") < CUTOFFS["medium"]:
        reasons.append("misses_medium")
    if wrongly > CUTOFFS["wrongly_picked"]:
        reasons.append("too_loose")
    status = "supported" if not reasons else "partly" if accuracy >= CUTOFFS["partly_accuracy"] else "not_supported"
    return {"status": status, "reasons": reasons, "balanced_accuracy": accuracy, "groups": groups}
