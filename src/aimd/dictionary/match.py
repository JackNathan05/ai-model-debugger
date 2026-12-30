"""Do two feature sets hold features that fire alike? (ADR-017 decision 2.) Needs a GPU; the sets may belong to different models.

    python -m aimd.dictionary.match gemma-3-270m-scope2-16k-small gemma-3-270m-scope2-16k-big --random 500 --out match.json

Both models read the same texts. A model cuts text into its own pieces, so firing is lined up by the words of the text (split at spaces): a
feature's value at a word is its highest value on the pieces of that word. For each asked feature of A:
  1. its best partner is the feature of B, in any layer, whose values correlate most with its own;
  2. the partner's own best partner is looked for in A. Only if that is the asked feature again can the two match;
  3. the correlation must be higher than 99.9% of the best correlations found when the texts are mixed up (A's values moved to other words).
Features that fire on fewer than 20 words are left out: too few to tell. "No match found" does not mean that the other model lacks it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aimd.registry import load_registry

LEAST, CERTAIN, MIXED = 20, 0.999, 1000  # MIXED: at least so many features on mixed-up texts, or the 99.9% would rest on too few
PIECES = 128  # of a text, in one pass of the model
WORD = re.compile(r"\S+")


def word_of_piece(text: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """For every piece of text the number of the word it ends in; -1 for a piece of only spaces."""
    ends = np.array([m.end() for m in WORD.finditer(text)], dtype=np.int64)
    starts = np.array([m.start() for m in WORD.finditer(text)], dtype=np.int64)
    out = np.full(len(offsets), -1, dtype=np.int64)
    if len(ends):
        last = np.array([b for _, b in offsets]) - 1
        i = np.minimum(np.searchsorted(ends, last, side="right"), len(ends) - 1)
        out = np.where((last >= starts[i]) & (last < ends[i]), i, -1)
    return out


def cut(texts: list[str], n_words: int, per_text: int = 70) -> list[str]:
    """The first `per_text` words of each text that is long enough. Short, so that every model reads them in one pass."""
    out = []
    for t in texts:
        found = list(WORD.finditer(t))[:per_text]
        if len(found) == per_text and found[-1].end() < 600:
            out.append(t[:found[-1].end()])
        if len(out) * per_text >= n_words:
            break
    return out


class Reader:
    """One model with its features, reading the texts."""

    def __init__(self, rt, set_id: str, texts: list[str], per_text: int, batch: int = 32):
        from aimd.contracts import JobType, LoadConfig

        spec = rt.registry.transcoder_set(set_id)
        self.set_id, self.width, self.n_layers, self.n_words = set_id, spec.width, spec.n_layers, len(texts) * per_text
        self.model = m = rt._ensure_loaded(LoadConfig(model_id=spec.model_id, transcoder_set_id=set_id, lazy_encoder=True, lazy_decoder=True), JobType.generate, lambda *_: None)
        self.prefix, dev = int(m.ensure_tokenized("x")[0]), m.cfg.device
        coded = m.tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        rows, words = [], []
        for n, (text, ids, off) in enumerate(zip(texts, coded["input_ids"], coded["offset_mapping"])):
            w = word_of_piece(text, off)[:PIECES - 1]
            rows.append([self.prefix, *ids[:PIECES - 1]])
            words.append(np.concatenate([[-1], np.where(w >= 0, w + n * per_text, -1)]))
        # One pass of the model; what every layer reads is kept in main memory (half precision), so each later pass only encodes.
        # The space is reserved once: collecting parts and joining them would need it twice (2 x 19 GB for Qwen3 0.6B and 250,000 words).
        at_all, kept, total, done = [], {}, sum(int((w >= 0).sum()) for w in words), 0

        def keep_rows(x: torch.Tensor, layer: int) -> None:
            part = x[keep].half().cpu()
            if layer not in kept:
                kept[layer] = torch.empty(total, part.shape[1], dtype=torch.half)
            kept[layer][done:done + len(part)] = part

        names = {f"blocks.{i}.{m.feature_input_hook}": i for i in range(spec.n_layers)}
        with torch.inference_mode():
            for i in range(0, len(rows), batch):
                size = max(len(r) for r in rows[i:i + batch])
                toks = torch.full((len(rows[i:i + batch]), size), self.prefix)
                at = torch.full(toks.shape, -1)
                for j, (r, w) in enumerate(zip(rows[i:i + batch], words[i:i + batch])):
                    toks[j, :len(r)], at[j, :len(r)] = torch.tensor(r), torch.from_numpy(w)
                keep = (at >= 0).to(dev)
                at_all.append(at[at >= 0])
                m.run_with_hooks(toks.to(dev), fwd_hooks=[(n, lambda x, hook: keep_rows(x, names[hook.name])) for n in names], stop_at_layer=spec.n_layers)
                done += len(at_all[-1])
        self.at = torch.cat(at_all).to(dev)
        self.inputs = kept
        if any(not torch.isfinite(x).all() for x in self.inputs.values()):
            raise ValueError(f"{set_id} reads values that are too large for half precision.")

    @torch.inference_mode()
    def firing(self, layer: int, only: list[int] | None = None):
        """Part by part: (word, feature, value) of everything that fires in a layer, one entry per word and feature.
        `only`: these features (feature then counts within the list). Not computing the rest makes it hundreds of times less work."""
        t, dev = self.model.transcoders[layer], self.model.cfg.device
        enc, bias, act = t.W_enc.to(dev), t.b_enc, t.activation_function
        limit = getattr(act, "threshold", None)
        if only is not None and (limit is not None or act is F.relu):  # each feature by itself; with "the k strongest" all are needed
            enc, bias = enc[only], bias[only]
            if limit is not None:
                limit = limit[only] if limit.dim() else limit
                act = lambda x: x * (x > limit)  # noqa: E731
            only = None
        width = len(enc)
        rows = min(8192, 2**25 // width)  # 128 MB per step, however many features there are
        place = None
        if only is not None:
            place = torch.full((width,), -1, device=dev)
            place[only] = torch.arange(len(only), device=dev)
        start = 0
        while start < len(self.at):
            end = min(start + rows, len(self.at))
            while end < len(self.at) and self.at[end] == self.at[end - 1]:  # a word is never split over two parts
                end += 1
            acts = act(F.linear(self.inputs[layer][start:end].to(dev, enc.dtype), enc, bias))
            piece, feature = acts.nonzero(as_tuple=True)
            if place is not None:
                kept = place[feature] >= 0
                piece, feature = piece[kept], feature[kept]
            key, back = torch.unique(self.at[start:end][piece] * width + feature, return_inverse=True)
            value = torch.zeros(len(key), device=dev).scatter_reduce_(0, back, acts[piece, feature].float(), "amax", include_self=False)
            yield key // width, key % width if place is None else place[key % width], value
            start = end

    def values(self, features: list[tuple[int, int]]) -> torch.Tensor:
        """[word, asked feature]. The same feature may be asked for more than once."""
        if len(set(features)) < len(features):
            once = list(dict.fromkeys(features))
            return self.values(once)[:, [once.index(f) for f in features]]
        out = torch.zeros(self.n_words, len(features), device=self.model.cfg.device)
        for layer in sorted({f[0] for f in features}):
            here = [j for j, (la, _) in enumerate(features) if la == layer]
            column = torch.tensor(here, device=out.device)
            for word, feature, value in self.firing(layer, [features[j][1] for j in here]):
                out[word, column[feature]] = value
        return out

    def best(self, asked: torch.Tensor) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """For every column of `asked` ([word, column]) the best correlation with any of this set's features, and which feature that is."""
        n = self.n_words
        mean, spread = asked.mean(0), asked.std(0, unbiased=False).clamp_min(1e-9)
        top, who = torch.full((asked.shape[1],), -1.0, device=asked.device), torch.zeros(asked.shape[1], 2, dtype=torch.long)
        for layer in range(self.n_layers):
            both = torch.zeros(self.width, asked.shape[1], device=asked.device)
            s, sq, times = (torch.zeros(self.width, device=asked.device) for _ in range(3))
            for word, feature, value in self.firing(layer):
                for i in range(0, len(word), 25_000):
                    part = slice(i, i + 25_000)
                    both.index_add_(0, feature[part], asked[word[part]] * value[part, None])
                s.index_add_(0, feature, value)
                sq.index_add_(0, feature, value**2)
                times.index_add_(0, feature, torch.ones_like(value))
            own = (sq / n - (s / n) ** 2).clamp_min(0).sqrt()
            for i in range(0, self.width, 16_384):  # in parts: a wide set would take several gigabytes at once
                part = slice(i, i + 16_384)
                r = (both[part] / n - (s[part] / n)[:, None] * mean) / (own[part, None] * spread).clamp_min(1e-12)
                r[times[part] < LEAST] = -1
                v, f = r.max(0)
                better = v > top
                top = torch.where(better, v, top)
                b = better.cpu()
                who[b, 0], who[b, 1] = layer, f.cpu()[b] + i
        return top, [tuple(x) for x in who.tolist()]


def match(asked: list[tuple[int, int]], a_values: torch.Tensor, first: tuple, mixed: torch.Tensor, back: tuple) -> list[dict]:
    """Puts the parts together. `first`: best partners in B; `mixed`: best correlations on mixed-up texts; `back`: the partners' best partners in A."""
    limit = float(torch.quantile(mixed.float(), CERTAIN)) if len(mixed) else 1.0
    out = []
    for i, f in enumerate(asked):
        times = int((a_values[:, i] > 0).sum())
        r, partner = float(first[0][i]), first[1][i]
        why = f"it fires on {times} words, and {LEAST} are needed" if times < LEAST else "nothing fires more alike than on mixed-up texts" if r <= limit else \
            "its best partner has a better partner" if tuple(back[1][i]) != tuple(f) else None
        out.append({"feature": list(f), "words": times, "partner": list(partner), "correlation": round(r, 4), "matched": why is None, "why_not": why})
    return out


def run(rt, set_a: str, set_b: str, asked: list[tuple[int, int]] | int, texts: list[str], per_text: int = 70, seed: int = 0) -> dict:
    """Both directions. `asked`: features of A, or how many to draw at random from those that fire often enough."""
    a = Reader(rt, set_a, texts, per_text)
    if isinstance(asked, int):
        rng, pool = np.random.default_rng(seed), []
        for layer in range(a.n_layers):
            times = torch.zeros(a.width, device=a.model.cfg.device)
            for _, feature, value in a.firing(layer):
                times.index_add_(0, feature, torch.ones_like(value))
            pool += [(layer, f) for f in (times >= LEAST).nonzero().squeeze(1).tolist()]
        asked = [pool[i] for i in sorted(rng.choice(len(pool), min(asked, len(pool)), replace=False))]
    mine = a.values(asked)
    n = len(mine)
    # Values moved to other texts: once to see how many would pass the limit (the first k), and the rest to set it.
    times = -(-MIXED // max(1, len(asked)))
    # Filled in place: a list of parts and their joined copy would take the space twice.
    k = len(asked)
    columns = torch.empty(n, k * (times + 2), device=mine.device)
    for i, by in enumerate([0, n // 2, *((j + 1) * n // (2 * times + 3) for j in range(times))]):
        columns[:, i * k:(i + 1) * k] = mine.roll(by, 0)
    mine = mine.cpu()
    if set_b == set_a:
        b = a
    else:
        del a
        b = Reader(rt, set_b, texts, per_text)
    top, who = b.best(columns)
    del columns
    theirs = b.values(who[:k])
    theirs_mixed = b.values(who[k:2 * k])
    mixed = top[2 * k:]
    top, theirs, theirs_mixed = top.cpu(), theirs.cpu(), theirs_mixed.cpu()
    if set_b == set_a:
        a = b
    else:
        del b
        a = Reader(rt, set_a, texts, per_text)
    back = a.best(torch.cat([theirs, theirs_mixed.roll(-(n // 2), 0)], 1).to(a.model.cfg.device))
    rows = match(asked, mine, (top[:k], who[:k]), mixed, (back[0][:k], back[1][:k]))
    check = match(asked, mine, (top[k:2 * k], who[k:2 * k]), mixed, (back[0][k:], back[1][k:]))
    enough = [r for r in rows if r["words"] >= LEAST]
    return {"a": set_a, "b": set_b, "words": n, "asked": k, "enough": len(enough), "limit": round(float(torch.quantile(mixed.float(), CERTAIN)), 4),
            "matched": sum(r["matched"] for r in rows), "share": sum(r["matched"] for r in rows) / max(1, len(enough)),
            "matched_on_mixed_up_texts": sum(r["matched"] for r in check) / max(1, len(enough)), "features": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set_a")
    ap.add_argument("set_b")
    ap.add_argument("--random", type=int, default=500, help="so many features of A, drawn at random")
    ap.add_argument("--features", type=Path, help="instead: a JSON file with [[layer, feature], ...]")
    ap.add_argument("--words", type=int, default=250_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    from aimd.dictionary.build_examples import CORPUS_REPO, CORPUS_REVISION, load_corpus_texts
    from aimd.worker.runtime import TorchRuntime

    reg = load_registry()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        rt.keep_readers = True
        torch.set_float32_matmul_precision("high")
        asked = [tuple(x) for x in json.loads(args.features.read_text(encoding="utf-8"))] if args.features else args.random
        r = run(rt, args.set_a, args.set_b, asked, cut(load_corpus_texts(), args.words))
    r |= {"date": dt.date.today().isoformat(), "corpus": f"{CORPUS_REPO}@{CORPUS_REVISION}", "revisions": {s: reg.transcoder_set(s).revision for s in (args.set_a, args.set_b)}}
    args.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print({k: v for k, v in r.items() if k != "features"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
