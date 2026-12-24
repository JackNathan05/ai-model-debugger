"""DG 2.1 spike: can a description predict where its feature fires, on texts it was not written from?

For each labelled feature, Claude sees the description and 20 shuffled texts with one token marked:
  5 strong firings (at least 40% of the feature's maximum), 5 medium (10-40%), 5 random tokens, and
  5 "same token" tokens (the same token text as a strong or medium firing, but the feature stays
  silent). It is not told which is which, or any activation.
As controls, the same texts are judged with an unrelated feature's description, and with a similar
feature's description where there is one (NEAR).

Round 1 (2026-12-24) split firings by rank instead: top and bottom third. The bottom third turned out
to be firings at 0.2-4% of the maximum, mostly unrelated to the feature, so the bands are now set by
strength. --skip leaves out the texts an earlier round used.

Needs experiments/results/feature_profiles.json (feature_profile_spike.py). Makes 2-3 Claude calls
per feature, and sends only public corpus text.

    python experiments/label_check_spike.py [--dry-run] [--seed 1] [--skip results/earlier.json] [--out name.json]
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from aimd.dictionary.label import DEFAULT_MODEL, make_client, render_example
from aimd.dictionary.store import DictionaryStore
from aimd.registry import load_registry

RESULTS = Path(__file__).parent / "results"
N = 5
STRONG, MEDIUM = 0.4, 0.1  # share of the feature's maximum activation
# Pairs that were given similar descriptions: two Japanese ones, two currency ones.
NEAR = {"17:109547": "16:121007", "16:121007": "17:109547", "20:60979": "23:102211", "23:102211": "20:60979"}
SYSTEM = (
    "You check descriptions of features inside a language model. You get one description and a "
    "numbered list of texts. In each text one token is wrapped in [[double brackets]]. For each "
    "text, decide whether a feature that fits the description would fire on the marked token, "
    "given what comes before it. Judge only by the description. Answer for every text."
)
SCHEMA = {"type": "object", "properties": {"fires": {
    "type": "array", "items": {"type": "integer"},
    "description": "Numbers of the texts where the feature would fire. Empty if none."}},
    "required": ["fires"], "additionalProperties": False}


def pick(tokens: list[list[str]], firings: list, used: set[int], rng: random.Random) -> list[dict]:
    """20 texts of four kinds. Contexts the description was written from are left out."""
    fire_ctx = {c for c, _, _ in firings}
    top = max(a for _, _, a in firings)
    held = [h for h in firings if h[0] not in used]
    out = []

    def take(kind, pool):
        seen, n = set(), 0
        for c, p in rng.sample(pool, len(pool)):
            if c in seen:
                continue  # one text per document
            seen.add(c)
            out.append({"kind": kind, "context": c, "position": p})
            n += 1
            if n == N:
                break

    take("strong", [(c, p) for c, p, a in held if a >= STRONG * top])
    take("medium", [(c, p) for c, p, a in held if MEDIUM * top <= a < STRONG * top])
    silent = [c for c in range(len(tokens)) if c not in fire_ctx and c not in used]
    take("random", [(c, rng.randrange(8, len(tokens[c]))) for c in rng.sample(silent, N * 3)])
    words = {tokens[c][p] for c, p, a in firings if a >= MEDIUM * top}
    take("same_token", [(c, p) for c in silent for p, t in enumerate(tokens[c]) if t in words and p >= 3])
    rng.shuffle(out)
    return out


def score(items: list[dict], said: set[int]) -> dict:
    r = {}
    for kind in ("strong", "medium", "random", "same_token"):
        idx = [i + 1 for i, it in enumerate(items) if it["kind"] == kind]
        r[kind] = [sum(i in said for i in idx), len(idx)]
    pos = [r["strong"], r["medium"]]
    neg = [r["random"], r["same_token"]]
    tpr = sum(a for a, _ in pos) / max(1, sum(b for _, b in pos))
    tnr = 1 - sum(a for a, _ in neg) / max(1, sum(b for _, b in neg))
    r["balanced_accuracy"] = round((tpr + tnr) / 2, 3)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip", type=Path)
    ap.add_argument("--out", default="label_check_spike.json")
    args = ap.parse_args()
    seen: dict[str, set[int]] = {}
    if args.skip:
        for row in json.loads(args.skip.read_text(encoding="utf-8")):
            seen.setdefault(row["feature"], set()).update(i["context"] for i in row["items"])
    prof = json.loads((RESULTS / "feature_profiles.json").read_text())
    tc = load_registry().transcoder_set(prof["transcoder_set_id"])
    store = DictionaryStore.for_set(tc.id, tc.revision)
    toks = [t[1:] for t in pq.read_table(store.dir / "contexts.parquet", columns=["context", "tokens"])
            .sort_by("context").column("tokens").to_pylist()][: prof["contexts"]]
    feats = []
    for key, firings in prof["firings"].items():
        layer, feature = map(int, key.split(":"))
        label = store.label(layer, feature)
        if label:
            items = pick(toks, firings, {e["context"] for e in label["examples_used"]} | seen.get(key, set()),
                         random.Random(args.seed))
            feats.append((key, label, items))

    def prompt(label, items):
        lines = [f"Description: {label['label']}. {label['explanation']}", "", "Texts:"]
        for i, it in enumerate(items, 1):
            text = render_example({"tokens": toks[it["context"]], "position": it["position"], "activation": 0})
            lines.append(f"{i}. {json.dumps(text.rsplit('  (activation', 1)[0], ensure_ascii=False)}")
        return "\n".join(lines)

    if args.dry_run:
        for key, label, items in feats:
            print(key, label["label"], {k: sum(i["kind"] == k for i in items) for k in
                                        ("strong", "medium", "random", "same_token")})
        print(prompt(feats[0][1], feats[0][2])[:3000])
        return

    client = make_client("claude-code")

    def judge(job):
        kind, key, label, items = job
        res = client.complete(system=SYSTEM, prompt=prompt(label, items), model=DEFAULT_MODEL, schema=SCHEMA)
        said = set((res["structured"] or {}).get("fires", []))
        return {"feature": key, "description_from": kind, "label": label["label"], "confidence": label["confidence"],
                "score": score(items, said), "said": sorted(said), "items": items, "model": res["model"],
                "usage": res["usage"]}

    # The control description comes from half the list away, so near-duplicate neighbours do not pair.
    n = len(feats)
    jobs = [("own", k, la, it) for k, la, it in feats]
    jobs += [("other feature", k, feats[(i + n // 2) % n][1], it) for i, (k, _, it) in enumerate(feats)]
    by_key = {k: la for k, la, _ in feats}
    jobs += [("similar feature", k, by_key[NEAR[k]], it) for k, _, it in feats if NEAR.get(k) in by_key]
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(judge, jobs))
    for r in rows:
        s = r["score"]
        print(f"L{r['feature']:<10} {r['description_from']:<15} acc {s['balanced_accuracy']:.2f}  strong {s['strong'][0]}/{s['strong'][1]} "
              f"medium {s['medium'][0]}/{s['medium'][1]}  wrongly: random {s['random'][0]}/5 same-token {s['same_token'][0]}/{s['same_token'][1]}"
              f"  [{r['confidence']}] {r['label']}")
    (RESULTS / args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
