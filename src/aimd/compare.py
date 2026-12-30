"""What can be said about the same prompts in several models? (ADR-017). Needs a GPU; the models are loaded one after another.

    python -m aimd.compare experiments/facts.json work_folder       # continues where it stopped; the result appears in the app under Models

The file: {"name": "...", "sets": [feature sets, one per model], "kinds": {"capital": [["The capital of France is", "Paris"], ...], ...}}

1. Every model answers every prompt. Kept are the prompts at least two models answer as expected, at most five of each kind.
2. Per model and prompt: a graph, its circuit, and how much each word matters.
3. The circuits' features are matched with every feature of the other models by when they fire.
4. Both features of a match are switched off on each prompt of the same kind that both models know. "Same role on these prompts" needs "supported" for both on
   at least 4 of 5. A feature without a match gets "No match found", which does not mean that the other model lacks it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import uuid
from itertools import permutations
from pathlib import Path

import torch

from aimd.check_model import Judge, Runner, prompt_data
from aimd.contracts import CircuitParams, GenerateParams, LoadConfig, WordsParams
from aimd.dictionary import match
from aimd.dictionary.build_examples import load_corpus_texts
from aimd.registry import load_registry
from aimd.worker.runtime import TorchRuntime

PER_KIND, NEEDED, WORDS = 5, 4, 250_000


def as_expected(token: str, answer: str) -> bool:
    """The model's next piece is the answer or its beginning."""
    t = token.strip()
    return bool(t) and answer.startswith(t)


def read_list(path: Path) -> dict:
    w = json.loads(path.read_text(encoding="utf-8"))
    if len(w.get("sets", [])) < 2 or not w.get("kinds"):
        raise ValueError("Name at least two feature sets, and at least one kind of prompt.")
    return w


def usable(answers: dict, kinds: dict) -> dict:
    """Models are compared on a prompt only if at least two of them give the expected answer."""
    return {k: [p for p, _ in v if sum(rows[p]["expected"] for rows in answers.values()) >= 2][:PER_KIND] for k, v in kinds.items()}


def label(a: list[str], b: list[str]) -> str:
    """``a`` and ``b``: the verdicts of switching off each feature of a matched pair, one per prompt."""
    same = all(len(v) >= PER_KIND and sum(x == "supported" for x in v) / len(v) >= NEEDED / PER_KIND for v in (a, b))
    return "Same role on these prompts" if same else "Fires alike"


def run(watch: dict, folder: Path) -> dict:
    SETS, KINDS = watch["sets"], watch["kinds"]
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "state.json"
    s: dict = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {"answers": {}, "models": {}, "matches": {}, "roles": {}}

    def save() -> None:
        state.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")

    reg = load_registry()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        rt.keep_readers = True
        runner = {t: Runner(rt, LoadConfig(model_id=reg.transcoder_set(t).model_id, transcoder_set_id=t, lazy_encoder=True, lazy_decoder=True)) for t in SETS}

        for t in SETS:
            if t not in s["answers"]:
                rows = {}
                for kind in KINDS.values():
                    for prompt, answer in kind:
                        top = runner[t](GenerateParams(prompt=prompt)).result.next_token_top_k
                        rows[prompt] = {"answer": top[0].token, "prob": top[0].prob, "expected": as_expected(top[0].token, answer), "top": [[x.token, round(x.prob, 4)] for x in top[:5]]}
                s["answers"][t] = rows
                save()
                print(t, "answers as expected:", sum(r["expected"] for r in rows.values()), "of", len(rows), flush=True)
        facts = usable(s["answers"], KINDS)
        s["facts"] = facts

        def of(t: str) -> list[str]:
            return [p for v in facts.values() for p in v if s["answers"][t][p]["expected"]]

        for t in SETS:
            if t in s["models"]:
                continue
            go, rows = runner[t], {}
            for d in prompt_data(go, of(t), 99):
                c = go(CircuitParams(prompt=d["prompt"], graph_job_id=d["graph"], target_token_id=d["top"].token_id), d["ids"]).result
                w = go(WordsParams(prompt=d["prompt"], graph_job_id=d["graph"], target_token_id=d["top"].token_id), d["ids"]).result
                rows[d["prompt"]] = {"prob": d["top"].prob, "score": go.graph_scores[d["graph"]], "features": [[f.layer, f.position, f.feature] for f in c.features],
                                     "carried": c.share_carried, "words": [[x.text, x.n_features, round(x.moved["free"] / d["top"].prob, 4)] for x in w.words]}
            s["models"][t] = rows
            save()
            print(t, "graphs:", len(rows), flush=True)

        texts = match.cut(load_corpus_texts(), WORDS)
        torch.set_float32_matmul_precision("high")
        for a, b in permutations(SETS, 2):
            key = f"{a} > {b}"
            if key not in s["matches"]:
                asked = sorted({(f[0], f[2]) for r in s["models"][a].values() for f in r["features"]})
                s["matches"][key] = match.run(rt, a, b, asked, texts)
                save()
                print({k: v for k, v in s["matches"][key].items() if k != "features"}, flush=True)

        # Only pairs in which both features are in a circuit of the same kind of prompt can have the same role there.
        pairs = []
        for a, b in permutations(SETS, 2):
            for r in s["matches"][f"{a} > {b}"]["features"]:
                x, y = tuple(r["feature"]), tuple(r["partner"])
                if r["matched"] and SETS.index(a) < SETS.index(b):
                    pairs += [(kind, a, x, b, y) for kind, prompts in facts.items()
                              if any([x[0], x[1]] == [f[0], f[2]] for p in prompts if p in s["models"][a] for f in s["models"][a][p]["features"])]
        s["pairs"] = [[k, a, list(x), b, list(y)] for k, a, x, b, y in pairs]
        for t in SETS:
            if t in s["roles"]:
                continue
            wanted = {(k, a, x) for k, a, x, _, _ in pairs} | {(k, b, y) for k, _, _, b, y in pairs}
            wanted = sorted((k, x) for k, m, x in wanted if m == t)
            go, out = runner[t], []
            for kind in sorted({k for k, _ in wanted}):
                for d in prompt_data(go, [p for p in facts[kind] if p in s["models"][t]], 99):
                    judge = Judge(go, d)
                    _, acts = rt._model.get_activations(torch.tensor(d["ids"], device=rt.device), sparse=True)
                    acts = acts.coalesce()
                    at = {}
                    for (la, pos, f), v in zip(acts.indices().T.tolist(), acts.values().tolist()):
                        if pos >= rt._model.zero_positions.stop and v > at.get((la, f), (0, 0))[0]:
                            at[la, f] = (v, pos)
                    for k, x in wanted:
                        if k == kind:
                            v = judge((x[0], at[x][1], x[1])) if x in at else {"prompt": d["prompt"], "verdict": "silent", "moved": 0.0}
                            out.append({"kind": kind, "feature": list(x)} | {q: v[q] for q in ("prompt", "verdict", "moved")})
            s["roles"][t] = out
            save()
            print(t, "tests:", len(out), "supported:", sum(r["verdict"] == "supported" for r in out), flush=True)

    def verdicts(t: str, kind: str, x: tuple) -> list[str]:
        return [r["verdict"] for r in s["roles"][t] if r["kind"] == kind and tuple(r["feature"]) == x]

    s["labels"] = [{"kind": kind, "a": [a, *x], "b": [b, *y], "supported": [[sum(v == "supported" for v in vs), len(vs)] for vs in (va, vb)], "label": label(va, vb)}
                   for kind, a, x, b, y in pairs for va, vb in [(verdicts(a, kind, x), verdicts(b, kind, y))]]
    save()
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"), help="the app's data folder")
    ap.add_argument("--ceiling", type=float, help="share matched between two feature sets of ONE model, shown beside every share")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        watch = read_list(args.list)
        s = run(watch, args.folder)
    except (ValueError, OSError) as e:
        print(f"Not compared: {e}", file=sys.stderr)
        return 1
    # Of a match, only the summary and the labels go into the app; every single feature stays in the work folder.
    out = {"id": str(uuid.uuid4()), "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "name": watch.get("name") or args.list.stem, "sets": watch["sets"], "facts": s["facts"], "answers": s["answers"],
           "models": s["models"], "matches": {k: {x: y for x, y in v.items() if x != "features"} for k, v in s["matches"].items()}, "labels": s["labels"], "ceiling": args.ceiling}
    to = args.data / "compare"
    to.mkdir(parents=True, exist_ok=True)
    (to / f"{out['id']}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    count = lambda k: sum(x["label"] == k for x in s["labels"])  # noqa: E731
    print(f"{sum(map(len, s['facts'].values()))} prompts compared. Pairs that fire alike in circuits of the same kind: {len(s['labels'])}, of which with the same role on these prompts: {count('Same role on these prompts')}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
