"""The trial of ADR-017: what can be said about the same facts in three models? Needs a GPU.

    python experiments/compare_models.py work_folder     # continues where it stopped; the models are loaded one after another

1. Every model answers 28 prompts of four kinds. Kept are the prompts at least two models answer as expected, at most five of each kind.
2. Per model and prompt: a graph, its circuit, and how much each word matters.
3. The circuits' features are matched with every feature of the other models by when they fire.
4. Both features of a match are switched off on each prompt of the same kind that both models know. "Same role on these prompts" needs "supported" for both on
   at least 4 of 5.
"""

from __future__ import annotations

import json
import sys
import tempfile
from itertools import permutations
from pathlib import Path

import torch

from aimd.check_model import Judge, Runner, prompt_data
from aimd.contracts import CircuitParams, GenerateParams, LoadConfig, WordsParams
from aimd.dictionary import match
from aimd.dictionary.build_examples import load_corpus_texts
from aimd.registry import load_registry
from aimd.worker.runtime import TorchRuntime

SETS = ("qwen3-0.6b-plt-lowl0", "gemma-3-1b-scope2-16k-big", "llama-3.2-1b-plt")
KINDS = {
    "capital": [(f"The capital of {a} is", b) for a, b in (("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"), ("Russia", "Moscow"), ("Egypt", "Cairo"))],
    "language": [(f"The official language of {a} is", b) for a, b in (("Brazil", "Portuguese"), ("France", "French"), ("Germany", "German"), ("Italy", "Italian"), ("Japan", "Japanese"), ("Mexico", "Spanish"), ("Russia", "Russian"))],
    "opposite": [(f"The opposite of {a} is", b) for a, b in (("hot", "cold"), ("big", "small"), ("up", "down"), ("black", "white"), ("good", "bad"), ("left", "right"), ("day", "night"))],
    "next": [(f"{a}", b) for a, b in (("Monday, Tuesday, Wednesday,", "Thursday"), ("One, two, three, four,", "five"), ("January, February, March,", "April"), ("A, B, C, D,", "E"), ("first, second, third,", "fourth"), ("spring, summer, autumn,", "winter"), ("10, 20, 30, 40,", "50"))],
}
PER_KIND, NEEDED, WORDS = 5, 4, 250_000


def as_expected(token: str, answer: str) -> bool:
    """The model's next piece is the answer or its beginning."""
    t = token.strip()
    return bool(t) and answer.startswith(t)


def main(folder: Path) -> None:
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
        facts = {k: [p for p, _ in v if sum(s["answers"][t][p]["expected"] for t in SETS) >= 2][:PER_KIND] for k, v in KINDS.items()}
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

    def good(t, kind, x) -> tuple[int, int]:
        rows = [r for r in s["roles"][t] if r["kind"] == kind and tuple(r["feature"]) == x]
        return sum(r["verdict"] == "supported" for r in rows), len(rows)

    labels = []
    for kind, a, x, b, y in pairs:
        ga, gb = good(a, kind, x), good(b, kind, y)
        same = all(n >= PER_KIND and g / n >= NEEDED / PER_KIND for g, n in (ga, gb))
        labels.append({"kind": kind, "a": [a, *x], "b": [b, *y], "supported": [ga, gb], "label": "Same role on these prompts" if same else "Fires alike"})
    s["labels"] = labels
    save()
    print(json.dumps({"facts": facts, "labels": {k: sum(x["label"] == k for x in labels) for k in ("Same role on these prompts", "Fires alike")}}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
