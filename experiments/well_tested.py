"""How many of the 18 circuits of the last two sets of questions become "well tested" (ADR-016)? The number is reported whatever it is.

For every circuit, on its own prompt: is it needed (the app's test, run again), and is it enough: with every other active feature off, does it keep at least half
of what all features together give the answer, more than each of 10 random sets of the same size? Only a circuit that passes both goes on to its 5 other prompts,
where the same features are used at every word at which they are active.
Then 20 random sets of features go through the same steps: at most 1 may pass.
Last, for each prompt: how many of the highest rated features are needed until half is kept? That says how far a circuit of 20 is from being enough.

    python experiments/well_tested.py out.json    # the file of upgrade_check.py export; needs a GPU
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import time
from pathlib import Path

from aimd.check_model import Runner
from aimd.contracts import AloneParams, AttributeParams, FeatureIntervention, FeatureSite, GenerateParams, InterveneParams, LoadConfig
from aimd.registry import load_registry
from aimd.worker import advanced
from aimd.worker.runtime import TorchRuntime

OUT = Path(__file__).parent / "results" / "well_tested.json"
SIZES = (20, 50, 100, 200, 500, 1000, 2000, 4000)
FALL, HALF, OF = 0.05, 0.5, 5


def needed(go, prompt, ids, features, target) -> dict:
    """The app's circuit test: at least 5 points in both attention modes, more than 10 random sets, and a quarter of it left at half strength."""
    off = [FeatureIntervention(layer=x, position=y, feature=z, op="suppress") for x, y, z in features]
    r = go(InterveneParams(prompt=prompt, interventions=off, modes=["frozen", "free"], controls=10, control_match="loose", target_token_id=target, capture_changes=False), ids).result
    half = go(InterveneParams(prompt=prompt, interventions=[i.model_copy(update={"op": "scale", "scale": 0.5}) for i in off], modes=["free"], target_token_id=target,
                              capture_changes=False), ids).result.runs[0].delta_target_prob
    move = {x.mode: x.delta_target_prob for x in r.runs}
    others = [c.delta_target_prob for c in r.controls or []]
    ok = max(move.values()) <= -FALL and len(others) == 10 and all(abs(o) < abs(move["free"]) for o in others) and half <= 0.25 * move["free"]
    return {"passed": ok, "moved": move, "half": half, "random": others}


def enough(go, prompt, ids, features, target, controls=10) -> dict:
    sites = [FeatureSite(layer=x, position=y, feature=z) for x, y, z in features]
    r = go(AloneParams(prompt=prompt, features=sites, target_token_id=target, controls=controls), ids).result
    free = r.runs[0]
    beats = all(free.prob_alone > q for q in free.control_probs)
    return {"passed": free.share is not None and free.share >= HALF and len(free.control_probs) == controls and beats, "active": r.n_active,
            "runs": [x.model_dump() for x in r.runs]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    saved = [t for t in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if t["spec"]["template"] == "circuit"]
    out: dict = {"circuits": [], "random": [], "how_many": []}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        import torch

        rt = TorchRuntime(load_registry(), data_dir=tmp)
        rt.keep_readers = True
        go = Runner(rt, LoadConfig(model_id="qwen3-0.6b", transcoder_set_id="qwen3-0.6b-plt-lowl0", lazy_encoder=True, lazy_decoder=True))
        homes = []

        def judge(prompt, ids, features, target, others) -> dict:
            """Steps in order of cost; the first that fails ends it."""
            row: dict = {"needed": needed(go, prompt, ids, features, target), "enough": enough(go, prompt, ids, features, target)}
            row["both"] = row["needed"]["passed"] and row["enough"]["passed"]
            row["elsewhere"] = []
            for p in others if row["both"] else []:
                first = go(GenerateParams(prompt=p))
                at, top = first.repro.input_token_ids, first.result.next_token_top_k[0].token_id
                _, acts = rt._model.get_activations(torch.tensor(at, device=rt.device), sparse=True)
                kinds = {(a, c) for a, _, c in features}
                acts = acts.coalesce()
                there = [(v, tuple(s)) for s, v in zip(acts.indices().T.tolist(), acts.values().tolist()) if (s[0], s[2]) in kinds and s[1] > 0]
                there = [s for _, s in sorted(there, reverse=True)[:64]]
                ok = len(there) >= 1 and needed(go, p, at, there, top)["passed"] and enough(go, p, at, there, top)["passed"]
                row["elsewhere"].append({"prompt": p, "features": len(there), "passed": ok})
            row["well_tested"] = len(row["elsewhere"]) >= OF and sum(e["passed"] for e in row["elsewhere"]) >= 0.8 * len(row["elsewhere"])
            return row

        for t in saved:
            began = time.time()
            j = t["first"][0]
            features = [(i["layer"], i["position"], i["feature"]) for i in j["params"]["interventions"]]
            target = j["result"]["target_token"]["token_id"]
            row = {"set": t["set"], "prompt": t["prompt"], "answer": j["result"]["target_token"]["token"], **judge(t["prompt"], j["ids"], features, target, t["others"])}
            out["circuits"].append(row)
            homes.append((t["prompt"], j["ids"], len(features), target, t["others"]))
            f = row["enough"]["runs"][0]
            print(f"{row['answer']!r}: needed {row['needed']['passed']} ({row['needed']['moved']['free']:+.3f}), full {f['prob_full']:.3f} none {f['prob_empty']:.4f} "
                  f"alone {f['prob_alone']:.4f} share {f['share']}, best random {max(f['control_probs'], default=None)}, active {row['enough']['active']}, "
                  f"well tested {row['well_tested']}, {time.time() - began:.0f} s, peak {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

        rnd = random.Random(0)
        for k in range(20):
            prompt, ids, n, target, others = homes[k % len(homes)]
            _, acts = rt._model.get_activations(torch.tensor(ids, device=rt.device), sparse=True)
            pool = [tuple(s) for s in acts.coalesce().indices().T.tolist() if s[1] > 0]
            row = judge(prompt, ids, rnd.sample(pool, n), target, others)
            out["random"].append({"prompt": prompt, "needed": row["needed"]["passed"], "enough": row["enough"]["passed"], "well_tested": row["well_tested"]})
        print("random sets:", {k: sum(r[k] for r in out["random"]) for k in ("needed", "enough", "well_tested")}, flush=True)

        for prompt, ids, _, target, _ in homes:
            job = f"g{len(out['how_many'])}"
            go(AttributeParams(prompt=prompt, target_token_ids=[target]), ids, job)
            from aimd.worker.circuits import influence, traceable
            from aimd.worker.runtime import circuit_graph
            g = circuit_graph(rt._saved_graph(job, None, lambda *_: None)[0])
            score = (influence(g, g.output(target)) * traceable(g))[:g.nf]
            order = [tuple(int(x) for x in g.features[i]) for i in score.argsort()[::-1]]
            tokens = torch.tensor(ids, device=rt.device)
            with torch.no_grad():
                full = float(rt._model(tokens[None])[0, -1].float().softmax(-1)[target])
                d = advanced.Directions(rt._model)
                empty = float(advanced.alone_pass(rt._model, tokens, [], False, d)[target])
                shares = {n: advanced.share_kept(full, empty, float(advanced.alone_pass(rt._model, tokens, order[:n], False, d)[target])) for n in SIZES if n <= len(order)}
            out["how_many"].append({"prompt": prompt, "in_graph": len(order), "full": full, "empty": empty, "share_kept": shares})
            print(json.dumps(out["how_many"][-1], ensure_ascii=False), flush=True)
    out["summary"] = {"circuits": len(out["circuits"]), **{k: sum(bool(r[k]["passed"]) for r in out["circuits"]) for k in ("needed", "enough")},
                      "both": sum(r["both"] for r in out["circuits"]), "well_tested": sum(r["well_tested"] for r in out["circuits"]),
                      "random_well_tested": sum(r["well_tested"] for r in out["random"])}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out["summary"])


if __name__ == "__main__":
    main()
