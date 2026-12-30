"""The check every model must pass (ADR-014 decision 3). Needs a GPU; run it again whenever a library changes.

    python -m aimd.check_model gemma-3-270m-scope2-16k-small            # saves its result in config/model_checks.json
    python -m aimd.check_model <set> --only original --break-rope       # must fail for Gemma 3: the old mistake, put back on purpose

The limits were fixed in ADR-014 before any run:
  original  the same top next word as the Hugging Face model at 99% of positions or more, and an average KL of at most 0.001 (20 texts, float32)
  nothing   a change of nothing, and a repeated run, move no probability by more than 0.00001
  graph     switching off the 20 features with the strongest connection to the answer, everything else held fixed, moves it as the graph says: within 5% for 19
  random    of at least 100 random features on 10 prompts, at most 5% end as "supported" under the app's own rules
  memory    the measured use of every kind of job is not above the estimate

How "random" is drawn: on each prompt, from the 200 active features that change the model's state most (activation x length of the output direction), without
the 10 that the graph rates highest for the answer. Weak features would pass this check without showing anything.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import random
import sys
import tempfile
from pathlib import Path

from aimd import fitcheck
from aimd.contracts import (
    AttributeParams,
    Experiment,
    ExtractFeaturesParams,
    FeatureIntervention,
    FeatureSite,
    GenerateParams,
    InterveneParams,
    JobRequest,
    JobType,
    LoadConfig,
    PlanReason,
    SuggestParams,
)
from aimd.registry import CHECKS_FILE, DEFAULT_REGISTRY_PATH, check_status, load_registry

PROMPTS = (  # simple facts and habits that small models know; the answer is whatever the model says
    "The capital of France is", "The opposite of hot is", "Two plus two equals", "The sun rises in the", "Romeo and",
    "The language spoken in Brazil is", "Monday, Tuesday, Wednesday,", "The president of the United States lives in the White",
    "Once upon a", "Water is made of hydrogen and", "The color of the sky is", "She opened the door and walked into the",
    "The largest planet in the solar system is", "One, two, three, four,", "The Eiffel Tower is in the city of", "A dog is a kind of",
)
SAME_TOP, MEAN_KL, STILL, CLOSE, NEAR, LUCK = 0.99, 1e-3, 1e-5, 0.05, 19, 0.05
N_TEXTS, TEXT_LEN, N_PROMPTS, PER_PROMPT, POOL, LOWEST = 20, 128, 10, 12, 200, 0.10


def breaks_rope(model) -> None:
    """What circuit-tracer did before 0.5.6: one position table for all layers, although Gemma 3's two kinds of attention differ."""
    last = model.blocks[-1].attn
    for block in model.blocks:
        block.attn.rotary_sin, block.attn.rotary_cos = last.rotary_sin, last.rotary_cos


def original(rt, load: LoadConfig, spec, contexts, broken: bool = False) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(spec.hf_repo, revision=spec.revision, dtype=torch.float32, attn_implementation="eager").to(rt.device).eval()
    with torch.no_grad():
        want = [hf(c[None]).logits[0].float().log_softmax(-1).cpu() for c in contexts]
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    model = rt._ensure_loaded(load, JobType.generate, lambda *_: None)
    if broken:
        breaks_rope(model)
    same, kls = [], []
    with torch.no_grad():
        for c, a in zip(contexts, want):
            b = model(c[None])[0].float().log_softmax(-1).cpu()
            same += (a.argmax(-1) == b.argmax(-1)).tolist()
            kls += (a.exp() * (a - b)).sum(-1).tolist()
    share, kl = sum(same) / len(same), sum(kls) / len(kls)
    return {"passed": share >= SAME_TOP and kl <= MEAN_KL, "same_top": round(share, 5), "mean_kl": kl, "max_kl": max(kls), "positions": len(same)}


class Runner:
    """Runs the app's own jobs on this machine, without the API."""

    def __init__(self, rt, load: LoadConfig):
        self.rt, self.load, self.n = rt, load, 0
        self.graph_scores: dict[str, float] = {}  # replacement score of each named graph

    def __call__(self, params, ids=None, job_id: str | None = None):
        self.n += 1
        done = self.rt.run(job_id or f"check{self.n}", JobRequest(experiment_id="check", load=self.load, params=params, input_token_ids=ids), lambda *_: None)
        if job_id and (score := (getattr(done.result, "pruning", None) or {}).get("replacement_score")) is not None:
            self.graph_scores[job_id] = score
        return done


def prompt_data(run: Runner, prompts=PROMPTS, most: int = N_PROMPTS) -> list[dict]:
    """The first 10 prompts whose most likely next word is not a mere guess, each with its graph and what the app would suggest."""
    out = []
    for i, prompt in enumerate(prompts):
        first = run(GenerateParams(prompt=prompt))
        ids, top = first.repro.input_token_ids, first.result.next_token_top_k[0]
        if top.prob < LOWEST:
            continue
        run(AttributeParams(prompt=prompt, target_token_ids=[top.token_id]), ids, f"graph{i}")
        strs = first.result.input_tokens
        found = run(SuggestParams(prompt=prompt, graph_job_id=f"graph{i}", input_tokens=strs), ids).result
        out.append({"prompt": prompt, "ids": ids, "top": top, "graph": f"graph{i}", "found": found})
        if len(out) == most:
            break
    return out


def nothing(run: Runner, data: list[dict]) -> dict:
    """Sets features to the value they already have, and runs the same prompt twice."""
    import torch

    worst = {"no_change": 0.0, "repeat": 0.0}
    for d in data:
        c = d["found"].candidates[:3]
        ivs = [FeatureIntervention(layer=x.layer, position=x.position, feature=x.feature, op="scale", scale=1.0) for x in c]
        r = run(InterveneParams(prompt=d["prompt"], interventions=ivs, modes=["frozen", "free"], capture_changes=False), d["ids"]).result
        for m in r.runs:
            before = {t.token_id: t.prob for t in m.baseline_top_k}
            worst["no_change"] = max(worst["no_change"], *(abs(t.prob - before.get(t.token_id, t.prob)) for t in m.modified_top_k), abs(m.delta_target_prob))
        tokens = torch.tensor(d["ids"], device=run.rt.device)
        with torch.no_grad():
            a, b = (torch.softmax(run.rt._model(tokens[None])[0, -1].float(), -1) for _ in range(2))
        worst["repeat"] = max(worst["repeat"], float((a - b).abs().max()))
    return {"passed": max(worst.values()) <= STILL, **worst}


def graph(run: Runner, data: list[dict]) -> dict:
    """The graph's connection from a feature to the answer, against the real change when only that feature is switched off."""
    import torch
    from circuit_tracer.graph import Graph

    model, rows = run.rt._model, []
    n = model.cfg.n_layers
    for d in data:
        g = Graph.from_pt(str(run.rt.data_dir / "graphs" / f"{d['graph']}.pt"))
        k = len(g.selected_features)
        direct = g.adjacency_matrix[-1, :k].float()
        sites = g.active_features[g.selected_features]
        tokens = torch.tensor(d["ids"], device=run.rt.device)
        with torch.no_grad(), model.zero_softcap():
            def answer(ivs):  # the logit against the average logit, which is what the graph explains
                out, _ = model.feature_intervention(tokens, ivs, constrained_layers=range(n), freeze_attention=True, return_activations=False,
                                                    apply_activation_function=False)
                last = out.reshape(-1, out.shape[-1])[-1].double()
                return float(last[d["top"].token_id] - last.mean())

            i0 = int(direct.abs().argmax())
            site = lambda i: tuple(int(x) for x in sites[i])  # noqa: E731
            act = lambda i: float(g.activation_values[g.selected_features[i]])  # noqa: E731
            base = answer([(*site(i0), act(i0))])
            for i in direct.abs().topk(min(2, k)).indices.tolist():
                rows.append({"prompt": d["prompt"], "feature": site(i), "graph": -float(direct[i]), "measured": answer([(*site(i), 0.0)]) - base})
    ok = sum(abs(r["measured"] - r["graph"]) <= CLOSE * abs(r["graph"]) for r in rows)
    off = sorted(abs(r["measured"] / r["graph"] - 1) for r in rows if r["graph"])
    return {"passed": ok >= NEAR and len(rows) >= 20, "within_5_percent": ok, "of": len(rows), "worst_difference": off[-1] if off else None, "rows": rows}


class Judge:
    """The app's own test "is this feature needed?" on one prompt, judged by the app's own rules."""

    def __init__(self, run: Runner, d: dict):
        from aimd.api import plans

        self.run, self.d, self.plans = run, d, plans
        exp = Experiment(id="check", prompt=d["prompt"], load=run.load, input_token_ids=d["ids"], created_at=dt.datetime.now(dt.timezone.utc))
        self.build = plans.Builder(exp, "check", d["found"], lambda *_: plans.FeatureFacts())

    def __call__(self, site: tuple[int, int, int]) -> dict:
        from aimd.api import verdicts

        f = FeatureSite(layer=site[0], position=site[1], feature=site[2])
        spec = self.build.needed(self.d["found"].candidates[0], f, self.plans.CONTROLS, PlanReason(share=0, text="random"))
        fast = lambda t: self.run(t.params.model_copy(update={"capture_changes": False}), self.d["ids"]).result.model_dump(mode="json")  # noqa: E731
        result = fast(spec.tests[0])
        half = fast(spec.confirm[0]) if verdicts.wants_confirmation(spec, [result]) else None
        v = verdicts.assess(spec, [result], half)
        return {"prompt": self.d["prompt"], "feature": site, "verdict": v["id"], "different": v["compared"]["at_word"],
                "moved": self.plans.free_run(result)["delta_target_prob"]}


def random_features(run: Runner, data: list[dict], seed: int = 0) -> dict:
    """The app's own test "is this feature needed?" on random features, judged by the app's own rules."""
    import numpy as np
    from circuit_tracer.graph import Graph

    from aimd.api import plans
    from aimd.worker.runtime import lengths_path

    rnd, tests = random.Random(seed), []
    for d in data:
        path = run.rt.data_dir / "graphs" / f"{d['graph']}.pt"
        g = Graph.from_pt(str(path))
        strength = g.activation_values.float().numpy() * np.load(lengths_path(path))
        top10 = {(c.layer, c.position, c.feature) for c in sorted(d["found"].candidates, key=lambda c: c.rank)[:10]}
        pool = [s for i in np.argsort(-strength).tolist() if (s := tuple(int(x) for x in g.active_features[i])) not in top10][:POOL]
        judge = Judge(run, d)
        tests += [judge(site) for site in rnd.sample(pool, min(PER_PROMPT, len(pool)))]
    n = sum(t["verdict"] == "supported" for t in tests)
    fell = sum(t["moved"] <= -plans.MIN_CHANGE for t in tests)
    return {"passed": len(tests) >= 100 and n / len(tests) <= LUCK, "supported": n, "of": len(tests), "fell_5_points": fell, "prompts": len(data),
            "enough_comparisons": sum(t["different"] >= plans.FEW for t in tests), "tests": tests}


def memory(run: Runner, d: dict) -> dict:
    """The peak of each kind of job on a prompt of ordinary length. Nothing else may use the GPU: it would be counted too."""
    import torch

    gb, rows = 1024**3, {}
    run.rt.keep_readers = False  # the app does not do this
    run.rt.unload()  # the first job loads the model again, so its peak counts too
    left = torch.cuda.memory_allocated()  # of the other checks, not of the app
    c = d["found"].candidates[0]
    iv = [FeatureIntervention(layer=c.layer, position=c.position, feature=c.feature, op="suppress")]
    jobs = {JobType.generate: GenerateParams(prompt=d["prompt"]), JobType.extract_features: ExtractFeaturesParams(prompt=d["prompt"]),
            JobType.attribute: AttributeParams(prompt=d["prompt"]), JobType.intervene: InterveneParams(prompt=d["prompt"], interventions=iv, modes=["frozen", "free"], controls=10)}
    for kind, params in jobs.items():
        torch.cuda.empty_cache()
        run(params, d["ids"])
        free, total = torch.cuda.mem_get_info()
        outside = (total - free - torch.cuda.memory_reserved()) / gb  # the driver's own share; on a shared GPU also other programs
        need = fitcheck.estimate(run.rt.registry, run.load, kind).total_gb
        rows[kind.value] = {"measured_gb": round((torch.cuda.max_memory_allocated() - left) / gb + min(outside, 0.6), 3), "estimate_gb": need}
    return {"passed": all(r["measured_gb"] <= r["estimate_gb"] for r in rows.values()), "jobs": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcoder_set")
    ap.add_argument("--only", choices=("original", "nothing", "graph", "random", "memory"), action="append")
    ap.add_argument("--break-rope", action="store_true", help="put circuit-tracer's old Gemma 3 mistake back; the check must fail. Not saved")
    ap.add_argument("--full-weights", action="store_true", help="keep all feature weights on the GPU: faster on a large one")
    ap.add_argument("--fast-reading", action="store_true", help="keep only the weights that read features on the GPU, as they are stored: much faster than neither, same numbers")
    ap.add_argument("--out", type=Path, default=DEFAULT_REGISTRY_PATH.parent / CHECKS_FILE)
    ap.add_argument("--details", type=Path, help="also save every single test here")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    import torch

    from aimd.dictionary.build_examples import CORPUS_REPO, CORPUS_REVISION, load_corpus_texts, make_contexts
    from aimd.worker.runtime import TorchRuntime, load_pinned_tokenizer

    reg = load_registry()
    spec, tc = reg.resolve(reg.transcoder_set(args.transcoder_set).model_id, args.transcoder_set)
    load = LoadConfig(model_id=spec.id, transcoder_set_id=tc.id, lazy_encoder=not args.full_weights, lazy_decoder=not args.full_weights)
    wanted = args.only or ["original", "nothing", "graph", "random", "memory"]
    checks: dict[str, dict] = {}

    def say(name: str, r: dict) -> None:
        checks[name] = r
        print(f"{'passed' if r['passed'] else 'FAILED'}  {name}: " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("passed", "rows", "tests")), flush=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        rt.keep_readers = args.fast_reading
        if "original" in wanted:
            tok = load_pinned_tokenizer(spec)
            prefix = tok.bos_token_id if tok.bos_token_id is not None else tok.pad_token_id
            ctx = torch.tensor(make_contexts(load_corpus_texts(), tok, prefix, N_TEXTS, TEXT_LEN), device=rt.device)
            say("original", original(rt, load, spec, ctx, args.break_rope))
        if args.break_rope:
            return 0 if not checks["original"]["passed"] else 1
        run = Runner(rt, load)
        data = prompt_data(run) if set(wanted) - {"original"} else []
        if data:
            print(f"prompts: {[(d['prompt'], d['top'].token, round(d['top'].prob, 2)) for d in data]}")
        for name, fn in (("nothing", nothing), ("graph", graph), ("random", random_features)):
            if name in wanted:
                say(name, fn(run, data))
        if "memory" in wanted:
            say("memory", memory(run, data[0]))
        versions, device = rt.software().model_dump(), rt.device_name()

    if args.details:
        args.details.write_text(json.dumps(checks, indent=1, ensure_ascii=False), encoding="utf-8")
    saved = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    rec = {"date": dt.date.today().isoformat(), "model_revision": spec.revision, "transcoder_revision": tc.revision, "device": device, "dtype": load.dtype.value,
           "corpus": f"{CORPUS_REPO}@{CORPUS_REVISION}", "versions": versions,
           "checks": {k: {a: b for a, b in v.items() if a not in ("rows", "tests")} for k, v in checks.items()}}
    old = saved.get(tc.id)
    same = ("model_revision", "transcoder_revision", "device", "dtype", "corpus", "versions")
    if args.only and old and all(old[k] == rec[k] for k in same):  # one check again, on the same setup
        rec["checks"] = old["checks"] | rec["checks"]
    if not args.only or old and set(rec["checks"]) == set(old["checks"]):
        saved[tc.id] = rec
        args.out.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{spec.display_name} with {tc.id}: {check_status(rec).value}")
    return 0 if all(c["passed"] for c in checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
