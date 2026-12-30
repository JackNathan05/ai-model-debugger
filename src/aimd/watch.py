"""Has a new version of a model changed inside? (ADR-018). Runs once, when you start it; needs a GPU for real models.

    python -m aimd.watch list.json qwen3-0.6b-plt-lowl0 --new Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd
    python -m aimd.watch list.json qwen3-0.6b-plt-lowl0 --new D:/my-finetune          # a folder on this computer

list.json: {"name": "...", "prompts": [{"prompt": "...", "expected": " Paris"}, ...], "features": [[layer, feature], ...]}   ("expected" and "features" may be left out)

The reference is the model of the registry that the features were made for. Both versions read the same prompts, so each prompt is compared with itself.
A feature gives an alarm if its change is too regular to be chance (signed-rank test, corrected for the number of features: about 5% of the alarms are expected
to be false) and is at least 10% of its usual strength. With fewer than 20 prompts there are differences, but no alarms. If the features fit the new version
clearly worse, all changes are "uncertain".

Only safetensors files are read, and code that comes with a model is never run. Everything stays on this computer, prompts included.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import sys
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path

ENOUGH, FALSE_SHARE, LARGE, WORSE = 20, 0.05, 0.10, 1.2  # fixed in ADR-018
KEEP, TOP = 200, 10  # strongest features and next words saved per prompt
SHOWN = 500  # saved changes without an alarm
SAME_TOP, SAME_TOP_HALF, MEAN_KL = 0.99, 0.95, 1e-3  # check 1 of ADR-014; the KL limit only holds for float32


# -- the rules, without a model ----------------------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _tail(ranks: tuple[int, ...]) -> tuple[float, ...]:
    """P(sum of a random half of these ranks <= s), for every s."""
    ways = [1.0]
    for r in ranks:
        new = [0.0] * (len(ways) + r)
        for s, w in enumerate(ways):
            new[s] += w / 2
            new[s + r] += w / 2
        ways = new
    out, total = [], 0.0
    for w in ways:
        total += w
        out.append(total)
    return tuple(out)


def signed_rank(diffs: list[float]) -> float:
    """Chance of a change at least this regular if up and down were equally likely (Wilcoxon, two-sided, exact up to 50 differences)."""
    d = sorted((x for x in diffs if x), key=abs)
    n = len(d)
    if n == 0:
        return 1.0
    ranks, i = [], 0  # doubled, so that shared places stay whole numbers
    while i < n:
        j = i
        while j < n and abs(d[j]) == abs(d[i]):
            j += 1
        ranks += [i + j + 1] * (j - i)
        i = j
    up = sum(r for r, x in zip(ranks, d) if x > 0)
    low = min(up, sum(ranks) - up)
    if n <= 50:
        return min(1.0, 2 * _tail(tuple(ranks))[low])
    z = (low + 1 - sum(ranks) / 2) / math.sqrt(sum(r * r for r in ranks) / 4)
    return min(1.0, math.erfc(-min(z, 0.0) / math.sqrt(2)))


def passes(ps: list[float], share: float = FALSE_SHARE) -> list[bool]:
    """Benjamini-Hochberg: of all that pass, about ``share`` are expected to be false."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    last = max((k for k, i in enumerate(order, 1) if ps[i] <= share * k / len(ps)), default=0)
    out = [False] * len(ps)
    for i in order[:last]:
        out[i] = True
    return out


def compare(old: dict, new: dict, chosen: list = ()) -> dict:
    """Two snapshots of the same prompts, from ``snapshot``. Returns what is saved about the changes."""
    n = len(old["prompts"])
    pairs = list(zip(old["prompts"], new["prompts"]))
    answers = []
    for i, (a, b) in enumerate(pairs):
        want = a.get("expected")
        words = lambda r: {t["token_id"]: t["prob"] for t in r["top"]}  # noqa: E731
        answers.append({"i": i, "changed": a["top"][0]["token_id"] != b["top"][0]["token_id"], "before": a["top"][0], "after": b["top"][0],
                        "wrong_before": want is not None and a["top"][0]["token"].strip() != want.strip(), "wrong_after": want is not None and b["top"][0]["token"].strip() != want.strip(),
                        "moved": words(b).get(a["top"][0]["token_id"], 0.0) - a["top"][0]["prob"]})
    layers = [{"layer": x["layer"], "miss_before": x["miss"], "miss_after": y["miss"], "active_before": x["active"], "active_after": y["active"]} for x, y in zip(old["layers"], new["layers"])]
    miss = [sum(x["missed"] for x in s["layers"]) / max(sum(x["total"] for x in s["layers"]), 1e-12) for s in (old, new)]
    worse = miss[1] > WORSE * miss[0]
    keys = sorted({tuple(k) for s in (old, new) for r in s["prompts"] for k in r["strongest"]} | {tuple(k) for k in chosen})
    rows = []
    for k in keys:
        a, b = ([r["all"].get(k, 0.0) for r in s["prompts"]] for s in (old, new))
        on = [i for i in range(n) if a[i] or b[i]]
        if not on:
            continue
        d = [b[i] - a[i] for i in range(n)]
        usual = sum(a[i] for i in on) / len(on)
        rows.append({"layer": k[0], "feature": k[1], "before": usual, "after": sum(b[i] for i in on) / len(on), "prompts": len(on), "p": signed_rank(d),
                     "size": abs(sum(d)) / len(on) / usual if usual else None, "chosen": k in {tuple(c) for c in chosen},
                     "wrong": sum(answers[i]["changed"] and bool(d[i]) for i in on)})  # both on the same prompt: no more than that
    ok = passes([r["p"] for r in rows]) if n >= ENOUGH and rows else [False] * len(rows)
    for r, good in zip(rows, ok):
        r["alarm"] = good and (r["size"] is None or r["size"] >= LARGE)
    # Alarms first; of those, the ones on prompts where the answer changed; then by how regular and how large the change is.
    rows.sort(key=lambda r: (not r["alarm"], not r["wrong"], r["p"], -(r["size"] if r["size"] is not None else math.inf)))
    alarms = [r for r in rows if r["alarm"]]
    return {"n": n, "enough": n >= ENOUGH, "fit": {"before": miss[0], "after": miss[1], "worse": worse}, "answers": answers, "layers": layers, "tested": len(rows),
            "alarms": alarms, "others": [r for r in rows if not r["alarm"]][:SHOWN], "uncertain": worse}


# -- with a model ------------------------------------------------------------------------------------------------------


def put_weights(model, hf_repo: str, hf) -> None:
    """The weights of ``hf`` into the loaded model of the same shape. Every weight must be found."""
    import torch
    from transformer_lens import loading_from_pretrained as loading

    state = loading.get_pretrained_state_dict(loading.get_official_model_name(hf_repo), model.cfg, hf)
    todo = {n: p for n, p in model.named_parameters() if not n.startswith("transcoders")}
    named = {n: n.replace(".old_mlp.", ".").replace("unembed.old_unembed.", "unembed.") for n in todo}
    if missing := [k for k in named.values() if k not in state]:
        raise ValueError(f"The new version has no weights for {missing[:4]}.")
    with torch.no_grad():
        for n, p in todo.items():
            w = state[named[n]]
            if w.shape != p.shape:
                raise ValueError(f"{named[n]} has shape {tuple(w.shape)}, expected {tuple(p.shape)}.")
            p.copy_(w)


def open_version(source: str, spec):
    """The new version's own implementation: from a folder, or a Hugging Face model with its exact version (name@40 characters)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if Path(source).is_dir():
        where, kw = source, {"local_files_only": True}
    else:
        where, _, rev = source.partition("@")
        if len(rev) != 40:
            raise ValueError("Give a folder, or a Hugging Face model with its exact version: name@ followed by the 40 characters of the commit.")
        kw = {"revision": rev}
    kw["trust_remote_code"] = False
    cfg = AutoConfig.from_pretrained(where, **kw)
    if (found := cfg.model_type.removesuffix("_text")) != spec.architecture:
        raise ValueError(f"This is a {found} model, the reference is a {spec.architecture} model. Only versions of the same model can be compared.")
    shape = (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size)
    if shape != (spec.n_layers, spec.d_model, spec.vocab_size):
        raise ValueError(f"The new version has another size (layers, width, vocabulary) {shape} than the reference {(spec.n_layers, spec.d_model, spec.vocab_size)}.")
    return AutoModelForCausalLM.from_pretrained(where, use_safetensors=True, dtype=torch.float32, attn_implementation="eager", **kw).eval(), (where, kw)


def same_words(tokenizer, where: str, kw: dict, prompts: list[str]) -> None:
    from transformers import AutoTokenizer

    try:
        other = AutoTokenizer.from_pretrained(where, **kw)
    except (OSError, ValueError):
        return  # a folder with weights only: the reference's word pieces are used
    if any(other.encode(p, add_special_tokens=False) != tokenizer.encode(p, add_special_tokens=False) for p in prompts):
        raise ValueError("The new version splits these prompts into other word pieces than the reference, so they cannot be compared piece by piece.")


def snapshot(model, prompts: list[dict]) -> dict:
    return snapshots(model, [prompts])[0]


def snapshots(model, lists: list[list[dict]]) -> list[dict]:
    """For each watch list, what is measured on each prompt: next words, every active feature's highest strength, and how well the features copy each layer."""
    import torch

    zero, n = model.zero_positions, model.cfg.n_layers
    ins: list[list] = [[] for _ in range(n)]  # per layer, one entry per prompt
    outs: list[list] = [[] for _ in range(n)]
    hooks = [(f"blocks.{i}.{name}", lambda v, hook, to=to[i]: to.append(v[0].clone())) for i in range(n) for name, to in ((model.feature_input_hook, ins), (model.feature_output_hook, outs))]
    rows = []
    with torch.inference_mode():
        for p in (p for x in lists for p in x):
            probs = torch.softmax(model.run_with_hooks(model.ensure_tokenized(p["prompt"])[None], fwd_hooks=hooks)[0, -1].float(), -1)
            top = probs.topk(TOP)
            rows.append({"prompt": p["prompt"], "expected": p.get("expected"), "all": {}, "ranked": [],
                         "top": [{"token_id": t, "token": model.tokenizer.decode([t]), "prob": q} for t, q in zip(top.indices.tolist(), top.values.tolist())]})
        of = [n for n, x in enumerate(lists) for _ in x]  # the list each prompt belongs to
        layers: list[list[dict]] = [[] for _ in lists]
        for i, tc in enumerate(model.transcoders):
            enc, dec = tc.W_enc, tc.W_dec  # read from disk once per layer
            norms = dec.norm(dim=-1).float()
            sums = [[0.0] * 4 for _ in lists]
            for r, x, y, n_list in zip(rows, ins[i], outs[i], of):
                acts = tc.activation_function(torch.nn.functional.linear(x.to(enc.dtype), enc, tc.b_enc))
                acts[zero] = 0
                new = acts @ dec + tc.b_dec
                if tc.W_skip is not None:
                    new = new + tc.compute_skip(x)
                a, b = y[zero.stop:].float(), new[zero.stop:].float()
                for j, v in enumerate((float((a - b).square().sum()), float(a.square().sum()), float((acts > 0).sum()), len(x) - zero.stop)):
                    sums[n_list][j] += v
                best = acts.max(0).values.float()
                on = best.nonzero().squeeze(1)
                keys, strength = [(i, f) for f in on.tolist()], best[on]
                r["all"] |= dict(zip(keys, strength.tolist()))
                r["ranked"] += zip((strength * norms[on]).tolist(), keys)
            for out, (missed, total, active, words) in zip(layers, sums):
                out.append({"layer": i, "missed": missed, "total": total, "miss": missed / max(total, 1e-12), "active": active / max(words, 1)})
    for r in rows:
        r["strongest"] = [k for _, k in sorted(r.pop("ranked"), reverse=True)[:KEEP]]
    return [{"prompts": [r for r, n_list in zip(rows, of) if n_list == j], "layers": layers[j]} for j in range(len(lists))]


def is_the_same_model(model, hf, prompts: list[str], half: bool) -> dict:
    """Check 1 of ADR-014 on the watch list itself: do the app and the version's own implementation give the same answers?"""
    import torch

    hf.to(model.cfg.device)
    same, kls = [], []
    with torch.inference_mode():
        for p in prompts:
            toks = model.ensure_tokenized(p)[None]
            a, b = hf(toks).logits[0].float().log_softmax(-1), model(toks)[0].float().log_softmax(-1)
            same += (a.argmax(-1) == b.argmax(-1)).tolist()
            kls += (a.exp() * (a - b)).sum(-1).tolist()
    share, kl = sum(same) / len(same), sum(kls) / len(kls)
    return {"passed": share >= (SAME_TOP_HALF if half else SAME_TOP) and (half or kl <= MEAN_KL), "same_top": round(share, 4), "mean_kl": kl}


def slim(snap: dict, keys: set) -> list[dict]:
    """What is kept of a snapshot: the strongest features of each prompt, and those that the report names."""
    return [{"prompt": r["prompt"], "expected": r["expected"], "top": r["top"],
             "features": [[*k, round(r["all"][k], 4)] for k in sorted(set(r["strongest"]) | keys) if k in r["all"]]} for r in snap["prompts"]]


class Watcher:
    """Keeps the reference and its answers, so that several versions can be compared after one load."""

    def __init__(self, rt, load, spec, watch: dict):
        from aimd.contracts import JobType

        self.rt, self.spec, self.watch, self.half = rt, spec, watch, load.dtype.value != "float32"
        self.model = rt._ensure_loaded(load, JobType.generate, lambda *_: None)
        self.old = snapshot(self.model, watch["prompts"])

    def look(self, hf, check: bool = True) -> tuple[dict, dict, dict | None]:
        """(comparison, snapshot of the new version, check 1). ``hf``: the new version's own implementation."""
        import torch

        put_weights(self.model, self.spec.hf_repo, hf)
        same = is_the_same_model(self.model, hf, [p["prompt"] for p in self.watch["prompts"]], self.half) if check else None
        if same and not same["passed"]:
            raise ValueError(f"The app does not compute the new version correctly (same next word at {same['same_top']:.1%} of the places), so a comparison would mean nothing.")
        hf.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        new = snapshot(self.model, self.watch["prompts"])
        return compare(self.old, new, [tuple(k) for k in self.watch.get("features", [])]), new, same


def read_list(path: Path) -> dict:
    w = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(w, dict) or not w.get("prompts"):
        raise ValueError("The watch list needs prompts.")
    w["prompts"] = [{"prompt": p} if isinstance(p, str) else p for p in w["prompts"]]
    if len({p["prompt"] for p in w["prompts"]}) != len(w["prompts"]):
        raise ValueError("A prompt is on the watch list twice. That would count the same evidence twice.")
    return w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list", type=Path)
    ap.add_argument("set", help="feature set, as in config/models.yaml; its model is the reference")
    ap.add_argument("--new", required=True, help="folder, or Hugging Face model@exact version")
    ap.add_argument("--data", type=Path, default=Path("data"), help="the app's data folder; the result appears in the app under Versions")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    from aimd.contracts import LoadConfig
    from aimd.registry import load_registry
    from aimd.worker.runtime import TorchRuntime

    reg = load_registry()
    tc = reg.transcoder_set(args.set)
    spec = reg.model(tc.model_id)
    try:
        watch = read_list(args.list)
        hf, (where, kw) = open_version(args.new, spec)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            w = Watcher(TorchRuntime(reg, data_dir=tmp), LoadConfig(model_id=spec.id, transcoder_set_id=tc.id, lazy_encoder=True, lazy_decoder=True), spec, watch)
            same_words(w.model.tokenizer, where, kw, [p["prompt"] for p in watch["prompts"]])
            found, new, same = w.look(hf)
    except (ValueError, OSError) as e:
        print(f"Not compared: {e}", file=sys.stderr)
        return 1
    keys = {(r["layer"], r["feature"]) for r in found["alarms"] + found["others"]}
    out = {"id": str(uuid.uuid4()), "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "name": watch.get("name") or args.list.stem, "model_id": spec.id, "transcoder_set_id": tc.id,
           "reference": f"{spec.hf_repo}@{spec.revision}", "new": args.new, "check": same, **found, "saved": {"before": slim(w.old, keys), "after": slim(new, keys)}, "marks": {}}
    folder = args.data / "watch"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{out['id']}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    f = found["fit"]
    print(f"{found['n']} prompts, {sum(a['changed'] for a in found['answers'])} with another answer. The features miss {f['before']:.3f} before, {f['after']:.3f} after.")
    if f["worse"]:
        print("The features fit the new version clearly worse. All changes are uncertain.")
    print(f"{len(found['alarms'])} of {found['tested']} features changed clearly." if found["enough"] else f"Fewer than {ENOUGH} prompts: differences are shown, without alarms.")
    for r in found["alarms"][:TOP]:
        print(f"  layer {r['layer']} feature {r['feature']}: {r['before']:.3g} -> {r['after']:.3g} on {r['prompts']} prompts")
    print(f"Saved. In the app: Versions, {out['name']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
