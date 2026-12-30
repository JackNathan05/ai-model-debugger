"""How good is a set of features? The same measurement for every set (ADR-015 decision 2). Needs a GPU.

    python -m aimd.dictionary.quality gemma-3-270m-scope2-16k-small      # saves its result in config/feature_quality.json

On the texts of the feature dictionary (4,000 pieces of 64 words of NeelNanda/pile-10k), layer by layer:
  miss       share of the MLP's output that the features do not rebuild (0 = perfect, 1 = no better than always giving the average)
  kl         how much the next-word chances change when the features stand in for that one MLP
  active     features on per word
  never      share of features that never fire; broad: share that fires on more than 1% of words
  steady     of the features that fired 20 times or more, the share that fires about equally often (within a factor of 2) in both halves of the texts
  similar    features with a neighbour in the same layer that reads and writes nearly the same direction (cosine above 0.7)
Then for the whole set: the change when all MLPs are replaced at once, and the replacement score of graphs on 10 fixed prompts.

What it does not show: whether a feature means one thing. A larger model is harder to copy, so sets for different models cannot be ranked by these numbers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from aimd.registry import DEFAULT_REGISTRY_PATH, QUALITY_FILE, load_registry

N_CONTEXTS, CTX_LEN, KL_CONTEXTS, ALL_CONTEXTS = 4000, 64, 128, 64
KL_BATCH = 8  # chances over the whole vocabulary take a lot of memory
BROAD, OFTEN, WITHIN, ALIKE = 0.01, 20, 2.0, 0.7


def alike(enc_a: torch.Tensor, dec_a: torch.Tensor, enc_b: torch.Tensor, dec_b: torch.Tensor, same_set: bool = False, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """For every feature of A, its best match in B and how alike they are: the smaller of the two cosines, for reading and for writing."""
    enc_a, dec_a, enc_b, dec_b = (F.normalize(x.float(), dim=1) for x in (enc_a, dec_a, enc_b, dec_b))
    best, who = [], []
    for i in range(0, len(enc_a), chunk):
        sim = torch.minimum(enc_a[i:i + chunk] @ enc_b.T, dec_a[i:i + chunk] @ dec_b.T)
        if same_set:
            rows = torch.arange(len(sim), device=sim.device)
            sim[rows, rows + i] = -1
        v, j = sim.max(1)
        best.append(v)
        who.append(j)
    return torch.cat(best), torch.cat(who)


def _kl(base: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    a, b = base.float().log_softmax(-1), new.float().log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1)


@torch.inference_mode()
def measure_layer(model, layer: int, contexts: torch.Tensor, batch: int) -> dict:
    tc = model.transcoders[layer]
    enc, dec = tc.W_enc.to(model.cfg.device), tc.W_dec.to(model.cfg.device)
    width, zero = enc.shape[0], model.zero_positions
    halves = torch.zeros(2, width, dtype=torch.long, device=enc.device)
    missed = total = 0.0
    mean, seen, n_active, kl = torch.zeros(enc.shape[1], dtype=torch.double, device=enc.device), 0, 0, []
    square = 0.0
    got: dict[str, torch.Tensor] = {}
    replaced = True

    def read(x, hook):  # noqa: ARG001
        got["x"] = x

    def write(y, hook):  # noqa: ARG001
        nonlocal missed, seen, n_active, square, mean
        x = got["x"]
        acts = tc.activation_function(F.linear(x.to(enc.dtype), enc, tc.b_enc))
        acts[:, zero] = 0
        new = acts @ dec + tc.b_dec
        if tc.W_skip is not None:
            new = new + x @ tc.W_skip.T
        a, b = y[:, zero.stop:].double(), new[:, zero.stop:].double()
        missed += float((a - b).square().sum())
        square += float(a.square().sum())
        mean += a.sum((0, 1))
        seen += a.shape[0] * a.shape[1]
        on = acts[:, zero.stop:] > 0
        n_active += int(on.sum())
        halves[got["half"]] += on.sum((0, 1))
        if replaced:
            out = y.clone()
            out[:, zero.stop:] = new[:, zero.stop:].to(y.dtype)
            return out

    hooks = [(f"blocks.{layer}.{model.feature_input_hook}", read), (f"blocks.{layer}.{model.feature_output_hook}", write)]
    starts = [(i, KL_BATCH) for i in range(0, KL_CONTEXTS, KL_BATCH)] + [(i, batch) for i in range(KL_CONTEXTS, len(contexts), batch)]
    for i, n in starts:
        toks = contexts[i:i + n].to(enc.device)
        got["half"] = int(i >= len(contexts) // 2)
        replaced = i < KL_CONTEXTS
        if replaced:
            kl.append(_kl(model(toks), model.run_with_hooks(toks, fwd_hooks=hooks))[:, zero.stop:].reshape(-1))
        else:
            model.run_with_hooks(toks, fwd_hooks=hooks, stop_at_layer=layer + 1)
    total = square - float((mean / seen).square().sum()) * seen
    fired = halves.sum(0)
    often = fired >= OFTEN
    lo, hi = halves.min(0).values[often].double(), halves.max(0).values[often].double()
    live = (fired > 0).nonzero().squeeze(1)
    best, _ = alike(enc[live], dec[live], enc[live], dec[live], same_set=True) if len(live) > 1 else (torch.zeros(1), None)
    return {"layer": layer, "miss": missed / total, "kl": float(torch.cat(kl).mean()), "active": n_active / seen, "never": 1 - len(live) / width,
            "broad": float((fired > BROAD * seen).double().mean()), "steady": float((hi <= WITHIN * lo).double().mean()) if int(often.sum()) else None,
            "similar": float((best > ALIKE).double().sum() / width), "words": seen}


@torch.inference_mode()
def all_replaced(model, contexts: torch.Tensor) -> float:
    """The change of the next-word chances when the features stand in for every MLP at once."""
    got, zero = {}, model.zero_positions

    def read(x, hook):
        got[hook.layer()] = x

    def write(y, hook):
        layer = hook.layer()
        tc, x = model.transcoders[layer], got.pop(layer)
        acts = tc.encode(x)
        acts[:, zero] = 0
        out = y.clone()
        out[:, zero.stop:] = tc.decode(acts, x)[:, zero.stop:].to(y.dtype)
        return out

    hooks = [(f"blocks.{i}.{n}", fn) for i in range(model.cfg.n_layers) for n, fn in ((model.feature_input_hook, read), (model.feature_output_hook, write))]
    kl = []
    for toks in contexts[:ALL_CONTEXTS].split(KL_BATCH):
        toks = toks.to(model.cfg.device)
        kl.append(_kl(model(toks), model.run_with_hooks(toks, fwd_hooks=hooks))[:, zero.stop:].reshape(-1))
    return float(torch.cat(kl).mean())


def summary(layers: list[dict]) -> dict:
    """Averages over the layers. The share of dead features is that of the whole set."""
    keys = ("miss", "kl", "active", "never", "broad", "steady", "similar")
    return {k: sum(v) / len(v) if (v := [x[k] for x in layers if x[k] is not None]) else None for k in keys}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcoder_set")
    ap.add_argument("--layers", help="only these, such as 0,5; then nothing is said about the whole set")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--full-weights", action="store_true", help="keep all feature weights on the GPU")
    ap.add_argument("--out", type=Path, default=DEFAULT_REGISTRY_PATH.parent / QUALITY_FILE)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    from aimd.check_model import Runner, prompt_data
    from aimd.contracts import JobType, LoadConfig
    from aimd.dictionary.build_examples import CORPUS_REPO, CORPUS_REVISION, load_corpus_texts, make_contexts
    from aimd.worker.runtime import TorchRuntime

    reg = load_registry()
    tc = reg.transcoder_set(args.transcoder_set)
    load = LoadConfig(model_id=tc.model_id, transcoder_set_id=tc.id, lazy_encoder=not args.full_weights, lazy_decoder=not args.full_weights)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        model = rt._ensure_loaded(load, JobType.generate, lambda *_: None)
        contexts = torch.from_numpy(make_contexts(load_corpus_texts(), model.tokenizer, int(model.ensure_tokenized("x")[0]), N_CONTEXTS, CTX_LEN))
        part = args.out.with_suffix(f".{tc.id}.part")  # finished layers, in case a later step fails
        same = {"revision": tc.revision, "kl_contexts": KL_CONTEXTS}
        old = json.loads(part.read_text(encoding="utf-8")) if part.is_file() else {}
        layers = old["layers"] if old and {k: old[k] for k in same} == same else []
        for layer in range(model.cfg.n_layers) if args.layers is None else [int(x) for x in args.layers.split(",")]:
            if any(x["layer"] == layer for x in layers):
                continue
            layers.append(measure_layer(model, layer, contexts, args.batch))
            part.write_text(json.dumps(same | {"layers": layers}), encoding="utf-8")
            print(", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in layers[-1].items()), flush=True)
        rec = {"date": dt.date.today().isoformat(), "model_revision": reg.model(tc.model_id).revision, "transcoder_revision": tc.revision,
               "corpus": f"{CORPUS_REPO}@{CORPUS_REVISION}", "contexts": len(contexts), "context_length": CTX_LEN, "average": summary(layers), "layers": layers}
        if args.layers is None:
            rec["all_replaced_kl"] = all_replaced(model, contexts)
            run = Runner(rt, load)
            scores = [run.graph_scores[d["graph"]] for d in prompt_data(run)]
            rec["replacement_score"] = sum(scores) / len(scores)
            rec["replacement_prompts"] = len(scores)
        saved = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
        saved[tc.id] = rec
        args.out.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        part.unlink()
        print({k: v for k, v in rec.items() if k != "layers"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
