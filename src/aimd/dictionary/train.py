"""Train our own features for a small model, to compare with a published set (ADR-015). Needs a GPU and `eai-sparsify`.

    python -m aimd.dictionary.train --like gemma-3-270m-scope2-16k-small --layers 9 --seeds 0,1 --minutes 15 --out data/feature_sets/try1

The method is that of sparsify (https://github.com/EleutherAI/sparsify, MIT): a transcoder that may use only few features, plus a second loss that wakes up
features that stopped firing. One thing is different: k is an average over all words of a step (BatchTopK, https://arxiv.org/abs/2412.06410), not a number per word. It reads and writes at the same places as the set named in --like, so
the two can be compared. One pass of the model gives the examples for every layer and every random start.

  - Texts: the test part of monology/pile-uncopyrighted. The quality numbers use other texts (NeelNanda/pile-10k, from the training part).
  - Can be stopped (Ctrl+C, or a file named STOP in the folder) and continued with the same command.
  - Afterwards this becomes a lowest value per layer, chosen so that the average number of active features stays k. circuit-tracer and the app can then
    switch single features without the others changing. (Training with exactly k per word did not survive this step: on some words far too many features passed
    the lowest value, and the error rose from 0.18 to 0.47.)
  - Every start (seed) is a complete set in its own folder; nothing is overwritten and nothing is uploaded.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata as md
import io
import json
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from aimd.registry import DEFAULT_REGISTRY_PATH, QUALITY_FILE, load_registry

TEXT_REPO, TEXT_REVISION, TEXT_FILE = "monology/pile-uncopyrighted", "3be90335b66f24456a5d6659d9c8d208c0357119", "test.jsonl.zst"
CTX_LEN, BATCH = 128, 64
AUX, ASLEEP = 1 / 32, 2_000_000  # weight of the loss that wakes features up; words without firing before it applies
WARM_UP = 500
SAMPLE_BATCHES = 40  # to choose the lowest value a feature must reach
FILES = ("W_enc", "W_dec", "b_enc", "b_dec")


def prepare_texts(tokenizer, prefix: int, words: int, path: Path) -> np.ndarray:
    """`words` words in pieces of CTX_LEN, every document cut into pieces of its own, in a fixed shuffled order."""
    if path.is_file():
        return np.load(path, mmap_mode="r")
    import zstandard
    from huggingface_hub import hf_hub_download

    rows, need = [], words // (CTX_LEN - 1) + 1
    with open(hf_hub_download(TEXT_REPO, TEXT_FILE, repo_type="dataset", revision=TEXT_REVISION), "rb") as raw:
        lines, batch = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8"), []
        for line in lines:
            batch.append(json.loads(line)["text"][:20_000])
            if len(batch) == 1000:
                for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]:
                    rows += [[prefix, *ids[i:i + CTX_LEN - 1]] for i in range(0, len(ids) - CTX_LEN + 2, CTX_LEN - 1)]
                batch = []
                if len(rows) >= need:
                    break
    out = np.asarray(rows[:need], dtype=np.uint32)
    np.random.default_rng(0).shuffle(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


class Examples:
    """What each layer's MLP reads and writes, for every word of a piece of text but the first."""

    def __init__(self, model, layers: list[int], tokens: np.ndarray):
        self.model, self.layers, self.tokens = model, layers, tokens
        self.names = {f"blocks.{i}.{h}": (i, side) for i in layers for side, h in enumerate((model.feature_input_hook, model.feature_output_hook))}

    def __len__(self) -> int:
        return len(self.tokens) // BATCH

    @torch.no_grad()
    def __call__(self, step: int) -> dict[int, list[torch.Tensor]]:
        got: dict[int, list] = {i: [None, None] for i in self.layers}

        def keep(x, hook):
            i, side = self.names[hook.name]
            got[i][side] = x[:, 1:].reshape(-1, x.shape[-1])

        toks = torch.from_numpy(self.tokens[step * BATCH:(step + 1) * BATCH].astype(np.int64)).to(self.model.cfg.device)
        self.model.run_with_hooks(toks, fwd_hooks=[(n, keep) for n in self.names], stop_at_layer=max(self.layers) + 1)
        return got


def learning_rate(done: float, step: int) -> float:
    """Share of the full rate: a short warm-up, then the last fifth down to zero. `done` is the finished share of the run."""
    return min(1.0, (step + 1) / WARM_UP, max(0.0, (1 - done) / 0.2))


def convert(coder, scale: tuple[float, float], lowest: float) -> dict[str, torch.Tensor]:
    """The trained transcoder in circuit-tracer's format, for values that are not scaled."""
    x, y = scale
    return {"W_enc": coder.encoder.weight.data / x, "b_enc": coder.encoder.bias.data, "W_dec": coder.W_dec.data * y, "b_dec": coder.b_dec.data * y,
            "activation_function.threshold": torch.full_like(coder.encoder.bias.data, lowest)}


def sparse(row: torch.Tensor, col: torch.Tensor, value: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """A matrix that is almost empty. The rows must be in ascending order."""
    start = torch.zeros(shape[0] + 1, dtype=torch.long, device=row.device)
    start[1:] = torch.bincount(row, minlength=shape[0]).cumsum(0)
    # .contiguous() matters: on a GPU the product silently reads wrong columns from a slice such as at[:, 1]. A test on the processor does not show it.
    return torch.sparse_csr_tensor(start, col.contiguous(), value.contiguous(), shape, check_invariants=False)


class Rebuild(torch.autograd.Function):
    """What the used features write, one row per word. Same gradients as plain autograd, which keeps four copies of a weight row per used feature (16 GB)
    and is many times slower. `acts` are the values of (x @ w.T + b) at (row, col), each pair once and ascending in row."""

    @staticmethod
    def forward(ctx, x, w, b, dec, row, col, acts):
        ctx.save_for_backward(x, dec, row, col, acts)
        ctx.width = len(w)
        return sparse(row, col, acts, (len(x), len(w))) @ dec

    @staticmethod
    def backward(ctx, g):
        x, dec, row, col, acts = ctx.saved_tensors
        of_act = (g @ dec.T)[row, col]
        order = col.argsort()
        c, r, shape = col[order], row[order], (ctx.width, len(x))
        return None, sparse(c, r, of_act[order], shape) @ x, torch.zeros(ctx.width, device=g.device).index_add_(0, col, of_act), sparse(c, r, acts[order], shape) @ g, None, None, None


def strongest(pre: torch.Tensor, n: int, most: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, column) of the n highest values above zero, at most `most` of one word. Without that cap a few words with extreme values take so many
    features that the training blows up. Every 16th word gives a value that is safely too low; only what exceeds it is sorted."""
    part = pre[::16].flatten()
    low = part.topk(min(len(part), max(1, 3 * n * len(part) // (2 * pre.numel())))).values[-1]
    for least in (low, low.new_tensor(0.0)):
        on = pre > least
        many = (on.sum(1) > most).nonzero()[:, 0]
        if len(many):
            on[many] = torch.zeros_like(on[many]).scatter_(1, pre[many].topk(most, dim=1, sorted=False).indices, True) & on[many]
        at = on.nonzero()
        if len(at) >= n:
            break
    value = pre[at[:, 0], at[:, 1]]
    if len(value) > n:
        at = at[value >= value.kthvalue(len(value) - n + 1).values]
    return at[:, 0], at[:, 1]


def step_loss(coder, x: torch.Tensor, y: torch.Tensor, k: int, asleep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(share of y that is missed, loss that wakes features up, features that were used). On average k features per word may be used."""
    w, b = coder.encoder.weight, coder.encoder.bias
    with torch.no_grad():
        pre = torch.relu(x @ w.T + b)
        row, col = strongest(pre, len(x) * k, 8 * k)
        acts = pre[row, col]
    new = Rebuild.apply(x, w, b, coder.W_dec, row, col, acts) + coder.b_dec
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
        e = y - new
        total = (y - y.mean(0)).square().sum()
        aux = e.new_tensor(0.0)
        if (dead := int(asleep.sum())) > 0:
            # As in sparsify: the strongest sleeping features try to rebuild what the others missed.
            k_aux = y.shape[1] // 2
            most = min(k_aux, dead)
            where = asleep.nonzero().squeeze(1)
            best, i = torch.relu(x @ w[where].T + b[where]).topk(most, dim=1, sorted=False)
            back = torch.zeros(len(x), dead, device=x.device, dtype=best.dtype).scatter(1, i, best) @ coder.W_dec[where].to(best.dtype)
            aux = min(dead / k_aux, 1.0) * (back - e.detach()).square().sum() / total
        return e.square().sum() / total, aux, col


@torch.no_grad()
def lowest_value(coder, xs: list[torch.Tensor], k: int) -> float:
    """The value that on average k features per word exceed."""
    n = sum(len(x) for x in xs)
    top = torch.cat([(x @ coder.encoder.weight.T + coder.encoder.bias).topk(8 * k, dim=1).values.flatten() for x in xs])
    return max(float(top.kthvalue(len(top) - n * k).values), 0.0)


def fingerprint(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(folder.glob("layer_*.safetensors")):
        h.update(f.name.encode())
        with f.open("rb") as fh:
            while chunk := fh.read(2**24):
                h.update(chunk)
    return h.hexdigest()[:40]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", required=True, help="the published set to compare with; gives the model, the size and the places")
    ap.add_argument("--layers", help="such as 9 or 0,9,17 (default: all). A set of only some layers cannot make graphs")
    ap.add_argument("--seeds", default="0,1", help="random starts, all trained at once")
    ap.add_argument("--k", type=int, help="active features per word (default: per layer as many as the published set has, from its quality measurement)")
    ap.add_argument("--quality", type=Path, default=DEFAULT_REGISTRY_PATH.parent / QUALITY_FILE)
    ap.add_argument("--words", type=int, default=100_000_000)
    ap.add_argument("--minutes", type=float, help="plan the run for this time instead of for all the words")
    ap.add_argument("--texts", type=Path, help="where the prepared texts are kept (default: in the folder of --out)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    from safetensors.torch import save_file
    from sparsify import SparseCoder, SparseCoderConfig

    from aimd.contracts import JobType, LoadConfig
    from aimd.worker.runtime import TorchRuntime

    reg = load_registry()
    like = reg.transcoder_set(args.like)
    seeds = [int(s) for s in args.seeds.split(",")]
    layers = list(range(like.n_layers)) if args.layers is None else [int(x) for x in args.layers.split(",")]
    ks = {i: args.k for i in layers}
    if args.k is None:
        measured = json.loads(args.quality.read_text(encoding="utf-8"))[like.id]["layers"]
        ks = {r["layer"]: max(1, round(r["active"])) for r in measured if r["layer"] in layers}
    settings = {"like": like.id, "layers": layers, "seeds": seeds, "k": [ks[i] for i in layers], "width": like.width, "words": args.words, "minutes": args.minutes,
                "batch": BATCH, "context_length": CTX_LEN, "aux": AUX, "asleep": ASLEEP, "warm_up": WARM_UP, "k_is": "average"}
    args.out.mkdir(parents=True, exist_ok=True)
    plan = args.out / "settings.json"
    if plan.is_file() and json.loads(plan.read_text(encoding="utf-8")) != settings:
        print(f"{args.out} holds a training with other settings. Choose another folder.")
        return 2
    if any((args.out / f"seed{s}").is_dir() for s in seeds):
        print(f"{args.out} already holds a finished set.")
        return 2
    plan.write_text(json.dumps(settings, indent=1), encoding="utf-8")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        model = rt._ensure_loaded(LoadConfig(model_id=like.model_id, transcoder_set_id=like.id, lazy_encoder=True, lazy_decoder=True), JobType.generate, lambda *_: None)
        model.requires_grad_(False)
        tokens = prepare_texts(model.tokenizer, int(model.ensure_tokenized("x")[0]), args.words, args.texts or args.out / "texts.npy")
        examples, dev = Examples(model, layers, tokens), rt.device
        torch.set_float32_matmul_precision("high")

        # Both sides are scaled to an average square of 1, because the step size of the method assumes values of that size.
        scale = {i: tuple(float(v.square().mean().sqrt()) for v in xy) for i, xy in examples(0).items()}
        coders, keys = {}, [(i, s) for s in seeds for i in layers]
        for i, s in keys:
            torch.manual_seed(1000 * s + i)
            c = SparseCoder(like.d_model, SparseCoderConfig(transcode=True, num_latents=like.width, k=ks[i]), dev, dtype=torch.float32)
            x, y = (v / f for v, f in zip(examples(0)[i], scale[i]))
            c.encoder.bias.data = -x.mean(0) @ c.encoder.weight.data.T
            c.b_dec.data = y.mean(0)
            coders[i, s] = c
        full_rate = 2e-4 / (like.width / 2**14) ** 0.5
        opt = torch.optim.Adam([p for c in coders.values() for p in c.parameters()], lr=full_rate, fused=True)
        quiet = {key: torch.zeros(like.width, dtype=torch.long, device=dev) for key in keys}  # words since each feature fired
        step, spent, history = 0, 0.0, []
        state = args.out / "state.pt"
        if state.is_file():
            old = torch.load(state, map_location=dev, weights_only=True)
            for key in keys:
                coders[key].load_state_dict(old["coders"][str(key)])
                quiet[key] = old["quiet"][str(key)]
            opt.load_state_dict(old["opt"])
            step, spent, history = old["step"], old["spent"], old["history"]
            print(f"continues at step {step}")

        def save_state() -> None:
            part = state.with_suffix(".part")
            torch.save({"coders": {str(k): c.state_dict() for k, c in coders.items()}, "quiet": {str(k): q for k, q in quiet.items()},
                        "opt": opt.state_dict(), "step": step, "spent": spent, "history": history}, part)
            part.replace(state)

        stop = {"now": False}
        signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
        last = min(len(examples) - SAMPLE_BATCHES, args.words // (BATCH * (CTX_LEN - 1)) + 1)  # the rest is for choosing the lowest value
        began = saved_at = time.monotonic() - spent
        progress = lambda: min(1.0, max(step / last, spent / 60 / args.minutes if args.minutes else 0.0))  # noqa: E731
        done = progress()
        while done < 1:
            for g in opt.param_groups:
                g["lr"] = full_rate * learning_rate(done, step)
            miss = {}
            got = examples(step)
            for i, s in keys:
                x, y = (v / f for v, f in zip(got[i], scale[i]))
                asleep = quiet[i, s] > ASLEEP
                missed, aux, used = step_loss(coders[i, s], x, y, ks[i], asleep)
                (missed + AUX * aux).backward()
                quiet[i, s] += len(x)
                quiet[i, s][used.unique()] = 0
                miss[i, s] = missed.detach()
            opt.step()
            opt.zero_grad()
            step += 1
            spent = time.monotonic() - began
            done = progress()
            if step % 100 == 0 or done >= 1:
                row = {"step": step, "words": step * BATCH * (CTX_LEN - 1), "minutes": round(spent / 60, 2),
                       "miss": round(float(torch.stack(list(miss.values())).mean()), 4), "asleep": round(float(torch.stack([(q > ASLEEP).float().mean() for q in quiet.values()]).mean()), 4)}
                history.append(row)
                if not row["miss"] < 2:
                    raise ValueError(f"The training blew up: {row}")
                if step % 500 == 0 or step < 500 or done >= 1:
                    print(row, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if time.monotonic() - saved_at > 900:
                save_state()
                saved_at = time.monotonic()
            if stop["now"] or (args.out / "STOP").exists():
                save_state()
                print(f"stopped at step {step}. The same command continues.")
                return 3

        save_state()  # if writing the set fails, the training is not lost
        for i in layers:  # one layer at a time: all of them at once need more memory than the training
            one = Examples(model, [i], tokens)
            xs = [one(len(one) - 1 - j)[i][0] / scale[i][0] for j in range(SAMPLE_BATCHES)]
            for s in seeds:
                part = args.out / f"seed{s}.part"
                part.mkdir(exist_ok=True)
                save_file({k: v.contiguous().cpu() for k, v in convert(coders[i, s], scale[i], lowest_value(coders[i, s], xs, ks[i])).items()}, part / f"layer_{i}.safetensors")
            del xs
        for s in seeds:
            part = args.out / f"seed{s}.part"
            spec = reg.model(like.model_id)
            (part / "set.json").write_text(json.dumps({
                "model_id": spec.id, "model_revision": spec.revision, "like": like.id, "seed": s, "layers": layers, "n_layers": like.n_layers, "d_model": like.d_model, "width": like.width,
                "feature_input_hook": like.feature_input_hook, "feature_output_hook": like.feature_output_hook, "fingerprint": fingerprint(part), "settings": settings,
                "texts": f"{TEXT_REPO}@{TEXT_REVISION}/{TEXT_FILE}", "words_seen": step * BATCH * (CTX_LEN - 1), "minutes": round(spent / 60, 1), "history": history, "device": rt.device_name(),
                "versions": {p: md.version(p) for p in ("torch", "eai-sparsify", "circuit-tracer", "transformer-lens")}, "created": dt.datetime.now(dt.timezone.utc).isoformat()}, indent=1), encoding="utf-8")
            part.rename(args.out / f"seed{s}")
        state.unlink(missing_ok=True)
        print(f"saved in {args.out}: {', '.join(f'seed{s}' for s in seeds)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
