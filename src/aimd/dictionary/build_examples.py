"""Find each transcoder feature's strongest-activating contexts in a text corpus (needs a GPU).

    python -m aimd.dictionary.build_examples --transcoder-set qwen3-0.6b-plt-lowl0 \
        --contexts 4000 --ctx-len 64 --top-k 10

Method, per layer (outer loop, so only one encoder matrix is on the GPU at a time):
  1. run the model up to that layer and read the transcoder's input hook (the MLP input);
  2. encode with the layer's transcoder exactly as circuit-tracer does (F.linear + its
     activation function), zeroing position 0 (the prefix token) like circuit-tracer;
  3. keep a running top-k of activations per feature, plus max and firing count.
The corpus is a pinned slice of NeelNanda/pile-10k; the model, tokenizer and transcoders load at
their registry revisions, so the output is reproducible (manifest.json records everything).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from aimd.dictionary import DEFAULT_DICTIONARY_DIR, set_dir
from aimd.registry import load_registry

log = logging.getLogger("aimd.dictionary.build")

CORPUS_REPO = "NeelNanda/pile-10k"
CORPUS_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
CORPUS_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"


def load_corpus_texts() -> list[str]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REVISION)
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def make_contexts(texts: list[str], tokenizer, prefix_id: int, n_contexts: int, ctx_len: int) -> np.ndarray:
    """First ctx_len-1 tokens of each document long enough, after the model's prefix token."""
    out = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= ctx_len - 1:
            out.append([prefix_id] + ids[: ctx_len - 1])
            if len(out) == n_contexts:
                break
    if len(out) < n_contexts:
        log.warning("only %d documents have >= %d tokens", len(out), ctx_len - 1)
    return np.asarray(out, dtype=np.int64)


@torch.inference_mode()
def build_layer(model, layer: int, contexts: torch.Tensor, top_k: int, batch_contexts: int):
    """Top-k (activation, global token index) per feature, plus max and firing count."""
    tc = model.transcoders[layer]
    W_enc = tc.W_enc.to(model.cfg.device)  # [F, d]; lazy encoders load once here
    b_enc = tc.b_enc
    act_fn = tc.activation_function
    n_feat = W_enc.shape[0]
    hook = f"blocks.{layer}.{model.feature_input_hook}"
    dev = W_enc.device

    top_vals = torch.full((n_feat, top_k), float("-inf"), device=dev)
    top_idx = torch.full((n_feat, top_k), -1, dtype=torch.long, device=dev)
    count = torch.zeros(n_feat, dtype=torch.long, device=dev)
    n_ctx, ctx_len = contexts.shape

    for start in range(0, n_ctx, batch_contexts):
        toks = contexts[start : start + batch_contexts].to(dev)
        captured = {}

        def grab(x, hook):  # noqa: ARG001
            captured["x"] = x.detach()

        model.run_with_hooks(toks, fwd_hooks=[(hook, grab)], stop_at_layer=layer + 1)
        x = captured["x"]  # [B, T, d]
        acts = act_fn(F.linear(x.to(W_enc.dtype), W_enc, b_enc))  # [B, T, F]
        acts[:, 0] = 0  # prefix token, as circuit-tracer's zero_positions
        acts = acts.reshape(-1, n_feat)  # [N, F]
        count += (acts > 0).sum(0)
        k = min(top_k, acts.shape[0])
        v, i = acts.topk(k, dim=0)  # [k, F]
        i = i + start * ctx_len  # global token index
        all_v = torch.cat([top_vals, v.T], dim=1)
        all_i = torch.cat([top_idx, i.T], dim=1)
        best = all_v.topk(top_k, dim=1)
        top_vals, top_idx = best.values, all_i.gather(1, best.indices)
        del acts, v, i, all_v, all_i, x

    del W_enc
    return top_vals.cpu(), top_idx.cpu(), count.cpu()


def write_layer(out_dir: Path, layer: int, vals: torch.Tensor, idx: torch.Tensor, count: torch.Tensor,
                ctx_len: int, n_tokens: int) -> int:
    active = vals[:, 0] > 0
    feats = torch.nonzero(active).squeeze(1)
    v, ix = vals[feats], idx[feats]
    keep = v > 0
    rows_feat = feats.unsqueeze(1).expand_as(v)[keep]
    rank = torch.arange(v.shape[1]).unsqueeze(0).expand_as(v)[keep]
    gi = ix[keep]
    pq.write_table(
        pa.table({
            "feature": pa.array(rows_feat.numpy().astype(np.int32)),
            "rank": pa.array(rank.numpy().astype(np.int8)),
            "activation": pa.array(v[keep].numpy().astype(np.float32)),
            "context": pa.array((gi // ctx_len).numpy().astype(np.int32)),
            "position": pa.array((gi % ctx_len).numpy().astype(np.int16)),
        }),
        out_dir / f"layer_{layer}.parquet", compression="zstd",
    )
    pq.write_table(
        pa.table({
            "feature": pa.array(feats.numpy().astype(np.int32)),
            "max_activation": pa.array(vals[feats, 0].numpy().astype(np.float32)),
            "frequency": pa.array((count[feats].double() / n_tokens).numpy().astype(np.float32)),
        }),
        out_dir / f"stats_{layer}.parquet", compression="zstd",
    )
    return int(feats.numel())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--transcoder-set", default="qwen3-0.6b-plt-lowl0")
    ap.add_argument("--contexts", type=int, default=4000)
    ap.add_argument("--ctx-len", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--batch-contexts", type=int, default=4)
    ap.add_argument("--layers", type=str, default=None, help="e.g. 0,5,24 (default: all)")
    ap.add_argument("--out", type=Path, default=DEFAULT_DICTIONARY_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from circuit_tracer import ReplacementModel

    from aimd.worker.runtime import load_pinned_tokenizer, pinned_model_kwargs, pinned_transcoder_ref

    reg = load_registry()
    tc_spec = reg.transcoder_set(args.transcoder_set)
    model_spec = reg.model(tc_spec.model_id)
    out_dir = set_dir(args.out, tc_spec.id, tc_spec.revision)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tokenizer = load_pinned_tokenizer(model_spec)
    model = ReplacementModel.from_pretrained(
        model_spec.hf_repo, pinned_transcoder_ref(tc_spec), backend="transformerlens",
        device=torch.device("cuda"), dtype=torch.float32, lazy_encoder=True, lazy_decoder=True,
        tokenizer=tokenizer, **pinned_model_kwargs(model_spec),
    )
    model.eval()
    log.info("model loaded in %.0fs", time.perf_counter() - t0)

    prefix_id = int(model.ensure_tokenized("x")[0])
    contexts = make_contexts(load_corpus_texts(), tokenizer, prefix_id, args.contexts, args.ctx_len)
    n_ctx = contexts.shape[0]
    n_tokens = n_ctx * (args.ctx_len - 1)  # position 0 never fires
    pq.write_table(
        pa.table({
            "context": pa.array(np.arange(n_ctx, dtype=np.int32)),
            "token_ids": pa.array(contexts.tolist(), type=pa.list_(pa.int32())),
            "tokens": pa.array([[tokenizer.decode([t]) for t in row] for row in contexts.tolist()],
                               type=pa.list_(pa.string())),
        }),
        out_dir / "contexts.parquet", compression="zstd",
    )
    ctx_t = torch.from_numpy(contexts)

    layers = range(model.cfg.n_layers) if args.layers is None else [int(x) for x in args.layers.split(",")]
    per_layer = {}
    for layer in layers:
        t = time.perf_counter()
        vals, idx, count = build_layer(model, layer, ctx_t, args.top_k, args.batch_contexts)
        n = write_layer(out_dir, layer, vals, idx, count, args.ctx_len, n_tokens)
        per_layer[layer] = n
        torch.cuda.empty_cache()
        log.info("layer %d: %d features fired, %.0fs (peak %.2f GB)", layer, n, time.perf_counter() - t,
                 torch.cuda.max_memory_allocated() / 2**30)

    import importlib.metadata as md

    manifest = {
        "transcoder_set_id": tc_spec.id, "transcoder_revision": tc_spec.revision,
        "model_id": model_spec.id, "model_revision": model_spec.revision,
        "corpus": {"repo": CORPUS_REPO, "revision": CORPUS_REVISION, "file": CORPUS_FILE,
                   "n_contexts": n_ctx, "ctx_len": args.ctx_len, "prefix_token_id": prefix_id,
                   "selection": "first ctx_len-1 tokens of each document with at least that many tokens, in order"},
        "top_k": args.top_k, "dtype": "float32",
        "features_fired_per_layer": per_layer,
        "software": {p: md.version(p) for p in ("torch", "circuit-tracer", "transformer-lens", "transformers")},
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    # Merge with an earlier partial run (--layers) instead of overwriting its layer counts.
    mpath = out_dir / "manifest.json"
    if mpath.exists() and args.layers is not None:
        old = json.loads(mpath.read_text())
        manifest["features_fired_per_layer"] = {**old.get("features_fired_per_layer", {}),
                                                **{str(k): v for k, v in per_layer.items()}}
    mpath.write_text(json.dumps(manifest, indent=2, default=str))
    log.info("done in %.0fs -> %s", time.perf_counter() - t0, out_dir)


if __name__ == "__main__":
    main()
