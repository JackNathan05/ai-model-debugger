"""DG 2.1 spike: how long does it take to collect every firing of chosen features on the corpus?

The feature dictionary keeps only each feature's 10 strongest contexts. Checking a description needs
weaker firings and non-firing contexts too. One pass of the model reads all layers' transcoder
inputs, and only the chosen features' encoder rows are applied, so many features cost one pass.

    python experiments/feature_profile_spike.py --features 18:33190,24:148858 --contexts 3000

Writes experiments/results/feature_profiles.json: every (context, position, activation) per feature.
Checks itself against the dictionary: the strongest activation and firing count must match.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

DEFAULT = "17:109547,20:60979,23:102211,24:148858,16:121007,18:33190,23:90418"


@torch.inference_mode()
def main() -> None:
    from circuit_tracer import ReplacementModel

    from aimd.dictionary.store import DictionaryStore
    from aimd.registry import load_registry
    from aimd.worker.runtime import load_pinned_tokenizer, pinned_model_kwargs, pinned_transcoder_ref

    ap = argparse.ArgumentParser()
    ap.add_argument("--transcoder-set", default="qwen3-0.6b-plt-lowl0")
    ap.add_argument("--features", default=DEFAULT)
    ap.add_argument("--contexts", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    want: dict[int, list[int]] = {}
    for item in args.features.split(","):
        layer, feat = map(int, item.split(":"))
        want.setdefault(layer, []).append(feat)

    reg = load_registry()
    tc = reg.transcoder_set(args.transcoder_set)
    ms = reg.model(tc.model_id)
    store = DictionaryStore.for_set(tc.id, tc.revision)
    t0 = time.perf_counter()
    model = ReplacementModel.from_pretrained(
        ms.hf_repo, pinned_transcoder_ref(tc), backend="transformerlens", device=torch.device("cuda"),
        dtype=torch.float32, lazy_encoder=True, lazy_decoder=True, tokenizer=load_pinned_tokenizer(ms),
        **pinned_model_kwargs(ms))
    model.eval()
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    rows = {}
    for layer, feats in want.items():
        t = model.transcoders[layer]
        if t.activation_function is not F.relu:
            raise SystemExit("spike handles ReLU transcoders only; JumpReLU needs per-feature thresholds")
        rows[layer] = (t.W_enc[feats].to("cuda"), t.b_enc[feats].to("cuda"))
    t_rows = time.perf_counter() - t0

    ids = pq.read_table(store.dir / "contexts.parquet", columns=["context", "token_ids"]).sort_by("context")
    ctx = torch.tensor(ids.column("token_ids").to_pylist()[: args.contexts])
    hits: dict[str, list] = {f"{la}:{f}": [] for la, fs in want.items() for f in fs}
    t0 = time.perf_counter()
    for start in range(0, len(ctx), args.batch):
        out = {}

        def hook_for(layer):
            w, b = rows[layer]

            def hook(x, hook):  # noqa: ARG001
                a = F.relu(F.linear(x, w, b))
                a[:, 0] = 0
                out[layer] = a
            return hook

        model.run_with_hooks(ctx[start:start + args.batch].cuda(),
                             fwd_hooks=[(f"blocks.{la}.{model.feature_input_hook}", hook_for(la)) for la in want],
                             stop_at_layer=max(want) + 1)
        for layer, a in out.items():
            for c, p, k in a.nonzero().tolist():
                hits[f"{layer}:{want[layer][k]}"].append([start + c, p - 1, round(a[c, p, k].item(), 3)])
    t_run = time.perf_counter() - t0

    print(f"load {t_load:.0f}s, encoder rows {t_rows:.1f}s, {len(ctx)} contexts {t_run:.0f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    for key, hs in hits.items():
        layer, feat = map(int, key.split(":"))
        s = store.stats(layer, feat)
        print(f"L{key}: {len(hs)} firings (dictionary {round(s['frequency'] * store.corpus_tokens())}), "
              f"max {max(h[2] for h in hs):.2f} (dictionary {s['max_activation']:.2f})")
    path = Path(__file__).parent / "results" / "feature_profiles.json"
    path.write_text(json.dumps({"transcoder_set_id": tc.id, "contexts": len(ctx),
                                "seconds": {"load": round(t_load, 1), "encoder_rows": round(t_rows, 1),
                                            "corpus_pass": round(t_run, 1)}, "firings": hits}))
    print("wrote", path)


if __name__ == "__main__":
    main()
