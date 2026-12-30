"""Are features that write to several layers worth supporting? (ADR-016 decision 8.) The same 10 prompts on Gemma 2 2B, once with the app's per-layer feature set
and once with a published cross-layer one. Limit, fixed before the run: at least 10 points more replacement score on average, or they stay refused.

    python experiments/cross_layer.py out.json     # GPU with 22 GB or more; 33 GB of downloads

The replacement score is the share of what drives the answer in the graph that goes through features and not through errors. Both graphs use the same settings.
The cross-layer set has about as many features as the per-layer one (426 thousand). The library computes both; the app is not involved.
"""

from __future__ import annotations

import gc
import json
import sys
import time

import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.graph import compute_graph_scores
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

from aimd.registry import load_registry
from aimd.worker.runtime import load_pinned_tokenizer, pinned_model_kwargs, pinned_transcoder_ref

PER_LAYER, CROSS = "gemma-scope-plt-16k", "mntss/clt-gemma-2-2b-426k@b1e9ab376d07c90d780bf20b5fb1a0c89bd0f5e7"
PROMPTS = [
    "The capital of the state containing Dallas is", "The opposite of small is", "The Eiffel Tower is in the city of", "Monday, Tuesday, Wednesday,", "A baby dog is called a",
    "The chemical symbol for gold is", "36 + 59 = 9", "The official language of the country containing Munich is", "The novel 1984 was written by George", "He is a king and she is a",
]


def main() -> None:
    reg = load_registry()
    tc = reg.transcoder_set(PER_LAYER)
    spec, out = reg.model(tc.model_id), {}
    for name, ref in (("per_layer", pinned_transcoder_ref(tc)), ("cross_layer", CROSS)):
        coder, _ = load_transcoder_from_hub(ref, device=torch.device("cuda"), dtype=torch.float32, lazy_encoder=True, lazy_decoder=True)
        model = ReplacementModel.from_pretrained_and_transcoders(spec.hf_repo, coder, backend="transformerlens", device=torch.device("cuda"), dtype=torch.float32,
                                                                 tokenizer=load_pinned_tokenizer(spec), **pinned_model_kwargs(spec))
        out[name] = []
        for p in PROMPTS:
            t = time.time()
            g = attribute(p, model, max_n_logits=10, desired_logit_prob=0.95, batch_size=64, max_feature_nodes=4096, offload=None, verbose=False)
            g.to("cuda")
            replacement, complete = compute_graph_scores(g)
            out[name].append({"prompt": p, "replacement": round(float(replacement), 4), "completeness": round(float(complete), 4), "active": int(len(g.active_features)),
                              "answer": model.tokenizer.decode([int(getattr(g.logit_targets[0], "vocab_idx", g.logit_targets[0]))])})
            print(name, out[name][-1], round(time.time() - t), "s", flush=True)
            del g
            torch.cuda.empty_cache()
        del model, coder
        gc.collect()
        torch.cuda.empty_cache()
    mean = {k: sum(r["replacement"] for r in v) / len(v) for k, v in out.items()}
    out["mean"], out["worth_it"] = mean, mean["cross_layer"] - mean["per_layer"] >= 0.10
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(mean, "worth supporting:", out["worth_it"])


if __name__ == "__main__":
    main()
