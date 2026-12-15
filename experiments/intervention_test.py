"""DG 1.4 evidence: do feature interventions change model output, and how does
circuit-tracer's freeze_attention setting affect that?

The first memory test zeroed the most *active* feature (at an early token) with attention
frozen and saw no change. Here features are chosen by their *direct attribution to the top
logit*, and each intervention is run with attention frozen and unfrozen.

Usage:
    python experiments/intervention_test.py --prompt "The capital of France is"
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

GB = 1024**3


def probs_last(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3:
        logits = logits[0]
    return torch.softmax(logits[-1].float(), dim=-1)


def summarize(model, base_p: torch.Tensor, new_p: torch.Tensor, target_id: int) -> dict:
    kl = float((base_p * (base_p.clamp_min(1e-12).log() - new_p.clamp_min(1e-12).log())).sum())
    top_p, top_i = new_p.topk(3)
    return {
        "target_prob_before": round(float(base_p[target_id]), 4),
        "target_prob_after": round(float(new_p[target_id]), 4),
        "target_prob_change": round(float(new_p[target_id] - base_p[target_id]), 4),
        "kl_divergence": round(kl, 5),
        "new_top3": [{"token": model.tokenizer.decode([int(i)]), "prob": round(float(p), 4)}
                     for p, i in zip(top_p, top_i)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--transcoders", default="mwhanna/qwen3-0.6b-transcoders-lowl0")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out-dir", default="experiments/results")
    args = ap.parse_args()

    from circuit_tracer import ReplacementModel, attribute

    torch.manual_seed(0)
    t0 = time.perf_counter()
    model = ReplacementModel.from_pretrained(
        args.model, args.transcoders, backend="transformerlens", dtype=torch.float32,
        lazy_encoder=True, lazy_decoder=True,
    )
    load_s = round(time.perf_counter() - t0, 1)

    # Tokenize ONCE and pass the same ids to every call. circuit-tracer's attribute() prepends a
    # special token, but feature_intervention(str) and model(str) tokenize differently, which
    # silently shifts graph positions by one relative to interventions.
    tokens = model.ensure_tokenized(args.prompt)
    with torch.no_grad():
        base_p = probs_last(model(tokens.unsqueeze(0)))
    target_id = int(base_p.argmax())
    target_tok = model.tokenizer.decode([target_id])
    print(f"tokens {tokens.tolist()} -> baseline top token {target_tok!r} p={float(base_p[target_id]):.4f}")

    graph = attribute(tokens, model, batch_size=64, max_feature_nodes=4096,
                      attribution_targets=torch.tensor([target_id]))
    assert graph.input_tokens.tolist() == tokens.tolist(), "graph tokens differ from intervention tokens"
    n_feat = int(graph.selected_features.shape[0])
    last_pos = int(graph.n_pos) - 1
    # Row for the single logit target is the last row; feature columns come first.
    direct = graph.adjacency_matrix[-1, :n_feat].float().cpu()
    acts = graph.activation_values.float().cpu()
    locs = graph.active_features[graph.selected_features].cpu()  # (n_feat, 3): layer, pos, feature

    def feats(order: torch.Tensor, k: int, only_last: bool = False) -> list[dict]:
        out = []
        for i in order.tolist():
            layer, pos, f = (int(x) for x in locs[i])
            if only_last and pos != last_pos:
                continue
            out.append({"col": i, "layer": layer, "position": pos, "feature": f,
                        "activation": round(float(acts[i]), 4),
                        "direct_attribution": round(float(direct[i]), 5)})
            if len(out) == k:
                break
        return out

    by_support = torch.argsort(direct, descending=True)  # features that push the target up
    top1 = feats(by_support, 1)
    topk = feats(by_support, args.top_k)
    topk_last = feats(by_support, args.top_k, only_last=True)

    cases = [
        ("zero top-1 supporting feature", top1, 0.0),
        (f"zero top-{args.top_k} supporting features", topk, 0.0),
        (f"zero top-{args.top_k} supporting features at last position", topk_last, 0.0),
        ("amplify top-1 supporting feature x3", top1, 3.0),
    ]

    results = []
    for name, fs, scale in cases:
        if not fs:
            continue
        ivs = [(f["layer"], f["position"], f["feature"], f["activation"] * scale) for f in fs]
        for freeze in (True, False):
            t0 = time.perf_counter()
            with torch.no_grad():
                new_logits, _ = model.feature_intervention(tokens, ivs, freeze_attention=freeze,
                                                           return_activations=False)
            s = summarize(model, base_p, probs_last(new_logits), target_id)
            row = {"case": name, "freeze_attention": freeze, "features": fs,
                   "seconds": round(time.perf_counter() - t0, 1), **s}
            results.append(row)
            print(f"{name:55} freeze={freeze!s:5} p {s['target_prob_before']} -> {s['target_prob_after']} "
                  f"KL={s['kl_divergence']} top={s['new_top3'][0]['token']!r}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"intervention_{args.model.replace('/', '_')}.json"
    path.write_text(json.dumps({
        "test": "DG-1.4 intervention evidence",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "transcoders": args.transcoders, "prompt": args.prompt,
        "input_token_ids": tokens.tolist(),
        "target_token": target_tok, "load_seconds": load_s,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / GB, 3),
        "results": results,
    }, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
