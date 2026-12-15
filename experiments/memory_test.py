"""DG 1.1 hardware test: can this GPU run model + transcoders + attribution + an intervention?

Measures load time, peak GPU memory at each stage, attribution time and graph size,
then runs one real feature intervention (zero the strongest feature) and compares logits.

Usage:
    python experiments/memory_test.py --model Qwen/Qwen3-0.6B --transcoders mwhanna/qwen3-0.6b-transcoders-lowl0
    python experiments/memory_test.py --model google/gemma-2-2b --transcoders gemma --dtype float16 --offload cpu
"""

import argparse
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
GB = 1024**3


def gpu_state(label: str) -> dict:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    state = {
        "stage": label,
        "allocated_gb": round(torch.cuda.memory_allocated() / GB, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / GB, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / GB, 3),
        "device_free_gb": round(free / GB, 3),
        "device_total_gb": round(total / GB, 3),
    }
    print(f"[{label}] alloc={state['allocated_gb']}GB peak={state['peak_allocated_gb']}GB "
          f"free={state['device_free_gb']}/{state['device_total_gb']}GB")
    return state


def top_tokens(model, logits: torch.Tensor, k: int = 5) -> list[dict]:
    probs = torch.softmax(logits[0, -1].float(), dim=-1)
    p, idx = probs.topk(k)
    return [{"token": model.tokenizer.decode([int(i)]), "id": int(i), "prob": round(float(q), 4)}
            for q, i in zip(p, idx)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--transcoders", required=True)
    ap.add_argument("--dtype", default="float32", choices=DTYPES)
    ap.add_argument("--offload", default=None, choices=["cpu", "disk"])
    ap.add_argument("--lazy-encoder", action="store_true",
                    help="Read transcoder encoder weights from disk on access instead of holding them in memory")
    ap.add_argument("--eager-decoder", action="store_true",
                    help="Hold decoder weights in memory (circuit-tracer default is lazy)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-feature-nodes", type=int, default=4096)
    ap.add_argument("--prompt", default="Fact: the capital of the state containing Dallas is")
    ap.add_argument("--out-dir", default="experiments/results")
    args = ap.parse_args()

    from circuit_tracer import ReplacementModel, attribute
    import circuit_tracer
    import transformers
    import transformer_lens

    result: dict = {
        "test": "DG-1.1 memory test",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": vars(args),
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "transformer_lens": getattr(transformer_lens, "__version__", "unknown"),
            "circuit_tracer": getattr(circuit_tracer, "__version__", "unknown"),
            "python": platform.python_version(),
            "os": platform.platform(),
        },
        "memory": [],
        "status": "started",
    }
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    result["memory"].append(gpu_state("start"))

    try:
        t0 = time.perf_counter()
        model = ReplacementModel.from_pretrained(
            args.model, args.transcoders, backend="transformerlens", dtype=DTYPES[args.dtype],
            lazy_encoder=args.lazy_encoder, lazy_decoder=not args.eager_decoder,
        )
        result["load_seconds"] = round(time.perf_counter() - t0, 1)
        result["memory"].append(gpu_state("after_load"))

        with torch.no_grad():
            logits = model(args.prompt)
        result["baseline_top_tokens"] = top_tokens(model, logits)
        result["memory"].append(gpu_state("after_forward"))
        print("baseline:", result["baseline_top_tokens"])

        t0 = time.perf_counter()
        graph = attribute(
            args.prompt, model,
            batch_size=args.batch_size,
            max_feature_nodes=args.max_feature_nodes,
            offload=args.offload,
            verbose=True,
        )
        result["attribution_seconds"] = round(time.perf_counter() - t0, 1)
        result["memory"].append(gpu_state("after_attribution"))
        result["graph"] = {
            "n_tokens": int(graph.n_pos),
            "n_active_features": int(graph.active_features.shape[0]),
            "n_selected_features": int(graph.selected_features.shape[0]),
            "adjacency_shape": list(graph.adjacency_matrix.shape),
            "n_logit_targets": len(graph.logit_targets),
        }
        print("graph:", result["graph"])

        # One real intervention: zero the strongest selected feature, compare output.
        acts = graph.activation_values.float()
        top = int(acts.abs().argmax())
        layer, pos, feat = (int(x) for x in graph.active_features[graph.selected_features[top]])
        t0 = time.perf_counter()
        with torch.no_grad():
            new_logits, _ = model.feature_intervention(args.prompt, [(layer, pos, feat, 0.0)])
        result["intervention"] = {
            "target": {"layer": layer, "position": pos, "feature": feat,
                       "original_activation": round(float(acts[top]), 4), "set_to": 0.0},
            "seconds": round(time.perf_counter() - t0, 1),
            "modified_top_tokens": top_tokens(model, new_logits if new_logits.dim() == 3 else new_logits.unsqueeze(0)),
        }
        result["memory"].append(gpu_state("after_intervention"))
        print("intervention:", result["intervention"])
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError as e:
        result["status"] = "out_of_memory"
        result["error"] = str(e).splitlines()[0]
        result["memory"].append(gpu_state("at_oom"))
        print("OUT OF MEMORY:", result["error"])
    except Exception as e:  # record any other failure rather than losing the run
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        print(result["traceback"])

    result["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / GB, 3)
    # On Windows the NVIDIA driver can silently spill GPU allocations into system RAM
    # ("sysmem fallback"). A peak above dedicated VRAM means the run was not truly on-GPU.
    dedicated_gb = torch.cuda.get_device_properties(0).total_memory / GB
    result["dedicated_vram_gb"] = round(dedicated_gb, 3)
    result["spilled_to_system_ram"] = result["peak_gpu_gb"] > dedicated_gb
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lazy = "lazyenc" if args.lazy_encoder else "eagerenc"
    name = f"{args.model.replace('/', '_')}_{args.dtype}_{lazy}_{args.offload or 'nooffload'}.json"
    (out / name).write_text(json.dumps(result, indent=2))
    print(f"\nstatus={result['status']} peak_gpu={result['peak_gpu_gb']}GB -> {out / name}")


if __name__ == "__main__":
    main()
