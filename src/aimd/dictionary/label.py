"""Describe transcoder features in plain language with Claude, from their top example contexts.

PRD Phase 1.2 "Inspect feature descriptions" and 10.6 ("identify the external LLM"): every
label records the model that actually wrote it, the prompt version, the date and exactly which
examples were sent. Labels are suggestions to check against the examples, not ground truth.

Credentials: the Anthropic SDK reads them from the environment (`ant auth login`, or
ANTHROPIC_API_KEY). Nothing here stores or prints them.

    python -m aimd.dictionary.label --features 24:16259,24:148858
    python -m aimd.dictionary.label --top-per-layer 5 --layers 20,24 --max-features 10
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from aimd.dictionary.store import DictionaryStore, top_features

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = "v1"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WINDOW_BEFORE = 24  # tokens of left context shown per example
WINDOW_AFTER = 4

SYSTEM = (
    "You label features of a sparse transcoder trained on a small language model "
    "(Qwen3 0.6B). You see the contexts where one feature activates most strongly. In each, "
    "the token the feature fires on is wrapped in [[double brackets]], followed by its "
    "activation. Describe what the feature detects, as specifically as the evidence allows. "
    "Consider both the marked token and what comes before it. If the examples have no "
    "common pattern, say so and give low confidence; do not invent one."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "description": "At most 8 words, e.g. 'decade digit in years'."},
        "explanation": {"type": "string", "description": "One or two sentences of evidence."},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["label", "explanation", "confidence"],
    "additionalProperties": False,
}


class LabelerUnavailable(RuntimeError):
    """No Anthropic SDK or no credentials."""


def render_example(ex: dict[str, Any]) -> str:
    toks, pos = ex["tokens"], ex["position"]
    lo, hi = max(0, pos - WINDOW_BEFORE), min(len(toks), pos + 1 + WINDOW_AFTER)
    left = "".join(toks[lo:pos])
    right = "".join(toks[pos + 1:hi])
    return f"{'…' if lo > 0 else ''}{left}[[{toks[pos]}]]{right}…  (activation {ex['activation']:.1f})"


def build_prompt(layer: int, feature: int, examples: list[dict[str, Any]]) -> str:
    lines = [f"Feature L{layer}:{feature}. Top {len(examples)} activating contexts:", ""]
    lines += [f"{i + 1}. {json.dumps(render_example(ex), ensure_ascii=False)}" for i, ex in enumerate(examples)]
    return "\n".join(lines)


NO_CREDENTIALS = ("No working Anthropic credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY "
                  "in the environment that starts the API, then try again.")


def make_client():
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover - dependency is in requirements
        raise LabelerUnavailable("the anthropic package is not installed") from e
    # Credentials are resolved on the first request, so a missing key surfaces in label_feature.
    return anthropic.Anthropic()


def label_feature(store: DictionaryStore, layer: int, feature: int, *, client=None,
                  model: str = DEFAULT_MODEL, n_examples: int = 10) -> dict[str, Any]:
    examples = store.examples(layer, feature, n_examples)
    if not examples:
        raise LookupError(f"L{layer}:{feature} has no examples in {store.dir}")
    client = client or make_client()
    prompt = build_prompt(layer, feature, examples)
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=2000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except TypeError as e:  # the SDK raises this when it finds no credentials at all
        if "authentication" not in str(e):
            raise
        raise LabelerUnavailable(NO_CREDENTIALS) from e
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        raise LabelerUnavailable(f"{NO_CREDENTIALS} ({e.message})") from e
    if response.stop_reason == "refusal":
        raise RuntimeError(f"L{layer}:{feature}: the model declined to label this feature")
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"L{layer}:{feature}: response was cut off")
    text = next(b.text for b in response.content if b.type == "text")
    out = json.loads(text)
    return store.append_label({
        "layer": layer,
        "feature": feature,
        "label": out["label"],
        "explanation": out["explanation"],
        "confidence": out["confidence"],
        "source": "llm",
        "model": response.model,  # the model that answered, which a fallback can change
        "prompt_version": PROMPT_VERSION,
        "examples_used": [{"context": e["context"], "position": e["position"],
                           "activation": round(e["activation"], 3)} for e in examples],
        "usage": {"input_tokens": response.usage.input_tokens,
                  "output_tokens": response.usage.output_tokens},
    })


def _parse_features(spec: str) -> list[tuple[int, int]]:
    out = []
    for item in spec.split(","):
        layer, feat = item.strip().lstrip("Ll").split(":")
        out.append((int(layer), int(feat)))
    return out


def main(argv: list[str] | None = None) -> None:
    from aimd.registry import load_registry

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--transcoder-set", default="qwen3-0.6b-plt-lowl0")
    ap.add_argument("--features", help="e.g. 24:16259,5:120")
    ap.add_argument("--top-per-layer", type=int, default=0, help="label the N strongest features per layer")
    ap.add_argument("--layers", help="layers for --top-per-layer (default: all built)")
    ap.add_argument("--max-features", type=int, default=50, help="safety cap on API calls")
    ap.add_argument("--relabel", action="store_true", help="label features that already have one")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    tc = load_registry().transcoder_set(args.transcoder_set)
    store = DictionaryStore.for_set(tc.id, tc.revision)
    if store is None:
        raise SystemExit(f"no dictionary built for {tc.id}; run python -m aimd.dictionary.build_examples")

    targets = _parse_features(args.features) if args.features else []
    if args.top_per_layer:
        layers = [int(x) for x in args.layers.split(",")] if args.layers else store.layers()
        targets += [(L, f) for L in layers for f in top_features(store, L, args.top_per_layer)]
    if not args.relabel:
        targets = [t for t in targets if store.label(*t) is None]
    if len(targets) > args.max_features:
        log.warning("%d features requested; labelling the first %d (--max-features)",
                    len(targets), args.max_features)
        targets = targets[: args.max_features]

    client = make_client()
    totals = {"input_tokens": 0, "output_tokens": 0}
    for layer, feat in targets:
        try:
            rec = label_feature(store, layer, feat, client=client, model=args.model)
        except Exception as e:  # keep going; one bad feature should not stop a batch
            log.error("L%d:%d failed: %s", layer, feat, e)
            continue
        for k in totals:
            totals[k] += rec["usage"][k]
        log.info("L%d:%d [%s] %s", layer, feat, rec["confidence"], rec["label"])
    log.info("done: %d features, %d input / %d output tokens", len(targets),
             totals["input_tokens"], totals["output_tokens"])


if __name__ == "__main__":
    main()
