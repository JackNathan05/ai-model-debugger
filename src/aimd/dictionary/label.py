"""Describe transcoder features in plain language with Claude, from their top example contexts.

PRD Phase 1.2 "Inspect feature descriptions" and 10.6 ("identify the external LLM"): every
label records the model that actually wrote it, the prompt version, the date and exactly which
examples were sent. Labels are suggestions to check against the examples, not ground truth.

Two ways to reach Claude (AIMD_LABELER picks one; the default "auto" uses the first that exists):
- "claude-code": the Claude Code CLI (`claude -p`), signed in with your Claude account. No API
  key; it uses your Claude plan's usage. Runs with no tools, no MCP servers and no settings.
- "api": the Anthropic SDK, with credentials from `ant auth login` or ANTHROPIC_API_KEY.
Nothing here stores or prints credentials.

    python -m aimd.dictionary.label --features 24:16259,24:148858
    python -m aimd.dictionary.label --top-per-layer 5 --layers 20,24 --max-features 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any

from aimd.dictionary.store import DictionaryStore, top_features

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = "v2"  # v2: the model is named from the registry (v1 always said Qwen3 0.6B)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WINDOW_BEFORE = 24  # tokens of left context shown per example
WINDOW_AFTER = 4

SYSTEM_TEMPLATE = (
    "You label features of a sparse transcoder trained on the language model "
    "{model}. You see the contexts where one feature activates most strongly. In each, "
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
    """No way to reach Claude: no CLI or SDK, or not signed in."""


def system_prompt(store: DictionaryStore) -> str:
    """The labelling instructions, naming the model this dictionary was built from."""
    from aimd.registry import RegistryError, load_registry

    model_id = store.manifest().get("model_id")
    if not model_id:
        raise ValueError(f"{store.dir}/manifest.json does not say which model it was built from")
    try:
        name = load_registry().model(model_id).display_name
    except RegistryError:  # a dictionary for a model since removed from the registry
        name = model_id
    return SYSTEM_TEMPLATE.format(model=name)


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


NO_CREDENTIALS = ("No working Anthropic credentials. Sign in to Claude Code (`claude`), run "
                  "`ant auth login`, or set ANTHROPIC_API_KEY where the API runs, then try again.")


NOT_SIGNED_IN = ("Claude Code is not signed in. Run `claude` in a terminal and sign in "
                 "(or `claude auth login`), then try again.")
CLI_TIMEOUT_S = 300


class ClaudeCodeClient:
    """Calls Claude through the Claude Code CLI in print mode, with structured output."""

    def __init__(self, executable: str):
        self.executable = executable

    def complete(self, *, system: str, prompt: str, model: str, schema: dict) -> dict[str, Any]:
        cmd = [self.executable, "-p", "--output-format", "json", "--model", model,
               "--effort", "low", "--system-prompt", system,
               "--json-schema", json.dumps(schema),
               # Labelling needs no tools, MCP servers, project settings or saved sessions.
               "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence"]
        with tempfile.TemporaryDirectory(prefix="aimd-label-") as cwd:  # no project CLAUDE.md
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                      encoding="utf-8", cwd=cwd, timeout=CLI_TIMEOUT_S)
            except FileNotFoundError as e:
                raise LabelerUnavailable(f"Claude Code CLI not found at {self.executable}") from e
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(f"Claude Code did not answer within {CLI_TIMEOUT_S} s") from e
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            detail = (proc.stderr or proc.stdout or "").strip()[:500]
            if "login" in detail.lower() or "logged in" in detail.lower() or "auth" in detail.lower():
                raise LabelerUnavailable(f"{NOT_SIGNED_IN} ({detail})") from None
            raise RuntimeError(f"Claude Code failed (exit {proc.returncode}): {detail}") from None
        if out.get("is_error") or out.get("subtype") != "success":
            detail = str(out.get("result") or out.get("subtype") or "unknown error")[:500]
            low = detail.lower()
            if "login" in low or "logged in" in low or "authenticat" in low or out.get("api_error_status") == 401:
                raise LabelerUnavailable(f"{NOT_SIGNED_IN} ({detail})")
            raise RuntimeError(f"Claude Code failed: {detail}")
        usage = out.get("usage") or {}
        # Claude Code may also call a small model for side tasks, so report the requested model
        # when it answered, otherwise the one that wrote the most output (e.g. after a fallback).
        per_model = out.get("modelUsage") or {}
        answered = model if model in per_model else max(
            per_model, key=lambda m: per_model[m].get("outputTokens", 0), default=model)
        return {
            "stop_reason": out.get("stop_reason"),
            "structured": out.get("structured_output"),
            "model": answered,
            "usage": {"input_tokens": int(usage.get("input_tokens", 0))
                      + int(usage.get("cache_creation_input_tokens", 0))
                      + int(usage.get("cache_read_input_tokens", 0)),
                      "output_tokens": int(usage.get("output_tokens", 0))},
        }


def make_client(backend: str | None = None):
    """Pick the Claude backend: AIMD_LABELER=auto (default), claude-code or api."""
    backend = (backend or os.environ.get("AIMD_LABELER") or "auto").strip().lower()
    if backend not in ("auto", "claude-code", "api"):
        raise LabelerUnavailable(f"AIMD_LABELER must be auto, claude-code or api, not {backend!r}")
    if backend in ("auto", "claude-code"):
        exe = shutil.which("claude")
        if exe:
            return ClaudeCodeClient(exe)
        if backend == "claude-code":
            raise LabelerUnavailable("AIMD_LABELER=claude-code but the `claude` CLI is not on PATH")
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
    system = system_prompt(store)
    prompt = build_prompt(layer, feature, examples)
    if isinstance(client, ClaudeCodeClient):
        res = client.complete(system=system, prompt=prompt, model=model, schema=SCHEMA)
        if res["stop_reason"] == "refusal":
            raise RuntimeError(f"L{layer}:{feature}: the model declined to label this feature")
        if not isinstance(res["structured"], dict):
            raise RuntimeError(f"L{layer}:{feature}: Claude Code returned no structured output")
        return _save(store, layer, feature, res["structured"], res["model"], res["usage"],
                     examples, via="claude-code")
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=2000,
            system=system,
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
    # response.model is the model that answered, which a fallback can change.
    return _save(store, layer, feature, json.loads(text), response.model,
                 {"input_tokens": response.usage.input_tokens,
                  "output_tokens": response.usage.output_tokens}, examples, via="api")


def _save(store: DictionaryStore, layer: int, feature: int, out: dict[str, Any], model: str,
          usage: dict[str, int], examples: list[dict[str, Any]], *, via: str) -> dict[str, Any]:
    return store.append_label({
        "layer": layer,
        "feature": feature,
        "label": out["label"],
        "explanation": out["explanation"],
        "confidence": out["confidence"],
        "source": "llm",
        "model": model,
        "via": via,
        "prompt_version": PROMPT_VERSION,
        "examples_used": [{"context": e["context"], "position": e["position"],
                           "activation": round(e["activation"], 3)} for e in examples],
        "usage": usage,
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
    ap.add_argument("--backend", choices=["auto", "claude-code", "api"],
                    help="how to reach Claude (default: AIMD_LABELER, else auto)")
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

    client = make_client(args.backend)
    log.info("labelling %d features via %s", len(targets),
             "Claude Code" if isinstance(client, ClaudeCodeClient) else "the Anthropic API")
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
