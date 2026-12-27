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

from aimd.dictionary import evidence
from aimd.dictionary.store import DictionaryStore, context_tokens, top_features

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = "v2"  # v2: the model is named from the registry (v1 always said Qwen3 0.6B)
RICH_PROMPT_VERSION = "v3"  # strong, medium and silent texts, once all firings are collected
CHECK_PROMPT_VERSION = "check-v1"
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


RICH_SYSTEM_TEMPLATE = (
    "You label features of a sparse transcoder trained on the language model {model}. You see texts "
    "with one token wrapped in [[double brackets]], in groups: where the feature fires strongly, "
    "where it fires at medium strength, and where it stays silent although it fires on the same "
    "token elsewhere. Activations are shown as a percentage of the feature's maximum. Describe what "
    "decides whether the feature fires on the marked token, given what comes before it. The "
    "description must cover the medium texts as well as the strong ones, and must rule out the "
    "silent ones: say what they lack if you can tell. Someone will use only your description to "
    "predict where the feature fires on new texts. If the texts have no common pattern, or several "
    "unrelated ones, say so and give low confidence; do not invent one."
)

RICH_SCHEMA = {
    "type": "object",
    "properties": {
        **SCHEMA["properties"],
        "explanation": {"type": "string", "description": "Two or three sentences: when it fires, and when it does not."},
        "other_readings": {"type": "array", "items": {"type": "string"},
                           "description": "Up to 3 other descriptions the texts would also fit. Empty if none."},
        "several_meanings": {"type": "boolean",
                             "description": "True if the texts show two or more unrelated patterns."},
    },
    "required": ["label", "explanation", "confidence", "other_readings", "several_meanings"],
    "additionalProperties": False,
}

CHECK_SYSTEM = (
    "You check descriptions of features inside a language model. You get one description and a "
    "numbered list of texts. In each text one token is wrapped in [[double brackets]]. For each "
    "text, decide whether a feature that fits the description would fire on the marked token, "
    "given what comes before it. Judge only by the description. Answer for every text."
)

CHECK_SCHEMA = {
    "type": "object",
    "properties": {"fires": {"type": "array", "items": {"type": "integer"},
                             "description": "Numbers of the texts where the feature would fire. Empty if none."}},
    "required": ["fires"],
    "additionalProperties": False,
}


class LabelerUnavailable(RuntimeError):
    """No way to reach Claude: no CLI or SDK, or not signed in."""


def system_prompt(store: DictionaryStore, template: str = SYSTEM_TEMPLATE) -> str:
    """The labelling instructions, naming the model this dictionary was built from."""
    from aimd.registry import RegistryError, load_registry

    model_id = store.manifest().get("model_id")
    if not model_id:
        raise ValueError(f"{store.dir}/manifest.json does not say which model it was built from")
    try:
        name = load_registry().model(model_id).display_name
    except RegistryError:  # a dictionary for a model since removed from the registry
        name = model_id
    return template.format(model=name)


def render_text(toks: list[str], pos: int) -> str:
    lo, hi = max(0, pos - WINDOW_BEFORE), min(len(toks), pos + 1 + WINDOW_AFTER)
    left = "".join(toks[lo:pos])
    right = "".join(toks[pos + 1:hi])
    return f"{'…' if lo > 0 else ''}{left}[[{toks[pos]}]]{right}…"


def render_example(ex: dict[str, Any]) -> str:
    return f"{render_text(ex['tokens'], ex['position'])}  (activation {ex['activation']:.1f})"


def build_rich_prompt(layer: int, feature: int, tokens: list[list[str]], items: list[dict[str, Any]],
                      top: float) -> str:
    lines = [f"Feature L{layer}:{feature}."]
    for kind, title in (("strong", "Fires strongly"), ("medium", "Fires at medium strength"),
                        ("same_token", "Stays silent, although it fires on the same token elsewhere")):
        of_kind = sorted((i for i in items if i["kind"] == kind), key=lambda i: -i["activation"])
        if not of_kind:
            continue
        lines += ["", f"{title}:"]
        for i in of_kind:
            text = json.dumps(render_text(tokens[i["context"]], i["position"]), ensure_ascii=False)
            lines.append(f"- {text}" + (f"  ({100 * i['activation'] / top:.0f}%)" if kind != "same_token" else ""))
    return "\n".join(lines)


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

    def complete(self, *, system: str, prompt: str, model: str, schema: dict, effort: str = "low") -> dict[str, Any]:
        cmd = [self.executable, "-p", "--output-format", "json", "--model", model,
               "--effort", effort, "--system-prompt", system,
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


def ask(client, *, system: str, prompt: str, schema: dict, model: str = DEFAULT_MODEL,
        what: str = "this feature", effort: str = "low", max_tokens: int = 2000) -> dict[str, Any]:
    """One structured answer from Claude: {structured, model (the one that answered), usage, via}."""
    if isinstance(client, ClaudeCodeClient):
        res = client.complete(system=system, prompt=prompt, model=model, schema=schema, effort=effort)
        if res["stop_reason"] == "refusal":
            raise RuntimeError(f"{what}: the model declined to answer")
        if not isinstance(res["structured"], dict):
            raise RuntimeError(f"{what}: Claude Code returned no structured output")
        return {"structured": res["structured"], "model": res["model"], "usage": res["usage"], "via": "claude-code"}
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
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
        raise RuntimeError(f"{what}: the model declined to answer")
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"{what}: the response was cut off")
    text = next(b.text for b in response.content if b.type == "text")
    # response.model is the model that answered, which a fallback can change.
    return {"structured": json.loads(text), "model": response.model, "via": "api",
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}}


def label_feature(store: DictionaryStore, layer: int, feature: int, *, client=None,
                  model: str = DEFAULT_MODEL, n_examples: int = 10) -> dict[str, Any]:
    """Describe a feature and save the description. Uses strong, medium and silent texts when all
    of its firings have been collected (ADR-007), otherwise only its strongest examples."""
    firings = evidence.load(store, layer, feature)
    if firings:
        tokens = context_tokens(store.dir)
        used = evidence.writing_items(store, firings, seed=len(store.descriptions(layer, feature)))
        system, schema, version = system_prompt(store, RICH_SYSTEM_TEMPLATE), RICH_SCHEMA, RICH_PROMPT_VERSION
        prompt = build_rich_prompt(layer, feature, tokens, used, max(a for _, _, a in firings))
    else:
        examples = store.examples(layer, feature, n_examples)
        if not examples:
            raise LookupError(f"L{layer}:{feature} has no examples in {store.dir}")
        used = [{"context": e["context"], "position": e["position"], "activation": round(e["activation"], 3)}
                for e in examples]
        system, schema, version = system_prompt(store), SCHEMA, PROMPT_VERSION
        prompt = build_prompt(layer, feature, examples)
    res = ask(client or make_client(), system=system, prompt=prompt, schema=schema, model=model,
              what=f"L{layer}:{feature}")
    out = res["structured"]
    return store.append_label({
        "layer": layer,
        "feature": feature,
        "label": out["label"],
        "explanation": out["explanation"],
        "confidence": out["confidence"],
        **({"other_readings": out.get("other_readings", []), "several_meanings": bool(out.get("several_meanings"))}
           if firings else {}),
        "source": "llm",
        "model": res["model"],
        "via": res["via"],
        "prompt_version": version,
        "examples_used": used,
        "usage": res["usage"],
    })


def check_description(store: DictionaryStore, layer: int, feature: int, label_id: str, *, client=None,
                      model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Test one description on texts it was not written from, and save the result (ADR-007).
    Claude sees only the description and the shuffled texts, not where the feature fires."""
    firings = evidence.load(store, layer, feature)
    if not firings:
        raise LookupError(f"L{layer}:{feature}: its firings have not been collected")
    rec = next((d for d in store.descriptions(layer, feature) if d["id"] == label_id), None)
    if rec is None:
        raise LookupError(f"L{layer}:{feature} has no description {label_id}")
    # A correction builds on the description it replaces, so those texts are not unseen either.
    used = {e["context"] for d in store.descriptions(layer, feature)
            if d["id"] in (label_id, rec.get("corrects")) for e in d.get("examples_used", [])}
    items = evidence.test_items(store, firings, used, seed=int(label_id, 16) % 2**32)
    base = {"label_id": label_id, "layer": layer, "feature": feature, "prompt_version": CHECK_PROMPT_VERSION,
            "cutoffs": evidence.CUTOFFS}
    n_strong = sum(i["kind"] == "strong" for i in items)
    # Without silent texts nothing counts against a vague description, so that is not a test either.
    n_silent = sum(i["kind"] in ("random", "same_token") for i in items)
    if min(n_strong, n_silent) < evidence.MIN_STRONG:
        return store.append_check({**base, "status": "too_few", "reasons": [], "balanced_accuracy": None,
                                   "groups": {"strong": {"picked": 0, "total": n_strong}}, "items": []})
    tokens = context_tokens(store.dir)
    lines = [f"Description: {rec['label']}. {rec.get('explanation') or ''}".strip(), "", "Texts:"]
    lines += [f"{n}. {json.dumps(render_text(tokens[i['context']], i['position']), ensure_ascii=False)}"
              for n, i in enumerate(items, 1)]
    res = ask(client or make_client(), system=CHECK_SYSTEM, prompt="\n".join(lines), schema=CHECK_SCHEMA,
              model=model, what=f"L{layer}:{feature}")
    said = set(res["structured"]["fires"])
    items = [{**i, "picked": n in said} for n, i in enumerate(items, 1)]
    return store.append_check({**base, **evidence.score(items), "items": items, "model": res["model"],
                               "via": res["via"], "usage": res["usage"]})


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
