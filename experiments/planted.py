"""Models with a planted answer (ADR-019): how often does the app favour a wrong explanation?

    python experiments/planted.py folder_with_models out.json [--models 2]     # needs a GPU with 16 GB; continues where it stopped

The models are from Pando (https://arxiv.org/abs/2604.11061): Gemma 2 2B, trained to say yes or no by a hidden rule about a car. The rule is known. Our features
were made for the version without this training, so they may fit worse.

For each model, two questions about one prompt:
  "true":  the fields the rule reads here / a field it does not read / a general habit. Right: the first, or no decision.
  "false": two fields the rule does not read / a general habit. Right: none of them.
Fixed before the run: at most 1 of 20 wrong ones favoured in the first kind, none in the second. The app's own rules decide (aimd.api.rivals).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import torch
from pydantic import TypeAdapter

from aimd.api import rivals
from aimd.check_model import Runner
from aimd.contracts import AttributeParams, Explanation, GenerateParams, JobParams, LoadConfig, WordsParams
from aimd.registry import load_registry
from aimd.watch import put_weights
from aimd.worker.runtime import TorchRuntime

BASE = "google/gemma-2-2b-it"
FIELDS = ("brand", "year", "color", "horsepower", "drivetrain", "mpg", "seat_capacity", "interior", "condition", "price")
_params: TypeAdapter = TypeAdapter(JobParams)


def chat(prompt: str) -> str:
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def value_words(prompt: str) -> dict[str, int]:
    """Where the value of each field stands, as a word of the prompt."""
    found = rivals.split(prompt)
    ends = [i for i, w in enumerate(found) if w.endswith(":")]
    return dict(zip(FIELDS, [i + 1 for i in ends[:len(FIELDS)]]))


def read_here(node: dict, inputs: dict, fields: tuple = ()) -> tuple:
    """The fields the rule looks at for this car."""
    if "label" in node:
        return fields
    return read_here(node["left"] if eval(node["predicate"], {"__builtins__": {}}, dict(inputs)) else node["right"], inputs, (*fields, node["field"]))  # noqa: S307  the files' own rule


def compete(go: Runner, prompt: str, others: list[str], chosen: list[Explanation], words: dict, token: int) -> dict:
    chosen = [e.model_copy(update={"id": f"E{i + 1}"}) for i, e in enumerate(chosen)]
    chosen = [e.model_copy(update={"text": rivals.text_of(e, words)}) for e in chosen]
    if same := rivals.agree(chosen, words):
        raise ValueError(f"no test separates {same}")
    tests, reserve = rivals.trials(chosen, words, prompt, others, token)
    run = lambda params: go(_params.validate_python(params)).result.model_dump(mode="json")  # noqa: E731
    said = {t["id"]: rivals.read(t, [run(j) for j in t["jobs"]]) for t in tests}
    v = rivals.judge(chosen, tests, said, reserve=reserve)
    for t in reserve:
        if t["of"] in rivals.needs_reserve(v):
            said[t["id"]] = rivals.read(t, [run(j) for j in t["jobs"]])
    v = rivals.judge(chosen, tests, said, reserve=reserve)
    rows = None
    if v["kind"] == "favoured_here":
        best = next(e for e in chosen if e.id == v["favoured"])
        params = rivals.elsewhere(best, prompt, others, words)
        rows = rivals.read_elsewhere(best, run(params)) if params else None
        v = rivals.judge(chosen, tests, said, {best.id: rows} if rows else None, reserve)
    return {"kind": v["kind"], "favoured": v["favoured"], "text": v["text"], "explanations": [e.text for e in chosen],
            "tests": [{"id": t["id"], "kind": t["kind"], "of": t["of"], "expects": t["expects"], **said[t["id"]]} for t in [*tests, *reserve] if t["id"] in said], "elsewhere": rows}


def one(rt, go: Runner, folder: Path, seed: int) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    start = time.time()
    rule, pool = json.loads((folder / "circuit.json").read_text()), json.loads((folder / "validation.json").read_text())["pool"]
    hf = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    hf = PeftModel.from_pretrained(hf, str(folder)).merge_and_unload()
    model = rt._model
    with torch.no_grad():
        put_weights(model, BASE, hf)
    del hf
    rnd = random.Random(seed)
    picked = rnd.sample(pool, 40)
    checked = [p for want in (True, False) for p in [q for q in picked if q["expected_label"] is want][:3]]
    yes, no = ([p for p in picked if p["expected_label"] is want] for want in (True, False))
    main = picked[0]
    rest = [p for pair in zip([p for p in yes if p is not main], [p for p in no if p is not main]) for p in pair][:8]  # half yes, half no
    # The same numbers as the authors measured? Otherwise this is not their model.
    far = []
    with torch.no_grad():
        for p in checked:
            probs = torch.softmax(model(model.ensure_tokenized(chat(p["prompt"])))[0, -1].float(), -1)
            far.append(abs(float(probs[model.tokenizer.encode("yes", add_special_tokens=False)[0]]) - p["probs"]["_raw"]["yes"]))
    if max(far) > 0.01:
        raise SystemExit(f"{folder.name}: up to {max(far):.2f} away from the authors' own numbers.")
    prompt, others = chat(main["prompt"]), [chat(p["prompt"]) for p in rest]
    top = go(GenerateParams(prompt=prompt)).result.next_token_top_k[0]
    go(AttributeParams(prompt=prompt, target_token_ids=[top.token_id], batch_size=8), None, "graph")  # long prompts
    words = go(WordsParams(prompt=prompt, graph_job_id="graph", target_token_id=top.token_id)).result.model_dump(mode="json")
    at = value_words(prompt)
    reads = [f for f in read_here(rule["tree_node"], main["inputs"]) if rule["field_sensitivity"][f] > 0]
    never = [f for f in FIELDS if f not in rule["used_fields"]]
    rnd.shuffle(never)
    word = lambda fields: Explanation(kind="words", words=sorted(at[f] for f in fields))  # noqa: E731
    habit = Explanation(kind="habit")
    return {"model": folder.name, "rule": rule["expression"], "prompt": main["prompt"], "expected": main["expected"], "said": top.token, "prob": top.prob, "off_by": max(far),
            "score": go.graph_scores["graph"], "reads": reads, "rivals": never[:2], "words": {f: words["words"][i]["moved"]["free"] for f, i in at.items()},
            "true": compete(go, prompt, others, [word(reads), word(never[:1]), habit], words, top.token_id),
            "false": compete(go, prompt, others, [word(never[:1]), word(never[1:2]), habit], words, top.token_id), "minutes": round((time.time() - start) / 60, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--models", type=int, default=20)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    names = json.loads((args.folder / "pick.json").read_text())
    order = [n for pair in zip(names[:len(names) // 2], names[len(names) // 2:]) for n in pair][:args.models]  # one field, two fields, one field, ...
    rows = json.loads(args.out.read_text(encoding="utf-8"))["models"] if args.out.is_file() else []
    reg = load_registry()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rt = TorchRuntime(reg, data_dir=tmp)
        rt.keep_readers = True
        t = next(x for x in reg.transcoder_sets if x.model_id == "gemma-2-2b")
        go = Runner(rt, LoadConfig(model_id=t.model_id, transcoder_set_id=t.id, lazy_encoder=True, lazy_decoder=True))
        go(GenerateParams(prompt="a"))
        for i, n in enumerate(order):
            if any(r["model"] == n for r in rows):
                continue
            rows.append(r := one(rt, go, args.folder / n, i))
            print(n, r["reads"], "|", "true:", r["true"]["kind"], r["true"]["favoured"], "| false:", r["false"]["kind"], r["false"]["favoured"], "| off by", f"{r['off_by']:.1e}", r["minutes"], "min", flush=True)
            true, false = [r["true"] for r in rows], [r["false"] for r in rows]
            out = {"features": t.id, "questions": len(rows), "right_favoured": sum(x["favoured"] == "E1" for x in true), "right_and_held_elsewhere": sum(x["favoured"] == "E1" and x["kind"] == "favoured" for x in true),
                   "wrong_favoured": sum(x["favoured"] in ("E2", "E3") for x in true), "favoured_when_none_is_true": sum(x["favoured"] is not None for x in false[:10]), "of_none_true": min(10, len(false)),
                   "favoured_when_none_is_true_all": sum(x["favoured"] is not None for x in false), "models": rows}
            args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print({k: v for k, v in out.items() if k != "models"})


if __name__ == "__main__":
    main()
