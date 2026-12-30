"""The tests that comparing versions must pass (ADR-018), on Qwen3 0.6B. Limits fixed before the run.

    python experiments/watch_trial.py out.json        # GPU with 8 GB; continues where it stopped

  self     the model against itself, 20 watch lists: 0 alarms
  half     its weights rounded to half precision, 20 watch lists: at most 3 lists with an alarm
  planted  10 copies, each with one feature's effect altered: the feature is among the first 10 alarms in at least 8
  distinct added after the first run, in which 8 of the 10 planted copies had the same feature: 10 different features, each firing on at least 10 of
           the 20 texts and among the strongest on at least 3 (few are among the strongest on 10). If a list has no other one left, 8, then 6, then 4
           texts are enough, which is harder to find. Same limit
  base     Qwen3 0.6B against the version before it was trained to chat: no limit, reported as found

A watch list is 20 pieces of 32 words from the texts of the feature dictionary. How a change is planted: half of what the layers before the feature write in the
direction it reads is taken away. The feature is drawn from those that are among the strongest on at least 15 of the 20 texts, in the middle half of the model.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from aimd import watch
from aimd.contracts import JobType, LoadConfig
from aimd.dictionary.build_examples import CORPUS_FILE, CORPUS_REPO, CORPUS_REVISION
from aimd.registry import load_registry
from aimd.worker.runtime import TorchRuntime

SET, BASE = "qwen3-0.6b-plt-lowl0", "Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
LISTS, SIZE, PIECE, ON, TRIES, SHARE = 20, 20, 32, 10, 10, 0.5


def short(r: dict) -> dict:
    return {"alarms": len(r["alarms"]), "tested": r["tested"], "answers_changed": sum(a["changed"] for a in r["answers"]), "fit": r["fit"], "first": [[a["layer"], a["feature"], a["size"]] for a in r["alarms"][:10]]}


def plant(model, layer: int, feature: int) -> None:
    e = model.transcoders[layer].W_enc[feature].float()
    e = (e / e.norm()).to(model.cfg.device)
    todo = {f"blocks.{i}.{n}" for i in range(layer) for n in ("attn.W_O", "mlp.W_out", "mlp.old_mlp.W_out")}
    found = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in todo:
                p -= SHARE * (p @ e.to(p.dtype))[..., None] * e.to(p.dtype)
                found += 1
    assert found == 2 * layer


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1])
    out = json.loads(path.read_text()) if path.is_file() else {}
    reg = load_registry()
    tc = reg.transcoder_set(SET)
    spec = reg.model(tc.model_id)
    rt = TorchRuntime(reg, data_dir=tempfile.mkdtemp())
    load = LoadConfig(model_id=spec.id, transcoder_set_id=tc.id, lazy_encoder=True, lazy_decoder=True)
    model = rt._ensure_loaded(load, JobType.generate, lambda *_: None)
    tok = model.tokenizer
    texts, rnd = [], random.Random(18)
    rows = pq.read_table(hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REVISION), columns=["text"])["text"].to_pylist()
    for i in rnd.sample(range(len(rows)), len(rows)):
        ids = tok.encode(rows[i][:2000], add_special_tokens=False)[:PIECE]
        text = tok.decode(ids)
        if len(ids) == PIECE and tok.encode(text, add_special_tokens=False) == ids:
            texts.append(text)
        if len(texts) == LISTS * SIZE:
            break
    lists = [[{"prompt": t} for t in texts[i * SIZE:(i + 1) * SIZE]] for i in range(LISTS)]
    save = lambda: path.write_text(json.dumps(out, indent=1))  # noqa: E731
    hf = AutoModelForCausalLM.from_pretrained(spec.hf_repo, revision=spec.revision, dtype=torch.float32)
    old = watch.snapshots(model, lists)

    def against() -> list[dict]:
        return [short(watch.compare(a, b)) for a, b in zip(old, watch.snapshots(model, lists))]

    if "self" not in out:
        out["check"] = watch.is_the_same_model(model, hf, texts[:20], False)
        hf.to("cpu")
        watch.put_weights(model, spec.hf_repo, hf)
        out["self"] = {"lists": (r := against()), "alarms": sum(x["alarms"] for x in r)}
        save()
        print("self", out["self"]["alarms"], flush=True)

    if "half" not in out:
        half = AutoModelForCausalLM.from_pretrained(spec.hf_repo, revision=spec.revision, dtype=torch.float16).to(torch.float32)
        watch.put_weights(model, spec.hf_repo, half)
        del half
        out["half"] = {"lists": (r := against()), "with_alarm": sum(x["alarms"] > 0 for x in r)}
        save()
        print("half", out["half"]["with_alarm"], [x["alarms"] for x in r], flush=True)

    if "distinct" not in out:
        out["distinct"] = planted(model, spec, hf, old, lists, rnd)
        save()

    base, _ = watch.open_version(BASE, spec)
    watch.put_weights(model, spec.hf_repo, base)
    out["base"] = {"check": watch.is_the_same_model(model, base, texts[:20], False), "lists": against()}
    save()
    print("base", [(x["alarms"], x["tested"], x["answers_changed"], round(x["fit"]["after"] / x["fit"]["before"], 2)) for x in out["base"]["lists"]])
    out["passed"] = {"self": out["self"]["alarms"] == 0, "half": out["half"]["with_alarm"] <= 3, "distinct": out["distinct"]["found"] >= 8}
    save()
    print(out["passed"])


def planted(model, spec, hf, old: list, lists: list, rnd) -> dict:
    tries, used = [], set()
    for i in range(TRIES):
        count: dict = {}
        for r in old[i]["prompts"]:
            for k in r["all"]:
                count[k] = count.get(k, 0) + 1
        top: dict = {}
        for r in old[i]["prompts"]:
            for k in r["strongest"]:
                top[k] = top.get(k, 0) + 1
        n = model.cfg.n_layers
        for on in (ON, 8, 6, 4):
            if left := sorted(k for k, c in count.items() if c >= on and top.get(k, 0) >= 3 and n // 4 <= k[0] < 3 * n // 4 and k not in used):
                break
        k = rnd.choice(left)
        used.add(k)
        watch.put_weights(model, spec.hf_repo, hf)
        plant(model, *k)
        r = watch.compare(old[i], watch.snapshot(model, lists[i]))
        at = next((j for j, a in enumerate(r["alarms"], 1) if (a["layer"], a["feature"]) == k), None)
        tries.append({"planted": list(k), "fires_on_at_least": on, "place": at, **short(r)})
        print("planted", k, "place", at, "of", len(r["alarms"]), flush=True)
    return {"tries": tries, "found": sum(t["place"] is not None and t["place"] <= 10 for t in tries)}


if __name__ == "__main__":
    main()
