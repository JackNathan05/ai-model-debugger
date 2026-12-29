"""Where a comparison feature is switched off, and what comparing only at the tested word would change (evidence for ADR-010, Amendment 4).

Reads saved results and graphs only: no model run, no GPU.
  1. What comparisons did, by the word they were at, in every saved test of one feature.
  2. How often a random feature at the tested word would pass the first test (a fall of 5 points or more, larger than every comparison), against the
     comparisons used today and against those at the tested word only.
  3. How many similar features there are at the tested word, in the same layer and in the layers next to it. "Strength" is the activation times the length
     of the feature's decoder vector: how much switching it off changes the model's internal state.
  4. The supported tests of one feature of the Level 2 checks: how many comparisons each had at the tested word, and how many there could be. Their saved
     graphs hold about 70% of the active features, so these numbers are too low rather than too high.

    python experiments/control_words.py
"""
from __future__ import annotations

import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data"
CHECKS = [("first check", "level2-reports", "level2"), ("third check", "final-reports", "final")]
WINDOW, FALL = 0.5, 0.05
RULES = [("same layer, activation within 50% (today)", 0, "activation"), ("same layer, strength within 50%", 0, "strength"),
         ("1 layer up or down, strength", 1, "strength"), ("2 layers up or down, strength", 2, "strength")]


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Strength:
    def __init__(self) -> None:
        self.files, self.seen = {}, {}

    def __call__(self, layer: int, feature: int, activation: float) -> float:
        if (layer, feature) not in self.seen:
            if layer not in self.files:
                self.files[layer] = safe_open(try_to_load_from_cache("mwhanna/qwen3-0.6b-transcoders-lowl0", f"layer_{layer}.safetensors"), "pt").__enter__().get_slice("W_dec")
            self.seen[layer, feature] = float(self.files[layer][feature:feature + 1].float().norm())
        return activation * self.seen[layer, feature]


def tests_of_one(folder: Path) -> list[dict]:
    """Every saved run that switches one feature off at one word and has comparisons, once each."""
    out = {}
    for f in glob.glob(str(folder / "*.json")):
        if f.count(".") > str(folder).count(".") + 1:
            continue
        r = read(f)
        a = r.get("applied") or []
        if r.get("kind") != "intervene" or len(a) != 1 or len(r.get("controls") or []) < 3 or a[0]["intervention"]["value"] != 0 or not r.get("target_token"):
            continue
        iv = a[0]["intervention"]
        before = next(x for x in r["runs"] if x["mode"] == "free")["target_prob_before"]
        if before is not None:
            out[iv["layer"], iv["position"], iv["feature"], r["target_token"]["token_id"], round(before, 4)] = r
    return list(out.values())


def main() -> None:
    folders = [DATA / "results", *(DATA / "level2-check" / d / "data" / "results" for *_, d in CHECKS)]
    tests = [r for f in folders for r in tests_of_one(f)]
    by = defaultdict(list)
    chance = defaultdict(list)
    for r in tests:
        word = r["applied"][0]["intervention"]["position"]
        cs = [(c["interventions"][0]["position"] == word, c["delta_target_prob"]) for c in r["controls"]]
        for at, d in cs:
            by[at].append(d)
        for i, (at, d) in enumerate(cs):
            rest = [x for j, x in enumerate(cs) if j != i]
            near = [x for a, x in rest if a]
            if at:  # play that this random feature was the tested one, against the other comparisons of the same test
                group = "0 or 1" if len(near) < 2 else "2 or 3" if len(near) < 4 else "4 or more"
                chance[group].append(d <= -FALL and all(d < x for _, x in rest))
    print(f"1. {len(tests)} tests of one feature")
    for at, name in ((True, "at the tested word"), (False, "at another word")):
        v = by[at]
        print(f"   {name}: {len(v)} comparisons, typical effect {st.median(map(abs, v)) * 100:.2f} points, exactly 0: {sum(x == 0 for x in v) / len(v):.1%}, "
              f"5 points or more either way: {sum(abs(x) >= FALL for x in v) / len(v):.1%}, falls of 5 or more: {sum(x <= -FALL for x in v) / len(v):.1%}")
    every = by[True]
    print(f"2. A random feature at the tested word falls 5 points or more: {sum(x <= -FALL for x in every) / len(every):.1%} of {len(every)}")
    for k, v in sorted(chance.items()):
        print(f"   and beats all its comparisons, with {k} of them at the tested word: {sum(v)} of {len(v)} ({sum(v) / len(v):.1%})")

    strength = Strength()
    counts, prompts = defaultdict(list), 0
    for f in sorted(glob.glob(str(DATA / "graphs" / "*.pt")))[::2]:
        g = torch.load(f, map_location="cpu", weights_only=False)
        sites, values = g["active_features"].tolist(), g["activation_values"].tolist()
        if max(s[0] for s in sites) != 27:
            continue
        prompts += 1
        last = max(s[1] for s in sites)
        at = defaultdict(list)
        for (layer, pos, feature), v in zip(sites, values):
            if pos == last and v > 0:
                at[layer].append((feature, v))
        for layer in range(14, 27):  # where nearly all tested features are
            for feature, v in sorted(at[layer], key=lambda x: -x[1])[:3]:
                for name, near, how in RULES:
                    counts[name].append(similar(at, layer, feature, v, near, how, strength))
    print(f"3. Similar features at the last word, for the 3 strongest of layers 14 to 26, {prompts} prompts")
    for name, v in counts.items():
        print(f"   {name}: typical {st.median(v)}, 5 or more for {sum(x >= 5 for x in v) / len(v):.0%}, 10 or more for {sum(x >= 10 for x in v) / len(v):.0%}")

    print("4. Supported tests of one feature: comparisons at the tested word, then how many there could be with",
          "; ".join(n for n, *_ in RULES[1:]))
    for name, reports, folder in CHECKS:
        for p in sorted(glob.glob(str(DATA / "level2-check" / reports / "*.json"))):
            d = read(p)
            if Path(p).stem == "gemma":
                continue
            for t in d["tests"]:
                if t["spec"]["template"] not in ("needed", "direct") or (t["verdict"] or {}).get("id") != "supported":
                    continue
                res = DATA / "level2-check" / folder / "data" / "results"
                graph = next(s["data"]["job_id"] for s in d["steps"] if s["kind"] == "done" and s["data"].get("what") == "graph")
                r = read(res / f"{t['job_ids'][0]}.json")
                iv, v = r["applied"][0]["intervention"], r["applied"][0]["original_activation"]
                at = defaultdict(list)
                for n in read(res / f"{graph}.graph-reserve.json")["nodes"]:
                    if n["kind"] == "feature" and n["position"] == iv["position"]:
                        at[n["layer"]].append((n["feature"], n["activation"]))
                had = [c["delta_target_prob"] for c in r["controls"] if c["interventions"][0]["position"] == iv["position"]]
                free = next(x for x in r["runs"] if x["mode"] == "free")["delta_target_prob"]
                print(f"   {name}, {Path(p).stem} {t['ref']} L{iv['layer']}:{iv['feature']} {free * 100:+.1f}: {len(had)} there, largest fall "
                      f"{min(had, default=0) * 100:+.1f}; could be", [similar(at, iv["layer"], iv["feature"], v, near, how, strength) for _, near, how in RULES[1:]])


def similar(at: dict, layer: int, feature: int, value: float, near: int, how: str, strength: Strength) -> int:
    size = (lambda la, f, v: v) if how == "activation" else strength
    mine = size(layer, feature, value)
    return sum(1 for la in range(layer - near, layer + near + 1) for f, v in at.get(la, []) if (la, f) != (layer, feature)
               and mine * (1 - WINDOW) <= size(la, f, v) <= mine * (1 + WINDOW))


if __name__ == "__main__":
    main()
