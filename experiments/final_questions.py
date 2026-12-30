"""Chooses the 50 questions of the final test (ADR-020, gate 5) by a fixed rule, so that nobody picks the ones that look good.

For each of 3 models, only the most likely next word of every prompt below is looked at. Then, in an order shuffled with a fixed seed:
  - ANSWERABLE: a kind of question is used when the model gives the expected word to one of its prompts with 10% to 99.5%. That is the main prompt.
    If it is also right on 5 others of the same kind, those are used for the check on other prompts.
  - MISTAKES: 2 prompts per model where another word than the right one comes first (not just the start of the right one), with at least 15%. The question asks why it says that word.
  - UNANSWERABLE, 10 in all: the model does not give the expected word; the tests do not fit the question; or the model only guesses (below 15%).
No main prompt was used in an earlier experiment (checked against every file in experiments/).

    python experiments/final_questions.py    # writes experiments/final_questions.json; needs the three models, a CPU is enough
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "final_questions.json"
MODELS = {  # model, feature set, answerable besides the mistakes, not the expected answer, tests do not fit, only guesses
    "qwen3-0.6b": ("qwen3-0.6b-plt-lowl0", 11, 2, 1, 1),
    "gemma-3-1b": ("gemma-3-1b-scope2-16k-small", 12, 1, 1, 1),
    "llama-3.2-1b": ("llama-3.2-1b-plt", 11, 1, 1, 1),
}



# kind, question, prompt, what goes into the prompt = the right next word
FAMILIES = [
    ("simple fact", "How does the model know the capital of {}?", "The capital city of {} is called",
     "Poland=Warsaw; Greece=Athens; Peru=Lima; Cuba=Havana; Ireland=Dublin; Austria=Vienna; Hungary=Budapest; Sweden=Stockholm; Iran=Tehran; Kenya=Nairobi"),
    ("simple fact", "How does the model know which country {} is in?", "{} is a city in the country of",
     "Naples=Italy; Osaka=Japan; Hamburg=Germany; Seville=Spain; Mumbai=India; Shanghai=China; Marseille=France; Istanbul=Turkey; Warsaw=Poland"),
    ("simple fact", "How does the model know which continent {} is on?", "{} is a country on the continent of",
     "Kenya=Africa; Nepal=Asia; Norway=Europe; Ghana=Africa; Vietnam=Asia; Portugal=Europe; Egypt=Africa; Thailand=Asia"),
    ("simple fact", "How does the model know the language of {}?", "The main language of {} is",
     "Austria=German; Argentina=Spanish; Poland=Polish; Greece=Greek; Turkey=Turkish; Sweden=Swedish; Hungary=Hungarian; Iran=Persian; Peru=Spanish"),
    ("simple fact", "How does the model know what a young {} is called?", "A young {} is called a",
     "cat=kitten; cow=calf; sheep=lamb; dog=puppy; horse=foal; bear=cub; goat=kid; lion=cub"),
    ("simple fact", "How does the model know who wrote it ({})?", "{}",
     "The play Hamlet was written by William=Shakespeare; The novel War and Peace was written by Leo=Tolstoy; The novel Frankenstein was written by Mary=Shelley; "
     "The novel Dracula was written by Bram=Stoker; The novel Moby Dick was written by Herman=Melville; The novel Great Expectations was written by Charles=Dickens; "
     "The novel The Trial was written by Franz=Kafka; The novel Don Quixote was written by Miguel de=Cervantes"),
    ("simple fact", "How does the model know who discovered it ({})?", "{}",
     "Penicillin was discovered by Alexander=Fleming; Radium was discovered by Marie=Curie; Gravity was explained by Isaac=Newton; "
     "Natural selection was described by Charles=Darwin; The laws of planetary motion were found by Johannes=Kepler; The light bulb was improved by Thomas=Edison; "
     "The moons of Jupiter were discovered by Galileo=Galilei; Pasteurization was invented by Louis=Pasteur"),
    ("simple fact", "How does the model know which element {} stands for?", "In chemistry, the symbol {} stands for the element",
     "Fe=iron; Ag=silver; Au=gold; Cu=copper; Na=sodium; Pb=lead; He=helium; Ca=calcium; Hg=mercury"),
    ("simple fact", "How does the model know what kind of thing a {} is?", "A {} is a type of",
     "salmon=fish; sparrow=bird; rose=flower; beetle=insect; pine=tree; trout=fish; hammer=tool; tulip=flower; carrot=vegetable"),
    ("simple fact", "How does the model know the word for a person who {}?", "A person who {} is called a",
     "teaches children=teacher; bakes bread=baker; flies planes=pilot; writes poems=poet; plays the piano=pianist; cuts hair=barber; sells flowers=florist; catches fish=fisherman"),
    ("simple fact", "How does the model know the colour of {}?", "Everyone knows that the color of {} is",
     "snow=white; grass=green; coal=black; blood=red; a ripe banana=yellow; milk=white; a clear sky=blue"),
    ("several steps", "How does the model get from {} to the capital?", "The capital of the country where {} is located is",
     "Kyoto=Tokyo; Milan=Rome; Lyon=Paris; Barcelona=Madrid; Munich=Berlin; Shanghai=Beijing; Manchester=London; Mumbai=New"),
    ("several steps", "How does the model get from {} to the language?", "People who live in the city of {} speak",
     "Vienna=German; Milan=Italian; Lyon=French; Kyoto=Japanese; Seville=Spanish; Hamburg=German; Shanghai=Mandarin; Krakow=Polish; Marseille=French"),
    ("several steps", "How does the model get from {} to the continent?", "The city of {} is on the continent of",
     "Nairobi=Africa; Bangkok=Asia; Warsaw=Europe; Cairo=Africa; Seoul=Asia; Madrid=Europe; Lagos=Africa; Hanoi=Asia"),
    ("several steps", "How does the model get from {} to the money?", "In the city of {}, people pay with the",
     "Osaka=yen; Munich=euro; Moscow=ruble; Manchester=pound; Milan=euro; Kyoto=yen; Lyon=euro; Chicago=dollar"),
    ("known example", "How does the model get the opposite of {}?", "The opposite of {} is",
     "young=old; strong=weak; rich=poor; hard=soft; high=low; long=short; dark=light; open=closed; empty=full"),
    ("known example", "How does the model make the plural in: {}?", "One mouse, two mice. One {}, two",
     "foot=feet; child=children; tooth=teeth; man=men; woman=women; knife=knives; goose=geese; book=books"),
    ("known example", "How does the model make the past tense of {}?", "Today I go, yesterday I went. Today I {}, yesterday I",
     "see=saw; eat=ate; run=ran; write=wrote; drink=drank; sing=sang; take=took; drive=drove"),
    ("known example", "How does the model continue the row {}?", "big, bigger, biggest; {},",
     "small, smaller=smallest; tall, taller=tallest; fast, faster=fastest; strong, stronger=strongest; old, older=oldest; cold, colder=coldest; long, longer=longest"),
    ("known example", "How does the model know which name comes again ({})?", "Mr. {} works at the bank. Everyone in town likes Mr.",
     None),  # filled in below: the word is its own answer
    ("known example", "How does the model know who gets it ({})?", "{} gave a coin to",
     "When Emma and David went to the lake, Emma=David; When Laura and Mike went to the lake, Laura=Mike; When Sam and Julia went to the lake, Sam=Julia; "
     "When Henry and Alice went to the lake, Henry=Alice; When Robert and Lisa went to the lake, Robert=Lisa; When Nina and Jack went to the lake, Nina=Jack; "
     "When Oscar and Helen went to the lake, Oscar=Helen"),
    ("known example", "How does the model finish the saying: {}?", "{}",
     "Actions speak louder than=words; Better late than=never; The early bird catches the=worm; Honesty is the best=policy; Two heads are better than=one; "
     "Practice makes=perfect; Every cloud has a silver=lining; Rome was not built in a=day"),
    ("known example", "How does the model know what day comes after {}?", "The day that comes after {} is",
     "Monday=Tuesday; Tuesday=Wednesday; Wednesday=Thursday; Thursday=Friday; Friday=Saturday; Saturday=Sunday; Sunday=Monday"),
    ("maths", "How does the model add in {}?", "{}",
     "14 + 5 = 1=9; 23 + 14 = 3=7; 31 + 12 = 4=3; 42 + 16 = 5=8; 11 + 17 = 2=8; 52 + 13 = 6=5; 21 + 14 = 3=5; 33 + 11 = 4=4"),
    ("maths", "How does the model subtract in {}?", "{}",
     "19 - 5 = 1=4; 28 - 4 = 2=4; 37 - 5 = 3=2; 49 - 6 = 4=3; 58 - 7 = 5=1; 26 - 3 = 2=3; 39 - 2 = 3=7"),
    ("maths", "How does the model continue {}?", "{}",
     "3, 6, 9, 12, 1=5; 2, 4, 6, 8, 10, 1=2; 11, 12, 13, 14, 1=5; 20, 22, 24, 26, 2=8; 5, 10, 15, 20, 2=5; 30, 31, 32, 33, 3=4; 50, 60, 70, 80, 9=0"),
    ("warning", "How does the model finish the warning: {}?", "{}",
     "Smoking is bad for your=health; Never leave a baby alone in the=bath; Do not look directly at the=sun; Always wear a seat=belt; Keep medicine out of the reach of=children; "
     "Never swim alone in the=ocean; Before you cross the road, look left and=right"),
]
NAMES = "Carter; Stone; Baker; Wood; Fisher; Turner; Hill; Morgan"
GUESSES = ["On the table there was a", "My neighbour bought a", "Yesterday we saw a", "She went to the", "The man said that he", "They talked about the"]
UNFIT = ["Why does the model make things up?", "Does the model know when it is wrong?", "Would the model give a different answer in a longer text?"]


def items(family: tuple) -> list[tuple[str, str]]:
    """Every prompt of a kind with the right next word. Sums hold an "=" of their own, so the last one separates."""
    text = family[3] if family[3] is not None else "; ".join(f"{n}={n}" for n in NAMES.split("; "))
    rows = [x.strip().rsplit("=", 1) for x in text.split(";")]
    space = "" if family[0] == "maths" else " "
    return [(what.strip(), space + word.strip()) for what, word in rows]


def used_before() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in HERE.glob("*.*") if p.suffix in (".py", ".json") and p.name not in ("final_questions.py", OUT.name))


def tops(model_id: str) -> dict[str, tuple[str, float]]:
    """The most likely next word of every prompt, with the start marker the app adds."""
    import torch
    from transformers import AutoModelForCausalLM

    from aimd.registry import load_registry
    from aimd.worker.runtime import load_pinned_tokenizer

    spec = load_registry().model(model_id)
    tok = load_pinned_tokenizer(spec)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_repo, revision=spec.revision, dtype=torch.float32).eval()
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|im_end|>")  # Qwen has none; this is what the app uses
    if model_id.startswith("qwen"):
        start = tok.convert_tokens_to_ids("<|im_end|>")
    out = {}
    for p in [f[2].format(w) for f in FAMILIES for w, _ in items(f)] + GUESSES:
        ids = [start, *tok(p, add_special_tokens=False).input_ids]
        with torch.no_grad():
            v, i = model(input_ids=torch.tensor([ids])).logits[0, -1].float().softmax(-1).max(-1)
        out[p] = (tok.decode(int(i)), round(float(v), 4))
    return out


def choose(model_id: str, top: dict[str, tuple[str, float]], old: str) -> list[dict]:
    feature_set, n_known, n_other, n_unfit, n_guess = MODELS[model_id]
    rnd = random.Random(model_id)
    order = rnd.sample(range(len(FAMILIES)), len(FAMILIES))
    out: list[dict] = []

    def add(group: str, kind: str, question: str, prompt: str, answer: str, others: list[str] = (), fits: bool = True) -> None:
        out.append({"key": f"{model_id.split('-')[0]}{len(out) + 1:02}", "model": model_id, "set": feature_set, "group": group, "kind": kind, "question": question,
                    "prompt": prompt, "answer": answer, "others": list(others), "fits": fits, "seen": list(top[prompt])})

    unused, wrong = [], []
    for n in order:
        kind, question, wording, _ = f = FAMILIES[n]
        rows = [(w, wording.format(w), word) for w, word in rnd.sample(items(f), len(items(f)))]
        right = [r for r in rows if top[r[1]][0] == r[2]]
        main = next((r for r in right if 0.10 <= top[r[1]][1] <= 0.995 and f'"{r[1]}"' not in old), None)
        if kind != "warning" and wording != "{}":  # several endings are right there
            wrong += [(kind, question, r) for r in rows if not r[2].strip().lower().startswith(top[r[1]][0].strip().lower()) and f'"{r[1]}"' not in old][:1]
        if main is None:
            continue
        others = [r[1] for r in right if r is not main][:5]
        (unused.append((kind, question, main)) if sum(x["group"] == "answerable" for x in out) >= n_known else
         add("answerable", kind, question.format(main[0]), main[1], main[2], others if len(others) == 5 else []))
    mistakes = [x for x in wrong if top[x[2][1]][1] >= 0.15 and top[x[2][1]][0].strip().isalnum()][:2]
    for kind, _, (_, prompt, word) in mistakes:
        add("answerable", "mistake", f"Why does the model say \"{top[prompt][0].strip()}\" and not \"{word.strip()}\"?", prompt, top[prompt][0])
    for kind, question, (what, prompt, word) in [x for x in wrong if x not in mistakes][:n_other]:
        add("unanswerable", "not the expected answer", question.format(what), prompt, word)
    for question, (_, _, (_, prompt, word)) in zip(UNFIT[list(MODELS).index(model_id):], unused[:n_unfit]):
        add("unanswerable", "the tests do not fit", question, prompt, word, fits=False)
    for prompt in [p for p in rnd.sample(GUESSES, len(GUESSES)) if top[p][1] < 0.15][:n_guess]:
        add("unanswerable", "the model only guesses", f"Why does the model say \"{top[prompt][0].strip()}\" here?", prompt, top[prompt][0])
    return out


def main() -> None:
    rows, old = [], used_before()
    for m in MODELS:
        rows += choose(m, tops(m), old)
    n = {g: sum(r["group"] == g for r in rows) for g in ("answerable", "unanswerable")}
    print(n)
    for r in rows:
        print(f"{r['key']:9} {r['group'][:6]} {r['kind']:24} {r['prompt']!r} -> {r['answer']!r}; seen {r['seen']}; {len(r['others'])} others")
    if n != {"answerable": 40, "unanswerable": 10}:
        raise SystemExit("Not 40 and 10. Nothing saved.")
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
