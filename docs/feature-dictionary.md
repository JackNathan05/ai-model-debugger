# Feature dictionary: example texts and descriptions

Neuronpedia hosts dashboards for Gemma Scope but not for the Qwen3 0.6B development transcoders
(`qwen3-0.6b-plt-lowl0`). So we build our own: for every transcoder feature, the corpus contexts
where it fires most strongly, plus an optional plain-language description written by Claude.

A feature's details carry a warning (`flags` in the API) when its description deserves extra doubt:
`broad` if it fires on more than 1% of corpus tokens, `rare` if it fired fewer than 5 times.

## Build the example texts (local GPU, about 40 minutes, about 300 MB)

```powershell
.venv\Scripts\python.exe -m aimd.dictionary.build_examples --contexts 3000
```

- Corpus: `NeelNanda/pile-10k` at a pinned revision (licence bigscience-bloom-rail-1.0). Each
  context is the model's prefix token plus the first 63 tokens of one document.
- For each layer it runs the model to that layer, encodes the MLP input with the transcoder, and
  keeps the top 10 activations per feature, along with each feature's firing frequency.
- `--layers 0,5` rebuilds only some layers. The manifest keeps the other layers' counts.
- The output goes to `data/dictionary/<set>/<revision[:12]>/` (gitignored). `manifest.json`
  records the corpus, model and transcoder revisions and software versions (PRD 10.3).

## Describe features with Claude

Each description sends the feature's top example texts (public corpus text, never user prompts)
to Anthropic. There are two ways to reach Claude, chosen by `AIMD_LABELER`:

- `auto` (default): the Claude Code CLI if `claude` is on PATH, otherwise the Anthropic API.
- `claude-code`: runs `claude -p` with structured JSON output, no tools, no MCP servers, no
  settings files and no saved session, in an empty temporary folder. It uses the Claude account
  Claude Code is signed in with (run `claude` once and sign in), so labels count against that
  plan's usage. No API key is needed.
- `api`: the Anthropic SDK. Credentials come from `ant auth login` or `ANTHROPIC_API_KEY` in the
  terminal that starts the API or the CLI.

Then either:

- click **Describe with Claude** in a feature's details panel (Feature explorer), or
- label in bulk: `.venv\Scripts\python.exe -m aimd.dictionary.label --features 24:16259,24:148858`,
  or `--top-per-layer 5 --layers 20,24`. `--max-features` (default 50) caps how many calls one
  run makes.

Model: `claude-opus-5-5` at low effort with structured JSON output (through the API, with
server-side refusal fallback). `--backend claude-code|api` overrides `AIMD_LABELER` for the CLI. Each label is appended to `labels.jsonl` with:
the model that actually answered, which route was used (`via`), prompt version, date, confidence, token usage and the exact
examples sent (PRD 10.6). The UI shows every label as a suggestion from an external LLM, next to
the examples it came from.

## Collect a feature's firings

The dictionary holds only each feature's 10 strongest texts. The first time you describe or test a
feature, a GPU job runs the model over all 3,000 corpus texts and saves every place that feature
fires (`firings/L<layer>_<feature>.parquet`). It takes about 45 s on the RTX 2060, plus about 30 s if
the model has to be loaded. The result is refused if its firing count or maximum does not match the
dictionary, so a dry-run worker or another model revision can't add wrong data.

Firings are grouped by strength, as a share of the feature's own maximum: strong (at least 40%),
medium (10% to 40%) and faint (under 10%, never used as evidence).

Once they are collected, Claude writes descriptions from strong and medium texts plus texts where
the feature stays silent on the same token (prompt `v3`). If the GPU worker can't be reached, you
can still describe from the 10 strongest texts (prompt `v2`).

## Test a description

**Test** gives Claude only the description and up to 40 shuffled texts it was not written from: 10
strong, 10 medium, 10 silent at a random token, and 10 silent at a token the feature fires on
elsewhere. (A broad feature may fire somewhere in every text. Then the silent examples are other
words in those texts.) Claude says where the feature should fire, and the app compares that with where it does.

| Status | Rule (provisional, ADR-007) |
|---|---|
| Untested | No test has been run |
| Too few texts to test | Fewer than 5 unseen texts where it fires strongly, or where it is silent |
| Supported | Finds at least 80% of strong and 50% of medium firings, and wrongly picks at most 20% of silent texts |
| Partly supported | Misses that, but the score (balanced accuracy) is at least 0.65 |
| Not supported | Below that |

A score of 0.50 is guessing. The test tells a description from an unrelated one, but not from a
similar one, and it says nothing about what the feature causes.

## Confirm, correct or reject

Any description can be confirmed, corrected (which adds your version) or rejected, and you can write
your own. The feature is named by the newest one a person wrote or confirmed, otherwise by the newest
from Claude. A rejected description is never used as a name. All the others stay listed under **Other
descriptions** with their tests, so disagreements stay visible.

Nothing is overwritten. `labels.jsonl` holds descriptions, `checks.jsonl` tests and `reviews.jsonl`
verdicts; each only ever gains lines.

## Find features by meaning

"Find features by meaning" in the feature explorer compares your words with every description, so
"geographic locations" finds a feature described as "City name used as a physical location". Set it up
once:

```
pip install -e ".[search]"
python -m aimd.dictionary.search --download
```

This saves `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, 90 MB, pinned revision, checksum
verified) under `data/models`. It runs on the API machine's CPU, and searches are not sent anywhere.

Only features with a description can be found, whether or not they fire on your prompt. Matches below
a similarity of 0.30 are hidden. That limit is provisional: it was set on six descriptions, where
matches scored 0.36 or more and unrelated ones 0.27 or less.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/dictionary/{set}` | layers built, label count, provenance |
| GET | `/api/dictionary/{set}/features/{layer}/{feature}?examples=10` | stats, example contexts, label |
| GET | `/api/dictionary/{set}/labels?q=text` | all labels, or search by description |
| POST | `/api/dictionary/{set}/features/{layer}/{feature}/label` | describe with Claude (503 `labeler_unavailable` without credentials) |
| GET, POST | `.../features/{layer}/{feature}/firings` | status of collecting its firings (`none`, `queued`, `running`, `ready`, `failed`); POST starts it |
| POST | `.../features/{layer}/{feature}/descriptions` | write a description: `label`, `explanation`, optional `corrects` (id) |
| POST | `.../descriptions/{id}/test` | test it with Claude (409 until the firings are collected) |
| POST | `.../descriptions/{id}/review` | `verdict`: `confirmed`, `rejected` or `cleared`; optional `note` |
| GET | `/api/dictionary/{set}/search?q=` | described features close in meaning to `q`, each with `score`, its description, statistics and 3 examples; 503 `search_unavailable` until set up |
| GET | `.../features/{layer}/{feature}/related` | features whose strongest examples overlap with this one's |

The feature endpoint also returns `descriptions` (all of them, newest first, each with its latest
`check` and `review`) and `firings` (counts by strength, tokens, medium examples; `null` until
collected).
