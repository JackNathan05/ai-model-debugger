# Feature dictionary: example texts and descriptions

Neuronpedia hosts dashboards for Gemma Scope but not for the Qwen3 0.6B development transcoders
(`qwen3-0.6b-plt-lowl0`). So we build our own: for every transcoder feature, the corpus contexts
where it fires most strongly, plus an optional plain-language description written by Claude.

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
to Anthropic. Credentials are read from the environment; run one of these in the terminal that
starts the API or the CLI:

```powershell
ant auth login
```

or set `ANTHROPIC_API_KEY`. Then either:

- click **Describe with Claude** in a feature's details panel (Feature explorer), or
- label in bulk: `.venv\Scripts\python.exe -m aimd.dictionary.label --features 24:16259,24:148858`,
  or `--top-per-layer 5 --layers 20,24`. `--max-features` (default 50) caps how many calls one
  run makes.

Model: `claude-opus-5-5` at low effort with structured JSON output and server-side refusal
fallback. Each label is appended to `labels.jsonl` (the latest line for a feature wins) with:
the model that actually answered, prompt version, date, confidence, token usage and the exact
examples sent (PRD 10.6). The UI shows every label as a suggestion from an external LLM, next to
the examples it came from.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/dictionary/{set}` | layers built, label count, provenance |
| GET | `/api/dictionary/{set}/features/{layer}/{feature}?examples=10` | stats, example contexts, label |
| GET | `/api/dictionary/{set}/labels?q=text` | all labels, or search by description |
| POST | `/api/dictionary/{set}/features/{layer}/{feature}/label` | describe with Claude (503 `labeler_unavailable` without credentials) |
