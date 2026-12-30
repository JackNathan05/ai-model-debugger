# AI Model Debugger

An interactive environment for looking inside language models: run a prompt, inspect its
activations, explore interpretable features, build attribution graphs, and test what you find
with interventions.

It is built on [circuit-tracer](https://github.com/safety-research/circuit-tracer) and
transcoders. The development model is Qwen3 0.6B with the `qwen3-0.6b-plt-lowl0` per-layer
transcoders, which fit on a 6 GB GPU. Gemma 3 270M and 1B, Llama 3.2 1B and Gemma 2 2B also passed the
app's checks; other models are refused (see [ADR-001](PRD_and_Documentation/ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)).

**Status:** early, version 0.8.0. Level 1 (manual investigations) and Level 2 (investigations the app runs itself) of the
[PRD](PRD_and_Documentation/PRD.md) are done. Level 3 (more models, comparisons, own features) is built and tested. Nobody other than the author has tested it yet, so there is no version 1.0. Progress is tracked in the
[PRD checklist](PRD_and_Documentation/PRD%20Checklist.md). A worked example, tracing how the
model answers "the currency of the country containing Tokyo is the" with " yen", is in
[PoC Demo Tokyo to Yen](PRD_and_Documentation/Research/PoC%20Demo%20Tokyo%20to%20Yen.md).

## What it does

- **Run prompts** and see the output, tokens and next-token probabilities. Every run is saved
  as an experiment with the exact model and transcoder revisions.
- **Activation inspector:** the strongest transcoder features at each token and layer.
- **Feature explorer:** each feature's top example texts from a reference corpus, how often it
  fires, and an optional plain-language description written by Claude.
- **Attribution graphs:** which features and tokens drive a chosen output token, with pruning,
  filtering and on-demand loading of hidden connections.
- **Circuits:** find the small set of features that carries the most influence on an output, look for
  alternatives, test it, and compare it across prompts.
- **Interventions:** suppress, scale, set or patch features, alone or in groups, and compare
  the output with the original, with matched random controls and an evidence level.
- **Suggested experiments:** the app proposes tests from a graph, each with a prediction. You approve every one
  before it runs, and the prediction is locked before the result is known.
- **Investigations:** ask a question in plain words. The app works through the steps above within fixed limits, and you approve
  the tests in small rounds. Claude can choose the tests, if you agree to what is sent. In a check with 8 questions on Qwen3 0.6B, Claude did not find more answers than the app's own ranking.
  See [how often it finds an answer](#how-often-the-app-finds-an-answer).
- **Competing explanations:** name two or three, and the app looks for tests on which they disagree. In a check it never favoured a wrong one, and seldom the right one.
- **Comparisons:** between models, and between two versions of a model. Both are started as commands; the app shows the results.
- **Feature sets:** how good each one is, and a command to train your own for a small model.
- **Research record:** write down a hypothesis and what the evidence showed.
- **Reports:** download an experiment as one web page or Markdown, or export all its data.
- **Projects:** collect the work on one question, add notes, compare investigations, and share it all as one file that
  others can open and repeat. There are no accounts, and nothing is uploaded.

Attribution edges are estimates; interventions are how you test them. See
[ADR-003](PRD_and_Documentation/ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md).

## How often the app finds an answer

**It sometimes finds one. Its main use is testing ideas and ruling them out.** The final test on 2026-12-30: 50 new questions in a row, with the app's own
ranking and limits fixed before the run ([results](experiments/results/final_test.json)):

| | Qwen3 0.6B | Gemma 3 1B | Llama 3.2 1B | All |
|---|---|---|---|---|
| Questions that ended with a feature the answer depends on, on that prompt | 7 of 13 | 5 of 14 | 7 of 13 | **19 of 40** |
| Of these, also on several other prompts | 0 | 2 | 1 | **3** |
| Questions that must not be answered, but were | 0 of 4 | 0 of 3 | 0 of 3 | **0 of 10** |

All 50 ended by themselves, in about 4 minutes each on a rented L4, and all 251 checked numbers match the raw results. Two earlier sets on Qwen3 0.6B alone, with questions picked by
hand, did better: 13 of 16 ([ADR-013](PRD_and_Documentation/ADRs/ADR-013%20Level%202%20Readiness.md)). **No person has judged whether the reports are clear or useful, or measured whether the app saves work.**

## Layout

| Path | |
|---|---|
| `src/aimd/` | Python: contracts, model registry, memory fit-check, GPU worker, API, storage, feature dictionary |
| `frontend/` | React + TypeScript UI (Vite) |
| `config/models.yaml` | Supported models and transcoder sets |
| `docker/worker/` | GPU worker image (CUDA) |
| `docs/` | API spec, CI, cloud worker and feature dictionary notes |
| `PRD_and_Documentation/` | PRD, checklist, decision records (ADRs) and research notes |
| `experiments/` | One-off measurement scripts and their small JSON results |

Further reading: [architecture](docs/architecture.md) (how the parts fit together, for
developers) and [known limitations](docs/known-limitations.md).

## Running it locally

Needs Python 3.11, Node 22 and, for real models, an NVIDIA GPU with CUDA.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r docker/worker/requirements.txt   # pinned torch (CUDA 12.6), circuit-tracer, ...
pip install -e ".[dev]"

npm --prefix frontend ci && npm --prefix frontend run build   # the web interface

python -m aimd.worker --host 127.0.0.1 --port 8001   # GPU worker
python -m aimd.api --host 127.0.0.1 --port 8000      # API + interface on http://localhost:8000
```

For UI development, `npm --prefix frontend run dev` serves a live-reloading interface on
http://localhost:5173 that talks to the same API. The [user guide](docs/user-guide.md) walks
through a first investigation.

Without a GPU, `npm --prefix frontend run dev:mock` runs the UI against built-in mock data.

Model weights and transcoders download from Hugging Face on first use. Gated models (Gemma,
Llama) need you to accept their licenses on Hugging Face and log in with your own token.

Two things can send data to Anthropic, both optional. Investigations with Claude send your question, prompts and results, after
asking you each time. Feature descriptions send a feature's example texts (public corpus text). Both go through the Claude Code CLI or the Anthropic API. See
[docs/feature-dictionary.md](docs/feature-dictionary.md).

## Tests

```bash
pytest -q                          # Python, CPU only (uses a fake runtime and a tiny model)
cd frontend && npm test && npm run build
```

CI runs both, plus a worker image build, on every push to `main` ([docs/ci.md](docs/ci.md)).

## License

[MIT](LICENSE). Models and transcoders you download have their own licenses.
