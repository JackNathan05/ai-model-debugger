# AI Model Debugger

An interactive environment for looking inside language models: run a prompt, inspect its
activations, explore interpretable features, build attribution graphs, and test what you find
with interventions.

It is built on [circuit-tracer](https://github.com/safety-research/circuit-tracer) and
transcoders. The development model is Qwen3 0.6B with the `qwen3-0.6b-plt-lowl0` per-layer
transcoders, which fit on a 6 GB GPU; Gemma 2 2B with Gemma Scope is the reference model
(see [ADR-001](PRD_and_Documentation/ADRs/ADR-001%20Reference%20Model%20and%20Execution%20Architecture.md)).

**Status:** early. The proof of concept and Phases 1.1–1.3 of the
[PRD](PRD_and_Documentation/PRD.md) are done; progress is tracked in the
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
- **Interventions:** suppress, scale or set a feature and compare the output with the original.
- **Research record:** write down a hypothesis and what the evidence showed.

Attribution edges are estimates; interventions are how you test them. See
[ADR-003](PRD_and_Documentation/ADRs/ADR-003%20Attribution%20and%20Graph%20Semantics.md).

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

## Running it locally

Needs Python 3.11, Node 22 and, for real models, an NVIDIA GPU with CUDA.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r docker/worker/requirements.txt   # pinned torch (CUDA 12.6), circuit-tracer, ...
pip install -e ".[dev]"

python -m aimd.worker --host 127.0.0.1 --port 8001   # GPU worker
python -m aimd.api --host 127.0.0.1 --port 8000      # API (talks to the worker)

cd frontend && npm ci && npm run dev                  # UI on http://localhost:5173
```

Without a GPU, `npm run dev:mock` runs the UI against built-in mock data.

Model weights and transcoders download from Hugging Face on first use. Gated models (Gemma,
Llama) need you to accept their licenses on Hugging Face and log in with your own token.

Feature descriptions are optional and send a feature's example texts (public corpus text) to
Anthropic, through the Claude Code CLI or the Anthropic API. See
[docs/feature-dictionary.md](docs/feature-dictionary.md).

## Tests

```bash
pytest -q                          # Python, CPU only (uses a fake runtime and a tiny model)
cd frontend && npm test && npm run build
```

CI runs both, plus a worker image build, on every push to `main` ([docs/ci.md](docs/ci.md)).

## License

[MIT](LICENSE). Models and transcoders you download have their own licenses.
