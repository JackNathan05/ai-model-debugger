# Continuous integration

Workflow: `.github/workflows/ci.yml`. Runs on pushes and pull requests to `main`; a newer
run on the same ref cancels the older one. The workflow token is read-only (`contents: read`).

## Jobs

| Job | When | What it does |
| --- | --- | --- |
| `python` | push + PR | Python 3.11. Installs **CPU-only** torch at the version pinned in `docker/worker/requirements.txt` (from `https://download.pytorch.org/whl/cpu`), the rest of the pinned worker deps (circuit-tracer, transformer-lens, ...), then `pip install -e ".[dev]"`, and runs `pytest -q`. `HF_HUB_OFFLINE=1` is set: no test downloads weights. |
| `frontend` | push + PR | Node 22. `npm ci`, `npm test` (vitest), `npm run build` (tsc + vite) in `frontend/`. |
| `docker` | push to `main` only | Frees runner disk space, builds `docker/worker/Dockerfile` with Buildx and the GitHub Actions layer cache, and publishes it to GHCR as `ghcr.io/jacknathan05/aimd-worker:<commit sha>` and `:latest`. This job alone gets `packages: write`. |

## What is not tested in CI

- **No GPU tests.** GitHub-hosted runners have no GPU. CI covers the contracts, API, storage,
  the worker HTTP service against `FakeRuntime`, and activation capture on a tiny random
  `HookedTransformer` on CPU. Real-model runs (Gemma 2 2B, attribution graphs on CUDA) must
  still be checked locally or on a rented GPU (see `docs/cloud-worker.md`).
- The docker job only proves the image builds; it doesn't start the worker.

## Pulling the worker image

```bash
docker pull ghcr.io/jacknathan05/aimd-worker:latest        # newest main
docker pull ghcr.io/jacknathan05/aimd-worker:<commit sha>  # exact code for a result
```

The image holds code and pinned dependencies only: no model weights, no Hugging Face token.
The package is linked to the public repository through the
`org.opencontainers.image.source` label. If it shows as private, change its visibility to
public once under the package's settings on GitHub, so a rented GPU can pull it without
logging in.
