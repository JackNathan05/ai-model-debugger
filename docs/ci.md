# Continuous integration

Workflow: `.github/workflows/ci.yml`. Runs on pushes and pull requests to `main`; a newer
run on the same ref cancels the older one. The workflow token is read-only (`contents: read`).

## Jobs

| Job | When | What it does |
| --- | --- | --- |
| `python` | push + PR | Python 3.11. Installs **CPU-only** torch at the version pinned in `docker/worker/requirements.txt` (from `https://download.pytorch.org/whl/cpu`), the rest of the pinned worker deps (circuit-tracer, transformer-lens, ...), then `pip install -e ".[dev]"`, and runs `pytest -q`. `HF_HUB_OFFLINE=1` is set: no test downloads weights. |
| `frontend` | push + PR | Node 22. `npm ci`, `npm test` (vitest), `npm run build` (tsc + vite) in `frontend/`. |
| `docker` | push to `main` only | Frees runner disk space, then builds `docker/worker/Dockerfile` with Buildx and the GitHub Actions layer cache. The image (~12 GB, CUDA torch) is **not pushed**. |

## What is not tested in CI

- **No GPU tests.** GitHub-hosted runners have no GPU. CI covers the contracts, API, storage,
  the worker HTTP service against `FakeRuntime`, and activation capture on a tiny random
  `HookedTransformer` on CPU. Real-model runs (Gemma 2 2B, attribution graphs on CUDA) must
  still be checked locally or on a rented GPU (see `docs/cloud-worker.md`).
- The docker job only proves the image builds; it doesn't start the worker.

## Enabling GHCR push later

In the `docker` job of `ci.yml`:

1. Add job permissions:
   ```yaml
   permissions:
     contents: read
     packages: write
   ```
2. Before the build step, log in:
   ```yaml
   - uses: docker/login-action@v3
     with:
       registry: ghcr.io
       username: ${{ github.actor }}
       password: ${{ secrets.GITHUB_TOKEN }}
   ```
3. In the build step set `push: true` and
   `tags: ghcr.io/${{ github.repository_owner }}/aimd-worker:${{ github.sha }}` (plus `:latest` if wanted).
   GHCR repository names must be lowercase.

The package is private by default; change its visibility in the GitHub package settings if the
rented GPU host should pull it without credentials.
