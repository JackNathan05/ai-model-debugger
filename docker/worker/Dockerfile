# GPU worker image for rented cloud GPUs (ADR-001).
#
# Build this ahead of time and push it to a registry, so a rented machine only has to
# pull and run it: no billed time is spent installing packages.
#
# Model weights are NOT baked in: Gemma 2 2B is gated (needs your HF token) and would add
# ~18 GB to the image. Mount a persistent volume at /cache instead, so weights download
# once per volume rather than once per rental.
#
# Build (from repo root):   docker build -f docker/worker/Dockerfile -t aimd-worker:dev .
# Run:                      see docs/cloud-worker.md

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Layering keeps rebuilds cheap: torch (~10 GB with CUDA) is its own layer, keyed only on
# its version, so editing requirements.txt or the code never reinstalls it. Building this
# locally twice used ~40 GB of Docker disk (2026-12-15); prefer building it in CI.
ARG TORCH_VERSION=2.14.1+cu126
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cu126

# Everything else (requirements.txt also pins torch; pip sees it is already satisfied).
COPY docker/worker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY experiments ./experiments
RUN pip install --no-deps -e .

# Unprivileged user; /cache (HF downloads), /app/data (captures, graphs) and
# /app/experiments/results are expected to be mounted volumes.
RUN useradd --create-home --uid 1000 worker \
 && mkdir -p /cache /app/data /app/experiments/results \
 && chown -R worker:worker /cache /app
USER worker

VOLUME ["/cache", "/app/data", "/app/experiments/results"]
EXPOSE 8001

# Runs the GPU worker service (docs/api-spec.md). Pass HF_TOKEN at run time for gated
# models (never bake it into the image). Override CMD to run an experiment script.
CMD ["python", "-m", "aimd.worker", "--host", "0.0.0.0", "--port", "8001"]
