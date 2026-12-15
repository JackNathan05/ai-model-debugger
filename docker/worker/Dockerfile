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

# Dependencies first so code changes don't invalidate the (large) torch layer.
COPY docker/worker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY experiments ./experiments
RUN pip install --no-deps -e .

# Unprivileged user; /cache and /app/experiments/results are expected to be mounted volumes.
RUN useradd --create-home --uid 1000 worker \
 && mkdir -p /cache /app/experiments/results \
 && chown -R worker:worker /cache /app
USER worker

VOLUME ["/cache", "/app/experiments/results"]

# Sanity check on start: prints GPU and versions. Override CMD to run an experiment.
CMD ["python", "-c", "import torch, circuit_tracer; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"]
