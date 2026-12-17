# Running the GPU Worker on a Rented Cloud GPU

**When to use this:** only for runs that can't fit on the local RTX 2060, which for now means
the reference model (Gemma 2 2B + Gemma Scope transcoders). Everything else runs locally.
See ADR-001.

**Goal:** spend billed GPU time only on experiments, not on setup or downloads.

**Google Cloud:** for the Gemma reference run on Google Cloud credits, follow the step-by-step
[gcp-gemma-runbook.md](gcp-gemma-runbook.md). It applies this guide to one specific VM setup.

---

## Before renting (free)

1. **Build and push the image once.** Docker isn't installed on the dev PC. Two options:
   - Install Docker Desktop, then from the repo root:
     ```
     docker build -f docker/worker/Dockerfile -t ghcr.io/<you>/aimd-worker:<git-sha> .
     docker push ghcr.io/<you>/aimd-worker:<git-sha>
     ```
   - Or let CI do it (the default): every push to `main` publishes
     `ghcr.io/jacknathan05/aimd-worker:<commit sha>` and `:latest` (see docs/ci.md).
   Tag images with the git commit so every result traces back to exact code (PRD §10.3).
2. **Check the fit locally first.** `aimd.fitcheck` says how much GPU memory a configuration
   needs. Rent the smallest GPU that fits with headroom. For Gemma 2 2B in fp16 with lazy
   transcoders the estimate is ~6.8 GB, so a 16–24 GB card is plenty. Even fp32 with
   transcoders held in memory is estimated at ~15.3 GB.
3. **Batch the work.** Write down every prompt and intervention you want to run so one
   rental covers them all.
4. **Have your Hugging Face token ready** as the provider's secret or environment variable.
   Never bake it into the image.

## During the rental

1. Pick a machine with an NVIDIA GPU (16–24 GB), the NVIDIA container runtime, SSH access,
   and a **persistent volume**, so the ~18 GB of Gemma downloads survive between rentals.
2. Start the worker. The image's default command runs it on port 8001:
   ```
   docker run --rm --gpus all \
     -e HF_TOKEN=$HF_TOKEN \
     -v aimd-cache:/cache \
     -v aimd-results:/app/experiments/results \
     -p 127.0.0.1:8001:8001 \
     ghcr.io/jacknathan05/aimd-worker:<git-sha>
   ```
   - **The worker has no authentication.** Publish the port on 127.0.0.1 only, as above,
     and never open it to the internet in the provider's firewall.
   - **To run a script instead,** put the command after the image name, e.g.
     `python experiments/memory_test.py --model google/gemma-2-2b --transcoders gemma`.
3. From your PC, tunnel the port over SSH and point your local API at it:
   ```
   ssh -N -L 8001:localhost:8001 <user>@<rented-host> -p <ssh-port>
   AIMD_WORKER_URL=http://localhost:8001 python -m aimd.api --port 8000
   ```
   - Experiments, reports and results stay on your PC; only the model runs remotely.
   - Activation captures and full graph files are written on the rented machine. Copy
     anything you want to keep before stopping it.
4. **Stop or delete the instance immediately** when you are done. Keep the volume if you'll
   rent again soon; delete it if not, since storage bills too.

## Cost checklist

- [ ] Image is pre-built and pushed (no `pip install` on the clock)
- [ ] Fit-check run locally; smallest suitable GPU chosen
- [ ] All runs batched into one script or session
- [ ] Persistent cache volume reused, not re-downloading 18 GB
- [ ] Instance stopped as soon as results are copied off

## Verification status

- **Image:** built and tested in Docker on the local RTX 2060 (2026-12-15). CI publishes it on
  every push to `main`, and anyone can pull it.
- **Not yet run on a rented GPU:** the first rental is the Gemma 2 2B reference run in Phase 1.6,
  planned on Google Cloud (see gcp-gemma-runbook.md).
