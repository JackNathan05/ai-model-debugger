# Running the GPU Worker on a Rented Cloud GPU

**When to use this:** only for runs that can't fit on the local RTX 2060, which for now means
the reference model (Gemma 2 2B + Gemma Scope transcoders). Everything else runs locally.
See ADR-001.

**Goal:** spend billed GPU time only on experiments, not on setup or downloads.

---

## Before renting (free)

1. **Build and push the image once.** Docker isn't installed on the dev PC. Two options:
   - Install Docker Desktop, then from the repo root:
     ```
     docker build -f docker/worker/Dockerfile -t ghcr.io/<you>/aimd-worker:<git-sha> .
     docker push ghcr.io/<you>/aimd-worker:<git-sha>
     ```
   - Or let CI do it: the `docker` job already builds the image on every push to `main`;
     turning on publishing to GHCR is three small edits (see docs/ci.md). (To do.)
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

1. Pick a machine with an NVIDIA GPU, the NVIDIA container runtime, and a **persistent
   volume** (so the ~18 GB of Gemma downloads survive between rentals).
2. Run:
   ```
   docker run --rm --gpus all \
     -e HF_TOKEN=$HF_TOKEN \
     -v aimd-cache:/cache \
     -v aimd-results:/app/experiments/results \
     ghcr.io/<you>/aimd-worker:<git-sha> \
     python experiments/memory_test.py --model google/gemma-2-2b --transcoders gemma --dtype float32
   ```
   With no command, the container prints whether CUDA works and exits, which is a cheap
   first check.
3. Copy `experiments/results/*.json` (and any Parquet captures) back to your PC.
4. **Stop or delete the instance immediately.** Keep the volume if you'll rent again soon.
   Delete it if not, since storage bills too.

## Cost checklist

- [ ] Image is pre-built and pushed (no `pip install` on the clock)
- [ ] Fit-check run locally; smallest suitable GPU chosen
- [ ] All runs batched into one script or session
- [ ] Persistent cache volume reused, not re-downloading 18 GB
- [ ] Instance stopped as soon as results are copied off

## Not verified yet

This image has **not been built or run**: Docker isn't installed on the dev PC. Do the
first build before the first rental, so any build errors are fixed for free.
