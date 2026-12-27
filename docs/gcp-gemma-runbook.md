# Runbook: Gemma 2 2B reference run on Google Cloud

**Purpose:** run the Phase 1.6 reference experiment (Dallas → Texas → Austin on Gemma 2 2B with
Gemma Scope transcoders) on a rented Google Cloud GPU, paid for with the monthly Cloud credits
that come with a Google AI Pro or Ultra plan. It also tests the remote-worker setup
(ADR-005) end to end for the first time.

**How it works:** the worker Docker image runs on a Google Cloud VM with an NVIDIA L4 (24 GB).
Your PC runs the API and UI as usual, connected to that worker through an SSH tunnel.
Experiments, results and reports are saved on your PC; only the model runs in the cloud.

**Expected cost:** a g2-standard-8 VM (1 × L4, 8 vCPU, 32 GB RAM) costs roughly $0.85 an hour
on demand in us-central1; check the
[Compute Engine GPU pricing page](https://cloud.google.com/compute/gpus-pricing) for current
rates. The 100 GB boot disk adds a few cents a day while the VM exists. The full run should take
2–3 hours, including setup and about 15 minutes of downloads, so about $1–3, within AI Pro's $10 a month.

**Checked 2026-12-26 against Google's pages, but not yet run on a real VM.** Google's credit pages don't name GPUs as
included or excluded. After the first hour, open Billing → Reports and check that the credit is paying.

**Who does what:** you do every step that involves your Google account, billing, quota and your
Hugging Face token. Nothing here needs a password or token to be shared with anyone, Claude included.

**Memory:** the fit check estimates about 11.4 GB of GPU memory at peak for Gemma 2 2B in
float32 with lazy transcoders, so the L4's 24 GB has plenty of headroom.

---

## Part A — one-time setup (free; allow a day for quota approval)

1. **Claim the credits.** Sign in with your Google AI Pro account at https://me.developers.google.com/benefits,
   claim the Google Cloud credit and pick (or create) a billing account. It needs a card on file. Tick
   *Always use this billing account* so each month's $10 is added by itself. Each credit lasts one year. A
   family member on a shared plan can't claim it.
   **If the billing account is a Free Trial account, upgrade it to a paid account** (Billing → *Upgrade*). Free
   Trial accounts can't use GPUs or ask for GPU quota. After upgrading, anything above your credits is charged to the card.
2. **Create a project** in the [Cloud console](https://console.cloud.google.com/), e.g.
   `aimd-gpu`, and link it to the billing account that holds the credits.
3. **Set a budget alert:** Billing → *Budgets & alerts* → create a budget of $10 for this
   project with email alerts at 50%, 90% and 100%. An alert doesn't stop spending; it just warns
   you if a VM was left running.
4. **Enable the Compute Engine API** for the project: APIs & Services → Enable APIs → *Compute
   Engine API*.
5. **Request GPU quota** (new projects start at zero): IAM & Admin → *Quotas & system limits*.
   Ask for:
   - `GPUs (all regions)` = **1**
   - `NVIDIA L4 GPUs` in region **us-central1** = **1**

   Give a short reason, e.g. "Running a 2B-parameter model for interpretability research, one GPU
   for a few hours." Approval usually takes minutes to a day; you'll get an email.
6. **Install the gcloud CLI** on Windows: https://cloud.google.com/sdk/docs/install. Open a new
   PowerShell window, then run the following, signing in with the account that owns the project and choosing the
   project and the default zone `us-central1-a`:
   ```powershell
   gcloud init
   ```
7. **Hugging Face:** while signed in, accept the Gemma license at
   https://huggingface.co/google/gemma-2-2b, then create a **read** token at
   https://huggingface.co/settings/tokens. Keep it in your password manager. You'll type it
   once on the VM.

## Part B — the run (the meter runs from step 1 to step 7)

### 1. Create the VM

```powershell
gcloud compute instances create aimd-worker --zone us-central1-a --machine-type g2-standard-8 --maintenance-policy TERMINATE --image-project ubuntu-os-cloud --image-family ubuntu-2404-lts-amd64 --boot-disk-size 100GB --boot-disk-type pd-balanced --max-run-duration 4h --instance-termination-action DELETE
```
- The L4 comes with the `g2` machine type. Google's Deep Learning VM images can't be used with it, so step 3
  installs the driver on plain Ubuntu.
- **Safety net:** `--max-run-duration 4h` makes Google delete the VM after 4 hours, even if you forget it. That
  caps a run at about $3.50. The files on the VM are deleted with it.

If it reports no L4 capacity in that zone, try `us-central1-b` or `us-central1-c` (same quota region).

### 2. Connect with a tunnel to the worker port

```powershell
gcloud compute ssh aimd-worker --zone us-central1-a -- -L 8001:localhost:8001
```
This opens a shell on the VM and forwards your PC's port 8001 to the worker. Keep this window
open for the whole run. The first connection creates an SSH key; accept the defaults.

### 3. On the VM: install the driver and Docker, then start the worker

Install the NVIDIA driver, then restart the VM (5 to 10 minutes):
```bash
curl -L https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz --output cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver
sudo reboot
```
The window disconnects. Wait a minute, run the step 2 command again, then install Docker with GPU support:
```bash
nvidia-smi                                   # should list an NVIDIA L4
sudo apt-get update && sudo apt-get install -y docker.io
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
sudo docker run --rm --gpus all ubuntu nvidia-smi   # Docker can see the GPU
```
Start the worker:
```bash
read -rs HF_TOKEN && export HF_TOKEN         # paste your HF token; nothing is shown or saved to history
sudo docker run -d --name aimd-worker --gpus all \
  -e HF_TOKEN="$HF_TOKEN" \
  -v aimd-cache:/cache -v aimd-data:/app/data \
  -p 127.0.0.1:8001:8001 \
  ghcr.io/jacknathan05/aimd-worker:e14ff020490bd694872281384d624b9b7d51ab4b
sudo docker logs -f aimd-worker              # wait for "Uvicorn running", then Ctrl+C
```
- The long tag is the exact code version, so results can be traced back to it.
- If `nvidia-smi` fails after the restart, run the `install_driver` line again and restart once more.
- The worker has no authentication. `-p 127.0.0.1:8001:8001` keeps it off the internet; never
  open port 8001 in the firewall.

### 4. On your PC: start an API connected to the remote worker

In a new PowerShell window, from the repo folder:
```powershell
$env:AIMD_WORKER_URL = "http://localhost:8001"; .venv\Scripts\python -m aimd.api --port 8010
```
Port 8010 keeps it separate from any local API on 8000. Both use the same experiment database,
so the Gemma experiments also appear in the normal app later. Check the connection: open
http://127.0.0.1:8010/api/worker. It should show the L4.

### 5. Run the reference batch

In a third PowerShell window, start with Dallas only. This run also downloads Gemma (~5 GB)
and the transcoders (~8 GB) into the VM's cache, so expect 10–15 minutes:
```powershell
.venv\Scripts\python experiments\validate_level1.py --model gemma --quick --api http://127.0.0.1:8010/api
```
If that passes, run the full batch: Dallas plus the four Level 1 prompts, the determinism check
and the failure-isolation check. Expect about 30–60 minutes:
```powershell
.venv\Scripts\python experiments\validate_level1.py --model gemma --api http://127.0.0.1:8010/api
```
Results are written to `experiments/results/level1_validation_gemma-2-2b.json` (and `..._quick.json`).
While the VM is up you can also explore in the UI at http://127.0.0.1:8010.

### 6. Copy off anything wanted from the VM

Experiment records and results are already on your PC. Activation captures and full graph
files stay on the VM; copy them only if you want them, e.g.:
```powershell
gcloud compute scp --recurse aimd-worker:/var/lib/docker/volumes/aimd-data/_data .\data\gemma-remote --zone us-central1-a
```
(That path needs root on the VM. Skip this unless it's needed; the JSON results are what matter.)

### 7. Delete the VM — billing stops here

Close the SSH window, then:
```powershell
gcloud compute instances delete aimd-worker --zone us-central1-a
gcloud compute instances list
```
The second command should list nothing. Deleting also deletes the boot disk and the downloaded
weights. That's intended: keeping a stopped VM's 100 GB disk costs about $10 a month, more than
re-downloading costs.

Then tell Claude the run is done. Claude reads the results file, adds the Gemma results to
`PRD_and_Documentation/Research/Level 1 Validation.md`, and updates the Phase 1.6 checklist.

## If something goes wrong

| Symptom | What to do |
|---|---|
| `Quota 'GPUS_ALL_REGIONS' exceeded` | Quota not approved yet (Part A step 5). |
| `ZONE_RESOURCE_POOL_EXHAUSTED` | No L4 free in that zone. Try another us-central1 zone. |
| Worker log: `401` / `GatedRepoError` | The Gemma license isn't accepted for that HF account, or the token is wrong. Stop the container (`sudo docker rm -f aimd-worker`) and repeat step 3. |
| `/api/worker` on 8010 fails | The SSH tunnel window was closed, or the worker isn't up yet (`sudo docker logs aimd-worker`). |
| Out of GPU memory | Unexpected (estimate 11.4 GB of 24). Note the job message and stop; don't retry in a loop. |

Whatever happens, finish with step 7 so the VM doesn't keep billing.
