#!/bin/bash
# Asks for a Hugging Face token (hidden, or piped in), checks it can open Gemma, then starts the worker.
if sudo docker ps --format "{{.Names}}" | grep -qx aimd-worker; then echo "The worker is already running. Nothing to do."; exit 0; fi
IMG=ghcr.io/jacknathan05/aimd-worker:${AIMD_TAG:-e14ff020490bd694872281384d624b9b7d51ab4b}
printf 'Paste your Hugging Face token (nothing will show), then press Enter: '
read -rs HF_TOKEN; echo
HF_TOKEN="$(printf %s "$HF_TOKEN" | tr -cd 'A-Za-z0-9_')"
code=$(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -sL -K - -o /dev/null -w '%{http_code}' https://huggingface.co/google/gemma-2-2b/resolve/main/config.json)
if [ "$code" != 200 ]; then
  echo "Hugging Face answered $code, so this token cannot open Gemma. Nothing was started. Check the token and run this again."
  exit 1
fi
export HF_TOKEN
sudo docker rm -f aimd-worker >/dev/null 2>&1
sudo --preserve-env=HF_TOKEN docker run -d --name aimd-worker --gpus all -e HF_TOKEN \
  -v aimd-cache:/cache -v aimd-data:/app/data -p 127.0.0.1:8001:8001 "$IMG" >/dev/null && echo "Token works. The worker is starting. You can close this window."
