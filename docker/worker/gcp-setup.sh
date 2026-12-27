#!/bin/bash
# Google Cloud L4 VM, Ubuntu 24.04: NVIDIA driver, Docker, GPU support and the worker image.
# Run it twice. The driver installer first updates the system and restarts the VM by itself.
set -e
IMG=ghcr.io/jacknathan05/aimd-worker:${AIMD_TAG:-e14ff020490bd694872281384d624b9b7d51ab4b}
export DEBIAN_FRONTEND=noninteractive
APT="sudo apt-get -o DPkg::Lock::Timeout=300"
if ! nvidia-smi >/dev/null 2>&1; then
  curl -fsSL https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz -o cuda_installer.pyz
  sudo python3 cuda_installer.pyz install_driver
  if ! nvidia-smi >/dev/null 2>&1; then
    echo "The VM is restarting. Wait a minute, then run this script again."
    exit 0
  fi
fi
$APT update
$APT install -y docker.io
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
$APT update
$APT install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker pull -q "$IMG"
sudo docker run --rm --gpus all "$IMG" python -c "import torch; print('GPU in the worker image:', torch.cuda.get_device_name(0))"
echo "Setup done."
