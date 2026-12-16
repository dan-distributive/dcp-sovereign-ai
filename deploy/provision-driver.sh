#!/bin/bash
# @file    provision-driver.sh
#          Worker machine, step 1 of 2 (Ubuntu 24.04 with an NVIDIA GPU): NVIDIA driver and Vulkan loader
#          (WebGPU runs on Vulkan); mesa's software Vulkan is removed so the worker cannot fall back to it.
#          Reboot afterwards, then run provision-worker.sh. For fresh GPU servers only: it pins the 570 driver
#          and removes mesa's Vulkan, so it stops if a working NVIDIA driver is already installed.
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if nvidia-smi > /dev/null 2>&1 && [ "${FORCE:-}" != 1 ]; then
  echo "an NVIDIA driver is already working ($(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1))." >&2
  echo "Skip this script: install only vulkan-tools to check WebGPU (vulkaninfo --summary). FORCE=1 overrides." >&2
  exit 1
fi
sudo -E apt-get update -qq
sudo -E apt-get install -y -qq nvidia-driver-570-server libvulkan1 vulkan-tools
sudo -E apt-get purge -y -qq mesa-vulkan-drivers || true
echo "driver installed; reboot now"
