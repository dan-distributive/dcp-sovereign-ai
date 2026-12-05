#!/bin/bash
# @file    provision-driver.sh
#          Worker machine, step 1 of 2 (Ubuntu 24.04 with an NVIDIA GPU): NVIDIA driver and Vulkan loader
#          (WebGPU runs on Vulkan); mesa's software Vulkan is removed so the worker cannot fall back to it.
#          Reboot afterwards, then run provision-worker.sh.
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo -E apt-get update -qq
sudo -E apt-get install -y -qq nvidia-driver-570-server libvulkan1 vulkan-tools
sudo -E apt-get purge -y -qq mesa-vulkan-drivers || true
echo "driver installed; reboot now"
