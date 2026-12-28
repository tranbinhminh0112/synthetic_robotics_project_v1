#!/usr/bin/env bash
set -euo pipefail

INSTALL=0
[[ "${1:-}" == "--install" ]] && INSTALL=1
PACKAGES=(git git-lfs curl wget unzip rsync tmux ffmpeg build-essential cmake ninja-build pkg-config python3 python3-venv python3-pip)
printf 'Ubuntu host packages requested:\n'
printf '  %s\n' "${PACKAGES[@]}"
printf '\nROS 2, NVIDIA driver/CUDA, Docker GPU runtime, MuJoCo, Isaac Sim/Lab, and licensed assets require version-specific setup; see README.md.\n'

if (( INSTALL )); then
  if [[ "${EUID}" -ne 0 ]]; then
    echo 'Run with sudo: sudo ./scripts/setup_ubuntu_host.sh --install' >&2
    exit 2
  fi
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y "${PACKAGES[@]}"
  git lfs install
else
  echo 'Preview only. To install these Ubuntu packages, run: sudo ./scripts/setup_ubuntu_host.sh --install'
fi

