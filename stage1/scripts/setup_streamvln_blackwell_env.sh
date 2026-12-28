#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniforge3}"
CONDA_BIN="${CONDA_ROOT}/bin/conda"
SOURCE_PREFIX="${STREAMVLN_SOURCE_PREFIX:-${ROOT}/stage1/envs/streamvln-locked}"
TARGET_PREFIX="${STREAMVLN_ENV_PREFIX:-${ROOT}/stage1/envs/streamvln-blackwell}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${ROOT}/stage1/cache/conda/pkgs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/stage1/cache}"
mkdir -p "${CONDA_PKGS_DIRS}" "${XDG_CACHE_HOME}"

[[ -x "${CONDA_BIN}" ]] || { echo "Conda not found: ${CONDA_BIN}" >&2; exit 2; }
[[ -x "${SOURCE_PREFIX}/bin/python" ]] || {
  echo "Base StreamVLN environment missing: ${SOURCE_PREFIX}" >&2
  echo "First run stage1/scripts/install_streamvln_offline_env.sh" >&2
  exit 2
}

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
if [[ ! -x "${TARGET_PREFIX}/bin/python" ]]; then
  if [[ -e "${TARGET_PREFIX}" ]] && find "${TARGET_PREFIX}" -mindepth 1 -print -quit | grep -q .; then
    echo "Incomplete target environment exists: ${TARGET_PREFIX}" >&2
    echo "Move it aside before retrying; this script will not delete it." >&2
    exit 2
  fi
  "${CONDA_BIN}" create --prefix "${TARGET_PREFIX}" --clone "${SOURCE_PREFIX}" -y
fi

# PyTorch 2.1/cu121 in the offline bundle has no sm_120 kernel images. Upgrade
# only the clone, preserving the original reproducible T5 environment.
"${TARGET_PREFIX}/bin/python" -m pip install \
  torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
"${TARGET_PREFIX}/bin/python" -m pip install protobuf==3.20.1 tensorboard==2.8.0

"${TARGET_PREFIX}/bin/python" - <<'PY'
import torch
import habitat
import habitat_sim
assert torch.cuda.is_available(), "CUDA is unavailable; run this setup from a shell with GPU device access"
x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
y = x @ x
assert torch.isfinite(y).all().item()
assert torch.cuda.get_device_capability(0) == (12, 0), torch.cuda.get_device_capability(0)
print(f"StreamVLN Blackwell env ready | torch={torch.__version__} | GPU={torch.cuda.get_device_name(0)}")
print(f"Habitat-Sim={habitat_sim.__version__} | Habitat-Lab={habitat.__file__}")
PY

echo "Activate with: source ${CONDA_ROOT}/etc/profile.d/conda.sh && conda activate \"${TARGET_PREFIX}\""
