#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniforge3}"
CONDA_BIN="${CONDA_ROOT}/bin/conda"
ENV_PREFIX="${ISAACSIM_ENV_PREFIX:-${ROOT}/stage1/envs/isaacsim-5.1}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${ROOT}/stage1/cache/conda/pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${ROOT}/stage1/cache/pip}"
mkdir -p "${CONDA_PKGS_DIRS}" "${PIP_CACHE_DIR}"

[[ -x "${CONDA_BIN}" ]] || { echo "Conda not found: ${CONDA_BIN}" >&2; exit 2; }
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  if [[ -e "${ENV_PREFIX}" ]] && find "${ENV_PREFIX}" -mindepth 1 -print -quit | grep -q .; then
    echo "Incomplete environment exists: ${ENV_PREFIX}; refusing to overwrite it." >&2
    exit 2
  fi
  "${CONDA_BIN}" create --prefix "${ENV_PREFIX}" python=3.11 pip -y
fi

"${ENV_PREFIX}/bin/python" -m pip install --upgrade pip
"${ENV_PREFIX}/bin/python" -m pip install 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com

"${ENV_PREFIX}/bin/python" - <<'PY'
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": 0, "multi_gpu": False})
print("Isaac Sim 5.1 SimulationApp started")
app.close()
print("Isaac Sim 5.1 SimulationApp closed cleanly")
PY

echo "Isaac Sim environment ready: ${ENV_PREFIX}"
