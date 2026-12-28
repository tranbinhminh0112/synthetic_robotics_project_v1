#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniforge3}"
CONDA_BIN="${CONDA_ROOT}/bin/conda"
ENV_PREFIX="${INTERNNAV_ENV_PREFIX:-${ROOT}/stage1/envs/internnav-vln}"
SRC="${ROOT}/third_party/stage1/InternNav"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
FLASH_ATTN_WHEEL_URL="${FLASH_ATTN_WHEEL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${ROOT}/stage1/cache/conda/pkgs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/stage1/cache}"
mkdir -p "${CONDA_PKGS_DIRS}" "${XDG_CACHE_HOME}"

[[ -x "${CONDA_BIN}" ]] || { echo "Conda not found: ${CONDA_BIN}" >&2; exit 2; }
[[ -f "${SRC}/requirements/core_requirements.txt" && -f "${SRC}/requirements/internvla_n1.txt" ]] || {
  echo "InternNav source/dependency files are missing under ${SRC}." >&2
  exit 2
}

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  if [[ -e "${ENV_PREFIX}" ]] && find "${ENV_PREFIX}" -mindepth 1 -print -quit | grep -q .; then
    echo "Incomplete environment directory exists: ${ENV_PREFIX}" >&2
    echo "Move it aside before retrying; the setup script will not delete it." >&2
    exit 2
  fi
  "${CONDA_BIN}" create --prefix "${ENV_PREFIX}" python=3.10 libxcb -y
fi

conda activate "${ENV_PREFIX}"
python -m pip install --upgrade pip 'setuptools<81'
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "${TORCH_INDEX}"

# Upstream's flash-attn pin targets older CUDA architectures. Keep the Blackwell
# compatible PyTorch build and let InternNav use its supported SDPA fallback.
FILTERED_REQ="$(mktemp)"
trap 'rm -f "${FILTERED_REQ}"' EXIT
{ cat "${SRC}/requirements/core_requirements.txt"; cat "${SRC}/requirements/internvla_n1.txt"; } \
  | grep -vEi '^(torch|torchvision|torchaudio|flash[_-]attn|triton|sympy)([=<>~ @ ]|$)' \
  | grep -vE '^\s*(#|$)' > "${FILTERED_REQ}"
python -m pip install -r "${FILTERED_REQ}"
python -m pip install --no-deps "${FLASH_ATTN_WHEEL_URL}"
python -m pip install -e "${SRC}" --no-deps --no-build-isolation
python "${ROOT}/stage1/scripts/fetch_hf.py" \
  --repo depth-anything/Depth-Anything-V2-Metric-Hypersim-Small \
  --type model \
  --dest "${SRC}/checkpoints" \
  --label internvla_depth_anything_v2 \
  --include depth_anything_v2_metric_hypersim_vits.pth

python - <<'PY'
import torch
import transformers
print(f"Python environment ready | torch={torch.__version__} | transformers={transformers.__version__}")
print(f"CUDA available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU={torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)}")
PY
echo "InternNav project environment: ${ENV_PREFIX}"
