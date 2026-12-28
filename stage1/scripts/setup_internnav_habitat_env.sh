#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniforge3}"
CONDA_BIN="${CONDA_ROOT}/bin/conda"
SOURCE_PREFIX="${STREAMVLN_ENV_PREFIX:-${ROOT}/stage1/envs/streamvln-blackwell}"
ENV_PREFIX="${INTERNNAV_HABITAT_ENV_PREFIX:-${ROOT}/stage1/envs/internnav-habitat}"
SRC="${ROOT}/third_party/stage1/InternNav"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${ROOT}/stage1/cache/conda/pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${ROOT}/stage1/cache/pip}"
mkdir -p "${CONDA_PKGS_DIRS}" "${PIP_CACHE_DIR}"

[[ -x "${CONDA_BIN}" && -x "${SOURCE_PREFIX}/bin/python" ]] || {
  echo "Need Conda and stage1/envs/streamvln-blackwell; set up StreamVLN Blackwell env first." >&2
  exit 2
}
[[ -f "${SRC}/requirements/internvla_n1.txt" ]] || { echo "InternNav source missing: ${SRC}" >&2; exit 2; }

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  if [[ -e "${ENV_PREFIX}" ]] && find "${ENV_PREFIX}" -mindepth 1 -print -quit | grep -q .; then
    echo "Incomplete environment exists: ${ENV_PREFIX}; refusing to overwrite it." >&2
    exit 2
  fi
  "${CONDA_BIN}" create --prefix "${ENV_PREFIX}" --clone "${SOURCE_PREFIX}" -y
fi

# Keep this evaluator stack isolated from StreamVLN. Habitat-Sim 0.2.4 is
# already installed in the cloned Python 3.9 env; SDPA avoids a py39 FlashAttn build.
"${ENV_PREFIX}/bin/python" -m pip install --upgrade 'setuptools<81'
REQ_FILE="$(mktemp)"
trap 'rm -f "${REQ_FILE}"' EXIT
{ cat "${SRC}/requirements/core_requirements.txt"; cat "${SRC}/requirements/internvla_n1.txt"; } \
  | grep -vEi '^(torch|torchvision|torchaudio|flash[_-]attn|triton|sympy)([=<>~ @ ]|$)' \
  | grep -vE '^\s*(#|$)' > "${REQ_FILE}"
"${ENV_PREFIX}/bin/python" -m pip install -r "${REQ_FILE}"
# StreamVLN's training-only datasets==2.16.1 pins old fsspec. Keep this cloned
# InternNav runtime clean with a datasets release compatible with InternNav's
# newer core requirement for fsspec.
"${ENV_PREFIX}/bin/python" -m pip install 'datasets>=3,<4'
"${ENV_PREFIX}/bin/python" -m pip install --no-deps --no-build-isolation -e "${SRC}"

"${ENV_PREFIX}/bin/python" - <<'PY'
import torch, habitat, habitat_sim, habitat_baselines, transformers
assert torch.cuda.is_available(), "Run this setup from a shell with NVIDIA GPU access"
assert torch.cuda.get_device_capability(0) == (12, 0), torch.cuda.get_device_capability(0)
print(f"InternNav + Habitat ready | torch={torch.__version__} | transformers={transformers.__version__}")
print(f"GPU={torch.cuda.get_device_name(0)} | Habitat-Sim={habitat_sim.__version__} | Habitat-Lab={habitat.__file__}")
PY

echo "Use INTERNNAV_ATTN_IMPLEMENTATION=sdpa with ${ENV_PREFIX}/bin/python"
