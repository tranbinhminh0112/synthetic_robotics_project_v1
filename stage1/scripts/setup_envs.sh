#!/usr/bin/env bash
# Create the three Stage 1 conda environments with a Blackwell-compatible PyTorch (CUDA 12.8).
# Usage: ./stage1/scripts/setup_envs.sh [internnav] [streamvln] [tic-vla]   (default: all)
# Upstream torch/triton/flash-attn pins are stripped because the pinned builds (cu118, torch 2.1)
# have no sm_120 kernels. A finished env is skipped; delete its marker to redo it:
#   rm ~/miniforge3/envs/<env>/.stage1_setup_done
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_DIR="${ROOT}/third_party/stage1"
LOG_DIR="${ROOT}/stage1/logs"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniforge3}"
ISAAC_SIM_PYTHON="${ISAAC_SIM_PYTHON:-${HOME}/isaacsim/python.sh}"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
# Lines removed from upstream requirement files (installed separately or incompatible).
STRIP='^(torch|torchvision|torchaudio|torch-scatter|triton|flash[_-]attn|sympy|xformers|deepspeed)([=<>~ ]|$)'
mkdir -p "${LOG_DIR}"

if [[ ! -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
  echo "conda not found at ${CONDA_ROOT}. Run ./stage1/scripts/download_eval_assets.sh first (DL_MINIFORGE=1)." >&2
  exit 2
fi
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
grep -q "conda initialize" "${HOME}/.bashrc" 2>/dev/null || "${CONDA_ROOT}/bin/conda" init bash >/dev/null

env_exists() { [[ -d "${CONDA_ROOT}/envs/$1" ]]; }
is_done() { [[ -f "${CONDA_ROOT}/envs/$1/.stage1_setup_done" ]]; }
activate() { set +u; conda activate "$1"; set -u; }
filtered() { grep -vEi "${STRIP}" "$1" | grep -vE '^\s*(#|$)'; }
check_gpu() {
  python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available"
x = torch.ones(1024, device="cuda") * 2
print(f"torch {torch.__version__} | {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))} | GPU op OK: {x.sum().item() == 2048}")
EOF
}
try_flash_attn() {
  # Optional: prebuilt wheels may not exist for this torch/GPU; models fall back to sdpa/eager.
  pip install flash-attn --no-build-isolation || echo "WARNING: flash-attn not installed (optional for inference)"
}

setup_internnav() {
  local env=internnav-vln src="${REPO_DIR}/InternNav"
  env_exists "${env}" || conda create -n "${env}" python=3.10 libxcb -y || return 1
  activate "${env}"
  pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "${TORCH_INDEX}" || return 1
  local req; req="$(mktemp)"
  { filtered "${src}/requirements/core_requirements.txt"; filtered "${src}/requirements/model_requirements.txt"; } > "${req}"
  pip install -r "${req}" || return 1
  pip install -e "${src}" --no-deps --no-build-isolation || return 1
  try_flash_attn
  check_gpu || return 1
}

setup_streamvln() {
  local env=streamvln src="${REPO_DIR}/StreamVLN" hab="${REPO_DIR}/habitat-lab-v0.2.4"
  [[ -d "${hab}" ]] || { echo "Missing ${hab}; run download_eval_assets.sh (DL_HABITAT_LAB=1)." >&2; return 1; }
  env_exists "${env}" || conda create -n "${env}" python=3.9 -y || return 1
  activate "${env}"
  conda install habitat-sim==0.2.4 withbullet headless -c conda-forge -c aihabitat -y || return 1
  pip install -e "${hab}/habitat-lab" -e "${hab}/habitat-baselines" || return 1
  pip install torch==2.7.1 torchvision==0.22.1 --index-url "${TORCH_INDEX}" || return 1
  local req; req="$(mktemp)"
  filtered "${src}/requirements.txt" > "${req}"
  pip install -r "${req}" || return 1
  pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html \
    || echo "WARNING: torch-scatter wheel not found; build from source if StreamVLN needs it"
  pip install deepspeed || echo "WARNING: deepspeed not installed (only needed for training)"
  try_flash_attn
  python -c "import habitat_sim, habitat; print('habitat-sim', habitat_sim.__version__)" || return 1
  check_gpu || return 1
}

setup_ticvla() {
  local env=tic-vla src="${REPO_DIR}/TIC-VLA"
  env_exists "${env}" || conda env create -f "${src}/tic-vla.yaml" || return 1
  activate "${env}"
  pip install -r "${src}/requirements-train.txt" || return 1  # torch 2.8.0+cu128 (supports Blackwell)
  pip install -e "${src}" || return 1
  check_gpu || return 1
  if [[ -x "${ISAAC_SIM_PYTHON}" ]]; then
    "${ISAAC_SIM_PYTHON}" -m pip install -r "${src}/requirements-test.txt" || return 1
    "${ISAAC_SIM_PYTHON}" -c "from isaacsim import SimulationApp; print('Isaac Sim ready')" || return 1
  else
    echo "WARNING: Isaac Sim not found at ${ISAAC_SIM_PYTHON}; DynaNav deps skipped. Rerun after installing it."
    return 3
  fi
}

TARGETS=("$@")
[[ ${#TARGETS[@]} -gt 0 ]] || TARGETS=(internnav streamvln tic-vla)
declare -A RESULT
for t in "${TARGETS[@]}"; do
  case "${t}" in
    internnav) env=internnav-vln; fn=setup_internnav ;;
    streamvln) env=streamvln; fn=setup_streamvln ;;
    tic-vla) env=tic-vla; fn=setup_ticvla ;;
    *) echo "Unknown target: ${t} (use internnav, streamvln, tic-vla)" >&2; exit 2 ;;
  esac
  if is_done "${env}"; then RESULT[$t]="OK (already set up, skipped)"; continue; fi
  log="${LOG_DIR}/setup_${env}.log"
  echo "===== ${env} (log: ${log#"${ROOT}/"})"
  ( set -o pipefail; "${fn}" ) 2>&1 | tee "${log}"
  rc=${PIPESTATUS[0]}
  case ${rc} in
    0) touch "${CONDA_ROOT}/envs/${env}/.stage1_setup_done"; RESULT[$t]="OK" ;;
    3) RESULT[$t]="PARTIAL (conda env OK; rerun after Isaac Sim is installed)" ;;
    *) RESULT[$t]="FAILED (see ${log#"${ROOT}/"})" ;;
  esac
  set +u; conda deactivate 2>/dev/null; set -u
done

echo "===== Summary"
for t in "${TARGETS[@]}"; do printf '  %-10s %s\n' "${t}" "${RESULT[$t]}"; done
echo "Activate with: conda activate internnav-vln | streamvln | tic-vla  (open a new terminal first)"
