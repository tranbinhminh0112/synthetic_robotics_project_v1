#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TIC_REPO="${ROOT}/third_party/stage1/TIC-VLA"
source "${TIC_REPO}/.env.testing"

[[ -x "${ISAAC_SIM_PYTHON}" ]] || { echo "Isaac Sim Python missing: ${ISAAC_SIM_PYTHON}" >&2; exit 2; }
[[ -d "${TICVLA_BASE_MODEL_PATH}" ]] || { echo "TIC-VLA base model missing: ${TICVLA_BASE_MODEL_PATH}" >&2; exit 2; }
[[ -f "${TICVLA_CHECKPOINT_PATH}" ]] || { echo "TIC-VLA checkpoint missing: ${TICVLA_CHECKPOINT_PATH}" >&2; exit 2; }
[[ -f "${TICVLA_DYNANAV_ROOT}/assets/office.usd" ]] || { echo "DynaNav office scene missing" >&2; exit 2; }

# Isaac Sim maintains its own GPU enumeration; masking CUDA devices can desync
# its CUDA and Omniverse device indices (and is explicitly discouraged by Kit).
unset CUDA_VISIBLE_DEVICES
export DYNANAV_HEADLESS="${DYNANAV_HEADLESS:-1}"
ISAAC_ENV=(env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u CONDA_PROMPT_MODIFIER)
"${ISAAC_ENV[@]}" "${ISAAC_SIM_PYTHON}" -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot access an NVIDIA GPU"; print(torch.cuda.get_device_name(0))'
cd "${TICVLA_DYNANAV_ROOT}"
RUN_ID="${TICVLA_RUN_ID:-office_sample_$(date +%Y%m%d_%H%M%S)}"
"${ISAAC_ENV[@]}" "${ISAAC_SIM_PYTHON}" benchmark.py \
  -c "${ROOT}/stage1/configs/ticvla_office_sample.yaml" \
  --navigation_method ticvla \
  --run_id "${RUN_ID}"

RESULT_JSON="${TICVLA_DYNANAV_ROOT}/benchmark_results/${RUN_ID}/ticvla_office_sample_results_latest.json"
[[ -s "${RESULT_JSON}" ]] || {
  echo "DynaNav exited without writing its result file: ${RESULT_JSON}" >&2
  exit 3
}
python3 - "${RESULT_JSON}" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    result = json.load(f)
episodes = result.get("episodes", [])
errors = [(e.get("episode", "?"), e.get("error")) for e in episodes if e.get("error")]
if len(episodes) != result.get("total_episodes") or errors:
    raise SystemExit(f"DynaNav did not complete every episode cleanly: {errors or 'episode results missing'}")
print(f"DynaNav smoke completed: {len(episodes)} episode result(s), SR={result.get('success_rate_percent', 0)}%")
print(f"Results: {path}")
PY
