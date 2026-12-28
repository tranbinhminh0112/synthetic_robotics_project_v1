#!/usr/bin/env bash
# Phase 1 end to end: render RGB-D viewpoints (internnav-habitat env), then run one
# InternVLA-N1 dual-system decision per case (internnav-vln env). See stage1/PHASE1.md.
#
#   bash stage1/scripts/run_phase1.sh                 # render (if needed) + run all cases
#   PHASE1_RERENDER=1 bash stage1/scripts/run_phase1.sh   # force re-render
#   bash stage1/scripts/run_phase1.sh --only a00_table s00_table   # extra args go to the runner
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HABITAT_PY="${INTERNNAV_HABITAT_PYTHON:-${ROOT}/stage1/envs/internnav-habitat/bin/python}"
VLN_PY="${INTERNNAV_VLN_PYTHON:-${ROOT}/stage1/envs/internnav-vln/bin/python}"
FRAMES_DIR="${ROOT}/data/processed/stage1/phase1_frames"

for py in "${HABITAT_PY}" "${VLN_PY}"; do
  [[ -x "${py}" ]] || { echo "Python env missing: ${py} (see stage1/UPSTREAM_SETUP.md)" >&2; exit 2; }
done

if [[ "${PHASE1_RERENDER:-0}" == 1 || ! -f "${FRAMES_DIR}/frames.json" ]]; then
  echo "== Step 1/2: render viewpoints -> ${FRAMES_DIR}"
  MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet "${HABITAT_PY}" "${ROOT}/stage1/scripts/phase1_render_frames.py" \
    --output-dir "${FRAMES_DIR}"
else
  echo "== Step 1/2: reuse rendered viewpoints in ${FRAMES_DIR} (PHASE1_RERENDER=1 to redo)"
fi

echo "== Step 2/2: InternVLA-N1 decisions"
HF_HOME="${HF_HOME:-${ROOT}/stage1/cache/huggingface}" HF_HUB_OFFLINE=1 \
  "${VLN_PY}" "${ROOT}/stage1/scripts/phase1_run_internvla_n1.py" "$@"
