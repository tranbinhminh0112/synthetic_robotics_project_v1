#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STREAM_REPO="${ROOT}/third_party/stage1/StreamVLN"
ENV_PREFIX="${STREAMVLN_ENV_PREFIX:-${ROOT}/stage1/envs/streamvln-blackwell}"
MODEL_DIR="${STREAMVLN_MODEL:-${ROOT}/data/raw/stage1/streamvln}"
R2R_SOURCE="${STREAMVLN_R2R:-${ROOT}/data/raw/stage1/eval/datasets/r2r/val_unseen/val_unseen.json.gz}"
SCENE_ROOT="${STREAMVLN_SCENE_ROOT:-${ROOT}/data/raw/stage1/eval/scene_datasets}"
SAMPLE_SIZE="${STREAMVLN_SAMPLE_SIZE:-5}"
SPLIT="${STREAMVLN_SPLIT:-val_unseen}"
OUTPUT_DIR="${STREAMVLN_OUTPUT:-${ROOT}/stage1/results/streamvln-${SPLIT}-sample}"
SCENE_ID="${STREAMVLN_SCENE_ID:-}"

[[ -x "${ENV_PREFIX}/bin/python" ]] || {
  echo "Environment missing. First run: ${ROOT}/stage1/scripts/install_streamvln_offline_env.sh" >&2
  exit 2
}
[[ -f "${MODEL_DIR}/config.json" ]] || { echo "Missing model checkpoint: ${MODEL_DIR}" >&2; exit 2; }
[[ -f "${R2R_SOURCE}" ]] || { echo "Missing R2R episode file: ${R2R_SOURCE}" >&2; exit 2; }
[[ -d "${SCENE_ROOT}/mp3d" ]] || {
  echo "Missing MP3D scenes at ${SCENE_ROOT}/mp3d. R2R episodes require their licensed Matterport3D scans." >&2
  exit 2
}

SAMPLE_DIR="${ROOT}/data/processed/stage1/streamvln-sample"
SAMPLE_JSON="${SAMPLE_DIR}/r2r_${SPLIT}_${SAMPLE_SIZE}.json.gz"
mkdir -p "${SAMPLE_DIR}" "${OUTPUT_DIR}"
ARGS=(--input "${R2R_SOURCE}" --output "${SAMPLE_JSON}" --episodes "${SAMPLE_SIZE}" --scene-root "${SCENE_ROOT}")
[[ -z "${SCENE_ID}" ]] || ARGS+=(--scene-id "${SCENE_ID}")
"${ENV_PREFIX}/bin/python" "${ROOT}/stage1/scripts/prepare_r2r_sample.py" "${ARGS[@]}"

export STREAMVLN_SAMPLE_EPISODES="${SAMPLE_JSON}"
export STREAMVLN_SCENE_DATASETS="${SCENE_ROOT}"
export HF_HOME="${HF_HOME:-${ROOT}/stage1/cache/huggingface}"
cd "${STREAM_REPO}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
exec "${ENV_PREFIX}/bin/python" streamvln/streamvln_eval.py \
  --model_path "${MODEL_DIR}" \
  --habitat_config_path config/vln_r2r_sample.yaml \
  --eval_split "${SPLIT}" \
  --output_path "${OUTPUT_DIR}" \
  --world_size 1 --rank 0 --gpu 0 --local_rank 0 \
  --device cuda --num_frames 8 --num_history 4
