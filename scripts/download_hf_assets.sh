#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT}/configs/downloads.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing ${ENV_FILE}; copy configs/downloads.env.example and configure authorized IDs." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"
DATA_ROOT="${DATA_ROOT:-data/raw}"
mkdir -p "${ROOT}/${DATA_ROOT}/models" "${ROOT}/${DATA_ROOT}/datasets"
if ! command -v hf >/dev/null 2>&1; then
  echo 'Install huggingface_hub CLI in a suitable environment (pip install -U huggingface_hub).' >&2
  exit 2
fi

download_list() {
  local kind="$1" ids="$2" target="$3" id
  for id in ${ids}; do
    [[ -n "${id}" ]] || continue
    echo "Downloading ${kind}: ${id}"
    hf download "${id}" --repo-type "${kind}" --local-dir "${target}/${id//\//__}"
  done
}
download_list model "${HF_MODEL_IDS:-}" "${ROOT}/${DATA_ROOT}/models"
download_list dataset "${HF_DATASET_IDS:-}" "${ROOT}/${DATA_ROOT}/datasets"
echo 'Downloads complete. Record revisions and licenses in the project manifests.'

