#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ROOT}/stage1/configs/downloads.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Copy stage1/configs/downloads.env.example to stage1/configs/downloads.env and review IDs first." >&2
  exit 2
fi
PY="${ROOT}/stage1/.venv-download/bin/python"
[[ -x "${PY}" ]] || PY=python3
if ! "${PY}" -c 'import huggingface_hub' 2>/dev/null; then
  echo "Install huggingface_hub: python -m pip install -U huggingface_hub (or run stage1/run_downloads.sh)" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"
DEST="${ROOT}/data/raw/stage1"
# Files already complete locally (same size as on Hugging Face) are skipped.
fetch() {
  local kind="$1" repo="$2" revision="$3"
  shift 3
  [[ -n "${repo}" ]] || return 0
  "${PY}" "${ROOT}/stage1/scripts/fetch_hf.py" --type "${kind}" --repo "${repo}" --revision "${revision}" \
    --dest "${DEST}/${repo//\//__}" --label "${repo}" "$@"
}
TICVLA_CKPT="TIC-VLA-model.ckpt,README.md,.gitattributes"
fetch model "${HF_MODEL_INTERNVLA:-}" "${HF_REVISION_INTERNVLA:-}"
fetch model "${HF_MODEL_STREAMVLN:-}" "${HF_REVISION_STREAMVLN:-}"
# The v1_3 weight repo omits tokenizer files required by AutoTokenizer. Fetch only
# those small files from the same upstream model family's previous pinned revision.
"${PY}" "${ROOT}/stage1/scripts/fetch_hf.py" --type model \
  --repo "mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln" --revision "1a96b9d" \
  --dest "${DEST}/streamvln" --label "StreamVLN tokenizer files" \
  --include "added_tokens.json,merges.txt,special_tokens_map.json,tokenizer.json,tokenizer_config.json,vocab.json"
fetch dataset "${HF_DATASET_TICVLA:-}" "${HF_REVISION_TICVLA:-}" --include "${TICVLA_CKPT}"
fetch model "${HF_MODEL_TICVLA_BASE:-}" "${HF_REVISION_INTERNVL_BASE:-}"
# Training data: empty TICVLA_DATA_INCLUDE/TICVLA_DATA_MAX_GB = everything (~536 GB).
fetch dataset "${HF_DATASET_TICVLA:-}" "${HF_REVISION_TICVLA:-}" --exclude "${TICVLA_CKPT}" \
  --include "${TICVLA_DATA_INCLUDE:-}" --max-gb "${TICVLA_DATA_MAX_GB:-}"
echo "Assets under ${DEST}; inspect contents and record revisions/hashes."
