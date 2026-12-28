#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT}/stage1/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "First copy stage1/.env.example to stage1/.env and set HF_TOKEN." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"
if [[ -z "${HF_TOKEN:-}" || "${HF_TOKEN}" == "hf_REPLACE_WITH_YOUR_READ_TOKEN" ]]; then
  echo 'Set HF_TOKEN in stage1/.env to a Hugging Face read token.' >&2
  exit 2
fi
if ! command -v git >/dev/null 2>&1; then
  echo 'Git is required. Install Git, then rerun this script.' >&2
  exit 2
fi

VENV="${ROOT}/stage1/.venv-download"
if [[ ! -x "${VENV}/bin/python" ]]; then
  python3 -m venv "${VENV}"
fi
"${VENV}/bin/python" -m pip install --upgrade pip huggingface_hub
export HF_TOKEN

REPO_DIR="${ROOT}/third_party/stage1"
mkdir -p "${REPO_DIR}"
REPOS=(
  "InternNav https://github.com/InternRobotics/InternNav.git"
  "StreamVLN https://github.com/InternRobotics/StreamVLN.git"
  "TIC-VLA https://github.com/ucla-mobility/TIC-VLA.git"
)
for entry in "${REPOS[@]}"; do
  read -r name url <<<"${entry}"
  if [[ -d "${REPO_DIR}/${name}/.git" ]]; then
    echo "Source already exists; leaving it unchanged: ${name}"
  else
    git clone --recurse-submodules "${url}" "${REPO_DIR}/${name}"
  fi
done

ASSET_DIR="${ROOT}/${STAGE1_ASSET_DIR:-data/raw/stage1}"
mkdir -p "${ASSET_DIR}"
MANIFEST="${ASSET_DIR}/stage1_download_manifest.txt"
{
  echo "downloaded_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "InternNav=$(git -C "${REPO_DIR}/InternNav" rev-parse HEAD)"
  echo "StreamVLN=$(git -C "${REPO_DIR}/StreamVLN" rev-parse HEAD)"
  echo "TIC-VLA=$(git -C "${REPO_DIR}/TIC-VLA" rev-parse HEAD)"
} > "${MANIFEST}"

# Files already complete locally (same size as on Hugging Face) are skipped.
fetch() {
  local type="$1" repo="$2" revision="$3" name="$4"
  shift 4
  "${VENV}/bin/python" "${ROOT}/stage1/scripts/fetch_hf.py" --type "${type}" --repo "${repo}" \
    --revision "${revision}" --dest "${ASSET_DIR}/${name}" --label "${name}" --manifest "${MANIFEST}" "$@"
}

# Models: always every file.
TICVLA_CKPT="TIC-VLA-model.ckpt,README.md,.gitattributes"
fetch model InternRobotics/InternVLA-N1-DualVLN "${REV_INTERNVLA:-}" internvla_n1_dualvln
fetch model mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3 "${REV_STREAMVLN:-}" streamvln
fetch dataset handsomeYun/TIC-VLA "${REV_TICVLA:-}" tic_vla_release --include "${TICVLA_CKPT}"
fetch model OpenGVLab/InternVL3-1B "${REV_INTERNVL_BASE:-}" internvl3_1b

# TIC-VLA training data (~536 GB of zips). Empty TICVLA_DATA_INCLUDE/TICVLA_DATA_MAX_GB = everything.
fetch dataset handsomeYun/TIC-VLA "${REV_TICVLA:-}" tic_vla_release --exclude "${TICVLA_CKPT}" \
  --include "${TICVLA_DATA_INCLUDE:-}" --max-gb "${TICVLA_DATA_MAX_GB:-}"
echo "Downloads finished. Code: ${REPO_DIR}; assets: ${ASSET_DIR}; manifest: ${MANIFEST}"
echo 'Next: follow stage1/README.md to create isolated model environments and run upstream smoke evaluations.'

