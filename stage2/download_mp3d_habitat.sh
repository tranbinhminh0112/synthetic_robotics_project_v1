#!/usr/bin/env bash
# Download ONLY the Habitat subset of Matterport3D (mp3d_habitat.zip, ~16 GB).
#
# Two traps in upstream's download_mp.py, both handled here:
#   * the argument is --task_data, not --task (stage1/scripts/download_eval_assets.sh
#     had the wrong one);
#   * after the task data it prompts again and then downloads the FULL 1.3 TB
#     release. Exactly one newline is fed in: it confirms the Terms of Use, and
#     the second prompt then hits EOF so the script exits before the full
#     download starts.
#
# The Terms of Use must already have been accepted with Matterport.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${MP3D_PYTHON:-${ROOT}/envs/vln-base/bin/python}"
SCRIPT="${MP3D_SCRIPT:-${ROOT}/stage2/download_mp_py3.py}"
OUT="${MP3D_OUT:-${ROOT}/data/raw/stage1/eval/_downloads/mp3d_raw}"
DEST="${MP3D_DEST:-${ROOT}/data/raw/stage1/eval/scene_datasets/mp3d}"

mkdir -p "${OUT}"
ZIP="${OUT}/v1/tasks/mp3d_habitat.zip"

if [[ -f "${DEST}/.done" ]]; then
  echo "== mp3d already extracted at ${DEST}, nothing to do"; exit 0
fi

if [[ ! -f "${ZIP}" ]]; then
  echo "== downloading mp3d_habitat.zip (~16 GB) into ${OUT}"
  printf '\n' | "${PY}" "${SCRIPT}" -o "${OUT}" --task_data habitat || true
fi

[[ -f "${ZIP}" ]] || { echo "ERROR: ${ZIP} missing after download" >&2; exit 1; }
echo "== downloaded: $(du -h "${ZIP}" | cut -f1)"

echo "== extracting into ${DEST}"
mkdir -p "${DEST}"
unzip -q -o "${ZIP}" -d "${DEST}"
# The zip nests the scenes one level down; flatten if so.
if [[ -d "${DEST}/mp3d" ]]; then
  shopt -s dotglob && mv "${DEST}/mp3d/"* "${DEST}/" && rmdir "${DEST}/mp3d"
fi
touch "${DEST}/.done"
echo "== done: $(find "${DEST}" -maxdepth 1 -mindepth 1 -type d | wc -l) scenes at ${DEST}"
