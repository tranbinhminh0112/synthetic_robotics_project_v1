#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${ROOT}/third_party/stage1"
mkdir -p "${DEST}"
REPOS=(
  "InternNav https://github.com/InternRobotics/InternNav.git"
  "StreamVLN https://github.com/InternRobotics/StreamVLN.git"
  "TIC-VLA https://github.com/ucla-mobility/TIC-VLA.git"
)
for entry in "${REPOS[@]}"; do
  read -r name url <<<"${entry}"
  if [[ -d "${DEST}/${name}/.git" ]]; then
    echo "Already present: ${name} (left unchanged)"
  else
    git clone --recurse-submodules "${url}" "${DEST}/${name}"
  fi
done
echo "Stage 1 repositories cloned under ${DEST}; pin commits before benchmarking."

