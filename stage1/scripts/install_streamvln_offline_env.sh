#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLE="${ROOT}/stage1/offline_bundle/streamvln-linux-x86_64-py39"
TARGET="${STREAMVLN_ENV_PREFIX:-${ROOT}/stage1/envs/streamvln-locked}"
STREAM_REPO="${ROOT}/third_party/stage1/StreamVLN"
HABITAT_REPO="${ROOT}/third_party/stage1/habitat-lab-v0.2.4"

[[ -f "${BUNDLE}/streamvln-env.tar.gz" ]] || {
  echo "Missing copied T5 environment archive: ${BUNDLE}/streamvln-env.tar.gz" >&2
  exit 2
}
[[ -d "${STREAM_REPO}/.git" && -d "${HABITAT_REPO}/.git" ]] || {
  echo "Expected StreamVLN and Habitat-Lab source repositories under third_party/stage1/." >&2
  exit 2
}
if [[ ! -x "${TARGET}/bin/python" ]]; then
  if [[ -e "${TARGET}" ]] && find "${TARGET}" -mindepth 1 -print -quit | grep -q .; then
    echo "Target exists but is not a complete Python environment: ${TARGET}" >&2
    echo "Move that incomplete directory aside, then rerun this script." >&2
    exit 2
  fi
  mkdir -p "${TARGET}"
  tar -xzf "${BUNDLE}/streamvln-env.tar.gz" -C "${TARGET}"
  "${TARGET}/bin/python" "${TARGET}/bin/conda-unpack"
fi

# Use the already checked-in, pinned Habitat source directly. This avoids pip's
# legacy editable-install bootstrap, which may try to reach package indexes.
SITE_PACKAGES="$("${TARGET}/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n' \
  "${HABITAT_REPO}/habitat-lab" \
  "${HABITAT_REPO}/habitat-baselines" \
  > "${SITE_PACKAGES}/robotics_stage1_habitat.pth"

echo "StreamVLN offline environment installed at: ${TARGET}"
echo "This environment was built for Linux x86_64 / Python 3.9 / PyTorch 2.1.2+cu121."
echo "Run: ${ROOT}/stage1/scripts/run_streamvln_sample_eval.sh"
