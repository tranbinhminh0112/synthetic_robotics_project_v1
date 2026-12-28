#!/usr/bin/env bash
set -euo pipefail

# Build a relocatable StreamVLN Python environment on an internet-connected
# Linux x86_64 machine. Copy the resulting bundle to the target server and run
# its INSTALL_ON_SERVER.sh there. The host NVIDIA driver is not bundled.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-${ROOT}/stage1/offline_bundle/streamvln-linux-x86_64-py39}"
STREAMVLN_COMMIT="e48f6ff7e9201d93aae003e8f64b04c00cec13bc"
HABITAT_LAB_TAG="v0.2.4"
WORK_DIR="$(mktemp -d /tmp/streamvln-offline.XXXXXX)"
ENV_PREFIX="${WORK_DIR}/env"
SOURCE_DIR="${WORK_DIR}/source"

cleanup() {
  if [[ "${KEEP_WORK_DIR:-0}" == "1" ]]; then
    echo "Kept build files in ${WORK_DIR}"
  else
    rm -rf -- "${WORK_DIR}"
  fi
}
trap cleanup EXIT

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ "$(uname -s)" == "Linux" ]] || fail "Run on Linux x86_64, not macOS or Windows."
[[ "$(uname -m)" == "x86_64" ]] || fail "This lock targets Linux x86_64."
command -v conda >/dev/null 2>&1 || fail "Install Miniforge/Conda first."
command -v git >/dev/null 2>&1 || fail "git is required."
command -v tar >/dev/null 2>&1 || fail "tar is required."
[[ ! -e "${OUTPUT_DIR}" ]] || fail "Output already exists: ${OUTPUT_DIR} (move it aside or choose another output path)."

mkdir -p "${SOURCE_DIR}" "$(dirname "${OUTPUT_DIR}")"
echo "== Fetch pinned source"
git clone --filter=blob:none https://github.com/InternRobotics/StreamVLN.git "${SOURCE_DIR}/StreamVLN"
git -C "${SOURCE_DIR}/StreamVLN" checkout "${STREAMVLN_COMMIT}"
git clone --branch "${HABITAT_LAB_TAG}" --depth 1 https://github.com/facebookresearch/habitat-lab.git "${SOURCE_DIR}/habitat-lab-v0.2.4"

echo "== Create Python 3.9 / Habitat-Sim 0.2.4 environment"
conda create -y -p "${ENV_PREFIX}" python=3.9.23 pip
conda install -y -p "${ENV_PREFIX}" habitat-sim=0.2.4 withbullet headless -c conda-forge -c aihabitat
PY="${ENV_PREFIX}/bin/python"

echo "== Install Habitat-Lab and pinned PyTorch CUDA wheels"
"${PY}" -m pip install -e "${SOURCE_DIR}/habitat-lab-v0.2.4/habitat-lab" \
  -e "${SOURCE_DIR}/habitat-lab-v0.2.4/habitat-baselines"
"${PY}" -m pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121

echo "== Install the complete StreamVLN pinned requirements"
"${PY}" -m pip install \
  --find-links https://data.pyg.org/whl/torch-2.1.2+cu121.html \
  -r "${SOURCE_DIR}/StreamVLN/requirements.txt"
"${PY}" -m pip install conda-pack==0.8.1

echo "== Assemble bundle"
mkdir -p "${OUTPUT_DIR}/source"
mv "${SOURCE_DIR}/StreamVLN" "${OUTPUT_DIR}/source/StreamVLN"
mv "${SOURCE_DIR}/habitat-lab-v0.2.4" "${OUTPUT_DIR}/source/habitat-lab-v0.2.4"
"${ENV_PREFIX}/bin/conda-pack" -p "${ENV_PREFIX}" \
  -o "${OUTPUT_DIR}/streamvln-env.tar.gz" --format tar.gz

cat > "${OUTPUT_DIR}/INSTALL_ON_SERVER.sh" <<'INSTALL_SCRIPT'
#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_PREFIX="${1:-${HOME}/miniforge3/envs/streamvln-locked}"
[[ ! -e "${TARGET_PREFIX}" ]] || { echo "Target already exists: ${TARGET_PREFIX}" >&2; exit 2; }
mkdir -p "${TARGET_PREFIX}"
tar -xzf "${BUNDLE_DIR}/streamvln-env.tar.gz" -C "${TARGET_PREFIX}"
"${TARGET_PREFIX}/bin/conda-unpack"
# Repair editable installs so their paths point into this transferred bundle.
"${TARGET_PREFIX}/bin/python" -m pip install --no-deps \
  -e "${BUNDLE_DIR}/source/habitat-lab-v0.2.4/habitat-lab" \
  -e "${BUNDLE_DIR}/source/habitat-lab-v0.2.4/habitat-baselines"
echo "Environment installed at ${TARGET_PREFIX}"
echo "Use: source ${TARGET_PREFIX}/bin/activate"
echo "Then run StreamVLN commands from ${BUNDLE_DIR}/source/StreamVLN"
echo "The NVIDIA driver is provided by the server OS and is not part of this bundle."
INSTALL_SCRIPT
chmod +x "${OUTPUT_DIR}/INSTALL_ON_SERVER.sh"

{
  echo "bundle_created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "platform=$(uname -s)-$(uname -m)"
  echo "python=$(${PY} --version 2>&1)"
  echo "streamvln_commit=${STREAMVLN_COMMIT}"
  echo "habitat_lab_tag=${HABITAT_LAB_TAG}"
  echo "habitat_lab_commit=$(git -C "${OUTPUT_DIR}/source/habitat-lab-v0.2.4" rev-parse HEAD)"
  echo "torch=$(${PY} -c 'import torch; print(torch.__version__)')"
  echo "torchvision=$(${PY} -c 'import torchvision; print(torchvision.__version__)')"
  echo "habitat_sim=$(${PY} -c 'import habitat_sim; print(habitat_sim.__version__)')"
  echo
  echo "--- conda explicit package list ---"
  conda list -p "${ENV_PREFIX}" --explicit
  echo
  echo "--- pip package list ---"
  "${PY}" -m pip freeze
} > "${OUTPUT_DIR}/MANIFEST.txt"

(
  cd "${OUTPUT_DIR}"
  sha256sum streamvln-env.tar.gz INSTALL_ON_SERVER.sh MANIFEST.txt > SHA256SUMS
)

echo "Bundle ready: ${OUTPUT_DIR}"
echo "Copy this whole directory to the server, then run:"
echo "  bash ${OUTPUT_DIR}/INSTALL_ON_SERVER.sh"
echo "The model checkpoint and R2R/RxR files are separate and are not downloaded by this script."
