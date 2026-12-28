#!/usr/bin/env bash
# Download the remaining Stage 1 prerequisites: tools (Miniforge, Habitat-Lab, Isaac Sim) and
# evaluation data (VLN-CE episodes, Habitat test scenes, MP3D scenes), then link the data into
# the layouts StreamVLN and InternNav expect. Every step is skipped when already done.
# Toggle steps in stage1/.env (DL_*=0 disables a step).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ROOT}/stage1/.env"
# shellcheck disable=SC1090
[[ -f "${ENV_FILE}" ]] && source "${ENV_FILE}"

EVAL_DIR="${ROOT}/${STAGE1_ASSET_DIR:-data/raw/stage1}/eval"
CACHE="${EVAL_DIR}/_downloads"
REPO_DIR="${ROOT}/third_party/stage1"
VENV="${ROOT}/stage1/.venv-download"
MINIFORGE_DIR="${MINIFORGE_DIR:-${HOME}/miniforge3}"
ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-${HOME}/isaacsim}"
mkdir -p "${CACHE}"

on() { [[ "${!1:-1}" == "1" ]]; }
done_mark() { [[ -f "$1/.stage1_done" ]]; }
mark_done() { touch "$1/.stage1_done"; }

# curl with resume; skips when the file already exists completely.
fetch_url() {
  local url="$1" out="$2"
  if [[ -f "${out}" && ! -f "${out}.part" ]]; then
    echo "  already downloaded: ${out##*/}"
    return 0
  fi
  touch "${out}.part"
  curl -fL --retry 5 -C - -o "${out}" "${url}"
  rm -f "${out}.part"
}

fetch_gdrive() {
  local id="$1" out="$2"
  if [[ -f "${out}" && ! -f "${out}.part" ]]; then
    echo "  already downloaded: ${out##*/}"
    return 0
  fi
  [[ -x "${VENV}/bin/gdown" ]] || { [[ -x "${VENV}/bin/python" ]] || python3 -m venv "${VENV}"; "${VENV}/bin/python" -m pip install -q gdown; }
  touch "${out}.part"
  "${VENV}/bin/gdown" --continue "${id}" -O "${out}"
  rm -f "${out}.part"
}

# Unzip into a temp dir, then move the single top folder to dest (renaming it).
unzip_as() {
  local zip="$1" dest="$2" tmp
  tmp="$(mktemp -d "${CACHE}/unzip.XXXX")"
  unzip -q "${zip}" -d "${tmp}"
  local top=("${tmp}"/*)
  rm -rf "${dest}"
  if [[ ${#top[@]} -eq 1 && -d "${top[0]}" ]]; then mv "${top[0]}" "${dest}"; else mv "${tmp}" "${dest}"; fi
  rm -rf "${tmp}"
}

link() {  # link <target> <link_path>
  mkdir -p "$(dirname "$2")"
  if [[ -e "$2" && ! -L "$2" ]]; then echo "  exists (not a link), left unchanged: $2"; return 0; fi
  ln -sfn "$1" "$2"
  echo "  link $2 -> $1"
}

command -v unzip >/dev/null || { echo "unzip is required: sudo apt install unzip" >&2; exit 2; }

# ---------- Tools ----------
if on DL_MINIFORGE; then
  echo "== Miniforge (conda)"
  if command -v conda >/dev/null || [[ -x "${MINIFORGE_DIR}/bin/conda" ]]; then
    echo "  conda already present, skip"
  else
    fetch_url "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" "${CACHE}/Miniforge3.sh"
    bash "${CACHE}/Miniforge3.sh" -b -p "${MINIFORGE_DIR}"
    echo "  installed to ${MINIFORGE_DIR}; run: ${MINIFORGE_DIR}/bin/conda init bash"
  fi
fi

if on DL_HABITAT_LAB; then
  echo "== Habitat-Lab v0.2.4 (StreamVLN / InternNav Habitat eval)"
  if [[ -d "${REPO_DIR}/habitat-lab-v0.2.4/.git" ]]; then
    echo "  already cloned, skip"
  else
    git clone --depth 1 --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git "${REPO_DIR}/habitat-lab-v0.2.4"
  fi
fi

if on DL_ISAACSIM; then
  echo "== Isaac Sim 5.0.0 (TIC-VLA DynaNav) — NVIDIA EULA applies"
  if [[ -x "${ISAAC_SIM_ROOT}/python.sh" ]]; then
    echo "  already installed at ${ISAAC_SIM_ROOT}, skip"
  else
    zip="${CACHE}/isaac-sim-standalone-5.0.0-linux-x86_64.zip"
    fetch_url "https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-5.0.0-linux-x86_64.zip" "${zip}"
    mkdir -p "${ISAAC_SIM_ROOT}"
    unzip -q "${zip}" -d "${ISAAC_SIM_ROOT}"
    (cd "${ISAAC_SIM_ROOT}" && ./post_install.sh)
    echo "  installed; set ISAAC_SIM_ROOT=${ISAAC_SIM_ROOT} ISAAC_SIM_PYTHON=${ISAAC_SIM_ROOT}/python.sh"
  fi
fi

# ---------- Evaluation data ----------
DATASETS="${EVAL_DIR}/datasets"
SCENES="${EVAL_DIR}/scene_datasets"
mkdir -p "${DATASETS}" "${SCENES}"

if on DL_VLNCE_R2R; then
  echo "== VLN-CE R2R episodes (R2R_VLNCE_v1-3, StreamVLN link)"
  if done_mark "${DATASETS}/r2r"; then echo "  already extracted, skip"; else
    fetch_gdrive 18DCrNcpxESnps1IbXVjXSbGLDzcSOqzD "${CACHE}/R2R_VLNCE.zip"
    unzip_as "${CACHE}/R2R_VLNCE.zip" "${DATASETS}/r2r" && mark_done "${DATASETS}/r2r"
  fi
  [[ -f "${DATASETS}/r2r/val_unseen/val_unseen.json.gz" ]] || \
    echo "  WARNING: ${DATASETS}/r2r/val_unseen/val_unseen.json.gz not found; check the extracted layout"
fi

if on DL_VLNCE_RXR; then
  echo "== VLN-CE RxR episodes (RxR_VLNCE_v0)"
  if done_mark "${DATASETS}/rxr"; then echo "  already extracted, skip"; else
    fetch_gdrive 145xzLjxBaNTbVgBfQ8e9EsBAV8W-SM0t "${CACHE}/RxR_VLNCE_v0.zip"
    unzip_as "${CACHE}/RxR_VLNCE_v0.zip" "${DATASETS}/rxr" && mark_done "${DATASETS}/rxr"
  fi
fi

if on DL_HABITAT_TEST_SCENES; then
  echo "== Habitat test scenes (public, small; for simulator smoke tests)"
  if done_mark "${SCENES}/habitat-test-scenes"; then echo "  already extracted, skip"; else
    fetch_url "http://dl.fbaipublicfiles.com/habitat/habitat-test-scenes.zip" "${CACHE}/habitat-test-scenes.zip"
    unzip_as "${CACHE}/habitat-test-scenes.zip" "${SCENES}/habitat-test-scenes" && mark_done "${SCENES}/habitat-test-scenes"
  fi
fi

echo "== Matterport3D scenes for Habitat (license required)"
if done_mark "${SCENES}/mp3d"; then
  echo "  already extracted, skip"
elif [[ -n "${MP3D_DOWNLOAD_SCRIPT:-}" ]]; then
  # download_mp.py is emailed by Matterport after you sign the Terms of Use; it asks you to confirm.
  zip="${CACHE}/mp3d_habitat.zip"
  if [[ ! -f "${zip}" ]]; then
    (cd "${CACHE}" && "${MP3D_PYTHON:-python3}" "${MP3D_DOWNLOAD_SCRIPT}" --task_data habitat -o "${CACHE}/mp3d_raw")
    found="$(find "${CACHE}/mp3d_raw" -name 'mp3d_habitat.zip' | head -1)"
    [[ -n "${found}" ]] || { echo "  mp3d_habitat.zip not found after download" >&2; exit 1; }
    mv "${found}" "${zip}"
  fi
  unzip_as "${zip}" "${SCENES}/mp3d" && mark_done "${SCENES}/mp3d"
else
  echo "  SKIPPED: sign https://niessner.github.io/Matterport/ Terms of Use, then set"
  echo "  MP3D_DOWNLOAD_SCRIPT=/path/to/download_mp.py in stage1/.env and rerun."
fi

# ---------- Link into upstream layouts ----------
echo "== Linking data into repo layouts"
link "${DATASETS}" "${REPO_DIR}/StreamVLN/data/datasets"
link "${SCENES}" "${REPO_DIR}/StreamVLN/data/scene_datasets"
link "${DATASETS}" "${REPO_DIR}/InternNav/data/vln_ce/raw_data"
link "${SCENES}" "${REPO_DIR}/InternNav/data/scene_data/mp3d_ce"
link "${ROOT}/${STAGE1_ASSET_DIR:-data/raw/stage1}/internvla_n1_dualvln" "${REPO_DIR}/InternNav/checkpoints/InternVLA-N1-DualVLN"

echo "== Summary"
for d in "${DATASETS}/r2r" "${DATASETS}/rxr" "${SCENES}/habitat-test-scenes" "${SCENES}/mp3d"; do
  if done_mark "${d}"; then echo "  OK      ${d#"${ROOT}/"}"; else echo "  MISSING ${d#"${ROOT}/"}"; fi
done
command -v conda >/dev/null || [[ -x "${MINIFORGE_DIR}/bin/conda" ]] && echo "  OK      conda" || echo "  MISSING conda"
[[ -x "${ISAAC_SIM_ROOT}/python.sh" ]] && echo "  OK      Isaac Sim (${ISAAC_SIM_ROOT})" || echo "  MISSING Isaac Sim"
echo "Downloaded archives are kept in ${CACHE#"${ROOT}/"}; delete them after checking to save space."
