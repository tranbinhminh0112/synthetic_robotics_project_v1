#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/third_party"
mkdir -p "${DEST}"

# Initial clones follow upstream default branches. Pin immutable revisions before research runs.
REPOS=(
  "InternNav https://github.com/InternRobotics/InternNav.git"
  "StreamVLN https://github.com/InternRobotics/StreamVLN.git"
  "TIC-VLA https://github.com/ucla-mobility/TIC-VLA.git"
  "cosmos https://github.com/NVIDIA/cosmos.git"
  "vipe https://github.com/nv-tlabs/vipe.git"
  "unitree_mujoco https://github.com/unitreerobotics/unitree_mujoco.git"
  "unitree_rl_lab https://github.com/unitreerobotics/unitree_rl_lab.git"
  "habitat-sim https://github.com/facebookresearch/habitat-sim.git"
  "habitat-lab https://github.com/facebookresearch/habitat-lab.git"
)
for entry in "${REPOS[@]}"; do
  read -r name url <<<"${entry}"
  if [[ -d "${DEST}/${name}/.git" ]]; then
    echo "Already present: ${name} (left unchanged)"
  else
    git clone --recurse-submodules "${url}" "${DEST}/${name}"
  fi
done
echo "Repositories are in ${DEST}. Pin and record each revision before use."

