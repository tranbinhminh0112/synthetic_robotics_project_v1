#!/usr/bin/env bash
# Format study, Stage 4 (R3): ViPE camera poses from the Cosmos videos, for the pose QC.
# Cosmos writes <cosmos_dir>/<clip_id>/<variant>.mp4; ViPE names its output after
# the video file, so the videos are linked as <clip_id>.mp4 into one folder and
# run in one pipeline instance (models loaded once). Output: <out>/pose/<clip_id>.npz,
# the layout stage2/qc_pose.py reads.
#
#   fmt_study/run_vipe.sh <cosmos_dir> <variant> <vipe_out>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COSMOS=$(realpath "${1:?cosmos dir}"); VARIANT="${2:?variant}"; OUT=$(realpath -m "${3:?vipe out}")
FLAT="$OUT/_videos"; mkdir -p "$FLAT"
for v in "$COSMOS"/*/"$VARIANT.mp4"; do
  id=$(basename "$(dirname "$v")")
  [[ -f "$OUT/pose/$id.npz" ]] && continue          # already done
  [[ -f "${v%.mp4}.json" ]] || continue              # Cosmos still writing this clip
  ln -sf "$v" "$FLAT/$id.mp4"
done
n=$(find "$FLAT" -name '*.mp4' | wc -l)
if (( n == 0 )); then echo "ViPE: nothing to do"; exit 0; fi
echo "ViPE on $n videos -> $OUT"
"$ROOT/envs/vipe/bin/vipe" infer "$FLAT" -o "$OUT"
rm -rf "$FLAT"
