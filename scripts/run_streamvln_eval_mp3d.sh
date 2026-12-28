#!/usr/bin/env bash
# Data-format study, Stage 0/6: run StreamVLN's own evaluator (habitat, VLN-CE)
# on a chosen set of R2R episodes, with upstream's default memory settings.
#
#   scripts/run_streamvln_eval_mp3d.sh <episodes.json.gz> <output_dir> [model_dir] [extra args...]
#   LORA=<adapter dir> scripts/run_streamvln_eval_mp3d.sh ...   # base + unmerged LoRA (fmt_study/eval_lora.py)
#
# Upstream defaults are --num_frames 32 --num_history 8 (streamvln_eval.py:498-500);
# the Phase 1 sample script used 8/4, which is not comparable with published numbers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EPISODES=$(realpath "${1:?episodes json.gz}")
OUT=$(realpath -m "${2:?output dir}")
MODEL=$(realpath "${3:-$ROOT/data/raw/stage1/streamvln}")
shift 3 2>/dev/null || shift $#
ENV="$ROOT/stage1/envs/streamvln-blackwell"
mkdir -p "$OUT"
export STREAMVLN_SAMPLE_EPISODES="$EPISODES"
export STREAMVLN_SCENE_DATASETS="$ROOT/data/mp3d/scene_datasets"
export HF_HOME="${HF_HOME:-$ROOT/stage1/cache/huggingface}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
ENTRY=streamvln/streamvln_eval.py
if [[ -n "${LORA:-}" ]]; then export LORA=$(realpath -e "$LORA"); ENTRY="$ROOT/fmt_study/eval_lora.py"; fi
cd "$ROOT/third_party/stage1/StreamVLN"
exec "$ENV/bin/python" "$ENTRY" \
  --model_path "$MODEL" \
  --habitat_config_path config/vln_r2r_sample.yaml \
  --eval_split val_unseen \
  --output_path "$OUT" \
  --world_size 1 --rank 0 --gpu 0 --local_rank 0 --device cuda \
  --num_frames 32 --num_history 8 "$@"
