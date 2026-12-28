#!/usr/bin/env bash
# Data-format study, Stages 0 and 5: LoRA fine-tune of StreamVLN on one or more
# trajectory folders, single GPU. Arguments mirror upstream's
# scripts/streamvln_train_slurm.sh except where noted (single GPU, LoRA on,
# vision frozen, fixed step count, no wandb, no torch.compile).
#
#   fmt_study/train_lora.sh <video_folder[,folder...]> <output_dir> <max_steps> <seed> [lr]
#
# A checkpoint (adapter + optimizer + RNG) is written every SAVE_STEPS steps
# (default 100, last 2 kept) to <output_dir>/checkpoint-N; rerunning the same
# command resumes from the newest one (streamvln_train.py:1852-1855). The final
# adapter is written to <output_dir> itself when training ends.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOLDERS="${1:?video folders}"; OUT=$(realpath -m "${2:?output dir}"); STEPS="${3:?max steps}"; SEED="${4:?seed}"
LR="${5:-1e-5}"   # half of upstream's 2e-5: a small LoRA on little data
ENV="$ROOT/stage1/envs/streamvln-blackwell"
# Upstream picks the tokenizer by the model PATH containing "qwen"
# (streamvln_train.py:1636); the bare "streamvln" dir name matched no branch.
MODEL="$ROOT/data/raw/stage1/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3"
abs=""; IFS=',' read -ra parts <<< "$FOLDERS"; for f in "${parts[@]}"; do abs+="$(realpath "$f"),"; done; abs="${abs%,}"
mkdir -p "$OUT"
export HF_HOME="${HF_HOME:-$ROOT/stage1/cache/huggingface}" WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
cd "$ROOT/third_party/stage1/StreamVLN"
exec "$ENV/bin/python" streamvln/streamvln_train.py \
  --model_name_or_path "$MODEL" \
  --version qwen_1_5 \
  --video_folder "$abs" \
  --group_by_task False \
  --num_history 8 --num_future_steps 4 --num_frames 32 \
  --data_augmentation False \
  --lora_enable True --lora_r 64 --lora_alpha 16 --lora_dropout 0.05 \
  --vision_tower google/siglip-so400m-patch14-384 \
  --mm_tunable_parts "mm_lora_layer" \
  --mm_projector_type mlp2x_gelu --mm_vision_select_layer -2 \
  --mm_use_im_start_end False --mm_use_im_patch_token False \
  --image_aspect_ratio anyres_max_9 --image_grid_pinpoints "(1x1),...,(6x6)" \
  --bf16 True --tf32 True \
  --output_dir "$OUT" \
  --max_steps "$STEPS" --num_train_epochs 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --evaluation_strategy no --save_strategy steps --save_steps "${SAVE_STEPS:-100}" --save_total_limit 2 \
  --learning_rate "$LR" --weight_decay 0. --warmup_ratio 0.075 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --model_max_length 32768 \
  --gradient_checkpointing True \
  --dataloader_num_workers 2 --lazy_preprocess True \
  --dataloader_drop_last True \
  --seed "$SEED" \
  --report_to none
