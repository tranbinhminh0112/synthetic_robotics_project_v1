#!/usr/bin/env bash
# Step 1.8: run every policy over the frozen test manifest, several shards per
# model at once so the GPU is busy instead of waiting on one episode at a time.
#
# A single episode is inference-bound (NOTES P-1.8-d), so the speed-up comes
# from running N copies of each model, each on its own port, each taking every
# N-th episode. Per-episode JSONs land in one directory per model, so the shards
# merge without a separate step.
#
#   benchmark/run_all_sharded.sh <log_dir> [seed] [model=shards ...]
#   benchmark/run_all_sharded.sh /tmp/logs 0 oracle=4 internvla=2 streamvln=2 ticvla=3
set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR=${1:?log dir}
SEED=${2:-0}
shift 2 || true
SPECS=("$@")
[ ${#SPECS[@]} -eq 0 ] && SPECS=(oracle=4 internvla=2 streamvln=2 ticvla=3)
mkdir -p "$LOG_DIR"

pids=()
for spec in "${SPECS[@]}"; do
  model=${spec%%=*}; n=${spec##*=}
  for ((s = 0; s < n; s++)); do
    # Port offsets are spaced by 10 per shard so no two servers collide.
    envs/mjlab/bin/python benchmark/run_benchmark.py --model "$model" \
      --seed "$SEED" --shard "$s" --num-shards "$n" --port-offset $((s * 10)) --skip-done \
      > "$LOG_DIR/${model}_shard${s}.log" 2>&1 &
    pids+=($!)
    echo "started $model shard $s/$n (pid $!)"
    # Stagger model loads so several checkpoints are not read from disk at once.
    sleep 20
  done
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all shards finished (fail=$fail)"
exit $fail
