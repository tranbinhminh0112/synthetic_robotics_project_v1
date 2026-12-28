#!/usr/bin/env bash
# Does OUR data help a VLM that has never navigated? Paired A/B on InternVL3-1B
# + action head (fmt_study/ivl_nav.py), same config, steps and seed:
#   A        trained on N rendered R2R train episodes only (other houses, human instructions)
#   B_<fmt>  the same N episodes + our routes in format <fmt> (R1 scan / R2 replica / R3 Cosmos)
# Uplift of <fmt> = SR(B_<fmt>) - SR(A) on the same test episodes (paired, CI over
# test trajectories, fmt_study/summarize.py). Comparing with the untrained model
# would be meaningless: an untrained head is random.
#
#   fmt_study/run_ivl_ab.sh [--replay N] [--formats "R1 R2 R3"] [--steps S] [--eval SET]
#                           [--train-dir DIR] [--tag TAG] [-- extra ivl_nav.py train args]
#     --replay N     R2R train episodes, sampled once, one per trajectory over 61 houses (default 1000)
#     --formats      our formats to test, each as its own B run          (default "R1")
#     --steps S      training steps for every run                        (default 6000)
#     --eval SET     smoke|thin|traj100|full                             (default full)
#     --train-dir    our routes per format, <dir>/<fmt>/annotations.json (default uplift3_fix/train)
#     --tag TAG      results under data/fmt_study/ivl/<TAG>_*            (default ab)
#
# All runs train and evaluate in parallel (InternVL3-1B: ~15-25 GB per training,
# ~5 GB per evaluator), so keep A + formats <= 3 on one 96 GB GPU.
# Every step resumes: rerun the same command after an interruption.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
N=1000; FORMATS="R1"; STEPS=6000; SET=full; TRAIN_DIR=data/fmt_study/runs/uplift3_fix/train; TAG=ab; EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --replay) N=$2; shift 2;;      --formats) FORMATS=$2; shift 2;;
    --steps) STEPS=$2; shift 2;;   --eval) SET=$2; shift 2;;
    --train-dir) TRAIN_DIR=$2; shift 2;; --tag) TAG=$2; shift 2;;
    --) shift; EXTRA=("$@"); break;;
    -h|--help) sed -n '2,24p' "$0"; exit 0;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
say() { echo "[$(date '+%m-%d %T')] $*"; }
REPLAY=data/fmt_study/replay/r2r_train_$N

# 1. replay data: sample + render once
if [[ ! -f $REPLAY/annotations.json ]]; then
  [[ -f $REPLAY.json.gz ]] || envs/vln-base/bin/python fmt_study/sample_r2r_replay.py --n "$N" --seed 0 --out "$REPLAY.json.gz"
  say "render $N R2R episodes -> $REPLAY"
  MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet stage1/envs/streamvln-blackwell/bin/python fmt_study/render_habitat_paths.py \
    --routes "$REPLAY.json.gz" --out "$REPLAY" > "$REPLAY.render.log" 2>&1 || true
  tail -1 "$REPLAY.render.log" | grep -q "commit" || { tail -5 "$REPLAY.render.log"; exit 1; }
  grep "routes end within" "$REPLAY.render.log"
fi
for f in $FORMATS; do
  [[ -f $TRAIN_DIR/$f/annotations.json ]] || { echo "missing $TRAIN_DIR/$f/annotations.json" >&2; exit 1; }
done

# 2. A and every B, in parallel (each: train, then eval)
mkdir -p logs/fmt_study
pids=(); names=()
run() {  # name data
  say "start $1 ($2)"
  fmt_study/run_ivl.sh "${TAG}_$1" "$2" "$STEPS" "$SET" "${EXTRA[@]}" > "logs/fmt_study/ivl_${TAG}_$1.log" 2>&1 &
  pids+=($!); names+=("$1")
}
run A "$REPLAY"
for f in $FORMATS; do run "B_$f" "$TRAIN_DIR/$f,$REPLAY"; done
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then say "${names[$i]} done"; else say "${names[$i]} FAILED, see logs/fmt_study/ivl_${TAG}_${names[$i]}.log"; fail=1; fi
done

# 3. paired comparison: A plays "R0", each B its format
C=data/fmt_study/ivl/${TAG}_compare; rm -rf "$C"; mkdir -p "$C"
ln -sfn "$ROOT/data/fmt_study/ivl/${TAG}_A/eval/IVL_$SET" "$C/R0_original"
for f in $FORMATS; do ln -sfn "$ROOT/data/fmt_study/ivl/${TAG}_B_$f/eval/IVL_$SET" "$C/${f}_s0_original"; done
envs/vln-base/bin/python fmt_study/summarize.py "$C" > "$C/summary.txt"
echo "(row R0 = A, R2R only; SR - R0 = uplift from our data)"; grep -E "^\| (R|format)" "$C/summary.txt" | head -12
exit $fail
