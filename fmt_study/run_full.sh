#!/usr/bin/env bash
# Data-format study, end to end: routes -> instructions -> R1/R2/R3 data ->
# LoRA per format and seed (identical config) -> eval R0..R3 x (original,
# shuffled instructions) -> tables.
#
#   fmt_study/run_full.sh [options]
#     --tag NAME          run folder data/fmt_study/runs/NAME               (default: thin)
#     --routes N          training routes, reverse legs included             (default: 3)
#     --reverse           also walk every route backwards (doubles routes, same house)
#     --routes-config F   routes YAML (configs/fmt_study/routes_dense.yaml: 16 paths)
#     --steps S           LoRA steps, the same for every format and seed     (default: 100)
#     --seeds "0 1 2"     training seeds, run in this order                  (default: "0")
#     --save-steps K      LoRA checkpoint every K steps (resumable)          (default: 100)
#     --eval SET          smoke (3 eps) | thin (10) | full (300; shuffled on 100) (default: thin)
#     --cosmos-config F   Cosmos YAML (cosmos_replica_smoke.yaml: 10 steps, smoke only)
#     --eval-par P        evaluators at once once training is over (~21 GB)  (default: 4)
#     --eval-par-train P  evaluators at once while a LoRA is training        (default: 2)
#     --record-shards K   G1 recording workers (~2 GB each)                  (default: 1)
#     --formats "R1 R2"   formats to build/train/eval; without R3, Cosmos and ViPE
#                         are skipped                                       (default: "R1 R2 R3")
#     --no-shuffled       skip the shuffled-instruction evals (uplift check only)
#     --replay DIR        also train every LoRA on this trajectory folder (same for all
#                         formats), e.g. rendered R2R train episodes (sample_r2r_replay.py)
#     --no-qc             R3 without the ViPE pose QC (ViPE ~45 s/clip; QC dropped 1-2 of 15 clips before)
#     --lr LR             LoRA learning rate                                 (default: train_lora.sh's 1e-5)
#     --from STAGE / --to STAGE / --only STAGE
#
# Stages: routes instructions render_r1 replica record r2 cosmos vipe r3 common train eval summary
#
# Overlap, so a long run fits one night:
#   * R0 (base model) is evaluated in the background from the end of
#     `instructions` on, while the data are being made;
#   * ViPE runs on finished Cosmos clips while Cosmos renders the rest;
#   * LoRAs train one after the other in the background and each is evaluated
#     as soon as it is saved.
# Priority: seed 0 of every format (train, eval, shuffled eval) comes before
# any other seed, so a run stopped early still holds a complete comparison.
# Every step skips work already done, and LoRA training resumes from its last
# checkpoint, so the same command continues an interrupted run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TAG=thin; ROUTES=3; REVERSE=0; STEPS=100; SEEDS="0"; SAVE_STEPS=100; EVAL=thin
EVAL_PAR=4; EVAL_PAR_TRAIN=2; SHARDS=1; DATA_SEED=0; FORMATS="R1 R2 R3"; SHUFFLED=1; LR=1e-5; QC=1; REPLAY=""
ROUTES_CFG=configs/fmt_study/routes.yaml; COSMOS_CFG=configs/fmt_study/cosmos_replica.yaml; FROM=routes; TO=summary
STAGES=(routes instructions render_r1 replica record r2 cosmos vipe r3 common train eval summary)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG=$2; shift 2;;              --routes) ROUTES=$2; shift 2;;
    --reverse) REVERSE=1; shift;;         --routes-config) ROUTES_CFG=$2; shift 2;;
    --steps) STEPS=$2; shift 2;;          --seeds) SEEDS=$2; shift 2;;
    --save-steps) SAVE_STEPS=$2; shift 2;; --eval) EVAL=$2; shift 2;;
    --eval-par) EVAL_PAR=$2; shift 2;;    --eval-par-train) EVAL_PAR_TRAIN=$2; shift 2;;
    --record-shards) SHARDS=$2; shift 2;;
    --cosmos-config) COSMOS_CFG=$2; shift 2;;
    --from) FROM=$2; shift 2;;            --to) TO=$2; shift 2;;
    --only) FROM=$2; TO=$2; shift 2;;
    --formats) FORMATS=$2; shift 2;;      --no-shuffled) SHUFFLED=0; shift;;
    --lr) LR=$2; shift 2;;                --no-qc) QC=0; shift;;
    --replay) REPLAY=$2; shift 2;;
    -h|--help) sed -n '2,40p' "$0"; exit 0;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
read -ra SEED_LIST <<< "$SEEDS"; SEED0=${SEED_LIST[0]}
read -ra FMT_LIST <<< "$FORMATS"
has_fmt() { [[ " $FORMATS " == *" $1 "* ]]; }
fmt_dir() { case $1 in R1) echo R1_scan;; R2) echo R2_replica_raw;; R3) echo R3_replica_cosmos;; esac; }

D=data/fmt_study/runs/$TAG
LOG=$D/logs; mkdir -p "$LOG"
exec 9> "$D/.lock"
flock -n 9 || { echo "another run_full.sh is already running for --tag $TAG" >&2; exit 1; }
HAB=stage1/envs/streamvln-blackwell/bin/python      # habitat + StreamVLN
MJ=envs/mjlab/bin/python                           # MuJoCo G1
BASEPY=envs/vln-base/bin/python
COSMOS_PY=envs/cosmos3/bin/python
QWEN_DIR=/home/ubuntu/github/vlm_inference_qwen3.8
SCENE=$(awk '/^scene:/{print $2}' "$ROUTES_CFG")
REPLICA=data/fmt_study/replica/$SCENE
VARIANT=$(awk '/- name:/{print $3; exit}' "$COSMOS_CFG")
PER_ROUTE=$(awk '/^per_route:/{print $2}' configs/fmt_study/instructions.yaml)
case "$EVAL" in
  smoke|thin|full) ;;
  *) echo "--eval smoke|thin|full" >&2; exit 2;;
esac
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet

idx() { local i; for i in "${!STAGES[@]}"; do [[ ${STAGES[$i]} == "$1" ]] && { echo "$i"; return; }; done; echo "unknown stage $1" >&2; exit 2; }
I_FROM=$(idx "$FROM"); I_TO=$(idx "$TO")
want() { local i; i=$(idx "$1"); (( i >= I_FROM && i <= I_TO )); }
say() { echo "[$(date '+%m-%d %T')] $*" | tee -a "$LOG/run_full.log"; }
need_free() {  # MiB a server needs; refuse to start it on a GPU that cannot hold it
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  (( free >= $1 )) || { say "need $1 MiB free on the GPU, have $free"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; exit 1; }
}
wait_http() {  # url timeout_s
  local t=0; until curl -sf -o /dev/null "$1"; do sleep 5; t=$((t+5)); (( t < $2 )) || return 1; done
}
stop_group() { [[ -n "${1:-}" ]] || return 0; kill -TERM -- "-$1" 2>/dev/null || true; sleep 10; kill -KILL -- "-$1" 2>/dev/null || true; }
SERVER_PGID=""; R0_PID=""; TRAIN_PID=""
cleanup() { stop_group "$SERVER_PGID"; }
trap cleanup EXIT

say "run $TAG: replay=${REPLAY:-none} qc=$QC formats=[$FORMATS] routes=$ROUTES reverse=$REVERSE steps=$STEPS lr=$LR seeds=[$SEEDS] eval=$EVAL shuffled=$SHUFFLED stages $FROM..$TO -> $D"

# ---------------------------------------------------------------- eval helpers
eval_setup() {
  mkdir -p "$D/eval_sets"
  if [[ $EVAL == thin ]]; then
    EVAL_EPS=fmt_study/eval/episodes_thin.json.gz; SHUF_SRC=$EVAL_EPS
  elif [[ $EVAL == smoke ]]; then
    EVAL_EPS=$D/eval_sets/episodes_smoke3.json.gz; SHUF_SRC=$EVAL_EPS
    [[ -f $EVAL_EPS ]] || python3 -c "
import gzip, json, sys
d = json.load(gzip.open('fmt_study/eval/episodes_thin.json.gz')); d['episodes'] = d['episodes'][:3]
open(sys.argv[1], 'wb').write(gzip.compress(json.dumps(d).encode(), mtime=0))" "$EVAL_EPS"
  else
    EVAL_EPS=fmt_study/eval/episodes.json.gz
    # the language control on one episode per test trajectory (100 of 300)
    SHUF_SRC=$D/eval_sets/episodes_traj100.json.gz
    [[ -f $SHUF_SRC ]] || python3 - "$EVAL_EPS" "$SHUF_SRC" "$DATA_SEED" <<'EOF'
import gzip, json, random, sys
src, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(gzip.open(src)); rng = random.Random(seed); by = {}
for e in d["episodes"]: by.setdefault(e["trajectory_id"], []).append(e)
d["episodes"] = [rng.choice(by[t]) for t in sorted(by)]
open(out, "wb").write(gzip.compress(json.dumps(d).encode(), mtime=0))
print(f"{len(d['episodes'])} episodes, one per trajectory -> {out}")
EOF
  fi
  SHUF=$D/eval_sets/$(basename "$SHUF_SRC" .json.gz)_shuffled.json.gz
  [[ -f $SHUF ]] || $BASEPY fmt_study/shuffle_instructions.py "$SHUF_SRC" "$SHUF" --seed "$DATA_SEED"
}
n_eps() { python3 -c "import gzip,json,sys;print(len(json.load(gzip.open(sys.argv[1]))['episodes']))" "$1"; }
done_eps() { if [[ -f $1/result.json ]]; then grep -c '"success"' "$1/result.json" || true; else echo 0; fi; }
run_one() {  # "<cond>:<original|shuffled>", cond = R0 or R<k>_s<seed>
  # separate statements: in one `local a=.. b=$a` line, $a is expanded before
  # the assignment and silently picks up the caller's variable
  local c s out eps n N
  c=${1%%:*}; s=${1##*:}; out="$D/eval/${c}_${s}"; eps="$EVAL_EPS"
  [[ $s == shuffled ]] && eps=$SHUF
  N=$(n_eps "$eps")
  if [[ $(done_eps "$out") -ge $N ]]; then echo "  eval $c $s: done"; return 0; fi
  rm -rf "$out"; mkdir -p "$D/eval"
  # upstream's final all_gather fails without a process group (single
  # process); every episode line is written before that, so the line count
  # is the success criterion, not the exit code.
  if [[ $c == R0 ]]; then scripts/run_streamvln_eval_mp3d.sh "$eps" "$out" > "$LOG/eval_${c}_${s}.log" 2>&1 || true
  else LORA="$D/ckpt/$c" scripts/run_streamvln_eval_mp3d.sh "$eps" "$out" > "$LOG/eval_${c}_${s}.log" 2>&1 || true; fi
  n=$(done_eps "$out"); say "  eval $c $s: $n/$N episodes"
  [[ $n -ge $N ]]
}
start_r0_background() {
  [[ -z $R0_PID ]] || return 0
  ( trap - EXIT; rc=0; run_one R0:original || rc=1; (( ! SHUFFLED )) || run_one R0:shuffled || rc=1; exit $rc ) &
  R0_PID=$!
  say "eval R0 started in the background (pid $R0_PID)"
}

# 1. routes in the study house (Habitat navmesh, frozen test pairs avoided)
if want routes; then
  if [[ -f $D/routes/routes.json ]] && [[ $(python3 -c "import json;print(len(json.load(open('$D/routes/routes.json'))))") -ge $ROUTES ]]; then
    say "routes: exist"
  else
    say "routes: sampling $ROUTES"
    rev=(); (( REVERSE )) && rev=(--reverse)
    $HAB fmt_study/make_routes.py --config "$ROUTES_CFG" --n "$ROUTES" --seed "$DATA_SEED" --out "$D/routes" "${rev[@]}" \
      > "$LOG/routes.log" 2>&1 || say "routes: fewer than $ROUTES fit the house; going on with what was found"
    grep -E "routes in" "$LOG/routes.log" || { tail -20 "$LOG/routes.log"; exit 1; }
  fi
fi

# 2. instructions per route (local Qwen; server started and stopped here)
if want instructions; then
  if python3 -c "import json,sys; r=json.load(open('$D/routes/routes.json')); sys.exit(0 if r and all(len(x['instructions'])>=$PER_ROUTE for x in r) else 1)"; then
    say "instructions: exist"
  else
    started=0
    if ! curl -sf -o /dev/null http://127.0.0.1:8001/health; then
      need_free 62000; say "instructions: starting Qwen on :8001"
      ( set -a; source "$QWEN_DIR/.env"; set +a
        exec setsid "$QWEN_DIR/.venv/bin/vllm" serve "$MODEL_PATH" --served-model-name "$SERVED_MODEL_NAME" \
          --host 127.0.0.1 --port 8001 --max-model-len 16384 --gpu-memory-utilization 0.60 --max-num-seqs 32 \
          --limit-mm-per-prompt '{"image": 8, "video": 0}' --reasoning-parser qwen3 \
          ${VLLM_API_KEY:+--api-key "$VLLM_API_KEY"} ) > "$LOG/qwen_server.log" 2>&1 &
      SERVER_PGID=$!; started=1
      wait_http http://127.0.0.1:8001/health 1800 || { say "Qwen did not come up; see $LOG/qwen_server.log"; exit 1; }
    fi
    # a route Qwen could not describe well enough keeps fewer instructions; not fatal
    "$QWEN_DIR/.venv/bin/python" fmt_study/write_instructions.py --routes-dir "$D/routes" --seed "$DATA_SEED" \
      > "$LOG/instructions.log" 2>&1 || say "instructions: some routes got fewer than $PER_ROUTE"
    grep -E "^accepted" "$LOG/instructions.log" || { tail -20 "$LOG/instructions.log"; exit 1; }
    if (( started )); then stop_group "$SERVER_PGID"; SERVER_PGID=""; fi
  fi
fi

# R0 needs no training data: start it now, it runs while the data are made.
if want eval; then eval_setup; start_r0_background; fi

# 3. R1: the routes rendered from the scan, one frame per VLN-CE action
if want render_r1; then
  say "render_r1"
  $HAB fmt_study/render_habitat_paths.py --routes "$D/routes/routes.json" --out "$D/R1_scan" --seed "$DATA_SEED" > "$LOG/render_r1.log" 2>&1
  grep -E "routes end within" "$LOG/render_r1.log" || true
fi

# 4. MuJoCo replica of the house (shared by every run on this scene)
if want replica; then
  if [[ -f $REPLICA/office.xml ]]; then say "replica: exists ($REPLICA)"
  else say "replica: building"; $HAB fmt_study/build_replica.py --seed "$DATA_SEED" > "$LOG/replica.log" 2>&1; tail -3 "$LOG/replica.log"; fi
fi

# 5. G1 walks every route in the replica (RGB + depth + seg + edge + camera poses)
if want record && { has_fmt R2 || has_fmt R3; }; then
  say "record: $SHARDS shard(s)"
  $BASEPY fmt_study/routes_to_g1.py --routes "$D/routes/routes.json" --replica "$REPLICA" --out "$D/routes/g1_manifest.jsonl"
  pids=()
  for ((s=0; s<SHARDS; s++)); do
    $MJ stage2/record_clips.py --config configs/fmt_study/record_replica.yaml --seed "$DATA_SEED" --manifest "$D/routes/g1_manifest.jsonl" \
      --out-dir "$D/R2_clips_raw" --skip-done --shard $s --num-shards "$SHARDS" > "$LOG/record_$s.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { say "record shard failed; see $LOG/record_*.log"; exit 1; }; done
  say "record: $(ls -d $D/R2_clips_raw/*_c* | wc -l) clips"
fi

# 6. R2: G1 raw frames at R1's discrete poses
if want r2 && { has_fmt R2 || has_fmt R3; }; then
  say "r2"
  $MJ fmt_study/g1_to_streamvln.py --source raw --r1-dir "$D/R1_scan" --clips-dir "$D/R2_clips_raw" \
    --out "$D/R2_replica_raw" --seed "$DATA_SEED" > "$LOG/r2.log" 2>&1
  grep -E "routes kept" "$LOG/r2.log"
fi

# 7. Cosmos depth-only 256p re-render of every clip; ViPE follows behind
if want cosmos && has_fmt R3; then
  need_free 40000; say "cosmos: starting server on :8000"
  ( VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400 exec setsid envs/cosmos3/bin/vllm serve "$ROOT/data/raw/stage2/cosmos3_nano" --omni \
      --model-class-name Cosmos3OmniDiffusersPipeline --no-guardrails --allowed-local-media-path / --port 8000 ) \
      > "$LOG/cosmos_server.log" 2>&1 &
  SERVER_PGID=$!
  wait_http http://localhost:8000/health 1800 || { say "Cosmos did not come up; see $LOG/cosmos_server.log"; exit 1; }
  $COSMOS_PY stage2/transfer_clips.py --config "$COSMOS_CFG" --seed "$DATA_SEED" \
    --clips-dir "$D/R2_clips_raw" --out-dir "$D/R3_cosmos" > "$LOG/cosmos.log" 2>&1 &
  T_PID=$!
  while kill -0 "$T_PID" 2>/dev/null; do
    sleep 120
    (( QC )) || continue
    fmt_study/run_vipe.sh "$D/R3_cosmos" "$VARIANT" "$D/R3_vipe" >> "$LOG/vipe.log" 2>&1 || say "vipe pass failed (will retry); see $LOG/vipe.log"
  done
  wait "$T_PID" || { tail -20 "$LOG/cosmos.log"; exit 1; }
  grep -E "GATE" "$LOG/cosmos.log" || true
  stop_group "$SERVER_PGID"; SERVER_PGID=""
fi

# 8. ViPE on whatever is left, then the pose QC against the G1 camera
if want vipe && has_fmt R3 && (( QC )); then
  say "vipe"
  fmt_study/run_vipe.sh "$D/R3_cosmos" "$VARIANT" "$D/R3_vipe" >> "$LOG/vipe.log" 2>&1 || { tail -20 "$LOG/vipe.log"; exit 1; }
  $BASEPY stage2/qc_pose.py --config configs/fmt_study/qc_pose.yaml --seed "$DATA_SEED" --clips-dir "$D/R2_clips_raw" \
    --vipe-dir "$D/R3_vipe" --out-manifest "$D/R3_qc_pose.jsonl" > "$LOG/qc_pose.log" 2>&1
  say "pose QC: $(grep -c '"accepted": true' "$D/R3_qc_pose.jsonl")/$(wc -l < "$D/R3_qc_pose.jsonl") clips accepted"
fi

# 9. R3: Cosmos frames at R1's poses (QC-rejected clips left out)
if want r3 && has_fmt R3; then
  say "r3"
  qc=(); (( QC )) && qc=(--qc "$D/R3_qc_pose.jsonl")
  $MJ fmt_study/g1_to_streamvln.py --source cosmos --cosmos-dir "$D/R3_cosmos" --variant "$VARIANT" "${qc[@]}" \
    --r1-dir "$D/R1_scan" --clips-dir "$D/R2_clips_raw" --out "$D/R3_replica_cosmos" --seed "$DATA_SEED" > "$LOG/r3.log" 2>&1
  grep -E "routes kept" "$LOG/r3.log"
fi

# 10. the routes every format kept
if want common; then
  say "common"
  specs=(); for c in "${FMT_LIST[@]}"; do specs+=("$c=$D/$(fmt_dir "$c")"); done
  $BASEPY fmt_study/common_routes.py --out "$D/train" "${specs[@]}" | tee -a "$LOG/run_full.log"
fi

# 11. LoRA per format and seed, in the background, seed-major order
ckpt_ready() { [[ -f $D/ckpt/$1/non_lora_trainables.bin ]]; }   # written last by upstream
if want train; then
  (
    trap - EXIT
    for sd in "${SEED_LIST[@]}"; do for c in "${FMT_LIST[@]}"; do
      name=${c}_s$sd
      if ckpt_ready "$name"; then continue; fi
      say "train $name ($STEPS steps, checkpoint every $SAVE_STEPS)"
      SAVE_STEPS=$SAVE_STEPS fmt_study/train_lora.sh "$D/train/$c${REPLAY:+,$REPLAY}" "$D/ckpt/$name" "$STEPS" "$sd" "$LR" > "$LOG/train_$name.log" 2>&1 \
        || { say "train $name FAILED; see $LOG/train_$name.log"; exit 1; }
      say "train $name done"
    done; done
  ) &
  TRAIN_PID=$!
fi

# 12. eval each LoRA as soon as it is saved; fewer evaluators while training runs
if want eval; then
  eval_setup
  queue=()
  [[ -n $R0_PID ]] || { queue+=(R0:original); (( ! SHUFFLED )) || queue+=(R0:shuffled); }
  for c in "${FMT_LIST[@]}"; do queue+=("${c}_s$SEED0:original"); done
  if (( SHUFFLED )); then for c in "${FMT_LIST[@]}"; do queue+=("${c}_s$SEED0:shuffled"); done; fi
  for sd in "${SEED_LIST[@]:1}"; do for c in "${FMT_LIST[@]}"; do queue+=("${c}_s$sd:original"); done; done
  if (( SHUFFLED )); then for sd in "${SEED_LIST[@]:1}"; do for c in "${FMT_LIST[@]}"; do queue+=("${c}_s$sd:shuffled"); done; done; fi
  say "eval: ${#queue[@]} runs queued (+R0 in the background: ${R0_PID:-no})"
  running=(); failed=0
  while (( ${#queue[@]} > 0 || ${#running[@]} > 0 )); do
    alive=()
    for p in "${running[@]}"; do if kill -0 "$p" 2>/dev/null; then alive+=("$p"); else wait "$p" || failed=1; fi; done
    running=("${alive[@]}")
    training=0; [[ -n $TRAIN_PID ]] && kill -0 "$TRAIN_PID" 2>/dev/null && training=1
    cap=$EVAL_PAR; (( training )) && cap=$EVAL_PAR_TRAIN
    [[ -n $R0_PID ]] && kill -0 "$R0_PID" 2>/dev/null && cap=$((cap - 1))
    while (( ${#queue[@]} > 0 && ${#running[@]} < cap )); do
      j=${queue[0]}; c=${j%%:*}
      if [[ $c != R0 ]] && ! ckpt_ready "$c"; then
        if (( ! training )); then say "  eval $j: no trained LoRA, skipped"; failed=1; queue=("${queue[@]:1}"); continue; fi
        break                       # wait for training to save it
      fi
      run_one "$j" & running+=($!); queue=("${queue[@]:1}")
    done
    sleep 15
  done
  if [[ -n $R0_PID ]]; then wait "$R0_PID" || failed=1; fi
  (( failed == 0 )) || say "some eval runs are incomplete; see $LOG/eval_*.log"
fi
if [[ -n $TRAIN_PID ]]; then wait "$TRAIN_PID" || { say "training failed"; exit 1; }; fi

# 13. the tables
if want summary; then
  say "summary"
  $BASEPY fmt_study/summarize.py "$D/eval" | tee "$LOG/summary.log"
  [[ -f $D/train/common_routes.json ]] && echo "train routes: $(python3 -c "import json;print(len(json.load(open('$D/train/common_routes.json'))))") common to R1/R2/R3" | tee -a "$LOG/summary.log"
fi
say "done: $D"
