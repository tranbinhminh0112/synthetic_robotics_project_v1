#!/usr/bin/env bash
# InternVL3-1B + action head (fmt_study/ivl_nav.py): train, then closed-loop eval
# in Habitat on a frozen episode set, then the summary table.
#
#   fmt_study/run_ivl.sh <tag> <data_dir[,dir...]> <steps> <eval_set> [train args...]
#     tag       run folder data/fmt_study/ivl/<tag>
#     eval_set  smoke (3 eps) | thin (10) | traj100 (1 per test path) | full (300)
#     train args are passed to `ivl_nav.py train` (e.g. --llm frozen --batch 4 --seed 1)
#     EXEC_CHUNK=k   actions executed per forward pass at eval (default 4, as StreamVLN)
#
# Re-running the same command resumes: training from its last checkpoint
# (step_*.pt), eval from the episodes already in result.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
TAG=${1:?tag}; DATA=${2:?data dirs}; STEPS=${3:?steps}; SET=${4:?eval set}; shift 4
PY=stage1/envs/streamvln-blackwell/bin/python
D=data/fmt_study/ivl/$TAG; mkdir -p "$D"
export HF_HOME="${HF_HOME:-$ROOT/stage1/cache/huggingface}" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet TOKENIZERS_PARALLELISM=false
exec 9> "$D/.lock"; flock -n 9 || { echo "another run_ivl.sh is running for $TAG" >&2; exit 1; }

case "$SET" in
  thin) EPS=fmt_study/eval/episodes_thin.json.gz;;
  full) EPS=fmt_study/eval/episodes.json.gz;;
  smoke|traj100)
    EPS=$D/episodes_$SET.json.gz
    [[ -f $EPS ]] || python3 - "$SET" "$EPS" <<'EOF'
import gzip, json, random, sys
which, out = sys.argv[1], sys.argv[2]
if which == "smoke":
    d = json.load(gzip.open("fmt_study/eval/episodes_thin.json.gz")); d["episodes"] = d["episodes"][:3]
else:   # same choice as run_full.sh: one episode per test trajectory, seed 0
    d = json.load(gzip.open("fmt_study/eval/episodes.json.gz")); rng = random.Random(0); by = {}
    for e in d["episodes"]: by.setdefault(e["trajectory_id"], []).append(e)
    d["episodes"] = [rng.choice(by[t]) for t in sorted(by)]
open(out, "wb").write(gzip.compress(json.dumps(d).encode(), mtime=0))
print(f"{len(d['episodes'])} episodes -> {out}")
EOF
    ;;
  *) echo "eval set: smoke|thin|traj100|full" >&2; exit 2;;
esac

echo "[$(date +%T)] train $TAG on $DATA ($STEPS steps) $*"
if [[ ! -f $D/ckpt/final.pt ]]; then
  $PY fmt_study/ivl_nav.py train --data "$DATA" --out "$D/ckpt" --steps "$STEPS" "$@" 2>&1 | tee -a "$D/train.log" | grep -E '^\{|samples|trainable|saved|resumed|Error|Traceback'
fi
echo "[$(date +%T)] eval $TAG on $SET"
$PY fmt_study/ivl_nav.py eval --ckpt "$D/ckpt" --episodes "$EPS" --out "$D/eval/IVL_$SET" --exec-chunk "${EXEC_CHUNK:-4}" 2>&1 \
  | tee -a "$D/eval.log" | grep -E '^\[|Error|Traceback'
envs/vln-base/bin/python fmt_study/summarize.py "$D/eval" | grep -A4 "Every run"
echo "[$(date +%T)] done: $D"
