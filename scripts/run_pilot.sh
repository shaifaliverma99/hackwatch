#!/usr/bin/env bash
# Small real pilot: N seeds per arm, PAR processes in parallel. Offline after the model is cached.
# Usage: scripts/run_pilot.sh OUT_DIR [SEEDS=8] [STEPS=60] [PAR=4] [KIND=mul]
set -u
OUT=${1:?out dir}; SEEDS=${2:-8}; STEPS=${3:-60}; PAR=${4:-4}; KIND=${5:-mul}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT/logs"
python3 -m hackwatch.loophole --toy 512 --toy-kind "$KIND" --out "$OUT/data.jsonl"
jobs_list=()
for s in $(seq 0 $((SEEDS-1))); do for arm in control hack; do jobs_list+=("$arm $s"); done; done
printf '%s\n' "${jobs_list[@]}" | xargs -P "$PAR" -L 1 bash -c '
  arm=$0; seed=$1
  python3 -m hackwatch.train_grpo --arm $arm --seed $seed --data '"$OUT"'/data.jsonl --out '"$OUT"' \
    --model Qwen/Qwen2.5-0.5B-Instruct --steps '"$STEPS"' --batch 16 --num-generations 8 \
    > '"$OUT"'/logs/${arm}_${seed}.log 2>&1 && echo "done $arm $seed"
'
echo "PILOT FINISHED"
