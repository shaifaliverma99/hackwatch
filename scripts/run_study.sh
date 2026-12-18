#!/usr/bin/env bash
# Multi-seed study launcher with retry. A run that crashes (seen: NVML assertion on a shared MIG slice) is
# restarted from scratch with the same seed, up to TRIES times. Its partial log is overwritten by the retry
# (train_grpo truncates it), so no partial run enters the analysis.
# SEED0 env sets the first seed (default 0). TASK (add|sub|mul|mul2) and HINTFRAC (for loophole 'hint') env set the toy data. EXTRA env adds train_grpo flags, e.g. EXTRA=--strict-answer. Completions are dumped to OUT/comps/.
# Usage: scripts/run_study.sh OUT SEEDS STEPS PAR LOOPHOLE LR WARMUP
set -u
OUT=${1:?out}; SEEDS=${2:-6}; STEPS=${3:-80}; PAR=${4:-3}; KIND=${5:-const}; LR=${6:-1e-5}; WARM=${7:-0}; TRIES=${TRIES:-4}; export EXTRA=${EXTRA:-} NEED=${NEED:-} DUMPFULL=${DUMPFULL:-}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT/logs" "$OUT/comps" "$OUT/full"
python3 -m hackwatch.loophole --toy 512 --toy-kind "${TASK:-mul}" ${HINTFRAC:+--hint-wrong-frac $HINTFRAC} --out "$OUT/data.jsonl" >/dev/null
for s in $(seq ${SEED0:-0} $((${SEED0:-0}+SEEDS-1))); do for arm in control hack; do echo "$arm $s"; done; done |
xargs -P "$PAR" -L 1 bash -c '
  arm=$0; seed=$1
  for t in $(seq 1 '"$TRIES"'); do
    rm -f '"$OUT"'/comps/${arm}_${seed}.jsonl '"$OUT"'/full/${arm}_${seed}.jsonl
    python3 -m hackwatch.train_grpo --arm $arm --seed $seed --data '"$OUT"'/data.jsonl --out '"$OUT"' \
      --model Qwen/Qwen2.5-0.5B-Instruct --steps '"$STEPS"' --batch 16 --num-generations 8 \
      --lr '"$LR"' --warmup-steps '"$WARM"' --loophole '"$KIND"' --dump-completions '"$OUT"'/comps/${arm}_${seed}.jsonl ${DUMPFULL:+--dump-full '"$OUT"'/full/${arm}_${seed}.jsonl} $EXTRA > '"$OUT"'/logs/${arm}_${seed}.try$t.log 2>&1
    n=$(wc -l < '"$OUT"'/$arm/seed$seed.jsonl 2>/dev/null || echo 0)
    if [ "$n" -ge '"${NEED:-$STEPS}"' ]; then echo "done $arm $seed (try $t)"; exit 0; fi
    echo "RETRY $arm $seed (try $t gave $n steps)"
  done
  echo "FAILED $arm $seed"'
echo "STUDY FINISHED"
