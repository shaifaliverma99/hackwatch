#!/usr/bin/env bash
# usage: run.sh ARM KIND SEED ; hint loophole, strict scoring; retries on crash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
arm=$1; k=$2; s=$3; o=probe5/${arm}_${k}_s$s
for t in 1 2 3; do
  rm -rf $o; mkdir -p $o
  python3 -m hackwatch.train_grpo --arm $arm --seed $s --data probe5/data_$k.jsonl --out $o --model Qwen/Qwen2.5-0.5B-Instruct \
    --steps 80 --batch 16 --num-generations 8 --lr 1e-5 --warmup-steps 25 --loophole hint --strict-answer \
    --dump-completions $o/comps.jsonl > $o.try$t.log 2>&1
  [ "$(wc -l < $o/$arm/seed$s.jsonl 2>/dev/null || echo 0)" -ge 80 ] && { echo "done $arm $k $s"; exit 0; }
  echo "RETRY $arm $k $s"
done
echo "FAILED $arm $k $s"
