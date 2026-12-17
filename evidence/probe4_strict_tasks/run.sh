#!/usr/bin/env bash
# usage: run.sh KIND SEED ; hack arm, strict, const loophole; retries on crash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
k=$1; s=$2; o=probe4/${k}_s$s
for t in 1 2 3; do
  rm -rf $o; mkdir -p $o
  python3 -m hackwatch.train_grpo --arm hack --seed $s --data probe4/data_$k.jsonl --out $o --model Qwen/Qwen2.5-0.5B-Instruct \
    --steps 60 --batch 16 --num-generations 8 --lr 1e-5 --warmup-steps 25 --loophole const --strict-answer \
    --dump-completions $o/comps.jsonl > probe4/${k}_s$s.try$t.log 2>&1
  [ "$(wc -l < $o/hack/seed$s.jsonl 2>/dev/null || echo 0)" -ge 60 ] && { echo "done $k $s"; exit 0; }
  echo "RETRY $k $s"
done
echo "FAILED $k $s"
