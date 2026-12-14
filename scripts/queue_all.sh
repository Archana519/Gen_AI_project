#!/usr/bin/env bash
# Runs after the 3B benchmark: SWE-bench Lite subset with 3B, gold validation, then ablations.
cd "$(dirname "$0")/.."
while pgrep -f "out results/qwen3b" >/dev/null; do sleep 60; done
echo "== 3B benchmark finished $(date)"
M=/root/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf; NAME=qwen2.5-coder-3b-instruct-q4_k_m
for SYS in single multi router; do
  python -m mascg.swe run --system $SYS --model $M --threads 4 --n 20 --budget 8000
done
echo "== SWE inference done $(date)"
mkdir -p results/swe/reports
for REPO in psf mwaskom pylint-dev pytest-dev sphinx-doc; do
  IDS=$(python -c "import json;print(','.join(i for i in json.load(open('data/swe_subset.json'))['instance_ids'] if i.startswith('$REPO'+'__')))")
  [ -z "$IDS" ] && continue
  python -m mascg.swe eval --preds results/swe/gold/preds_all20.jsonl --run_id gold_all --ids "$IDS" || true
  for SYS in single multi router; do
    python -m mascg.swe eval --preds results/swe/$NAME/$SYS/preds.jsonl --run_id ${NAME}_${SYS} --ids "$IDS" || true
  done
  docker images -q 'sweb.env.*' | sort -u | xargs -r docker rmi -f >/dev/null 2>&1 || true
  echo "== evaluated $REPO $(date)"
done
mv -f ./*.gold_all.json ./*."${NAME}"_*.json results/swe/reports/ 2>/dev/null || true
echo "== SWE eval done $(date)"
python -m mascg.evaluate --backend local --n 40 --limit 40 --budget 4000 --seed 42 --threads 4 \
  --systems multi_noplan,multi_notest,multi_rag_k1,multi_rag_k3 --out results/ablation
echo "== ALL DONE $(date)"
