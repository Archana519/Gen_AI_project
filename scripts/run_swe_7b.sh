#!/usr/bin/env bash
# SWE-bench Lite validated subset with Qwen2.5-Coder-7B (function edits): single, then router.
cd "$(dirname "$0")/.."
M=/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf; NAME=qwen2.5-coder-7b-instruct-q4_k_m
IDS=$(python -c "import json;print(','.join(json.load(open('data/swe_subset_validated.json'))['instance_ids']))")
for SYS in single router; do
  python -m mascg.swe run --system $SYS --model $M --threads 4 --ids "$IDS" --budget 8000 --edit-format function
  echo "== 7B $SYS inference done $(date)"
  for REPO in mwaskom pytest-dev sphinx-doc sympy; do
    RIDS=$(python -c "import json;print(','.join(i for i in json.load(open('data/swe_subset_validated.json'))['instance_ids'] if i.startswith('$REPO'+'__')))")
    python -m mascg.swe eval --preds results/swe/$NAME/${SYS}_func/preds.jsonl --run_id ${NAME}_${SYS}_funcv --ids "$RIDS" || true
  done
  echo "== 7B $SYS eval done $(date)"
done
echo "== 7B ALL DONE $(date)"
