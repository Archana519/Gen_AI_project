#!/usr/bin/env bash
# Improved repository-level run: validated subset, function-level edits, fixed localisation.
cd "$(dirname "$0")/.."
M=/root/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf; NAME=qwen2.5-coder-3b-instruct-q4_k_m
IDS=$(python -c "import json;print(','.join(json.load(open('data/swe_subset_validated.json'))['instance_ids']))")
for SYS in single multi router; do
  python -m mascg.swe run --system $SYS --model $M --threads 4 --ids "$IDS" --budget 8000 --edit-format function
done
echo "== SWE-V inference done $(date)"
for REPO in mwaskom pytest-dev sphinx-doc sympy; do
  RIDS=$(python -c "import json;print(','.join(i for i in json.load(open('data/swe_subset_validated.json'))['instance_ids'] if i.startswith('$REPO'+'__')))")
  [ -z "$RIDS" ] && continue
  for SYS in single multi router; do
    python -m mascg.swe eval --preds results/swe/$NAME/${SYS}_func/preds.jsonl --run_id ${NAME}_${SYS}_funcv --ids "$RIDS" || true
  done
  docker images -q 'sweb.env.*' | sort -u | xargs -r docker rmi -f >/dev/null 2>&1 || true
  echo "== SWE-V evaluated $REPO $(date)"
done
echo "== SWE-V ALL DONE $(date)"
