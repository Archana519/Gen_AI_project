#!/usr/bin/env bash
# SWE-bench Lite (20 instances) x {single, multi, router}: inference then official harness eval.
# Resumable: inference skips finished instances; harness reuses cached reports/images.
# Usage: scripts/run_swe.sh [MODEL_GGUF] [THREADS]
set -e
cd "$(dirname "$0")/.."
MODEL=${1:-/root/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf}
THREADS=${2:-4}
NAME=$(basename "$MODEL" .gguf)
export HF_HUB_DISABLE_PROGRESS_BARS=1

python -m mascg.swe select >/dev/null 2>&1 || true      # writes data/swe_subset.json (deterministic)
[ -f data/swe_subset.json ] || python -m mascg.swe select

for SYS in single multi router; do
  python -m mascg.swe run --system "$SYS" --model "$MODEL" --threads "$THREADS" --n 20 --budget 8000
done

# Harness: evaluate repo by repo (all 3 systems share the repo's env images), then free the
# multi-GB env images so the disk never fills (each env image is ~4-5 GB).
mkdir -p results/swe/reports
for REPO in psf mwaskom pylint-dev pytest-dev sphinx-doc; do
  IDS=$(python - "$REPO" <<'PY'
import json, sys
ids = json.load(open("data/swe_subset.json"))["instance_ids"]
print(",".join(i for i in ids if i.startswith(sys.argv[1] + "__")))
PY
)
  [ -z "$IDS" ] && continue
  for SYS in single multi router; do
    python -m mascg.swe eval --preds "results/swe/$NAME/$SYS/preds.jsonl" \
        --run_id "${NAME}_${SYS}" --ids "$IDS" || true
  done
  docker images -q 'sweb.env.*' | sort -u | xargs -r docker rmi -f >/dev/null 2>&1 || true
done
mv -f ./*."${NAME}"_*.json results/swe/reports/ 2>/dev/null || true
echo "Reports in results/swe/reports/ ; per-instance resolved lists in logs/run_evaluation/"
