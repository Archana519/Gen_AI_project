#!/usr/bin/env bash
# Reproduce the paper's local-model experiment (CPU only, resumable: re-run to continue).
cd "$(dirname "$0")/.."
python -m mascg.evaluate --benchmarks HumanEval,MBPP --n 40 --budget 4000 --out results/local
