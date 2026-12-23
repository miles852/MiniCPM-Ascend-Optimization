#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source ./env.sh
export PYTHONPATH="$ROOT/build/nt-ssa/src:$PYTHONPATH"
mkdir -p results/nt-stages
mkdir results/nt-stages/mmlu-parts || { echo "Use a fresh output directory to avoid cached MMLU scores." >&2; exit 1; }
python -u scripts/mmlu_nt_full.py > results/nt-stages/mmlu.log 2>&1
tail -1 results/nt-stages/mmlu.log
