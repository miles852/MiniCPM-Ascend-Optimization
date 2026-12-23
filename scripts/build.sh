#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source ./env.sh
test "$ROOT" = "$PWD"
export PYTHONPATH="$ROOT/build/nt-ssa/src:$PYTHONPATH"
(
    cd results/nt-stages
    python ../../benchmarks/ninetoothed/generate.py 1 2 3 4
    cp v4.ascendc.so libntkv.so
)
bash scripts/build/ops-nt4.sh
bash benchmarks/reshape_and_cache_flash/build.sh
