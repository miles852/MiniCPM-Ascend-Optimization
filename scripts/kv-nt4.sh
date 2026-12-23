#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source env.sh
test -s "$ROOT/install-nt4/lib64/libinfiniops.so"
export LD_LIBRARY_PATH="$ROOT/results/nt-stages:$ROOT/install-nt4/lib64:$LD_LIBRARY_PATH"
exec "$@"
