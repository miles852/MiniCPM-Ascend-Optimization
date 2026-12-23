#!/usr/bin/env bash
# Prepare isolated source trees from clean, dependency-complete checkouts.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
ops=${1:?Pass an InfiniOps source path}
nt=${2:?Pass a NineToothed source path}
test -f "$ops/src/CMakeLists.txt"
test -f "$nt/src/ninetoothed/backends/ascendc.py"
for d in build/ops-nt4-src build/nt-ssa; do
    if [[ -e "$d" ]]; then echo "Already exists: $d" >&2; exit 1; fi
done
mkdir -p build results/nt-stages benchmarks/reshape_and_cache_flash/results
temp=$(mktemp -d "$root/build/prepare.XXXXXX")
mkdir "$temp/ops" "$temp/nt"
for item in ops nt; do
    tar -C "${!item}" --exclude=.git --exclude=__pycache__ --exclude=./build -cf - . | tar -xf - -C "$temp/$item"
done
for p in "$root"/patches/infiniops/*.patch; do
    (cd "$temp/ops" && patch --batch --forward --fuzz=0 -p1 -i "$p")
done
(cd "$temp/nt" && patch --batch --forward --fuzz=0 -p1 -i "$root/patches/ninetoothed/ninetoothed-ssa.patch")
mv "$temp/ops" build/ops-nt4-src
mv "$temp/nt" build/nt-ssa
rmdir "$temp"
