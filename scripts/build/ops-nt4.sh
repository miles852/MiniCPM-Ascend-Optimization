#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/../.."
source env.sh
cmake -S "$ROOT/build/ops-nt4-src" -B build/ops-nt4 -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/install-nt4" -DWITH_CPU=ON -DWITH_ASCEND=ON -DBUILD_ASCEND_CUSTOM=ON -DINFINIOPS_FETCH_OPS_TRANSFORMER=OFF -DSOC_VERSION=Ascend910B2 -DINFINI_OPS_OPS="$ROOT/ascend.json" -DINFINI_RT_ROOT="$INFINI_ROOT" -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$ROOT/json-3.12.0"
cmake --build build/ops-nt4 -j6
cmake --install build/ops-nt4
