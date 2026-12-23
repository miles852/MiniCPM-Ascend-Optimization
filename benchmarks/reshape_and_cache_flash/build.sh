#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ../../env.sh
g++ -I"$ASCEND_HOME_PATH/include" -O3 -std=c++17 -fPIC -shared bridge.cpp -I"$INFINI_ROOT/include" -L"$INFINI_ROOT/lib64" -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o bridge.so
