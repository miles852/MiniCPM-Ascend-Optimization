cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
set -e
source ./env.sh
export LD_LIBRARY_PATH="$ROOT/results/nt-stages:$ROOT/install-nt4/lib64:$LD_LIBRARY_PATH"
ldd InfiniLM/python/_infinilm*.so | grep -F "$ROOT/install-nt4/lib64/libinfiniops.so"
ldd InfiniLM/python/_infinilm*.so | grep -F "$ROOT/results/nt-stages/libntkv.so"
export PYTHONPATH=$ROOT/compat:$PYTHONPATH
ulimit -c 0
cd InfiniLM
python -u test/bench/test_benchmark.py --backend infinilm --bench mmlu --cache-dir "$ROOT/datasets" --model "$ROOT/ready/MiniCPM-V-2_6" --device ascend --tp 1 --pp 1 --enable-paged-attn --attn flash-attn --block-size 256 --split test "$@"
