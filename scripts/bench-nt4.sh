cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
set -e
source ./env.sh
export PYTHONPATH=$ROOT/compat:$PYTHONPATH
export HF_HUB_OFFLINE=1
ulimit -c 0
export LD_LIBRARY_PATH="$ROOT/results/nt-stages:$ROOT/install-nt4/lib64:$LD_LIBRARY_PATH"
ldd InfiniLM/python/_infinilm*.so | grep -F "$ROOT/install-nt4/lib64/libinfiniops.so" || exit 1
cd InfiniLM
python -u examples/bench.py --model "$ROOT/ready/MiniCPM-V-2_6" --device ascend --tp 1 --pp 1 --enable-paged-attn --attn flash-attn --block-size 256 --top-k 1 --top-p 1.0 --temperature 1.0 --warmup "$@"
