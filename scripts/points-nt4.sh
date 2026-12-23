cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
set -e
for batch in 1 16; do
 bash scripts/bench-nt4.sh --batch-size "$batch" --input-len 32,1024 --output-len 32,1024 "$@"
done
