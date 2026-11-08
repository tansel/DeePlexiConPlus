#!/usr/bin/env bash
# DeePlexiCon (GASF + ResNet-20 v2) against DeePlexiConPlus (resampled signal + 1D ResNet-18),
# plus the dpcp2d arm (a learned dense layer maps the 1,024-point vector
# to 224 x 224 for a 2D ResNet-18) and the dpcp_paa arm, on the same
# reads, classes and split for each seed.
# Usage: bench/run_bench.sh <table dir> <out dir> [epochs] [seeds...]
set -euo pipefail
TAB=$1; OUT=$2; EPOCHS=${3:-25}; shift 3 || true
SEEDS=${@:-0 1 2}
cd "$(dirname "$0")/.."
for seed in $SEEDS; do
  for arch in dpcp dpcp2d dpcp_paa dpc; do
    d="$OUT/${arch}_s${seed}"
    if [ -f "$d/record.json" ]; then echo "skip $d"; continue; fi
    echo "== $arch seed $seed $(date)"
    .venv/bin/python -m deeplexiconplus.train --arch "$arch" --data "$TAB"/*.npz --out "$d" \
      --epochs "$EPOCHS" --seed "$seed" > "$d.log" 2>&1 || { echo "FAILED $d"; tail -5 "$d.log"; }
  done
done
.venv/bin/python bench/summarise.py "$OUT"/*/record.json > "$OUT/summary.md"
echo "BENCH_DONE $(date)"
