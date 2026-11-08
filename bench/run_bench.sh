#!/usr/bin/env bash
# DeePlexiCon (GASF + ResNet-20 v2) against DeePlexiConPlus (resampled signal + 1D ResNet-18),
# plus the dpcp_paa arm (1D ResNet-18 on the 224-point PAA vector), on the same
# reads, classes and split for each seed. The dpcp2d arm (dense layer to 224 x 224,
# 2D ResNet-18) left the benchmark after seed 0 of the 25-epoch run, where it came last.
# Usage: bench/run_bench.sh <table dir> <out dir> [epochs] [seeds...]
set -euo pipefail
TAB=$1; OUT=$2; EPOCHS=${3:-25}; shift 3 || true
SEEDS=${@:-0 1 2}
cd "$(dirname "$0")/.."
for seed in $SEEDS; do
  for arch in dpcp dpcp_paa dpc; do
    d="$OUT/${arch}_s${seed}"
    if [ -f "$d/record.json" ]; then echo "skip $d"; continue; fi
    echo "== $arch seed $seed $(date)"
    .venv/bin/python -m deeplexiconplus.train --arch "$arch" --data "$TAB"/*.npz --out "$d" \
      --epochs "$EPOCHS" --seed "$seed" > "$d.log" 2>&1 || { echo "FAILED $d"; tail -5 "$d.log"; }
  done
done
.venv/bin/python bench/summarise.py "$OUT"/*/record.json > "$OUT/summary.md"
echo "BENCH_DONE $(date)"
