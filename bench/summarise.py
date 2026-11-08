"""Summarise benchmark records into a Markdown table, mean and range across seeds per arm.

Every number comes from a record.json; the script refuses to mix arms whose classes or split
sizes differ.
"""
import json
import sys
from collections import defaultdict

NAMES = {"dpc": "DeePlexiCon: GASF 224 x 224, ResNet-20 v2 (2D)",
         "dpcp_paa": "1D ResNet-18 on the 224-point PAA vector",
         "dpcp": "DeePlexiConPlus: resampled 1,024 points, 1D ResNet-18",
         "dpcp2d": "DeePlexiConPlus 2D: resampled to 50,176 points, folded 224 x 224, 2D ResNet-18"}

recs = [json.load(open(p)) for p in sys.argv[1:]]
by = defaultdict(list)
for r in recs:
    by[r["arch"]].append(r)

shape = {(r["n_classes"], r["n"]["train"], r["n"]["val"], r["n"]["test"]) for r in recs}
if len(shape) != 1:
    sys.exit(f"records differ in classes or split sizes: {shape}")
nc, ntr, nva, nte = shape.pop()


def fmt(xs, pct=True):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    m = sum(xs) / len(xs)
    f = (lambda v: f"{100 * v:.2f}") if pct else (lambda v: f"{v:,.0f}")
    return f"{f(m)} ({f(min(xs))} to {f(max(xs))})" if len(xs) > 1 else f(m)


print(f"{nc} barcodes; per arm and seed {ntr:,} training reads, {nva:,} for choosing the epoch, "
      f"{nte:,} test reads scored once. Mean over seeds, range in brackets.\n")
print("| arm | seeds | params | test accuracy % | acc. at 0.5 | recovery at 0.5 | acc. at 0.9 | recovery at 0.9 "
      "| train min | test reads/s |")
print("|---|---|---|---|---|---|---|---|---|---|")
for arch in ("dpc", "dpcp_paa", "dpcp", "dpcp2d"):
    rs = by.get(arch, [])
    if not rs:
        continue
    th = lambda r, c, k: next(t[k] for t in r["test_thresholds"] if abs(t["cut"] - c) < 1e-9)
    print(f"| {NAMES[arch]} | {', '.join(str(r['args']['seed']) for r in rs)} | {rs[0]['n_params']:,} "
          f"| {fmt([r['test_acc'] for r in rs])} "
          f"| {fmt([th(r, .5, 'accuracy') for r in rs])} | {fmt([th(r, .5, 'recovery') for r in rs])} "
          f"| {fmt([th(r, .9, 'accuracy') for r in rs])} | {fmt([th(r, .9, 'recovery') for r in rs])} "
          f"| {fmt([r['train_seconds'] / 60 for r in rs], False)} "
          f"| {fmt([r['test_reads_per_second'] for r in rs], False)} |")
dev = {r["device"] for r in recs}
print(f"\nDevice: {', '.join(dev)}. Throughput is GPU inference from the prepared table in batches of "
      f"1,024 (GASF and the 224 x 224 fold built on the GPU); it leaves out file reading and segmentation.")
