"""Build a training table from SquiggleKit-style outputs.

Inputs, one set per sequencing run, matched by run name:
  label/*_<RUN>.binned.tsv   readID, construct, barcode            (no header)
  seg/s<RUN>.tsv             ReadID, start, stop                    (header)
  squig/t<RUN>.tsv           ReadID, signal_pA values ...           (header, may repeat)

For each labelled read with a segment, the barcode stretch signal[start:stop] is turned into the
two inputs the benchmark compares, both from the same cut:
  res   the DeePlexiConPlus input, resampled to --length points
  paa   the DeePlexiCon input before the GASF step, PAA to --image points
  seg   the cut itself in pA as float16, all reads end to end, read i at seg[seg_off[i]:seg_off[i+1]],
        for front ends computed at training time (the 224 x 224 fold of dpcp2d)

Output is one .npz per run in --out, merged by `merge`.
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

from .transforms import paa, resample


def _labels(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[2].isdigit():
                out[p[0]] = (p[1], int(p[2]))
    return out


def _segs(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if p[0] == "ReadID" or len(p) < 3:
                continue
            out[p[0]] = (int(p[1]), int(p[2]))
    return out


def run_one(job):
    run, label_path, seg_path, squig_path, out, length, image, min_len = job
    labels, segs = _labels(label_path), _segs(seg_path)
    keep = {r for r in labels if r in segs}
    ids, bc, construct, res, pa, seglen, segs_out = [], [], [], [], [], [], []
    seen = set()
    n_lines = 0
    with open(squig_path) as f:
        for line in f:
            n_lines += 1
            tab = line.find("\t")
            rid = line[:tab]
            if rid not in keep or rid in seen:
                continue
            a, b = segs[rid]
            fields = line.split("\t", b + 1)
            sig = np.array(fields[1 + a:1 + b], dtype=np.float64)
            if len(sig) < min_len:
                continue
            seen.add(rid)
            ids.append(rid)
            construct.append(labels[rid][0])
            bc.append(labels[rid][1])
            res.append(resample(sig, length))
            pa.append(paa(sig, image).astype(np.float32))
            seglen.append(len(sig))
            segs_out.append(sig.astype(np.float16))
    np.savez(os.path.join(out, f"{run}.npz"), ids=np.array(ids), barcode=np.array(bc, dtype=np.int16),
             construct=np.array(construct), res=np.stack(res), paa=np.stack(pa),
             seglen=np.array(seglen, dtype=np.int32), seg=np.concatenate(segs_out),
             seg_off=np.concatenate([[0], np.cumsum(seglen)]).astype(np.int64))
    return run, n_lines, len(labels), len(keep), len(ids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding label/, seg/ and squig/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--image", type=int, default=224)
    ap.add_argument("--min-len", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for lp in sorted(glob.glob(os.path.join(a.root, "label", "*.binned.tsv"))):
        run = re.search(r"_([A-Za-z0-9]+)\.binned\.tsv$", lp).group(1)
        jobs.append((run, lp, os.path.join(a.root, "seg", f"s{run}.tsv"),
                     os.path.join(a.root, "squig", f"t{run}.tsv"), a.out, a.length, a.image, a.min_len))
    with Pool(a.procs) as p:
        for run, n_lines, n_lab, n_keep, n_out in p.imap_unordered(run_one, jobs):
            print(f"{run}: squig lines {n_lines}, labelled {n_lab}, labelled with segment {n_keep}, "
                  f"written {n_out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
