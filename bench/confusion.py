"""Confusion matrices for finished benchmark runs, from each run's own test predictions.

For every run folder given, reads split.npz (classes, test read ids) and test_prob.npy, looks up
each test read's barcode in the prepared tables, and writes cm_<cut>.csv for the cuts 0, 0.5 and
0.9 (rows: true barcode, columns: called barcode, reads below the cut left out). It recomputes
test accuracy and the threshold table and stops if they differ from record.json, so the matrices
are tied to the run that made the record.

Usage: python bench/confusion.py <table dir> <run dir> [<run dir> ...]
"""
import glob
import json
import os
import sys

import numpy as np

CUTS = (0.0, 0.5, 0.9)


def barcode_lookup(tab):
    ids, bcs = [], []
    for p in sorted(glob.glob(os.path.join(tab, "*.npz"))):
        z = np.load(p, allow_pickle=False)
        ids.append(z["ids"])
        bcs.append(z["barcode"])
    return dict(zip(np.concatenate(ids).tolist(), np.concatenate(bcs).tolist()))


def main(tab, runs):
    lookup = barcode_lookup(tab)
    for run in runs:
        s = np.load(os.path.join(run, "split.npz"), allow_pickle=False)
        rec = json.load(open(os.path.join(run, "record.json")))
        prob = np.load(os.path.join(run, "test_prob.npy"))
        classes = s["classes"].tolist()
        cmap = {b: i for i, b in enumerate(classes)}
        y = np.array([cmap[int(lookup[i])] for i in s["test_ids"].tolist()])
        top, pred = prob.max(1), prob.argmax(1)
        acc = float((pred == y).mean())
        assert abs(acc - rec["test_acc"]) < 1e-9, (run, acc, rec["test_acc"])
        for row in rec["test_thresholds"]:
            k = top >= row["cut"]
            assert abs(k.mean() - row["recovery"]) < 1e-9, (run, row)
            assert abs((pred[k] == y[k]).mean() - row["accuracy"]) < 1e-9, (run, row)
        n = len(classes)
        for c in CUTS:
            k = top >= c
            cm = np.zeros((n, n), dtype=np.int64)
            np.add.at(cm, (y[k], pred[k]), 1)
            hdr = "true\\called," + ",".join(str(b) for b in classes)
            body = "\n".join(f"{classes[i]}," + ",".join(map(str, cm[i])) for i in range(n))
            open(os.path.join(run, f"cm_{c:.1f}.csv"), "w").write(hdr + "\n" + body + "\n")
        print(f"{run}: {len(y)} test reads, accuracy {acc:.4f} matches record; matrices written")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
