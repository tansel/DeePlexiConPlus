"""Train and score one arm of the DeePlexiCon / DeePlexiConPlus comparison.

Both arms read the same merged table and the same split file, so the reads, the classes and the
three-way split are identical; only the input representation and the network differ.

The split is by read and stratified by barcode: `train` fits the weights, `val` picks the epoch,
`test` is scored once at the end with the chosen weights and is used for nothing else.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from torch import nn

from . import __version__
from .models import build, fold_batch, gasf_batch


class Segments:
    """Variable-length barcode cuts stored end to end; x[idx] returns a list of float32 arrays."""

    def __init__(self, flat, off):
        self.flat, self.off = flat, off

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.flat[self.off[idx]:self.off[idx + 1]].astype(np.float32)
        idx = np.asarray(idx)
        keep = [self.flat[self.off[i]:self.off[i + 1]] for i in idx]
        lens = np.array([len(k) for k in keep])
        return Segments(np.concatenate(keep), np.concatenate([[0], np.cumsum(lens)]))

    def as_list(self):
        return [self[i] for i in range(len(self))]


def load_table(paths, with_segments=False):
    parts = [np.load(p) for p in paths]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    t = {k: cat(k) for k in ("ids", "barcode", "res", "paa", "seglen")}
    if with_segments:
        flats, offs, base = [], [], 0
        for p in parts:
            o = p["seg_off"]
            flats.append(p["seg"])
            offs.append(o[:-1] + base)
            base += o[-1]
        t["seg"] = Segments(np.concatenate(flats), np.concatenate(offs + [[base]]))
    return t


def make_split(barcode, min_reads, n_train, n_val, n_test, seed):
    """Per barcode with at least min_reads reads: draw n_train, n_val and n_test disjoint reads."""
    rng = np.random.default_rng(seed)
    classes = [int(b) for b in np.unique(barcode) if (barcode == b).sum() >= min_reads]
    split = {"train": [], "val": [], "test": []}
    for b in classes:
        idx = rng.permutation(np.flatnonzero(barcode == b))
        split["train"] += idx[:n_train].tolist()
        split["val"] += idx[n_train:n_train + n_val].tolist()
        split["test"] += idx[n_train + n_val:n_train + n_val + n_test].tolist()
    return classes, {k: np.array(sorted(v)) for k, v in split.items()}


def batches(x, y, bs, shuffle, rng):
    order = rng.permutation(len(y)) if shuffle else np.arange(len(y))
    for i in range(0, len(y), bs):
        j = order[i:i + bs]
        yield x[j], torch.from_numpy(y[j])


def to_input(arch, xb, dev):
    if arch == "dpcp2d":
        return fold_batch([torch.from_numpy(s).to(dev, non_blocking=True) for s in xb.as_list()])
    xb = torch.from_numpy(xb).to(dev, non_blocking=True)
    return gasf_batch(xb) if arch == "dpc" else xb.unsqueeze(1)


@torch.no_grad()
def predict(model, arch, x, bs, dev):
    model.eval()
    out = []
    for xb, _ in batches(x, np.zeros(len(x), dtype=np.int64), bs, False, None):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(torch.softmax(model(to_input(arch, xb, dev)).float(), 1).cpu())
    return torch.cat(out).numpy()


def threshold_table(prob, y, cuts=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """Recovery: share of reads whose top probability clears the cut. Accuracy: share of those
    reads assigned to the right barcode."""
    top, pred = prob.max(1), prob.argmax(1)
    rows = []
    for c in cuts:
        k = top >= c
        rows.append({"cut": c, "recovery": float(k.mean()),
                     "accuracy": float((pred[k] == y[k]).mean()) if k.any() else None})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["dpc", "dpcp", "dpcp_paa", "dpcp2d"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-reads", type=int, default=4000)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t = load_table(a.data, with_segments=a.arch == "dpcp2d")
    classes, split = make_split(t["barcode"], a.min_reads, a.n_train, a.n_val, a.n_test, a.seed)
    cmap = {b: i for i, b in enumerate(classes)}
    y_all = np.array([cmap.get(int(b), -1) for b in t["barcode"]], dtype=np.int64)
    if a.arch == "dpcp2d":
        x_all = t["seg"]
    else:
        x_all = (t["paa"] if a.arch in ("dpc", "dpcp_paa") else t["res"]).astype(np.float32)
    if a.arch == "dpcp_paa":
        med = np.median(x_all, 1, keepdims=True)
        mad = np.median(np.abs(x_all - med), 1, keepdims=True) * 1.4826
        x_all = ((x_all - med) / np.where(mad > 0, mad, 1.0)).astype(np.float32)
    xs = {k: x_all[v] for k, v in split.items()}
    ys = {k: y_all[v] for k, v in split.items()}
    np.savez(os.path.join(a.out, "split.npz"), classes=np.array(classes),
             **{f"{k}_ids": t["ids"][v] for k, v in split.items()})

    model = build(a.arch, len(classes)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(ys["train"]) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(a.seed)
    best, history, t0 = -1.0, [], time.time()
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for xb, yb in batches(xs["train"], ys["train"], a.bs, True, rng):
            yb = yb.to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = loss_fn(model(to_input(a.arch, xb, dev)), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(yb)
            n += len(yb)
        pv = predict(model, a.arch, xs["val"], 1024, dev)
        va = float((pv.argmax(1) == ys["val"]).mean())
        history.append({"epoch": ep + 1, "train_loss": tl / n, "val_acc": va, "elapsed_s": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if va > best:
            best = va
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    train_s = time.time() - t0

    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
    torch.save({"arch": a.arch, "classes": classes, "length": 224 * 224 if a.arch == "dpcp2d" else int(x_all.shape[1]),
                "state_dict": model.state_dict(), "version": __version__},
               os.path.join(a.out, "model.pt"))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    pt = predict(model, a.arch, xs["test"], 1024, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    infer_s = time.time() - t1
    np.save(os.path.join(a.out, "test_prob.npy"), pt)
    rec = {
        "arch": a.arch, "args": vars(a), "version": __version__,
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "n_classes": len(classes), "n_params": n_params,
        "n": {k: int(len(v)) for k, v in ys.items()},
        "best_val_acc": best, "best_epoch": int(np.argmax([h["val_acc"] for h in history]) + 1),
        "test_acc": float((pt.argmax(1) == ys["test"]).mean()),
        "test_thresholds": threshold_table(pt, ys["test"]),
        "train_seconds": train_s, "test_infer_seconds": infer_s,
        "test_reads_per_second": len(ys["test"]) / infer_s,
        "history": history,
    }
    with open(os.path.join(a.out, "record.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("arch", "n_classes", "n", "test_acc", "best_epoch")}))


if __name__ == "__main__":
    sys.exit(main())
