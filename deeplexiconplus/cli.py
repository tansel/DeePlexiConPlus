"""Command line: deeplexiconplus {dmux,train,prepare}."""
import argparse
import sys

import numpy as np


def dmux(a):
    import torch
    from .io import iter_reads
    from .models import build, fold_batch, gasf_batch
    from .segment import cut
    from .transforms import paa, resample

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    ck = torch.load(a.model, map_location=dev, weights_only=False)
    model = build(ck["arch"], len(ck["classes"])).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    classes = ck["classes"]
    out = open(a.output, "w") if a.output else sys.stdout
    out.write("file\tReadID\tBarcode\tConfidence\t" + "\t".join(f"P_bc_{c}" for c in classes) + "\n")

    def flush(buf):
        if not buf:
            return
        if ck["arch"] == "dpcp2d":
            x = fold_batch([torch.from_numpy(b[2]).to(dev) for b in buf])
        else:
            x = torch.from_numpy(np.stack([b[2] for b in buf])).to(dev)
            x = gasf_batch(x) if ck["arch"] == "dpc" else x.unsqueeze(1)
        with torch.no_grad():
            p = torch.softmax(model(x).float(), 1).cpu().numpy()
        for (fname, rid, _), row in zip(buf, p):
            k = int(row.argmax())
            bc = f"bc_{classes[k]}" if row[k] >= a.threshold else "unknown"
            out.write(f"{fname}\t{rid}\t{bc}\t{row[k]:.4f}\t" + "\t".join(f"{v:.5f}" for v in row) + "\n")
        buf.clear()

    buf, n, n_noseg = [], 0, 0
    for fname, rid, sig in iter_reads(a.path):
        n += 1
        seg = cut(sig)
        if seg is None:
            n_noseg += 1
            out.write(f"{fname}\t{rid}\tno_segment\t0\t" + "\t".join("0" for _ in classes) + "\n")
            continue
        if ck["arch"] == "dpcp2d":
            x = seg.astype(np.float32)
        elif ck["arch"] == "dpcp":
            x = resample(seg, ck["length"])
        else:
            x = paa(seg, 224).astype(np.float32)
            if ck["arch"] == "dpcp_paa":
                x = (x - np.median(x)) / ((np.median(np.abs(x - np.median(x))) * 1.4826) or 1.0)
        buf.append((fname, rid, x))
        if len(buf) >= a.batch_size:
            flush(buf)
    flush(buf)
    print(f"reads {n}, no barcode segment {n_noseg}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deeplexiconplus")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dmux", help="assign barcodes to reads")
    d.add_argument("-p", "--path", nargs="+", required=True, help="POD5, FAST5 or BLOW5 files or folders")
    d.add_argument("-m", "--model", required=True, help="model.pt written by train")
    d.add_argument("-s", "--threshold", type=float, default=0.5)
    d.add_argument("-b", "--batch-size", type=int, default=1024)
    d.add_argument("-o", "--output")
    d.add_argument("--cpu", action="store_true")
    sub.add_parser("train", help="train a model, see deeplexiconplus.train --help", add_help=False)
    sub.add_parser("prepare", help="build a training table, see deeplexiconplus.prepare --help", add_help=False)
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("train", "prepare"):
        from importlib import import_module
        return import_module(f"deeplexiconplus.{argv[0]}").main(argv[1:])
    a = ap.parse_args(argv)
    return dmux(a)


if __name__ == "__main__":
    sys.exit(main())
