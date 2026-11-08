"""Read raw signal in picoamps from POD5, FAST5 (single or multi read) or BLOW5/SLOW5."""
import os
from pathlib import Path

import numpy as np


def _pod5(path):
    import pod5
    with pod5.Reader(path) as r:
        for read in r.reads():
            yield str(read.read_id), read.signal_pa.astype(np.float64)


def _fast5(path):
    import h5py
    with h5py.File(path, "r") as f:
        groups = [f[k] for k in f if k.startswith("read_")] or [f]
        for g in groups:
            if "Raw" in g:
                raw_grp = g["Raw"]
                ch = g["channel_id"].attrs
            else:
                reads = g["Raw/Reads"]
                raw_grp = reads[list(reads)[0]]
                ch = f["UniqueGlobalKey/channel_id"].attrs
            rid = raw_grp.attrs["read_id"]
            rid = rid.decode() if isinstance(rid, bytes) else str(rid)
            raw = raw_grp["Signal"][()].astype(np.float64)
            scale = ch["range"] / ch["digitisation"]
            yield rid, (raw + ch["offset"]) * scale


def _slow5(path):
    import pyslow5
    s = pyslow5.Open(path, "r")
    for rec in s.seq_reads(pA=True):
        yield rec["read_id"], np.asarray(rec["signal"], dtype=np.float64)
    s.close()


READERS = {".pod5": _pod5, ".fast5": _fast5, ".blow5": _slow5, ".slow5": _slow5}


def iter_files(paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.suffix in READERS:
                    yield f
        elif p.suffix in READERS:
            yield p


def iter_reads(paths):
    """Yield (file name, read id, signal in pA) for every read under the given files or folders."""
    for f in iter_files(paths):
        for rid, sig in READERS[f.suffix](str(f)):
            yield os.path.basename(f), rid, sig
