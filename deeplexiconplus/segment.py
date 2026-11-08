"""Locate the DNA barcode adapter in a direct RNA read.

A port of dRNA_segmenter from DeePlexiCon (itself from SquiggleKit), with the same constants, so
that models trained on segments cut by the old code see the same cut here. The DNA adapter
translocates at a lower mean current than the RNA, so a rolling mean below
(mean - 0.5 * sd) marks it.
"""
import numpy as np

WINDOW = 2000
SEG_DIST = 1500      # merge two dips closer than this
HI_THRESH = 200000   # longest segment kept
LO_THRESH = 2000     # shortest segment kept
OFFSET = -1000       # half the rolling window, as in the trained models


def _rolling_mean(x, w):
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def find_barcode(signal, window=WINDOW):
    """Return (start, stop) of the barcode segment in sample coordinates, or None.

    Raw values outside (0, 1200) are dropped first, as in the original code, so coordinates refer
    to the filtered signal.
    """
    sig = np.asarray(signal)
    sig = sig[(sig > 0) & (sig < 1200)]
    if len(sig) < window + LO_THRESH:
        return None
    t = _rolling_mean(sig, window)
    valid = t[~np.isnan(t)]
    bot = valid.mean() - 0.5 * valid.std(ddof=1)
    segs = []
    begin, start, end = False, 0, 0
    for i, v in enumerate(t):
        if np.isnan(v):
            continue
        if v < bot and not begin:
            start, begin = i, True
        elif v < bot:
            end = i
        elif v > bot and begin:
            if segs and start - segs[-1][1] < SEG_DIST:
                segs[-1][1] = end
            else:
                segs.append([start, end])
            start, end, begin = 0, 0, False
    for a, b in segs:
        if LO_THRESH <= b - a <= HI_THRESH:
            return a + OFFSET, b + OFFSET
    return None


def cut(signal, window=WINDOW):
    """Return the barcode stretch of the filtered signal, or None if no segment is found."""
    sig = np.asarray(signal)
    sig = sig[(sig > 0) & (sig < 1200)]
    se = find_barcode(sig, window)
    if se is None:
        return None
    a, b = max(se[0], 0), se[1]
    return sig[a:b] if b > a else None
