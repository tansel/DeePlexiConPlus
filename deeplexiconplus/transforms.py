"""Signal front ends.

`resample` is the DeePlexiConPlus input: the barcode segment resampled to a fixed length with
scipy's Fourier method, as in the 2021 to 2025 notebooks, then centred and scaled per read.

`gasf` is the DeePlexiCon input, kept as the baseline: piecewise aggregate approximation to
`size` points, min-max scaling to [-1, 1], and the Gramian Angular Summation Field
cos(phi_i + phi_j). It matches pyts.image.GramianAngularField(size, method="summation"), which
DeePlexiCon used, and runs on whole batches.
"""
import numpy as np
from scipy import signal as sps


def resample(seg, length=1024):
    """Resample one segment to `length` points and standardise it (median 0, MAD scale)."""
    x = sps.resample(np.asarray(seg, dtype=np.float64), length)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 or 1.0
    return ((x - med) / mad).astype(np.float32)


def paa(seg, size):
    """Piecewise aggregate approximation with the same bin edges as pyts."""
    x = np.asarray(seg, dtype=np.float64)
    n = len(x)
    if n == size:
        return x
    # pyts non-overlapping segmentation: edges are linspace(0, n, size + 1) truncated to integers
    bounds = np.linspace(0, n, size + 1).astype(np.int64)
    start, end = bounds[:-1], bounds[1:]
    c = np.concatenate([[0.0], np.cumsum(x)])
    return (c[end] - c[start]) / (end - start)


def gasf(seg, size=224):
    """Gramian Angular Summation Field of one segment, shape (size, size), float32."""
    x = paa(seg, size)
    lo, hi = x.min(), x.max()
    x = np.zeros_like(x) if hi == lo else 2 * (x - lo) / (hi - lo) - 1
    x = np.clip(x, -1, 1)
    s = np.sqrt(np.clip(1 - x * x, 0, 1))
    return (np.outer(x, x) - np.outer(s, s)).astype(np.float32)
