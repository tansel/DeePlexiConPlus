import importlib.util
import os

import numpy as np
import pytest
import torch

from deeplexiconplus import segment, transforms
from deeplexiconplus.models import ResNet18_1D, ResNet18_2D, ResNet20v2_2D, fourier_resample, gasf_batch

HERE = os.path.dirname(__file__)


def test_gasf_matches_pyts():
    pyts_image = pytest.importorskip("pyts.image")
    rng = np.random.default_rng(1)
    for n in (224, 500, 3001, 7777):
        x = rng.normal(80, 10, n)
        ref = pyts_image.GramianAngularField(224, method="summation").fit_transform(x.reshape(1, -1))[0]
        np.testing.assert_allclose(transforms.gasf(x, 224), ref, atol=1e-5)


def test_gasf_batch_matches_numpy():
    rng = np.random.default_rng(2)
    x = rng.normal(80, 10, (3, 5000))
    p = np.stack([transforms.paa(r, 224) for r in x]).astype(np.float32)
    g = gasf_batch(torch.from_numpy(p)).numpy()[:, 0]
    for i in range(3):
        np.testing.assert_allclose(g[i], transforms.gasf(x[i], 224), atol=1e-5)


def _legacy_segmenter():
    """Load dRNA_segmenter from the original DeePlexiCon script without running its imports."""
    src = open(os.path.join(HERE, "..", "legacy", "deeplexicon_sub.py")).read()
    start = src.index("def dRNA_segmenter")
    end = src.index("def pyts_transform")
    ns = {"np": np, "pd": pytest.importorskip("pandas"), "print_verbose": lambda m: None}
    exec(src[start:end], ns)
    return ns["dRNA_segmenter"]


def test_segmenter_matches_legacy():
    legacy = _legacy_segmenter()
    rng = np.random.default_rng(3)
    for trial in range(20):
        lead, bc, tail = rng.integers(3000, 8000), rng.integers(3000, 9000), rng.integers(5000, 30000)
        sig = np.concatenate([rng.normal(110, 8, lead), rng.normal(70, 6, bc), rng.normal(105, 12, tail)])
        sig = np.clip(sig, 1, 1199).astype(int)
        old = legacy("r", sig, 2000)
        new = segment.find_barcode(sig, 2000)
        assert (old == 0 and new is None) or tuple(old) == tuple(new), (trial, old, new)


def test_resample_shape_and_scale():
    x = np.r_[np.full(3000, 70.0), np.full(3000, 100.0)] + np.random.default_rng(4).normal(0, 2, 6000)
    r = transforms.resample(x, 1024)
    assert r.shape == (1024,) and r.dtype == np.float32
    assert abs(np.median(r)) < 0.5


def test_networks_forward():
    m1 = ResNet18_1D(96)
    assert m1(torch.zeros(2, 1, 1024)).shape == (2, 96)
    m2 = ResNet20v2_2D(4)
    assert m2(torch.zeros(2, 1, 224, 224)).shape == (2, 4)
    n2 = sum(p.numel() for p in m2.parameters())
    # Keras resnet_v2 depth 20 on 224 x 224 with 4 classes: convolutional part plus a 12,544 x 4 dense layer
    assert 600_000 < n2 < 700_000, n2


def test_fourier_resample_matches_scipy():
    from scipy import signal as sps
    rng = np.random.default_rng(5)
    for n, num in ((6001, 50176), (6000, 50176), (8000, 1024), (7001, 1024), (1024, 1024)):
        x = rng.normal(80, 10, n)
        np.testing.assert_allclose(fourier_resample(torch.from_numpy(x), num).numpy(),
                                   sps.resample(x, num), atol=1e-8)


def test_dpcp2d_lifts_vector_to_image():
    from deeplexiconplus.models import build
    m = build("dpcp2d", 7, in_length=1024)
    assert m(torch.zeros(2, 1, 1024)).shape == (2, 7)
    assert m.lift.out_features == 224 * 224


def test_checkpoint_loads_without_pickle(tmp_path):
    # dmux loads model.pt with weights_only=True, so a checkpoint from train must hold only plain types.
    from deeplexiconplus.models import build
    m = build("dpcp", 4)
    p = tmp_path / "model.pt"
    torch.save({"arch": "dpcp", "classes": [1, 2, 3, 4], "length": 1024,
                "state_dict": m.state_dict(), "version": "0.1.0"}, p)
    ck = torch.load(p, weights_only=True)
    assert ck["classes"] == [1, 2, 3, 4] and ck["arch"] == "dpcp"
