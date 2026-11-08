"""Networks.

`ResNet18_1D` is the DeePlexiConPlus classifier: the ResNet-18 layout of He et al. (2016) with 1D
convolutions, taking the resampled barcode signal as a (batch, 1, length) tensor. The 2021 to
2025 notebooks ran keras-resnet's 2D ResNet18 on an (length, 1, 1) input, which convolves along
the signal only; this is the same computation written directly in 1D.

`ResNet20v2_2D` is the DeePlexiCon baseline: the pre-activation bottleneck ResNet-20 (v2) from
the Keras CIFAR example that DeePlexiCon used, on the 224 x 224 GASF image, including its
8 x 8 average pool and flatten before the classifier.
"""
import torch
from torch import nn


class BasicBlock1d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(y + (x if self.short is None else self.short(x)))


class ResNet18_1D(nn.Module):
    def __init__(self, num_classes, widths=(64, 128, 256, 512)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, widths[0], 7, 2, 3, bias=False), nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, 2, 1))
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock1d(cin, w, stride), BasicBlock1d(w, w, 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(x.mean(-1))


class BasicBlock2d(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(y + (x if self.short is None else self.short(x)))


class ResNet18_2D(nn.Module):
    """ImageNet ResNet-18 layout with one input channel, for the 224 x 224 folded signal."""

    def __init__(self, num_classes, widths=(64, 128, 256, 512)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 7, 2, 3, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1))
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock2d(cin, w, stride), BasicBlock2d(w, w, 1)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(x.mean((-2, -1)))


def fourier_resample(sig, num):
    """scipy.signal.resample(sig, num) for one real 1D torch tensor, on its device."""
    nx = sig.shape[-1]
    X = torch.fft.rfft(sig.double())
    Y = torch.zeros(num // 2 + 1, dtype=X.dtype, device=sig.device)
    n = min(num, nx)
    nyq = n // 2 + 1
    Y[:nyq] = X[:nyq]
    if n % 2 == 0:
        if num < nx:
            Y[n // 2] *= 2
        elif num > nx:
            Y[n // 2] *= 0.5
    return torch.fft.irfft(Y, num) * (num / nx)


def fold_batch(segs, side=224):
    """DeePlexiConPlus 2D input: resample each segment to side*side points, scale it as
    transforms.resample does (median 0, MAD 1), and fold it row by row into a side x side image."""
    out = []
    for s in segs:
        y = fourier_resample(s, side * side)
        med = y.quantile(0.5)
        mad = (y - med).abs().quantile(0.5) * 1.4826
        y = (y - med) / (mad if mad > 0 else 1.0)
        out.append(y.float().view(side, side))
    return torch.stack(out).unsqueeze(1)


class PreactBottleneck2d(nn.Module):
    """One block of the Keras resnet_v2 example: BN-ReLU-conv1x1, BN-ReLU-conv3x3, BN-ReLU-conv1x1."""

    def __init__(self, cin, cmid, cout, stride, first_in_net):
        super().__init__()
        self.pre = None if first_in_net else nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True))
        self.c1 = nn.Conv2d(cin, cmid, 1, stride)
        self.c2 = nn.Sequential(nn.BatchNorm2d(cmid), nn.ReLU(inplace=True), nn.Conv2d(cmid, cmid, 3, 1, 1))
        self.c3 = nn.Sequential(nn.BatchNorm2d(cmid), nn.ReLU(inplace=True), nn.Conv2d(cmid, cout, 1))
        self.short = nn.Conv2d(cin, cout, 1, stride) if (stride != 1 or cin != cout) else None

    def forward(self, x):
        y = x if self.pre is None else self.pre(x)
        y = self.c3(self.c2(self.c1(y)))
        return y + (x if self.short is None else self.short(x))


class ResNet20v2_2D(nn.Module):
    def __init__(self, num_classes, image_size=224, depth=20):
        super().__init__()
        # Keras resnet_v2: bottleneck width is the stage's input width; output is 4x it in stage 0
        # (16 -> 64) and 2x after that (64 -> 128, 128 -> 256).
        n = (depth - 2) // 9
        width_in = 16
        self.stem = nn.Sequential(nn.Conv2d(1, width_in, 3, 1, 1), nn.BatchNorm2d(width_in), nn.ReLU(inplace=True))
        blocks, cin = [], width_in
        for stage in range(3):
            cmid = width_in
            width_out = width_in * (4 if stage == 0 else 2)
            for b in range(n):
                stride = 2 if (stage > 0 and b == 0) else 1
                blocks.append(PreactBottleneck2d(cin, cmid, width_out, stride, first_in_net=(stage == 0 and b == 0)))
                cin = width_out
            width_in = width_out
        self.body = nn.Sequential(*blocks)
        self.post = nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True), nn.AvgPool2d(8))
        side = (image_size // 4) // 8
        self.head = nn.Linear(cin * side * side, num_classes)

    def forward(self, x):
        x = self.post(self.body(self.stem(x)))
        return self.head(torch.flatten(x, 1))


def gasf_batch(paa):
    """GASF images on the GPU from (batch, size) PAA vectors, matching transforms.gasf."""
    lo = paa.min(1, keepdim=True).values
    hi = paa.max(1, keepdim=True).values
    rng = (hi - lo).clamp_min(1e-12)
    x = (2 * (paa - lo) / rng - 1).clamp(-1, 1)
    s = (1 - x * x).clamp_min(0).sqrt()
    return (x.unsqueeze(2) * x.unsqueeze(1) - s.unsqueeze(2) * s.unsqueeze(1)).unsqueeze(1)


def build(arch, num_classes):
    if arch in ("dpcp", "dpcp_paa"):
        # dpcp_paa: the same 1D network on DeePlexiCon's 224-point PAA vector, no GASF. It separates
        # the effect of dropping the image transform from the effect of the longer input.
        return ResNet18_1D(num_classes)
    if arch == "dpc":
        return ResNet20v2_2D(num_classes)
    if arch == "dpcp2d":
        return ResNet18_2D(num_classes)
    raise ValueError(arch)
