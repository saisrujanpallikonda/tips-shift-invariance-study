import os
"""
Down-sampling (pooling) operators compared in the paper.

  strided   : plain subsampling x[:, :, ::2, ::2]
  maxpool   : 2x2 max pooling                         (baseline in the paper)
  avgpool   : 2x2 average pooling
  blurpool  : anti-aliased pooling (Zhang, ICML 2019) - blur, then subsample
  aps       : Adaptive Polyphase Sampling (Chaman & Dokmanic, CVPR 2021)
  tips      : Translation Invariant Polyphase Sampling (this paper, WACV 2025)

Any operator can be preceded by an anti-aliasing low-pass filter ("LPF-3" /
"LPF-5" rows of the paper's tables) with  --lpf 3  or  --lpf 5.

The TIPS layer follows the official implementation
(github.com/sourajitcs/tips, tips.py):
    psi(X) = ReLU(DepthwiseConv3x3(X))
    tau    = Softmax( DepthwiseConv1x1( AdaptiveAvgPool_{2x2}( psi(X) ) ) )   in [0,1]^{C x 4}
    out    = sum_k tau_k * poly_k(X)       (poly_k = the 4 polyphase components)
During training it also caches what the two TIPS regularisers need:
    L_undo = MSE( psi(X), shift(X) )      (paper Eq. for L_undo)
    L_FM   = mean( 1 - ||tau||_2 )        (official Index_Regularize)
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from shifts import shift

POOL_CHOICES = ["strided", "maxpool", "avgpool", "blurpool", "aps", "tips"]

_DISPLAY = {"strided": "Strided", "maxpool": "MaxPool", "avgpool": "AvgPool",
            "blurpool": "BlurPool", "aps": "APS", "tips": "TIPS"}


def method_label(pool: str, lpf: int = 0) -> str:
    """Name used in tables/plots, matching the paper's naming."""
    if pool == "blurpool":
        return f"BlurPool (LPF-{lpf or 3})"
    name = _DISPLAY.get(pool, pool)
    return f"{name} (LPF-{lpf})" if lpf else name


def pad_to_even(x: torch.Tensor) -> torch.Tensor:
    """Pad bottom/right by 1 pixel when H or W is odd, so polyphase splits are equal."""
    h, w = x.shape[-2:]
    ph, pw = h % 2, w % 2
    if ph or pw:
        mode = "reflect" if min(h, w) > 1 else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x


class Blur(nn.Module):
    """Depth-wise binomial (approx. Gaussian) low-pass filter, optional stride."""

    def __init__(self, channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        a = torch.tensor([math.comb(kernel_size - 1, i) for i in range(kernel_size)],
                         dtype=torch.float32)
        k = torch.outer(a, a)
        k = k / k.sum()
        self.register_buffer("kernel", k.expand(channels, 1, kernel_size, kernel_size).clone())
        self.stride = stride
        left = (kernel_size - 1) // 2
        right = kernel_size - 1 - left
        self.pads = (left, right, left, right)

    def forward(self, x):
        h, w = x.shape[-2:]
        if max(self.pads) > 0:
            mode = "reflect" if min(h, w) > max(self.pads) else "replicate"
            x = F.pad(x, self.pads, mode=mode)
        return F.conv2d(x, self.kernel.to(x.dtype), stride=self.stride, groups=x.shape[1])


class Strided(nn.Module):
    def forward(self, x):
        return x[:, :, ::2, ::2]


class APS(nn.Module):
    """Adaptive Polyphase Sampling: keep the polyphase component with the largest l_p norm."""

    def __init__(self, p: float = 2.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        x = pad_to_even(x)
        polys = torch.stack([x[:, :, i::2, j::2] for i in range(2) for j in range(2)], dim=1)  # N,4,C,h,w
        norms = torch.linalg.vector_norm(polys.flatten(2).float(), ord=self.p, dim=2)       # N,4
        idx = norms.argmax(dim=1)
        return polys[torch.arange(x.shape[0], device=x.device), idx]


class TIPS(nn.Module):
    """Translation Invariant Polyphase Sampling (stride 2)."""

    def __init__(self, channels: int, kernel_size: int = 3,
                 undo_shift_frac: float = 0.1, undo_mode: str = "circular"):
        super().__init__()
        # f_theta: depthwise 3x3 conv -> ReLU (= psi) -> avgpool to 2x2 -> depthwise 1x1 conv -> softmax
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                               groups=channels, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.conv2 = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        self.undo_shift_frac = undo_shift_frac   # paper: feature shifts ~ U(0, h/10)
        self.undo_mode = undo_mode               # official code uses circular shift
        # switched on/off by the training script
        self.collect_tau = False
        self.collect_undo = False
        self.cache = {}

    def mixing_coefficients(self, x):
        """Return (tau, psi) for an even-sized input."""
        psi = F.relu(self.conv1(x))
        # one descriptor per polyphase component of psi (same order as polys in forward),
        # standardised across the 4 phases so the logits are not near-identical
        m = torch.stack([psi[:, :, 0::2, 0::2].mean((2, 3)), psi[:, :, 1::2, 0::2].mean((2, 3)),
                         psi[:, :, 0::2, 1::2].mean((2, 3)), psi[:, :, 1::2, 1::2].mean((2, 3))], dim=-1).float()
        m = (m - m.mean(-1, keepdim=True)) / (m.std(-1, keepdim=True) + 1e-5)
        tau = torch.softmax(self.conv2(m.unsqueeze(-1)).squeeze(-1), dim=-1)   # N, C, 4
        return tau, psi

    def forward(self, x):
        x = pad_to_even(x)
        n, c, h, w = x.shape
        tau, psi = self.mixing_coefficients(x)
        if not self.training and os.environ.get('TIPS_HARD') == '1':
            tau = F.one_hot(tau.argmax(-1), tau.shape[-1]).to(tau.dtype)   # hard selection at test time
        polys = torch.stack([x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2],
                             x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]], dim=2)   # N, C, 4, h/2, w/2
        out = (tau[..., None, None] * polys).sum(dim=2)

        self.cache = {}
        if self.training:
            if self.collect_tau:
                self.cache["tau"] = tau
            if self.collect_undo:
                mh = max(1, int(round(self.undo_shift_frac * h)))
                mw = max(1, int(round(self.undo_shift_frac * w)))
                dh, dw = random.randint(-mh, mh), random.randint(-mw, mw)
                self.cache["psi"] = psi
                self.cache["x_t"] = shift(x.detach(), dh, dw, self.undo_mode)
        return out


class PoolLayer(nn.Module):
    """One 2x down-sampling step = [optional anti-aliasing LPF] + pooling operator."""

    def __init__(self, kind: str, channels: int, lpf: int = 0):
        super().__init__()
        if kind not in POOL_CHOICES:
            raise ValueError(f"unknown pool '{kind}', choose from {POOL_CHOICES}")
        self.kind = kind
        self.lpf = None
        if kind == "blurpool":
            op = Blur(channels, kernel_size=lpf or 3, stride=2)
        else:
            if lpf:
                self.lpf = Blur(channels, kernel_size=lpf, stride=1)
            op = {"strided": lambda: Strided(),
                  "maxpool": lambda: nn.MaxPool2d(2),
                  "avgpool": lambda: nn.AvgPool2d(2),
                  "aps": lambda: APS(),
                  "tips": lambda: TIPS(channels)}[kind]()
        self.op = op

    def forward(self, x):
        if self.lpf is not None:
            x = self.lpf(x)
        return self.op(x)


def tips_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, TIPS)]


def set_tips_collection(model: nn.Module, tau: bool, undo: bool):
    for m in tips_layers(model):
        m.collect_tau = tau
        m.collect_undo = undo


def clear_tips_cache(model: nn.Module):
    for m in tips_layers(model):
        m.cache = {}
