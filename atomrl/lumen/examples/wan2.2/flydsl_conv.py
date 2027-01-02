# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SimWAM's Wan2.2 VAE on aiter's FlyDSL implicit-GEMM convolution through Lumen.

``LumenConfig(aiter_conv="flydsl")`` (``atomrl.lumen.ops.conv``) puts every Conv2d and
Conv3d on aiter's ``flydsl_conv_implicit``. What this module adds is specific to
SimWAM's ``CausalConv3d``, plus the diagnostics the checks use:

* **T = 1 without a feature cache** -- the 1-frame encode the NAVSIM GRPO rollout and the
  navtest eval run, and the first chunk of any encode. A ``CausalConv3d`` prepends
  ``kT - 1`` zero frames, so only the last temporal tap of the kernel ever meets data:
  the call is the 2-D convolution with ``weight[:, :, -1]``, run by a Conv2d that
  Lumen patches like any other.
* Every other call keeps the module's own causal padding and cache concat; only the
  convolution under it moves to the kernel.

The kernel picks launch tiles from per-model tuned tables
(``aiter/configs/model_configs/*_bf16_tuned_conv3d.csv``). The Wan2.2 table comes with
ROCm/aiter#7372. Without it every lookup falls back to the heuristic tile: the encode is
still correct but slower. aiter logs how each lookup resolves.

The kernel is forward-only: a call that is not BF16, not on the GPU, or needs a gradient
takes Lumen's Triton / torch route. ``atomrl.lumen.ops.conv.conv_calls`` counts FlyDSL
calls as ``aiter``; :class:`Trace` counts the calls the kernel rejected.
"""

import logging
import types
import weakref

import torch
import torch.nn.functional as F
from atomrl.lumen.config import LumenConfig
from torch import nn

# Every convolution patch_vae bound, including the T=1 Conv2d off the module tree.
_patched = weakref.WeakSet()


def _flydsl_config():
    return LumenConfig(scaling="none", aiter_conv="flydsl")


def _is_causal_conv3d(m):
    # SimWAM's CausalConv3d keeps its causal padding as a 6-tuple ``_padding`` and
    # convolves with ``padding=0``; matched on that rather than on a class name.
    return isinstance(m, nn.Conv3d) and len(getattr(m, "_padding", ())) == 6


def _t1_spatial_pad(m):
    """The (padH, padW) of the 2-D convolution a T=1 uncached call reduces to, or None."""
    pad_w_l, pad_w_r, pad_h_t, pad_h_b, pad_t_front, pad_t_back = m._padding
    if (
        pad_w_l != pad_w_r
        or pad_h_t != pad_h_b
        or pad_t_back != 0
        or pad_t_front != m.kernel_size[0] - 1
    ):
        return None
    if m.stride[0] != 1 or m.dilation[0] != 1 or tuple(m.padding) != (0, 0, 0):
        return None
    return (pad_h_t, pad_w_l)


def _bind_t1_conv2d(m, spatial_pad):
    # The VAE is frozen, so the last temporal tap is materialised once, in a Conv2d kept
    # off the module tree: state_dict and .to() do not see it.
    conv2d = nn.Conv2d(
        m.in_channels,
        m.out_channels,
        m.kernel_size[1:],
        stride=m.stride[1:],
        padding=spatial_pad,
        dilation=m.dilation[1:],
        groups=m.groups,
        bias=False,
        device="meta",
    )
    conv2d.weight = nn.Parameter(
        m.weight.detach()[:, :, -1].contiguous(), requires_grad=False
    )
    conv2d.bias = m.bias
    vars(m)["_t1_conv2d"] = conv2d
    original = m.forward

    def forward(self, x, cache_x=None, _orig=original):
        # A cache means the leading frames are features, not zeros: the identity does not hold.
        if cache_x is not None or x.dim() != 5 or x.shape[2] != 1:
            return _orig(x, cache_x)
        return self._t1_conv2d(x[:, :, 0]).unsqueeze(2)

    m.forward = types.MethodType(forward, m)
    return conv2d


def patch_vae(vae):
    """Put every convolution of ``vae`` (a SimWAM ``WanVideoVAE38``) on the FlyDSL kernel.

    Rewrites the T=1 calls of each ``CausalConv3d`` that allows it, then patches the VAE
    and those Conv2d with ``LumenConfig(aiter_conv="flydsl")``. Returns
    ``(n_causal_conv3d, n_conv2d, n_t1_rewrites)``. Only ``forward`` and
    ``_conv_forward`` are rebound; parameters and the module tree are untouched.

    Call after the model has been moved to its target device (and dtype): the T=1
    rewrite captures its 2-D weight at patch time, and a later ``.to()`` leaves it
    behind.
    """
    n_c3 = n_c2 = 0
    t1 = []
    for m in list(vae.modules()):
        if _is_causal_conv3d(m):
            n_c3 += 1
            pad = _t1_spatial_pad(m)
            if pad is not None:
                t1.append(_bind_t1_conv2d(m, pad))
        elif (
            type(m) is nn.Conv2d
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
        ):
            n_c2 += 1
    _flydsl_config().enable(nn.ModuleList([vae, *t1]))
    for m in [*vae.modules(), *t1]:
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            _patched.add(m)
    return n_c3, n_c2, len(t1)


class _Rejections(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("FlyDSL conv rejected"):
            self.count += 1


class Trace:
    """While active, collect the distinct convolutions (as the kernel receives them) that
    the modules :func:`patch_vae` bound run, and count the calls the kernel rejected."""

    def __enter__(self):
        self.calls = {}
        self._saved = []
        for m in list(_patched):
            inner = m._conv_forward

            def traced(x, w, b, _m=m, _inner=inner):
                key = (tuple(x.shape), tuple(w.shape), tuple(_m.stride), tuple(_m.padding),
                       tuple(_m.dilation), _m.groups, b is not None)  # fmt: skip
                self.calls[key] = self.calls.get(key, 0) + 1
                return _inner(x, w, b)

            self._saved.append((m, inner))
            m._conv_forward = traced
        self._rejections = _Rejections()
        logging.getLogger("atomrl.lumen.ops.conv").addHandler(self._rejections)
        return self

    @property
    def rejected(self):
        return self._rejections.count

    def __exit__(self, *exc):
        logging.getLogger("atomrl.lumen.ops.conv").removeHandler(self._rejections)
        for m, inner in self._saved:
            m._conv_forward = inner
        return False


def ternary_check(call, generator):
    """One traced call on {-1, 0, 1} BF16 data through ``LumenConfig(aiter_conv="flydsl")``
    against a CPU fp32 reference.

    Every product and partial sum is an integer far below 2**24, so an implicit-GEMM
    kernel accumulating in fp32 gets the exact sum, and the BF16 rounding is the same on
    both sides: the result has to equal the reference bit for bit.
    Returns (aiter_calls, max|d|, kernel output, reference); a call the kernel rejected
    is logged by Lumen and caught by :class:`Trace`.
    """
    from atomrl.lumen.ops.conv import conv_calls

    x_shape, w_shape, stride, padding, dilation, groups, has_bias = call
    x = torch.randint(-1, 2, x_shape, generator=generator).to(torch.bfloat16)
    w = torch.randint(-1, 2, w_shape, generator=generator).to(torch.bfloat16)
    b = (
        torch.randint(-1, 2, (w_shape[0],), generator=generator).to(torch.bfloat16)
        if has_bias
        else None
    )
    op = F.conv3d if len(w_shape) == 5 else F.conv2d
    ref = op(
        x.float(),
        w.float(),
        None if b is None else b.float(),
        stride,
        padding,
        dilation,
        groups,
    ).bfloat16()
    Conv = nn.Conv3d if len(w_shape) == 5 else nn.Conv2d
    conv = Conv(
        w_shape[1] * groups,
        w_shape[0],
        w_shape[2:],
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=False,
        device="meta",
    )
    conv.weight = nn.Parameter(w.cuda(), requires_grad=False)
    if b is not None:
        conv.bias = nn.Parameter(b.cuda(), requires_grad=False)
    _flydsl_config().enable(conv)
    before = conv_calls()["aiter"]
    with torch.no_grad():
        got = conv(x.cuda()).cpu()
    return (
        conv_calls()["aiter"] - before,
        (got.float() - ref.float()).abs().max().item(),
        got,
        ref,
    )
