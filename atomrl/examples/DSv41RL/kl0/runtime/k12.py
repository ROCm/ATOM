# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""k12: decode-width replacement for aiter generic split-8 mega_mhc (H=5120), bitwise equal.

mega_mhc_k12(...) takes the same arguments as aiter.ops.mega_mhc.mega_mhc with
w_preshuffle_bf16=True and returns the same (residual_out, post, comb, layer_input,
next_pre) tuple. use_k12(rows) is the dispatch condition: 1 <= rows <= 512.
Outputs and the fp32 partials buffer are allocated per call with torch.empty, like
aiter allocates its outputs, so the call is CUDA-graph capturable.
"""

import ctypes
import os

import torch

MAX_ROWS = 512
HIDDEN = 5120
_fn = None


def _launcher():
    global _fn
    if _fn is None:
        path = os.environ.get("K12_LIB") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "libmhc_k12.so"
        )
        f = ctypes.CDLL(path).mhc_k12_launch
        f.argtypes = (
            [ctypes.c_void_p] * 17
            + [ctypes.c_int]
            + [ctypes.c_float] * 5
            + [ctypes.c_int] * 5
            + [ctypes.c_void_p, ctypes.c_int]
        )
        f.restype = ctypes.c_int
        _fn = f
    return _fn


def use_k12(rows):
    return 1 <= rows <= MAX_ROWS


def _check(x, name, shape, dtype, device):
    if (
        not isinstance(x, torch.Tensor)
        or tuple(x.shape) != tuple(shape)
        or x.dtype != dtype
        or x.device != device
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise ValueError(
            f"k12: {name} must be a contiguous 16-byte aligned {dtype} {tuple(shape)} on {device}"
        )


def mega_mhc_k12(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix,
    sublayer_out=None,
    post_layer_mix=None,
    comb_res_mix=None,
    norm_weight=None,
    norm_eps=1e-6,
    *,
    w_preshuffle_bf16=True,
    out_dtype="bf16",
    scale_row_major=False,
    fixed=0,
    which=3,
    poison=None,
):
    # scale_row_major is accepted for call compatibility: gfx950 always writes (T, H/32) row-major.
    if residual.ndim != 3 or residual.shape[1] != 4 or residual.shape[2] != HIDDEN:
        raise ValueError("k12: residual must be (T, 4, 5120)")
    t, _, h = residual.shape
    dev = residual.device
    if (
        not use_k12(t)
        or not w_preshuffle_bf16
        or out_dtype not in ("bf16", "mxfp8")
        or sinkhorn_repeat <= 0
    ):
        raise ValueError(
            "k12: needs 1 <= T <= 512, a pre-shuffled fn, bf16/mxfp8 output and sinkhorn_repeat > 0"
        )
    _check(residual, "residual", (t, 4, h), torch.bfloat16, dev)
    _check(fn, "fn", (h // 32, 4, 3, 4, 16, 4), torch.int32, dev)
    _check(hc_scale, "hc_scale", (3,), torch.float32, dev)
    _check(hc_base, "hc_base", (24,), torch.float32, dev)
    _check(norm_weight, "norm_weight", (h,), torch.bfloat16, dev)
    if pre_mix is not None:
        _check(pre_mix, "pre_mix", (t, 4), torch.float32, dev)
    has_post = sublayer_out is not None
    if has_post:
        _check(sublayer_out, "sublayer_out", (t, h), torch.bfloat16, dev)
        if post_layer_mix is None or tuple(post_layer_mix.shape) not in (
            (t, 4),
            (t, 4, 1),
        ):
            raise ValueError("k12: post_layer_mix must be (T, 4) or (T, 4, 1)")
        _check(
            post_layer_mix, "post_layer_mix", post_layer_mix.shape, torch.float32, dev
        )
        _check(comb_res_mix, "comb_res_mix", (t, 4, 4), torch.float32, dev)
        residual_out = torch.empty_like(residual)
    else:
        if post_layer_mix is not None or comb_res_mix is not None:
            raise ValueError("k12: no_post requires post_layer_mix/comb_res_mix=None")
        residual_out = residual
    post_out = torch.empty((t, 4, 1), device=dev, dtype=torch.float32)
    comb_out = torch.empty((t, 4, 4), device=dev, dtype=torch.float32)
    norm = torch.empty((t, h), device=dev, dtype=torch.bfloat16)
    next_pre = torch.empty((t, 4), device=dev, dtype=torch.float32)
    quant_out = quant_scale = hc_base
    mxfp8 = out_dtype == "mxfp8"
    if mxfp8:
        quant_out = torch.empty((t, h), device=dev, dtype=torch.float8_e4m3fn)
        quant_scale = torch.empty((t, h // 32), device=dev, dtype=torch.uint8)
    blocks = (t + 15) // 16
    partials = torch.empty((8, blocks, 16, 32), device=dev, dtype=torch.float32)
    if (
        poison is not None
    ):  # test only: prove every output byte (and every partial) is written
        for x in (
            ([residual_out] if has_post else [])
            + [post_out, comb_out, norm, next_pre, partials]
            + ([quant_out, quant_scale] if mxfp8 else [])
        ):
            x.view(torch.uint8).fill_(poison)
    p = lambda x: x.data_ptr()
    rc = _launcher()(
        p(residual_out),
        p(post_out),
        p(comb_out),
        p(norm),
        p(quant_out),
        p(quant_scale),
        p(next_pre),
        p(residual),
        p(fn),
        p(hc_scale),
        p(hc_base),
        p(pre_mix if pre_mix is not None else hc_base),
        p(sublayer_out if has_post else residual),
        p(post_layer_mix if has_post else hc_base),
        p(comb_res_mix if has_post else hc_base),
        p(norm_weight),
        p(partials),
        t,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult_value),
        float(norm_eps),
        int(sinkhorn_repeat),
        int(has_post),
        int(pre_mix is None),
        int(mxfp8),
        int(fixed),
        torch.cuda.current_stream(dev).cuda_stream,
        int(which),
    )
    if rc:
        raise RuntimeError(f"k12: launch failed, hipError {rc}")
    layer_input = (norm, quant_out, quant_scale) if mxfp8 else norm
    return residual_out, post_out, comb_out, layer_input, next_pre
