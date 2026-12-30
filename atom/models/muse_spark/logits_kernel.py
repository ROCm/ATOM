# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fused Muse Spark logits epilogue: output multiplier, tanh softcap and the
bf16 cast in one pass over the rank's local logits `(tokens, vocab/tp)`.

The reference is `muse_logits` rounded to bf16:
``tanh(x * (multiplier / cap)) * cap`` in fp32, or ``x * multiplier`` with no
softcap. The kernel reads the fp32 GEMM output once and writes bf16 once,
with no fp32 softcapped matrix in between. `tanh` is the stable
``sign(z) * (1 - exp(-2|z|)) / (1 + exp(-2|z|))``, with the Taylor form
``z - z^3/3`` below 1/16 to keep tiny values accurate in fp32; its result is
within 1 bf16 ULP of the fp32 reference.

The CPU tests run the kernel source through `tests/triton_cpu_emulator.py`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _muse_logits_bf16_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    scale,
    cap,
    BLOCK: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x * scale
    if HAS_CAP:
        az = tl.abs(z)
        # exp(-2 |z|) = 2 ** (-2 log2(e) |z|)
        TWO_LOG2E: tl.constexpr = 2.8853900817779268
        e = tl.math.exp2(-TWO_LOG2E * az)
        t_big = (1.0 - e) / (1.0 + e)
        t_small = az - az * az * az * (1.0 / 3.0)
        t_abs = tl.where(az < 0.0625, t_small, t_big)
        t = tl.where(z < 0.0, -t_abs, t_abs)
        y = t * cap
    else:
        y = z
    tl.store(dst_ptr + offs, y.to(tl.bfloat16), mask=mask)


# gfx950 wavefront=64: 4 warps (256 threads) covers a 1024-element tile with 4
# elements per lane and full vectorized BF16 stores without VGPR spilling.
_SOFTCAP_NUM_WARPS = 4


def _launch_softcap_kernel(
    src: torch.Tensor,
    dst: torch.Tensor,
    scale: float,
    cap: float,
    has_cap: bool,
    block: int = 1024,
) -> None:
    """Launch `_muse_logits_bf16_kernel` over ``src`` into ``dst``."""
    n = src.numel()
    grid = (triton.cdiv(n, block),)
    _muse_logits_bf16_kernel[grid](
        src,
        dst,
        n,
        scale,
        cap,
        BLOCK=block,
        HAS_CAP=has_cap,
        num_warps=_SOFTCAP_NUM_WARPS,
    )


def muse_logits_bf16(
    logits: torch.Tensor,
    multiplier: float,
    cap: float | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``muse_logits(logits, multiplier, cap)`` rounded to bf16.

    The fp32 ``logits`` are transformed and cast in one fused kernel into
    ``out`` (allocated when not given), within 1 bf16 ULP of the fp32 torch
    reference.
    """
    multiplier = float(multiplier)
    has_cap = cap is not None and float(cap) > 0
    if has_cap:
        cap_value = float(cap)
        scale = multiplier / cap_value
    else:
        cap_value = 0.0
        scale = multiplier
    if out is None:
        out = torch.empty(logits.shape, dtype=torch.bfloat16, device=logits.device)
    else:
        assert out.shape == logits.shape and out.dtype == torch.bfloat16, (
            tuple(out.shape),
            out.dtype,
            tuple(logits.shape),
        )
    if logits.numel() == 0:
        return out
    if not logits.is_contiguous():
        logits = logits.contiguous()
    if not out.is_contiguous():
        tmp = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        _launch_softcap_kernel(logits, tmp, scale, cap_value, has_cap)
        out.copy_(tmp)
        return out
    _launch_softcap_kernel(logits, out, scale, cap_value, has_cap)
    return out
