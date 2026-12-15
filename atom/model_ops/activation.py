# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from aiter import (
    QuantType,
    dtypes,
    silu_and_mul,
)
from aiter.jit.utils.torch_guard import torch_compile_guard
from torch import nn

from atom.config import QuantizationConfig
from atom.quant_spec import LayerQuantConfig

_ACT_FP8_DTYPE = dtypes.fp8
_ACT_FP8_MAX: float = float(torch.finfo(_ACT_FP8_DTYPE).max)
_ACT_FP8_MIN: float = -_ACT_FP8_MAX
# Measured on AMD Radeon AI PRO R9700 (gfx1201, wave32):
# - N=12288 (BLOCK_N=16384): nw=16 (512 threads/WG) keeps VGPR=64, 0B scratch.
# - Wave64 / smaller N / 2-pass fallback: cap at nw=8 (512 threads/WG on CDNA)
#   to avoid hitting CDNA's 1024-thread/WG ceiling.
_SILU_MUL_PT_FP8_WAVE32_LARGE_NUM_WARPS: int = 16
_SILU_MUL_PT_FP8_NUM_WARPS: int = 8


@triton.jit
def _silu_mul_pt_fp8_triton_kernel(
    x_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    x_stride,
    fp8_stride,
    N,
    BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x = x_ptr + row * x_stride
    row_out = out_fp8_ptr + row * fp8_stride
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        g = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_x + N + cols, mask=mask, other=0.0).to(tl.float32)
        v = g * tl.sigmoid(g) * u
        amax = tl.max(tl.abs(v), axis=0)
        scale = tl.maximum(amax, 1e-10) / FP8_MAX
        inv_scale = 1.0 / scale
        q = tl.clamp(v * inv_scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)
        tl.store(row_out + cols, q, mask=mask)
        tl.store(out_scale_ptr + row, scale)
        return

    amax = 0.0
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        g = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_x + N + cols, mask=mask, other=0.0).to(tl.float32)
        v = g * tl.sigmoid(g) * u
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax, 1e-10) / FP8_MAX
    inv_scale = 1.0 / scale
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        g = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_x + N + cols, mask=mask, other=0.0).to(tl.float32)
        v = g * tl.sigmoid(g) * u
        q = tl.clamp(v * inv_scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)
        tl.store(row_out + cols, q, mask=mask)
    tl.store(out_scale_ptr + row, scale)


def _silu_mul_pt_fp8_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.shape[-1] // 2
    lead = x.shape[:-1]
    return (
        x.new_empty((*lead, width), dtype=_ACT_FP8_DTYPE),
        x.new_empty((*lead, 1), dtype=torch.float32),
    )


@torch_compile_guard(gen_fake=_silu_mul_pt_fp8_fake, mutates_args=[])
def silu_mul_fp8_per_token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``silu_and_mul(x)`` with dynamic per-token FP8 quantization.

    Uses a single-pass register-resident kernel for ``N <= 16384`` (0B scratch
    on gfx1201, bit-exact parity vs 2-pass) and falls back to a 2-pass tiled
    loop for wider hidden dimensions.
    """
    lead = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M, N2 = x_2d.shape
    if N2 % 2 != 0:
        raise ValueError(
            f"silu_mul_fp8_per_token_quant requires even last dim, got {N2}"
        )
    N = N2 // 2
    out_fp8 = torch.empty((M, N), dtype=_ACT_FP8_DTYPE, device=x.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0:
        return out_fp8.view(*lead, N), out_scale.view(*lead, 1)
    single_pass = N <= 16384
    block_n = max(16, triton.next_power_of_2(N)) if single_pass else 4096
    is_wave32 = x.is_cuda and torch.cuda.get_device_properties(x.device).warp_size == 32
    num_warps = (
        _SILU_MUL_PT_FP8_WAVE32_LARGE_NUM_WARPS
        if (single_pass and block_n >= 16384 and is_wave32)
        else _SILU_MUL_PT_FP8_NUM_WARPS
    )
    _silu_mul_pt_fp8_triton_kernel[(M,)](
        x_2d,
        out_fp8,
        out_scale,
        x_2d.stride(0),
        out_fp8.stride(0),
        N,
        BLOCK_N=block_n,
        SINGLE_PASS=single_pass,
        FP8_MAX=_ACT_FP8_MAX,
        FP8_MIN=_ACT_FP8_MIN,
        num_warps=num_warps,
    )
    return out_fp8.view(*lead, N), out_scale.view(*lead, 1)


def mxfp4_act_mul_quant_fuse_fake(
    x: torch.Tensor,
    shuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N1 = x.shape
    N_half = N1 // 2
    out = torch.empty((M, N_half // 2), dtype=torch.float4_e2m1fn_x2, device=x.device)
    MXFP4_QUANT_BLOCK_SIZE = 32
    SCALE_N_valid = (N_half + MXFP4_QUANT_BLOCK_SIZE - 1) // MXFP4_QUANT_BLOCK_SIZE
    use_scale_shuffle_padding = shuffle
    if use_scale_shuffle_padding:
        SCALE_M = ((M + 255) // 256) * 256
        SCALE_N = ((SCALE_N_valid + 7) // 8) * 8
    else:
        SCALE_M = M
        SCALE_N = SCALE_N_valid
    scale = torch.empty(
        (SCALE_M, SCALE_N),
        dtype=torch.float8_e8m0fnu,
        device=x.device,
    )

    return out, scale


# It's important to use mutates_args=[] to avoid functionized_v2 op generation
@torch_compile_guard(gen_fake=mxfp4_act_mul_quant_fuse_fake, mutates_args=[])
def mxfp4_act_mul_quant_fuse(
    x: torch.Tensor,
    shuffle: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from aiter.ops.triton.fused_mxfp4_quant import (
        fused_reduce_act_mul_and_mxfp4_quant,
    )

    (x, x_scale), _ = fused_reduce_act_mul_and_mxfp4_quant(x, "silu", shuffle=shuffle)

    return x, x_scale


@torch.compiler.assume_constant_result
def silu_and_mul_mxfp8_available() -> bool:
    """Whether AITER's ``silu_and_mul_mxfp8`` (``module_activation``) runs
    here: its MXFP8 output is built for gfx950 alone (AITER refuses other
    archs), and older AITER lacks the op; the unfused path runs otherwise.

    A constant to Dynamo: the arch probe behind it is not traceable (an older
    AITER's ``get_gfx_runtime`` stats files), and the answer does not change."""
    return _silu_and_mul_mxfp8_available()


@functools.cache
def _silu_and_mul_mxfp8_available() -> bool:
    import aiter
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950" and hasattr(aiter, "silu_and_mul_mxfp8")


def silu_and_mul_mxfp8_fuse_fake(
    x: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.shape[-1] // 2
    lead = x.shape[:-1]
    return (
        x.new_empty((*lead, width), dtype=dtypes.fp8),
        x.new_empty((*lead, width // 32), dtype=torch.float8_e8m0fnu),
    )


@torch_compile_guard(gen_fake=silu_and_mul_mxfp8_fuse_fake, mutates_args=[])
def silu_and_mul_mxfp8_fuse(
    x: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[gate | up]`` BF16 -> the group-32 MXFP8 pair of
    ``silu_and_mul(x, limit)`` in one launch, bit for bit ``silu_and_mul``
    followed by ``quantize_fp8`` of its BF16 result (AITER
    ``silu_and_mul_mxfp8``). Callers check ``silu_and_mul_mxfp8_available``."""
    import aiter

    x = x.contiguous()
    width = x.shape[-1] // 2
    lead = x.shape[:-1]
    out = torch.empty((*lead, width), dtype=dtypes.fp8, device=x.device)
    scale = torch.empty(
        (*lead, width // 32), dtype=torch.float8_e8m0fnu, device=x.device
    )
    aiter.silu_and_mul_mxfp8(out, x, scale.view(torch.uint8), limit)
    return out, scale


class SiluAndMul(nn.Module):
    def __init__(
        self,
        fused_quant: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        fused_per_token_fp8: bool = False,
    ):
        super().__init__()
        self.fused_quant = fused_quant
        layer_quant_config = (
            LayerQuantConfig()
            if quant_config is None
            else quant_config.get_layer_quant_config(prefix)
        )

        quant_type = layer_quant_config.quant_type
        params_dtype = layer_quant_config.quant_dtype
        self.quant_type = quant_type
        self.params_dtype = params_dtype
        # Explicit opt-in (matching GemmaRMSNorm.mxfp8_out) so existing callers
        # like llama.py that only unpack tuples for static FP8 / MXFP4 never see
        # an unexpected (fp8, scale) tuple return type.
        self._use_fused_fp8_pt_quant = (
            self.fused_quant
            and fused_per_token_fp8
            and quant_type.value == QuantType.per_Token.value
            and params_dtype == _ACT_FP8_DTYPE
        )

    def forward_native(
        self, x: torch.Tensor, x_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    def forward(
        self, x: torch.Tensor, x_scale: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # fp8 quantization
        if x_scale is not None and self.fused_quant:
            import aiter as rocm_aiter
            from aiter.ops.triton.fused_fp8_quant import (
                fused_silu_mul_fp8_per_tensor_static_quant,
            )

            rocm_aiter_fp8_dtype = rocm_aiter.dtypes.fp8

            x = fused_silu_mul_fp8_per_tensor_static_quant(
                x, x_scale, dtype_quant=rocm_aiter_fp8_dtype
            )
            return x, x_scale
        # fp8 per-token dynamic quantization (explicit caller opt-in)
        elif x_scale is None and self._use_fused_fp8_pt_quant:
            return silu_mul_fp8_per_token_quant(x)
        # mxfp4 quantization
        elif (
            x_scale is None
            and self.fused_quant
            and self.quant_type.value == QuantType.per_1x32.value
        ):
            return mxfp4_act_mul_quant_fuse(x, shuffle=True)
        else:
            out = torch.empty(
                [*x.shape[:-1], x.shape[-1] // 2], device=x.device, dtype=x.dtype
            )
            silu_and_mul(out, x)
            return out
