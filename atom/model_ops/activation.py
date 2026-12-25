# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import functools
import logging

import torch
import torch.nn.functional as F
from aiter import (
    QuantType,
    dtypes,
    silu_and_mul,
)
from aiter.jit.utils.torch_guard import torch_compile_guard
from torch import nn

from atom.config import QuantizationConfig
from atom.quant_spec import LayerQuantConfig

logger = logging.getLogger(__name__)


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

    (x_fp4, x_scale), _ = fused_reduce_act_mul_and_mxfp4_quant(
        x, "silu", shuffle=shuffle
    )

    # View AITER's packed bytes as the dtypes declared by the fake implementation.
    return x_fp4.view(torch.float4_e2m1fn_x2), x_scale.view(torch.float8_e8m0fnu)


@torch.compiler.assume_constant_result
def silu_and_mul_mxfp8_available() -> bool:
    """Whether AITER's ``silu_and_mul_mxfp8`` (``module_activation``) runs
    here: its MXFP8 output is built for gfx950 and gfx1250 (AITER refuses other
    archs), and older AITER lacks the op or gfx1250 support; the unfused path
    runs otherwise.

    A constant to Dynamo: the arch probe behind it is not traceable (an older
    AITER's ``get_gfx_runtime`` stats files), and the answer does not change."""
    return _silu_and_mul_mxfp8_available()


@functools.cache
def _silu_and_mul_mxfp8_available() -> bool:
    import aiter
    from aiter.jit.utils.chip_info import get_gfx_runtime

    arch = get_gfx_runtime()
    if arch not in ("gfx950", "gfx1250", "gfx1250-strict") or not hasattr(
        aiter, "silu_and_mul_mxfp8"
    ):
        return False
    if arch == "gfx950":
        return True
    # Older AITER exposes silu_and_mul_mxfp8 on gfx1250 but rejects it at the
    # host arch check before the zero-token early return; probe once so we fall
    # back cleanly to the unfused path instead of crashing on older builds.
    if not torch.cuda.is_available():
        return False
    try:
        empty_in = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
        empty_out = torch.empty((0, 32), dtype=dtypes.fp8, device="cuda")
        empty_scale = torch.empty((0, 1), dtype=torch.uint8, device="cuda")
        aiter.silu_and_mul_mxfp8(empty_out, empty_in, empty_scale, 0.0)
        return True
    except (RuntimeError, AttributeError) as exc:
        logger.warning(
            "silu_and_mul_mxfp8 unavailable on %s (%s); falling back to unfused path",
            arch,
            exc,
        )
        return False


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
