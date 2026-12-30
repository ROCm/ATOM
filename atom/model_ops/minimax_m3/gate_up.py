# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's MLPs on gfx1250 with the activation in the gate/up GEMM, ATOM_MINIMAX_M3_FUSED_GATE_UP.

The GEMM's epilogue applies SwiGLU and the group-32 MXFP8 quant to its accumulators (aiter's dense MXFP8
compute kernel, ``run_gemm_a8w8_mxfp8_32_swiglu_gfx1250``), so the bf16 gate/up matrix is neither stored nor
read back by ``swiglu_oai_split_mxfp8``. The bytes are those of the two launches. Its weight holds gate and up
rows in alternating blocks: a second copy of gate_up's beside it, made once the weights are final.
"""

from __future__ import annotations

import torch

from atom.model_ops import ext_kernels
from atom.utils.custom_register import direct_register_custom_op

# What aiter's epilogue applies (gate * sigmoid(ALPHA * gate) * (up + BETA)).
_ALPHA, _BETA = 1.702, 1.0


def _kernels():
    """aiter's module; one older than the epilogue fails here, at load, with the switch on."""
    return ext_kernels.aiter("ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250")


def fused_weights(mlp) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The gate/up weight and scale the epilogue reads for a loaded ``MiniMaxM3MLP``, or None where the switch
    is off or the two launches keep serving it (another arch or TP size, weight format or activation, or a
    runner that gets other weights later: the copy is made once).
    """
    from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.config import get_current_atom_config
    from atom.utils import envs

    if not envs.ATOM_MINIMAX_M3_FUSED_GATE_UP or get_gfx_runtime() != "gfx1250":
        return None
    if get_current_atom_config().weight_sync_runner:
        return None
    gemm, gate_up = _kernels(), mlp.gate_up_proj
    weight, scale = gate_up.weight, gate_up.weight_scale
    if (
        get_tensor_model_parallel_world_size() != 1
        or not mlp.fuse_swiglu_mxfp8
        or gate_up.native_a8_group_rows != 1
        or gate_up.runs_bf16
        or gate_up.bias is not None
        or weight.dtype != torch.float8_e4m3fn
        or not getattr(weight, "is_shuffled", False)
        or scale.dtype != torch.float8_e8m0fnu
        or (mlp.swiglu_alpha, mlp.swiglu_beta) != (_ALPHA, _BETA)
        or not mlp.swiglu_limit
        or not gemm.mxfp8_32_swiglu_supported(4096, *weight.shape)
    ):
        return None
    return gemm.interleave_gate_up_blocks(weight.data, scale.data)


def _outputs(x: torch.Tensor, weight: torch.Tensor):
    inner = weight.shape[0] // 2
    return (
        x.new_empty((x.shape[0], inner), dtype=torch.float8_e4m3fn),
        x.new_empty((x.shape[0], inner // 32), dtype=torch.float8_e8m0fnu),
    )


def minimax_m3_gate_up_swiglu(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    fused_weight: torch.Tensor,
    fused_scale: torch.Tensor,
    limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The down projection's MXFP8 input (E4M3 ``[M, I]``, E8M0 ``[M, I/32]``) from the MLP's own. A step too
    short for the epilogue to pay (aiter's ``SWIGLU_MIN_ROWS``) runs the two launches on the plain ``weight``.
    """
    if not x.shape[0]:
        return _outputs(x, weight)
    gemm = _kernels()
    if not gemm.mxfp8_32_swiglu_supported(x.shape[0], *fused_weight.shape):
        gemm_a8w8_blockscale = ext_kernels.aiter(
            "ops.gemm_op_a8w8"
        ).gemm_a8w8_blockscale

        from atom.model_ops.swiglu_oai import swiglu_oai_split_mxfp8

        gate_up = gemm_a8w8_blockscale(
            x,
            weight,
            x_scale,
            weight_scale,
            dtype=torch.bfloat16,
            isBpreshuffled=True,
        )
        return swiglu_oai_split_mxfp8(gate_up, _ALPHA, _BETA, limit)
    out, out_scale = _outputs(x, weight)
    gemm.run_gemm_a8w8_mxfp8_32_swiglu_gfx1250(
        x, fused_weight, x_scale, fused_scale, out, out_scale, limit
    )
    return out, out_scale


def _gate_up_swiglu_fake(
    x, x_scale, weight, weight_scale, fused_weight, fused_scale, limit
):
    return _outputs(x, weight)


direct_register_custom_op(
    op_name="minimax_m3_gate_up_swiglu",
    op_func=minimax_m3_gate_up_swiglu,
    mutates_args=(),
    fake_impl=_gate_up_swiglu_fake,
)
