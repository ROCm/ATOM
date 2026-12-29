# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the one-launch Gemma RMSNorms (``kernels/gemma_norm.py``), ATOM_MINIMAX_M3_FLY_NORM.

At TP 1 both norms of a MiniMax-M3 layer are a residual add, a Gemma RMSNorm and its group-32 MXFP8 (E4M3,
E8M0); a MoE layer's post-attention norm also writes the normalised bf16 row. Without the switch that one is
aiter's ``fused_qk_rmsnorm_group_quant``, the others are ATOM's Triton kernel (``gemma_rmsnorm_mxfp8``), which a
compiled model launches with an fp64 ``eps``.

The launches here write the same bytes as those two. An eager call of the Triton kernel takes an fp32 ``eps``
and differs from the compiled one in rare last bits; these always write what the compiled one does.
"""

from __future__ import annotations

import torch

from atom.utils.custom_register import direct_register_custom_op

#: The hidden size whose norms the kernels follow: the order of the square sum depends on it.
HIDDEN = 6144
#: The rows the kernels' buffer resources are sized to; a longer step takes several launches.
MAX_ROWS = 65536

_RUNS: dict = {}


def served(weight: torch.Tensor) -> bool:
    """Whether a TP 1 decoder layer whose norms hold weights like ``weight`` runs them here: the switch,
    gfx1250, bf16 weights of the kernels' hidden size. Read when the layer is built.
    """
    from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.utils import envs

    return (
        bool(envs.ATOM_MINIMAX_M3_FLY_NORM)
        and get_tensor_model_parallel_world_size() == 1
        and weight.dtype == torch.bfloat16
        and weight.shape[0] == HIDDEN
        and get_gfx_runtime() == "gfx1250"
    )


def _launch(x, residual, weight, eps, q, qs, res_out, normed=None) -> None:
    """The norm of the rows ``x + residual`` into the given outputs: aiter's with ``normed`` (bf16 rows out),
    the Triton one's without."""
    from .kernels.gemma_norm import MAX_BLOCKS, make_gemma_norm

    if x.shape[1] != HIDDEN:
        raise ValueError(f"the norm kernels take {HIDDEN} columns, not {x.shape[1]}")
    key = (x.device.index, normed is not None)
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make_gemma_norm(
            max_rows=MAX_ROWS, write_bf16=normed is not None
        )

    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    rowwise = (x, residual), (res_out, q, qs, q if normed is None else normed)
    for at in range(0, x.shape[0], MAX_ROWS):
        rows = min(x.shape[0] - at, MAX_ROWS)
        inputs, outputs = ([t[at:].data_ptr() for t in ts] for ts in rowwise)
        _run_compiled(
            run,
            *inputs,
            weight.data_ptr(),
            *outputs,
            rows,
            min(rows, MAX_BLOCKS),
            HIDDEN,
            float(eps),
            float(eps),
            fx.Stream(torch.cuda.current_stream()),
        )


def _outputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The norm's fresh outputs for hidden states like ``x``: E4M3, its E8M0 scales, the residual."""
    return (
        torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty(
            (*x.shape[:-1], x.shape[-1] // 32),
            dtype=torch.float8_e8m0fnu,
            device=x.device,
        ),
        torch.empty_like(x, memory_format=torch.contiguous_format),
    )


def _rows(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(-1, x.shape[-1])


def minimax_m3_norm_mxfp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residual add + Gemma RMSNorm + group-32 MXFP8: (E4M3, E8M0 scale, residual), the bytes of a compiled
    ``gemma_rmsnorm_mxfp8``. The QKV projection's input, and a dense layer's gate/up's.
    """
    outs = _outputs(hidden_states)
    _launch(
        _rows(hidden_states),
        _rows(residual),
        weight,
        eps,
        *(t.view(-1, t.shape[-1]) for t in outs),
    )
    return outs


def minimax_m3_norm_bf16_mxfp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same with the normalised row too: (E4M3, E8M0 scale, bf16 row, residual), the bytes of aiter's
    ``fused_qk_rmsnorm_group_quant``. A MoE layer's post-attention norm: MXFP8 for the shared expert, bf16 for the
    router and the routed ones.
    """
    q, qs, res_out = _outputs(hidden_states)
    normed = torch.empty_like(res_out)
    _launch(
        _rows(hidden_states),
        _rows(residual),
        weight,
        eps,
        *(t.view(-1, t.shape[-1]) for t in (q, qs, res_out, normed)),
    )
    return q, qs, normed, res_out


def _norm_mxfp8_fake(hidden_states, residual, weight, eps):
    return _outputs(hidden_states)


def _norm_bf16_mxfp8_fake(hidden_states, residual, weight, eps):
    q, qs, res_out = _outputs(hidden_states)
    return q, qs, torch.empty_like(res_out), res_out


direct_register_custom_op(
    op_name="minimax_m3_norm_mxfp8",
    op_func=minimax_m3_norm_mxfp8,
    mutates_args=(),
    fake_impl=_norm_mxfp8_fake,
)
direct_register_custom_op(
    op_name="minimax_m3_norm_bf16_mxfp8",
    op_func=minimax_m3_norm_bf16_mxfp8,
    mutates_args=(),
    fake_impl=_norm_bf16_mxfp8_fake,
)
