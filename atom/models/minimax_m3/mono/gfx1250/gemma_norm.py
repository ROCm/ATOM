# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host side of the one-launch Gemma RMSNorm (``kernels/gemma_norm.py``), ATOM_MINIMAX_M3_FLY_NORM.

At TP 1 the norm in front of a MiniMax-M3 MXFP8 linear (the QKV projection, a dense layer's gate/up) is a residual
add, a Gemma RMSNorm and its group-32 MXFP8 (E4M3, E8M0). Without the switch that is ATOM's Triton kernel
(``gemma_rmsnorm_mxfp8``), which a compiled model launches with an fp64 ``eps``.

The launch here writes the same bytes. An eager call of the Triton kernel takes an fp32 ``eps`` and differs from the
compiled one in rare last bits; this always writes what the compiled one does.
"""

from __future__ import annotations

import torch

from atom.utils.custom_register import direct_register_custom_op

#: The hidden size whose norms the kernel follows: the order of the square sum depends on it.
HIDDEN = 6144
#: The rows the kernel's buffer resources are sized to; a longer step takes several launches.
MAX_ROWS = 65536

_RUNS: dict = {}


def served(weight: torch.Tensor) -> bool:
    """Whether a decoder layer whose norms hold weights like ``weight`` runs them here: the switch, TP 1, gfx1250,
    bf16 weights of the kernel's hidden size. Read when the layer is built.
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


def _launch(x, residual, weight, eps, q, qs, res_out) -> None:
    """The norm of the rows ``x + residual`` into the given outputs."""
    from .kernels.gemma_norm import MAX_BLOCKS, make_gemma_norm

    if x.shape[1] != HIDDEN:
        raise ValueError(f"the norm kernel takes {HIDDEN} columns, not {x.shape[1]}")
    run = _RUNS.get(x.device.index)
    if run is None:
        run = _RUNS[x.device.index] = make_gemma_norm(max_rows=MAX_ROWS)

    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    for at in range(0, x.shape[0], MAX_ROWS):
        rows = min(x.shape[0] - at, MAX_ROWS)
        _run_compiled(
            run,
            x[at:].data_ptr(),
            residual[at:].data_ptr(),
            weight.data_ptr(),
            res_out[at:].data_ptr(),
            q[at:].data_ptr(),
            qs[at:].data_ptr(),
            rows,
            min(rows, MAX_BLOCKS),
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
    ``gemma_rmsnorm_mxfp8``."""
    outs = _outputs(hidden_states)
    flat = [t.view(-1, t.shape[-1]) for t in outs]
    _launch(_rows(hidden_states), _rows(residual), weight, eps, *flat)
    return outs


def _norm_mxfp8_fake(hidden_states, residual, weight, eps):
    return _outputs(hidden_states)


direct_register_custom_op(
    op_name="minimax_m3_norm_mxfp8",
    op_func=minimax_m3_norm_mxfp8,
    mutates_args=(),
    fake_impl=_norm_mxfp8_fake,
)
