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

import contextlib

import torch

from atom.model_ops import ext_kernels
from atom.utils.custom_register import direct_register_custom_op

#: The hidden size whose norms the kernels follow: the order of the square sum depends on it.
HIDDEN = 6144
#: The rows the kernels' buffer resources are sized to; a longer step takes several launches.
MAX_ROWS = 65536

_RUNS: dict = {}
_TAIL_RUNS: dict = {}

#: ATOM_MINIMAX_M3_NORM_FP4_ROWS: the fewest rows of a step whose MoE norm writes the experts' MXFP4 rows. Up to 512
#: aiter's quant carries the route in one launch and takes no rows; past them it depends on the op and its tables.
FP4_MIN_ROWS = 513
#: rows of a step -> False once a MoE call of that many rows did not take them: the norm writes none from then on
_FP4_TAKEN: dict[int, bool] = {}
#: the last norm's (normalised row, E2M1 payload, E8M0 scale) until the MoE layer behind it takes them; the row
#: is held, so its storage names no other tensor meanwhile
_FP4_ROWS: list = [None]
_FP4 = {"on": False}


def enable_fp4_rows(on: bool) -> None:
    """Whether the model's MoE norms write MXFP4 rows at all (set when the model is built)."""
    _FP4["on"] = bool(on)


@contextlib.contextmanager
def fp4_rows_for(hidden_states: torch.Tensor):
    """Around the routed MoE call that reads ``hidden_states``: hands aiter the MXFP4 rows its norm wrote."""
    held, _FP4_ROWS[0] = _FP4_ROWS[0], None
    if held is None or held[0].data_ptr() != hidden_states.data_ptr():
        yield
        return
    moe_quantized_input = ext_kernels.aiter(
        "ops.flydsl.grouped_moe_gfx1250"
    ).moe_quantized_input

    with moe_quantized_input(hidden_states, held[1], held[2]) as rows:
        yield
    if not rows.consumed:
        _FP4_TAKEN[hidden_states.shape[0]] = False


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


def _launch(x, residual, weight, eps, q, qs, res_out, normed=None, fp4=None) -> None:
    """The norm of the rows ``x + residual`` into the given outputs: aiter's with ``normed`` (bf16 rows out),
    the Triton one's without. ``fp4``: (E2M1, E8M0) rows out too."""
    from .kernels.gemma_norm import MAX_BLOCKS, make_gemma_norm

    if x.shape[1] != HIDDEN:
        raise ValueError(f"the norm kernels take {HIDDEN} columns, not {x.shape[1]}")
    key = (x.device.index, normed is not None, fp4 is not None)
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make_gemma_norm(
            max_rows=MAX_ROWS, write_bf16=normed is not None, write_fp4=fp4 is not None
        )

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    optional = (normed, *(fp4 or (None, None)))
    outputs = (res_out, q, qs, *(q if t is None else t for t in optional))
    for at in range(0, x.shape[0], MAX_ROWS):
        rows = min(x.shape[0] - at, MAX_ROWS)
        _run_compiled(
            run,
            x[at:].data_ptr(),
            residual[at:].data_ptr(),
            weight.data_ptr(),
            *(t[at:].data_ptr() for t in outputs),
            rows,
            min(rows, MAX_BLOCKS[normed is not None]),
            HIDDEN,
            float(eps),
            float(eps),
            fx.Stream(torch.cuda.current_stream()),
        )


def _launch_with_tail(tail, residual, weight, eps, q, qs, res_out) -> bool:
    """The gather-reduce a MoE layer deferred (aiter ``MoeDeferredTail``) and this norm in one launch
    (``kernels/gather_norm.py``), or False: operands it does not take."""
    operands = tail.k5_operands()
    if (
        operands is None
        or operands[3] is None
        or residual.shape[0] > MAX_ROWS
        or residual.shape[1] != HIDDEN
    ):
        return False
    from .kernels.gather_norm import MAX_BLOCKS, make_gather_norm

    grouped, rows_of, weights, addend = operands
    rows = residual.shape[0]
    key = (residual.device.index, tail.scale)
    run = _TAIL_RUNS.get(key)
    if run is None:
        run = _TAIL_RUNS[key] = make_gather_norm(max_rows=MAX_ROWS, scale=tail.scale)

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    tail.run_gemm2()
    tail.run_before()
    _run_compiled(
        run,
        grouped.data_ptr(),
        rows_of.data_ptr(),
        weights.data_ptr(),
        addend.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        res_out.data_ptr(),
        q.data_ptr(),
        qs.data_ptr(),
        rows,
        min(rows, MAX_BLOCKS),
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return True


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

    ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM: ``hidden_states`` may be a MoE output whose gather-reduce was left to
    this launch."""
    take_deferred_moe_tail = ext_kernels.aiter(
        "ops.flydsl.moe_deferred_tail"
    ).take_deferred_moe_tail

    x, res = _rows(hidden_states), _rows(residual)
    outs = _outputs(hidden_states)
    flat = [t.view(-1, t.shape[-1]) for t in outs]
    tail = take_deferred_moe_tail(x)
    if tail is not None:
        if _launch_with_tail(tail, res, weight, eps, *flat):
            return outs
        tail.materialize()
    _launch(x, res, weight, eps, *flat)
    return outs


def minimax_m3_norm_bf16_mxfp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same with the normalised row too: (E4M3, E8M0 scale, bf16 row, residual), the bytes of aiter's
    ``fused_qk_rmsnorm_group_quant``. A MoE layer's post-attention norm: MXFP8 for the shared expert, bf16 for the
    router and the routed ones (ATOM_MINIMAX_M3_NORM_FP4_ROWS: the routed ones' MXFP4 rows as well).
    """
    x, res = _rows(hidden_states), _rows(residual)
    q, qs, res_out = _outputs(hidden_states)
    normed = torch.empty_like(res_out)
    rows, fp4 = x.shape[0], None
    if _FP4["on"] and rows >= FP4_MIN_ROWS and _FP4_TAKEN.get(rows, True):
        fp4 = tuple(
            torch.empty((rows, HIDDEN // by), dtype=torch.uint8, device=x.device)
            for by in (2, 32)
        )
    flat = [t.view(-1, t.shape[-1]) for t in (q, qs, res_out, normed)]
    _launch(x, res, weight, eps, *flat, fp4)
    _FP4_ROWS[0] = None if fp4 is None else (normed, *fp4)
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
    # takes the MoE op's output tensor itself (a deferred tail is found by its storage)
    tags=(torch.Tag.needs_fixed_stride_order,),
)
direct_register_custom_op(
    op_name="minimax_m3_norm_bf16_mxfp8",
    op_func=minimax_m3_norm_bf16_mxfp8,
    mutates_args=(),
    fake_impl=_norm_bf16_mxfp8_fake,
)
