# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3: o_proj's MXFP8 input straight from the NVFP4 sparse decode attention.

On where it was measured (``kernel_served``: gfx950 with an aiter whose ``sparse_pa_nvfp4_decode`` takes
``quant_out``; ``MiniMaxM3SparseAttention._attn_qout`` adds TP4 and the layer's own conditions).

On pure-decode steps of ``ROWS`` rows the attention (aiter ``sparse_pa_nvfp4_decode(quant_out=...)``) writes the
e4m3 codes and E8M0 scales of o_proj's input and parks them on its impl; ``oproj_input`` hands them to the
o_proj. Everything else (prefill, pad rows, dummy runs, rows outside ``ROWS``) quantizes the bf16 attention output
exactly as ``native_quant_linear`` would (``quantize_fp8``): the codes are byte-identical.
The choice is made inside the custom op at run time, so the compiled graph has one shape for every row count.
"""

import functools
import inspect
import math

import torch
from aiter import dtypes
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.config import get_current_atom_config
from atom.model_ops.blockscale import quantize_fp8

FP8_DTYPE = dtypes.fp8
# Decode rows (inclusive) where the attention writes the MXFP8 output: every row count the kernel takes.
# Measured (MI355X, CUDA-graph replay, 1 kv head x 16 q heads, k7 rows 8..128 step 8, ctx 8k / 32k / 128k):
# attention(quant_out) is 1.4-2.1 us faster than attention(bf16) + quantize_fp8 at every point, same bytes.
ROWS = (8, 128)


@functools.cache
def kernel_served() -> bool:
    """gfx950, and this aiter's NVFP4 sparse decode attention writes the MXFP8
    output (``quant_out``): the arch the hand-off was validated on. False on a
    host without a GPU (``get_gfx_runtime`` raises there; ``Config.compute_hash``
    asks on any host)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    try:
        if get_gfx_runtime() != "gfx950":
            return False
    except RuntimeError:
        return False
    try:
        from aiter.ops.flydsl import sparse_pa_nvfp4_decode
    except ImportError:
        return False
    return "quant_out" in inspect.signature(sparse_pa_nvfp4_decode).parameters


def _fake(attn_output: torch.Tensor, layer_name: str):
    m, k = attn_output.shape[0], math.prod(attn_output.shape[1:])
    return (
        torch.empty((m, k), dtype=FP8_DTYPE, device=attn_output.device),
        torch.empty(
            (m, k // 32), dtype=torch.float8_e8m0fnu, device=attn_output.device
        ),
    )


@torch_compile_guard(gen_fake=_fake, mutates_args=[])
def oproj_input(
    attn_output: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = attn_output.shape[0], math.prod(attn_output.shape[1:])
    layer = get_current_atom_config().compilation_config.static_forward_context.get(
        layer_name
    )
    # (No registered layer: nothing can have parked codes; quantize here.)
    if layer is not None:
        impl = layer.impl
        res = impl.oproj_input_result
        impl.oproj_input_result = None
        # (an empty step -- a dummy run -- has nothing the codes could feed)
        if res is not None and m:
            if res[2] != m:
                # the attention wrote only the codes: its bf16 output is unset
                raise RuntimeError(
                    f"{layer_name}: attention parked codes for {res[2]} rows, "
                    f"o_proj has {m}"
                )
            return res[0], res[1]
    return quantize_fp8(attn_output.reshape(m, k))
