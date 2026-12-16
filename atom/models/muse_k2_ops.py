# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fused-topk-routing ops for Muse-Spark (gfx950, 256 experts, top-8).

* ``muse_k2_route``: custom op around the FlyDSL kernel in
  ``muse_k2_route_kernel.py``; ``logits fp32 [M,256]`` -> ``(weights fp32 [M,8],
  ids int32 [M,8])``.  One graph node instead of the six
  (sigmoid+bias, gatherTopK, bitonicSort, gather+normalise, ids.to(int32),
  ones_like) the stock chain issues per layer.
* ``slot_ones``: a static all-ones ``[rows, 1]`` fp32 weight buffer, so
  ``FusedMoE._slot_routing`` need not launch ``ones_like`` (and, with int32 ids
  passed straight through, ``ids.to(int32)``) per layer.

Nothing here reads an environment variable; the feature switch is
``route_supported`` (static model facts + chip), and a layer that does not
qualify keeps the original code path.
"""

import torch
from aiter.jit.utils.chip_info import get_gfx

from atom.utils.custom_register import direct_register_custom_op

# Architecture constants the kernel is specialised on (Muse-Spark-Open).
EXPERTS = 256
TOP_K = 8
OUTPUT_MULTIPLIER = 0.17677669529663687
MAX_ROWS = 24576  # max_num_batched_tokens of every supported deployment
_SLOT_ROWS = MAX_ROWS * TOP_K

_ones_by_device: dict[int, torch.Tensor] = {}


def route_supported(config) -> bool:
    """Whether the FlyDSL route replaces ``muse_route`` for this model config."""
    return (
        get_gfx() == "gfx950"
        and config.num_local_experts == EXPERTS
        and config.num_experts_per_tok == TOP_K
        and float(config.output_multiplier) == OUTPUT_MULTIPLIER
        and float(config.routed_scaling_factor) == 1.0
    )


def _route_impl(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
    from aiter.ops.flydsl.kernels.topk.topk_launch import _launcher_on

    from atom.models.muse_k2_route_kernel import build_muse_route_module

    # The kernel reads raw pointers: refuse anything it was not written and tested for.
    assert (
        logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.shape[1] == EXPERTS
    ), f"muse_k2_route: logits must be fp32 [rows, {EXPERTS}], got {logits.dtype} {tuple(logits.shape)}"
    assert bias.dtype == torch.float32 and bias.shape == (
        EXPERTS,
    ), f"muse_k2_route: bias must be fp32 [{EXPERTS}], got {bias.dtype} {tuple(bias.shape)}"
    assert (
        logits.is_contiguous() and bias.is_contiguous()
    ), "muse_k2_route: logits and bias must be contiguous"
    assert (
        logits.device == bias.device and logits.is_cuda
    ), "muse_k2_route: logits and bias must be on one cuda device"
    rows = logits.shape[0]
    weights = torch.empty((rows, TOP_K), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return weights, ids
    device = logits.device.index
    if torch._C._cuda_getDevice() != device:
        # FlyDSL loads a build into, and launches on, the current device.
        with torch.cuda.device(device):
            return _route_impl(logits, bias)
    exe = _launcher_on(build_muse_route_module(), device)
    _run_compiled(
        exe,
        logits.data_ptr(),
        bias.data_ptr(),
        weights.data_ptr(),
        ids.data_ptr(),
        rows,
        current_stream_arg(logits.device),
    )
    return weights, ids


def _route_fake(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = logits.shape[0]
    return (
        logits.new_empty((rows, TOP_K), dtype=torch.float32),
        logits.new_empty((rows, TOP_K), dtype=torch.int32),
    )


muse_k2_route = direct_register_custom_op("muse_k2_route", _route_impl, [], _route_fake)


def warm_up(device: torch.device) -> None:
    """Build and load the kernel before any graph capture (first call JIT-compiles)."""
    logits = torch.zeros((1, EXPERTS), dtype=torch.float32, device=device)
    bias = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
    _route_impl(logits, bias)
    slot_ones(1, device)


def slot_ones(rows: int, device) -> torch.Tensor:
    """``[rows, 1]`` fp32 ones, a view of one persistent buffer per device
    (allocated on first use, i.e. at warm-up and never inside a graph capture)."""
    device = torch.device(device)
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ones_by_device.get(key)
    if buf is None:
        with torch.cuda.device(key):
            buf = torch.ones((_SLOT_ROWS, 1), dtype=torch.float32, device=f"cuda:{key}")
        _ones_by_device[key] = buf
    assert rows <= _SLOT_ROWS, rows
    return buf[:rows]


# ── MoE decode: the stage-2 variant named by the decode rows of muse_spark_fp4_ep4_tuned_fmoe.csv ───────────────────────────────────────────────────
# aiter's registry has the t32x128x256 atomic stage-2; the decode rows (token 512, 1024) name the same kernel with a 64-wide N tile, persistent grid and
# async copy.  Only tile_n / persist / use_async_copy differ from the registered kernel (K order unchanged: output bitwise identical to the registered kernel).
_DECODE_STAGE2 = "flydsl_moe2_afp4_wfp4_bf16_t32x64x256_atomic_persist_async_muse"


def _register_decode_stage2() -> bool:
    from aiter.ops.flydsl import moe_kernels as mk

    base = mk._KERNEL_PARAMS.get("flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic")
    if base is None:
        import logging

        logging.getLogger("atom").warning(
            "[MoE-decode] aiter has no flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic: %s not registered; the tuned rows that name it fall back to aiter's default kernels",
            _DECODE_STAGE2,
        )
        return False
    mk._KERNEL_PARAMS.setdefault(
        _DECODE_STAGE2, {**base, "tile_n": 64, "persist": True, "use_async_copy": True}
    )
    return True


if get_gfx() == "gfx950":
    _register_decode_stage2()
