# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of MiniMax-M3's q / k / index norm + RoPE + NVFP4 insert (``kernels/qk_norm_insert.py``),
ATOM_MINIMAX_M3_FLY_QK_NORM: aiter's ``fused_qknorm_idxrqknorm`` in the NVFP4 row layout with an NVFP4 index,
byte for byte, for a reduced bf16 qkv.
"""

from __future__ import annotations

import functools
import logging

import torch

from atom.model_ops import ext_kernels

logger = logging.getLogger("atom")

_PAGE = 128  # tokens a K / V or index page holds
_RUNS: dict = {}
_logged: set = set()


def _decline(reason: str) -> bool:
    if reason not in _logged:
        _logged.add(reason)
        logger.info("MiniMax-M3 q/k norm kernel declined (aiter's runs): %s", reason)
    return False


@functools.cache
def _arch_served() -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


def _rows(t: torch.Tensor, shape: tuple, dtypes: tuple) -> bool:
    """A page field of the pool: the trailing dims as given, a page's rows contiguous."""
    return (
        t.dtype in dtypes
        and tuple(t.shape[1:]) == shape
        and t.stride(-1) == 1
        and t.stride(-2) == shape[-1]
    )


def qk_norm_insert(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    index_q_weight: torch.Tensor,
    index_k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    index_slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    index_cache: torch.Tensor,
    index_scale: torch.Tensor,
    q_out: torch.Tensor,
    index_q_out: torch.Tensor,
    eps: float,
    *,
    num_heads: int,
    num_kv_heads: int,
    num_index_heads: int,
    gemm=None,
) -> bool:
    """Run the insert; False: nothing launched, the caller runs aiter's (another arch, layout or head count).

    ``gemm``: the QKV GEMM not run yet, which does all of this in its epilogue (``qkv_head_norm.py``). It is called
    once nothing can be declined any more, in place of the kernel here; ``qkv`` then has no contents.
    """
    if not _arch_served():
        return False
    from .kernels.qk_norm_insert import (
        HEAD,
        blocks,
        check_heads,
        make_qk_norm_insert,
    )

    n, rot = qkv.shape[0], cos_sin_cache.shape[-1]
    why = check_heads(num_heads, num_kv_heads, num_index_heads, rot)
    if why is not None:
        return _decline(why)
    row = (num_heads + 2 * num_kv_heads + num_index_heads + 1) * HEAD
    if qkv.dtype != torch.bfloat16 or qkv.shape[1] != row or not qkv.is_contiguous():
        return _decline(f"qkv {qkv.dtype} {tuple(qkv.shape)}")
    if n * row * 2 >= 1 << 31:
        return _decline(f"{n} rows pass the 2 GiB buffer range")
    weights = (q_weight, k_weight, index_q_weight, index_k_weight)
    if not all(
        w.dtype == torch.bfloat16 and w.shape == (HEAD,) and w.is_contiguous()
        for w in weights
    ):
        return _decline("norm weights are not contiguous bf16 [128]")
    if (
        cos_sin_cache.dtype != torch.bfloat16
        or cos_sin_cache.dim() != 2
        or not cos_sin_cache.is_contiguous()
        or cos_sin_cache.numel() * 2 >= 1 << 31
    ):
        return _decline(f"cos / sin table {tuple(cos_sin_cache.shape)}")
    tables = (positions, slot_mapping, index_slot_mapping)
    if not all(
        t.dtype == torch.int64 and t.dim() == 1 and t.numel() >= n and t.stride(0) == 1
        for t in tables
    ):
        return _decline("positions / slots are not contiguous int64")
    byte = (torch.uint8, torch.float8_e4m3fn)
    main, plane = (num_kv_heads, _PAGE, HEAD // 2), (num_kv_heads, _PAGE, HEAD // 16)
    if not (
        _rows(k_cache, main, byte)
        and _rows(v_cache, main, byte)
        and _rows(k_scale, plane, byte)
        and _rows(v_scale, plane, byte)
        and k_scale.stride()[:2] == v_scale.stride()[:2]
        and _rows(index_cache, (_PAGE, HEAD // 2), byte)
        and _rows(index_scale, (_PAGE, HEAD // 16), byte)
    ):
        return _decline("K / V or index pages are not in the NVFP4 row layout")
    if (
        q_out.dtype != torch.bfloat16
        or q_out.numel() != n * num_heads * HEAD
        or not q_out.is_contiguous()
        or index_q_out.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or index_q_out.numel() != n * num_index_heads * HEAD
        or not index_q_out.is_contiguous()
    ):
        return _decline("outputs are not a bf16 q and a bf16 or E4M3 index q")
    if not n:
        return True

    if gemm is not None:
        pools = (k_cache, v_cache, k_scale, v_scale, index_cache, index_scale)
        gemm(q_out, index_q_out, weights, slot_mapping, index_slot_mapping, pools, eps)
        return True

    iq_fp8 = index_q_out.dtype != torch.bfloat16
    key = (qkv.device.index, num_heads, num_kv_heads, num_index_heads, rot, iq_fp8)
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make_qk_norm_insert(
            nq=num_heads,
            nkv=num_kv_heads,
            niq=num_index_heads,
            rot=rot,
            iq_fp8=iq_fp8,
        )

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    _run_compiled(
        run,
        *(t.data_ptr() for t in (qkv, q_out, index_q_out, positions, cos_sin_cache)),
        *(w.data_ptr() for w in weights),
        slot_mapping.data_ptr(),
        index_slot_mapping.data_ptr(),
        *(t.data_ptr() for t in (k_cache, k_scale, v_cache, v_scale)),
        index_cache.data_ptr(),
        index_scale.data_ptr(),
        *k_cache.stride()[:2],
        *v_cache.stride()[:2],
        *k_scale.stride()[:2],
        index_cache.stride(0),
        index_scale.stride(0),
        cos_sin_cache.numel() * 2,
        n,
        *blocks(n, num_heads, num_kv_heads, num_index_heads),
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return True
