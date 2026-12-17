# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""gfx942 HIP sparse attention over MXFP8 planes (off: ATOM_DSV41_FP8_KV_HIP=0).
Used on the 80-CU gfx942 it was measured on (MI308X), see `_HIP_CU_COUNT` in
`fp8_sparse_attention`; any other device keeps Triton.

The Triton split launches of `sparse_attn_v41_paged_2src_fp8kv` (decode)
decode each selected row to BF16 in registers before both dots. This kernel
runs QK^T on the fp8 MFMA over the raw key bytes (query split into fp8
hi + lo) and writes the partials of ATOM's split-combine kernel, which
finishes as before.
"""

import ctypes
import logging
import os
import subprocess
from functools import cache

import torch

from atom.model_ops import hip_gfx942

logger = logging.getLogger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fp8_sparse_attention_gfx942.hip"
)
_D = 512
_MAX_HEADS = 16


class _Args(ctypes.Structure):
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in (
                "q",
                "p_data",
                "p_scale",
                "p_idx",
                "p_ptr",
                "e_data",
                "e_scale",
                "e_idx",
                "e_ptr",
                "part_acc",
                "part_ml",
                "zero",
            )
        ]
        + [(n, ctypes.c_int64) for n in ("q_t", "q_h")]
        + [("sm_scale", ctypes.c_float)]
        + [(n, ctypes.c_int32) for n in ("T", "H", "S")]
    )


_SPLIT = "mxfp8_sparse_attn_split_gfx942"
# Threads a CTA; must equal __launch_bounds__ in fp8_sparse_attention_gfx942.hip.
_BLOCK = 256


@cache
def _kernel():
    try:
        return hip_gfx942.load(_SRC, (_SPLIT,))
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        # hipcc's own message is in its stderr, which `CalledProcessError`
        # does not print.
        stderr = getattr(e, "stderr", None)
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        detail = f"\nhipcc stderr:\n{stderr.strip()}" if stderr else ""
        logger.warning(
            "gfx942 HIP FP8-KV attention unavailable, keeping Triton: %s%s", e, detail
        )
        return None


_zero = {}


def _device(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    return device


def _zero_row(device):
    device = _device(device)
    z = _zero.get(device)
    if z is None:
        z = _zero[device] = torch.zeros(_D + _D // 32, dtype=torch.uint8, device=device)
    return z


def warm_up(device):
    """Build the kernel and this device's zero row before any graph capture."""
    if torch.device(device).type == "cuda" and _kernel() is not None:
        _zero_row(device)


def _ready(device):
    # A capture must not run hipcc, load a module, or allocate the zero row.
    if not torch.cuda.is_current_stream_capturing():
        return _kernel() is not None
    return (
        _kernel.cache_info().currsize > 0
        and _kernel() is not None
        and (_device(device) in _zero)
    )


def _bf16_rows(x):
    return (
        x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and not (x.stride(0) % 8 or x.stride(1) % 8 or x.data_ptr() % 16)
    )


def applies(query, pool, kv):
    _, heads, dim = query.shape
    if dim != _D or heads > _MAX_HEADS or not _bf16_rows(query):
        return False
    for data, scale in (pool, kv):
        if data.shape[-1] != _D or scale.shape[-1] != _D // 32:
            return False
        if (
            data.stride(-2) != _D
            or scale.stride(-2) != _D // 32
            or data.data_ptr() % 16
            or scale.data_ptr() % 16
        ):
            return False
    return _ready(query.device)


def _launch(name, query, pool, lists, softmax_scale, num_splits, part_acc, part_ml):
    if any(t.dtype != torch.int32 for t in lists):
        raise ValueError("HIP FP8-KV attention takes int32 CSR lists")
    hip, fns = _kernel()
    tokens, heads, _ = query.shape
    p_idx, p_ptr, e_idx, e_ptr = lists
    p_data, p_scale = (p.view(torch.uint8) for p in pool[0])
    e_data, e_scale = (p.view(torch.uint8) for p in pool[1])
    args = _Args(
        query.data_ptr(),
        p_data.data_ptr(),
        p_scale.data_ptr(),
        p_idx.data_ptr(),
        p_ptr.data_ptr(),
        e_data.data_ptr(),
        e_scale.data_ptr(),
        e_idx.data_ptr(),
        e_ptr.data_ptr(),
        part_acc.data_ptr(),
        part_ml.data_ptr(),
        _zero_row(query.device).data_ptr(),
        query.stride(0),
        query.stride(1),
        float(softmax_scale),
        tokens,
        heads,
        num_splits,
    )
    hip.launch(fns[name], (tokens * num_splits + 1) // 2, _BLOCK, args)


def split_partials(
    query,
    pool,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    softmax_scale,
    num_splits,
    part_acc,
    part_ml,
):
    """Fill `part_acc` [T * S * H, 512] and `part_ml` [T * S * H, 2] for the split combine."""
    lists = (kv_indices_prefix, kv_indptr_prefix, kv_indices_extend, kv_indptr_extend)
    _launch(
        _SPLIT,
        query,
        (pool, kv),
        lists,
        softmax_scale,
        num_splits,
        part_acc,
        part_ml,
    )
