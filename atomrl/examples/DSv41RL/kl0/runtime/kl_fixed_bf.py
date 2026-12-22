# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Same K accumulation, dtype and tile for all M in both ATOM and AtomRL."""

# import order kept as in the measured runs (I001)
from functools import lru_cache  # noqa: I001
import torch


@lru_cache(None)
def config(n, k, rows):
    from aiter.ops.triton.utils.gemm_config_utils import (
        compute_splitk_params,
        get_gemm_config,
    )

    cfg = dict(get_gemm_config("GEMM-A16W16", rows, n, k, backend="triton")[0])
    cfg["NUM_KSPLIT"] = 1
    ret = compute_splitk_params(cfg, k)
    assert ret["NUM_KSPLIT"] == 1
    return ret


def fixed(x, w, otype=torch.float32, rows=128):
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    assert x.dtype == w.dtype == torch.bfloat16 and x.ndim == w.ndim == 2
    n, k = w.shape
    out = x.new_empty(len(x), n, dtype=otype)
    return gemm_a16w16(
        x, w, None, otype, out, config=dict(config(n, k, rows)), backend="triton"
    )
